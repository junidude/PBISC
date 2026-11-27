#!/usr/bin/env python
"""Build annotation-ready scANVI query AnnData on the 2,980-gene panel for EVERY benchmark cell set.

One scANVI trained on the 2,980-gene intersection (6k checkpoint tier x benchmark working
panel) must annotate all of:

  (a) real cells   -- ``target_truth_sc.h5ad`` (251,179) and ``representative_sc.h5ad`` (92,489)
                      on the benchmark's 6,000 working genes; integer UMI counts, used as-is;
  (b) baselines    -- scSemiProfiler / PBISC-VAE ``generated_cells.h5ad`` (63,000 each) on the
                      working panel; integer -> passthrough, continuous -> Poisson readout;
  (c) diffusion    -- ``generated_<tag>.npz`` (63,000 each) on the 6,000-gene tier panel;
                      continuous -> Poisson readout (``poisson_readout.readout_to_anndata``).

Gene rule: every join is on Ensembl IDs.  Working-panel h5ads resolve to Ensembl through
``raw_gene_index`` -> ``GSE135779_genes.tsv.gz`` (the evaluator's own function); an h5ad
without ``raw_gene_index`` (the PBISC-VAE export) is accepted only when its ``var_names`` equal
the benchmark ``gene_panel.csv`` symbols position for position, i.e. the positional identity
the evaluator itself asserts -- never a symbol join.  The 2,980 list is read verbatim from the
metric manifest (``panel_2980``).  A panel gene missing from a source is an error; nothing is
zero-padded.  All queries share one ``var`` (2,980 IDs in benchmark-panel order); the model's
3 atlas-absent genes are dropped by ``predict_scanvi.py`` at prediction time (0 padded).

Poisson rule (identical to the NPZ path of ``predict_scanvi.py``): ``counts ~ Poisson(value)``
with ``numpy.random.default_rng(seed)``, seed 20260916, no library rescaling, drawn on the
2,980-column subset in row chunks (chunk-invariant).  Row order of every query equals the
source's row order, so ``labels.parquet`` rows stay 1:1 with the evaluator's cell order.

Output contract (obs): ``cell_index`` (0..n-1), ``sample_id``, ``donor``, ``source`` (set
name), ``batch_key`` = ``<prefix><sample_id>``, ``aifi_l2_train`` = ``"Unknown"``, plus
``condition`` / ``celltype_l1_legacy`` / ``celltype_l2_legacy`` / ``source_obs_name`` when the
source has them and ``bulk_index`` / ``npz_row`` for NPZ sets.  ``X`` == ``layers["counts"]``
(integer, float32 CSR).  ``uns["query_build"]`` and (Poisson sets) ``uns["poisson_readout"]``
carry provenance; ``queries_manifest.json`` carries sha256, cells, genes matched, readout.

In-progress NPZs: a generated NPZ is used only when no process holds it open (``fuser``) and
its sibling ``.log`` receipt ``output_sha256`` matches the file (``--allow-unverified-npz``
relaxes the receipt check, never the open-file check).  Absent NPZs are recorded as absent
and skipped, so re-running later picks them up additively.

CPU only.  Set ``CUDA_VISIBLE_DEVICES=""``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

PLAN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PLAN_DIR))
import panel_2980 as P  # noqa: E402
import poisson_readout as PR  # noqa: E402
from scanvi_common import sha256_file, write_json  # noqa: E402

__all__ = [
    "QueryBuildError",
    "SetSpec",
    "default_sets",
    "load_evaluator",
    "h5ad_ensembl_ids",
    "column_positions",
    "subset_columns_csr",
    "is_integer_valued",
    "assemble_query",
    "build_from_h5ad",
    "build_from_npz",
    "check_npz_ready",
    "build_set",
    "main",
]

SCHEMA_VERSION = "aifi_scanvi_rebuild.queries_manifest.v1"
LEGACY_OBS_CARRY = {"condition": "condition", "celltype_l1": "celltype_l1_legacy", "celltype_l2": "celltype_l2_legacy"}


class QueryBuildError(RuntimeError):
    """A query cannot be built without fabricating data."""


def load_evaluator(path: Path = P.EVALUATOR):
    spec = importlib.util.spec_from_file_location("evaluate_generated_vs_truth", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# Set registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SetSpec:
    name: str
    kind: str  # real_h5ad | generated_h5ad | generated_npz
    path: Path
    sample_col: str = "sample_ids"
    donor_col: str | None = "donor_id"
    log_path: Path | None = None  # NPZ generation receipt (contains output_sha256)
    donor_set: str = "target"  # target | representative (which input-manifest list the samples must belong to)
    npz_matrix_key: str = "generated_counts"


def default_sets(analysis_dir: Path = P.ANALYSIS_DIR) -> list[SetSpec]:
    sets = [
        SetSpec("truth_target", "real_h5ad", P.SLE_INPUTS / "target_truth_sc.h5ad"),
        SetSpec("truth_representative", "real_h5ad", P.SLE_INPUTS / "representative_sc.h5ad", donor_set="representative"),
        SetSpec("scSemiProfiler", "generated_h5ad", P.SCSEMI_RUN / "generated_cells.h5ad"),
        SetSpec("PBISC-VAE", "generated_h5ad", P.PBISC_RUN / "generated_cells.h5ad"),
    ]
    for tag in P.DIFFUSION_TAGS:
        sets.append(SetSpec(f"diffusion_{tag}", "generated_npz", analysis_dir / f"generated_{tag}.npz", sample_col="", donor_col=None, log_path=analysis_dir / f"generated_{tag}.log"))
    return sets


# --------------------------------------------------------------------------- #
# Gene alignment (Ensembl only)
# --------------------------------------------------------------------------- #


def h5ad_ensembl_ids(adata, panel, genes_tsv: Path, EV, *, source: str) -> tuple[np.ndarray, str]:
    """Ensembl IDs for a working-panel h5ad, in its column order, plus the rule used.

    The h5ad must be on the benchmark panel in benchmark order (the evaluator's
    ``_check_gene_order`` contract).  With ``raw_gene_index`` the IDs are resolved through
    the cohort TSV and must equal the panel's; without it the panel's IDs are used by
    positional identity.  A symbol join is never performed.
    """
    symbols = np.asarray([str(s) for s in adata.var_names], dtype=object)
    if symbols.size != panel.n_genes or not np.array_equal(symbols, np.asarray(panel.symbols, dtype=object)):
        raise QueryBuildError(f"{source}: var_names are not the benchmark panel in benchmark order ({symbols.size} vs {panel.n_genes} genes); refusing a symbol join")
    panel_ids = np.asarray(panel.require_ensembl("query gene alignment"), dtype=object)
    if "raw_gene_index" in adata.var.columns:
        sym_col = adata.var["gene_symbol"].astype(str).to_numpy() if "gene_symbol" in adata.var.columns else symbols
        resolved = np.asarray(EV.ensembl_from_raw_gene_index(adata.var["raw_gene_index"].to_numpy(), sym_col, genes_tsv), dtype=object)
        if not np.array_equal(resolved, panel_ids):
            raise QueryBuildError(f"{source}: raw_gene_index resolves to Ensembl IDs that differ from the benchmark panel's")
        return resolved, "var.raw_gene_index -> genes.tsv (verified equal to the benchmark panel's IDs)"
    return panel_ids, "benchmark-panel positional identity (var_names == gene_panel.csv symbols; IDs from the panel's raw_gene_index)"


def column_positions(source_ids: Sequence[str], wanted_ids: Sequence[str], *, source: str) -> np.ndarray:
    lookup = {str(g): i for i, g in enumerate(source_ids)}
    if len(lookup) != len(source_ids):
        raise QueryBuildError(f"{source}: source gene IDs are not unique")
    missing = [g for g in wanted_ids if str(g) not in lookup]
    if missing:
        raise QueryBuildError(
            f"{source}: {len(missing)} of {len(wanted_ids)} panel genes are absent (e.g. {missing[:5]}); "
            "absent genes are not measured zeros and are never zero-padded"
        )
    return np.asarray([lookup[str(g)] for g in wanted_ids], dtype=np.int64)


def subset_columns_csr(matrix, cols: np.ndarray) -> sp.csr_matrix:
    m = matrix if sp.issparse(matrix) else sp.csr_matrix(np.asarray(matrix))
    out = m.tocsc()[:, cols].tocsr()
    out.sort_indices()
    out.eliminate_zeros()
    return out.astype(np.float32)


def is_integer_valued(matrix) -> bool:
    if sp.issparse(matrix):
        data = matrix.data
        return bool(data.size == 0 or np.all(data == np.round(data)))
    arr = np.asarray(matrix)
    return bool(np.all(arr == np.round(arr)))


# --------------------------------------------------------------------------- #
# Query assembly
# --------------------------------------------------------------------------- #


def assemble_query(counts: sp.csr_matrix, *, gene_ids: Sequence[str], gene_symbols: Sequence[str] | None, obs: pd.DataFrame, set_name: str, batch_prefix: str, uns: dict):
    """Wrap integer counts + obs as a scANVI query AnnData honouring the query contract."""
    import anndata as ad

    n_cells, n_genes = counts.shape
    if len(gene_ids) != n_genes:
        raise QueryBuildError(f"{len(gene_ids)} gene ids for {n_genes} columns")
    if len(obs) != n_cells:
        raise QueryBuildError(f"obs has {len(obs)} rows for {n_cells} cells")
    if not is_integer_valued(counts):
        raise QueryBuildError("counts are not integer-valued")
    obs = obs.copy()
    obs["cell_index"] = np.arange(n_cells, dtype=np.int64)
    obs["sample_id"] = obs["sample_id"].astype(str).to_numpy(dtype=object)
    if "donor" not in obs.columns:
        obs["donor"] = obs["sample_id"]
    obs["donor"] = obs["donor"].astype(str).to_numpy(dtype=object)
    obs["source"] = np.asarray([set_name] * n_cells, dtype=object)
    obs["batch_key"] = pd.Categorical([f"{batch_prefix}{s}" for s in obs["sample_id"]])
    obs["aifi_l2_train"] = pd.Categorical([P.UNLABELED_CATEGORY] * n_cells, categories=[P.UNLABELED_CATEGORY])
    obs.index = pd.Index([f"{set_name}:{i}" for i in range(n_cells)])
    var = pd.DataFrame(index=pd.Index([str(g) for g in gene_ids], name="gene_id"))
    if gene_symbols is not None:
        var["gene_symbol"] = np.asarray([str(s) for s in gene_symbols], dtype=object)
    var["benchmark_working_index"] = np.arange(n_genes, dtype=np.int64)
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()
    for key, value in uns.items():
        adata.uns[key] = value
    return adata


def _obs_from_source(src, spec: SetSpec, rows: np.ndarray | None) -> pd.DataFrame:
    obs = pd.DataFrame(index=src.obs.index if rows is None else src.obs.index[rows])
    take = (lambda col: src.obs[col]) if rows is None else (lambda col: src.obs[col].iloc[rows])
    if spec.sample_col not in src.obs.columns:
        raise QueryBuildError(f"{spec.path}: obs lacks sample column {spec.sample_col!r}")
    obs["sample_id"] = take(spec.sample_col).astype(str).to_numpy(dtype=object)
    obs["donor"] = take(spec.donor_col).astype(str).to_numpy(dtype=object) if spec.donor_col and spec.donor_col in src.obs.columns else obs["sample_id"].to_numpy()
    for src_col, dst_col in LEGACY_OBS_CARRY.items():
        if src_col in src.obs.columns:
            obs[dst_col] = take(src_col).astype(str).to_numpy(dtype=object)
    obs["source_obs_name"] = np.asarray([str(x) for x in obs.index], dtype=object)
    obs["source_row"] = np.arange(src.n_obs, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    return obs.reset_index(drop=True)


def _seeded_rows(n: int, max_cells: int | None, subset_seed: int) -> np.ndarray | None:
    if max_cells is None or max_cells >= n:
        return None
    return np.sort(np.random.default_rng(int(subset_seed)).choice(n, size=int(max_cells), replace=False))


def build_from_h5ad(spec: SetSpec, gene_ids: Sequence[str], *, panel, genes_tsv: Path, EV, seed: int, batch_prefix: str, max_cells: int | None = None, subset_seed: int = 0, chunk_rows: int = 4096):
    """Real or generated working-panel h5ad -> query.  Returns ``(adata, info)``."""
    import anndata as ad

    src = ad.read_h5ad(spec.path)
    ensembl, join_rule = h5ad_ensembl_ids(src, panel, genes_tsv, EV, source=str(spec.path))
    cols = column_positions(ensembl, gene_ids, source=str(spec.path))
    X = src.X if sp.issparse(src.X) else sp.csr_matrix(np.asarray(src.X))
    X = X.tocsr()
    source_integer = is_integer_valued(X)
    rows = _seeded_rows(src.n_obs, max_cells, subset_seed)
    if rows is not None:
        X = X[rows]
    sub = subset_columns_csr(X, cols)
    symbols = np.asarray(panel.symbols, dtype=object)[cols]
    obs = _obs_from_source(src, spec, rows)
    build_info = {
        "set": spec.name,
        "kind": spec.kind,
        "source_path": str(spec.path),
        "n_source_cells": int(src.n_obs),
        "n_source_genes": int(src.n_vars),
        "gene_join": join_rule,
        "source_integer_valued": source_integer,
        "subset_rows": int(sub.shape[0]),
        "subset_seed": int(subset_seed) if rows is not None else None,
    }
    lib_in = np.asarray(sub.sum(axis=1)).ravel()
    if source_integer:
        readout = "real_counts" if spec.kind == "real_h5ad" else "integer_passthrough"
        build_info.update({"readout": readout, "seed": None})
        adata = assemble_query(sub, gene_ids=gene_ids, gene_symbols=symbols, obs=obs, set_name=spec.name, batch_prefix=batch_prefix, uns={"query_build": build_info})
    else:
        if spec.kind == "real_h5ad":
            raise QueryBuildError(f"{spec.path}: real cells must be integer counts; they are not")
        readout = "poisson"
        build_info.update({"readout": readout, "seed": int(seed), "poisson_note": "source values are continuous; counts ~ Poisson(value) on the 2,980-column subset, no library rescaling"})
        adata = PR.readout_to_anndata(
            sub,
            gene_ids=gene_ids,
            sample_ids=obs["sample_id"].to_numpy(),
            seed=seed,
            gene_symbols=symbols,
            batch_prefix=batch_prefix,
            method_name=spec.name,
            chunk_rows=chunk_rows,
            extra_uns={"input_h5ad": str(spec.path), "input_n_cells": int(src.n_obs), "subset_rows": int(sub.shape[0]), "subset_seed": int(subset_seed) if rows is not None else None},
        )
        # normalise to the shared contract (donor / legacy columns / obs names / var index)
        readout_uns = dict(adata.uns["poisson_readout"])
        counts = adata.layers["counts"].tocsr()
        obs2 = obs.copy()
        adata = assemble_query(counts, gene_ids=gene_ids, gene_symbols=symbols, obs=obs2, set_name=spec.name, batch_prefix=batch_prefix, uns={"query_build": build_info, "poisson_readout": readout_uns})
    lib_out = np.asarray(adata.X.sum(axis=1)).ravel()
    info = dict(build_info)
    info.update({"library_median_input": float(np.median(lib_in)) if lib_in.size else 0.0, "library_median_output": float(np.median(lib_out)) if lib_out.size else 0.0})
    del src
    return adata, info


def build_from_npz(spec: SetSpec, gene_ids: Sequence[str], *, seed: int, batch_prefix: str, max_cells: int | None = None, subset_seed: int = 0, chunk_rows: int = 4096):
    """Diffusion NPZ on its own (Ensembl) panel -> Poisson-readout query on the 2,980 list."""
    payload = PR.load_generated_npz(spec.path, matrix_key=spec.npz_matrix_key)
    cols = column_positions(payload["gene_ids"], gene_ids, source=str(spec.path))
    n_cells = payload["rates"].shape[0]
    rows = _seeded_rows(n_cells, max_cells, subset_seed)
    row_sel = np.arange(n_cells, dtype=np.int64) if rows is None else rows
    rates = payload["rates"][row_sel][:, cols]
    symbols = payload["gene_symbols"][cols] if payload["gene_symbols"] is not None else None
    positions = payload["gene_positions"][cols] if payload["gene_positions"] is not None else None
    adata = PR.readout_to_anndata(
        rates,
        gene_ids=gene_ids,
        sample_ids=payload["sample_ids"][row_sel],
        seed=seed,
        bulk_index=payload["bulk_index"][row_sel],
        npz_rows=row_sel,
        gene_symbols=symbols,
        gene_positions=positions,
        batch_prefix=batch_prefix,
        method_name=spec.name,
        chunk_rows=chunk_rows,
        extra_uns={"input_npz": str(spec.path), "input_matrix_key": spec.npz_matrix_key, "input_n_cells": int(n_cells), "subset_rows": int(row_sel.size), "subset_seed": int(subset_seed) if rows is not None else None, "column_subset": "2,980-gene list applied BEFORE the Poisson draw"},
    )
    readout_uns = dict(adata.uns["poisson_readout"])
    obs = pd.DataFrame(
        {
            "sample_id": adata.obs["sample_id"].astype(str).to_numpy(dtype=object),
            "donor": adata.obs["sample_id"].astype(str).to_numpy(dtype=object),
            "bulk_index": adata.obs["bulk_index"].to_numpy().astype(np.int64),
            "npz_row": adata.obs["npz_row"].to_numpy().astype(np.int64),
            "source_row": adata.obs["npz_row"].to_numpy().astype(np.int64),
        }
    )
    build_info = {
        "set": spec.name,
        "kind": spec.kind,
        "source_path": str(spec.path),
        "n_source_cells": int(n_cells),
        "n_source_genes": int(payload["gene_ids"].size),
        "gene_join": "NPZ gene_ids (Ensembl) -> 2,980 list; columns reordered to benchmark-panel order",
        "source_integer_valued": False,
        "readout": "poisson",
        "seed": int(seed),
        "subset_rows": int(row_sel.size),
        "subset_seed": int(subset_seed) if rows is not None else None,
    }
    counts = adata.layers["counts"].tocsr()
    uns = {"query_build": build_info, "poisson_readout": readout_uns}
    query = assemble_query(counts, gene_ids=gene_ids, gene_symbols=symbols, obs=obs, set_name=spec.name, batch_prefix=batch_prefix, uns=uns)
    if positions is not None:
        query.var["panel_index"] = np.asarray(positions, dtype=np.int64)
    lib_in = rates.sum(axis=1)
    lib_out = np.asarray(query.X.sum(axis=1)).ravel()
    info = dict(build_info)
    info.update({"library_median_input": float(np.median(lib_in)) if lib_in.size else 0.0, "library_median_output": float(np.median(lib_out)) if lib_out.size else 0.0})
    return query, info


# --------------------------------------------------------------------------- #
# NPZ readiness (never read a file that is still being written)
# --------------------------------------------------------------------------- #

_SHA_RE = re.compile(r'"output_sha256":\s*"([0-9a-f]{64})"')


def file_is_open(path: Path) -> bool | None:
    """True if some process holds ``path`` open (via ``fuser``); None if fuser is unavailable."""
    try:
        proc = subprocess.run(["fuser", "-s", str(path)], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.returncode == 0


def receipt_sha256(log_path: Path | None) -> str | None:
    if log_path is None or not Path(log_path).exists():
        return None
    match = _SHA_RE.search(Path(log_path).read_text(errors="replace"))
    return match.group(1) if match else None


def check_npz_ready(spec: SetSpec, *, allow_unverified: bool = False, hash_file: bool = True) -> dict:
    """Return a readiness record; ``ready`` is False for absent, open or unreceipted NPZs."""
    rec = {"path": str(spec.path), "exists": spec.path.exists(), "ready": False, "reason": None, "receipt_sha256": None, "file_sha256": None, "open_by_process": None}
    if not rec["exists"]:
        rec["reason"] = "absent (not generated yet)"
        return rec
    rec["open_by_process"] = file_is_open(spec.path)
    if rec["open_by_process"]:
        rec["reason"] = "held open by a running process (generation in progress)"
        return rec
    rec["receipt_sha256"] = receipt_sha256(spec.log_path)
    if rec["receipt_sha256"] is None and not allow_unverified:
        rec["reason"] = f"no output_sha256 receipt in {spec.log_path} (generation not finished or log missing); pass --allow-unverified-npz to use it anyway"
        return rec
    if hash_file:
        rec["file_sha256"] = sha256_file(spec.path)  # recorded even without a receipt
        if rec["receipt_sha256"] is not None and rec["file_sha256"] != rec["receipt_sha256"]:
            rec["reason"] = "file sha256 differs from the generation receipt (partial or replaced file)"
            return rec
    rec["ready"] = True
    rec["reason"] = "receipt verified" if rec["receipt_sha256"] else "unverified (allowed; no receipt in the log, file sha256 recorded)"
    return rec


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def build_set(spec: SetSpec, gene_ids: Sequence[str], *, panel=None, genes_tsv: Path = P.GENES_TSV, EV=None, seed: int = P.SEED, batch_prefix: str = P.BATCH_PREFIX, max_cells: int | None = None, subset_seed: int = 0, chunk_rows: int = 4096):
    if spec.kind in ("real_h5ad", "generated_h5ad"):
        if panel is None or EV is None:
            raise QueryBuildError("h5ad sets need the benchmark panel and the evaluator module")
        return build_from_h5ad(spec, gene_ids, panel=panel, genes_tsv=genes_tsv, EV=EV, seed=seed, batch_prefix=batch_prefix, max_cells=max_cells, subset_seed=subset_seed, chunk_rows=chunk_rows)
    if spec.kind == "generated_npz":
        return build_from_npz(spec, gene_ids, seed=seed, batch_prefix=batch_prefix, max_cells=max_cells, subset_seed=subset_seed, chunk_rows=chunk_rows)
    raise QueryBuildError(f"unknown set kind {spec.kind!r}")


def _var_sha256(adata) -> str:
    return P.sha256_of_ids(list(adata.var_names))


def _donor_membership(sample_ids: np.ndarray, input_manifest: dict | None, donor_set: str) -> dict:
    uniq = sorted(set(map(str, sample_ids)))
    if not input_manifest:
        return {"n_samples": len(uniq), "checked": False}
    allowed = set(map(str, input_manifest.get("target_donors" if donor_set == "target" else "representative_donors", [])))
    stray = [s for s in uniq if s not in allowed]
    return {"n_samples": len(uniq), "checked": True, "expected_set": donor_set, "n_expected": len(allowed), "stray": stray}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 2,980-gene scANVI query AnnData for every benchmark cell set.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sets", nargs="*", default=None, help="subset of set names (default: all registered sets)")
    p.add_argument("--out-dir", type=Path, default=P.QUERIES_DIR)
    p.add_argument("--analysis-dir", type=Path, default=P.ANALYSIS_DIR,
                   help="where generated_<tag>.npz live (default: the 2,980-line analysis dir)")
    p.add_argument("--gene-list-source", type=Path, default=None,
                   help="manifest carrying evaluation_gene_ids; default is the sealed 2,980 list")
    p.add_argument("--expected-n", type=int, default=None,
                   help="number of genes the list must carry (default: 2980)")
    p.add_argument("--seed", type=int, default=P.SEED, help="Poisson readout seed")
    p.add_argument("--batch-prefix", default=P.BATCH_PREFIX)
    p.add_argument("--gene-panel", type=Path, default=P.SLE_INPUTS / "gene_panel.csv")
    p.add_argument("--genes-tsv", type=Path, default=P.GENES_TSV)
    p.add_argument("--input-manifest", type=Path, default=P.SLE_INPUTS / "input_manifest.json")
    p.add_argument("--force", action="store_true", help="rebuild sets whose h5ad already exists")
    p.add_argument("--allow-unverified-npz", action="store_true", help="use an NPZ without a sha256 receipt in its log (open files are still refused)")
    p.add_argument("--no-hash-source", action="store_true", help="skip sha256 of source h5ads (NPZ receipts are still verified)")
    p.add_argument("--verify-reproducibility", action="store_true", help="rebuild every Poisson set a second time in memory and assert identical counts")
    p.add_argument("--max-cells", type=int, default=None, help="SMOKE: seeded random subset of cells per set (output NOT evaluator-aligned)")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--chunk-rows", type=int, default=4096)
    return p.parse_args(argv)


def main(argv=None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "build_benchmark_queries.log"

    def log(msg: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"build_benchmark_queries start args={vars(args)}")
    EV = load_evaluator()
    if args.gene_list_source is not None:
        gene_ids = P.load_gene_list_2980(args.gene_list_source, expected_n=args.expected_n)
        cross_checks = ()
    else:
        gene_ids = P.load_gene_list_2980()
        cross_checks = P.GENE_LIST_CROSS_CHECKS
    provenance = P.write_gene_list(gene_ids, json_path=out_dir / P.GENE_LIST_JSON.name, txt_path=out_dir / P.GENE_LIST_TXT.name, source=(args.gene_list_source or P.GENE_LIST_SOURCE), cross_checks=cross_checks)
    log(f"gene list {len(gene_ids)} IDs sha256={provenance['sha256_newline_joined']} from {args.gene_list_source or P.GENE_LIST_SOURCE}")
    panel = EV.read_gene_panel(args.gene_panel, genes_tsv=args.genes_tsv)
    log(f"benchmark panel {panel.n_genes} genes resolved to Ensembl through {args.genes_tsv}")
    input_manifest = json.loads(args.input_manifest.read_text()) if args.input_manifest.exists() else None
    atlas_present = None
    presence_csv = PLAN_DIR / "reference/panel_presence_2980.csv"
    if presence_csv.exists():
        pres = pd.read_csv(presence_csv)
        atlas_present = int(pres["present_in_atlas"].sum())

    manifest_path = out_dir / "queries_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"schema_version": SCHEMA_VERSION, "sets": {}}
    manifest.update(
        {
            "schema_version": SCHEMA_VERSION,
            "gene_list": {**provenance, "json": str(out_dir / P.GENE_LIST_JSON.name), "txt": str(out_dir / P.GENE_LIST_TXT.name), "n_present_in_atlas_reference": atlas_present},
            "contract": {
                "layer": "counts",
                "labels_key": "aifi_l2_train",
                "unlabeled_category": P.UNLABELED_CATEGORY,
                "batch_key": "batch_key",
                "batch_rule": f"batch_key = {args.batch_prefix!r} + sample_id",
                "gene_join": "ensembl_id only; no symbol joins; absent genes never zero-padded",
                "row_order": "identical to the source (labels.parquet rows are 1:1 with the evaluator's cell order)",
                "poisson": "counts ~ Poisson(value), numpy default_rng(seed), no library rescaling, applied to continuous sources only",
            },
            "seed": int(args.seed),
            "batch_prefix": args.batch_prefix,
            "benchmark_panel": {"gene_panel": str(args.gene_panel), "genes_tsv": str(args.genes_tsv), "n_genes": int(panel.n_genes)},
            "input_manifest": str(args.input_manifest),
            "smoke_max_cells": args.max_cells,
        }
    )

    registry = {s.name: s for s in default_sets(args.analysis_dir)}
    names = args.sets or list(registry)
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise SystemExit(f"unknown sets {unknown}; known: {list(registry)}")

    for name in names:
        spec = registry[name]
        target = out_dir / f"{name}.h5ad"
        entry: dict = {"set": name, "kind": spec.kind, "source_path": str(spec.path)}
        if spec.kind == "generated_npz":
            ready = check_npz_ready(spec, allow_unverified=args.allow_unverified_npz)
            entry["npz_readiness"] = ready
            if not ready["ready"]:
                entry["status"] = "skipped"
                entry["reason"] = ready["reason"]
                log(f"[{name}] SKIP: {ready['reason']}")
                manifest["sets"][name] = {**manifest["sets"].get(name, {}), **entry, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
                continue
            entry["source_sha256"] = ready["file_sha256"]
        else:
            if not spec.path.exists():
                entry.update({"status": "skipped", "reason": "source h5ad absent"})
                log(f"[{name}] SKIP: source absent {spec.path}")
                manifest["sets"][name] = {**manifest["sets"].get(name, {}), **entry}
                continue
            entry["source_sha256"] = None if args.no_hash_source else sha256_file(spec.path)
        entry["source_mtime_utc"] = datetime.fromtimestamp(spec.path.stat().st_mtime, tz=timezone.utc).isoformat()
        if target.exists() and not args.force:
            prev = manifest["sets"].get(name, {})
            if prev.get("status") == "built" and prev.get("source_sha256") == entry["source_sha256"] and prev.get("seed") == int(args.seed):
                log(f"[{name}] exists and matches the manifest (source sha unchanged); keeping")
                continue
            log(f"[{name}] exists but manifest/source differ; rebuilding")
        t0 = time.monotonic()
        try:
            adata, info = build_set(spec, gene_ids, panel=panel, genes_tsv=args.genes_tsv, EV=EV, seed=args.seed, batch_prefix=args.batch_prefix, max_cells=args.max_cells, subset_seed=args.subset_seed, chunk_rows=args.chunk_rows)
        except (QueryBuildError, PR.PoissonReadoutError, EV.ValidationError) as exc:
            entry.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            log(f"[{name}] FAILED: {exc}")
            manifest["sets"][name] = {**entry, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            continue
        repro = None
        if args.verify_reproducibility and info["readout"] == "poisson":
            again, _ = build_set(spec, gene_ids, panel=panel, genes_tsv=args.genes_tsv, EV=EV, seed=args.seed, batch_prefix=args.batch_prefix, max_cells=args.max_cells, subset_seed=args.subset_seed, chunk_rows=max(1, args.chunk_rows // 3))
            repro = bool((again.X != adata.X).nnz == 0 and list(again.var_names) == list(adata.var_names))
            if not repro:
                raise SystemExit(f"[{name}] Poisson readout is not reproducible with seed {args.seed}")
            del again
        adata.uns["query_build"]["built_at_utc"] = datetime.now(timezone.utc).isoformat()
        adata.uns["query_build"]["h5ad"] = str(target)
        adata.write_h5ad(target)
        membership = _donor_membership(adata.obs["sample_id"].to_numpy(), input_manifest, spec.donor_set)
        if membership.get("stray"):
            log(f"[{name}] WARNING: samples outside the {spec.donor_set} donor list: {membership['stray'][:5]}")
        entry.update(
            {
                "status": "built",
                "h5ad": str(target),
                "sha256": sha256_file(target),
                "size_bytes": int(target.stat().st_size),
                "n_cells": int(adata.n_obs),
                "n_genes_matched": int(adata.n_vars),
                "n_genes_requested": len(gene_ids),
                "n_genes_usable_by_model": atlas_present,
                "var_sha256": _var_sha256(adata),
                "readout": info["readout"],
                "seed": int(args.seed) if info["readout"] == "poisson" else None,
                "source_integer_valued": info["source_integer_valued"],
                "integer_valued": is_integer_valued(adata.X),
                "layers_counts_equals_X": bool((adata.layers["counts"] != adata.X).nnz == 0),
                "library_median_input": info["library_median_input"],
                "library_median_output": info["library_median_output"],
                "n_source_cells": info["n_source_cells"],
                "n_source_genes": info["n_source_genes"],
                "gene_join": info["gene_join"],
                "samples": membership,
                "obs_columns": list(adata.obs.columns),
                "evaluator_aligned": info["subset_rows"] == info["n_source_cells"],
                "poisson_reproducible_second_draw": repro,
                "build_seconds": round(time.monotonic() - t0, 1),
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        log(f"[{name}] built {adata.n_obs:,} x {adata.n_vars} readout={info['readout']} lib_in={info['library_median_input']:.0f} lib_out={info['library_median_output']:.0f} in {entry['build_seconds']}s -> {target}")
        manifest["sets"][name] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        del adata

    built = {k: v for k, v in manifest["sets"].items() if v.get("status") == "built"}
    var_shas = {v["var_sha256"] for v in built.values()}
    manifest["all_built_sets_share_one_var"] = len(var_shas) <= 1
    manifest["var_sha256"] = next(iter(var_shas)) if len(var_shas) == 1 else sorted(var_shas)
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if len(var_shas) > 1:
        raise SystemExit("built sets do not share one var (gene order drift)")
    log(f"done: {len(built)} built, {sum(1 for v in manifest['sets'].values() if v.get('status') == 'skipped')} skipped, {sum(1 for v in manifest['sets'].values() if v.get('status') == 'failed')} failed -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
