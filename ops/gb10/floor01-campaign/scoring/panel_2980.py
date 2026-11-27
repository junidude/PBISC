"""Shared constants and the verbatim 2,980-gene intersection list for the scANVI-2980 line.

The SLE benchmark scores three method families whose cells live on different gene sets
(6k checkpoint tier panel vs the benchmark's 6,000 working genes).  The earlier
label-transfer / metric agents restricted every comparison to the intersection of the two,
2,980 Ensembl IDs, and recorded that list in the metric manifests.  This module reads that
list **verbatim** (no re-derivation) so the 2980 reference, every query and the evaluator
restriction use exactly the same genes in exactly the same (benchmark-panel) order.

Provenance of the list: ``evaluation_gene_ids`` in
``analysis/scsemi_benchmark_diffusion_20260913/metrics/panel_6k_e4_2980genes/pbmc5/evaluation_manifest.json``
(written by ``run_restricted_metrics.py`` on 2026-09-13 as the benchmark panel intersected with
``generated_6k_e4.npz`` ``gene_ids``).  The same list, in the same order, is in the ``fine``,
``_with4x`` and ``_with4x_e1`` manifests (checked in ``verify_gene_list_consistency``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PLAN_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PLAN_DIR.parents[1]  # model_8_sparse_data_diffusion
ANALYSIS_DIR = PROJECT_DIR / "analysis/scsemi_benchmark_diffusion_20260913"
BULK2SC = Path("/home/sj_server_1/PBISC/immun-pbmc-fm/bulk2sc-paper")
BENCH = BULK2SC / "results/scsemiprofiler_vs_pbisc_heldout_20260629"
SLE_INPUTS = BENCH / "inputs/004_A_GSE135779_SLE_PBMC/primary_kmeans"
SCSEMI_RUN = (
    BENCH
    / "outputs/scsemiprofiler/004_A_GSE135779_SLE_PBMC/primary_kmeans"
    / "sle_primary_cap1500_default_budget_venvscvi_gpu2_20260629"
)
PBISC_RUN = BENCH / "outputs/pbisc_vae/004_A_GSE135779_SLE_PBMC/primary_kmeans/pbisc_b048_k1500_lib5e6_for_scsemi"
GENES_TSV = Path("/home/sj_server_1/gblee/rna_llm/datasets/raw/GSE135779/GSE135779_genes.tsv.gz")
EVALUATOR = BULK2SC / "scripts/evaluate_generated_vs_truth.py"

GENE_LIST_SOURCE = ANALYSIS_DIR / "metrics/panel_6k_e4_2980genes/pbmc5/evaluation_manifest.json"
GENE_LIST_CROSS_CHECKS = (
    ANALYSIS_DIR / "metrics/panel_6k_e4_2980genes/fine/evaluation_manifest.json",
    ANALYSIS_DIR / "metrics/panel_6k_e4_2980genes_with4x/pbmc5/evaluation_manifest.json",
    ANALYSIS_DIR / "metrics/panel_6k_e4_2980genes_with4x_e1/pbmc5/evaluation_manifest.json",
)
EXPECTED_N_GENES = 2980

DATASET_ID = "004_A_GSE135779_SLE_PBMC"
SPLIT = "primary_kmeans"
BATCH_PREFIX = f"{DATASET_ID}_"
SEED = 20260916
UNLABELED_CATEGORY = "Unknown"

QUERIES_DIR = PLAN_DIR / "queries_2980"
GENE_LIST_JSON = QUERIES_DIR / "gene_list_2980.json"
GENE_LIST_TXT = QUERIES_DIR / "gene_list_2980.txt"

# Diffusion NPZ tags the benchmark wants annotated (some may still be generating).
# 4x_e9..e16 continue the 4x run (E13-E16 and ctx2048_e13..e16 added 2026-09-18); 4xctx512_e1..e12 = trunk 4x + context_dim 512 (both sampled on server_2,
# benchmarked by analysis/.../pipeline_diffusion_epochs.sh).  Absent NPZs are skipped at build time.
# 2026-09-22: <arm>t20_e14..16 re-sample the four width arms at the calibrated support threshold
# (--active-logit-threshold -2.0) so the width comparison is not read out at the inherited default.
# Same checkpoints, seed, steps and conditions as the <arm>_e14..16 sets; only the threshold differs.
T20_ARMS = ("6kt20", "ctx2048t20", "4xctx512t20", "4xt20")
T20_EPOCHS = (14, 15, 16)
# 2026-09-22: <arm>bern_e14..16 read the same checkpoints with the parameter-free support read-out
# (each gene drawn from its own predicted detection probability) instead of any fixed cut.
BERN_ARMS = ("bern6k", "bernctx2048", "bern4xctx512", "bern4x")
# the condition-swap controls, re-read with the same drawn read-out as every other body table
BERN_COND_TAGS = ("condflipbern_e16", "condpermbern_e16", "condmeanbern_e16")
# 2026-09-23: the proportion-hint arm read out by drawing rather than at a threshold
PROPBERN_TAGS = ("propbern_e16_pred", "propbern_e16_oracle")
# 2026-09-23: panels reselected at a 0.1% detection floor; 1x architecture, part 16
F01_TAGS = ('f012k_e16', 'f016k_e16', 'f01p15k_e16')
DIFFUSION_TAGS = F01_TAGS + PROPBERN_TAGS + BERN_COND_TAGS + tuple(f"{a}_e{e}" for a in BERN_ARMS for e in T20_EPOCHS) + tuple(f"{a}_e{e}" for a in T20_ARMS for e in T20_EPOCHS) + tuple(f"lossactive_e{e}" for e in range(1, 17)) + ("condflip_e16", "condperm_e16", "condmean_e16") + ('thrm15_e16', 'thrm10_e16', 'thrm05_e16', 'thrp05_e16', 'thrm20_e16', 'thrm25_e16', 'thrm30_e16', 'thrm35_e16', 'thrm40_e16') + tuple(f"6k_e{e}" for e in range(1, 17)) + tuple(f"ctx2048_e{e}" for e in range(1, 17)) + ("4x_e1", "4x_e2", "4x_e3", "4x_e4", "4x_e5", "4x_e6", "4x_e7", "4x_e8") + tuple(f"4x_e{e}" for e in range(9, 17)) + tuple(f"4xctx512_e{e}" for e in range(1, 17)) + ("16x_e1", "16x_e2") + tuple(f"prop_e{e}_{h}" for e in range(1, 17) for h in ("pred", "oracle"))


def sha256_of_ids(gene_ids) -> str:
    return hashlib.sha256("\n".join(str(g) for g in gene_ids).encode("utf-8")).hexdigest()


def load_gene_list_2980(source: Path = GENE_LIST_SOURCE, *, expected_n: int | None = EXPECTED_N_GENES) -> list[str]:
    """Return ``evaluation_gene_ids`` from the metric manifest, verbatim and in order."""
    payload = json.loads(Path(source).read_text())
    ids = payload.get("evaluation_gene_ids")
    if not ids:
        raise ValueError(f"{source}: no 'evaluation_gene_ids' (was the run restricted?)")
    ids = [str(g) for g in ids]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{source}: evaluation_gene_ids are not unique")
    if expected_n is not None and len(ids) != expected_n:
        raise ValueError(f"{source}: expected {expected_n} genes, found {len(ids)}")
    if payload.get("gene_join_key") not in (None, "ensembl_id"):
        raise ValueError(f"{source}: gene_join_key is {payload.get('gene_join_key')!r}, not ensembl_id")
    return ids


def verify_gene_list_consistency(ids: list[str], cross_checks=GENE_LIST_CROSS_CHECKS) -> dict:
    """Assert every sibling manifest carries the identical list (values and order)."""
    out = {}
    for path in cross_checks:
        path = Path(path)
        if not path.exists():
            out[str(path)] = "missing"
            continue
        other = [str(g) for g in json.loads(path.read_text()).get("evaluation_gene_ids", [])]
        if other != ids:
            raise ValueError(f"{path}: evaluation_gene_ids differ from {GENE_LIST_SOURCE}")
        out[str(path)] = "identical"
    return out


def write_gene_list(ids: list[str], *, json_path: Path = GENE_LIST_JSON, txt_path: Path = GENE_LIST_TXT, source: Path = GENE_LIST_SOURCE,
                    cross_checks=GENE_LIST_CROSS_CHECKS) -> dict:
    """Write the list as JSON (``{"gene_ids": [...]}``, readable by the evaluator's
    ``--restrict-gene-ids-from``) and as one-ID-per-line text.  Returns the provenance dict."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "n_genes": len(ids),
        "sha256_newline_joined": sha256_of_ids(ids),
        "source_manifest": str(source),
        "source_field": "evaluation_gene_ids",
        "order": "benchmark working-panel order as stored in the source manifest",
        "rule": "verbatim copy; never re-derived",
        "cross_checks": verify_gene_list_consistency(ids, cross_checks),
    }
    json_path.write_text(json.dumps({"gene_ids": ids, "provenance": provenance}, indent=1) + "\n", encoding="utf-8")
    txt_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return provenance


def load_gene_list_json(path: Path = GENE_LIST_JSON) -> list[str]:
    payload = json.loads(Path(path).read_text())
    return [str(g) for g in payload["gene_ids"]]
