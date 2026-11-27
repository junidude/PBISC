#!/usr/bin/env python3
"""Publish the full canonical panel -- every gene, no floor -- as a pbisc_sdd.hvg_selection.v1 adapter.

The sealed ladder builder cannot express this panel.  A finite tier must be a prefix of the eligible
ranking, and eligibility keeps the 10% measurement floor and a 20-cell detection floor even with the
0.1% detection floor switched off, which admits 18,992 of the 20,097 canonical genes.  The panel the
user asked for is every gene, so it is the canonical gene panel itself in canonical tensor order,
published the way the broad tier of the shape-smoke bundle was (scripts/generate_broad_shape_smoke_bundle.py):
an external adapter that the trainer accepts through data.gene_selection_manifest.

Nothing is re-derived.  The positions and the per-gene statistics are read from the published
full_gene_statistics.csv of the parent ladder, and the corpus fingerprint, the sampled-cell counts
and the implementation binding are copied from that ladder's manifest, which was written against the
live corpus.  The adapter states plainly that this panel carries the genes the ladder rejected.

  build_full20097_panel.py --ladder <artifact dir> --output-dir <artifact dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
IMPLEMENTATION = PROJECT / "src/pbisc_sdd/panel_ladder.py"
ADAPTER_SCHEMA = "pbisc_sdd.hvg_selection.v1"
TIER_COLUMNS = ["panel_position", "gene_id", "gene_symbol", "mean_log1p", "variance_log1p",
                "normalized_dispersion", "measured_cells", "detected_cells"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ladder", type=Path, required=True, help="parent panel-ladder artifact")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tier-name", default="full20097")
    a = p.parse_args(argv)

    ladder = a.ladder.expanduser().resolve()
    manifest_path = ladder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    stats_path = Path(manifest["full_gene_statistics_path"])
    if sha256_file(stats_path) != manifest["full_gene_statistics_sha256"]:
        raise SystemExit("the parent ladder's gene statistics do not match its manifest")

    stats = pd.read_csv(stats_path)
    positions = stats["canonical_tensor_position"].to_numpy(dtype=np.int64)
    if not np.array_equal(positions, np.arange(len(stats), dtype=np.int64)):
        raise SystemExit("canonical tensor positions are not the dense 0..n-1 panel order")
    if not np.array_equal(stats["panel_position"].to_numpy(dtype=np.int64), positions):
        raise SystemExit("panel_position and canonical_tensor_position disagree")
    n_genes = int(len(stats))
    if n_genes != int(manifest["n_full_genes"]):
        raise SystemExit(f"{n_genes} rows for {manifest['n_full_genes']} canonical genes")

    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    positions_path = out / "gene_positions.npy"
    np.save(positions_path, np.sort(positions))
    selected_path = out / "selected_genes.csv"
    stats[TIER_COLUMNS].to_csv(selected_path, index=False)

    implementation_sha = sha256_file(IMPLEMENTATION)
    tier_manifest = json.loads((ladder / "tiers/p15k/legacy_selection_manifest.v1.json").read_text())
    if tier_manifest.get("implementation_sha256") != implementation_sha:
        raise SystemExit("panel_ladder.py has changed since the parent ladder was published")

    rejected = int(manifest["n_rejected_genes"])
    never_detected = int((stats["detected_cells"] == 0).sum())
    adapter = {
        "schema_version": ADAPTER_SCHEMA,
        "selection_scope": "train_split_only",
        "algorithm": "no selection: every canonical gene of the Model7 panel, in canonical tensor order",
        "implementation": str(IMPLEMENTATION),
        "implementation_sha256": implementation_sha,
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "sampled_cells": int(manifest["sampled_cells"]),
        "sampled_recipes": int(manifest["sampled_recipes"]),
        "n_selected_genes": n_genes,
        "positions_path": str(positions_path),
        "positions_sha256": sha256_file(positions_path),
        "selected_genes_path": str(selected_path),
        "selected_genes_sha256": sha256_file(selected_path),
        "parameters": {**dict(manifest["parameters"]), "n_genes": n_genes},
        "policy": {
            "tier": a.tier_name,
            "panel_policy": "all_canonical_genes_no_floor",
            "tensor_order": "canonical_gene_panel_order",
            "min_detected_cells": 0,
            "min_measured_cells": 0,
            "tier_independent": True,
            "carries_genes_the_parent_ladder_rejected": rejected,
            "genes_never_detected_in_the_sampled_cells": never_detected,
            "why": "the width sweep asked for every gene; the floors that define eligibility are "
                   "exactly what this panel is meant to drop, so the panel is the gene panel itself",
        },
        "parent_panel_ladder": {
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "binding_sha256": manifest["bindings"]["binding_sha256"],
            "schema_version": "pbisc_sdd.panel_ladder.v2",
            "tier": None,
            "n_eligible_genes": int(manifest["n_eligible_genes"]),
        },
    }
    adapter_path = out / "hvg_selection_adapter.v1.json"
    adapter_path.write_text(json.dumps(adapter, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"genes                : {n_genes:,} (parent ladder kept {manifest['n_eligible_genes']:,})")
    print(f"never detected       : {never_detected:,} of the {rejected:,} the ladder rejected")
    print(f"positions            : {positions_path}  {adapter['positions_sha256'][:12]}")
    print(f"adapter              : {adapter_path}  {sha256_file(adapter_path)[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
