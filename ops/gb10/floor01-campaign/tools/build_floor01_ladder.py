#!/usr/bin/env python3
"""Publish a 2K / 6K / 15,114 panel ladder from the 1,048,576-cell statistics at a 0.1% floor.

The published ladder keeps a gene only when it is detected in at least 1% of the sampled cells.
That threshold is relative, so it scales with the sample and can never admit a gene expressed only
in a cell type rarer than 1% of PBMC: plasmacytoid dendritic cells, cDC1, haematopoietic
progenitors, neutrophil granule, erythroid and platelet programmes are all excluded at any sample
size (Supplementary analysis, 2026-09-22).  Lowering the floor to 0.1% admits them, and because a
gene that is off in 99.5% of cells and strongly on in 0.5% has an extreme dispersion, they rank
near the top: CLEC4C 21st and LILRA4 22nd of 15,114.

Nothing is re-sampled.  The 1,048,576-cell pass already saved its sufficient statistics and its
exact recipe/cell provenance, so this script rebuilds the statistics object from that artifact,
substitutes the floor, and calls the same sealed ladder builder and publisher.  The ranking kernel,
the mean-bin standardization and the tier-as-prefix rule are unchanged.

Usage:
  build_floor01_ladder.py --source <1M artifact dir> --output-dir <new artifact dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from pbisc_sdd.panel_ladder import (  # noqa: E402
    TrainPanelStatistics,
    TrainSelectionProvenance,
    _build_model7_data_module,
    bind_model7_implementation,
    build_production_panel_ladder,
    build_sufficient_statistics_binding,
    publish_panel_ladder,
    train_only_leakage_audit,
    _provenance_hashes,
)

DEFAULT_MODEL7_ROOT = PROJECT_ROOT.parent / "model_7_no_annotation_sh_hwang"
FLOOR_FRACTION = 0.001          # 0.1% of sampled cells
MEASURED_FRACTION = 0.10        # unchanged
TIER_SIZES = {"2k": 2_000, "6k": 6_000, "p15k": 15_114}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="the 1,048,576-cell ladder artifact")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model7-root", type=Path, default=DEFAULT_MODEL7_ROOT)
    p.add_argument("--floor-fraction", type=float, default=FLOOR_FRACTION)
    p.add_argument("--tier-sizes", default=None,
                   help="comma-separated name=size list, e.g. '2k=2000,3k=3000,6k=6000,p15k=15114'. "
                        "The ranking is tier-independent, so adding a tier leaves the others "
                        "bit-identical; the default is the published ladder.")
    a = p.parse_args(argv)

    tier_sizes = dict(TIER_SIZES)
    if a.tier_sizes:
        tier_sizes = {}
        for item in a.tier_sizes.split(","):
            name, _, size = item.partition("=")
            if not name.strip() or not size.strip().isdigit():
                raise SystemExit(f"--tier-sizes: cannot read '{item}'")
            tier_sizes[name.strip()] = int(size)

    src = a.source.expanduser().resolve()
    manifest = json.loads((src / "manifest.json").read_text())
    params = manifest["parameters"]
    sampled_cells = int(params["recipes"]) * int(params["cells_per_recipe"])
    mean_bins = int(params["mean_bins"])

    S = src / "sufficient_statistics"
    value_sum = np.load(S / "value_sum.npy")
    value_square_sum = np.load(S / "value_square_sum.npy")
    measured_cells = np.load(S / "measured_cells.npy")
    detected_cells = np.load(S / "detected_cells.npy")

    recipes = pd.read_csv(src / "ordered_train_recipes.csv")
    references = pd.read_csv(src / "sampled_cell_references.csv")
    if len(references) != sampled_cells:
        raise SystemExit(f"{src}: {len(references)} cell references for {sampled_cells} sampled cells")
    provenance = TrainSelectionProvenance(ordered_train_recipes=recipes,
                                          sampled_cell_references=references)
    recipe_sha256, reference_sha256 = _provenance_hashes(provenance)

    data_module = _build_model7_data_module(Path(a.model7_root).expanduser().resolve())
    gene_panel = data_module.gene_panel
    corpus_fingerprint = str(data_module.corpus_fingerprint)
    if corpus_fingerprint != manifest["corpus_fingerprint"]:
        raise SystemExit("the live corpus fingerprint differs from the source artifact")
    model7_implementation = bind_model7_implementation(data_module)

    min_measured_cells = max(16, int(MEASURED_FRACTION * sampled_cells))
    min_detected_cells = max(20, int(a.floor_fraction * sampled_cells))
    print(f"sampled cells       : {sampled_cells:,}")
    print(f"measured floor      : {min_measured_cells:,}  ({MEASURED_FRACTION:.0%}, unchanged)")
    print(f"detected floor      : {min_detected_cells:,}  ({a.floor_fraction:.1%}, was "
          f"{max(20, int(0.01 * sampled_cells)):,} at 1%)")
    print(f"tiers               : {tier_sizes}")

    binding = build_sufficient_statistics_binding(
        value_sum=value_sum, value_square_sum=value_square_sum,
        measured_cells=measured_cells, detected_cells=detected_cells,
        sampled_cells=sampled_cells, sampled_recipes=len(recipes),
        corpus_fingerprint=corpus_fingerprint,
        min_measured_cells=min_measured_cells, min_detected_cells=min_detected_cells,
        mean_bins=mean_bins,
        collection_parameters={
            "recipes": int(params["recipes"]),
            "cells_per_recipe": int(params["cells_per_recipe"]),
            "seed": int(params["seed"]),
            "target_sum": float(params["target_sum"]),
            "mean_bins": mean_bins,
        },
    )
    audit = train_only_leakage_audit(
        evidence={
            "collector": "pbisc_sdd.panel_ladder.collect_train_panel_statistics",
            "split_manifest_requests": ["train"],
            "heldout_recipe_rows": 0,
            "sampling_passes": 1,
            "stable_sample_order": "recipe order then RNG-chosen order within recipe",
            "note": "statistics reused verbatim from the 1,048,576-cell pass; only the "
                    "detection floor differs, and the floor enters after the statistics",
            "reused_from": str(src),
        },
        ordered_recipe_ids_sha256=recipe_sha256,
        sampled_cell_refs_sha256=reference_sha256,
        sufficient_statistics_sha256=str(binding["binding_sha256"]),
        model7_implementation_sha256=str(model7_implementation["bundle_sha256"]),
    )

    statistics = TrainPanelStatistics(
        value_sum=value_sum, value_square_sum=value_square_sum,
        measured_cells=measured_cells, detected_cells=detected_cells,
        sampled_cells=sampled_cells, sampled_recipes=len(recipes),
        corpus_fingerprint=corpus_fingerprint, gene_panel=gene_panel,
        leakage_audit=audit, provenance=provenance,
        min_measured_cells=min_measured_cells, min_detected_cells=min_detected_cells,
        mean_bins=mean_bins, sufficient_statistics_binding=binding,
        model7_implementation=model7_implementation,
    )
    ladder = build_production_panel_ladder(statistics, tier_sizes=tier_sizes)
    eligible = int(ladder.full_ranking.eligible.sum())
    print(f"eligible genes      : {eligible:,}")
    if eligible < max(tier_sizes.values()):
        raise SystemExit(f"only {eligible:,} genes are eligible; the largest tier needs "
                         f"{max(tier_sizes.values()):,}")

    published = publish_panel_ladder(
        a.output_dir, ladder, gene_panel,
        parameters={
            "model7_root": str(Path(a.model7_root).expanduser().resolve()),
            "recipes": int(params["recipes"]),
            "cells_per_recipe": int(params["cells_per_recipe"]),
            "mean_bins": mean_bins,
            "target_sum": float(params["target_sum"]),
            "seed": int(params["seed"]),
            "tier_sizes": dict(tier_sizes),
            "min_measured_cells": min_measured_cells,
            "min_detected_cells": min_detected_cells,
            "detection_floor_fraction": float(a.floor_fraction),
            "statistics_reused_from": str(src),
        },
        legacy_replay_artifacts={},
    )
    print(f"production_ready    : {published.get('production_ready')}")
    print(f"published to        : {a.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
