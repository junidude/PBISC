"""Build the train-only panel ladder from a restored, fingerprint-bound dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .portable import _within


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipes", type=int, default=256)
    parser.add_argument("--cells-per-recipe", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--mean-bins", type=int, default=20)
    parser.add_argument("--target-sum", type=float, default=10000.0)
    args = parser.parse_args(argv)
    root = args.dataset_root.expanduser().resolve()
    relocation = json.loads((root / "relocation.json").read_text())
    if relocation.get("schema_version") != "pbisc.dataset_relocation.v1":
        raise ValueError("unsupported relocation schema")
    options = {key: str(_within(root, relocation["relative_roots"][key])) for key in (
        "source_root", "base_source_root", "index_root", "gene_panel_path")}
    options["relocation_manifest"] = str(root / "relocation.json")
    from pbisc_sdd.panel_ladder import DEFAULT_TIER_SIZES, select_train_panel_ladder, publish_panel_ladder
    ladder, panel = select_train_panel_ladder(data_config=options, recipes=args.recipes,
        cells_per_recipe=args.cells_per_recipe, seed=args.seed, mean_bins=args.mean_bins,
        target_sum=args.target_sum, tier_sizes=DEFAULT_TIER_SIZES)
    parameters = {"recipes": args.recipes, "cells_per_recipe": args.cells_per_recipe,
                  "seed": args.seed, "mean_bins": args.mean_bins, "target_sum": args.target_sum,
                  "tier_sizes": dict(DEFAULT_TIER_SIZES)}
    manifest = publish_panel_ladder(args.output_dir, ladder, panel, parameters=parameters)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
