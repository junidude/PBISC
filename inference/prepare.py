"""Align a bulk count table to the 20,097-gene input and apply clinical input-depth scaling."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from workflow import BASE_VARIANT, COUNTS_PER_CELL, RECIPE_K, model_file, new_output


def read_counts(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
    if len(header) < 2 or header[0] != "gene_id":
        raise ValueError("Expected a TSV with gene_id followed by one column per sample")
    if any(not name.strip() for name in header) or len(header) != len(set(header)):
        raise ValueError("Each sample column needs a unique, nonempty name")
    table = pd.read_csv(path, sep="\t", index_col="gene_id", encoding="utf-8-sig")
    if table.index.hasnans or table.index.has_duplicates:
        raise ValueError("Use one row per unversioned Ensembl gene ID")
    values = table.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Bulk counts must be finite and non-negative")
    return table


def prepare(table, panel, output_genes):
    with np.load(panel, allow_pickle=False) as genes:
        axis = genes["full_gene_ids"].astype(str)
        model_ids = genes["gene_ids"].astype(str)
    if axis.shape != (20097,) or len(set(axis)) != len(axis) or not set(model_ids) <= set(axis):
        raise ValueError("Invalid canonical PBISC gene panel")
    present = np.isin(axis, table.index)
    aligned = table.reindex(axis, fill_value=0).to_numpy(dtype=np.float64).T
    totals = aligned.sum(axis=1)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Every sample needs positive count mass on the canonical axis")
    if output_genes is None:
        available = np.isin(axis, model_ids)
    else:
        ids = set(output_genes.read_text(encoding="utf-8").split())
        available = np.isin(axis, list(ids))
        if not ids.intersection(model_ids):
            raise ValueError("No output assay gene matches the modeled panel")
    scaled = (aligned * (RECIPE_K * COUNTS_PER_CELL / totals[:, None])).astype(np.float32)
    sample_ids = np.asarray(table.columns, dtype=str)
    print(f"Matched {present.sum()} of {len(table)} input genes; {len(sample_ids)} sample(s)")
    return dict(
        gene_ids=axis,
        sample_ids=sample_ids,
        bulk_counts=scaled,
        bulk_measurement_fraction=present[None, :].astype(np.float32),
        output_availability_mask=available[None, :],
        recipe_k=np.full(len(totals), RECIPE_K),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", required=True, type=Path, help="TSV or TSV.GZ, genes in rows")
    parser.add_argument(
        "--output-genes",
        type=Path,
        help="Target assay gene IDs, one per line (default: all model genes)",
    )
    parser.add_argument(
        "--gene-panel", type=Path, help="A local bundle's gene_panel.npz (default: pinned HF base)"
    )
    parser.add_argument("--output", required=True, type=Path, help="New aligned condition NPZ")
    args = parser.parse_args()
    panel = args.gene_panel or model_file(f"variants/{BASE_VARIANT}/gene_panel.npz")
    arrays = prepare(read_counts(args.bulk), panel, args.output_genes)
    with new_output(args.output) as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    main()
