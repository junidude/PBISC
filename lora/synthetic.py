"""Create five synthetic paired support samples for a CPU test of the clinical training workflow."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from huggingface_hub import hf_hub_download
from support import COUNTS_PER_CELL, K_COND


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="a new directory")
    p.add_argument("--model", type=Path, help="optional direct local model bundle")
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output directory")
    panel = (
        a.model / "gene_panel.npz"
        if a.model
        else hf_hub_download(
            "junidude14/PBISC",
            "variants/methods-6k-1x-e16-ema/gene_panel.npz",
            revision="f9e173a6bf554436fd7932955c3af6987a283041",
        )
    )
    with np.load(panel, allow_pickle=False) as f:
        full = f["full_gene_ids"].astype(str)
        genes = f["gene_ids"].astype(str)
        pos = f["gene_positions"]
    rng = np.random.default_rng(201)
    ids = np.array([f"example-{i}" for i in range(5)])
    bulk = np.zeros((5, len(full)), dtype=np.float32)
    bulk[:, pos[:75]] = rng.integers(1, 150, size=(5, 75))
    bulk *= (K_COND * COUNTS_PER_CELL / bulk.sum(axis=1, dtype=np.float64))[:, None]
    x = sparse.coo_matrix(
        (rng.integers(1, 7, size=160), (np.repeat(range(20), 8), rng.integers(0, 75, size=160))),
        shape=(20, len(genes)),
    ).tocsr()
    obs = pd.DataFrame(
        {
            "sample_id": np.repeat(ids, 4),
            "donor_id": np.repeat([f"synthetic-donor-{i}" for i in range(5)], 4),
        },
        index=[f"cell-{i}" for i in range(20)],
    )
    adata = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as td:
        out = Path(td) / "example"
        out.mkdir()
        adata.write_h5ad(out / "cells.h5ad")
        np.savez_compressed(
            out / "support.npz",
            gene_ids=full,
            sample_ids=ids,
            bulk_counts=bulk,
            bulk_measurement_fraction=np.ones_like(bulk),
            output_availability_mask=np.ones_like(bulk, dtype=bool),
            recipe_k=np.full(5, K_COND),
        )
        if a.output.exists():
            raise FileExistsError(a.output)
        out.rename(a.output)
    print(a.output)


if __name__ == "__main__":
    main()
