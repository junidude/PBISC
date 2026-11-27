"""Validate and index a support-only single-cell count matrix paired with measured bulk."""

from dataclasses import dataclass
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from scipy import sparse
from pbisc_sdd.experiment import load_external_bulk_conditions

K_COND = 1000
COUNTS_PER_CELL = 3869.603120208939


@dataclass
class Support:
    counts: sparse.csr_matrix
    starts: np.ndarray
    sizes: np.ndarray
    external: object

    def batch(self, size, rng):
        # The historical sampler draws pairs with replacement, then a cell uniformly per pair.
        rows = rng.integers(0, len(self.sizes), size=size)
        cell = self.starts[rows] + np.floor(rng.random(size) * self.sizes[rows]).astype(np.int64)
        return rows, self.counts[cell].toarray()


def read_support(pipe, bulk_path: Path, h5ad_path: Path, layer=None):
    with np.load(bulk_path, allow_pickle=False) as raw:
        if "sample_ids" not in raw:
            raise ValueError("Paired conditions require explicit sample_ids.")
        if not np.all(raw["recipe_k"] == K_COND):
            raise ValueError(f"The paired protocol requires recipe_k={K_COND}.")
        bulk = (
            raw["bulk_counts"]
            if "bulk_counts" in raw
            else np.expm1(raw["bulk_log1p"].astype(np.float64))
        )
        if not np.allclose(
            np.atleast_2d(bulk).sum(axis=1, dtype=np.float64),
            K_COND * COUNTS_PER_CELL,
            rtol=2e-5,
            atol=0,
        ):
            raise ValueError("Scale each bulk to the paired input depth with inference/prepare.py.")
    ext = load_external_bulk_conditions(
        bulk_path, pipe._streams(), default_cells_per_bulk=1, require_gene_ids=True
    )
    samples = pd.Index(ext.sample_ids.astype(str))
    genes = pd.Index(pipe.gene_ids.astype(str))
    if not samples.is_unique or not len(samples):
        raise ValueError("Expected one uniquely named bulk row per support pair.")
    ad = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        ids = ad.obs[["sample_id", "donor_id"]].copy()
        if ids.isna().any().any():
            raise ValueError("Every cell needs both support sample_id and donor_id.")
        ids = ids.astype(str)
        pairs = ids.drop_duplicates()
        if (
            (ids == "").any().any()
            or not pairs.sample_id.is_unique
            or not pairs.donor_id.is_unique
            or set(pairs.sample_id) != set(samples)
        ):
            raise ValueError(
                "Provide exactly one matched support sample per distinct donor, with the same sample IDs as the bulk."
            )
        labels = samples.get_indexer(ids.sample_id)
        order = np.argsort(labels, kind="stable")
        sizes = np.bincount(labels, minlength=len(samples))
        starts = np.r_[0, sizes.cumsum()[:-1]]
        index = pd.Index(ad.var_names.astype(str))
        if not index.is_unique:
            raise ValueError("Single-cell gene IDs must be unique.")
        source = index.get_indexer(genes)
        present = source >= 0
        measured = ext.output_availability_mask.astype(bool)
        if (~present & measured.any(axis=0)).any():
            raise ValueError(
                "A gene marked output-available is missing from the single-cell gene axis."
            )
        x = ad.layers[layer] if layer else ad.X
        # Backed access: only a bounded row block is materialized at a time. Keep the full reference sparse.
        pieces = []
        for start in range(0, len(ids), 512):
            block = sparse.csr_matrix(x[start : start + 512])[:, source[present]].tocoo()
            values = block.data
            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or not np.array_equal(values, np.floor(values))
            ):
                raise ValueError(
                    "Single-cell targets must be non-negative, finite raw integer counts."
                )
            cols = np.flatnonzero(present)[block.col]
            if np.any((values > 0) & ~measured[labels[start + block.row], cols]):
                raise ValueError(
                    "A positive single-cell count is marked unmeasured for its sample."
                )
            pieces.append(
                sparse.csr_matrix(
                    (values.astype(np.float32), (block.row, cols)),
                    shape=(block.shape[0], len(genes)),
                )
            )
        result = sparse.vstack(pieces, format="csr")[order]
        result.sum_duplicates()
        result.eliminate_zeros()
        if not result.nnz:
            raise ValueError("The support cells contain no counts on the model panel.")
        return Support(result, starts, sizes, ext)
    finally:
        ad.file.close()
