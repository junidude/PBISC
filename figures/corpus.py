"""Training corpus and stored denoising trajectory, Figure 1."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plots import page, panel


def draw(tables, pdf):
    ds = tables.read("corpus/corpus_datasets.csv")
    cond = tables.read("corpus/training_condition_counts.csv")
    types = tables.read("corpus/training_celltype_counts.csv")
    splits = ds[["train_cells", "val_cells", "test_cells"]].sum()
    assert (
        len(ds) == 22
        and splits.sum() == 41395184
        and cond.n_cells.sum() == types.n_cells.sum() == 33141380
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    healthy = int(cond.loc[cond.condition.eq("Healthy"), "n_cells"].sum())
    axes[0, 0].barh(
        ["Healthy", "Disease / at risk"],
        np.array([healthy, cond.n_cells.sum() - healthy]) / 1e6,
        color=["#8A9CAD", "#AD8092"],
    )
    panel(axes[0, 0], "c", "33,141,380 training cells · 22 datasets")
    axes[0, 0].set_xlabel("Training cells (millions)")
    for ax, d, category, letter, title in [
        (
            axes[0, 1],
            cond[cond.condition.ne("Healthy")],
            "condition",
            "d",
            "Clinical composition of disease / at-risk cells",
        ),
        (axes[1, 0], types, "celltype", "e", "Cell types among all training cells"),
    ]:
        d = d.sort_values("n_cells")
        ax.barh(d[category], 100 * d.n_cells / d.n_cells.sum(), color=d.color)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("Cells (%)")
        panel(ax, letter, title)
    axes[1, 1].bar(
        ["Train", "Validation", "Test"], splits / 1e6, color=["#137BB6", "#88A8BA", "#B5C8D3"]
    )
    panel(axes[1, 1], "f", "Source-cell allocation", "Cells (millions)")
    page(pdf, fig, "Figure 1 · Corpus composition")

    generated = tables.read("trajectory/generated_pca_bins.csv")
    observed = tables.read("trajectory/reference_pca_bins.csv")
    steps = [0, 17, 33, 50]
    assert (
        generated.groupby("step").cells.sum().reindex(steps).tolist() == [4096] * 4
        and observed.cells.sum() == 4362
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    for ax, step in zip([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]], steps):
        for color, d in [("#7E858C", observed), ("#137BB6", generated[generated.step.eq(step)])]:
            d = d.groupby(["pc1_bin_lower", "pc2_bin_lower"], as_index=False).cells.sum()
            ax.scatter(
                d.pc1_bin_lower + 0.25,
                d.pc2_bin_lower + 0.25,
                s=1 + 8 * np.log1p(d.cells),
                alpha=0.42,
                color=color,
                linewidth=0,
            )
        ax.set_xlabel("PC1")
        panel(ax, "g", f"Step {step}" + (" · Gaussian noise" if step == 0 else ""), "PC2")
    axes[0, 0].legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=color, label=label)
            for color, label in [("#7E858C", "Observed"), ("#137BB6", "Generated")]
        ],
        frameon=False,
        fontsize=8,
    )
    page(pdf, fig, "Figure 1 · PCA density from the released 0.5-unit bins")
