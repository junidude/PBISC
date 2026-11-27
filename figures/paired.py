"""Paired-reference data of Figures 3 and 4."""

import matplotlib.pyplot as plt
import numpy as np
from plots import CELL_COLORS, COLORS, name, page, panel


def profiles(axes, genes, histogram, composition, cohort, letters):
    chosen = "OOF" if cohort == "ImMicro" else "mean3"
    selected = genes[genes.cohort.eq(cohort) & genes.draw.eq(chosen)]
    for method, g in selected.groupby("method", sort=False):
        g = g.sort_values("real_rank")
        label = name(method)
        # Medians within consecutive rank bins retain the gene order of the original display.
        chunk = g.groupby(np.arange(len(g)) // 35).agg(
            rank=("real_rank", "mean"), umi=("mean_donor_balanced", "median")
        )
        axes[0].plot(
            chunk["rank"], np.log10(1 + chunk.umi), lw=1.2, color=COLORS[label], label=label
        )
    panel(axes[0], letters[0], f"{cohort} gene profile", "log₁₀(1 + mean UMI)")
    axes[0].set_xlabel("Gene rank in Real · 35-gene bins")
    axes[0].legend(fontsize=7, frameon=False)

    sub = histogram[histogram.cohort.eq(cohort)].copy()
    bins = np.linspace(0, np.log10(1 + sub.umi.max()) + 0.001, 65)
    for method, grp in sub.groupby("method", sort=False):
        # Each draw's histogram already has unit probability. Equal draw weights.
        weights = grp.probability_donor_balanced / grp.draw.nunique()
        freq, _ = np.histogram(np.log10(1 + grp.umi), bins, weights=weights)
        np.testing.assert_allclose(freq.sum(), 1, atol=2e-7)
        axes[1].stairs(freq / np.diff(bins), bins, color=COLORS[name(method)], label=name(method))
    panel(axes[1], letters[1], f"{cohort} RNA depth", "Donor-balanced density")
    axes[1].set_xlabel("log₁₀(1 + UMI per cell)")

    sub = composition[composition.cohort.eq(cohort) & composition.draw.eq(chosen)]
    pivot = sub.pivot(index="method", columns="cell_type", values="fraction_donor_balanced")
    np.testing.assert_allclose(pivot.sum(axis=1), 1)
    pivot.index = [name(i) for i in pivot.index]
    pivot = pivot.reindex([x for x in COLORS if x in pivot.index])
    pivot[["T cell", "B cell", "Monocyte", "NK cell", "DC", "Other"]].plot.bar(
        ax=axes[2],
        stacked=True,
        rot=20,
        color=list(CELL_COLORS.values()),
    )
    panel(axes[2], letters[2], f"{cohort} cell composition", "Donor-balanced fraction")
    axes[2].set_xlabel("")
    axes[2].legend(
        ncol=3, fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28)
    )


def mixing(ax, data, lbl, cohort=None):
    if cohort:
        data = data[data.cohort.eq(cohort)]
        value, sd = "mean_ref_median_iLISI", "SD_ref_medians"
    else:
        value, sd = "mean_iLISI", "SD_query_medians"
    labs = [name(v) for v in data.comparison]
    ax.bar(labs, data[value], yerr=data[sd], color=[COLORS[v] for v in labs], capsize=3)
    ax.axhline(1, ls="--", lw=0.7, color="#666666")
    ax.tick_params(axis="x", labelrotation=20)
    panel(ax, lbl, (cohort or "ImMicro") + " source mixing", "iLISI, mean ± SD")


def draw(fig_no, tables, pdf):
    genes = tables.read("paired_observed_generated/gene_means.csv.gz")
    hist = tables.read("paired_observed_generated/weighted_umi_hist.csv.gz")
    comp = tables.read("paired_observed_generated/composition.csv")
    if fig_no == 3:
        fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        profiles(ax.flat[:3], genes, hist, comp, "ImMicro", "def")
        mixing(ax[1, 1], tables.read("paired_integration/figure3_summary.csv"), "g")
        page(pdf, fig, "Figure 3 · Held-out ImMicro profiles")
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        d = tables.read("reconstruction/n4000_metrics.csv").query("cohort == 'immicro'")
        metrics = [
            ("k", "comp_l1", "Composition L1"),
            ("l", "coverage", "Cell coverage"),
            ("m", "pb_r_median", "Median pseudobulk Pearson r"),
            ("n", "precision", "Cell precision"),
        ]
        for ax, (letter, col, title) in zip(axes.flat, metrics):
            for j, arm in enumerate(["lora", "pairedcal", "scsemi"]):
                sub = d[d.arm.eq(arm)]
                summary = sub.groupby("n")[col].agg(["mean", "std", "count"])
                assert summary["count"].tolist() == [5] * 4
                x = np.arange(4) + (j - 1) * 0.10
                ax.errorbar(
                    x,
                    summary["mean"],
                    summary["std"],
                    capsize=2,
                    fmt="o-",
                    color=COLORS[name(arm)],
                    label=name(arm),
                )
                for xx, (_, group) in zip(x, sub.groupby("n")):
                    ax.scatter(
                        np.repeat(xx, len(group)),
                        group[col],
                        s=8,
                        alpha=0.4,
                        color=COLORS[name(arm)],
                    )
            panel(ax, letter, title)
            ax.set_xticks(range(4), [5, 10, 20, 40])
            ax.set_xlabel("Paired reference donors")
        axes[0, 0].legend(fontsize=7, frameon=False)
        page(pdf, fig, "Figure 3 · Reference budgets across five folds")
    else:
        fig, ax = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
        for axes, cohort, letters in zip(ax, ["Sepsis", "COVID"], ["fgj", "hik"]):
            profiles(axes, genes, hist, comp, cohort, letters)
        page(pdf, fig, "Figure 4 · Paired disease cohorts, three reference selections")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
        data = tables.read("paired_integration/figure4_summary.csv")
        for ax, cohort, letter in zip(axes, ["Sepsis", "COVID"], "lm"):
            mixing(ax, data, letter, cohort)
        page(pdf, fig, "Figure 4 · Source mixing before integration")

        data = tables.read("reconstruction/paired_common_metrics_96.csv")
        data = data[data.cohort.isin(["ye2026_sepsis", "imperial_eskd"])].copy()
        data["cohort_cell"] = (
            data.cohort.map({"ye2026_sepsis": "Sepsis", "imperial_eskd": "COVID"})
            + " · "
            + data.celltype
        )
        metrics = [
            ("common_voom_coefficient_r_estimable", "Paired logFC r"),
            ("common_reference_DEG_recall", "DEG recall"),
            ("common_reference_DEG_precision", "DEG precision"),
            ("common_reference_DEG_F1", "DEG F1"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        categories = [
            f"{co} · {ct}"
            for co in ["Sepsis", "COVID"]
            for ct in ["T cell", "B cell", "Monocyte", "NK cell"]
        ]
        for ax, (col, title) in zip(axes.flat, metrics):
            for offset, (arm, grp) in zip([-0.14, 0.14], data.groupby("arm", sort=True)):
                color = COLORS[name(arm)]
                for x, cat in enumerate(categories):
                    vals = grp.loc[grp.cohort_cell.eq(cat), col].dropna()
                    if not len(vals):
                        continue
                    ax.scatter(
                        np.full(len(vals), x + offset),
                        vals,
                        facecolors="none",
                        edgecolors=color,
                        s=17,
                    )
                    ax.errorbar(
                        x + offset,
                        vals.mean(),
                        yerr=vals.std(ddof=1) if len(vals) > 1 else None,
                        color=color,
                        fmt="o",
                        ms=3,
                        capsize=2,
                        label=name(arm) if x == 0 else None,
                    )
            ax.set_xticks(range(len(categories)), categories, rotation=35, ha="right", fontsize=7)
            panel(ax, "n", title)
            ax.legend(frameon=False, fontsize=7)
        page(pdf, fig, "Figure 4 · Disease effects in the common eligible samples")
