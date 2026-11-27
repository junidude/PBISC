"""Bulk-only cohorts in Figures 5 and 6."""

import matplotlib.pyplot as plt
import numpy as np
from plots import CELL_COLORS, COLORS, intervals, name, page, panel

COHORTS = ["sepsis", "covid"]


def broad(tables, pdf):
    depth = tables.read("rare_depth/DEPTH_CURVES.csv").query("kind == 'density_pct_per_bin'")
    composition = tables.read("bulk_composition/group_composition.csv")
    mixing = tables.read("bulk_composition/ilisi_comparison.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for axs, cohort, letters in zip(axes, COHORTS, ["gjl", "ikl"]):
        for method, d in depth[depth.cohort.eq(cohort)].groupby("source"):
            axs[0].plot(d.umi, d.value, color=COLORS[method], label=method)
        axs[0].set_xscale("symlog", linthresh=1)
        axs[0].set_xlabel("UMI per cell")
        panel(axs[0], letters[0], cohort.title() + " RNA depth", "Cells per released bin (%)")
        axs[0].legend(fontsize=7, frameon=False)
        d = composition[composition.cohort.eq(cohort)]
        fractions = d.pivot(
            index=["condition", "source"], columns="cell_type", values="mean_donor_fraction"
        )
        np.testing.assert_allclose(fractions.sum(axis=1), 1)
        fractions[list(CELL_COLORS)].plot.bar(
            stacked=True, ax=axs[1], rot=28, color=list(CELL_COLORS.values())
        )
        axs[1].set_xticklabels([f"{c}\n{s}" for c, s in fractions.index], fontsize=7)
        axs[1].set_xlabel("")
        panel(axs[1], letters[1], cohort.title() + " composition", "Mean donor fraction")
        axs[1].legend(
            fontsize=6, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32)
        )
        d = mixing[mixing.cohort.eq(cohort)]
        names = [name(m) for m in d.method]
        axs[2].bar(
            names,
            d.mean_seed_median_iLISI,
            yerr=d.SD_seed_median_iLISI,
            color=[COLORS[m] for m in names],
            capsize=3,
        )
        axs[2].axhline(1, color="#555", ls="--", lw=0.7)
        axs[2].tick_params(axis="x", labelrotation=20)
        panel(axs[2], letters[2], cohort.title() + " integration", "Pre-PCA iLISI")
    page(pdf, fig, "Figure 5 · Bulk-only populations")

    data = tables.read("bulk_programs/signal_tests.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for ax, cohort, letter in zip(axes, COHORTS, "no"):
        d = data[data.cohort.eq(cohort)].copy()
        d["lineage_program"] = d.cell_type + " · " + d.signal
        intervals(ax, d, "lineage_program", "source", "effect_log2", "ci_lo", "ci_hi")
        ax.axvline(0, lw=0.8, color="#999")
        ax.set_xlabel("Case − control programme effect (log₂), 95% CI")
        panel(ax, letter, cohort.title() + " published programmes")
    page(pdf, fig, "Figure 5 · Disease programmes")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained", sharex=True)
    for axs, cohort, letter in zip(axes, COHORTS, "pq"):
        for ax, (typ, method) in zip(
            axs, [(c, m) for c in ["Tcell", "Bcell"] for m in ["Real", "PBISC"]]
        ):
            d = tables.read(f"bulk_gene_tests/deg_{cohort}_{typ}_{method}.csv.gz").dropna(
                subset=["logFC", "q"]
            )
            d = d.sort_values("deg")
            ax.scatter(
                d.logFC,
                -np.log10(d.q.clip(lower=np.finfo(float).tiny)),
                s=2,
                linewidths=0,
                color=np.where(d.deg.astype(bool), COLORS[method], "#c8ced1"),
                rasterized=True,
            )
            ax.axhline(-np.log10(0.05), ls="--", lw=0.6, color="#697078")
            ax.set_xlabel("Disease log₂ fold change")
            panel(ax, letter, f"{cohort.title()} · {typ} · {method}", "−log₁₀ BH q")
    page(pdf, fig, "Figure 5 · T- and B-cell gene tests")

    data = tables.read("bulk_gene_tests/F1_deg_fidelity.csv")
    auroc = tables.read("bulk_rare/DEG_FIDELITY_RECOMPUTED.csv").rename(
        columns={"cell_type": "celltype", "AUROC": "recalculated_auroc"}
    )
    d = data.merge(
        auroc[["cohort", "celltype", "source", "recalculated_auroc"]],
        on=["cohort", "celltype", "source"],
        validate="one_to_one",
    )
    assert len(d) == 16
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    d["cohort_cell"] = d.cohort.str.title() + " · " + d.celltype
    for ax, (letter, col, title) in zip(
        axes,
        [
            ("r", "r", "Unpaired logFC r"),
            ("s", "recall_fixed", "DEG recall"),
            ("t", "recalculated_auroc", "Real-DEG ranking AUROC"),
        ],
    ):
        intervals(ax, d, "cohort_cell", "source", col)
        panel(ax, letter, title)
    page(pdf, fig, "Figure 5 · Gene-level agreement")


def rare(tables, pdf):
    data = tables.read("bulk_rare/rare_parent_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
    for ax, cohort, letter in zip(axes, COHORTS, "ab"):
        sub = data[
            data.cohort.eq(cohort)
            & data.group.eq("cases")
            & data.source.isin(["Real B", "PBISC", "scSemiProfiler"])
        ]
        np.testing.assert_allclose(
            sub.pooled_pct, 100 * sub.n_target / sub.n_parent.replace(0, np.nan), equal_nan=True
        )
        intervals(ax, sub, "state", "source", "pooled_pct")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("Target cells within parent lineage (%)")
        panel(ax, letter, cohort.title() + " rare populations")
    page(pdf, fig, "Figure 6 · Case-cell abundance")
    d = tables.read("bulk_rare/SIMILARITY_SUMMARY.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, cohort, letter in zip(axes, COHORTS, "ef"):
        sub = d[d.cohort.eq(cohort)].sort_values("state_order")
        intervals(ax, sub, "state", "source", "median", "q25", "q75")
        ax.set_xlabel("Same-state Pearson r · median and quartiles")
        panel(ax, letter, cohort.title() + " expression similarity")
    page(pdf, fig, "Figure 6 · Rare-state profiles relative to observed cells")
