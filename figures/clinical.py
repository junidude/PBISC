"""Draw-day severity, last-draw mortality and external validation in Figure 7."""

import matplotlib.pyplot as plt
import numpy as np
from plots import COLORS, page, panel

CLINICAL = {
    "B_ASC_dividing": "Dividing ASC",
    "HSPC": "HSPC",
    "CD16mono_C1": "CD16 mono C1",
    "T g/d": "γδ T",
    "T CD8 CM": "T CD8 CM",
}
TARGETS = {"severity": list(CLINICAL), "death": ["CD16mono_C1", "T g/d", "HSPC"]}
DISPLAY = {"severity": "Normal-score change per WHO grade", "death": "AUC for death"}


def plot_forest(ax, d, order, title, letter, endpoint):
    d = d.set_index("feature").reindex(order)
    y = np.arange(len(d))
    ax.axvline(0 if endpoint == "severity" else 0.5, color="#888", lw=0.8, ls="--")
    ax.hlines(y, d.ci_low, d.ci_high, color=COLORS["PBISC"])
    ax.scatter(d.effect, y, color=COLORS["PBISC"], s=24, zorder=3)
    labels = [CLINICAL.get(f, f) for f in d.index]
    if "q43" in d:
        labels = [f"{label}  (q={q:.3g})" for label, q in zip(labels, d.q43)]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(DISPLAY[endpoint] + " · 95% CI")
    panel(ax, letter, title)


def draw(tables, pdf, companion_points=False):
    import pandas as pd

    screen = tables.read("clinical/discovery_screen.csv")
    counts = screen.loc[screen.endpoint.eq("death"), ["n_patients", "n_deaths"]].drop_duplicates()
    assert len(counts) == 1
    n, deaths = counts.iloc[0]
    points = None
    if companion_points:
        from clinical_statistics import visits_with_scores

        points = visits_with_scores(tables)[2]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    src = (
        tables.read("clinical/draw_day_counts.csv")
        .pivot(index="WHO_temp_severity", columns="source", values="draws")
        .reindex(["mild", "moderate", "severe", "critical"])
    )
    assert src.sum().sum() == 276 and (n, deaths) == (66, 11)
    src[["Real", "PBISC"]].plot.bar(
        ax=axes[0], stacked=True, rot=0, color=[COLORS["Real"], COLORS["PBISC"]]
    )
    axes[0].set_xlabel("")
    axes[0].legend(frameon=False)
    panel(axes[0], "b", "WHO grade at draw", "Samples")
    axes[1].bar(["Survived", "Died"], [n - deaths, deaths], color="#5C7187")
    panel(axes[1], "b", "Last eligible draw · combined sources", "Patients")
    page(pdf, fig, "Figure 7 · 276 acute draws from 66 patients")
    assert len(screen) == 86 and screen[screen.selected].groupby("endpoint").size().to_dict() == {
        "death": 3,
        "severity": 18,
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, (endpoint, letter) in zip(axes, [("severity", "c"), ("death", "d")]):
        data = screen[screen.endpoint.eq(endpoint)]
        plot_forest(
            ax, data, TARGETS[endpoint], endpoint.title() + " · combined sources", letter, endpoint
        )
    page(pdf, fig, "Figure 7 · ESKD associations")

    if companion_points:
        draw_individual_points(points, pdf)
    else:
        draw_group_medians(tables, pdf)
    external = tables.read("clinical/primary_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.6), layout="constrained")
    for ax, (ep, letter) in zip(axes, [("severity", "k"), ("death", "l")]):
        subset = external[external.endpoint.eq(ep)].sort_values("discovery_q43")
        # Blank estimates correspond to candidates with no available direct match.
        plot_forest(ax, subset, subset.feature.tolist(), "Direct validation · " + ep, letter, ep)
        for y, r in enumerate(subset.itertuples()):
            label = f"k={int(r.k)}" + (f", q={r.q:.3g}" if pd.notna(r.q) else ", unavailable")
            ax.text(1.02, y, label, transform=ax.get_yaxis_transform(), fontsize=7, va="center")
    page(pdf, fig, "Figure 7 · External cohort estimates")


def draw_group_medians(tables, pdf):
    for endpoint, letters, fname in [
        ("severity", ["e", "f1", "f2", "g1", "g2"], "severity_group_medians.csv"),
        ("death", ["h", "i", "j"], "mortality_group_medians.csv"),
    ]:
        rows = tables.read("clinical/" + fname)
        tick = ["mild", "moderate", "severe", "critical"] if endpoint == "severity" else [0, 1]
        field = "WHO_temp_severity" if endpoint == "severity" else "fatal"
        feats = TARGETS[endpoint]
        assert rows.n_patients.min() >= 3
        fig, axes = plt.subplots(
            1, len(feats), figsize=(3 * len(feats), 3.6), layout="constrained", sharey=True
        )
        for ax, feat, letter in zip(axes, feats, letters):
            for source, marker, offset in [("Real", "D", -0.08), ("PBISC", "o", 0.08)]:
                d = (
                    rows[rows.feature.eq(feat) & rows.source.eq(source)]
                    .set_index(field)
                    .reindex(tick)
                )
                ax.scatter(
                    np.arange(len(tick)) + offset,
                    d.median_normal_score,
                    s=35,
                    marker=marker,
                    color=COLORS[source],
                    label=source,
                )
            ax.set_xticks(
                range(len(tick)),
                ["Mild", "Mod.", "Sev.", "Crit."]
                if endpoint == "severity"
                else ["Survived", "Died"],
            )
            ax.set_xlim(-0.5, len(tick) - 0.5)
            panel(ax, letter, CLINICAL[feat])
        axes[0].set_ylabel("Median within-source normal score")
        axes[0].legend(frameon=False, fontsize=7)
        page(
            pdf,
            fig,
            "Figure 7 · "
            + ("Draw-day WHO groups" if endpoint == "severity" else "Last-draw outcome groups")
            + " · medians for groups with ≥3 patients",
        )


def draw_individual_points(points, pdf):
    rng = np.random.default_rng(20261120)
    for endpoint, letters in [
        ("severity", ["e", "f1", "f2", "g1", "g2"]),
        ("death", ["h", "i", "j"]),
    ]:
        feats = TARGETS[endpoint]
        fig, axes = plt.subplots(
            1, len(feats), figsize=(3 * len(feats), 3.8), layout="constrained", sharey=True
        )
        group = "temp_severity_ord" if endpoint == "severity" else "fatal"
        tick = ["Mild", "Mod.", "Sev.", "Crit."] if endpoint == "severity" else ["Survived", "Died"]
        for ax, feat, letter in zip(axes, feats, letters):
            sub = points[endpoint][points[endpoint].feature.eq(feat)]
            assert len(sub) == (276 if endpoint == "severity" else 66)
            for lab, mark in [("Real", "D"), ("PBISC", "o")]:
                ds = sub[sub.source.eq(lab)]
                ax.scatter(
                    ds[group] + rng.uniform(-0.19, 0.19, len(ds)),
                    ds.normal_score,
                    s=8,
                    c=COLORS[lab],
                    marker=mark,
                    alpha=0.45,
                    linewidths=0,
                    label=lab,
                    rasterized=True,
                )
            med = sub.groupby(group).normal_score.median()
            ax.hlines(med, med.index - 0.25, med.index + 0.25, color="#222", lw=1.6)
            ax.set_xticks(range(len(tick)), tick, rotation=18)
            panel(ax, letter, CLINICAL[feat])
        axes[0].set_ylabel("Within-source normal score")
        axes[0].legend(frameon=False, fontsize=7)
        page(
            pdf,
            fig,
            "Figure 7 · "
            + (
                "All draws by concurrent severity"
                if endpoint == "severity"
                else "Last draw per patient by recorded outcome"
            ),
        )
