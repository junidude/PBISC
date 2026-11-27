"""Redraw Figure 2a–q from published counts, gene lists and replicate-level metrics."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent

CONTEXTS = ("2K", "3K", "6K", "7K", "8K", "10K")
WIDTHS = ("1x", "ctx4x", "trunk4x", "4x")
SIZES = (2000, 3000, 6000, 7000, 8000, 10000)
PALETTE = ("#256199", "#678EB0", "#1587CB", "#68953F", "#C89041", "#916594")
CELL_TYPES = {
    "T": ("T cell", "#4C6E91"),
    "B": ("B cell", "#C98A4B"),
    "Mono": ("Monocyte", "#5E8C6A"),
    "NK": ("NK cell", "#8FB0CF"),
}
METRICS = {
    "d": ("logfc_r", "logFC correlation by cell type"),
    "e": ("DEG_recall", "DEG recall by cell type"),
    "f": ("comp_L1", "Composition L1"),
    "g": ("coverage", "Coverage"),
    "h": ("precision", "Precision"),
    "i": ("mmd2_bw1", "MMD²"),
    "j": ("E_N", "EN"),
    "k": ("logfc_r", "Mean logFC correlation"),
    "l": ("top50_overlap", "Summed top-50 overlap"),
    "m": ("comp_L1", "Composition L1"),
    "n": ("coverage", "Coverage"),
    "o": ("precision", "Precision"),
    "p": ("mmd2_bw1", "MMD²"),
    "q": ("E_N", "EN"),
}


def mark(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", fontsize=9)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=7, length=3)


def count_panels(axes, genes):
    g = genes.sort_values("rank").reset_index(drop=True)
    assert np.array_equal(g["rank"], np.arange(1, 20098)) and g.gene_id.is_unique
    tier = np.full(len(g), -1)
    fractions = {}
    parts = []
    total = int(g.raw_count_sum.sum())
    compositions = pd.read_csv(ROOT / "gene_panel_composition.csv").set_index("panel")
    for j in reversed(range(6)):
        name = CONTEXTS[j]
        selected = g[f"in_{name.lower()}"]
        meta = compositions.loc[name.lower()]
        ids = sorted(g.loc[selected, "gene_id"])
        checksum = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        assert len(ids) == SIZES[j] == meta.genes and checksum == meta.sorted_gene_ids_sha256
        parts.append((meta.genes - meta.literature_genes, meta.literature_genes))
        tier[selected] = j
        fractions[name] = (g.raw_count_sum * selected).cumsum() * 100 / total
    prevalence = 100 * g.detected_selections / g.measured_selections.replace(0, np.nan)
    a, b, c = axes
    for ax in (a, b):
        ax.axvspan(int(g.eligible.sum()), len(g), color="#F1F1F1", zorder=0)
        ax.set_xlabel("Training-corpus HVG rank", fontsize=7)
        ax.set_xticks([1, 5000, 10000, 15000, 20000], ["1", "5k", "10k", "15k", "20k"])
    for j, color in enumerate((*PALETTE, "#C5C5C5")):
        mask = tier == (j if j < 6 else -1)
        a.scatter(
            g["rank"][mask],
            prevalence[mask].clip(lower=0.001),
            s=0.72,
            c=color,
            linewidths=0,
            rasterized=True,
        )
    eligible = g.eligible
    a.plot(
        g["rank"][eligible],
        prevalence[eligible].rolling(501, center=True, min_periods=251).median(),
        color="#303030",
        lw=0.9,
    )
    a.set_yscale("log")
    a.set_ylim(0.0008, 130)
    a.set_ylabel("Measured cells with counts > 0 (%)", fontsize=7)
    mark(a, "a", "Detection prevalence")
    b.plot(
        g["rank"], 100 * g.raw_count_sum.cumsum() / total, "--", color="#333333", lw=1, label="All"
    )
    for j, name in enumerate(CONTEXTS):
        b.plot(g["rank"], fractions[name], lw=1.25, color=PALETTE[j], label=name)
    b.set_ylabel("Raw counts covered (%)", fontsize=7)
    b.legend(fontsize=6, ncol=2, frameon=False, loc="lower right")
    mark(b, "b", "Cumulative count coverage")
    part = np.array(parts[::-1]) / 1000
    c.bar(CONTEXTS, part[:, 0], color="#7093B1", label="HVG")
    c.bar(CONTEXTS, part[:, 1], bottom=part[:, 0], color="#CA9659", label="Literature")
    c.set_ylabel("Genes (thousands)", fontsize=7)
    c.legend(fontsize=6, frameon=False)
    mark(c, "c", "Gene-panel composition")
    return {
        "genes": len(g),
        "measured_zero": int(prevalence.isna().sum()),
        "below_floor": int((prevalence < 0.001).sum()),
        "coverage_percent": {name: float(fractions[name].iloc[-1]) for name in CONTEXTS},
        "hvg_and_literature": dict(zip(CONTEXTS, [list(map(int, x)) for x in parts[::-1]])),
    }


def scores(ax, letter, record, biology, quality):
    metric, title = METRICS[letter]
    context = letter < "k"
    family = "context" if context else "architecture"
    xs = CONTEXTS if context else WIDTHS
    count = 0
    series = CELL_TYPES if letter in "de" else {None: ("six_types", "#248BC1")}
    for ci, (tag, (cell, color)) in enumerate(series.items()):
        shift = (ci - 1.5) * 0.18 if tag else 0.0
        for i, name in enumerate(xs):
            key = str((tag, name)) if tag else name
            entry = record["groups"][key]
            if metric in quality.columns:
                values = quality[
                    (quality.family == family)
                    & (quality.config == name)
                    & (quality.method == "PBISC")
                ][metric].dropna()
            else:
                values = biology[
                    (biology.family == family)
                    & (biology.config == name)
                    & (biology.cell_type == cell)
                    & (biology.metric == metric)
                    & (biology.support == "bernoulli")
                ].value.dropna()
            raw = values.to_numpy()
            marks = np.array([v for v in entry["values"] if v is not None])
            np.testing.assert_allclose(np.sort(raw), np.sort(marks), rtol=1e-10, atol=1e-12)
            if not len(raw):
                continue
            mean = raw.mean()
            np.testing.assert_allclose(mean, entry["mean"])
            pos = i + shift
            count += len(raw)
            if len(raw) > 1:
                sd = raw.std(ddof=1)
                np.testing.assert_allclose(sd, entry["sd"])
                ax.errorbar(pos, mean, yerr=sd, color=color, lw=0.85, capsize=2, zorder=3)
            spread = 0.043 if tag else 0.16
            offsets = np.linspace(-spread, spread, len(raw)) if len(raw) > 1 else [0.0]
            ax.scatter(
                pos + np.array(offsets),
                raw,
                facecolors="white",
                edgecolors=color,
                s=10,
                linewidths=0.7,
                zorder=4,
            )
            ax.plot(pos, mean, "o", color=color, ms=3, zorder=5)
    for v, color in record["controls"]:
        ax.axhline(v, color="#" + color, ls="--", lw=0.85, zorder=0)
    old = record["axis_bounds"]
    axis = ax.get_ylim()
    ax.set_ylim(min(axis[0], old[0]), max(axis[1], old[1]))
    ax.set_xticks(
        range(len(xs)), xs if context else ("1×", "Ctx 4×", "Trunk 4×", "Both 4×"), rotation=0
    )
    ax.set_xlim(-0.55, len(xs) - 0.45)
    mark(ax, letter, title)
    return count


def draw(tables, output, audit_path):
    path = tables.file
    genes = pd.read_csv(path("gene_coverage/GENE_COUNT_SUMS.csv.gz"), compression="gzip")
    bio = pd.read_csv(path("gene_context_width/BIOLOGY_UNITS.csv"))
    quality = pd.read_csv(path("gene_context_width/SCORING_ROWS.csv"))
    panel_data = json.loads(path("gene_context_width/panel_values.json").read_text())["Figure 2"]
    assert set(panel_data) == set(METRICS)
    fig = plt.figure(figsize=(12.4, 13.8))
    grid = fig.add_gridspec(
        6,
        12,
        height_ratios=[1.1, 0.08, 0.85, 0.85, 0.08, 1.9],
        left=0.075,
        right=0.985,
        bottom=0.065,
        top=0.94,
        hspace=0.7,
        wspace=2.5,
    )
    top = [fig.add_subplot(grid[0, i : i + 4]) for i in range(0, 12, 4)]
    audit = count_panels(top, genes)

    def heading(slot, title, details):
        ax = fig.add_subplot(slot)
        ax.axis("off")
        ax.text(0, 0.92, title, weight="bold", fontsize=10, va="top")
        ax.text(0.29, 0.92, details, fontsize=8, va="top")

    heading(
        grid[1, :],
        "Gene-context study",
        "Fixed 1× width   ·   Output seeds per context: one at 2K and 3K, five at 6K–10K",
    )
    heading(
        grid[4, :],
        "Architecture study",
        "Fixed 6K gene panel   ·   Checkpoints at epochs 14, 15 and 16",
    )
    lower = grid[5, :].subgridspec(2, 12, hspace=0.48, wspace=2.5)
    axes = {
        **{k: fig.add_subplot(grid[2, 4 * i : 4 * i + 4]) for i, k in enumerate("def")},
        **{k: fig.add_subplot(grid[3, 3 * i : 3 * i + 3]) for i, k in enumerate("ghij")},
        **{k: fig.add_subplot(lower[0, 4 * i : 4 * i + 4]) for i, k in enumerate("klm")},
        **{k: fig.add_subplot(lower[1, 3 * i : 3 * i + 3]) for i, k in enumerate("nopq")},
    }
    audit["replicate_marks"] = {
        letter: scores(ax, letter, panel_data[letter], bio, quality) for letter, ax in axes.items()
    }
    axes["d"].legend(
        handles=[Patch(color=v[1], label=v[0]) for v in CELL_TYPES.values()],
        fontsize=6,
        ncol=2,
        frameon=False,
        loc="best",
    )
    fig.suptitle("Figure 2. Gene context and architecture", x=0.075, ha="left", weight="bold")
    fig.supxlabel(
        "Open circles: individual replicate    •    Filled circles and whiskers: mean ± sample SD    •    Dashed references: scSemiProfiler (green), disjoint Real halves (gray)",
        fontsize=8,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    if audit_path:
        audit_path.parent.mkdir(exist_ok=True, parents=True)
        audit_path.write_text(json.dumps(audit, indent=2) + "\n")
