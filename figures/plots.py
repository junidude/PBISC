"""Plotting primitives for the public numerical redrawings."""

import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "Real": "#64717A",
    "PBISC": "#137BB6",
    "Input calibration": "#BC792D",
    "scSemiProfiler": "#4F855D",
    "Real–Real": "#596875",
}
CELL_COLORS = {
    "T cell": "#496E8B",
    "B cell": "#C88743",
    "Monocyte": "#548267",
    "NK cell": "#8AACCA",
    "DC": "#AAC594",
    "Other": "#999999",
}
NAMES = {
    "PBISCwithLoRA": "PBISC",
    "PBISCwithinputcalibration": "Input calibration",
    "scSemi": "scSemiProfiler",
    "lora": "PBISC",
    "scsemi": "scSemiProfiler",
    "pairedcal": "Input calibration",
    "real_real": "Real–Real",
    "real_B": "Real–Real",
    "Real B": "Real",
}


def name(raw):
    return NAMES.get(raw, raw)


def page(pdf, fig, heading):
    fig.suptitle(heading, fontsize=15, fontweight="bold", x=0.05, ha="left")
    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def panel(ax, letter, title, ylabel=""):
    ax.set_title(f"{letter}   {title}", loc="left", weight="bold", fontsize=10)
    ax.set_ylabel(ylabel)
    ax.spines[["right", "top"]].set_visible(False)


def intervals(ax, data, category, group, value, lo=None, hi=None, order=None):
    """Draw point estimates and available intervals in aligned categorical rows."""
    categories = list(order) if order is not None else list(dict.fromkeys(data[category]))
    groups = list(dict.fromkeys(data[group]))
    y = np.arange(len(categories))
    for raw, offset in zip(
        groups, np.linspace(-0.23, 0.23, len(groups)) if len(groups) > 1 else [0]
    ):
        x = data.loc[data[group].eq(raw)].set_index(category).reindex(categories)
        yy = y + offset
        color = COLORS.get(name(raw), "#336883")
        if lo:
            ax.hlines(yy, x[lo], x[hi], color=color, lw=1.1)
        ax.scatter(x[value], yy, color=color, label=name(raw), s=19, zorder=3)
    ax.set_yticks(y, categories)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=7, loc="best")
