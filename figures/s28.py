"""Recreate Supplementary Figure 28 from the 72 released rank and budget measurements."""

import argparse
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import marks as K
import numpy as np
import pandas as pd
from figure_inputs import Tables
from pptx import Presentation
from pptx.util import Mm

TITLE = "Supplementary Figure 28. LoRA rank across paired-reference budgets"
RANKS = (4, 16, 64)
BUDGETS = ("5", "20", "all")
PARAMETERS = {4: 324056, 16: 1296224, 64: 5184896}
COLORS = {4: K.MUTED, 16: K.COLORS["pbisc"], 64: "9A6328"}
MARKERS = {4: "D", 16: "o", 64: "s"}
HISTORY = "Historical five-fold cross-validation · ceiling counts · 1,500 generated cells per held-out donor"


def text(slide, s, x, y, w, h=4, size=7, color=K.INK, align="l", name="text"):
    return K.text(slide, s, x, y, w, h, size, color, align, name="S28_" + name, wrap=False)


def line(slide, x1, y1, x2, y2, color=K.INK, width=0.65, name="line"):
    return K.line(slide, x1, y1, x2, y2, color, width, name="S28_" + name)


def mark(slide, rank, x, y):
    return K.marker(
        slide,
        MARKERS[rank],
        x,
        y,
        1.65,
        COLORS[rank] if rank == 16 else "FFFFFF",
        COLORS[rank],
        0.8,
        name=f"S28_rank{rank}_point",
    )


def axis(scores, step):
    lo = float(scores.min())
    hi = float(scores.max())
    first = math.floor((lo - 0.18 * step) / step) * step
    last = math.ceil((hi + 0.18 * step) / step) * step
    # Every axis has at least three labeled intervals and room for its end markers.
    if last - first < 2.9 * step:
        last = first + 3 * step
    first = max(0, first)
    padding = 0.13 * step
    ticks = np.arange(first, last + step / 2, step)
    return (max(0.0, first - padding), last + padding), ticks


def render(v):
    prs = Presentation()
    prs.slide_width = Mm(183)
    prs.slide_height = Mm(164)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, TITLE, 3, 1.3, 177, 5.7, 10.8, name="title")
    text(s, HISTORY, 3, 8, 176, 3.7, 6.6, K.MUTED)
    for idx, rank in enumerate(RANKS):
        x = 3 + idx * 26
        line(s, x, 16, x + 6, 16, COLORS[rank], 0.8)
        mark(s, rank, x + 3, 16)
        text(s, f"Rank {rank}", x + 7.5, 14.15, 16, 3.7, 7, COLORS[rank])
    configs = [
        ("a", "immicro", "comp_l1", "Composition L1 ↓", 0, 28),
        ("b", "immicro", "coverage", "Cell coverage ↑", 1, 28),
        ("c", "immicro", "precision", "Cell precision ↑", 2, 28),
        ("d", "ye2026_sepsis", "comp_l1", "Composition L1 ↓", 0, 74),
        ("e", "ye2026_sepsis", "coverage", "Cell coverage ↑", 1, 74),
        ("f", "ye2026_sepsis", "precision", "Cell precision ↑", 2, 74),
        ("g", "ye2026_sepsis", "logfc_r", "Disease logFC r ↑", 0, 114),
        ("h", "ye2026_sepsis", "deg", "Top-50 DEG overlap ↑", 1, 114),
    ]
    text(s, "ImMicro  ·  107 donors", 3, 22, 112, 4, 8.3)
    text(s, "Sepsis  ·  82 donors", 3, 68, 112, 4, 8.3)
    drawn = []
    for panel, cohort, metric, label, col, top in configs:
        subset = v[(v.dataset == cohort) & (v.metric == metric)]
        domain = (
            v[v.metric == metric].value if metric in ["coverage", "precision"] else subset.value
        )
        delta = float(domain.max() - domain.min())
        if metric == "deg":
            possible = (2, 5, 10, 20)
        else:
            possible = (0.005, 0.01, 0.02, 0.025, 0.04, 0.05, 0.1, 0.2)
        step = next((x for x in possible if delta / x <= 4), possible[-1])
        (low, high), ticks = axis(domain, step)
        x0 = 3 + 60 * col
        left, right = x0 + 9.2, x0 + 54.2
        x = np.linspace(left + 4, right - 4, 3)
        up, bottom = top + 8, top + 30.7
        axis_y = K.Ax(s, left, up, right - left, bottom - up, (0, 1), (low, high))
        K.letter(s, panel, x0, top, label)
        line(s, left, up, left, bottom)
        line(s, left, bottom, right, bottom)
        for tick in ticks:
            y = axis_y.Y(tick)
            line(s, left - 0.65, y, left, y, width=0.55)
            text(s, f"{tick:g}", x0 - 0.4, y - 1.6, 8, 3, 6.2, align="r", name="tick")
        for i, pos in enumerate(x):
            line(s, pos, bottom, pos, bottom + 0.7, width=0.55)
            text(
                s,
                ("5", "20", "All")[i],
                pos - 5,
                bottom + 1.1,
                10,
                3.2,
                6.5,
                align="c",
                name="budget",
            )
        for rank in RANKS:
            xs = x + {4: -0.8, 16: 0, 64: 0.8}[rank]
            ss = subset[subset["rank"] == rank].set_index("pairs")
            ys = []
            for i, b in enumerate(BUDGETS):
                val = float(ss.loc[b, "value"])
                assert low <= val <= high
                ys.append(axis_y.Y(val))
                drawn.append((cohort, rank, b, metric, val))
            for j in (0, 1):
                line(s, xs[j], ys[j], xs[j + 1], ys[j + 1], COLORS[rank], 0.78, "series")
            for xx, yy in zip(xs, ys):
                mark(s, rank, xx, yy)
    K.letter(s, "i", 123, 114, "Trainable parameters")
    for idx, rank in enumerate(RANKS):
        y = 124 + idx * 7
        mark(s, rank, 125, y + 1.6)
        text(s, f"Rank {rank}", 128.5, y - 0.65, 15, 4.3, 7)
        text(s, f"{PARAMETERS[rank]:,}", 144, y - 0.65, 28, 4.3, 7.7, COLORS[rank], align="r")
    text(
        s,
        "Training pairs per fold: 5, 20 or all available pairs (78–79 in ImMicro; 58–59 in sepsis).",
        3,
        156,
        177,
        4.4,
        6.8,
        K.MUTED,
    )
    assert len(drawn) == 72 and set(drawn) == {
        (r.dataset, r.rank, r.pairs, r.metric, r.value) for r in v.itertuples(index=False)
    }
    return prs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output PPTX or PDF; PDF requires LibreOffice"
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--csv", type=Path, help="Optional local copy of rank_ceiling_scores.csv")
    args = parser.parse_args()
    if args.output.suffix not in (".pdf", ".pptx"):
        parser.error("--output must have extension .pptx or .pdf")
    scores = (
        pd.read_csv(args.csv)
        if args.csv
        else Tables(args.cache_dir).read("lora_rank/rank_ceiling_scores.csv")
    )
    keys = ["dataset", "rank", "pairs", "metric"]
    scores["pairs"] = scores["pairs"].astype(str)
    if (
        len(scores) != 72
        or scores.duplicated(keys).any()
        or scores[keys + ["value"]].isna().any().any()
    ):
        raise ValueError("Expected 72 unique complete rank comparisons")
    doc = render(scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".pptx":
        doc.save(args.output)
    else:
        with TemporaryDirectory() as td:
            directory = Path(td)
            slide = directory / "SupplementaryFigure28.pptx"
            doc.save(slide)
            subprocess.run(
                [
                    "libreoffice",
                    "-env:UserInstallation=" + (directory / "lo_profile").as_uri(),
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    td,
                    str(slide),
                ],
                check=True,
                capture_output=True,
                timeout=900,
            )
            shutil.copyfile(slide.with_suffix(".pdf"), args.output)


if __name__ == "__main__":
    main()
