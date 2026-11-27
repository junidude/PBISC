"""Render a numbered main figure or all seven from the pinned public paper data."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import bulk
import clinical
import corpus
import matplotlib.pyplot as plt
import native
import paired
from figure_inputs import LOCK, Tables
from matplotlib.backends.backend_pdf import PdfPages


def build(number, out, data, companion_points=False):
    output = out / f"Figure{number}.pdf"
    if number == 2:
        from gene_context import draw

        # Figure 2 has its own statistical plot style.
        with plt.rc_context(matplotlib.rcParamsDefault):
            draw(data, output, out / "Figure2-checks.json")
        return
    with PdfPages(output) as pdf:
        if number == 1:
            corpus.draw(data, pdf)
        elif number in (3, 4):
            paired.draw(number, data, pdf)
        elif number == 5:
            bulk.broad(data, pdf)
        elif number == 6:
            bulk.rare(data, pdf)
        elif number == 7:
            clinical.draw(data, pdf, companion_points)
    native.export(number, out, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", default="all", choices=["all", *map(str, range(1, 8))])
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--cache-dir", type=Path, help="Optional Hugging Face download cache")
    parser.add_argument(
        "--companion-points",
        action="store_true",
        help="For Figure 7, use the original pinned public companion visits to show individual points. Default: released group medians.",
    )
    args = parser.parse_args()
    if args.companion_points and args.figure not in ("all", "7"):
        parser.error("--companion-points applies only to Figure 7")
    numbers = range(1, 8) if args.figure == "all" else [int(args.figure)]
    data = Tables(args.cache_dir)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Promote finished PDFs only. A failed download or assertion leaves prior outputs intact.
    with TemporaryDirectory(dir=args.output_dir) as directory:
        stage = Path(directory)
        for number in numbers:
            print(f"Rendering Figure {number}", flush=True)
            build(number, stage, data, args.companion_points)
        report = {
            "figures": list(numbers),
            "companion_points": args.companion_points,
            "dataset": LOCK["repo"],
            "revision": LOCK["revision"],
            "inputs": data.used,
            "outputs": sorted(p.name for p in stage.iterdir()),
        }
        (stage / f"inputs-{args.figure}.json").write_text(json.dumps(report, indent=2) + "\n")
        for p in stage.iterdir():
            os.replace(p, args.output_dir / p.name)


if __name__ == "__main__":
    main()
