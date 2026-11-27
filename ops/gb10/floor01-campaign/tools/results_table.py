#!/usr/bin/env python3
"""Collect the campaign's scores into one table the user can read on return.

The panels differ only in how many genes the model emits; the architecture, the data, the schedule,
the sampler and the read-out are identical, and every score is computed on the 1,006 genes every
panel contains (the benchmark panel intersected with the smallest one). The comparison therefore
isolates panel width.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

M8 = Path("/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion")
PLAN = M8 / "plans/floor01_campaign_20260923"
METRICS = M8 / "analysis/floor01_benchmark_20260923/metrics"
# the r2 ladder adds the 3K tier to the published one; the ranking is tier-independent, so 2K, 6K
# and p15K carry byte-identical positions and this file's statistics differ only by an in_tier_3k
# column (checked when the tier was published)
LADDER = M8 / "artifacts/panel_ladder_floor01_1m_20260924_r2"
# the panels are whatever the campaign has configs for, smallest first, so a new panel appears here
# as soon as it is configured rather than needing this file edited
TIERS = tuple((name, int(entry["n_genes"])) for name, entry in
              sorted(json.loads((PLAN / "configs/INDEX.json").read_text()).items(),
                     key=lambda kv: int(kv[1]["n_genes"])))


def newest_tidy() -> Path | None:
    cands = list(METRICS.glob("summary_tidy*.csv"))
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def val_loss(tier: str) -> float | None:
    h = M8 / f"runs/f01_{tier}_1x_seed20260627/history.json"
    if not h.is_file():
        return None
    try:
        rows = json.loads(h.read_text())["epochs"]
        return float(max(rows, key=lambda r: r["epoch"])["validation"]["loss"])
    except Exception:
        return None


def run_status(tier: str) -> dict | None:
    """The run's own status file. A panel trained on sj_server_2 writes it there, so fall back to
    reading it over ssh rather than reporting the panel as not started."""
    path = M8 / f"runs/f01_{tier}_1x_seed20260627/RUN_STATUS.json"
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    try:
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "spark-0110",
                              f"cat {path}"], capture_output=True, text=True, timeout=30)
        return json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None


def part_seconds(tier: str) -> float | None:
    """Mean wall time of the completed schedule parts, training plus validation."""
    h = M8 / f"runs/f01_{tier}_1x_seed20260627/history.json"
    if not h.is_file():
        return None
    try:
        rows = json.loads(h.read_text())["epochs"]
        secs = [float(r["train_seconds"]) + float(r.get("validation_seconds", 0.0)) for r in rows]
        return sum(secs) / len(secs) if secs else None
    except Exception:
        return None


def parts_done(tier: str) -> int:
    h = M8 / f"runs/f01_{tier}_1x_seed20260627/history.json"
    if not h.is_file():
        return 0
    try:
        return max(int(r["epoch"]) for r in json.loads(h.read_text())["epochs"])
    except Exception:
        return 0


def main() -> int:
    lines = ["# Panels reselected at a 0.1% detection floor", ""]
    n_common = len(json.loads((PLAN / "evaluation_manifest_common.json").read_text())["evaluation_gene_ids"])
    lines += [
        f"Held-out childhood SLE cohort, 42 donors, scored on the **{n_common:,} genes shared by all three "
        "panels** under one frozen scANVI annotator with a six-type gate. Every arm uses the 1x architecture "
        "(trunk 1024/1024/512/256, conditioning 512), the same data, seed, batch size, learning rate and "
        "16-part schedule, 50 deterministic DDIM steps, and the drawn support read-out (each gene sampled "
        "from its own predicted detection probability, no threshold).",
        "",
        "The panels come from the 1,048,576-cell selection pass re-ranked with the detection floor lowered "
        "from 1% to 0.1% of sampled cells. The published floor is relative, so it excluded every gene "
        "specific to a cell type rarer than 1% of PBMC at any sample size; the new floor admits them, and "
        "CLEC4C and LILRA4 enter at ranks 21 and 22 of 15,114.",
        "",
        "| panel | genes | parts done | val. loss | logFC r | top-50 DEG | comp. L1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tidy = newest_tidy()
    t = None
    if tidy is not None:
        t = pd.read_csv(tidy)
        t = t[(t.get("celltype_gate") == "common_celltype_gate")].drop_duplicates("method").set_index("method")
    for tier, n in TIERS:
        vl = val_loss(tier)
        done = parts_done(tier)
        m = f"diffusion_f01{tier}_e16"
        if t is not None and m in t.index:
            r = t.loc[m]
            score = f"{r.mean_logFC_pearson:.3f} | {int(r.total_top50_overlap)} | {r.composition_l1:.3f}"
        else:
            score = "— | — | —"
        lines.append(f"| {tier} | {n:,} | {done}/16 | "
                     f"{'—' if vl is None else f'{vl:.5f}'} | {score} |")
    if t is not None:
        lines += ["", "| baseline | logFC r | top-50 DEG | comp. L1 |", "|---|---:|---:|---:|"]
        for b in ("scSemiProfiler", "PBISC-VAE"):
            if b in t.index:
                r = t.loc[b]
                lines.append(f"| {b} | {r.mean_logFC_pearson:.3f} | {int(r.total_top50_overlap)} | "
                             f"{r.composition_l1:.3f} |")
        lines += ["", f"Source: `{tidy}`" if tidy else ""]
    else:
        lines += ["", "No metrics table yet; scoring has not finished."]

    # rare-population markers the new floor admits, as a check that the panels do what they were built for
    stats = pd.read_csv(LADDER / "full_gene_statistics.csv")
    lines += ["", "## Rare-population markers the published 1% floor excluded", "",
              "| gene | population | rank of 15,114 | smallest panel |", "|---|---|---:|---|"]
    for sym, pop in (("CLEC4C", "pDC"), ("LILRA4", "pDC"), ("CLEC9A", "cDC1"), ("CD34", "HSPC"),
                     ("KIT", "HSPC"), ("GATA2", "HSPC"), ("GP9", "platelet"), ("ALAS2", "erythroid"),
                     ("MS4A2", "basophil/mast")):
        row = stats[stats.gene_symbol == sym]
        if row.empty or not bool(row.iloc[0].eligible):
            lines.append(f"| {sym} | {pop} | — | still excluded |")
            continue
        row = row.iloc[0]
        tier = next((x for x, _ in TIERS if bool(row.get(f"in_tier_{x}", False))), "—")
        lines.append(f"| {sym} | {pop} | {int(row.eligible_rank):,} | {tier} |")

    # Status is read from each run's own RUN_STATUS.json rather than from the stage files, because a
    # stage file is written at the gate and not again while the trainer runs, so it reports the last
    # decision rather than the current one.
    lines += ["", "## Live status", "", "| panel | state | part | step | step/s | loss | min/part | hours left |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tier, _ in TIERS:
        d = run_status(tier)
        if d is None:
            lines.append(f"| {tier} | not started | — | — | — | — | — | — |")
            continue
        try:
            sps = float(d.get("steps_per_second") or 0.0)
            total = int(d.get("estimated_steps_in_epoch") or 0) * 16
            step = int(d.get("global_step") or 0)
            # steps_per_second is the average since the part started, and the last ~3% of a part run
            # slow while the loader drains and the checkpoint is written, so a rate-based estimate is
            # optimistic. Once a part has finished, its measured wall time is the better predictor.
            secs = part_seconds(tier)
            done = parts_done(tier)
            if secs and done:
                left = f"{secs * (16 - done) / 3600:.1f}"
            elif sps > 0 and total > step:
                left = f"{(total - step) / sps / 3600:.1f}"
            else:
                left = "—"
            lines.append(f"| {tier} | {d.get('status', '?')} | {d.get('epoch', '—')}/16 | {step:,} | "
                         f"{sps:.1f} | {float(d.get('latest_loss', float('nan'))):.4f} | "
                         f"{'—' if not secs else f'{secs/60:.1f}'} | {left} |")
        except Exception:
            lines.append(f"| {tier} | unreadable | — | — | — | — | — | — |")
    lines += ["", "A run whose file stops advancing is paused, not lost: the trainer checkpoints at "
                  "every schedule part, and the queue resumes it when the card is back under 65 C."]

    state = PLAN / "state"
    if state.is_dir():
        lines += ["", "## Queue stages", "", "| stage file | stage | restarts |", "|---|---|---:|"]
        for f in sorted(state.glob("*.json")):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            lines.append(f"| {f.stem} | {d.get('stage', d.get('status', '—'))} | {d.get('restarts', '—')} |")

    (PLAN / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
