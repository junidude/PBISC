"""Editable Figure 5n/o donor-level programme contrasts and Welch intervals."""

import marks as G
from pptx import Presentation
from pptx.util import Mm


def render(tests):
    H = 43.5
    INK, MUTED, THR = G.INK, G.MUTED, G.COLORS["threshold"]
    SHADE, RULE = G.mix(INK, 0.93), G.mix(INK, 0.78)
    SOURCES = [
        ("Real", "Real", G.COLORS["real"]),
        ("PBISC", "PBISC", G.COLORS["pbisc"]),
        ("scSemiProfiler", "scSemiProfiler", G.COLORS["scsemi"]),
    ]
    TYPES = [("T cell", "T"), ("B cell", "B"), ("Monocyte", "Mono"), ("NK cell", "NK")]
    SHORT = {"S100A8/A9/A12, MCEMP1, CD163, PLAC8": "S100A / MCEMP1 / CD163 / PLAC8"}
    PANELS = [
        ("n", "sepsis", 3.0, "Sepsis · signals reported by Ye et al. 2026"),
        ("o", "covid", 93.0, "COVID · signals reported by Stephenson et al. 2025"),
    ]
    XLIM, XT = (-6.4, 6.4), [-6, -4, -2, 0, 2, 4, 6]
    Y0, PITCH, LANE = 4.8, 4.3, 1.2
    AX_DX, AX_W = 42.5, 44.5
    NAME = "D101_fig5no_"
    assert tests[["ci_lo", "ci_hi"]].stack().between(*XLIM).all()

    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(183), Mm(H)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    for L, co, x0, title in PANELS:
        G.text(s, L, x0, 0.0, 3.5, 3.4, 10.0, INK, "l", name=f"D101_letter_{L}")
        G.text(
            s, title, x0 + 4.0, 0.0, 83.0, 3.4, 7.4, INK, "l", name=f"D101_title_{L}", wrap=False
        )
        sig = tests[(tests.cohort == co) & (tests.source == "Real")].copy()
        sig["ord"] = sig.cell_type.map({k: j for j, (k, _) in enumerate(TYPES)})
        sig = sig.sort_values(["ord", "signal_id"]).reset_index(drop=True)
        n = len(sig)
        assert n == 7
        ax = G.Ax(s, x0 + AX_DX, Y0, AX_W, n * PITCH, XLIM, (0, 1))
        for r, row in sig.iterrows():
            yt = Y0 + r * PITCH
            xa, xb = (
                (ax.X(0), ax.X(XLIM[1]))
                if row.published_direction > 0
                else (ax.X(XLIM[0]), ax.X(0))
            )
            G.rect(s, xa, yt + 0.3, xb - xa, PITCH - 0.6, SHADE, None, name=NAME + "published_side")
        G.line(s, ax.X(0), Y0, ax.X(0), Y0 + n * PITCH, THR, 0.5, "dash", name=NAME + "zero")
        prev = None
        for r, row in sig.iterrows():
            yt, yc = Y0 + r * PITCH, Y0 + (r + 0.5) * PITCH
            if row.cell_type != prev:
                k = int((sig.cell_type == row.cell_type).sum())
                if r:
                    G.line(s, x0, yt, x0 + AX_DX + AX_W, yt, RULE, 0.4, name=NAME + "group_rule")
                G.text(
                    s,
                    dict(TYPES)[row.cell_type],
                    x0,
                    yt + k * PITCH / 2 - 1.3,
                    8.0,
                    2.6,
                    5.8,
                    INK,
                    "l",
                    name=NAME + "celltype",
                    wrap=False,
                )
                prev = row.cell_type
            arrow = "↑" if row.published_direction > 0 else "↓"
            G.text(
                s,
                f"{SHORT.get(row.signal, row.signal)} {arrow}",
                x0 + 8.5,
                yc - 1.3,
                33.5,
                2.6,
                5.4,
                INK,
                "l",
                name=NAME + "label",
                wrap=False,
            )
            for j, (src, lab, col) in enumerate(SOURCES):
                yl = yc + (j - 1) * LANE
                t = tests[(tests.signal_id == row.signal_id) & (tests.source == src)].iloc[0]
                G.line(s, ax.X(t.ci_lo), yl, ax.X(t.ci_hi), yl, col, 0.9, name=NAME + "interval")
                sigf = bool(
                    t.p_welch < 0.05 and (t.effect_log2 > 0) == (row.published_direction > 0)
                )
                assert sigf == bool(
                    (t.ci_lo > 0 or t.ci_hi < 0)
                    and (t.effect_log2 > 0) == (row.published_direction > 0)
                )
                if sigf:
                    G.marker(
                        s,
                        "o",
                        ax.X(t.effect_log2),
                        yl,
                        1.15,
                        col,
                        None,
                        name=NAME + "effect_significant",
                    )
                else:
                    G.marker(
                        s,
                        "o",
                        ax.X(t.effect_log2),
                        yl,
                        1.05,
                        "FFFFFF",
                        col,
                        0.7,
                        name=NAME + "effect_not_significant",
                    )
        ax.xaxis(XT, label="log₂ FC (case − control)", lab_dy=3.3)
    y, x = 41.0, 20.0
    for src, lab, col in SOURCES:
        G.marker(s, "o", x, y + 1.2, 1.3, col, None, name=NAME + "key")
        G.text(s, lab, x + 1.4, y, 22, 2.4, 5.2, INK, "l", name=NAME + "key_text", wrap=False)
        x += 6.5 + 1.25 * len(lab)
    G.line(s, x, y + 1.2, x + 5.0, y + 1.2, MUTED, 0.9, name=NAME + "key")
    G.marker(s, "o", x + 2.5, y + 1.2, 1.15, MUTED, None, name=NAME + "key")
    G.text(
        s,
        "mean, 95% interval (P < 0.05)",
        x + 6.0,
        y,
        40,
        2.4,
        5.2,
        INK,
        "l",
        name=NAME + "key_text",
        wrap=False,
    )
    x += 44.5
    G.line(s, x, y + 1.2, x + 5.0, y + 1.2, MUTED, 0.9, name=NAME + "key")
    G.marker(s, "o", x + 2.5, y + 1.2, 1.05, "FFFFFF", MUTED, 0.7, name=NAME + "key")
    G.text(
        s, "not significant", x + 6.0, y, 20, 2.4, 5.2, INK, "l", name=NAME + "key_text", wrap=False
    )
    x += 25.5
    G.rect(s, x, y + 0.3, 4.0, 1.8, SHADE, None, name=NAME + "key")
    G.text(
        s,
        "side reported in the paper",
        x + 4.8,
        y,
        34,
        2.4,
        5.2,
        INK,
        "l",
        name=NAME + "key_text",
        wrap=False,
    )
    for sh in s.shapes:
        if sh.name.startswith("D92_"):
            sh.name = NAME + sh.name[4:]
        if sh.name.endswith(("xticklabel", "xlabel")):
            w = Mm(8.0) if sh.name.endswith("xticklabel") else Mm(AX_W)
            sh.left, sh.width = sh.left + (sh.width - w) // 2, w
    bottom = max((sh.top + sh.height) / 36000 for sh in s.shapes)
    assert (
        bottom <= H
        and min(sh.left for sh in s.shapes) >= 0
        and max(sh.left + sh.width for sh in s.shapes) <= prs.slide_width
    ), bottom
    return prs
