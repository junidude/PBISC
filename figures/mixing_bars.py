"""Editable post-Harmony iLISI bars from the four released comparison means."""

import marks as G

OX = 2801847 / 36000
BAR_EDGE_PT = 0.4


def line(s, x1, y1, x2, y2, *a, **kw):
    return G.line(s, x1 + OX, y1, x2 + OX, y2, *a, **kw)


def text(s, label, x, y, *a, **kw):
    return G.text(s, label, x + OX, y, *a, **kw)


def rect(s, x, y, *a, **kw):
    return G.rect(s, x + OX, y, *a, **kw)


def value_text(slide, v, cx, ytop, ybase, colour_inside, name):
    """Rotated value label: inside the bar top (white) when the bar is tall enough, otherwise above it (ink)."""
    s = f"{v:.2f}"
    w, h = 4.63, 2.12
    inside = (ybase - ytop) >= w + 0.8
    cy = ytop + 0.4 + w / 2 if inside else ytop - 0.4 - w / 2
    sh = text(
        slide,
        s,
        cx - w / 2,
        cy - h / 2,
        w,
        h,
        5.0,
        "FFFFFF" if inside else G.INK,
        "c",
        rot=270,
        name=name,
        wrap=False,
    )
    return sh


def panel(
    slide,
    x0,
    y0,
    w,
    h,
    items,
    ymax=2.0,
    ticks=(0, 1, 2),
    bar_w=4.2,
    name="D92_ilisi",
    label_size=5.6,
    cat_dy=0.9,
):
    """Draw the four released means on the post-Harmony iLISI axis."""
    ax = G.Ax(slide, x0 + OX, y0, w, h, (0, len(items)), (0, ymax))
    # y axis with ticks
    line(slide, x0, y0, x0, y0 + h, G.INK, G.AXIS_PT, name=f"{name}_yaxis")
    for t in ticks:
        y = ax.Y(t)
        line(slide, x0 - G.TICK_MM, y, x0, y, G.INK, G.TICK_PT, name=f"{name}_ytick")
        text(
            slide,
            G.fmt_tick(t),
            x0 - G.TICK_MM - 6.4,
            y - 1.2,
            6.0,
            2.4,
            G.TICKLABEL_PT,
            G.INK,
            "r",
            name=f"{name}_yticklabel",
        )
    line(slide, x0, y0 + h, x0 + w, y0 + h, G.INK, G.AXIS_PT, name=f"{name}_xaxis")
    # no-mixing threshold
    y1 = ax.Y(1.0)
    line(
        slide,
        x0,
        y1,
        x0 + w,
        y1,
        G.COLORS["threshold"],
        G.THRESHOLD_PT,
        dash="dash",
        name=f"{name}_threshold",
    )
    for i, it in enumerate(items):
        cx = ax.X(i + 0.5) - OX
        ytop, ybase = ax.Y(it["mean"]), ax.Y(0)
        rect(
            slide,
            cx - bar_w / 2,
            ytop,
            bar_w,
            ybase - ytop,
            it["colour"],
            G.INK,
            BAR_EDGE_PT,
            name=f"{name}_bar",
        )
        value_text(slide, it["mean"], cx, ytop, ybase, it["colour"], name=f"{name}_value")
        line(slide, cx, y0 + h, cx, y0 + h + G.TICK_MM, G.INK, G.TICK_PT, name=f"{name}_xtick")
        text(
            slide,
            it["label"],
            cx - 7,
            y0 + h + G.TICK_MM + cat_dy - 0.6,
            14,
            2.4,
            label_size,
            G.INK,
            "c",
            name=f"{name}_xticklabel",
        )
    return ax
