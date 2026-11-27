"""Editable Figure 1d/e rings using the released population counts."""

import csv

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Pt

SOURCES = {
    "d": ("training_condition_counts.csv", "condition", 3836428),
    "e": ("training_celltype_counts.csv", "celltype", 33141380),
}
SHORT = {
    "ACPA+ at risk of RA": "ACPA+ at risk",
    "Post-COVID-19": "Post-COVID",
    "Progenitor cell": "Progenitor",
}
INK, MUTED = "242424", "526371"


def records(panel, tables):
    filename, key, total = SOURCES[panel]
    path = tables.file("corpus/" + filename)
    with path.open(newline="") as stream:
        rows = [
            (SHORT.get(row[key], row[key]), int(row["n_cells"]), row["color"].lstrip("#"))
            for row in csv.DictReader(stream)
            if row[key] != "Healthy"
        ]
    assert sum(row[1] for row in rows) == total and len(rows) == 11
    return sorted(rows, key=lambda row: -row[1])


def draw(slide, tables):
    x0, y0 = 0, -Pt(476)

    def pos(x, y):
        return x0 + Pt(x), y0 + Pt(y)

    def clean(shape):
        for e in shape._element.xpath(".//a:effectRef"):
            e.set("idx", "0")
        return shape

    def txt(name, string, x, y, w, h, size, align=PP_ALIGN.LEFT, color=INK):
        shape = slide.shapes.add_textbox(*pos(x, y), Pt(w), Pt(h))
        shape.name = name
        tf = shape.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = align
        p.space_after = p.space_before = Pt(0)
        r = p.add_run()
        r.text = string
        r.font.name = "Arial"
        r.font.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor.from_string(color)
        return clean(shape)

    for panel, left, description in [
        ("d", 8.5, "3,836,428 disease / at-risk cells"),
        ("e", 137.0, "33,141,380 training cells"),
    ]:
        rows = records(panel, tables)
        total = SOURCES[panel][2]
        txt(
            f"F1_{panel}_title",
            f"{panel}   " + ("Clinical diversity" if panel == "d" else "Cell-type diversity"),
            left,
            477,
            125,
            11,
            7.2,
        )
        labels = [f"{100 * n / total:.{1 if 100 * n / total >= 1 else 2}f}" for _, n, _ in rows]
        txt(f"F1_{panel}_population", description, left + 2.5, 490, 124.0, 10, 6.3, color=MUTED)
        diameter = 50
        top = 535
        cumulative = 0
        for i, ((name, n, color), percent) in enumerate(zip(rows, labels)):
            start = round(21600000 * cumulative / total)
            cumulative += n
            end = round(21600000 * cumulative / total)
            arc = slide.shapes.add_shape(
                MSO_SHAPE.BLOCK_ARC, *pos(left + 1, top), Pt(diameter), Pt(diameter)
            )
            arc.name = f"F1_{panel}_ring_{i:02}"
            # DrawingML angles are in 1/60000 of a degree; zero points to the right.
            arc.adjustments[0] = ((start - 5400000) % 21600000) / 100000
            arc.adjustments[1] = ((end - 5400000) % 21600000) / 100000
            arc.adjustments[2] = 0.180
            arc.fill.solid()
            arc.fill.fore_color.rgb = RGBColor.from_string(color)
            arc.line.fill.background()
            clean(arc)
            yy = 505 + i * 10
            sw = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, *pos(left + 54, yy + 2.35), Pt(4.25), Pt(4.25)
            )
            sw.name = f"F1_{panel}_swatch_{i:02}"
            sw.fill.solid()
            sw.fill.fore_color.rgb = RGBColor.from_string(color)
            sw.line.fill.background()
            clean(sw)
            txt(f"F1_{panel}_label_{i:02}", name, left + 60, yy, 41.9, 9, 6.15)
            txt(
                f"F1_{panel}_pct_{i:02}", percent + "%", left + 104, yy, 20, 9, 6.15, PP_ALIGN.RIGHT
            )
