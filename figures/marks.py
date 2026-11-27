"""PowerPoint primitives for the three editable result panels. Coordinates are in millimetres."""

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Mm, Pt

EMU = 36000
COLORS = {
    "real": "6A6D73",
    "pbisc": "168FE5",
    "scsemi": "009E73",
    "input_calibration": "E69F00",
    "ink": "222222",
    "muted": "69737C",
    "threshold": "8A929A",
}
INK, MUTED = COLORS["ink"], COLORS["muted"]
AXIS_PT, TICK_MM, TICK_PT, LABEL_PT, TICKLABEL_PT, THRESHOLD_PT = 0.8, 0.7, 0.6, 6.0, 5.6, 0.5


def mix(c, f, to="FFFFFF"):
    """Blend hex colour c toward `to` (f=0 keeps c, f=1 gives `to`)."""
    a = [int(c[i : i + 2], 16) for i in (0, 2, 4)]
    b = [int(to[i : i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(x + (y - x) * f):02X}" for x, y in zip(a, b))


def _plain(sh):
    for e in sh._element.xpath(".//a:effectRef"):
        e.set("idx", "0")


def line(slide, x1, y1, x2, y2, color=INK, width=0.7, dash=None, name="D75_line"):
    sh = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    sh.line.color.rgb = RGBColor.from_string(color)
    sh.line.width = Pt(width)
    if dash:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE

        sh.line.dash_style = {
            "dash": MSO_LINE_DASH_STYLE.DASH,
            "dot": MSO_LINE_DASH_STYLE.ROUND_DOT,
        }[dash]
    sh.name = name
    _plain(sh)
    return sh


def rect(slide, x, y, w, h, fill, edge=None, width=0.5, rounded=False, name="D75_rect"):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h)
    )
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        sh.fill.background()
    if edge:
        sh.line.color.rgb = RGBColor.from_string(edge)
        sh.line.width = Pt(width)
    else:
        sh.line.fill.background()
    if rounded:
        sh.adjustments[0] = 0.12
    sh.name = name
    _plain(sh)
    sh.shadow.inherit = False
    return sh


def mm(v):
    return Emu(round(v * EMU))


def text(
    slide,
    s,
    x,
    y,
    w,
    h=2.6,
    size=5.6,
    color=INK,
    align="l",
    anchor="m",
    rot=0,
    name="D92_text",
    wrap=True,
):
    """Bold Arial text box; (x, y) top-left of the box; anchor m = vertically centred in the box."""
    sh = slide.shapes.add_textbox(mm(x), mm(y), mm(w), mm(h))
    sh.name = name
    tf = sh.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = wrap
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[
        anchor
    ]
    for k, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.space_before = p.space_after = Pt(0)
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        r = p.add_run()
        r.text = line
        r.font.name = "Arial"
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = RGBColor.from_string(color)
    _plain(sh)
    for e in sh._element.xpath(".//a:spAutoFit|.//a:normAutofit"):
        e.getparent().remove(e)
    tf._txBody.bodyPr.append(OxmlElement("a:noAutofit"))
    if rot:
        sh.rotation = rot
    return sh


def fmt_tick(v):
    if abs(v - round(v)) < 1e-9:
        return f"{round(v)}".replace("-", "−")
    return f"{v:g}".replace("-", "−")


def letter(slide, ch, x, y, title=None):
    text(slide, ch, x, y, 4.0, 4.0, 10.0, INK, "l", name=f"D92_letter_{ch}")
    if title:
        text(
            slide,
            title,
            x + 4.2,
            y + 0.35,
            80,
            3.4,
            7.4,
            INK,
            "l",
            name=f"D92_title_{ch}",
            wrap=False,
        )


class Ax:
    """Linear axes: plot box (x0, y0) top-left, w x h mm; data limits xlim, ylim."""

    def __init__(self, slide, x0, y0, w, h, xlim, ylim):
        self.s, self.x0, self.y0, self.w, self.h, self.xlim, self.ylim = (
            slide,
            x0,
            y0,
            w,
            h,
            xlim,
            ylim,
        )

    def X(self, v):
        return self.x0 + self.w * (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0])

    def Y(self, v):
        return self.y0 + self.h * (1 - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]))

    def xaxis(
        self, ticks, labels=None, label=None, y=None, size=TICKLABEL_PT, lab_dy=4.2, line_=True
    ):
        y = self.y0 + self.h if y is None else y
        if line_:
            line(self.s, self.x0, y, self.x0 + self.w, y, INK, AXIS_PT, name="D92_xaxis")
        labels = labels or [fmt_tick(v) for v in ticks]
        for v, t in zip(ticks, labels):
            x = self.X(v)
            line(self.s, x, y, x, y + TICK_MM, INK, TICK_PT, name="D92_xtick")
            if t is not None:
                text(
                    self.s,
                    t,
                    x - 9,
                    y + TICK_MM + 0.2,
                    18,
                    2.4,
                    size,
                    INK,
                    "c",
                    name="D92_xticklabel",
                )
        if label:
            text(
                self.s,
                label,
                self.x0 - 10,
                y + lab_dy,
                self.w + 20,
                2.6,
                LABEL_PT,
                INK,
                "c",
                name="D92_xlabel",
            )


def marker(slide, kind, cx, cy, d=1.5, fill=INK, edge=None, width=0.6, name="marker"):
    shp = {"D": MSO_SHAPE.DIAMOND, "o": MSO_SHAPE.OVAL, "s": MSO_SHAPE.RECTANGLE}[kind]
    size = d * {"D": 1.18, "o": 1.0, "s": 0.86}[kind]
    obj = slide.shapes.add_shape(shp, mm(cx - size / 2), mm(cy - size / 2), mm(size), mm(size))
    obj.fill.solid()
    obj.fill.fore_color.rgb = RGBColor.from_string(fill)
    if edge:
        obj.line.color.rgb = RGBColor.from_string(edge)
        obj.line.width = Pt(width)
        stroke = obj.line._get_or_add_ln()
        stroke.set("cap", "rnd")
        stroke.append(OxmlElement("a:round"))
    else:
        obj.line.fill.background()
    obj.name = name
    _plain(obj)
    obj.shadow.inherit = False
    return obj
