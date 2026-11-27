"""Export supported editable panels with the recorded paper drawing functions."""

from pptx import Presentation
from pptx.util import Mm, Pt


def export(number, out, data):
    if number == 1:
        from corpus_rings import draw

        doc = Presentation()
        doc.slide_width, doc.slide_height = Pt(266), Pt(143)
        draw(doc.slides.add_slide(doc.slide_layouts[6]), data)
        doc.save(out / "Figure1-de.pptx")
    elif number == 3:
        import mixing_bars
        from marks import COLORS

        t = data.read("paired_integration/figure3_summary.csv").set_index("comparison")
        items = [
            {"label": label, "colour": COLORS[colour], "mean": t.at[comp, "mean_iLISI"]}
            for comp, label, colour in [
                ("real_real", "Real–Real", "real"),
                ("lora", "PBISC", "pbisc"),
                ("pairedcal", "Input cal.", "input_calibration"),
                ("scsemi", "scSemi", "scsemi"),
            ]
        ]
        doc = Presentation()
        slide = doc.slides.add_slide(doc.slide_layouts[6])
        mixing_bars.panel(slide, 12, 118, 55, 24, items, bar_w=4.6, name="D92_fig3g")
        shapes = list(slide.shapes)
        assert len(shapes) == 25
        x0, y0 = min(s.left for s in shapes), min(s.top for s in shapes)
        for shape in shapes:
            shape.left += Mm(3) - x0
            shape.top += Mm(3) - y0
        doc.slide_width = max(s.left + s.width for s in shapes) + Mm(3)
        doc.slide_height = max(s.top + s.height for s in shapes) + Mm(3)
        doc.save(out / "Figure3-g.pptx")
    elif number == 5:
        from programme_panel import render

        doc = render(data.read("bulk_programs/signal_tests.csv"))
        assert len(doc.slides[0].shapes) == 178
        doc.save(out / "Figure5-no.pptx")
