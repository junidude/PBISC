"""Public-data integration tests. Use FIGURE_TEST_CACHE to reuse the HF cache."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
from figure_inputs import LOCK, Tables
from pptx import Presentation


class MainFigureBuildTest(unittest.TestCase):
    def test_default_figures_from_hub_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "results"
            cache = os.environ.get("FIGURE_TEST_CACHE", str(Path(temp) / "cache"))
            argv = [
                "build.py",
                "--figure",
                "all",
                "--output-dir",
                str(target),
                "--cache-dir",
                cache,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    Tables,
                    "companion",
                    side_effect=AssertionError("Default build used companion data"),
                ),
            ):
                build.main()
            receipt = json.loads((target / "inputs-all.json").read_text())
            self.assertEqual(receipt["revision"], LOCK["revision"])
            self.assertFalse(receipt["companion_points"])
            self.assertTrue(all(path.startswith("tables/") for path in receipt["inputs"]))
            self.assertEqual(
                set(target.glob("*.pdf")), {target / f"Figure{i}.pdf" for i in range(1, 8)}
            )
            self.assertTrue(all(f.read_bytes().startswith(b"%PDF-") for f in target.glob("*.pdf")))
            for f, n in [("Figure1-de.pptx", 92), ("Figure3-g.pptx", 25), ("Figure5-no.pptx", 178)]:
                self.assertEqual(len(Presentation(target / f).slides[0].shapes), n)
            counts = json.loads((target / "Figure2-checks.json").read_text())
            self.assertEqual(sum(counts["replicate_marks"].values()), 370)
            self.assertEqual(counts["genes"], 20097)


if __name__ == "__main__":
    unittest.main()
