"""The report must build without CAD, Word or the original student template."""

import unittest
from io import BytesIO
from unittest.mock import patch

from docx import Document

from generate_rpz import build
from rpz import data
from rpz.equations import expression
from rpz.verify import verify_fields


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = build()
        stream = BytesIO()
        cls.report.doc.save(stream)
        verify_fields(stream)
        cls.doc = Document(stream)

    def test_form_and_page_numbers(self):
        body = self.doc.element.body
        text = "".join(body.xpath(".//w:t/text()")).replace("\xa0", " ")
        for part in (
            "Сладков Михаил Константинович",
            "Ушаков Р.Е.",
            "Э3-91",
            "49 000 об/мин",
        ):
            self.assertIn(part, text)
        for part in ("Э3-81", "Романов С.М.", "КНД", "8600 об/мин"):
            self.assertNotIn(part, text)
        self.assertNotRegex(
            text, r"30\s?700|различаются частоты|частота .*не выдержана"
        )
        self.assertIn("49 000", self.doc.tables[2].cell(2, 1).text.replace("\xa0", " "))
        self.assertEqual(len(self.doc.sections), 2)
        self.assertTrue(self.doc.sections[0].different_first_page_header_footer)
        self.assertAlmostEqual(self.doc.sections[1].right_margin.mm, 15, places=1)
        self.assertEqual(self.report.page, 55)

    def test_math_and_objects(self):
        body = self.doc.element.body
        self.assertEqual(self.report.count["Equation"], 54)
        self.assertGreater(len(body.xpath(".//m:f")), 20)
        self.assertGreater(len(body.xpath(".//m:rad")), 4)
        self.assertEqual(len(self.doc.tables), 2 + 26)
        self.assertEqual(len(body.xpath(".//a:blip")), 1 + 6)
        for t in self.doc.tables[2:]:
            self.assertTrue(t.rows[0]._tr.xpath("./w:trPr/w:tblHeader"))

    def test_cycle_choice_matches_stages(self):
        points = self.report.cycle_data
        self.assertEqual(len(points), 421)
        self.assertEqual((points.index.min(), points.index.max()), (3, 24))
        self.assertEqual(points.air_kg_s.count(), 421)
        self.assertEqual(points.air_kg_s.first_valid_index(), 3)
        self.assertEqual(points.air_kg_s.idxmin(), 8.9)
        self.assertEqual(points.ce_kg_kWh.idxmin(), 16.7)
        self.assertEqual(points.stage_air_kg_s.count(), 80)
        for key in ["air_kg_s", "ce_kg_kWh"]:
            self.assertAlmostEqual(
                points.loc[5, key], points.loc[5, "stage_" + key], places=8
            )
        self.assertGreater(points.loc[5, "rho1_root"], 0)
        self.assertLess(points.loc[5.05, "rho1_root"], 0)
        for k, expected in (
            ("air_kg_s", 0.59726131445),
            ("ce_kg_kWh", 0.41497088013),
            ("G_kg_s", 0.60546152038),
            ("power_kW", 110),
        ):
            self.assertAlmostEqual(points.loc[5, k], expected, places=8)

    def test_inconsistent_numeric_substitution(self):
        with self.assertRaises(ValueError):
            expression("b", "sqrt(a)", {"a": (4, 0, "длина")}, 3, 2, "м")

    def test_technical_assignment(self):
        spec = (data.ROOT / "docs/project/SPEC.md").read_text(encoding="utf-8")
        self.assertIn("49 000 об/мин", spec)
        self.assertIn("ЖС6К", spec)
        profiles = (data.ROOT / "Виноградов/Параметры профилей.csv").read_text(
            encoding="utf-8-sig"
        )
        self.assertEqual(
            spec.split("```csv\n", 1)[1].split("\n```", 1)[0], profiles.strip()
        )

    def test_unexpected_design_speed(self):
        original = data.read

        def damaged(name, *args):
            rows = original(name, *args)
            if name in ("nominal_summary", "mode"):
                rows[0]["rpm"] += 100
            return rows

        with (
            patch.object(data, "read", damaged),
            self.assertRaisesRegex(ValueError, "rpm"),
        ):
            data.Data()

    def test_grid_corruption(self):
        original = data.read

        def damaged(name, *args):
            rows = original(name, *args)
            if name == "radial_inlet_distribution":
                rows[34]["ca"] += 0.1
            return rows

        with patch.object(data, "read", damaged), self.assertRaises(ValueError):
            data.Data()
