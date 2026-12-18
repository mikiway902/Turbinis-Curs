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
        self.assertEqual(self.report.page, 53)

    def test_math_and_objects(self):
        body = self.doc.element.body
        self.assertEqual(self.report.count["Equation"], 53)
        self.assertGreater(len(body.xpath(".//m:f")), 20)
        self.assertGreater(len(body.xpath(".//m:rad")), 4)
        self.assertEqual(len(self.doc.tables), 2 + 25)
        self.assertEqual(len(body.xpath(".//a:blip")), 1 + 5)
        for t in self.doc.tables[2:]:
            self.assertTrue(t.rows[0]._tr.xpath("./w:trPr/w:tblHeader"))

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
