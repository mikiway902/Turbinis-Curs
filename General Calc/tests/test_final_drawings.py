"""Проверка итогового комплекта без запуска КОМПАС."""

import unittest
from zipfile import ZipFile

from pypdf import PdfReader

from modules.blueprints import MODELS, PRIMARY, PROJECT, PROTECTED, SHEETS
from modules.kompas.blisk import export_sheet
from modules.kompas.blisk_model import document
from modules.output.blueprints import COMBINED, publish

EXPORT = PROJECT / "export"


class FinalDrawingTests(unittest.TestCase):
    def test_both_original_folders_are_protected(self):
        for folder in PROTECTED:
            with self.subTest(folder=folder):
                with self.assertRaisesRegex(ValueError, "blueprints"):
                    export_sheet(folder, None, None)
                with self.assertRaisesRegex(ValueError, "blueprints"):
                    publish(folder)
                with (
                    self.assertRaisesRegex(ValueError, "blueprints"),
                    document(None, None, folder / "Final" / "sheet.cdw"),
                ):
                    self.fail("SDK получил ручной исходник")

    def test_print_set(self):
        pages = PdfReader(EXPORT / COMBINED).pages
        self.assertEqual(len(pages), 4)
        self.assertEqual(len({entry[3] for entry in SHEETS}), 4)
        for i, (key, _, source, pdf, number) in enumerate(SHEETS):
            with self.subTest(key=key):
                self.assertTrue(source.is_relative_to(PRIMARY))
                individual = PdfReader(EXPORT / f"PDF/Основной/Final/{key}.pdf")
                self.assertEqual(len(individual.pages), 1)
                expected = PdfReader(pdf).pages[number - 1].get_contents().get_data()
                self.assertEqual(pages[i].get_contents().get_data(), expected)
                self.assertEqual(
                    individual.pages[0].get_contents().get_data(), expected
                )

    def test_archive_copies(self):
        with ZipFile(EXPORT / "ZIP/Турбина H16-49.zip") as archive:
            for src in [*MODELS, *(row[2] for row in SHEETS)]:
                name = f"{src.suffix[1:].upper()}/Final/{src.name}"
                self.assertEqual((EXPORT / name).read_bytes(), src.read_bytes())
                self.assertEqual(archive.read(name), src.read_bytes())
            for variant in ("с расшифровками", "без расшифровок"):
                for folder, ext in (("DOCX", "docx"), ("PDF/Основной", "pdf")):
                    name = f"{folder}/РПЗ H16-49 — {variant}.{ext}"
                    self.assertEqual(archive.read(name), (EXPORT / name).read_bytes())
