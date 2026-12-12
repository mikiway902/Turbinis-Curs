"""Проверки связей ноутбука с пакетами и входными данными без запуска КОМПАС."""

import ast
import importlib
import json
import unittest
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "TVD_1CBK_2st_10000h-General-changes-wide2.ipynb"


class ProjectTests(unittest.TestCase):
    def test_notebook_imports(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("modules."):
                    continue
                names = [entry.name for entry in node.names]
                with self.subTest(module=node.module):
                    module = __import__(node.module, fromlist=names)
                    self.assertTrue(Path(module.__file__).resolve().is_relative_to(PROJECT / "modules"))
                    for name in names:
                        self.assertTrue(hasattr(module, name), name)

    def test_legacy_builder(self):
        legacy = importlib.import_module("Виноградов.vinogradov_cascade")
        current = importlib.import_module("modules.geometry.vinogradov")
        self.assertIs(legacy.main_sections, current.main_sections)

    def test_profile_inputs(self):
        data = pd.read_csv(PROJECT / "Виноградов/Параметры профилей.csv", encoding="utf-8-sig")
        sections = data.set_index(["Венец", "Сечение"], verify_integrity=True)
        rows = ("СА1", "РК1", "СА2", "РК2")
        self.assertEqual(set(sections.index), {(row, j) for row in rows for j in range(5)})
        self.assertFalse(sections.isna().any().any())


if __name__ == "__main__":
    unittest.main()
