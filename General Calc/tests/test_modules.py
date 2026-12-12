"""Проверки без запуска Jupyter и КОМПАС. Выполнять из General Calc."""

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from modules.dxf.profiles import blade_sheet_coordinates, profile_metal_edges
from modules.output.exports import ExportPaths
from modules.thermo.gas import h, inv_h
from modules.kompas.blades import blade_counts, profile_labels
from modules.output.tables import sample_wall_for_table, write_coordinates


class CalculationTests(unittest.TestCase):
    def test_enthalpy_round_trip(self):
        for temperature in (300.0, 749.0, 750.0, 751.0, 1250.0):
            self.assertAlmostEqual(inv_h(h(temperature, 3.0), 3.0), temperature)

    def test_metal_angles_are_independent_of_flow(self):
        for row, inlet, outlet, sign in (("СА2", 92.78, 21.67, -1), ("РК2", 66.94, 38.40, 1)):
            with self.subTest(row=row):
                p = dict(
                    beta_in_metal=inlet,
                    beta_out_metal=outlet,
                    beta_in_flow=44.78,
                    beta_out_actual_flow=22,
                    rLE=0.0006,
                    rTE=0.0003,
                    suction=np.array([[0, 0], [0.02, -0.01]]),
                )
                points, directions, _, front, rear, *_ = profile_metal_edges(p)
                np.testing.assert_allclose(np.linalg.norm(points - [front, rear], axis=1), [0.6, 0.3])
                tangents = blade_sheet_coordinates(directions, row) * [[-1], [1]]
                actual = [math.degrees(math.atan2(abs(y), sign * x)) for x, y in tangents]
                np.testing.assert_allclose(actual, [inlet, outlet], atol=1e-10)
                p.update(beta_in_flow=90.0, beta_out_actual_flow=12.0)
                np.testing.assert_array_equal(profile_metal_edges(p)[0], points)


class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"Венец": row, "Z": str(z)} for row, z in (("СА2", 41), ("РК2", 53)) for _ in range(5)]

    def test_blade_labels_by_section(self):
        source = SimpleNamespace(
            counts=blade_counts(self.rows[::-1]),
            rows=[{"r₁, мм": "88", "r₂, мм": "87"}] * 3,
            rho=["0,4"] * 3,
        )
        labels = ["".join(parts) for _, parts in profile_labels(source)]
        self.assertIn("Сопловой аппарат (Zса = 41)", labels)
        self.assertIn("Рабочее колесо (Zрк = 53)", labels)
        self.assertEqual(len(labels), 8)
        self.assertEqual(sum(label.endswith("=88 мм    ρ=0,4") for label in labels), 3)
        self.assertEqual(sum(label.endswith("=87 мм") for label in labels), 3)

    def test_missing_or_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            blade_counts(self.rows[:5])
        self.rows[0]["Z"] = "33"
        with self.assertRaises(ValueError):
            blade_counts(self.rows)

    def test_table_and_output_layout(self):
        wall = np.column_stack((np.linspace(0, 20, 200), np.zeros(200)))
        sample = sample_wall_for_table(wall)
        np.testing.assert_array_equal(sample[[0, -1]], wall[[0, -1]])
        with self.assertRaises(ValueError):
            sample_wall_for_table(wall[:3])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = ExportPaths(root, "Основной")
            other = ExportPaths(root, "1TO1")
            self.assertEqual(paths.csv, other.csv)
            self.assertNotEqual(paths.dxf, other.dxf)
            columns = pd.MultiIndex.from_product([("I", "II", "III"), ("Спинка", "Корытце"), ("X", "Y")])
            file, target = write_coordinates(paths, pd.DataFrame(np.tile(sample, 6), columns=columns))
            self.assertEqual(target.parent, root / "TBL")
            with file.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 11)
            self.assertTrue(all(len(row) == 13 for row in rows))
            self.assertEqual(rows[0][1], "I / Спинка / X")


if __name__ == "__main__":
    unittest.main()
