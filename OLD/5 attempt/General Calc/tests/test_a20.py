"""Контроль А20-14 без запущенного КОМПАС и старых файлов экспорта."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from modules.a20 import calculate
from modules.efficiency import metrics
from modules.output.exports import ExportPaths
from modules.output.release import sections
from modules.requirements import project_checks, rotor_fit, rotor_heights_mm
from modules.thermo.gas import balances


class A20Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = Path(__file__).resolve().parents[1]
        data = pd.read_csv(project / "Виноградов/Параметры профилей.csv")
        cls.model = calculate(data.set_index(["Венец", "Сечение"]))

    def test_selected_mode(self):
        state = self.model.state
        self.assertTrue(balances(state).passed.all())
        self.assertAlmostEqual(state["power_W"], 110000, places=5)
        self.assertAlmostEqual(metrics(state)["eta_tt_pct"], 88.05, places=5)
        self.assertEqual(
            self.model.counts, {"СА1": 25, "РК1": 31, "СА2": 34, "РК2": 43}
        )
        self.assertEqual(state["geometry"][0], 37100)
        for flow, alpha in zip(self.model.radials, (11.5, 20.0), strict=True):
            np.testing.assert_allclose(flow["inlet"].alpha, alpha, rtol=0, atol=1e-8)
            np.testing.assert_allclose(flow["outlet"].alpha, 90, rtol=0, atol=1e-8)

    def test_blades(self):
        profiles = self.model.profiles
        self.assertEqual(len(profiles), 20)
        for row, expected in (("РК1", 74.888969), ("РК2", 47.664456)):
            areas = np.array([profiles[row, j]["area"] * 1e6 for j in range(5)])
            np.testing.assert_allclose(
                areas, expected * np.linspace(1, 0.5, 5), atol=1e-6, rtol=0
            )
            self.assertAlmostEqual(
                1000 * profiles[row, 4]["radius"], 99.39227012, places=6
            )
            self.assertAlmostEqual(
                1000
                * (profiles["СА" + row[-1], 4]["radius"] - profiles[row, 4]["radius"]),
                0.25,
            )

    def test_drawing_dimensions_from_selected_sheet(self):
        with TemporaryDirectory() as folder:
            output = ExportPaths(folder, "Основной")
            frame = sections(output, self.model.profiles)
            self.assertEqual(len(list(output.txt.rglob("*.txt"))), 60)
            for row, x, chord, gamma in [
                (
                    "РК2",
                    [40.803138, 34.177858, 35.302583],
                    [14.162539, 13.835677, 13.335985],
                    [73.596779, 62.323141, 48.168448],
                ),
                (
                    "СА2",
                    [34.798582, 33.227674, 37.781148],
                    [21.876023, 22.653106, 23.560307],
                    [38.193118, 36.768824, 35.146486],
                ),
            ]:
                sheet = frame[frame["Венец"] == row].set_index("Сечение").loc[[0, 2, 4]]
                np.testing.assert_allclose(
                    sheet["X центра, % bа"], x, atol=1e-4, rtol=0
                )
                np.testing.assert_allclose(
                    sheet["Хорда CDW, мм"], chord, atol=1e-5, rtol=0
                )
                np.testing.assert_allclose(
                    sheet["Установка CDW, °"], gamma, atol=1e-5, rtol=0
                )

    def test_a20_is_a_reference_below_height_limit(self):
        checks = self.model.requirements
        failures = checks.loc[~checks.passed]
        self.assertFalse(self.model.trials.height_and_alpha_ok.iloc[0])
        self.assertEqual(len(failures), 4)
        np.testing.assert_allclose(
            failures["Не хватает, мм"],
            [5.736700, 5.323561, 3.834556, 3.092528],
            atol=1e-6,
        )

    def test_minimum_is_on_metal_before_rounding(self):
        stages = [
            {"l_c": 0.01625, "l_l": 0.01725, "delta": 0.00025},
            {"l_c": 0.01825, "l_l": 0.01925, "delta": 0.00025},
        ]
        heights = rotor_heights_mm(stages)
        np.testing.assert_allclose(heights, [[16, 17], [18, 19]])
        self.assertTrue(rotor_fit(heights))
        stages[0]["l_c"] = 0.01624999
        self.assertFalse(rotor_fit(rotor_heights_mm(stages)))
        self.assertFalse(rotor_fit(np.array([[16, 16], [18, 19]])))
        self.assertFalse(rotor_fit(np.array([[16, 18], [17, 19]])))

    def test_alpha_is_checked_between_sections(self):
        model = self.model
        flow = model.radials[1]["inlet"].copy()
        flow.loc[7, "ca"] *= 1.01
        radials = [model.radials[0], dict(model.radials[1], inlet=flow)]
        checks = project_checks(model.state, model.channel, radials)
        self.assertEqual(len(checks.loc[~checks.passed & (checks["Ед."] == "°")]), 1)
