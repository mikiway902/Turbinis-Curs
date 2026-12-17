"""Проверки отдельного подбора углов. Не требуют файлов из export."""

import unittest

import numpy as np

from docs.project.check_alpha import EXITS, TRIAL, axial_case, radial_limits, solve
from modules.book import ROWS, cycle
from modules.efficiency import metrics


class AlphaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = cycle()
        cls.trial = solve(cls.base)

    def test_trial_stagger(self):
        for i in (1, 2):
            self.assertEqual(TRIAL[f"СА{i}"], ROWS[f"СА{i}"])
            rk = f"РК{i}"
            self.assertEqual(TRIAL[rk].chord_mm, ROWS[rk].chord_mm)
            self.assertEqual(TRIAL[rk].root_mm2, ROWS[rk].root_mm2)
            self.assertGreater(TRIAL[rk].section(1)[1], ROWS[rk].section(1)[1])
            for f in np.linspace(0, 1, 5):
                width, gamma, *_ = TRIAL[rk].section(f)
                chord = np.interp(f, [0, 1], ROWS[rk].chord_mm)
                self.assertAlmostEqual(1000 * width, chord * np.sin(np.radians(gamma)))

    def test_trial_flow(self):
        self.assertAlmostEqual(self.trial["power_W"], 110000)
        self.assertGreaterEqual(metrics(self.trial)["eta_tt_pct"], metrics(self.base)["eta_tt_pct"])
        for i, limit in enumerate(radial_limits(self.trial, points=101)):
            s = self.trial["stages"][i]
            ref = self.base["stages"][i]
            for key in ("phi", "psi", "delta"):
                self.assertAlmostEqual(s[key], ref[key])
            for key in ("a1", "a2", "beta2"):
                self.assertGreater(s[key], ref[key])
            self.assertAlmostEqual(s["a2"], EXITS[i])
            self.assertEqual(limit["Поправка p* СА, %"], 0)
            self.assertTrue(89.98 < limit["Макс. α₂ по радиусу, °"] < 90)

    def test_axial_reference(self):
        t = axial_case(self.base)
        for stage in t["stages"]:
            self.assertTrue(stage["axial_exit"])
            self.assertAlmostEqual(stage["c2u"], 0)
            self.assertAlmostEqual(stage["psi"], 0.96)

    def test_thirty_degree_tip(self):
        import pandas as pd

        from docs.project.check_angles import check_case
        from docs.project.check_stagger import EXITS as exits
        from docs.project.check_stagger import HEIGHTS as heights
        from docs.project.check_stagger import thirty
        from modules.book import PROFILE_INPUT

        rows = thirty()
        trial = solve(self.base, heights, exits)
        design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
        stages, report, _, _ = check_case("30°", trial, design, rows=rows)
        self.assertGreaterEqual(metrics(trial)["eta_tt_pct"], metrics(self.base)["eta_tt_pct"])
        self.assertLessEqual(report["Местное расширение"].max(), 1 + 1e-7)
        for i, stage in enumerate(stages, 1):
            name = f"РК{i}"
            group = report[report["Венец"] == name].sort_values("Сечение")
            self.assertAlmostEqual(stage["Установка по центрам на торце, °"], 30)
            self.assertLess(stage["Макс. α₂ в кольце, °"], 90)
            self.assertTrue((group["Фактическое t/b"].iloc[1:].between(0.70, 0.85)).all())
            self.assertTrue((np.diff(group["b на чертеже, мм"]) < 0).all())
            self.assertTrue((group["Макс. толщина, мм"] > 2).all())
            np.testing.assert_allclose(
                group["F, мм²"], ROWS[name].root_mm2 * np.linspace(1, 0.5, 5), rtol=0, atol=1e-7
            )
