"""Проверки пересчёта с осевым выходом по образцу c6b49b4."""

import unittest

import numpy as np
import pandas as pd

from docs.project.compare_c6b49b4 import (
    INPUT,
    ROWS,
    axial,
    channel,
    cycle,
    metrics,
    radial,
)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = cycle()
        cls.modes = pd.read_csv(INPUT / "modes.csv")

    def test_axial_flow_and_losses(self):
        for mode in self.modes.itertuples():
            with self.subTest(case=mode.case):
                state = axial(self.base, mode)
                self.assertAlmostEqual(state["power_W"], 110000, places=5)
                for i, stage in enumerate(state["stages"]):
                    self.assertAlmostEqual(stage["a2"], 90)
                    self.assertAlmostEqual(stage["psi"], 0.96)
                    self.assertAlmostEqual(stage["phi"], 0.97)
                    self.assertAlmostEqual(stage["delta"], 0.00025)
                    self.assertGreater(stage["hdisc"], 0)
                    self.assertGreater(stage["hgap"], 0)
                    self.assertAlmostEqual(stage["a1"], [mode.alpha1, mode.alpha2][i])
                self.assertLess(channel(state)["stations"].continuity_residual.abs().max(), 1e-8)
                if mode.case == "А13":
                    self.assertGreater(metrics(state)["eta_tt_pct"], 90)
                if mode.case == "А14Д":
                    for row in radial(state):
                        self.assertLess(row["inlet"].M_c.max(), 1)
                        np.testing.assert_allclose(row["outlet"].alpha, 90, atol=1e-8)

    def test_section_inputs(self):
        shapes = pd.read_csv(INPUT / "shapes.csv")
        keys = pd.MultiIndex.from_product([self.modes.case, ROWS, range(5)])
        actual = shapes.set_index(["case", "row", "cut"], verify_integrity=True).index
        self.assertTrue(keys.sort_values().equals(actual.sort_values()))
        for _, group in shapes.groupby(["case", "row"]):
            self.assertEqual(group["count"].nunique(), 1)
            self.assertTrue((group.width_mm < group.chord_mm).all())
