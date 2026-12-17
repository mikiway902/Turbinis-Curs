"""Регрессия H16-49 по ЖС6К. Ведомости и старый расчёт не читаются."""

import unittest

import numpy as np

from modules.h16_selection import build
from modules.mechanics.h16_life import blade_flow, check_blisks


class H16LifeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build("H16-49")
        cls.tables = check_blisks(cls.model, centers_K=(750, 700), rim_K=(None, None))

    def test_blade_flow(self):
        for stage, rd in zip(
            self.model["state"]["stages"], self.model["radials"], strict=True
        ):
            f = blade_flow(stage)
            inlet, outlet = f["inlet"], f["outlet"]
            sec = rd["blade_sections"]
            np.testing.assert_allclose(
                np.degrees(np.arctan2(inlet.ca, inlet.cu)), stage["a1"]
            )
            self.assertAlmostEqual(outlet.r.iloc[-1], stage["d"] / 2 - stage["delta"])
            self.assertLess(outlet.mass.iloc[-1], stage["G"])
            upstream = np.interp(
                sec.mass_fraction, inlet.mass / inlet.mass.iloc[-1], inlet.r
            )
            np.testing.assert_allclose(upstream, sec.in_r)
            self.assertNotIn("mass", rd["inlet"])

    def test_margins_and_limits(self):
        z = self.tables["zones"]
        root = z[z.zone == "Корень · с изгибом"]
        np.testing.assert_allclose(root.stress_MPa, [194.244, 202.417], atol=0.005)
        np.testing.assert_allclose(root.T_K, [1072.521, 934.299], atol=0.001)
        known = z[z.K_LM.notna()]
        self.assertEqual(len(known), 3)
        np.testing.assert_allclose(known.K_LM, [1.9992, 1.9626, 1.1585], atol=0.0001)
        np.testing.assert_allclose(known.K_spec, [2.0012, 1.9646, 1.1596], atol=0.0001)
        d = self.tables["field"]
        self.assertTrue(d.loc[d.T_K < 1026.34, ["margin", "K_spec"]].isna().all().all())
        self.assertEqual(d.loc[d.margin.idxmin(), "r_mm"], d.r_mm.max())
        self.assertTrue(z.loc[z.rotor == 2, ["K_LM", "K_spec"]].isna().all().all())
        self.assertTrue((self.tables["disks"].force_error_N.abs() < 1e-6).all())

    def test_independent_rim_temperature(self):
        alt = check_blisks(
            self.model, centers_K=(750, 700), rim_K=(1060, 940), rings=128
        )
        z = alt["zones"]
        np.testing.assert_allclose(z.loc[z.zone == "Обод", "T_K"], [1060, 940])
        np.testing.assert_allclose(
            z.loc[z.zone == "Корень · с изгибом", "T_K"],
            [1072.521, 934.299],
            atol=0.001,
        )
        self.assertGreater(alt["disks"].rim_K_LM.iloc[0], 1.2)
        self.assertTrue(np.isnan(alt["disks"].rim_K_LM.iloc[1]))
