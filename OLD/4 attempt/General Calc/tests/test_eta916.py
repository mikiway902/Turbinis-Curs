"""Проверка расчётных ведомостей ETA916 независимо от подбора коэффициентов."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.thermo.gas import ds, integral, isentropic_T

OUT = Path(__file__).resolve().parents[1] / "export/CSV/ETA916"


def table(name):
    return pd.read_csv(OUT / (name + ".csv"))


class Efficiency916Tests(unittest.TestCase):
    def setUp(self):
        self.modes = table("summary").set_index("case")
        self.target = self.modes.loc["ETA916"]

    def test_whole_turbine(self):
        a, b = table("stage_data").itertuples(index=False)
        H = integral(isentropic_T(a.T0, a.p0, b.pstar, a.alpha), a.T0, a.alpha)
        work = sum(s.Lu - s.hgap - s.hdisc for s in (a, b))
        self.assertAlmostEqual(100 * work / H, self.target.eta_tt_pct, places=6)
        self.assertAlmostEqual(work, integral(b.Tstar, a.T0, a.alpha), places=4)
        poly = ds(b.Tstar, a.T0, a.alpha) / (table("configuration").iloc[0].R * np.log(a.p0 / b.pstar))
        self.assertAlmostEqual(100 * poly, self.target.eta_poly_pct, places=6)
        self.assertTrue(table("balances").passed.all())
        np.testing.assert_allclose(self.modes.power_kW, 110, rtol=0, atol=1.0e-6)
        stations = table("stations")
        self.assertEqual(len(stations), 11)
        np.testing.assert_allclose(stations.G_kg_s, self.target.gas_kg_s, atol=1.0e-8, rtol=0)

    def test_target_and_equivalent_gap(self):
        cfg = table("configuration").iloc[0]
        self.assertAlmostEqual(cfg.loss_factor * cfg.reference_gap_mm, self.target.gap_equiv_mm)
        self.assertTrue(91.5 < self.target.eta_tt_pct < 91.7)
        self.assertAlmostEqual(self.modes.loc["Inverse", "eta_tt_pct"], cfg.nominal_target_pct)
        self.assertLess(self.modes.loc["T915", "eta_poly_pct"], 90)
        self.assertAlmostEqual(self.modes.loc["P90", "eta_poly_pct"], 90)
        self.assertLess(self.modes.loc["Open", "eta_tt_pct"], self.target.eta_tt_pct)
        self.assertAlmostEqual(self.modes.loc["R37100", "eta_tt_pct"], 87.856279398, places=6)
        bounds = table("targets").query("case=='ETA916'")
        self.assertEqual(len(bounds), 9)
        self.assertTrue(bounds.value.between(bounds.low, bounds.high).all())

    def test_profiles_cannot_confirm_target(self):
        p = table("profiles")
        self.assertEqual(len(p), 20)
        self.assertLess(p["Невязка угла горла, °"].abs().max(), 1.0e-6)
        for row in ("РК1", "РК2"):
            f = p.loc[p["Венец"] == row, "F, мм²"].to_numpy()
            np.testing.assert_allclose(f / f[0], np.linspace(1, 0.5, 5))
        losses = table("losses")
        np.testing.assert_allclose(1 - losses["Коэффициент по ч. 2"] ** 2, losses["ζ по ч. 2"])
        self.assertTrue((losses["ζ по ч. 2"] > losses["ζ целевая"]).all())
        self.assertTrue((losses["G / G кр"] < 1).all())
        self.assertGreater(self.modes.loc["Feedback", "gas_over_SA1_capacity"], 1)
        self.assertLess(self.modes.loc["Feedback", "eta_tt_pct"], self.target.eta_tt_pct)

    def test_blades_and_disks_separately(self):
        b = table("blade_strength")
        np.testing.assert_allclose(b.force_N, b.quad_N, rtol=1.0e-6)
        np.testing.assert_allclose(b.K_tension, b.sigma1000_MPa / b.tension_MPa)
        self.assertTrue((b.K_tension > 1.8).all())
        d = table("disk_summary")
        self.assertEqual(set(d.rotor), {1, 2})
        self.assertTrue(d.disk_allow_MPa.isna().all())
        self.assertTrue((d.disk_status == "неполные данные").all())
        np.testing.assert_allclose(d.needed_at_peak_MPa, 1.2 * d.peak_MPa)
        self.assertLess(d.FEM_diff_MPa.max(), 0.25)
