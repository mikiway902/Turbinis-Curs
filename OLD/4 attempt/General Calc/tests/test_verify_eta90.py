"""Два уровня проверки 90 % — заданные коэффициенты и независимая оценка профилей."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "export/CSV"


def read(name, directory="ETA90_AUDIT"):
    return pd.read_csv(ROOT / directory / f"{name}.csv")


class VerifyEta90Tests(unittest.TestCase):
    def test_energy(self):
        cycles = read("cycles").set_index("mode")
        work = read("work")
        self.assertLess(work.check_J_kg.max(), 1e-4)
        np.testing.assert_allclose(work.Lt, work.Lu - work.hdisc - work.hgap)
        np.testing.assert_allclose(cycles.power_kW, 110.0)
        for case, z in cycles.iterrows():
            self.assertAlmostEqual(
                100 * work.loc[work["mode"] == case, "Lt"].sum() / z.Hstar_kJ_kg, z.eta_tt_pct, places=7
            )
        old = read("summary", "ETA916").set_index("case").loc["T90"]
        self.assertAlmostEqual(old.gap_equiv_mm, cycles.loc["T90", "gap_mm"], places=7)
        self.assertAlmostEqual(cycles.loc["T90", "eta_tt_pct"], 90.0, places=7)
        self.assertGreater(cycles.loc["preset_Z16", "eta_tt_pct"], 90.0)
        self.assertLess(cycles.loc["Z16", "eta_tt_pct"], 90.0)

    def test_target_profiles(self):
        p = read("target_profiles")
        np.testing.assert_allclose(p.zeta_reprofiled, p.friction + p.edge + p.end)
        np.testing.assert_allclose(p.reprofiled**2, 1 - p.zeta_reprofiled)
        np.testing.assert_allclose(p.target**2, 1 - p.zeta_target)
        np.testing.assert_allclose(
            (p.friction + p.end) * (1 - p.friction_end_reduction_pct / 100) + p.edge, p.zeta_target
        )
        self.assertTrue((p.reprofiled < p.target).all())
        self.assertTrue((p.throat_mid_mm < p.throat_base_mid_mm).all())
        self.assertTrue((p.G_over_critical < 1).all())
        req = read("requirements").set_index("case")
        np.testing.assert_allclose(req.eta_required_pct, 90.0)
        np.testing.assert_allclose(p.zeta_target / p.zeta_base, req.loc["Z16", "required_zeta_factor"])
        np.testing.assert_allclose(
            req.loc["Z16", ["phi1", "psi1", "phi2", "psi2"]].to_numpy(dtype=float), p.target
        )
        self.assertTrue((p.zeta_target < p.friction).all())

    def test_modes(self):
        modes = read("designs").set_index("case")
        original = read("summary", "PROFILE_CLOSURE").set_index("case")
        for key in ["Z16", "Z20", "Z25", "Z30"]:
            self.assertAlmostEqual(
                modes.loc[key, "eta_tt_pct"], original.loc[key, "eta_tt_pct"], places=6
            )
        self.assertTrue(modes.hot_gap_mm.between(0.154, 0.30).all())
        self.assertFalse(modes.shrouded.any())
        self.assertTrue((modes.max_delta < 1e-5).all())
        self.assertTrue((read("profiles").groupby("case").size() == 20).all())
        self.assertTrue(modes.loc["Rings", "inlet_height_limits"])
        self.assertFalse(modes.loc["Short10", "inlet_height_limits"])
        self.assertTrue(modes.loc["Short20", "max_back_over_15"])
        for split in [48, 50]:
            v = modes.loc[f"Split{split}"]
            self.assertAlmostEqual(v.I_pct, split, delta=0.03)
            self.assertLess(v.K1, modes.loc["Z16", "K1"])
        self.assertIn("РК1", read("rejected").iloc[0].reason)
