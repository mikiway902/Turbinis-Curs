"""Проверка чтения номограммы и отделения расчёта диска от проверки пера."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from docs.project.eta90.kozhukhov import limit_K, strength_1000
from modules.mechanics.materials import ZHS6K_DENSITY

HERE = Path(__file__).resolve().parents[1] / "docs" / "project" / "eta90"


class Zhs6kTests(unittest.TestCase):
    def test_nomogram(self):
        # Рис. 1.5, 1000 ч. Шкала Н/см² х 10⁻³, отметке 50 соответствует 500 МПа.
        self.assertAlmostEqual(strength_1000(1075.0), 500, delta=5)
        self.assertAlmostEqual(strength_1000(1142.5), 357, delta=4)
        self.assertAlmostEqual(strength_1000(1142.5, "ЖС6КП"), 267, delta=5)
        self.assertTrue(np.isnan(strength_1000(1142.5, "ЭИ929")))
        self.assertTrue(np.isnan(strength_1000(750)))
        self.assertTrue(np.isnan(strength_1000(1250)))
        self.assertAlmostEqual(limit_K(strength_1000(1142.5)), 1142.5)

    def test_unchanged_cycle(self):
        a = pd.read_csv(HERE / "zhs6k_cycle.csv").set_index("case")
        original = pd.read_csv(HERE / "rpm18_cases.csv").set_index("case").loc[a.index]
        np.testing.assert_allclose(a.eta_t_tt_pct, original.eta_tt_pct)
        np.testing.assert_allclose(a.eta_k_tt_pct, 100 * a.Lk_is_kJ_kg / a.Lk_kJ_kg)
        np.testing.assert_allclose(a.eta_t_tt_pct, 100 * a.Lt_kJ_kg / a.Lt_is_tt_kJ_kg)

    def test_blades(self):
        data = pd.read_csv(HERE / "zhs6k_blades.csv").query("model == 'upper'")
        old = pd.read_csv(HERE / "rpm18_strength.csv").query("model == 'project'")
        joined = data.merge(old, left_on=["case", "rotor"], right_on=["case", "stage"], validate="one_to_one")
        self.assertEqual(len(joined), 6)
        np.testing.assert_allclose(joined.tension_MPa_x, joined.tension_MPa_y * ZHS6K_DENSITY / 8400.0)
        np.testing.assert_allclose(
            joined.total_MPa - joined.tension_MPa_x, joined.blade_MPa - joined.tension_MPa_y
        )
        np.testing.assert_allclose(joined.K_tension, joined.sigma1000_MPa / joined.tension_MPa_x)
        self.assertTrue((joined.life_h == 1000).all())

    def test_disk_unconfirmed(self):
        d = pd.read_csv(HERE / "zhs6k_disks.csv")
        self.assertTrue(d.disk_allow_MPa.isna().all())
        self.assertTrue(d.disk_status.eq("неполные данные").all())
        np.testing.assert_allclose(d.needed_at_peak_MPa, 1.2 * d.peak_MPa)
        self.assertLess(d.FEM_diff_MPa.max(), 0.25)
        self.assertLess(d.mesh_delta_MPa.max(), 0.25)
