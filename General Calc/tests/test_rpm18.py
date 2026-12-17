"""Независимые проверки ведомостей подбора. Оптимизатор и ноутбук не нужны."""

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.config import DEFAULT_CONFIG as C
from modules.mechanics.materials import STRENGTH_REQUIREMENTS
from modules.thermo.gas import ds, integral, isentropic_T, upstream

FOLDER = Path(__file__).resolve().parents[1] / "docs" / "project" / "eta90"


def table(part):
    return pd.read_csv(FOLDER / f"rpm18_{part}.csv")


class Rpm18Tests(unittest.TestCase):
    def test_geometry_and_speed(self):
        stages = table("stages")
        cases = table("cases").set_index("case")
        density = STRENGTH_REQUIREMENTS["density_kg_m3"]
        kn = 2 * math.pi * density * 1e-6 / (3600 * (1 + math.log(2)))
        for key, case in cases.iterrows():
            rows = stages.loc[stages.case == key].sort_values("stage")
            heights = rows[["l_in_mm", "l_out_mm"]].to_numpy().ravel()
            self.assertEqual(len(heights), 4)
            self.assertGreaterEqual(heights[0], 18 - 1e-7)
            self.assertTrue((np.diff(heights) > 0).all())
            diameters = (case.D_mm - heights) / 1000
            speeds = rows[["u1_m_s", "u2_m_s"]].to_numpy().ravel()
            np.testing.assert_allclose(speeds, math.pi * diameters * case.rpm / 60)
            area = math.pi * diameters[-1] * heights[-1] / 1000
            self.assertAlmostEqual(case.A2_m2, area, places=10)
            self.assertAlmostEqual(
                case.prelim_rpm, math.sqrt(200 / (kn * area)), places=4
            )

    def test_efficiencies_from_gas_states(self):
        up = upstream(C)
        al = up["alpha"]

        def head(p):
            return integral(isentropic_T(C.Tg, up["p_g"], p, al), C.Tg, al)

        ht = head(C.pa * C.pback_ratio)
        for row in table("cases").itertuples():
            work = integral(row.Tstar_K, C.Tg, al)
            self.assertAlmostEqual(work * row.gas_kg_s, row.turbine_kW * 1000, places=4)
            power = (
                work * row.gas_kg_s * C.eta_mech - up["Lk"] * row.air_kg_s
            ) * C.eta_gear
            self.assertAlmostEqual(power, C.target_W, delta=0.001)
            self.assertAlmostEqual(row.eta_power_pct, 100 * work / ht)
            self.assertAlmostEqual(
                row.eta_blade_pct, 100 * (work + row.c2_last_m_s**2 / 2) / ht
            )
            self.assertAlmostEqual(row.eta_tt_pct, 100 * work / head(row.pstar_Pa))
            poly = ds(row.Tstar_K, C.Tg, al) / (
                C.R * math.log(up["p_g"] / row.pstar_Pa)
            )
            self.assertAlmostEqual(row.eta_poly_pct, 100 * poly)
            self.assertAlmostEqual(row.eta_mech_pct, 100 * C.eta_mech)

    def test_strength_screen_is_separate(self):
        sections = table("sections")
        for _, group in sections.groupby(["case", "rotor"]):
            areas = group.sort_values("section").F_mm2.to_numpy()
            self.assertEqual(len(areas), 5)
            self.assertAlmostEqual(areas[0] / areas[-1], 2.0)
        data = table("strength")
        cold = data.known == 0
        self.assertTrue(data.loc[cold, "disk_k_known"].isna().all())
        self.assertTrue(data.loc[cold, "disk_k_screen"].notna().all())
        selected = data.query("case == 'N5' and stage == 1").set_index("model")
        margin = STRENGTH_REQUIREMENTS["required_margin"]
        self.assertLess(selected.loc["project", "disk_k_known"], margin)
        self.assertGreaterEqual(selected.loc["thermal", "disk_k_screen"], margin)
        cases = table("cases").set_index("case")
        self.assertFalse(cases.loc["N5", "LM_complete"])
        self.assertTrue(cases.loc["N5", "eta_ok"])
        self.assertFalse(cases.loc["N3", "eta_ok"])
