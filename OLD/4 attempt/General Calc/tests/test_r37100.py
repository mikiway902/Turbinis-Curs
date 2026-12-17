"""Согласованность режима R37100, его чертежей и расчёта прочности."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from docs.project.eta90.kozhukhov import strength_1000

TABLES = Path(__file__).resolve().parents[1] / "export" / "CSV" / "R37100"


def read_table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


class R37100Tests(unittest.TestCase):
    def test_cycle(self):
        cfg = read_table("configuration").iloc[0]
        s = read_table("summary").iloc[0]
        st = read_table("stages")
        self.assertEqual((cfg.rpm, cfg.pi_k, cfg.life_h), (37100, 5, 1000))
        np.testing.assert_allclose(st.delta, 0.0005)
        self.assertAlmostEqual(
            (s.turbine_kW * cfg.eta_mech - s.compressor_kW) * cfg.eta_gear,
            110,
            places=6,
        )
        self.assertAlmostEqual(s.eta_shaft_pct, 11000 / s.heat_kW)
        self.assertAlmostEqual(s.eta_tt_pct, 100 * st.Lt.sum() / (s.Hstar_kJ_kg * 1000))
        np.testing.assert_allclose(st.Lu, st.u1 * st.c1u + st.u2 * st.c2u)
        self.assertTrue(read_table("balances").passed.all())
        self.assertTrue(read_table("independent_checks")["Пройдено"].all())

    def test_continuity(self):
        stations = read_table("gas_stations")
        self.assertEqual(len(stations), 11)
        h = stations.iloc[[2, 3, 7, 8]].h_mm.to_numpy()
        self.assertGreaterEqual(h[0], 18)
        self.assertTrue(np.all(np.diff(h) > 0))
        target = read_table("summary").gas_kg_s.iloc[0]
        np.testing.assert_allclose(
            stations.A * stations.density_kg_m3 * stations.ca_m_s, target
        )
        np.testing.assert_allclose(
            read_table("inlet_transfer").G_balanced_integral, target
        )

    def test_geometry(self):
        sections = read_table("profiles_detail").set_index(["row", "j"]).sort_index()
        cad = read_table("cad_checks").set_index(["row", "j"]).sort_index()
        self.assertEqual(len(sections), 20)
        self.assertTrue(cad.index.equals(sections.index))
        np.testing.assert_allclose(cad.dxf_mm2, sections.area_mm2, rtol=5e-6)
        np.testing.assert_allclose(sections.flow_in, sections.flow_in_alt)
        np.testing.assert_allclose(sections.flow_out, sections.beta_T85, atol=1e-7)
        for i in [1, 2]:
            area = sections.loc[f"РК{i}"].area_mm2
            np.testing.assert_allclose(area / area.iloc[0], np.linspace(1, 0.5, 5))

    def test_strength(self):
        blades = (
            read_table("blade_strength").query("model == 'upper'").sort_values("rotor")
        )
        root = read_table("blade_forces").query("section == 0").sort_values("rotor")
        self.assertEqual(len(blades), 2)
        np.testing.assert_allclose(blades.tension_MPa, root.N_N / root.F_mm2)
        np.testing.assert_allclose(
            blades.K_tension, blades.T_K.map(strength_1000) / blades.tension_MPa
        )
        disks = read_table("disk_summary")
        self.assertTrue(disks.disk_allow_MPa.isna().all())
        self.assertTrue(disks.disk_status.eq("неполные данные").all())
        np.testing.assert_allclose(disks.needed_at_peak_MPa, 1.2 * disks.peak_MPa)
        self.assertLess(disks.FEM_diff_MPa.abs().max(), 0.25)
