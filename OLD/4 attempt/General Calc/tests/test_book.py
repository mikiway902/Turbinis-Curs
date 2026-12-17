"""Независимые проверки рабочего варианта, без чтения выгрузок и чертежей."""

import itertools
import math
import unittest

import numpy as np
import pandas as pd

from modules.book import PROFILE_INPUT, calculate, cycle
from modules.mechanics.materials import ZHS6K_HANDBOOK, zhs6k_lm_points
from modules.mechanics.strength import lm_sigma
from modules.thermo.gas import h, inv_h, pressure_isentropic


class BookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"], verify_integrity=True)
        cls.tables = calculate(design, compare=True)

    def test_hot_gap_and_energy(self):
        tables = self.tables
        s = tables["stages"]
        m = tables["summary"].iloc[0]
        self.assertTrue(tables["balances"].passed.all())
        self.assertAlmostEqual(m.power_kW, 110.0)
        self.assertAlmostEqual(m.eta_tt_pct, 90.198393, places=5)
        np.testing.assert_allclose(s.delta_mm, 0.25)
        np.testing.assert_allclose(s.phi, 0.97)
        np.testing.assert_allclose(s.psi, 0.96)
        D = (s.Dc + s.Dl) / 2
        u = (s.u1 + s.u2) / 2
        gap = 1.37 * (1 + 1.6 * s.rho) * (1 + s.l_l / D) * 0.00025 / s.l_l * s.Lu
        disc = 1.07 * D**2 * (u / 100) ** 3 * (1 / s.v1 + 1 / s.v2) / 2 * 1000 / s.G
        np.testing.assert_allclose(s.hgap, gap)
        np.testing.assert_allclose(s.hdisc, disc)
        np.testing.assert_allclose(s.Lt, s.u1 * s.c1u + s.u2 * s.c2u - gap - disc)
        self.assertAlmostEqual(100 * s.Lt.sum() / 1000 / m.Hstar_kJ_kg, m.eta_tt_pct)
        self.assertLess(s.eta_u_diff_pp.abs().max(), 0.001)

    def test_no_additional_pressure_losses(self):
        t = cycle(gap_mm=0.30)
        a, b = t["stages"]
        cfg = t["cfg"]
        for stage in (a, b):
            self.assertAlmostEqual(stage["delta"], 0.00030)
        al = a["alpha"]
        rec = inv_h(h(a["Tpost"], al, cfg) + (0.90 * a["c2"]) ** 2 / 2, al, cfg)
        self.assertAlmostEqual(b["p0"], pressure_isentropic(a["Tpost"], rec, a["p2"], al, cfg))
        self.assertAlmostEqual(b["pstar"], t["nozzle"]["p0"])
        np.testing.assert_allclose(self.tables["radial_checks"].pressure_change_pct, 0.0)
        for gap in (0, -1, 0.301):
            with self.assertRaises(ValueError):
                cycle(gap_mm=gap)

    def test_geometry_and_metal_span(self):
        profiles = self.tables["profiles"]
        self.assertEqual(len(profiles), 20)
        self.assertTrue((profiles["ζ кромки"] < profiles["ζ по коэффициенту скорости"]).all())
        stator = profiles[profiles["Венец"] == "СА1"]
        np.testing.assert_allclose(stator["ζ кромки"], 0.2 * stator["s₂/a"])
        self.assertTrue(profiles["Затылочный угол, °"].between(5, 15).all())
        # Ч. 1, с. 82–83. Уменьшенный относительный шаг допустим у корней РК.
        root = profiles["Венец"].str.startswith("РК") & profiles["Сечение"].eq(0)
        self.assertTrue(profiles.loc[~root, "Фактическое t/b"].between(0.7, 0.85).all())
        self.assertTrue(profiles.loc[root, "Фактическое t/b"].between(0.65, 0.70).all())
        self.assertLess(profiles["Ошибка угла горла, °"].abs().max(), 1e-7)
        self.assertTrue(
            (self.tables["schedule"]["Мин. осевой зазор по профилям, мм"].dropna() > 0).all()
        )
        z = self.tables["schedule"].Z.to_list()
        self.assertTrue(all(math.gcd(a, b) == 1 for a, b in itertools.pairwise(z)))
        for i in [1, 2]:
            blade = profiles[profiles["Венец"] == f"РК{i}"]
            np.testing.assert_allclose(blade["F, мм²"] / blade["F, мм²"].iloc[0], np.linspace(1, 0.5, 5))
            for col in ("Входная кромка, мм", "Выходная кромка, мм"):
                self.assertTrue((np.diff(blade[col]) < 0).all())
            tip = self.tables["summary"].D_mm.iloc[0] / 2 - 0.25
            self.assertAlmostEqual(blade["r, мм"].iloc[-1], tip)
            self.assertAlmostEqual(blade["r, мм"].iloc[0], self.tables["disks"].r_rim_mm.iloc[i - 1])
            self.assertAlmostEqual(
                blade["r, мм"].iloc[-1] - blade["r, мм"].iloc[0], blade["Высота на выходе, мм"].iloc[0]
            )

    def test_chords_and_section_areas(self):
        profiles = self.tables["profiles"]
        root_areas = {"РК1": 44.6950080243, "РК2": 34.4267969018}
        for name, group in profiles.groupby("Венец"):
            group = group.sort_values("Сечение")
            np.testing.assert_array_equal(group["Сечение"], np.arange(5))
            chord = group["bа, мм"] / np.sin(np.radians(group["Установка, °"]))
            np.testing.assert_allclose(chord, group["b, мм"], atol=1e-10, rtol=0)
            sign = -1 if name in root_areas else 1
            for col in ("b, мм", "b на чертеже, мм"):
                self.assertTrue((sign * np.diff(group[col]) > 0).all(), (name, col))
            if name in root_areas:
                np.testing.assert_allclose(
                    group["F, мм²"], root_areas[name] * np.linspace(1, 0.5, 5), atol=1e-7, rtol=0
                )
                self.assertLessEqual(group["Местное расширение"].max(), 1 + 1e-8)

    def test_rotor_angles_and_throats(self):
        p = self.tables["profiles"]
        rk = p[p["Венец"].str.startswith("РК")].sort_values(["Венец", "Сечение"])
        beta1 = rk["Угол потока на входе, °"]
        delta = beta1 - rk["Угол потока на выходе, °"]
        ref = 70 - delta * (0.127 + 0.0041 * delta)
        np.testing.assert_allclose(rk["Установка по с. 82, °"], ref)
        np.testing.assert_allclose(
            rk["bа по с. 82 при заданной хорде, мм"],
            rk["b, мм"] * np.sin(np.deg2rad(ref)),
        )
        self.assertTrue(rk["Входной клин γ₁, °"].between(10, 45).all())
        self.assertTrue(rk["Выходной клин γ₂, °"].between(2, 5).all())
        # Ч. 1, рис. 29. Только три сечения РК2 лежат в пределах оси абсцисс.
        use = rk["β₁ в пределах рис. 29"]
        np.testing.assert_array_equal(use, beta1.between(30, 150))
        np.testing.assert_allclose(rk.loc[use, "Входной клин γ₁, °"], [40, 38, 36])
        tips = rk[rk["Сечение"].eq(4)]
        np.testing.assert_allclose(tips["Вход по металлу минус поток, °"], [-2, -10])
        np.testing.assert_allclose(tips["Выходной клин γ₂, °"], 2)
        np.testing.assert_allclose(tips["Макс. толщина, мм"], [2.557, 1.611], atol=0.001)
        np.testing.assert_allclose(tips["Ошибка угла горла, °"], 0, atol=1e-7)

    def test_blades_and_disk_loads(self):
        b, d = self.tables["blades"], self.tables["disks"]
        self.assertTrue((b.K_tension >= 1.8).all())
        self.assertTrue((b.total_MPa > b.tension_MPa).all())
        np.testing.assert_allclose(b.total_MPa, [196.21, 211.43], atol=0.01)
        np.testing.assert_allclose(b.N_blade_N * b.Z, d.sr_rim_MPa * 2 * np.pi * d.r_rim_mm * d.width_mm)
        np.testing.assert_allclose(d.force_error_N, 0.0, atol=1.0e-6)
        np.testing.assert_allclose(d.peak_MPa, d.max_hole_MPa)
        self.assertTrue((d.min_K_yield > 1).all())
        self.assertTrue((self.tables["bolts"]["Срез при проверяемом Ø"] == "проходит").all())

    def test_life_separate_from_yield(self):
        curve = zhs6k_lm_points(20)
        for temp, _, s100, s1000 in ZHS6K_HANDBOOK:
            for sigma, log_h in [(s100, 2), (s1000, 3)]:
                if np.isfinite(sigma):
                    self.assertAlmostEqual(lm_sigma(temp * (20 + log_h), curve), sigma)
        self.assertTrue(np.isnan(lm_sigma(925 * 23, curve)))
        d1, d2 = self.tables["disks"].itertuples(index=False)
        self.assertLess(d1.rim_K_LM, 1.0)
        self.assertGreater(d1.unknown_fraction, 0.0)
        self.assertEqual(d1.status, "ниже ориентира")
        self.assertTrue(np.isnan(d2.rim_K_LM))
        self.assertEqual(d2.status, "неполные данные")
        self.assertEqual(d2.unknown_fraction, 1.0)

    def test_blisk_options_same_flow_and_temperature(self):
        tables = self.tables
        options = tables["comparison"]
        self.assertEqual(len(options), 8)
        self.assertGreater(tables["summary"].eta_tt_pct.iloc[0], 90)
        np.testing.assert_allclose(options.eta_tt_pct, tables["summary"].eta_tt_pct.iloc[0])
        for _, group in options.groupby("variant"):
            np.testing.assert_allclose(group.T_center_K, [750, 700])
            np.testing.assert_allclose(group.T_rim_K, tables["blades"].T_K)
        trial = tables["trial_disks"]
        b = tables["trial_blades"]
        self.assertTrue(b.graph_MPa.isna().all())
        np.testing.assert_allclose(b.N_blade_N, tables["blades"].N_blade_N * 8400 / 8160)
        np.testing.assert_allclose(
            b.N_blade_N * b.Z, trial.sr_rim_MPa * 2 * np.pi * trial.r_rim_mm * trial.width_mm
        )
        np.testing.assert_allclose(trial.peak_MPa, [428.976, 389.201], atol=0.01)
        self.assertTrue((trial.min_K_yield > 1.2).all())
        self.assertTrue((trial.fem_error_MPa < 0.01).all())
        self.assertTrue((trial.mesh_error_MPa < 0.01).all())
        self.assertTrue((tables["trial_bolts"]["Срез при проверяемом Ø"] == "проходит").all())

    def test_1000h_data_gap_is_not_a_pass(self):
        trial = self.tables["trial_disks"]
        self.assertTrue((trial.status == "неполные данные").all())
        self.assertGreater(trial.rim_K_LM.iloc[0], 1.2)
        self.assertTrue(np.isnan(trial.rim_K_LM.iloc[1]))
        self.assertTrue(np.isnan(self.tables["trial_blades"].K_LM_tension.iloc[1]))
        for row in trial.itertuples():
            field = self.tables["trial_disk_fields"]
            field = field[field.rotor == row.rotor]
            cold = field[field.T_K < row.LM_min_K]
            self.assertTrue(cold.margin.isna().all() and cold.allow_MPa.isna().all())
            self.assertAlmostEqual(row.cold_required_MPa, 1.2 * cold.peak_MPa.max())
            self.assertAlmostEqual(row.cold_scenario_MPa, 600.0)
            self.assertGreater(row.K_if_cold_reference, 1.2)

    def test_rim_depth_at_lower_center_temperature(self):
        sensitivity = self.tables["trial_thermal"]
        rows = sensitivity.query("rotor == 1 and T_center_K == 700").set_index("rim_depth_mm")
        self.assertEqual(rows.T_rim_K.nunique(), 1)
        self.assertLess(rows.loc[5.75, "known_min_margin"], 1.2)
        self.assertEqual(rows.loc[5.75, "status"], "ниже ориентира")
        self.assertGreater(rows.loc[9, "known_min_margin"], 1.2)
        self.assertEqual(rows.loc[9, "status"], "неполные данные")
        self.assertGreater(rows.loc[9, "cold_required_MPa"], rows.loc[5.75, "cold_required_MPa"])
