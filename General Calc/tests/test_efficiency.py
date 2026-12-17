"""Обратный расчёт высот и независимая сверка определений КПД."""

import unittest
from dataclasses import replace

import numpy as np

from modules.efficiency import Layout, geometry, metrics, solve_rings


class EfficiencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = Layout()
        cls.coef = (0.89, 0.90, 0.92, 0.92)
        cls.state = solve_rings(cls.layout, cls.coef)

    def test_ring_closure(self):
        a, b = self.state["stages"]
        h = [a["l_c"], a["l_l"], b["l_c"], b["l_l"]]
        np.testing.assert_allclose(np.array(h) * 1000, self.layout.heights_mm, atol=1e-8, rtol=0)
        np.testing.assert_allclose([a["phi"], a["psi"], b["phi"], b["psi"]], self.coef, atol=1e-9, rtol=0)
        self.assertAlmostEqual(self.state["power_W"], 110000, places=5)
        self.assertAlmostEqual(self.state["G"], 0.82817691157, places=8)
        self.assertEqual(self.state["geometry"][0], 30700)
        self.assertAlmostEqual(self.state["geometry"][1], 0.232)

    def test_efficiencies_include_disk_loss_and_exit_velocity(self):
        m = metrics(self.state)
        self.assertAlmostEqual(m["eta_tt_pct"], 77.075875043306, places=7)
        self.assertLess(m["eta_ts_pct"], m["eta_tt_pct"])
        self.assertLess(m["eta_tt_pct"], m["eta_blade_pct"])
        work = m["Lt_kJ_kg"] * 1000
        self.assertAlmostEqual(m["eta_blade_pct"] / m["eta_ts_pct"], 1 + m["ct_m_s"] ** 2 / (2 * work))
        self.assertAlmostEqual(m["eta_shaft_pct"], 100 * 110 * 3600 / (43000 * m["fuel_kg_h"]))
        # Дополнительное трение диска уменьшает все три КПД турбины при заданных сечениях.
        a, b = self.state["stages"]
        less = metrics(dict(self.state, stages=[dict(a, Lt=a["Lt"] - 1000, hdisc=a["hdisc"] + 1000), b]))
        for field in ("eta_ts_pct", "eta_tt_pct", "eta_blade_pct"):
            self.assertLess(less[field], m[field])
        self.assertAlmostEqual(m["eta_tt_pct"] - less["eta_tt_pct"], 100 / m["Hstar_kJ_kg"])

    def test_infeasible_inputs(self):
        for changes in (
            dict(pressure_split=1.0),
            dict(diameter_mm=40.0),
            dict(heights_mm=(18.0, 21.0, 20.0, 23.0)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                solve_rings(replace(self.layout, **changes), self.coef)
        with self.assertRaises(ValueError):
            solve_rings(self.layout, (1.1, 0.9, 0.92, 0.92))
        with self.assertRaisesRegex(ValueError, "Высота на входе"):
            geometry(replace(self.layout, heights_mm=(17.0, 19.0, 21.0, 23.0)), self.state)

    def test_radial_check_at_converged_coefficients(self):
        state = solve_rings(self.layout, (0.89387985595, 0.89795779235, 0.91753424467, 0.92755676713))
        _, radials = geometry(self.layout, state)
        self.assertAlmostEqual(metrics(state)["eta_tt_pct"], 77.35712537, places=6)
        for r in radials:
            self.assertLess(r["inlet"].M_c.max(), 1)
            self.assertLess(r["outlet"].M_w.max(), 1)
            self.assertTrue((r["sections"].in_beta > r["sections"].out_beta).all())


class LossComparisonTests(unittest.TestCase):
    def test_loss_terms_are_retained_in_manual_model(self):
        from unittest.mock import patch
        from modules.config import DEFAULT_CONFIG
        from modules.thermo.losses import cascade_loss_review

        flow = [{"section": j, "velocity": 300.0, "T": 1100.0} for j in range(2)]
        base = dict(
            Re_times_mu=10.0,
            suction=np.array([[0.0, 0.0], [0.014, 0.0]]),
            pressure=np.array([[0.0, 0.0], [0.012, 0.0]]),
            chord=0.010,
            throat_m=0.003,
            intersections=False,
            self_intersection=False,
            pitch=0.008,
            beta_out_flow=30.0,
            te=0.0005,
            height_out=0.020,
            radius=0.100,
        )
        profiles = {("РК1", j): dict(base, mass_fraction=float(j)) for j in range(2)}
        args = ({"cfg": DEFAULT_CONFIG}, None, None, profiles)
        with patch("modules.thermo.losses.cascade_inputs", return_value={"РК1": flow}):
            contour = cascade_loss_review(*args)[0].iloc[0]
            manual = cascade_loss_review(*args, manual_cascade=True)[0].iloc[0]
            self.assertAlmostEqual(contour["Смоченная длина, мм"], 26.0)
            self.assertAlmostEqual(manual["Смоченная длина, мм"], 20.0)
            self.assertAlmostEqual(manual["ζ трения"], manual["Cf"] * 0.020 / 0.004)
            self.assertAlmostEqual(manual["ζ кромочные"], 0.2 * 0.0005 / 0.004)
            self.assertAlmostEqual(manual["ζ сумма"], (manual["ζ трения"] + manual["ζ кромочные"]) * 1.4)
            self.assertGreater(manual["ζ концевые"], 0)
            self.assertGreater(contour["ζ сумма"], manual["ζ сумма"])
            profiles["РК1", 0]["intersections"] = True
            with self.assertRaises(ValueError):
                cascade_loss_review(*args, manual_cascade=True)

    def test_transition_and_gap_in_pitch_variant(self):
        from modules.config import DEFAULT_CONFIG

        layout = Layout(stagger=((23.0, 20.0), (40.5, 33.5), (34.0, 26.0), (47.3, 40.5)))
        coef = (0.89416461106, 0.91002193904, 0.92691289605, 0.93778131012)
        full = solve_rings(layout, coef)
        ideal = solve_rings(layout, coef, replace(DEFAULT_CONFIG, mu=1.0, sigma_mix=1.0))
        small = solve_rings(layout, coef, replace(DEFAULT_CONFIG, delta_min=0.0004))
        a, b = ideal["stages"]
        self.assertAlmostEqual(a["pstar"], b["p0"], places=6)
        self.assertLess(full["stages"][1]["p0"], full["stages"][0]["pstar"])
        self.assertAlmostEqual(metrics(full)["eta_tt_pct"], 78.56177235, places=6)
        self.assertGreater(metrics(ideal)["eta_tt_pct"], metrics(full)["eta_tt_pct"])
        for stage in small["stages"]:
            self.assertAlmostEqual(stage["delta"], 0.0004)
            self.assertGreater(stage["hdisc"], 0)
            self.assertGreater(stage["hgap"], 0)
            self.assertAlmostEqual(stage["Lt"], stage["Lu"] - stage["hgap"] - stage["hdisc"])
