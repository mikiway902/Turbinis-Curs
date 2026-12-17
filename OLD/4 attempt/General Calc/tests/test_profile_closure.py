"""Независимые проверки ведомостей двух открытых РК."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.thermo.gas import integral, isentropic_T

OUT = Path(__file__).resolve().parents[1] / "export/CSV/PROFILE_CLOSURE"


def table(name):
    return pd.read_csv(OUT / f"{name}.csv")


class ProfileClosureTests(unittest.TestCase):
    def setUp(self):
        self.summary = table("summary").set_index("case")
        self.z = self.summary.loc[["Z30", "Z25", "Z20", "Z16"]]

    def test_hot_clearances_and_energy(self):
        self.assertFalse(self.summary.shrouded.any())
        self.assertTrue(self.summary.hot_gap_mm.between(0.154, 0.30).all())
        np.testing.assert_allclose(self.z.hot_gap_mm, [0.30, 0.25, 0.20, 0.16])
        self.assertTrue((np.diff(self.z.eta_tt_pct) > 0).all())
        self.assertTrue((np.diff(self.z.hgap_kJ_kg) < 0).all())
        self.assertTrue(table("balances").passed.all())
        for case, st in table("flow").groupby("case"):
            m = self.summary.loc[case]
            np.testing.assert_allclose(1000 * st.delta, m.hot_gap_mm, atol=1.0e-10, rtol=0.0)
            Dm = (st.Dc + st.Dl) / 2
            gap_loss = 1.37 * (1 + 1.6 * st.rho) * (1 + st.l_l / Dm) * st.delta / st.l_l * st.Lu
            np.testing.assert_allclose(gap_loss, st.hgap, rtol=1.0e-9)
            a, b = st.itertuples(index=False)
            H = integral(isentropic_T(a.T0, a.p0, b.pstar, a.alpha), a.T0, a.alpha)
            L = (st.Lu - gap_loss - st.hdisc).sum()
            self.assertAlmostEqual(m.eta_tt_pct, 100 * L / H, places=6)
            self.assertAlmostEqual(m.power_kW, 110.0, places=6)
            self.assertAlmostEqual(m.deficit_kJ_kg, (0.915 * H - L) / 1000, places=6)

    def test_stage_split(self):
        flow = table("flow").set_index(["case", "stage"])
        split = table("stage_split")
        self.assertEqual(len(split), 3 * len(self.summary))

        def drop(a, p):
            return integral(isentropic_T(a.T0, a.p0, p, a.alpha), a.T0, a.alpha)

        def value(a, quantity):
            if quantity == "H0":
                return drop(a, a.p2)
            if quantity == "Hstar":
                return drop(a, a.pstar)
            self.assertEqual(quantity, "Lt")
            return integral(a.Tstar, a.T0, a.alpha)

        for row in split.itertuples():
            st = flow.loc[row.case].sort_index()

            a, b = [value(x, row.quantity) / 1000 for x in st.itertuples()]
            np.testing.assert_allclose(
                [row.I_kJ_kg, row.II_kJ_kg, row.I_minus_II_kJ_kg], [a, b, a - b], atol=1.0e-6, rtol=0.0
            )
            np.testing.assert_allclose(
                [row.I_pct, row.II_pct], [100 * a / (a + b), 100 * b / (a + b)], atol=1.0e-6, rtol=0.0
            )

    def test_losses_and_inverse_estimate(self):
        s = table("losses")
        self.assertTrue((s["G / G кр"] < 1).all())
        self.assertTrue((self.summary.max_delta < 1e-5).all())
        z = s["ζ трения"] + s["ζ кромочные"] + s["ζ концевые по ч. 2"]
        np.testing.assert_allclose(np.sqrt(1 - z), s["Коэффициент в ступени"], atol=1.0e-5, rtol=0)
        self.assertTrue((self.summary.max_M < 1).all())
        for req in table("requirements").itertuples():
            self.assertLess(req.eta_ideal_first_rows_pct, 91.5)
            self.assertAlmostEqual(req.eta_required_pct, 91.5, places=6)
            co = table("stages").query("case==@req.case")[["phi", "psi"]].to_numpy().ravel()
            target = np.array([req.phi1, req.psi1, req.phi2, req.psi2])
            np.testing.assert_allclose((1 - target**2) / (1 - co**2), req.required_zeta_factor)

    def test_profiles(self):
        p = table("profiles")
        self.assertTrue((p.groupby("case").size() == 20).all())
        self.assertLess(p["Невязка угла горла, °"].abs().max(), 1.0e-6)
        self.assertLessEqual(p["Местное расширение"].max(), 1.02)
        self.assertTrue((p["Минимальный просвет, мм"] > 0).all())
        for (_, row), part in p.groupby(["case", "Венец"]):
            if row.startswith("РК"):
                area = part["F, мм²"].to_numpy()
                self.assertAlmostEqual(area[0] / area[-1], 2, places=6)
                for col in ["F, мм²", "Радиус входной кромки, мм", "Радиус выходной кромки, мм"]:
                    self.assertTrue((np.diff(part[col]) < 0).all())
        expected = p.query("case=='Z16'").set_index(["Венец", "Сечение"])
        groups = table("coordinates_Z16").groupby(["row", "j"])
        self.assertEqual(len(groups), 20)
        for key, points in groups:
            x, y = points.x_mm, points.y_mm
            area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
            self.assertAlmostEqual(area / expected.loc[key, "F, мм²"], 1, delta=0.0002)

    def test_strength_and_growth(self):
        b = table("blade_strength")
        np.testing.assert_allclose(b.force_N, b.quad_N, rtol=1e-6)
        np.testing.assert_allclose(b.K_total, b.sigma1000_MPa / b.total_MPa)
        self.assertTrue((b.loc[b.case != "Insert", "K_total"] > 1.8).all())
        self.assertLess(b.loc[b.case == "Insert", "K_total"].min(), 1.8)
        d = table("disk_summary")
        self.assertTrue(d.disk_allow_MPa.isna().all())
        self.assertTrue((table("alternative_material").unknown_fraction > 0).all())
        c = table("clearance")
        np.testing.assert_allclose(
            c.example_cold_mm + c.required_case_growth_mm - c.disk_growth_mm - c.blade_growth_mm,
            c.hot_gap_mm,
        )
        np.testing.assert_allclose(c.opening_limit_mm + c.hot_gap_mm, 0.30)
