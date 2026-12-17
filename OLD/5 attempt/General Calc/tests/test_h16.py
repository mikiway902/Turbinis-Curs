"""Проверка расчёта без чтения выгрузок А20-14 и H16."""

import unittest
from dataclasses import replace
from math import pi

import numpy as np

from modules.h16 import CFG, compare, reference, sections, solve, target_angles
from modules.h16_selection import CASES, RINGS, build, operating_point, sensitivity
from modules.requirements import rotor_heights_mm
from modules.thermo.gas import integral, isentropic_T


class H16Tests(unittest.TestCase):
    def test_book_balances(self):
        for label in CASES:
            with self.subTest(case=label):
                t = operating_point(label)
                a, b = t["stages"]
                np.testing.assert_allclose(t["power"], 110000, atol=1e-5, rtol=0.0)
                self.assertAlmostEqual(a["Tstar"], b["T0"])
                self.assertAlmostEqual(a["pnext"], b["p0"])
                for s in (a, b):
                    self.assertAlmostEqual(s["a2"], 90.0, places=7)
                    for j in (1, 2):
                        h = s["l_c" if j == 1 else "l_l"]
                        area = pi * (t["d"] - h) * h
                        flow = area * s[f"p{j}"] * s[f"c{j}a"] / (s["R"] * s[f"T{j}"])
                        self.assertAlmostEqual(flow, t["G"])
                    self.assertAlmostEqual(
                        s["Lu"], s["H0"] - s["hc_eff"] - s["hl"] - s["hv"], places=5
                    )
                    self.assertAlmostEqual(
                        s["Lt"], s["Lu"] - s["hgap"] - s["hdisc"], places=5
                    )
                    self.assertGreater(
                        min(s["hgap"], s["hdisc"], s["hc_eff"], s["hl"]), 0
                    )
                den = (
                    t["cp"] * CFG.Tg * (1 - (b["pstar"] / a["p0"]) ** (CFG.R / t["cp"]))
                )
                self.assertAlmostEqual(t["eta"], (a["Lt"] + b["Lt"]) / den)
                self.assertGreater(t["eta"], t["ets"])
                self.assertAlmostEqual(
                    t["Lt"], t["cp"] * (CFG.Tg - b["Tstar"]), places=5
                )

    def test_actual_height_and_radial_law(self):
        for label, (_, _, _, i) in CASES.items():
            t = operating_point(label)
            np.testing.assert_allclose(
                rotor_heights_mm(t["stages"]).ravel(), np.array(RINGS[i]) - 0.25
            )
            row = compare(t, target_angles(reference()))
            self.assertTrue(row["height_ok"])
            self.assertGreaterEqual(row["rho_min"], 0)
            for s in t["stages"]:
                radial = sections(s)
                g = radial["inlet"]
                np.testing.assert_allclose(
                    np.degrees(np.arctan2(g.ca, g.cu)), s["a1"], atol=1e-10
                )
                np.testing.assert_allclose(
                    g.ca,
                    s["c1a"]
                    * (s["Dc"] / (2 * g.r)) ** np.cos(np.radians(s["a1"])) ** 2,
                )
                self.assertAlmostEqual(radial["residual"], g.m.iloc[-1] / t["G"] - 1)
                self.assertLess(abs(radial["residual"]), 0.005)
                self.assertGreater(abs(radial["residual"]), 1e-4)
                self.assertAlmostEqual(
                    radial["blade_sections"].out_r.iloc[-1], t["d"] / 2 - 0.00025
                )

    def test_comparison_and_compressor(self):
        main, high, alt = (operating_point(k) for k in ("H16-49", "H16-90", "H16-K75"))
        self.assertEqual(main["cfg"], high["cfg"])
        self.assertGreaterEqual(high["eta"], 0.90)
        self.assertGreaterEqual(main["eta"], 0.895)
        target = target_angles(reference())
        self.assertLess(
            compare(main, target)["rms_deg"], compare(high, target)["rms_deg"]
        )
        ad = isentropic_T(CFG.Ta, CFG.pa, CFG.pa * CFG.pi_k, cfg=CFG)
        self.assertAlmostEqual(integral(CFG.Ta, ad) / alt["up"]["Lk"], 0.75)
        self.assertGreater(alt["G"], main["G"])

    def test_no_extra_factor_or_partial_admission(self):
        for cfg in [
            replace(CFG, sigma_mix=0.99),
            replace(CFG, epsilon=0.8),
            replace(CFG, delta_rel=0.01),
        ]:
            with self.assertRaises(ValueError):
                solve(49000, 0.162, np.array(RINGS[0]) / 1000, 0.5, cfg)

    def test_sensitivity(self):
        values = sensitivity()
        for label in CASES:
            frame = values[values.case == label].sort_values("phi")
            self.assertTrue((np.diff(frame.eta_tt_pct) > 0).all())
            np.testing.assert_allclose(frame.power_kW, 110.0)
            self.assertAlmostEqual(
                frame.eta_tt_pct.iloc[-1], 100 * operating_point(label)["eta"]
            )

    def test_profiles(self):
        for label in CASES:
            with self.subTest(case=label):
                result = build(label)
                self.assertTrue(result["checks"].passed.all())
                df = result["table"]
                self.assertEqual(len(df), 20)
                self.assertLess(df.throat_error_deg.abs().max(), 1e-7)
                self.assertGreaterEqual(df.dmax_delta.min(), 0.0)
                self.assertLess(df.gamma_delta.abs().max(), 1.0)
                self.assertTrue((result["loads"].free_mm > 0).all())
                for name, group in df.groupby("row"):
                    if name.startswith("РК"):
                        np.testing.assert_allclose(
                            group.area_mm2, group.area_ref, rtol=1e-8
                        )
                        self.assertTrue((np.diff(group.chord_mm) < 0).all())
                    else:
                        self.assertTrue((np.diff(group.chord_mm) > 0).all())
