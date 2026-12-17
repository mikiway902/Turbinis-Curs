"""Проверки нового канала и утолщённых сечений без чтения готовых выгрузок."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np
import pandas as pd

from docs.project.alpha11_stage2_cdw import Inputs, build_second
from docs.project.check_alpha11 import channel, sections, solve, thickness
from docs.project.rk2_thickness import SHAPES, export_section, fit_rotor, inspect_rotor
from modules.book import PROFILE_INPUT, build_profiles, cycle, rotor_sections
from modules.efficiency import metrics
from modules.geometry.curves import CircularArc
from modules.kompas import blades
from modules.thermo.gas import radial_stage


class Alpha11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = cycle()
        cls.t = solve(base)
        cls.ch = channel(cls.t)
        cls.rd = []
        for s in cls.t["stages"]:
            r = radial_stage(s, cls.t["geometry"], cls.t["cfg"], "alpha_const")
            r["blade_sections"] = rotor_sections(r, s["delta"])
            cls.rd.append(r)
        cls.design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
        _, _, cls.ref = build_profiles(base, cls.design)
        cls.profiles = sections(cls.t, cls.rd, cls.ch, cls.design, cls.ref, thick=True)

    def test_second_stage_two_arcs(self):
        profiles, table = build_second(self.t, self.rd, self.ch, self.design, self.ref, self.profiles)
        self.assertEqual(set(profiles), {(row, j) for row in ("СА2", "РК2") for j in range(5)})
        self.assertEqual(len(table), 10)
        for row, sign in (("СА2", 1), ("РК2", -1)):
            chords = table[table["Венец"] == row].sort_values("Сечение")["b на чертеже, мм"]
            self.assertTrue(np.all(sign * np.diff(chords) > 0))
        for key, p in profiles.items():
            first, last = p["vinogradov_section"].blade.pressure.segments
            self.assertIsInstance(first, CircularArc)
            self.assertIsInstance(last, CircularArc)
            np.testing.assert_allclose(first.evaluate(1), last.evaluate(0), atol=1e-12, rtol=0)
            a, b = first.evaluate(1, 1), last.evaluate(0, 1)
            np.testing.assert_allclose(a / np.linalg.norm(a), b / np.linalg.norm(b), atol=1e-9)
            self.assertAlmostEqual(p["area"], self.profiles[key]["area"], delta=1e-13)
            self.assertGreaterEqual(p["maximum_thickness_m"], self.profiles[key]["maximum_thickness_m"])
            x, d = thickness(p["vinogradov_section"], samples=10001)
            x0, d0 = thickness(self.profiles[key]["vinogradov_section"], samples=10001)
            subset = (x >= x0[0]) & (x <= x0[-1])
            self.assertTrue(np.all(d[subset] >= np.interp(x[subset], x0, d0)), key)
        with TemporaryDirectory() as tmp:
            Inputs(self.t, self.rd, profiles).write(Path(tmp))
            source = blades.Source(Path(tmp))
            self.assertEqual(source.counts, {"СА2": 29, "РК2": 31})
            self.assertEqual(sum(len(list(source.splines(i))) for i in range(6)), 36)
            for col, key in enumerate(blades.KEYS):
                alpha, beta = source.vector_angles(key, "inlet")
                self.assertAlmostEqual(alpha, 11, places=6)
                self.assertAlmostEqual(beta, profiles["РК2", 2 * col]["beta_in_flow"], delta=0.002)

    def test_rk2_thickness_positions(self):
        stage2, _ = build_second(self.t, self.rd, self.ch, self.design, self.ref, self.profiles)
        baseline = {**self.profiles, **stage2}
        self.assertEqual(set(SHAPES), {(20, 31), (30, 31), (20, 33)})
        for goal, count in SHAPES:
            with self.subTest(goal=goal, count=count):
                result = fit_rotor(self.t, self.rd, self.ch, self.design, baseline, goal, count)
                report = inspect_rotor(result, baseline, self.t["cfg"], goal)
                self.assertEqual(len(report), 5)
                self.assertEqual(report["Затылочный угол от 5 до 15°"].all(), count == 33)
                np.testing.assert_allclose(report["Центр, % bа"], goal, atol=0.01, rtol=0)
                for j in range(5):
                    for row in ("РК1", "СА1", "СА2"):
                        np.testing.assert_array_equal(result[row, j]["polygon"], baseline[row, j]["polygon"])
                    p = result["РК2", j]
                    self.assertEqual(p["Z"], count)
                    self.assertAlmostEqual(p["pitch"] * count, 2 * np.pi * p["radius"])
                    self.assertAlmostEqual(p["area"] / result["РК2", 0]["area"], 1 - j / 8)
                with TemporaryDirectory() as tmp:
                    target = Path(tmp) / "tip.dxf"
                    tip = result["РК2", 4]
                    export_section(tip, target)
                    drawing = ezdxf.readfile(target)
                    circle, = drawing.modelspace().query('CIRCLE[layer=="MAX_THICKNESS"]')
                    center = np.array(circle.dxf.center)[:2]
                    expected = 1000 * (tip["thickness_circle_center"] - tip["polygon"][0])
                    np.testing.assert_allclose(center, expected, atol=1e-9)
                    self.assertAlmostEqual(2 * circle.dxf.radius, 1000 * tip["maximum_thickness_m"])

    def test_hot_channel(self):
        self.assertAlmostEqual(self.t["power_W"], 110000, places=5)
        self.assertGreater(metrics(self.t)["eta_tt_pct"], 90)
        nodes = self.ch["stations"]
        np.testing.assert_allclose(nodes.continuity_residual, 0, atol=1e-9)
        for i, stage in enumerate(self.t["stages"]):
            self.assertAlmostEqual(stage["delta"], 0.00025)
            flow = self.rd[i]["inlet"]
            np.testing.assert_allclose(np.degrees(np.arctan2(flow.ca, flow.cu)), 11, atol=1e-8, rtol=0)
            rim = self.profiles[f"РК{i + 1}", 4]["radius"]
            self.assertAlmostEqual(self.t["geometry"][1] / 2 - rim, 0.00025)

    def test_sections_and_edges(self):
        for name in ("СА1", "РК1", "СА2", "РК2"):
            row = [self.profiles[name, j] for j in range(5)]
            old = [self.ref[name, j] for j in range(5)]
            np.testing.assert_allclose(
                [p["area"] / row[0]["area"] for p in row],
                [p["area"] / old[0]["area"] for p in old],
                atol=1e-9,
                rtol=0,
            )
            direction = -1 if name.startswith("РК") else 1
            self.assertTrue(np.all(direction * np.diff([p["chord"] for p in row]) > 0))
            if name.startswith("РК"):
                for k in ("rLE", "rTE"):
                    self.assertTrue(np.all(np.diff([p[k] for p in row]) < 0))
                np.testing.assert_allclose([row[j]["area"] / row[4]["area"] for j in (4, 2, 0)], [1, 1.5, 2])
            for p in row:
                self.assertAlmostEqual(p["throat_angle_deg"], p["beta_out_actual_flow"], places=7)

    def test_no_local_thinning(self):
        self.assertEqual(len(self.profiles), 20)
        for key, p in self.profiles.items():
            ref = self.ref[key]
            self.assertGreater(p["maximum_thickness_m"], ref["maximum_thickness_m"])
            x, d = thickness(p["vinogradov_section"], samples=10001)
            xo, do = thickness(ref["vinogradov_section"], samples=10001)
            subset = (x >= xo[0]) & (x <= xo[-1])
            self.assertTrue(np.all(d[subset] >= np.interp(x[subset], xo, do)), key)
            peak = np.argmax(d)
            self.assertTrue(np.all(np.diff(d[: peak + 1]) >= -1e-8), key)
            self.assertTrue(np.all(np.diff(d[peak:]) <= 1e-8), key)
