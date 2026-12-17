"""Проверка базы длительной прочности независимо от вывода ноутбука."""

import math
import unittest

import numpy as np

from modules.config import DiskGeometry
from modules.mechanics.disks import disk_case
from modules.mechanics.materials import (
    IN738C_REQUIREMENTS,
    STRENGTH_REQUIREMENTS,
    ZHS6U_RUPTURE_DATA,
)
from modules.mechanics.strength import _candidate_lm_rows


class ResourceTests(unittest.TestCase):
    def test_blade_uses_target_without_changing_material_data(self):
        req = STRENGTH_REQUIREMENTS
        self.assertEqual(req["life_hours"], 1000)
        self.assertEqual(IN738C_REQUIREMENTS["life_hours"], req["life_hours"])
        data = ZHS6U_RUPTURE_DATA.query("T_C == 900").set_index("life_h").sigma_MPa
        self.assertEqual(data.at[10000], 145)
        for hours in (1000, 10000):
            rows = _candidate_lm_rows(
                1,
                [{"sigma_normal_max_MPa": 150.0}],
                {"upper_K": 1173.15},
                {**req, "life_hours": hours},
                req["curve_points"],
            )
            self.assertAlmostEqual(rows[0]["allowable_MPa"], data.at[hours])
            self.assertEqual(rows[0]["passed"], hours == 1000)

    def test_disk_loads_unchanged_when_life_changes(self):
        disk = DiskGeometry(8, 42.5, 6, (28.83, 35.5, 49.5), (14.78, 24.785), (12.2, 9.46), 5.75, 0.75)
        blade = {
            "R": 86.7759956681,
            "width": 14.4504731746,
            "N": 5730.53952002,
            "Z": 61,
            "rho": 8400,
            "omega": 30700 * math.pi / 30,
        }

        def solve(hours):
            req = {**STRENGTH_REQUIREMENTS, "life_hours": hours}
            return disk_case(disk, blade, 750, 1142.08493642, 32, requirements=req)

        new, info = solve(1000)
        old, _ = solve(10000)
        np.testing.assert_allclose(new.peak_MPa, old.peak_MPa)
        self.assertTrue(new.life_hours.eq(1000).all())
        self.assertEqual(info["life_hours"], 1000)
        self.assertAlmostEqual(info["known_min_margin"], 0.768158, places=5)
        self.assertEqual(info["status"], "ниже ориентира")
        self.assertTrue(np.isnan(new.margin.iloc[0]))
        self.assertLess(new.margin.count(), old.margin.count())
