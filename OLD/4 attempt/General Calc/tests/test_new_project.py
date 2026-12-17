"""Изоляция экспорта, связь расчётов NEW и проверка растяжения пера."""

import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modules.manual_strength import screen, section_estimate
from modules.new_native import NEW, native_cycle, native_search, read_inputs
from modules.output.exports import ExportPaths


class ExportTests(unittest.TestCase):
    def test_isolated_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            main = ExportPaths(root, "Основной")
            new = ExportPaths(root, "Основной", case="NEW")
            unit = ExportPaths(root, "1TO1", case="NEW")
            self.assertEqual(main.csv, root / "CSV")
            self.assertEqual(new.csv, main.csv / "NEW")
            self.assertEqual(new.md, main.md / "NEW")
            self.assertEqual(unit.csv, new.csv)
            self.assertEqual(new.dxf, root / "DXF" / "Основной" / "NEW")
            self.assertEqual(unit.dxf, root / "DXF" / "1TO1" / "NEW")
            for name in ("", "..", "a/b", "/absolute"):
                with self.assertRaises(ValueError):
                    ExportPaths(root, "Основной", case=name)


class StrengthTests(unittest.TestCase):
    def test_reference_speed_and_units(self):
        result = screen(53272, 0.0517922, 0.0729723)
        self.assertAlmostEqual(result["sigma_MPa"], 160.20491, places=5)
        self.assertAlmostEqual(result["n_ratio"] ** 2, result["stress_ratio"])
        self.assertAlmostEqual(result["area_m2"], math.pi * 0.1247645 * 0.0211801)
        self.assertAlmostEqual(
            screen(65000, 0.0517922, 0.0729723)["sigma_MPa"], result["sigma_MPa"] * (65000 / 53272) ** 2
        )
        self.assertFalse(screen(65000, 0.0517922, 0.0729723, limit_mpa=200.0)["below_limit"])
        with self.assertRaises(ValueError):
            screen(53272, 0.08, 0.07)

    def test_known_radial_integrals(self):
        rpm = 30700
        rho = 8400.0
        omega = math.pi * rpm / 30
        for areas, integral in [
            ([30, 30, 30], 0.08 * 0.02 + 0.02**2 / 2),
            ([30, 22.5, 15], 0.75 * 0.08 * 0.02 + 0.02**2 / 3),
        ]:
            force, stress = section_estimate(rpm, [80, 90, 100], areas, rho)
            self.assertAlmostEqual(stress, rho * omega**2 * integral / 1e6)
            self.assertAlmostEqual(force, 30 * stress)
        with self.assertRaises(ValueError):
            section_estimate(rpm, [70, 70], [25, 25], rho)


@unittest.skipUnless((NEW / "cycle" / "calculate.py").is_file(), "Нет соседней папки Turbinies-Curs-NEW")
class NewCycleTests(unittest.TestCase):
    def test_input_and_power_transfer(self):
        with patch.object(sys, "path", [str(NEW), *sys.path]):
            from modules.new_design import project_config
            from modules.thermo.gas import upstream

            c = read_inputs()
            cycle = native_cycle(c, 110 / c.ETA_P)
            self.assertAlmostEqual(cycle["prop_kW"], 110.0)
            self.assertAlmostEqual(
                cycle["gas_kg_s"], cycle["air_kg_s"] * (1 - c.G_UT) + cycle["fuel_kg_h"] / 3600
            )
            cfg = project_config(c, 110.0)
            self.assertAlmostEqual(upstream(cfg)["Tk"], cycle["Tk_K"], places=7)
            rows = native_search(c, cycle, 30700.0)["bound"]
            self.assertGreater(len(rows), 0)
            self.assertLess(max(x["max_u1_m_s"] for x in rows), min(x["required_u1_m_s"] for x in rows))
            self.assertFalse(any(x["possible_by_bound"] for x in rows))
