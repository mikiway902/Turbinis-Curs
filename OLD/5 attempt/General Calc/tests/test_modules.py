"""Проверки без запуска Jupyter и КОМПАС. Выполнять из General Calc."""

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ezdxf
import numpy as np
import pandas as pd

from modules.dxf.profiles import blade_sheet_coordinates, flow_rays, profile_flow_angles, profile_metal_edges
from modules.dxf.sheet import UNIT_SHEETS, unit_frame
from modules.dxf.unit import make_unit_sheet
from modules.output.exports import ExportPaths
from modules.thermo.gas import h, inv_h
from modules.kompas.blades import (
    CHANNEL_CENTER_Y,
    Source,
    blade_counts,
    check_line,
    draw_channel,
    mm,
    profile_labels,
    rotor_chord_nominal,
    velocity_scale_label,
)
from modules.output.tables import sample_wall_for_table, write_coordinates


class CalculationTests(unittest.TestCase):
    def test_enthalpy_round_trip(self):
        for temperature in (300.0, 749.0, 750.0, 751.0, 1250.0):
            self.assertAlmostEqual(inv_h(h(temperature, 3.0), 3.0), temperature)

    def test_metal_angles_are_independent_of_flow(self):
        for row, inlet, outlet, sign in (("СА2", 92.78, 21.67, -1), ("РК2", 66.94, 38.40, 1)):
            with self.subTest(row=row):
                p = dict(
                    beta_in_metal=inlet,
                    beta_out_metal=outlet,
                    beta_in_flow=44.78,
                    beta_out_actual_flow=22,
                    rLE=0.0006,
                    rTE=0.0003,
                    suction=np.array([[0, 0], [0.02, -0.01]]),
                )
                points, directions, _, front, rear, *_ = profile_metal_edges(p)
                np.testing.assert_allclose(np.linalg.norm(points - [front, rear], axis=1), [0.6, 0.3])
                tangents = blade_sheet_coordinates(directions, row) * [[-1], [1]]
                actual = [math.degrees(math.atan2(abs(y), sign * x)) for x, y in tangents]
                np.testing.assert_allclose(actual, [inlet, outlet], atol=1e-10)
                p.update(beta_in_flow=90.0, beta_out_actual_flow=12.0)
                np.testing.assert_array_equal(profile_metal_edges(p)[0], points)


class DrawingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"Венец": row, "Z": str(z)} for row, z in (("СА2", 41), ("РК2", 53)) for _ in range(5)]

    def test_profile_dimensions_follow_velocity_triangles(self):
        triangles = {
            ("root", "inlet"): [[0, 0], [2, 0], [3, 1]],
            ("root", "outlet"): [[0, 0], [1, 0], [0, 2]],
        }
        profile = dict(beta_in_flow=90, beta_in_metal=93, beta_out_metal=11)
        for row, expected in (("СА2", [90, 18.43494882]), ("РК2", [45, 63.43494882])):
            angles = profile_flow_angles(profile, triangles, "root", row)
            np.testing.assert_allclose(angles, expected)
            rays = flow_rays(angles, row == "РК2")
            x, y = rays.T
            np.testing.assert_allclose(np.degrees(np.arctan2(y * [1, -1], x if row == "РК2" else -x)), expected)

    def test_triangle_angles_preserve_swirl_direction(self):
        triangles = {
            ("tip", "inlet"): [[0, 0], [2, 0], [1, 1]],
            ("tip", "outlet"): [[0, 0], [2, 0], [1, 1]],
        }
        np.testing.assert_allclose(profile_flow_angles({}, triangles, "tip", "РК2"), [135, 45])
        source = SimpleNamespace(velocity={
            ("tip", station, name): vector
            for station in ("inlet", "outlet")
            for name, vector in (("C", [-1, -1]), ("W", [1, -1]))
        })
        np.testing.assert_allclose(Source.vector_angles(source, "tip", "inlet"), [45, 135])
        np.testing.assert_allclose(Source.vector_angles(source, "tip", "outlet"), [135, 45])

    def test_velocity_scale_in_paper_units(self):
        self.assertEqual(velocity_scale_label(1 / 4), "Масштаб 0,25 мм/(м/с)")
        self.assertEqual(velocity_scale_label(1 / 8), "Масштаб 0,125 мм/(м/с)")

    def test_profile_dimensions_keep_automatic_nominal_when_possible(self):
        self.assertIsNone(rotor_chord_nominal(19.24992467))
        self.assertIsNone(rotor_chord_nominal(16.2 - 1e-12))
        self.assertEqual(rotor_chord_nominal(15.86453819), "15,8")
        self.assertEqual(rotor_chord_nominal(15.96836437), "15,9")
        self.assertEqual(mm(13.01962, 1), "13")
        self.assertEqual(mm(10.26209, 1), "10,3")

    def test_kompas_checks_font_of_labels_and_indices(self):
        sdk = SimpleNamespace(ITextFont=lambda item: item, constants=SimpleNamespace(ksTItLowerDeviation=5))
        line = Mock()
        main, index = Mock(), Mock()
        line.GetTextItems.return_value = [main, index]
        for item, text, kind in ((main, "R", 0), (index, "вт", 5)):
            item.GetStr.return_value = text
            item.GetItemType.return_value = kind
            item.IsItalic.return_value = True
        main.GetHeight.return_value = 5.0
        index.GetHeight.return_value = 3.33333325
        self.assertEqual(check_line(sdk, line), "Rвт")
        index.GetHeight.return_value = 2.22222209
        self.assertEqual(check_line(sdk, line, index_height=5 * 4 / 9), "Rвт")
        with self.assertRaises(ValueError):
            check_line(sdk, line)
        index.GetHeight.return_value = 5.0
        with self.assertRaises(ValueError):
            check_line(sdk, line)
        index.GetHeight.return_value = 5 * 2 / 3
        main.IsItalic.return_value = False
        with self.assertRaises(ValueError):
            check_line(sdk, line)

    def test_unit_sheets_render_without_dxf_files(self):
        builders = ("unit_stage", "unit_blisk", "sheet_three", "sheet_four")
        with TemporaryDirectory() as folder, patch("modules.dxf.unit.render_sheet") as render:
            paths = ExportPaths(folder, "1TO1")
            for number, name in enumerate(builders, 1):
                sheet = unit_frame(number)
                with patch("modules.dxf.unit." + name, return_value=sheet):
                    doc = make_unit_sheet(None, number, paths)
                self.assertIs(doc, sheet.doc)
                stem, width, height, *_ = UNIT_SHEETS[number]
                render.assert_called_with(
                    doc, paths.pdf / f"{stem}.pdf", paths.jpeg / f"{stem}.jpeg", 85, width, height
                )
            self.assertEqual(list(paths.dxf.iterdir()), [])

    def test_blade_labels_by_section(self):
        source = SimpleNamespace(
            counts=blade_counts(self.rows[::-1]),
            rows=[{"r₁, мм": "88", "r₂, мм": "87"}] * 3,
            rho=["0,4"] * 3,
        )
        labels = ["".join(parts) for _, parts in profile_labels(source)]
        self.assertIn("Сопловой аппарат (Zса = 41)", labels)
        self.assertIn("Рабочее колесо (Zрк = 53)", labels)
        self.assertEqual(len(labels), 8)
        self.assertEqual(sum(label.endswith("=88 мм    ρ=0,4") for label in labels), 3)
        self.assertEqual(sum(label.endswith("=87 мм") for label in labels), 3)

    def test_missing_or_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            blade_counts(self.rows[:5])
        self.rows[0]["Z"] = "33"
        with self.assertRaises(ValueError):
            blade_counts(self.rows)

    def test_reduced_channels_share_midheight(self):
        # У половин разные высоты и радиусы. Совмещение первых центров здесь даёт ошибку.
        space = ezdxf.new().modelspace()
        arcs, outlines = [], []
        for side, top, radius in ((-1, 21, 2.0), (1, 18, 3.0)):
            angle = -90 * side
            for k in range(8):
                arcs.append(space.add_arc((9, top - k), radius - k / 10, angle, angle + 180))
            outlines.append(space.add_lwpolyline([(9 + side * radius, top), (9 + side, top - 7)]))
        axis = space.add_line((9, 0), (9, 30))
        source = Mock()
        source.group.side_effect = [[axis], arcs, outlines]
        sheet = Mock(scale=5.0)
        draw_channel(sheet, source, 0, 172.0)
        self.assertEqual(sheet.arc.call_count, 16)
        for i, outline in enumerate(outlines):
            half = sheet.arc.call_args_list[8 * i : 8 * (i + 1)]
            low = min(call.args[0][1] - call.args[1] for call in half)
            high = max(call.args[0][1] + call.args[1] for call in half)
            self.assertAlmostEqual((high + low) / 2, CHANNEL_CENTER_Y)
            self.assertAlmostEqual(half[0].args[0][1] - half[-1].args[0][1], 7 * sheet.scale)
            relative = np.asarray(outline.get_points("xy")) - np.asarray(arcs[8 * i].dxf.center)[:2]
            placed = sheet.poly.call_args_list[i].args[0] - half[0].args[0]
            np.testing.assert_allclose(placed, relative * sheet.scale)
        start, end, _ = sheet.line.call_args.args
        np.testing.assert_allclose((start + end) / 2, [172.0, CHANNEL_CENTER_Y])

    def test_table_and_output_layout(self):
        wall = np.column_stack((np.linspace(0, 20, 200), np.zeros(200)))
        sample = sample_wall_for_table(wall)
        np.testing.assert_array_equal(sample[[0, -1]], wall[[0, -1]])
        with self.assertRaises(ValueError):
            sample_wall_for_table(wall[:3])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = ExportPaths(root, "Основной")
            other = ExportPaths(root, "1TO1")
            self.assertEqual(paths.csv, other.csv)
            self.assertNotEqual(paths.dxf, other.dxf)
            columns = pd.MultiIndex.from_product([("I", "II", "III"), ("Спинка", "Корытце"), ("X", "Y")])
            file, target = write_coordinates(paths, pd.DataFrame(np.tile(sample, 6), columns=columns))
            self.assertEqual(target.parent, root / "TBL")
            with file.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 11)
            self.assertTrue(all(len(row) == 13 for row in rows))
            self.assertEqual(rows[0][1], "I / Спинка / X")


if __name__ == "__main__":
    unittest.main()
