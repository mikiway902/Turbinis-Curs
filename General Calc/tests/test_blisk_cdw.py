"""Проверки геометрии модельного листа без запуска КОМПАС."""

import unittest
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import ezdxf
import numpy as np
from shapely import Polygon, box

from modules.kompas.blisk import (
    DETAILS,
    LONGITUDINAL,
    MODEL,
    detail_centers,
    export_sheet,
    hole_label,
    lower_tenth,
    mm,
    read_cambers,
    requirement_lines,
    stamp_fields,
)
from modules.kompas.blisk_axial import axial_section, drawing_sections
from modules.kompas.blisk_model import (
    Arc,
    Profile,
    Section,
    Wall,
    blade_edges,
    check_tips,
    clipped_paths,
    document,
    read_wheel,
)


class BliskDrawingTests(unittest.TestCase):
    def test_stamp_keeps_mass_and_scale_without_name_or_material(self):
        keys = SimpleNamespace(ksStPartNumber=1, ksStMaterial=3, ksStMass=5, ksStScale=6)
        wheel = SimpleNamespace(mass_kg=3.83214, material="Сталь 10 ГОСТ 1050-2013")
        self.assertEqual(stamp_fields(keys, wheel), {1: "", 3: "", 5: "3,832", 6: "2,5:1"})

    def test_requirements_keep_indents_and_follow_wheel(self):
        wheel = SimpleNamespace(blades=59, holes=range(8), pitch=42.5)
        rows = requirement_lines(wheel)
        self.assertEqual(len(rows), 10)
        self.assertEqual([s[:2] for s in rows if not s.startswith("      ")], [f"{i}." for i in range(1, 7)])
        self.assertEqual(rows[0], "1.*   Размеры для справок.")
        self.assertEqual(rows[1], "2.   Число лопаток 59. Угловой шаг 6,1017°.")
        self.assertEqual(rows[2:4], ["3.   В таблице R — расстояние от оси колеса", "      до плоскости сечения пера."])
        self.assertNotIn("отверст", " ".join(rows))
        wheel.blades = 60
        rows = requirement_lines(wheel)
        self.assertEqual(rows[1], "2.   Число лопаток 60. Угловой шаг 6°.")

    def test_requirements_for_solid_hub(self):
        rows = requirement_lines(SimpleNamespace(blades=59, holes=np.empty((0, 2))))
        self.assertEqual(rows, requirement_lines(SimpleNamespace(blades=59, holes=range(8))))

    def test_hole_callout_follows_model(self):
        self.assertEqual(hole_label(SimpleNamespace(holes=range(8), hole_radius=3)), "8 отв. ⌀6 H7*")
        self.assertEqual(hole_label(SimpleNamespace(holes=range(10), hole_radius=3.25)), "10 отв. ⌀6,5 H7*")

    def test_axial_dimensions_display(self):
        self.assertEqual(mm(29.77484413, 0), "30")
        self.assertEqual(mm(19.76587814, 0), "20")
        self.assertEqual(mm(lower_tenth(215.776), 1), "215,7")
        self.assertEqual(mm(lower_tenth(57.656852), 1), "57,6")
        self.assertEqual(mm(196.49, 1), "196,5")

    def test_quarter_circle_rational_spline(self):
        arc = Wall(
            np.array([[2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]),
            np.array([1.0, sqrt(0.5), 1.0]),
            np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        )
        np.testing.assert_allclose(arc.edge_radii(), [2.0, 2.0])
        xy = arc.coordinates()
        np.testing.assert_allclose(xy[[0, -1]], arc.points[[0, -1]])
        angles = np.pi / 4 * (1 - np.cos(np.linspace(0, np.pi, 10)))
        np.testing.assert_allclose(xy, 2 * np.column_stack((np.cos(angles), np.sin(angles))), atol=1e-7)

    def test_tip_gaps_and_overlap(self):
        for count, continuous in [(59, False), (61, True)]:
            edges = []
            for start in np.arange(count) * 360 / count + 89:
                edges.append(Arc(np.zeros(2), 108.0, start % 360, (start + 0.3) % 360))
                if not continuous:
                    edges.append(Arc(np.zeros(2), 108.0, (start + 0.3) % 360, (start + 5.9) % 360))
            result = check_tips(edges, 108.0, count, continuous)
            self.assertEqual(len(result), 0 if continuous else 2 * count)
            with self.assertRaises(ValueError):
                check_tips(edges[:-1], 108.0, count, continuous)
            edges[0].start += 0.02
            with self.assertRaises(AssertionError):
                check_tips(edges, 108.0, count, continuous)

    def test_detail_clips_hatch_and_keeps_fillet_with_external_center(self):
        arc = Arc(np.array([2.0, 0.0]), 1.5, 160.0, 200.0)
        cut = Section(
            [np.array([[-2.0, 0.0], [2.0, 0.0]])],
            [arc],
            [Polygon([(-2.0, 0.0), (2.0, 0.0), (2.0, 2.0), (-2.0, 2.0)])],
        )
        detail = cut.detail(np.zeros(2), 1.0)
        np.testing.assert_allclose(detail.paths[0], [[-1.0, 0.0], [1.0, 0.0]], atol=1e-8)
        self.assertAlmostEqual(detail.areas[0].area, np.pi / 2, places=3)
        self.assertEqual(detail.arcs, [arc])

    def test_no_sdk_access_to_original_or_export_into_blueprints(self):
        with self.assertRaisesRegex(ValueError, "blueprints"):
            read_wheel(None, None, MODEL)
        with self.assertRaisesRegex(ValueError, "blueprints"), document(None, None, LONGITUDINAL):
            self.fail("Открыт исходный продольник")
        with self.assertRaisesRegex(ValueError, "blueprints"):
            export_sheet(MODEL.parent, None, None)


class FrontViewTests(unittest.TestCase):
    def test_keep_only_chains_from_rim_to_tip(self):
        foot = np.array([[0, 9.5], [0, 10.1]])
        middle = np.array([[0, 14], [0, 10.1]])
        side = np.array([[0, 14], [0.2, 17], [0, 20]])
        other = np.array([[12, 16], [6, 8]])
        curves = [
            side,
            np.array([[0, 10.1], [1, 10.1]]),  # поперечная линия у обода
            np.array([[6, 8], [7, 9], [9, 12]]),  # внутренняя линия от обода
            foot,
            np.array([[0, 20], [1, 15]]),  # внутренняя линия от торца
            other,
            np.array([[0, 12], [0, 12.002]]),  # обрывок внутри пера
            middle,
        ]
        result = blade_edges(curves, 10, 20)
        self.assertEqual(len(result), 4)
        for actual, expected in zip(result, [side, foot, other, middle], strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_clip_partial_blade_after_finding_its_outer_endpoint(self):
        side = np.array([[-1, 10], [0, 12], [8, 15]])
        foot = np.array([[-1, 9], [-1, 10]])
        edges = blade_edges([side, foot], 10, 17)
        sector = list(clipped_paths(edges, box(-20, 0, 0, 20)))
        self.assertEqual(len(sector), 2)
        np.testing.assert_allclose(sector[0], [[-1, 10], [0, 12]])
        np.testing.assert_allclose(sector[1], foot)


class CamberTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / DETAILS / "profiles"
        self.folder.mkdir(parents=True)
        self.profiles = []
        self.expected = []
        for i, key in enumerate(("tip", "middle", "root")):
            doc = ezdxf.new()
            space = doc.modelspace()
            offset = np.array([-4.0 - i, 1.0 - i])
            length = 12.0 + 2 * i
            walls = []
            for layer, height in (("SUCTION", 2), ("PRESSURE", -1)):
                xy = np.array([[0, 0], [length / 2, height], [length, 0]])
                weights = np.array([1.0, 0.9, 1.0])
                space.add_rational_spline(xy, weights, degree=2, dxfattribs={"layer": layer})
                walls.append(Wall(xy + offset, weights, np.array([0, 0, 0, 1, 1, 1])))
            camber = np.array([[0, 0], [3, 0.3], [length - 3, 0.3], [length, 0]])
            space.add_open_spline(camber, degree=3, dxfattribs={"layer": "CAMBER"})
            doc.saveas(self.folder / f"RK2_{key}.dxf")
            self.profiles.append(Profile(108 - 10 * i, *walls))
            self.expected.append(camber + offset)

    def test_cambers_follow_section_order_and_sketch_origin(self):
        curves = read_cambers(self.profiles, self.root)
        for curve, expected in zip(curves, self.expected, strict=True):
            np.testing.assert_allclose(curve.control_points[:, :2], expected)

    def test_reject_swapped_sections(self):
        with self.assertRaisesRegex(ValueError, "RK2_tip"):
            read_cambers(self.profiles[::-1], self.root)

    def test_reject_changed_wall_even_if_both_edges_match(self):
        self.profiles[1].pressure.points[1, 1] += 0.1
        with self.assertRaisesRegex(ValueError, "RK2_middle"):
            read_cambers(self.profiles, self.root)


class AxialSectionTests(unittest.TestCase):
    def setUp(self):
        self.cut = Section(
            [np.array(xy) for xy in [[[-3, 0], [-3, 4]], [[3, 0], [3, 4]], [[0, 5], [0, 9]]]],
            [Arc(np.array([-2, 4]), 1, 90, 180), Arc(np.array([2, 4]), 1, 0, 90)],
            [Polygon([(-2, 0), (2, 0), (2, 5), (0, 9), (-2, 5)])],
        )
        self.sides = np.array([[[-1, 5.5], [-0.7, 9]], [[1, 5.5], [0.7, 9]]])
        self.edges = self.sides + [30, 0]
        offset = np.array([200, 300])
        root, tip = self.sides.transpose(1, 0, 2)
        self.lines = np.array([[[2, 5], [-2, 5]], self.sides[1], self.sides[0][::-1], tip, root]) + offset
        self.fillets = [
            Arc(offset + [-1.5, 5.5], 0.5, 270, 0),
            Arc(offset + [1.5, 5.5], 0.5, 180, 270),
        ]

    def test_blade_from_longitudinal_and_hatch_below_rim(self):
        axial = axial_section(self.cut, self.lines, self.fillets, self.edges)
        self.assertEqual(len(axial.paths), 7)
        np.testing.assert_allclose(axial.paths[2], [[-2, 5], [2, 5]])
        np.testing.assert_allclose(axial.paths[3:5], self.sides)
        np.testing.assert_allclose([a.center for a in axial.arcs[-2:]], [[-1.5, 5.5], [1.5, 5.5]])
        self.assertAlmostEqual(axial.areas[0].area, 20.0)
        self.assertAlmostEqual(axial.areas[0].bounds[3], 5.0)

    def test_reject_inconsistent_flow_path(self):
        self.edges[0, :, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "Ширина пера"):
            axial_section(self.cut, self.lines, self.fillets, self.edges)

    def test_reject_missing_fillet(self):
        with self.assertRaisesRegex(ValueError, "сопряжение пера"):
            axial_section(self.cut, self.lines, self.fillets[:1], self.edges)


class ProjectedEdgesTests(unittest.TestCase):
    def setUp(self):
        paths = [
            [[-6, 12], [8, 12]],
            [[8, 8], [-6, 8]],
            [[-5, 14], [-1, 14]],
            [[7, 14], [3, 14.2]],
            [[-3, 30], [-3, 33]],
            [[5, 33], [5, 30.05]],
        ]
        cut = Section([np.array(p) for p in paths], [], [Polygon([(-6, 12), (8, 12), (8, 14), (-6, 14)])])
        self.wheel = SimpleNamespace(section=cut, pitch=10.0 - 1e-12, hole_radius=2, rings=[0, 6, 14, 30])
        self.hub = np.array([1.0, 10.0]), 9.0
        self.rim = np.array([1.0, 31.0]), 5.0

    def test_projected_edges_follow_hole_shoulders_and_detail_circle(self):
        main, hub, rim = drawing_sections(self.wheel, self.hub, self.rim)
        ends = [[[-6, 12], [-6, 8]], [[8, 12], [8, 8]]]
        np.testing.assert_allclose(main.paths[-4:-2], ends)
        np.testing.assert_allclose(hub.paths[-2:], ends)
        np.testing.assert_allclose(main.paths[-2:], [[[-3, 30], [-3, 14]], [[5, 30.05], [5, 14.1]]])
        np.testing.assert_allclose(rim.paths[-2:], [[[-3, 30], [-3, 28]], [[5, 30.05], [5, 28]]])
        self.assertEqual(len(hub.paths), 6)
        self.assertEqual(len(rim.paths), 4)
        self.assertEqual(len(self.wheel.section.paths), 6)
        self.assertIs(main.areas, self.wheel.section.areas)

    def test_missing_shoulder_does_not_extend_to_hole(self):
        self.wheel.section.paths.pop(2)
        with self.assertRaisesRegex(ValueError, "уступ ступицы"):
            drawing_sections(self.wheel, self.hub, self.rim)

    def test_solid_hub_preserves_faces_without_extra_lines(self):
        wheel = self.wheel
        wheel.holes = np.empty((0, 2))
        wheel.hole_radius = 0
        del wheel.pitch
        wheel.section.paths[:2] = [np.array([[x, 6], [x, 14]]) for x in (-6, 8)]
        np.testing.assert_allclose(detail_centers(wheel)[0][0], self.hub[0])
        main, hub, rim = drawing_sections(wheel, self.hub, self.rim)
        self.assertEqual(len(hub.paths), 4)
        self.assertEqual(len(main.paths), len(wheel.section.paths) + 2)
        np.testing.assert_allclose(main.paths[-2:], [[[-3, 30], [-3, 14]], [[5, 30.05], [5, 14.1]]])
        self.assertEqual(len(rim.paths), 4)


if __name__ == "__main__":
    unittest.main()
