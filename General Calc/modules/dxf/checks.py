"""Независимые измерения геометрии DXF, проверка координат и сборка PDF."""

from collections import Counter

import ezdxf
import numpy as np
import pandas as pd
from ezdxf import bbox
from pypdf import PdfReader, PdfWriter

from ..geometry.profiles import ukr_section_properties
from .construction import ROW_TAGS
from .guides import NORMALS, TANGENTS, pressure_normals, tangent_segments
from .model import DrawingData
from .profiles import CAD_SECTIONS, CAD_VENETS, flow_rays, profile_flow_angles, blade_sheet_coordinates, profile_metal_edges


def dxf_area(entities):
    """Площадь в мм² только по прочитанным из DXF дугам и сплайну. Обход по концам."""
    pieces = []
    for e in entities:
        if e.dxftype() == "ARC":
            xy = np.array([tuple(v)[:2] for v in e.vertices(e.angles(4097))])
        else:
            curve = e.construction_tool()
            xy = np.array([tuple(v)[:2] for v in curve.points(np.linspace(0, curve.max_t, 4097))])
        pieces.append(xy)
    boundary = pieces.pop(0)
    while pieces:
        dist = np.array([np.linalg.norm(q[[0, -1]] - boundary[-1], axis=1) for q in pieces])
        u, direction = np.unravel_index(dist.argmin(), dist.shape)
        if dist.min() > 1e-7:
            raise ValueError("Разрыв в контуре DXF")
        q = pieces.pop(u)[:: (-1 if direction else 1)]
        boundary = np.vstack((boundary, q[1:]))
    np.testing.assert_allclose(boundary[0], boundary[-1], atol=1e-7, rtol=0.0)
    return abs(np.trapezoid(boundary[:, 0], boundary[:, 1]))


def check_hub_construction(model: DrawingData, space, stem):
    """Проверяем построения на правом профиле СА2 и левом РК2 по координатам DXF."""
    full = stem.startswith("1to1RESULT")
    first_sheet = stem in ("stage2_axial_A0", "01_stage2_A0")
    paired = first_sheet or full or stem == "stage2_profiles_channels"
    if first_sheet and len(space.query('LWPOLYLINE[layer=="AXIS"]')) != 6:
        raise ValueError(f"{stem}. Нужна ось канала у каждой из шести пар профилей")
    expected = {TANGENTS: [], NORMALS: []}
    if paired or stem in ("SA2_0", "RK2_0"):
        # Первые пары спинок на общих видах соответствуют втулке СА2 и РК2.
        backs = [
            np.asarray(e.control_points)[:, :2]
            for e in space.query("SPLINE")
            if e.dxf.layer in ("SUCTION", "NEIGHBOR_SUCTION", "NEIGHBORS")
        ]
        for i, (row, tag) in enumerate(CAD_VENETS):
            if not paired and stem != tag + "_0":
                continue
            section = model.sections[row, 0]
            blade = section.blade
            if paired:
                pair = backs[2 * i : 2 * i + 2]
                left, right = sorted(pair, key=lambda points: points[0, 0])
                selected = right if row == "СА2" else left
                factor = (right[0, 0] - left[0, 0]) / (1000 * section.spec.pitch_m)

                def project(xy):
                    return factor * blade_sheet_coordinates(1000 * xy, row)
            else:
                selected = backs[0]

                def project(xy):
                    return 1000 * xy

            # Сплайн листа начинается в входном конце средней линии, аналитический — на стыке с кромкой.
            start = (
                profile_metal_edges(model.profiles[row, 0])[0][0] / 1000
                if paired and not full
                else blade.suction.segments[0].evaluate(0.0)
            )
            offset = selected[0] - project(start)
            expected[TANGENTS].extend(project(np.array(list(tangent_segments(blade)))) + offset)
            if not first_sheet:
                expected[NORMALS].extend(project(np.array(list(pressure_normals(section)))) + offset)
    for layer, target in expected.items():
        lines = [e for e in space if e.dxf.layer == layer]
        if len(lines) != len(target):
            raise ValueError(f"{stem}, {layer}. Ожидалось {len(target)} отрезков, найдено {len(lines)}")
        if target:
            xy = np.array([[tuple(e.dxf.start)[:2], tuple(e.dxf.end)[:2]] for e in lines])
            np.testing.assert_allclose(xy, target, atol=1e-7, rtol=0.0, err_msg=f"{stem}, {layer}")


def sheet_cambers(space, count):
    curves = list(space.query('SPLINE[layer=="CAMBER"]'))
    if len(curves) != count or any(c.dxf.degree != 3 for c in curves):
        raise ValueError(f"На слое CAMBER должно быть {count} кубических сплайнов")
    layer = space.doc.layers.get("CAMBER")
    if not layer.is_on() or layer.is_frozen() or layer.dxf.linetype not in ("CENTER_LINE", "CAMBER_AXIS"):
        raise ValueError("Проверить видимость и тип средней линии профиля")
    return curves


def check_angle_vertices(space, cambers, model):
    """Сверяем вершины дуг и направления лучей с геометрией, прочитанной из DXF."""
    arcs = list(space.query('ARC[layer=="PROFILE_DIMS"]'))
    chords = list(space.query('LINE[layer=="CHORD"]'))
    sides = list(space.query('SPLINE[layer!="CAMBER"]'))
    if (len(arcs), len(chords), len(sides)) != (18, 12, 24):
        raise ValueError("Неполная разметка углов профилей")

    def xy(point):
        return np.asarray(point)[:2]

    errors = []
    for i, camber in enumerate(cambers):
        ends = np.asarray(camber.control_points)[[0, -1], :2]
        for wall in sides[2 * i : 2 * i + 2]:
            np.testing.assert_allclose(
                np.asarray(wall.control_points)[[0, -1], :2],
                ends,
                rtol=0.0,
                atol=1e-8,
                err_msg="Средняя линия не доходит до контура",
            )
    for i in range(len(cambers) // 2):
        main, neighbor = (np.asarray(c.control_points)[:, :2] for c in cambers[2 * i : 2 * i + 2])
        chord = main[-1] - main[0]
        line, extension = chords[2 * i : 2 * i + 2]
        np.testing.assert_allclose(
            [xy(line.dxf.start), xy(line.dxf.end), xy(extension.dxf.start)],
            [main[0], main[-1], main[-1]],
            rtol=0.0,
            atol=1e-8,
            err_msg="Привязка хорды к концам средней линии",
        )
        j, key, _ = CAD_SECTIONS[i // 2]
        row, _ = CAD_VENETS[i % 2]
        profile = model.profiles[row, j]
        angles = profile_flow_angles(profile, model.triangles, key, row)
        # Интерполяция угла и вычисление из компонент скорости дают небольшое расхождение.
        np.testing.assert_allclose(
            angles, [profile["beta_in_flow"], profile["beta_out_actual_flow"]], atol=0.005, rtol=0
        )
        vectors = (*flow_rays(angles, row == "РК2"), chord)
        for arc, vertex, v in zip(
            arcs[3 * i : 3 * i + 3], (neighbor[0], main[-1], main[-1]), vectors, strict=True
        ):
            errors.append(np.linalg.norm(xy(arc.dxf.center) - vertex))
            ends = np.array([xy(arc.start_point), xy(arc.end_point)])
            rays = (ends - vertex) / arc.dxf.radius
            k = np.argmin(np.abs(rays[:, 1]))
            np.testing.assert_allclose(rays[k, 1], 0.0, rtol=0.0, atol=1e-8)
            np.testing.assert_allclose(
                rays[1 - k],
                v / np.linalg.norm(v),
                rtol=0.0,
                atol=1e-8,
                err_msg="Луч угла не совпадает с направлением потока или хордой",
            )
    np.testing.assert_allclose(errors, 0.0, rtol=0.0, atol=1e-8, err_msg="Вершины углов вне кромок")
    return errors


def check_cad(model: DrawingData):
    output = model.output
    pages = [
        ("stage2_axial_A0", 1189, 841),
        ("02_blisk_A1", 841, 594),
        ("03_longitudinal_A0", 1189, 841),
        ("04_transverse_A0", 841, 1189),
    ]
    writer = PdfWriter()
    for title, w, h in pages:
        src = PdfReader(output.pdf / (title + ".pdf"))
        if len(src.pages) != 1:
            raise ValueError(title)
        box = src.pages[0].mediabox
        np.testing.assert_allclose(
            np.array([float(box.width), float(box.height)]) * 25.4 / 72, [w, h], atol=0.01
        )
        writer.add_page(src.pages[0])
    path = output.pdf / "course_drawings.pdf"
    writer.write(path)
    if len(PdfReader(path).pages) != 4:
        raise ValueError("Неполный комплект")
    report = []
    areas = {}
    # В соседних подкаталогах могут лежать отдельные расчётные варианты.
    folders = ("", "Сечения", "profiles", "Проточная часть")
    for path in sorted(p for folder in folders for p in (output.dxf / folder).glob("*.dxf")):
        doc = ezdxf.readfile(path)
        space = doc.modelspace()
        result = doc.audit()
        if result.errors or result.fixes or not len(space) or doc.units != ezdxf.units.MM:
            raise ValueError(f"Проверить структуру и единицы {path}")
        check_hub_construction(model, space, path.stem)
        if path.stem.startswith("1to1RESULT"):
            sheet_cambers(space, 20)
        elif path.stem in ("stage2_axial_A0", "02_blisk_A1"):
            curves = sheet_cambers(space, 12 if path.stem == "stage2_axial_A0" else 3)
            if path.stem == "stage2_axial_A0":
                check_angle_vertices(space, curves, model)
        counts = Counter(e.dxftype() for e in space)
        area = np.nan
        if path.parent == output.dxf / "Сечения":
            tag, idx = path.stem.split("_")
            name = {v: k for k, v in ROW_TAGS.items()}[tag]
            p = model.profiles[name, int(idx)]
            count = p["Z"] if idx == "0" and tag in ["SA2", "RK2"] else 1
            if (counts["ARC"], counts["SPLINE"]) != (4 * count, count):
                raise ValueError(path)
            edges = [e.dxf.radius for e in space.query('ARC[layer=="EDGES"]')]
            np.testing.assert_allclose(
                edges,
                [1000 * p["rLE"], 1000 * p["rTE"]],
                rtol=0.0,
                atol=1e-8,
                err_msg=f"Радиусы кромок {path.stem}, мм",
            )
            area = dxf_area(list(space)[:5])
            areas[name, int(idx)] = area
            np.testing.assert_allclose(area, 1e6 * p["area"], rtol=1e-6, atol=0.0)
            curve = space.query("SPLINE")[0]
            if curve.dxf.degree != 2:
                raise ValueError("Степень спинки")
            ext = bbox.extents(list(space)[:5])
            np.testing.assert_allclose(ext.size.x, 1000 * p["bax"], atol=0.001)
            # У всех пяти отрезков гладкого контура каждый конец имеет пару.
            pts = []
            for e in list(space)[:5]:
                pts.extend(
                    [e.start_point, e.end_point]
                    if e.dxftype() == "ARC"
                    else [e.control_points[0], e.control_points[-1]]
                )
            a = np.asarray([tuple(v) for v in pts])
            distance = np.linalg.norm(a[:, None] - a, axis=-1)
            np.testing.assert_allclose(np.partition(distance, 1, axis=1)[:, 1], 0, atol=1e-7)
        if path.stem == "02_blisk_A1":
            holes = space.query('CIRCLE[layer=="HOLES"]')
            if len(holes) != model.disk.bolt_count:
                raise ValueError("Число отверстий")
            for hole in holes:
                np.testing.assert_allclose(
                    [2 * hole.dxf.radius, np.linalg.norm(np.array(hole.dxf.center)[:2] - [176, 400])],
                    [model.disk.bolt_diameter_mm, model.disk.bolt_radius_mm],
                    atol=1e-7,
                )
        report.append(
            dict(
                file=path.relative_to(output.root).as_posix(),
                entities=len(space),
                area_mm2=area,
                splines=counts["SPLINE"],
                arcs=counts["ARC"],
                units="mm",
                errors=len(result.errors),
            )
        )
    if len(list((output.dxf / "Сечения").glob("*.dxf"))) != 20:
        raise ValueError("Нужно 20 сечений")
    for row in ("РК1", "РК2"):
        F = np.array([areas[row, j] for j in range(5)])
        np.testing.assert_allclose(F / F[0], 1.0 - np.arange(5) / 8, rtol=1e-6, atol=0.0)
        print(
            f"{row}, повторное измерение DXF, мм². Втулка {F[0]:.6f}, периферия {F[4]:.6f}, отношение {F[0] / F[4]:.7f}"
        )
    return pd.DataFrame(report)


def verify_xyz(model: DrawingData):
    output = model.output
    # Из сохранённой пространственной кривой вновь получаем развёртку и её интегралы.
    for i in (1, 2):
        section_areas = []
        for j in range(5):
            p = model.profiles[f"РК{i}", j]
            x, y, z = np.loadtxt(output.txt / "blisk_sections" / f"RK{i}" / f"{j}.txt").T
            r = p["radius"] * 1000
            np.testing.assert_allclose(np.hypot(y, z), r, rtol=0.0, atol=2e-9)
            xy = np.column_stack([x, r * np.unwrap(np.arctan2(y, z))])
            np.testing.assert_allclose(xy[0], xy[-1], rtol=0.0, atol=1e-8)
            prop = ukr_section_properties(xy * 0.001)
            np.testing.assert_allclose(
                prop["centroid"] * 1000, [model.blades[i]["data"].x_c_mm.iloc[0], 0.0], rtol=0.0, atol=1e-7
            )
            section_areas.append(prop["F"] * 1e6)
        np.testing.assert_allclose(
            section_areas, model.blades[i]["data"].F_mm2.to_numpy(), rtol=2e-6, atol=0.0
        )
        np.testing.assert_allclose(section_areas[0] / section_areas[4], 2.0, rtol=0.0, atol=5e-6)
