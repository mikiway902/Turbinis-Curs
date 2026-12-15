"""Проверка физических размеров в модели листа и PDF при масштабе 1:1."""

import numpy as np
import pandas as pd

from .checks import check_angle_vertices, check_hub_construction, sheet_cambers
from .model import DrawingData
from .profiles import (
    CAD_SECTIONS,
    CAD_VECTORS,
    CAD_VENETS,
    blade_sheet_coordinates,
    edge_chord,
    profile_metal_edges,
    profile_flow_angles,
    stage2_circles,
)
from .sheet import UNIT_SHEETS
from .unit import unit_thickness_circle


def check_unit_set(model: DrawingData, unit, sheets):
    """Измеряем геометрию в памяти и проверяем сохранённый PDF."""
    import ezdxf
    from pypdf import PdfReader

    report = []

    def measure(what, real, expected, tol=1e-5):
        actual = np.asarray(real, dtype=float)
        goal = np.asarray(expected, dtype=float)
        np.testing.assert_allclose(actual, goal, atol=tol, rtol=0.0, equal_nan=False, err_msg=what)
        report.append(
            dict(
                Лист=number,
                Проверка=what,
                Число=actual.size,
                **{"Макс. отклонение, мм": float(np.max(np.abs(actual - goal))), "Допуск, мм": tol},
            )
        )

    def axial_width(pair, axis):
        # Габарит контрольного многоугольника сплайна превышает габарит самой кривой.
        curves = []
        for entity in pair:
            curve = entity.construction_tool()
            curves.extend(v[axis] for v in curve.points(np.linspace(0, curve.max_t, 4097)))
        return np.ptp(curves)

    pdf = PdfReader(unit.pdf / "course_drawings_1TO1.pdf")
    if len(pdf.pages) != 4:
        raise ValueError("Неполный комплект 1:1")
    for number, (stem, w, h, _, _) in UNIT_SHEETS.items():
        doc = sheets[number]
        audit = doc.audit()
        if doc.units != ezdxf.units.MM or audit.fixes or audit.errors:
            raise ValueError(f"Проверить единицы и структуру {stem}")
        space = doc.modelspace()
        check_hub_construction(model, space, stem)
        if any(doc.header[key] != 1 for key in ("$DIMSCALE", "$DIMLFAC")):
            raise ValueError("Обнаружен размерный коэффициент")
        length = 50 if number == 4 else 100
        measure(
            "Контрольный отрезок модели",
            max(e.dxf.start.distance(e.dxf.end) for e in space.query('LINE[layer=="CHECK_1TO1"]')),
            length,
        )
        page = pdf.pages[number - 1]
        box = page.mediabox
        measure(
            "Формат страницы PDF", np.array([float(box.width), float(box.height)]) * 25.4 / 72, [w, h], 0.01
        )
        # Векторная линейка проверяется в координатах PDF (пункты по 1/72 дюйма).
        ops = page.get_contents().operations
        bars = [
            (float(b[0]) - float(a[0])) * 25.4 / 72
            for (a, c), (b, d) in zip(ops, ops[1:])
            if c == b"m"
            and d == b"l"
            and abs(float(a[1]) * 25.4 / 72 - (26 if number == 4 else 24)) < 0.001
            and abs(float(b[1]) - float(a[1])) < 0.001
            and abs(float(a[0]) * 25.4 / 72 - (32 if number == 4 else 31)) < 0.001
        ]
        measure("Контрольный отрезок PDF", max(bars), length, 0.001)
        # Контуры и средние линии проверяем раздельно, иначе CAMBER попадает в габарит пера.
        splines = list(space.query('SPLINE[layer!="CAMBER"]'))
        if number in (1, 2):
            # Восстанавливаем размещение от входного конца средней линии каждого профиля независимо от вида.
            if number == 1:
                keys = [
                    (row, tag, key)
                    for _, key, _ in CAD_SECTIONS
                    for row, tag in CAD_VENETS
                    for blade_index in range(2)
                ]
            else:
                keys = [("РК2", "RK2", key) for _, key, _ in reversed(CAD_SECTIONS)]
            cambers = sheet_cambers(space, len(keys))
            if len(splines) != 2 * len(keys):
                raise ValueError("Для каждой средней линии нужны обе стороны профиля")
            deviations = []
            for i, (row, tag, key) in enumerate(keys):
                points = np.loadtxt(unit.txt / "profiles" / f"{tag}_{key}_camber.txt")[:, :2]
                t = (1 - np.cos(np.linspace(0, np.pi, len(points)))) / 2
                curve = cambers[i].construction_tool()
                xy = np.array([tuple(v)[:2] for v in curve.points(t * curve.max_t)])
                local = points - points[0]
                origin = np.asarray(splines[2 * i].control_points)[0, :2]
                expected = origin + (blade_sheet_coordinates(local, row) if number == 1 else local)
                deviations.append(np.max(np.linalg.norm(xy - expected, axis=1)))
            measure("Средние линии — отклонение от точек КОМПАС", deviations, np.zeros(len(keys)))
        if number == 1:
            pairs = [(row, j) for j, _, _ in CAD_SECTIONS for row, _ in CAD_VENETS]
            # На каждую пару в порядке построения приходятся четыре отрезка и три дуги.
            dims = [e.dxf.start.distance(e.dxf.end) for e in space.query('LINE[layer=="PROFILE_DIMS"]')]
            arcs = [
                (e.dxf.end_angle - e.dxf.start_angle) % 360 for e in space.query('ARC[layer=="PROFILE_DIMS"]')
            ]
            vertex_errors = check_angle_vertices(space, cambers, model)
            measure("Вершины углов на концах средних линий", vertex_errors, np.zeros(18), 1e-8)
            lengths, angles = [], []
            section_keys = {j: name for j, name, _ in CAD_SECTIONS}
            for row, j in pairs:
                p = model.profiles[row, j]
                chord_mm, gamma = edge_chord(profile_metal_edges(p)[0])
                lengths.append([1000 * p["pitch"], 1000 * p["bax"], chord_mm, 1000 * p["throat_m"]])
                angles.extend((*profile_flow_angles(p, model.triangles, section_keys[j], row), gamma))
            for col, title in enumerate(("шаг", "осевая ширина", "хорда по кромкам", "горло")):
                measure("Размерные линии — " + title, dims[col::4], np.asarray(lengths)[:, col])
            np.testing.assert_allclose(
                arcs,
                angles,
                atol=1e-8,
                rtol=0.0,
                equal_nan=False,
                err_msg="Углы входа, выхода и установки профилей, градусы",
            )
            edges = list(space.query('CIRCLE[layer=="PROFILE_EDGES"]'))
            maxima = list(space.query('CIRCLE[layer=="PROFILE_DMAX"]'))
            if len(edges) != 2 * len(pairs) or len(maxima) != len(pairs):
                raise ValueError("В каждой паре нужны две окружности у выносок кромок и одна Dmax")
            # В arrowhead вершина треугольника совпадает с концом выноски.
            tips = [e.dxf.vtx0 for e in space.query('SOLID[layer=="DIM"]')]
            measure(
                "Стрелки диаметров на окружностях кромок",
                [min(abs(tip.distance(c.dxf.center) - c.dxf.radius) for tip in tips) for c in edges],
                np.zeros(len(edges)),
            )
            actual_centers, actual_diameters, expected_centers, expected_diameters = [], [], [], []
            expected_circle = []
            expected_arc = []
            for idx, key in enumerate(pairs):
                p = model.profiles[key]
                first, second = splines[4 * idx : 4 * idx + 2], splines[4 * idx + 2 : 4 * idx + 4]
                name = f"{key[0]}, сечение {key[1]}"
                measure(
                    name + " — ширина", [axial_width(side, 1) for side in (first, second)], p["bax"] * 1000
                )
                offset = np.asarray(second[0].control_points) - np.asarray(first[0].control_points)
                measure(name + " — шаг", np.linalg.norm(offset, axis=1), p["pitch"] * 1000)
                # Выбираем стороны по входным концам средних линий в сохранённом DXF.
                left, right = sorted(
                    (np.asarray(side[0].control_points)[0, :2] for side in (first, second)),
                    key=lambda point: point[0],
                )
                inlet, outlet = (left, right) if key[0] == "СА2" else (right, left)
                blade = p["vinogradov_section"].blade
                le, te = blade.leading_edge, blade.trailing_edge
                c_max, r_max = unit_thickness_circle(p)
                centers = np.array([1000 * le.center, 1000 * te.center, c_max])
                local = blade_sheet_coordinates(centers - profile_metal_edges(p)[0][0], key[0])
                expected_centers.extend(local + [inlet, outlet, outlet])
                expected_diameters.extend([2000 * le.radius, 2000 * te.radius, 2 * r_max])
                for circle in (edges[2 * idx], edges[2 * idx + 1], maxima[idx]):
                    actual_centers.append(tuple(circle.dxf.center)[:2])
                    actual_diameters.append(2 * circle.dxf.radius)
                _, diam, reduced, _, sample = stage2_circles(p)
                expected_circle.extend(diam[sample])
                expected_arc.extend(reduced[sample])
            measure("Центры окружностей кромок и Dmax", actual_centers, expected_centers)
            measure("Диаметры окружностей кромок и Dmax", actual_diameters, expected_diameters)
            for kind, title, expected in [
                ("CIRCLE", "Диаметры прохода", expected_circle),
                ("ARC", "Приведённые диаметры", expected_arc),
            ]:
                measure(title, [2 * e.dxf.radius for e in space.query(kind + '[layer=="CIRCLES"]')], expected)
            for a, b, tag, _ in CAD_VECTORS:
                lengths = [e.dxf.start.distance(e.dxf.end) for e in space.query("LINE") if e.dxf.layer == tag]
                expected = [
                    np.linalg.norm(model.triangles[key, k][a] - model.triangles[key, k][b])
                    for _, key, _ in CAD_SECTIONS
                    for k in ("inlet", "outlet")
                ]
                measure(tag + " — 1 мм на 1 м/с", lengths, expected)
        if number == 2:
            holes = list(space.query('CIRCLE[layer=="HOLES"]'))
            if len(holes) != model.disk.bolt_count:
                raise ValueError("Неполный вид блиска")
            measure("Диаметры отверстий", [2 * e.dxf.radius for e in holes], model.disk.bolt_diameter_mm)
            measure(
                "Диаметр расположения отверстий",
                [2 * e.dxf.center.distance((157, 263, 0)) for e in holes],
                2 * model.disk.bolt_radius_mm,
            )
            measure(
                "Торцевой вид",
                2 * max(e.dxf.radius for e in space.query('CIRCLE[layer=="SECTION"]')),
                2 * model.blades[2]["tip"],
            )
            measure(
                "Сечения I, II, III",
                [axial_width(splines[k : k + 2], 0) for k in (0, 2, 4)],
                [1000 * model.profiles["РК2", j]["bax"] for j in (4, 2, 0)],
            )
        if number in (2, 3):
            cuts = [
                np.asarray(e.get_points("xy"))
                for e in space.query('LWPOLYLINE[layer=="BLADES"]')
                if len(e) == 10
            ]
            expected = [
                model.blades[i]["tip"] - model.blades[i]["R"]
                for i in ([2] * 2 if number == 2 else [1, 2, 1, 2])
            ]
            measure("Высота пера в разрезе", [np.ptp(p[:, 1]) for p in cuts], expected)
        if number == 3:
            contours = [
                np.asarray(e.get_points("xy"))
                for e in space.query("LWPOLYLINE")
                if len(e) > 20 and e.dxf.layer in ("DIM", "SECTION")
            ]
            measure(
                "Длина проточной части в основном и дополнительном видах",
                [np.ptp(xy[:, 0]) for xy in contours],
                np.repeat(1000 * model.channel["contour"].x.max(), 3),
            )
            joint = [
                np.asarray(e.get_points("xy"))
                for e in space.query('LWPOLYLINE[layer=="SECTION"]')
                if len(e) == 4
            ]
            measure(
                "Стык — ширина дистанционной втулки",
                [np.ptp(joint[k][:, 0]) for k in (1, 4)],
                model.blades[2]["xc"] - model.blades[1]["xc"] - model.disk.hub_widths[1],
            )
        if number == 4:
            arcs = list(space.query('ARC[layer=="SECTION"]'))
            measure(
                "Радиусы концов пера на четырёх секторах",
                [e.dxf.radius for e in arcs if abs(e.dxf.radius - model.blades[1]["tip"]) < 0.01],
                np.repeat(model.blades[1]["tip"], 4),
            )
            measure(
                "Отверстия на поперечных разрезах",
                [2 * e.dxf.radius for e in space if e.dxf.layer == "HOLES"],
                model.disk.bolt_diameter_mm,
            )
    checks = pd.DataFrame(report)
    checks.to_csv(unit.csv / "scale_checks.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    return checks
