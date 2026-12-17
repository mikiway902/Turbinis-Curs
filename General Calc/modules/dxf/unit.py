"""Геометрия листов 1:1 и размерные выноски."""

import numpy as np
from scipy.optimize import least_squares

from ..geometry.profiles import _book_inside, _book_max_inscribed_circle, _book_point_distance
from .assembly import sheet_four, sheet_three
from .blisk import disk_cut, face_view
from .model import DrawingData
from .profiles import (
    CAD_SECTIONS,
    CAD_VENETS,
    common_velocity_vertices,
    draw_blade_splines,
    edge_chord,
    split_profile,
    profile_metal_edges,
    profile_flow_angles,
    flow_rays,
    profile_mean_line,
    stage2_circles,
)
from .render import render_sheet
from .sheet import UNIT_SHEETS, grid_table, label, mm, unit_frame
from .stage import (
    draw_reduced_channels,
    draw_velocity_pair,
    local_stage_reaction,
    profile_sheet_bounds,
    profile_view,
)


def unit_thickness_circle(p):
    """Центр и радиус Dmax в мм по общей нормали к спинке и корытцу (Виноградов, с. 44–46)."""
    blade = p["vinogradov_section"].blade
    sides = (blade.suction, blade.pressure)
    # Глобальный поиск на расчётном контуре задаёт область максимума.
    # На самом чертеже уточняем точки касания на аналитических кривых.
    seed = p["thickness_circle_center"]
    grid = np.linspace(0.0, 1.0, 101)
    guess = [grid[np.argmin(np.linalg.norm(side.evaluate(grid) - seed, axis=1))] for side in sides]

    def normals(uv):
        u, v = uv
        diameter = blade.suction.evaluate(u) - blade.pressure.evaluate(v)
        tangents = np.array([blade.suction.evaluate(u, 1), blade.pressure.evaluate(v, 1)])
        return (tangents @ diameter) / np.linalg.norm(tangents, axis=1) / p["maximum_thickness_m"]

    fit = least_squares(normals, guess, bounds=(0.0, 1.0), gtol=1e-14)
    np.testing.assert_allclose(fit.fun, 0.0, atol=1e-9, err_msg="Нет общей нормали в сечении Dmax")
    a, b = [side.evaluate(t) for side, t in zip(sides, fit.x, strict=True)]
    center, radius = (a + b) / 2, np.linalg.norm(a - b) / 2
    tol = p["discretization_error_m"]
    np.testing.assert_allclose(radius, p["maximum_thickness_m"] / 2, atol=2 * tol, rtol=0.0)
    # Сгущённый контур рассчитан с допустимой стрелой прогиба tol/256.
    if not _book_inside(center, p["polygon"]):
        raise ValueError("Центр Dmax вне профиля")
    np.testing.assert_allclose(
        _book_point_distance(center, p["polygon"])[0],
        radius,
        atol=tol / 256 + 1e-12,
        rtol=0.0,
        err_msg="Окружность Dmax выходит за контур",
    )
    return 1000 * center, 1000 * radius


def unit_profile(s, p, circles, x, y, row, *, angles, hub, compact=False):
    """Пара в масштабе 1:1. Отступы выносок и высота текста заданы на бумаге в мм."""
    bounds = profile_sheet_bounds(p, circles, row)
    view, split = profile_view(s, p, circles, (x, y), row, 1.0, bounds, hub=hub)
    rotor = row == "РК2"
    side = 1 if rotor else -1  # сторона выхода потока на листе
    pitch = 1000 * p["pitch"]
    width = 1000 * p["bax"]
    step = np.array([0.0, pitch])
    nose, tail = 1000 * p["suction"][[0, -1]]

    # Хорда соединяет точки на контуре, осевая ширина измеряется по габариту.
    front, rear = view(split)
    chord = rear - front
    along = chord / np.linalg.norm(chord)
    normal = side * np.array([-along[1], along[0]])
    s.line(front, rear, "CHORD")
    gap = 20.0 if rotor else 10.0

    # Шаг по выходным кромкам и осевая ширина по крайним точкам правой лопатки.
    a, b = view([split[1], split[1] + step])
    below = a[1] - 17
    for point in (a, b):
        s.line(point, (point[0], below - 1.5))
    s.arrow((a[0], below), (b[0], below), "PROFILE_DIMS", size=1.6, both=True, filled=True)
    label(s, (a[0] + b[0]) / 2, below - 4.7, "t=" + mm(pitch), 2.8)
    top, bottom = view([nose, tail] if rotor else [nose + step, tail + step])
    outer = x + (37 if rotor else 28)
    width_start = top + [1.2, 0] if rotor else top
    if rotor and rear[1] + (gap + 1.5) * normal[1] < top[1]:
        # Прерываем выносную линию ширины под наклонной надписью хорды.
        cross = front[0] + (gap - (top[1] - front[1]) * normal[1]) / normal[0]
        s.line(width_start, (cross + 0.5, top[1]))
        s.line((cross + 5.7 / normal[0], top[1]), (outer + 1.0, top[1]))
    else:
        s.line(width_start, (outer + 1.0, top[1]))
    # Выносная ширины не дублирует горизонтальный луч выходных углов РК.
    s.line((rear[0] + 21.0, bottom[1]) if rotor else bottom, (outer + 1.0, bottom[1]))
    s.arrow((outer, top[1]), (outer, bottom[1]), "PROFILE_DIMS", size=1.6, both=True, filled=True)
    s.text("ba=" + mm(width), (outer + 5.2, (top[1] + bottom[1]) / 2), 2.8, align="center", rotation=90)

    for point, clearance in ((front, 2.5 if rotor else 0.5), (rear, 0.5)):
        s.line(point + clearance * normal, point + (gap + 1.5) * normal)
    s.arrow(front + gap * normal, rear + gap * normal, "PROFILE_DIMS", size=1.6, both=True, filled=True)
    s.text(
        "b=" + mm(np.linalg.norm(chord)),
        (front + rear) / 2 + (gap + 1.5) * normal,
        2.8,
        align="center",
        rotation=np.degrees(np.arctan2(-normal[0], normal[1])),
    )

    def callout(point, elbow, text, sign, *, arrow=False):
        elbow = np.asarray(elbow)
        if arrow:
            s.arrow(elbow, point, size=1.35, filled=True)
        else:
            s.line(point, elbow)
        s.line(elbow, elbow + [sign * (1.95 * len(text) + 2), 0])
        s.text(text, elbow + [sign * 1.1, 1.1], 2.8, align="left" if sign == 1 else "right")

    # Входная кромка на исходном профиле, выходная и Dmax на соседнем.
    # Из-за зеркального вида РК исходная лопатка у СА слева, у РК справа.
    c_max, r_max = unit_thickness_circle(p)
    s.circle(view(c_max + step), r_max, "PROFILE_DMAX")

    # Окружность кромки и стрелка её диаметра используют один центр и радиус.
    _, _, _, c_le, c_te, r_le, r_te = profile_metal_edges(p)
    for center, radius, delta, sign in (
        (view(c_le), r_le, np.array([8, 20] if rotor else [3, 24]), side),
        (view(c_te + step), r_te, np.array([-side * 12, -22]), -side),
    ):
        s.circle(center, radius, "PROFILE_EDGES")
        contact = center + radius * delta / np.linalg.norm(delta)
        callout(contact, center + delta, "⌀" + mm(2 * radius), sign, arrow=True)
    throat = view(1000 * p["throat_contacts"])
    s.arrow(*throat, "PROFILE_DIMS", size=0.75, both=True, filled=True)
    callout(
        throat.mean(axis=0),
        (x - side * (26 if compact else 31), bottom[1] - 10),
        "⌀" + mm(np.linalg.norm(throat[1] - throat[0])),
        -side,
        arrow=True,
    )

    # Вход на соседнем профиле, выход и угол хорды на исходном.
    inlet = view(split[0] + step)
    upstream, downstream = flow_rays(angles, rotor)
    reference = 0.0 if rotor else np.pi
    radius = pitch - r_le - 1.4 if rotor else 9.0
    s.line(inlet, inlet + [side * (radius + 1.0), 0.0])
    s.line(inlet, inlet + (radius + 2.0) * upstream)
    mark, angle = s.angle(inlet, radius, upstream, reference, layer="PROFILE_DIMS")
    elbow = (x + (2 if rotor else 23), y + 30)
    callout(mark, elbow, ("β₁=" if rotor else "α₀=") + mm(angle, 1) + "°", -side)

    # Обе дуги на выходе имеют одну вершину в выходном конце средней линии.
    s.line(rear, rear + [20 * side, 0.0])
    s.line(rear, rear + 13 * downstream)
    s.line(rear, rear + 20 * along, "CHORD")
    leader = (31 if compact else 34) if rotor else 36
    angle_offset = -6.0 if rotor else (-4.2 if compact else -2.6)
    for radius, vector, name, dy in (
        (10.0, downstream, "β₂" if rotor else "α₁", angle_offset),
        (18.0, along, "γ", -19.0),
    ):
        mark, angle = s.angle(rear, radius, vector, reference, layer="PROFILE_DIMS")
        callout(
            mark, (x + side * leader, bottom[1] + dy), name + "=" + mm(angle, 1) + "°", side
        )
    return 2 * r_max


def unit_stage(model: DrawingData):
    s = unit_frame(1)
    s.doc.layers.new("PROFILE_DIMS", dxfattribs={"lineweight": 18})
    for layer in ("PROFILE_EDGES", "PROFILE_DMAX"):
        s.doc.layers.new(layer, dxfattribs={"lineweight": 13})
    circles = {
        (row, j): stage2_circles(model.profiles[row, j]) for row, _ in CAD_VENETS for j, _, _ in CAD_SECTIONS
    }
    # При масштабе 1 мм на 1 м/с перестраиваем сетку под габарит треугольников.
    pairs = [
        np.vstack([common_velocity_vertices(model.triangles[key, k]) for k in ("inlet", "outlet")])
        for _, key, _ in CAD_SECTIONS
    ]
    wide = max(np.ptp(pair[:, 0]) for pair in pairs) > 798
    tall = max(-pair[:, 1].min() for pair in pairs) > 227
    border, mid, center = (288, 157, 730) if wide else (373, 199, 773)
    columns = (76, 157, 238) if wide else (86, 199, 312)
    levels = (787, 531, 289) if tall else (784, 538, 292)
    rules = (795, 538, 296) if tall else (795, 549, 303)
    label(s, mid, 804, f"Сопловой аппарат (Zса = {model.profiles['СА2', 0]['Z']})", 10)
    label(s, mid, 580, f"Рабочее колесо (Zрк = {model.profiles['РК2', 0]['Z']})", 10)
    label(s, center, 809, "Треугольники скоростей РК2     /     1 мм = 1 м/с", 10)
    s.line((border, 63), (border, 825), "GRID")
    for v in rules:
        s.line((border, v), (1172, v), "GRID")
    s.line((31, 63), (1172, 63), "GRID")

    # Три колонки соответствуют тем же сечениям, что и три ряда треугольников справа.
    names = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")
    data = [
        ["Параметр"],
        ["Шаг t, мм"],
        ["Хорда b, мм"],
        ["Ширина ba, мм"],
        ["Горло a, мм"],
        ["⌀ входной кромки, мм"],
        ["⌀ выходной кромки, мм"],
        ["Макс. толщина, мм"],
        ["Площадь, мм²"],
        ["Поток на входе, °"],
        ["Поток на выходе, °"],
        ["Угол установки, °"],
        ["Угол горла, °"],
    ]
    for (j, key, _), name, x, v in zip(CAD_SECTIONS, names, columns, levels, strict=True):
        rho = local_stage_reaction(
            model.state["stages"][1], model.state["cfg"], model.radials[1]["sections"].iloc[j]
        )
        radius = model.profiles["СА2", j]["radius"] * 1000
        label(s, x, 763, name, 5.8)
        label(s, x, 749, f"r = {mm(radius, 3)} мм     ρ = {mm(rho, 3)}", 4.4)
        for (row, _), y in zip(CAD_VENETS, (681.0, 496.0), strict=True):
            p = model.profiles[row, j]
            angles = profile_flow_angles(p, model.triangles, key, row)
            view_x = x + (2 if row == "СА2" else -2) if wide else x
            d_max = unit_profile(
                s, p, circles[row, j], view_x, y, row, angles=angles, hub=(j == 0), compact=wide
            )
            data[0].append(row)
            chord_mm, gamma = edge_chord(profile_metal_edges(p)[0])
            values = (
                p["pitch"] * 1000,
                chord_mm,
                p["bax"] * 1000,
                p["throat_m"] * 1000,
                p["rLE"] * 2000,
                p["rTE"] * 2000,
                d_max,
                p["area"] * 1e6,
                *angles,
                gamma,
                p["throat_angle_deg"],
            )
            for line, value in zip(data[1:], values, strict=True):
                line.append(mm(value, 3))
        draw_reduced_channels(s, circles, x, 371, j, 1.0, compact=True)
        s.text(name, (border + 25, v - 21), 6.5)
        draw_velocity_pair(
            s, model.triangles[key, "inlet"], model.triangles[key, "outlet"], center, y=v, scale=1.0
        )

    label(s, mid, 280, "Параметры профилей", 7)
    # Каждая пара столбцов относится к одному радиальному сечению.
    first, slot = (60, 30) if wide else (72, 42)
    edges = [37] + [37 + first + slot * k for k in (0, 2, 4, 6)]
    s.line((37, 264), (edges[-1], 264), "FRAME")
    for edge in edges:
        s.line((edge, 251), (edge, 264), "GRID")
    label(s, 37 + first / 2, 255.5, "Сечение", 4.2)
    for left, name in zip(edges[1:-1], names, strict=True):
        label(s, left + slot, 255.5, name, 4.2)
    grid_table(s, 37, 251, data, [first] + 6 * [slot], 12, 3.8)
    s.text("Размеры в мм. Углы отсчитаны от окружного направления.", (159, 43), 4.4)
    s.text("Хорда b и угол γ даны по концам средней линии.", (159, 31), 4.4)
    s.text("Поток направлен сверху вниз. Профили рабочего колеса показаны зеркально.", (159, 19), 4.4)
    return s


def unit_blisk(model: DrawingData):
    s = unit_frame(2)
    b = model.blades[2]
    label(s, 157, 389, "Блиск второй ступени", 7)
    o = np.array([157, 263])
    face_view(model, s, o, 1, 2)
    for v in np.eye(2) * 115:
        s.line(o - v, o + v, "AXIS")
    s.dimension(o + [0, -b["tip"]], o + [0, b["tip"]], [-121, 0], "Ø" + mm(2 * b["tip"]))
    s.leader(
        o + [model.disk.bolt_radius_mm + 3, 0],
        (251, 352),
        f"{model.disk.bolt_count} отв. Ø{mm(model.disk.bolt_diameter_mm)}",
        1,
    )
    s.leader(
        o + np.array([-1, 1]) * model.disk.bolt_radius_mm / np.sqrt(2),
        (78, 356),
        "Ø" + mm(2 * model.disk.bolt_radius_mm),
        -1,
    )
    for sign in (-1, 1):
        y = o[1] + sign * 114
        s.arrow((o[0] - 15, y), (o[0], y), filled=True)
        label(s, o[0] - 21, y - 1.6, "А", 3.3)
    label(s, 157, 133, f"{b['Z']} лопаток   /   угловой шаг {mm(360 / b['Z'], 4)}°", 3.9)
    x0, y0 = 318, 263
    label(s, x0, 391, "А–А", 6)
    for side in (-1, 1):
        disk_cut(model, s, 2, x0, y0, 1, side)
    s.line((290, y0), (356, y0), "AXIS")
    s.dimension((x0, y0 - b["R"]), (x0, y0 + b["R"]), [39, 0], "Ø" + mm(2 * b["R"]))
    s.dimension(
        (x0 - b["width"] / 2, y0 - b["R"]), (x0 + b["width"] / 2, y0 - b["R"]), [0, -37], mm(b["width"])
    )
    label(s, 475, 389, "Сечения пера", 6)
    edge_data = [["Сеч.", "r", "R1", "X1", "Y1", "R2", "X2", "Y2"]]
    for j, roman, y in [(4, "I", 341), (2, "II", 277), (0, "III", 213)]:
        p = model.profiles["РК2", j]
        level = y0 + 1000 * p["radius"]
        s.line((299, level), (335, level), "AXIS")
        for x in [294, 340]:
            label(s, x, level + (1.0 if j == 0 else -1.4), roman, 3.0)
        center = 1000 * _book_max_inscribed_circle(p["polygon"], 5e-8)[0]
        walls, split, directions = split_profile(p)
        _, camber = profile_mean_line(p, split, directions)
        _, _, _, c1, c2, r1, r2 = profile_metal_edges(p)
        edge_data.append(
            [roman] + [mm(v, 3) for v in (p["radius"] * 1000, r1, *(c1 - center), r2, *(c2 - center))]
        )
        origin = np.array([457, y])
        view = lambda xy: origin + xy - center
        draw_blade_splines(s.msp, walls, camber, view)
        s.line(origin - [20, 0], origin + [23, 0], "AXIS")
        s.line(origin - [0, 17], origin + [0, 17], "AXIS")
        label(s, 484, y - 1, "X", 3.1)
        label(s, 461, y + 15, "Y", 3.1)
        label(s, 402, y - 1, roman + "–" + roman, 4.2)
        for c in [c1, c2]:
            for v in np.eye(2) * 0.7:
                s.line(view(c) - v, view(c) + v, "AXIS")
        for side in range(2):
            pts = model.coordinates.iloc[:, (4 - j) * 2 + 2 * side : (4 - j) * 2 + 2 * side + 2].to_numpy()
            for xy in pts:
                s.circle(origin + xy, 0.085, "DIM")
        s.text(f"r = {mm(p['radius'] * 1000, 3)} мм", (504, y + 4), 3.7)
        s.text(f"F = {mm(p['area'] * 1e6, 3)} мм²", (504, y - 6), 3.7)
    label(s, 475, 171, "Центры и радиусы кромок, мм", 4)
    grid_table(s, 375, 163, edge_data, [18, 31, 22, 28, 28, 22, 28, 28], 8.5, 2.9)
    for col, name in enumerate(("Спинка", "Корытце")):
        left = 33 + col * 181
        label(s, left + 83, 112, name + "   /   координаты точек, мм", 4.0)
        rows = [["№", "I   X", "I   Y", "II   X", "II   Y", "III   X", "III   Y"]]
        for idx, row in model.coordinates.iterrows():
            rows.append([idx] + [mm(row.iloc[k * 4 + col * 2 + a]) for k in range(3) for a in range(2)])
        grid_table(s, left, 105, rows, [12] + [25.5] * 6, 6.1, 2.55)
    for k, line in enumerate(
        [
            "Перо и диск отлиты за одно целое из ЖС6У.",
            "Площадь III–III вдвое больше площади I–I.",
            "Начало координат — центр наибольшей вписанной",
            "окружности. Ось X направлена вдоль потока.",
            "Галтели и допуски требуют уточнения.",
        ]
    ):
        s.text(line, (401, 110 - 9 * k), 3.3)
    return s


def make_unit_sheet(model: DrawingData, number, unit):
    stem, w, h, _, _ = UNIT_SHEETS[number]
    if number == 1:
        s = unit_stage(model)
    elif number == 2:
        s = unit_blisk(model)
    elif number == 3:
        s = sheet_three(model, full_size=True)
    else:
        s = sheet_four(model, full_size=True)
    digits = str.maketrans("₀₁₂₃₄₅₆₇₈₉Ø—", "0123456789⌀–")
    for t in s.msp.query("TEXT"):
        t.dxf.text = t.dxf.text.translate(digits)
        t.dxf.width = 1.09 if s.doc.styles.get("Standard").dxf.font.startswith("Ascon") else 0.73
    render_sheet(s.doc, unit.pdf / (stem + ".pdf"), unit.jpeg / (stem + ".jpeg"), 85, w, h)
    return s.doc
