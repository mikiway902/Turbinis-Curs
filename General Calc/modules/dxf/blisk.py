"""Лист блиска, вид с торца и сечения диска."""

import numpy as np

from ..mechanics.disks import disk_shape
from ..geometry.profiles import _book_max_inscribed_circle
from .model import DrawingData
from .profiles import (
    draw_blade_splines,
    split_profile,
    profile_metal_edges,
    profile_mean_line,
    style_sheet_camber,
)
from .sheet import finish_sheet, grid_table, hatched, label, mm, polar, sheet_base


def face_view(model: DrawingData, s, o, scale, i, start=0, end=360):
    """Торцевая проекция границ пера по пяти радиусам и реальной окружной ширине."""
    o = np.asarray(o)
    b = model.blades[i]

    def arc(radius, layer):
        if end - start == 360:
            s.circle(o, radius * scale, layer)
        else:
            s.msp.add_arc(o, radius * scale, start, end, dxfattribs={"layer": layer})

    for r in [*model.disk.hub_radii, b["R"] - model.disk.rim_depth_mm, b["R"], b["tip"]]:
        arc(r, "SECTION")
    arc(model.disk.bolt_radius_mm, "AXIS")
    for t in np.arange(model.disk.bolt_count) * 360 / model.disk.bolt_count:
        if start <= t <= end:
            c = polar(o, scale * model.disk.bolt_radius_mm, np.deg2rad(t))
            if end - start == 360 or start < t < end:
                s.circle(c, scale * model.disk.bolt_diameter_mm / 2, "HOLES")
            else:
                s.msp.add_arc(
                    c,
                    scale * model.disk.bolt_diameter_mm / 2,
                    t if t == start else t - 180,
                    t + 180 if t == start else t,
                    dxfattribs={"layer": "HOLES"},
                )
            if start < t < end or end - start == 360:
                for axis in np.eye(2):
                    delta = axis * (scale * model.disk.bolt_diameter_mm / 2 + 2)
                    s.line(c - delta, c + delta, "AXIS")
    sections_i = [model.profiles[f"РК{i}", j] for j in range(5)]
    r = np.array([p["radius"] for p in sections_i])
    for t in np.arange(b["Z"]) * 360 / b["Z"]:
        for take in [np.min, np.max]:
            theta = (
                np.deg2rad(t)
                + np.array([take(p["polygon"][:, 1]) + p["tangential_shift_m"] for p in sections_i]) / r
            )
            if end - start < 360:
                theta = np.rad2deg(theta) % 360
                if not np.all((theta >= start) & (theta <= end)):
                    continue
                theta = np.deg2rad(theta)
            s.poly(polar(o, r * 1000 * scale, theta), "BLADES")


def disk_cut(model: DrawingData, s, i, x0, y0, scale, side, bolts=False):
    """Разрез по оси отверстий. Обод и перо образуют единое тело."""
    b = model.blades[i]
    r, h = disk_shape(model.disk, b)

    def tr(x, y):
        return np.array([x0 + scale * x, y0 + scale * side * y])

    rb = model.disk.bolt_radius_mm
    m = model.disk.bolt_diameter_mm / 2
    for a, z in [(0, rb - m), (rb + m, b["R"])]:
        grid = np.r_[a, r[(r > a) & (r < z)], z]
        left = [tr(-w / 2, v) for w, v in zip(np.interp(grid, r, h), grid)]
        right = [tr(w / 2, v) for w, v in zip(np.interp(grid, r, h), grid)]
        if z == b["R"]:
            # Рабочая лопатка в продольной плоскости показана без штриховки.
            leading, trailing = [], []
            for j in range(5):
                p = model.profiles[f"РК{i}", j]
                leading.append(tr(1000 * p["x_le_m"] - b["xc"], p["radius"] * 1000))
                trailing.append(tr(1000 * p["x_te_m"] - b["xc"], p["radius"] * 1000))
            s.poly(leading + trailing[::-1], "BLADES")
        hatched(s, left + right[::-1], 3.1)
    d = model.disk.hub_widths[1] / 2 + 3
    if not bolts:
        s.line(tr(-d, rb), tr(d, rb), "AXIS")
    s.line(tr(0, 0), tr(0, b["R"] - 1), "AXIS")


def sheet_two(model: DrawingData):
    s = sheet_base(841, 594, ("Блиск РК2", "Сечения пера"), 2, "1:1")
    b = model.blades[2]
    label(s, 188, 550, "Блиск второй ступени", 10)
    o = np.array([176, 400])
    style_sheet_camber(s.doc, full_size=False)
    face_view(model, s, o, 1, 2)
    for v in np.eye(2) * 127:
        s.line(o - v, o + v, "AXIS")
    s.dimension(o + [0, -b["tip"]], o + [0, b["tip"]], [-129, 0], "Ø" + mm(2 * b["tip"]))
    s.leader(
        o + [model.disk.bolt_radius_mm + 3, 0],
        (272, 492),
        f"{model.disk.bolt_count} отв. Ø{mm(model.disk.bolt_diameter_mm)}",
        1,
    )
    s.leader(
        o + np.array([-1, 1]) * model.disk.bolt_radius_mm / np.sqrt(2),
        (100, 509),
        "Ø" + mm(2 * model.disk.bolt_radius_mm),
        -1,
    )
    label(s, 176, 265, f"{b['Z']} лопаток   /   угловой шаг {mm(360 / b['Z'], 4)}°", 4.4)
    label(s, 370, 550, "А–А  (2:1)", 7)
    for side in (-1, 1):
        disk_cut(model, s, 2, 370, 300, 2, side)
    s.line((308, 300), (450, 300), "AXIS")
    for sign in (-1, 1):
        y = 400 + sign * 116
        s.arrow((158, y), (176, y), filled=True)
        label(s, 150, y - 2, "А")
    s.dimension((370, 300 - 2 * b["R"]), (370, 300 + 2 * b["R"]), [78, 0], "Ø" + mm(2 * b["R"]))
    s.dimension(
        (370 - b["width"], 300 + 2 * b["R"]), (370 + b["width"], 300 + 2 * b["R"]), [0, 60], mm(b["width"])
    )
    for j, roman in [(0, "III"), (2, "II"), (4, "I")]:
        y = 300 + 2 * model.profiles["РК2", j]["radius"] * 1000
        s.line((322, y), (396, y), "AXIS")
        label(s, 314, y - 1.6, roman, 4)
        label(s, 403, y - 1.6, roman, 4)
    label(s, 642, 550, "Построение сечений пера", 8)
    edge_data = [["Сечение", "r", "R1", "X1", "Y1", "R2", "X2", "Y2"]]
    # Между осями 103 мм. Для высоких сечений оставляем место под подписи и таблицу.
    extent = model.coordinates.iloc[:, 1::2].abs().max()
    section_scale = 5 if extent.max() * 10 > 100 or extent.iloc[-2:].max() * 10 > 73 else 10
    for j, roman, y in [(4, "I", 483), (2, "II", 380), (0, "III", 277)]:
        p = model.profiles["РК2", j]
        center, _ = _book_max_inscribed_circle(p["polygon"], 5e-8)
        walls, split, directions = split_profile(p)
        _, camber = profile_mean_line(p, split, directions)
        _, _, _, c1, c2, r1, r2 = profile_metal_edges(p)
        c1, c2 = c1 - 1000 * center, c2 - 1000 * center
        edge_data.append([roman] + [mm(v, 3) for v in (p["radius"] * 1000, r1, *c1, r2, *c2)])
        origin = np.array([609, y])
        view = lambda xy: origin + section_scale * (xy - center * 1000)
        draw_blade_splines(s.msp, walls, camber, view)
        s.line(origin - [100, 0], origin + [140, 0], "AXIS")
        s.line(origin - [0, 46], origin + [0, 42], "AXIS")
        label(s, 757, y - 1, "X", 4)
        label(s, 616, y + 37, "Y", 4)
        label(s, 497, y - 2, roman + "–" + roman, 5)
        for c in [c1, c2]:
            for v in np.eye(2) * 4:
                s.line(origin + section_scale * c - v, origin + section_scale * c + v, "AXIS")
        for side in range(2):
            pts = model.coordinates.iloc[:, (4 - j) * 2 + 2 * side : (4 - j) * 2 + 2 * side + 2].to_numpy()
            for xy in pts:
                s.circle(origin + section_scale * xy, 0.75, "DIM")
    label(s, 646, 202, "Центры и радиусы кромок, мм", 5)
    grid_table(s, 485, 192, edge_data, [44, 47, 38, 43, 43, 38, 43, 43], 10, 3.8)
    for col, name in enumerate(("Спинка", "Корытце")):
        label(s, 177, 231 - col * 101, name + "   /   координаты точек, мм", 5)
        rows = [["№", "I   X", "I   Y", "II   X", "II   Y", "III   X", "III   Y"]]
        for idx, row in model.coordinates.iterrows():
            rows.append([idx] + [mm(row.iloc[k * 4 + col * 2 + a]) for k in range(3) for a in range(2)])
        grid_table(s, 42, 223 - col * 101, rows, [19] + [42] * 6, 7.3, 3.2)
    for k, line in enumerate(
        [
            f"Сечения показаны в масштабе {section_scale}:1. Начало координат каждой",
            "таблицы — центр наибольшей вписанной окружности профиля.",
            "Ось X направлена вдоль потока, ось Y — по окружности.",
            "Перо и диск отлиты за одно целое из ЖС6У. Пазы отсутствуют.",
            f"Площади III–III и I–I равны {mm(model.profiles['РК2', 0]['area'] * 1e6, 3)} и {mm(model.profiles['РК2', 4]['area'] * 1e6, 3)} мм². Отношение 2:1.",
            "Размеры справочные. Галтели перехода требуют уточнения.",
        ]
    ):
        s.text(line, (484, 132 - 13 * k), 4.3)
    finish_sheet(model.output, s, "02_blisk_A1")
