"""Продольный и поперечный разрезы турбины."""

import numpy as np

from ..geometry.profiles import ukr_section_properties
from .blisk import disk_cut
from .model import DrawingData
from .profiles import profile_metal_edges
from .sheet import (
    finish_sheet,
    grid_table,
    hatched,
    label,
    mm,
    polar,
    sheet_base,
    unit_frame,
)


def sheet_three(model: DrawingData, *, full_size=False):
    if full_size:
        s = unit_frame(3)
        a, x0, y0 = 1.0, 228, 202
        joint_x, joint_y, joint_scale = 117, 295, 1.0
        wall_x, wall_y, wall_scale = 423, 276, 1.0
    else:
        s = sheet_base(1189, 841, ("Турбина", "Продольный разрез"), 3, "3:1")
        a, x0, y0 = 3.0, 425, 413
        joint_x, joint_y, joint_scale = 190, 550, 8.0
        wall_x, wall_y, wall_scale = 861, 526, 2.0
    wall = model.channel["contour"].drop_duplicates("x")[["x", "rhub"]].to_numpy() * 1000
    R = model.blades[2]["tip"]
    gap = max(t["delta"] for t in model.state["stages"]) * 1000
    L = wall[-1, 0]

    def coord(x, r):
        return np.array([x0 + a * x, y0 + a * r])

    def contour(x):
        return np.interp(x, wall[:, 0], wall[:, 1])

    def edge(p, end):
        return p["x_te_m" if end else "x_le_m"] * 1000

    centers = [b["xc"] for b in model.blades.values()]
    bolt_a, bolt_b = centers[0] - model.disk.hub_widths[1] / 2, centers[1] + model.disk.hub_widths[1] / 2
    for side in (-1, 1):

        def tr(x, r):
            return coord(x, side * r)

        def cut(poly, slope=-1, spacing=3.4):
            hatched(s, [tr(x, r) for x, r in poly], spacing, slope, "CASING")

        def line(points, layer="SECTION"):
            s.poly([tr(x, r) for x, r in points], layer)

        def rect(x1, x2, r1, r2, slope):
            cut([(x1, r1), (x2, r1), (x2, r2), (x1, r2)], slope, 2.4)

        # Тонкостенный корпус и наружные полки СА. Эскиз компоновки.
        H = R + gap
        cut(
            [
                (-9, H),
                (L + 6, H),
                (L + 6, H + 8),
                (L + 3, H + 8),
                (L + 3, H + 3),
                (-6, H + 3),
                (-6, H + 8),
                (-9, H + 8),
            ]
        )
        for i, b in model.blades.items():
            disk_cut(model, s, i, x0 + a * b["xc"], y0, a, side, True)
            stat = [model.profiles[f"СА{i}", j] for j in range(5)]
            le, te = edge(stat[0], 0), edge(stat[0], 1)
            sa = np.array([[edge(p, 0), 1000 * p["radius"]] for p in stat])
            sa[:, 1] = [contour(x) + (R - contour(x)) * (r - sa[0, 1]) / (R - sa[0, 1]) for x, r in sa]
            line([*sa, [te, R], [te, contour(te)]], "BLADES")
            rect(le, te, R, H, 1)
            cut(
                [(le, contour(le)), (te, contour(te)), (te, contour(te) - 2.5), (le, contour(le) - 2.5)],
                1,
                2.4,
            )
            # Утолщение обода до конической поверхности втулки.
            xl = b["xc"] - b["width"] / 2
            xr = b["xc"] + b["width"] / 2
            anchors = np.r_[
                xl,
                wall[(wall[:, 0] > xl) & (wall[:, 0] < xr) & (wall[:, 1] > b["R"] + 0.001), 0],
                xr - model.disk.rim_land_mm,
            ]
            if contour(xl) > b["R"] + 0.01:
                cut([(xl, b["R"])] + [(xx, contour(xx)) for xx in anchors], 1, 2.4)
            line([(xr - model.disk.rim_land_mm, b["R"]), (xr, b["R"])])
        line(wall, "DIM")
        # Дистанционная втулка и сквозной призонный болт в разрезе.
        rb = model.disk.bolt_radius_mm
        m = model.disk.bolt_diameter_mm / 2
        l, r = bolt_a + model.disk.hub_widths[1], bolt_b - model.disk.hub_widths[1]
        rect(l, r, rb + m, rb + 6, -1)
        rect(l, r, rb - 6, rb - m, -1)
        x1, x2 = bolt_a, bolt_b
        line([(x1, rb - m), (x2 + 7, rb - m), (x2 + 7, rb + m), (x1, rb + m)], "BLADES")
        for x, dx in ((x1, -4), (x2, 5)):
            line(
                [
                    (x, rb - 5),
                    (x + 0.8 * dx, rb - 5),
                    (x + dx, rb - 4),
                    (x + dx, rb + 4),
                    (x + 0.8 * dx, rb + 5),
                    (x, rb + 5),
                    (x, rb - 5),
                ],
                "BLADES",
            )
        s.line(tr(x1 - 9, rb), tr(x2 + 12, rb), "AXIS")
        xjet = b["xc"] + b["width"] / 2 + 1
        tail = np.r_[xjet, wall[wall[:, 0] > xjet, 0]]
        cut([(xx, contour(xx)) for xx in tail] + [(xx, contour(xx) - 2.4) for xx in tail[::-1]], -1, 2.5)
    for lo, hi in [(-32, -22), (-17, -2), (3, L + 15), (L + 20, L + 34)]:
        s.line(coord(lo, 0), coord(hi, 0), "AXIS")
    s.dimension(coord(0, R + gap + 8), coord(L, R + gap + 8), [0, 39], mm(L))
    s.dimension(coord(0, R), coord(0, -R), [-29 if full_size else -58, 0], "Ø" + mm(2 * R))
    s.dimension(
        coord(L, contour(L)), coord(L, -contour(L)), [31 if full_size else 55, 0], "Ø" + mm(2 * contour(L))
    )
    s.dimension(
        coord(bolt_a, -model.disk.bolt_radius_mm),
        coord(bolt_a, model.disk.bolt_radius_mm),
        [-35 if full_size else -43, 0],
        "Ø" + mm(2 * model.disk.bolt_radius_mm),
    )
    for row, char in zip(model.channel["blade_rows"].itertuples(), ["А", "Б", "В", "Г"]):
        x = (row.x_le + row.x_te) * 500
        for sign in (-1, 1):
            t = coord(x, sign * (R + gap + 6))
            s.line(t - [0, 4], t + [0, 5], "SECTION")
            s.arrow(t - [9 if full_size else 13, 0], t, filled=True)
            label(s, t[0] - 6, t[1] + ((8 if sign == 1 else -12) if full_size else 3), char, 4)
        label(s, coord(x, 0)[0], 60 if full_size else 29, row.name, 4 if full_size else 6)
    # Фрагмент стыка имеет собственный масштаб в демонстрационном комплекте.
    if full_size:
        label(s, 117, 346, "Стык дисков", 6)
    else:
        label(s, 191, 700, "Стык дисков   (8:1)", 9)
    l = bolt_a + model.disk.hub_widths[1]
    r = bolt_b - model.disk.hub_widths[1]
    mid = (l + r) / 2

    def joint(x, y):
        return np.array([joint_x + joint_scale * (x - mid), joint_y + joint_scale * y])

    for sg in (-1, 1):
        for x1, x2, ymax, tilt in [(l - 10, l, 7, 1), (l, r, 6, -1), (r, r + 10, 7, 1)]:
            hatched(s, [joint(x, y * sg) for x, y in [(x1, m), (x2, m), (x2, ymax), (x1, ymax)]], 3, tilt)
        s.line(joint(l - 12, sg * m), joint(r + 12, sg * m), "BLADES")
    s.line(joint(l - 14, 0), joint(r + 12, 0), "AXIS")
    s.dimension(joint(l, 7), joint(r, 7), [0, 26], mm(r - l))
    s.dimension(joint(r + 10, -m), joint(r + 10, m), [26, 0], "Ø" + mm(2 * m))
    if full_size:
        label(s, 117, 267, "РК1      Втулка      РК2", 3.3)
        label(s, 111, 198, "Размеры венцов, мм", 5.5)
    else:
        label(s, 190, 452, "РК1                 Втулка                 РК2", 5)
        label(s, 195, 348, "Размеры венцов, мм", 8)
    data = [["Венец", "Z", "x нач.", "x кон.", "h входа", "h выхода"]]
    for row in model.channel["blade_rows"].itertuples():
        data.append(
            [
                row.name,
                model.counts[row.name],
                mm(row.x_le * 1000),
                mm(row.x_te * 1000),
                mm(row.l_in * 1000),
                mm(row.l_out * 1000),
            ]
        )
    if full_size:
        grid_table(s, 36, 184, data, [25] * 6, 10, 3.0)
        s.text("Начало отсчёта x — вход в СА1.", (36, 120), 3.4)
        s.text("Профили РК уложены по центрам площадей.", (36, 111), 3.4)
        label(s, 478, 346, "Меридиональное сечение", 6)
        label(s, 305, 386, "Турбина   /   продольный разрез", 9)
    else:
        grid_table(s, 54, 324, data, [48] * 6, 16, 5.3)
        s.text("Координаты станций отсчитаны от входа в СА1.", (54, 218), 5)
        s.text("Кромки пера смещены при укладке по центрам площадей.", (54, 203), 5)
        label(s, 972, 693, "Меридиональное сечение   (2:1)", 8)

    def zoom(x, r):
        return np.array([wall_x + wall_scale * x, wall_y + wall_scale * (r - 80)])

    s.poly([zoom(x, r) for x, r in wall], "SECTION")
    s.line(zoom(0, R), zoom(L, R), "SECTION")
    for row in model.channel["blade_rows"].itertuples():
        for is_te in [False, True]:
            pts = []
            for j in range(5):
                p = model.profiles[row.name, j]
                x = p["x_le_m"] * 1000 + profile_metal_edges(p)[0][int(is_te), 0]
                rh = contour(row.x_te * 1000)
                f = ((1000 * p["radius"]) ** 2 - rh**2) / (R**2 - rh**2)
                pts.append(zoom(x, np.sqrt(contour(x) ** 2 + f * (R**2 - contour(x) ** 2))))
            s.poly(pts, "BLADES")
        label(
            s,
            zoom((row.x_le + row.x_te) * 500, 0)[0],
            314 if full_size else 603,
            row.name,
            3.8 if full_size else 4.7,
        )
    s.dimension(zoom(L, contour(L)), zoom(L, R), [21, 0], mm(R - contour(L)))
    if full_size:
        label(s, 478, 230, "Расчётный режим", 5.5)
    else:
        label(s, 973, 439, "Расчётный режим", 8)
    stats = [
        ["Параметр", "Значение"],
        ["Частота вращения, об/мин", mm(model.state["geometry"][0], 0)],
        ["Мощность за редуктором, кВт", mm(model.state["power_W"] / 1000)],
        ["Расход газа, кг/с", mm(model.state["stages"][0]["G"], 4)],
        ["Температура перед СА1, К", mm(model.state["cfg"].Tg)],
        ["Радиальный зазор, мм", mm(gap)],
        ["Площадь среза сопла, см²", mm(model.state["nozzle"]["A"] * 1e4, 3)],
    ]
    if full_size:
        grid_table(s, 396, 216, stats, [118, 46], 10, 3.2)
    else:
        grid_table(s, 843, 419, stats, [186, 78], 17, 5.2)
    for k, t in enumerate(
        [
            "Перо и диск каждого РК образуют одно целое.",
            "Ступицы стянуты болтами через дистанционную втулку.",
            "СА закреплены на корпусе. Размеры полок, корпуса,",
            "втулки и головок болтов показаны условно.",
            "Проточная часть рассчитана до радиуса концов перьев.",
            "Сечения А–А, Б–Б, В–В и Г–Г см. на листе 4.",
        ]
    ):
        if full_size:
            s.text(t, (396, 131 - 9 * k), 3.4)
        else:
            s.text(t, (842, 244 - 16 * k), 5.2)
    if full_size:
        return s
    finish_sheet(model.output, s, "03_longitudinal_A0")


def sheet_four(model: DrawingData, *, full_size=False):
    R = model.blades[1]["tip"]
    if full_size:
        s = unit_frame(4)
        o, a = np.array([158.0, 246.0]), 1.0
    else:
        s = sheet_base(841, 1189, ("Турбина", "Поперечные разрезы"), 4, "3:1")
        o, a = np.array([428, 612]), 3.0

    def arc(r, start, end, layer="SECTION"):
        s.msp.add_arc(o, a * r, start, end, dxfattribs={"layer": layer})

    for start, end, i, kind, tag in [
        (180, 270, 1, "СА", "А"),
        (90, 180, 1, "РК", "Б"),
        (0, 90, 2, "СА", "В"),
        (270, 360, 2, "РК", "Г"),
    ]:
        row = kind + str(i)
        b = model.blades[i]
        t = np.deg2rad((start + end) / 2)
        label(s, *polar(o, 141 if full_size else 419, t), tag + "–" + tag, 5 if full_size else 12)
        label(
            s,
            *polar(o, 129 if full_size else 385, t),
            row + "     Z = " + str(model.counts[row]),
            3.3 if full_size else 6,
        )
        gap = 1000 * model.state["stages"][i - 1]["delta"]
        for r in [R + gap, R + gap + 3]:
            arc(r, start, end)
        # Штриховка кольца корпуса.
        for theta in np.linspace(start + 0.8, end - 1.6, 88):
            s.line(
                polar(o, a * (R + gap), np.deg2rad(theta)),
                polar(o, a * (R + gap + 3), np.deg2rad(theta + 0.8)),
                "HATCH",
            )
        # Реальное пересечение плоскостью на середине осевой ширины венца.
        plane = model.channel["blade_rows"].set_index("name").loc[row]
        x = (plane.x_le + plane.x_te) / 2
        contour = model.channel["contour"].drop_duplicates("x")
        r0 = 1000 * np.interp(x, contour.x, contour.rhub)
        arc(R, start, end)
        arc(r0, start, end)
        if kind == "РК":
            rweb = b["R"] - model.disk.rim_depth_mm
            arc(rweb, start, end)
            for radius in model.disk.hub_radii:
                arc(radius, start, end)
            for theta in np.linspace(start + 0.2, end - 1.6, 66):
                s.line(
                    polar(o, a * rweb, np.deg2rad(theta)), polar(o, a * r0, np.deg2rad(theta + 1.4)), "HATCH"
                )
        else:
            arc(r0 - 2.5, start, end)
            for theta in np.linspace(start + 0.5, end - 0.9, 90):
                s.line(
                    polar(o, a * (r0 - 2.5), np.deg2rad(theta)),
                    polar(o, a * r0, np.deg2rad(theta + 0.4)),
                    "HATCH",
                )
            if i == 2:
                for radius in [model.disk.bolt_radius_mm - 6, model.disk.bolt_radius_mm + 6]:
                    arc(radius, start, end)
        if kind == "РК" or i == 2:
            arc(model.disk.bolt_radius_mm, start, end, "AXIS")
            for t in np.arange(model.disk.bolt_count) * 360 / model.disk.bolt_count:
                if start <= t <= end:
                    c = polar(o, a * model.disk.bolt_radius_mm, np.deg2rad(t))
                    if start < t < end:
                        s.circle(c, a * model.disk.bolt_diameter_mm / 2, "HOLES")
                        for axis in np.eye(2):
                            d = axis * (a * model.disk.bolt_diameter_mm / 2 + 2)
                            s.line(c - d, c + d, "AXIS")
                    else:
                        s.msp.add_arc(
                            c,
                            a * model.disk.bolt_diameter_mm / 2,
                            t if t == start else t - 180,
                            t + 180 if t == start else t,
                            dxfattribs={"layer": "HOLES"},
                        )
        rs, ys = [], []
        for j in range(5):
            p = model.profiles[row, j]
            pos = x - p["x_le_m"]
            if not 0 < pos < p["bax"]:
                raise ValueError("Секущая плоскость вне пера")
            f = ((1000 * p["radius"]) ** 2 - plane.rhub**2 * 1e6) / (R**2 - plane.rhub**2 * 1e6)
            rr = np.sqrt(r0**2 + f * (R**2 - r0**2))
            y0 = ukr_section_properties(p["polygon"])["centroid"][1]
            rs.append(rr)
            ys.append([(np.interp(pos, p[k][:, 0], p[k][:, 1]) - y0) * 1000 for k in ["pressure", "suction"]])
        for k in range(model.counts[row]):
            angles = 2 * np.pi * k / model.counts[row] + np.array(ys) / np.array(rs)[:, None]
            for u in [-2 * np.pi, 0, 2 * np.pi]:
                amin, amax = np.deg2rad([start, end])
                if angles.max() + u <= amin or angles.min() + u >= amax:
                    continue
                theta = np.clip(angles + u, amin, amax)
                pts = [
                    *polar(o, a * np.array(rs), theta[:, 0]),
                    *polar(o, a * np.array(rs), theta[:, 1])[::-1],
                ]
                hatched(s, pts, 1.35 if full_size else 3.8, 1, "BLADES")
    for axis in np.eye(2):
        axis_length = 119 if full_size else 366
        s.line(o - axis_length * axis, o + axis_length * axis, "AXIS")
        s.line(o - 334 * a / 3 * axis, o + 334 * a / 3 * axis, "DIM")
    s.dimension(o + [0, -a * R], o + [0, a * R], [-124 if full_size else -368, 0], "Ø" + mm(2 * R))
    if full_size:
        label(s, 158, 393, "Турбина   /   поперечные разрезы", 7)
        label(s, 158, 378, "Вид по потоку. На каждом секторе показан один венец.", 3.5)
    else:
        label(s, 428, 1105, "Турбина   /   поперечные разрезы", 12)
        label(s, 428, 1071, "Вид по потоку. На каждом секторе показан один венец.", 6.5)
    rows = [["Сечение", "Венец", "Z", "Угл. шаг, °", "D вт., мм", "D пер., мм"]]
    for tag, row in zip("АБВГ", ("СА1", "РК1", "СА2", "РК2")):
        p = model.profiles[row, 0]
        plane = model.channel["blade_rows"].set_index("name").loc[row]
        hub = np.interp((plane.x_le + plane.x_te) / 2, contour.x, contour.rhub)
        rows.append([tag + "–" + tag, row, p["Z"], mm(360 / p["Z"], 4), mm(2000 * hub), mm(2 * R)])
    if full_size:
        grid_table(s, 32, 115, rows, [25, 19, 12, 23, 22, 22], 8, 2.7)
    else:
        grid_table(s, 73, 170, rows, [55, 51, 43, 69, 67, 67], 15, 5.1)
    for k, line in enumerate(
        [
            "Сечения проходят посередине ширины венцов.",
            "Контуры построены по пяти массовым линиям.",
            "Рабочие колёса выполнены без замковых соединений.",
            f"В каждом диске {model.disk.bolt_count} отверстий Ø{mm(model.disk.bolt_diameter_mm)} на окружности Ø{mm(2 * model.disk.bolt_radius_mm)}.",
            "Продольный разрез см. на листе 3.",
        ]
    ):
        if full_size:
            s.text(line, (162, 109 - 8 * k), 2.65)
        else:
            s.text(line, (463, 163 - 15 * k), 5.0)
    if full_size:
        return s
    finish_sheet(model.output, s, "04_transverse_A0")
