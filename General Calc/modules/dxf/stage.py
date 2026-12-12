"""Лист второй ступени, профили, приведённый канал и векторы скоростей."""

from pathlib import Path

import numpy as np

from ..thermo.gas import integral, isentropic_T
from .profiles import (
    CAD_SECTIONS,
    CAD_VENETS,
    blade_sheet_coordinates,
    common_velocity_vertices,
    draw_profile_pair,
    split_profile,
    profile_metal_edges,
    profile_mean_line,
    stage2_circles,
    style_sheet_camber,
)
from .sheet import (
    SECTION_X,
    SHEET_H,
    SHEET_W,
    VELOCITY_SCALE,
    TurbineSheet,
    draw_title_block,
    make_frame,
    mm,
    sheet_scale,
)


def profile_sheet_bounds(profile, circle_data, row):
    contour = profile["polygon"] * 1000
    pitch = profile["pitch"] * 1000
    centers, diameters, _, _, sample = circle_data
    centers = blade_sheet_coordinates(centers[sample], row)
    radii = diameters[sample, None] / 2
    points = np.vstack(
        (
            blade_sheet_coordinates(contour, row),
            blade_sheet_coordinates(contour + [0, pitch], row),
            centers - radii,
            centers + radii,
        )
    )
    return points.min(axis=0), points.max(axis=0)


def profile_view(sheet, profile, circle_data, center, row, scale, bounds, *, hub=False):
    """Общая геометрия пары для увеличенного листа и комплекта 1TO1."""
    low, high = bounds

    def view(points):
        return center + scale * (blade_sheet_coordinates(points, row) - (low + high) / 2)

    centers, diameters, _, _, sample = circle_data
    sheet.poly(view(centers), "AXIS")
    for k in sample:
        sheet.circle(view(centers[k]), scale * diameters[k] / 2)
    walls, split, directions = split_profile(profile)
    _, camber = profile_mean_line(profile, split, directions)
    # На листе 1 у втулки нужны только касательные. Нормали оставляем в отдельных построениях.
    draw_profile_pair(sheet.msp, profile, walls, camber, view, hub=hub, with_normals=False)
    # Угловой размер продолжается непосредственно от концов сплайна по его касательным.
    tangents = camber([0.0, 1.0], nu=1)
    return view, camber([0.0, 1.0]), tangents / np.linalg.norm(tangents, axis=1)[:, None]


def draw_profile(sheet, profile, circle_data, center, row, scale, bounds, *, hub=False):
    pitch = profile["pitch"] * 1000
    rotor = row == "РК2"
    handedness = -1 if rotor else 1
    low, high = bounds
    view, split, directions = profile_view(sheet, profile, circle_data, center, row, scale, bounds, hub=hub)

    # Шаг по выходным кромкам, осевая ширина по экстремумам правого профиля.
    contour = profile["polygon"] * 1000
    nose, tail = contour[np.argmin(contour[:, 0])], contour[np.argmax(contour[:, 0])]
    sheet.dimension(view(split[1]), view(split[1] + [0, pitch]), [0, -16], f"t={mm(pitch)}")
    right_blade = [0, 0 if rotor else pitch]
    top, bottom = view(np.array([nose, tail]) + right_blade)
    # Выносим размер за вершину веера касательных правого втулочного профиля СА2.
    dim_x = center[0] + scale * (high[0] - low[0]) / 2 + 11
    if hub and not rotor and "vinogradov_section" in profile:
        controls = profile["vinogradov_section"].blade.suction.segments[0].control_points
        dim_x = max(dim_x, view(1000 * controls + [0, pitch])[:, 0].max() + 11)
    sheet.line(top, (dim_x + 1.5, top[1]))
    sheet.line(bottom, (dim_x + 1.5, bottom[1]))
    sheet.arrow((dim_x, top[1]), (dim_x, bottom[1]), both=True, filled=True)
    sheet.text(
        f"ba={mm(profile['bax'] * 1000)}",
        (dim_x - 2, (top[1] + bottom[1]) / 2),
        3.1,
        align="center",
        rotation=90,
    )

    # Концы хорды совпадают с концами средней линии одной лопатки.
    front, rear = view(split)
    chord = rear - front
    offset = handedness * 11 * chord[::-1] * [1, -1] / np.linalg.norm(chord)
    sheet.line(front, rear, "CHORD")
    sheet.dimension(front, rear, offset, f"b={mm(np.linalg.norm(chord) / scale)}")

    # Диаметры кромок по центрам дуг, горло в фактических точках касания.
    _, _, _, c_le, c_te, r_le, r_te = profile_metal_edges(profile)
    edge_offset = [0, pitch if rotor else 0]
    for c, radius, shift, elbow_offset, side in (
        (c_le, r_le, edge_offset, [-20, 20], -1),
        (c_te, r_te, [0, pitch], [handedness * 15, -20], handedness),
    ):
        point = view(c + shift)
        delta = np.asarray(elbow_offset)
        contact = point + delta / np.linalg.norm(delta) * radius * scale
        sheet.leader(contact, point + delta, f"⌀{mm(2 * radius)}", side)

    throat = view(profile["throat_contacts"] * 1000)
    sheet.arrow(*throat, both=True, filled=True)
    channel_side = -1 if rotor else 1
    throat_value = np.linalg.norm(throat[1] - throat[0]) / scale
    point = throat[np.argmax(channel_side * throat[:, 0])]
    elbow = point + ([-42, -4] if rotor else [53, -31])
    sheet.leader(point, elbow, f"⌀{mm(throat_value)}", channel_side)

    # Углы от окружных полуосей. У СА на выходе направление влево, у РК вправо.
    inlet = view(split[0] + [0, pitch])
    upstream, downstream = blade_sheet_coordinates(directions, row) * [[-1], [1]]
    side = -handedness
    reference = np.pi if side == -1 else 0.0
    sheet.line(inlet, inlet + [25 * side, 0])
    sheet.line(inlet, inlet + 26 * upstream)
    mark, angle = sheet.angle(inlet, 19, upstream, reference, layer="PROFILE_DIMS")
    inlet_label = "β₁л" if rotor else "α₀л"
    if rotor:
        # Надпись над окружностями канала. Стрелка диаметра остаётся слева.
        elbow = np.array([mark[0] + 7, center[1] + scale * (high[1] - low[1]) / 2 + 5])
        sheet.line(mark, elbow)
        sheet.line(elbow, elbow + [20, 0])
        sheet.text(f"{inlet_label}={mm(angle, 1)}°", elbow + [1.0, 1.1], 3.1)
    else:
        sheet.text(f"{inlet_label}={mm(angle, 1)}°", mark + [6, 16], 3.1)

    sheet.line(rear, rear + [45 * side, 0])
    sheet.line(rear, rear + 30 * downstream)
    sheet.line(rear, rear + 44 * chord / np.linalg.norm(chord), "CHORD")
    outlet_label = "β₂л" if rotor else "α₁л"
    for radius, vector, label, dy in (
        (27, downstream, outlet_label, -3),
        (40, chord, "γ", -5),
    ):
        mark, angle = sheet.angle(rear, radius, vector, reference, layer="PROFILE_DIMS")
        elbow = np.array([rear[0] + 46 * side, mark[1] + dy])
        sheet.line(mark, elbow)
        sheet.text(
            f"{label}={mm(angle, 1)}°", elbow + [2 * side, 0.3], 3.1, align="left" if side == 1 else "right"
        )


def channel_sheet_bounds(circle_data):
    _, _, reduced, distance, sample = circle_data
    y = -distance[sample]
    radius = reduced[sample] / 2
    return (y - radius).min(), (y + radius).max()


def add_reduced_channels(space, channels, x, y, scale):
    """Общая геометрия приведённых каналов для печати и КОМПАС."""
    low, high = np.array([channel_sheet_bounds(data) for data in channels]).T
    y0 = y - scale * (low.min() + high.max()) / 2
    space.add_line(
        (x, y0 + scale * low.min() - 6), (x, y0 + scale * high.max() + 6), dxfattribs={"layer": "AXIS"}
    )
    for side, (_, _, diameter, distance, sample) in zip((-1, 1), channels, strict=True):
        for k in sample:
            start = 90 if side < 0 else -90
            space.add_arc(
                (x, y0 - scale * distance[k]),
                scale * diameter[k] / 2,
                start,
                start + 180,
                dxfattribs={"layer": "CIRCLES"},
            )
        # Огибающая окружностей переменного радиуса, отложенных по длине оси.
        r = diameter / 2
        slope = np.clip(np.gradient(r, distance), -1, 1)
        space.add_lwpolyline(
            np.c_[x + side * scale * r * np.sqrt(1 - slope**2), y0 - scale * (distance - r * slope)],
            dxfattribs={"layer": "CHORD"},
        )


def draw_reduced_channels(sheet, circles, x, y, j, scale, *, compact=False):
    channels = [circles[row, j] for row, _ in CAD_VENETS]
    add_reduced_channels(sheet.msp, channels, x, y, scale)
    for side, label, (_, _, diameter, _, _) in zip((-1, 1), ("СА", "РК"), channels, strict=True):
        r = diameter / 2
        size, margin, baseline = (5.0, 12, 2.5) if compact else (17, 29, 8)
        sheet.text(label, (x + side * (scale * r.max() + margin), y - baseline), size, align="center")


def draw_velocity_vectors(sheet, vertices, index, *, annotation_scale=1.0):
    """Общие начальные точки C и W. Замыкающий вектор U направлен к концу C."""
    o, c_tip, w_tip = vertices
    inlet = index == "1"
    vectors = (
        ("C", o, c_tip, np.array([-7, 3.4]) if inlet else np.array([-6.1, -2.7])),
        ("W", o, w_tip, np.array([-3, -6.3]) if inlet else np.array([6.8, 1.0])),
        ("U", w_tip, c_tip, np.array([0.0, -5.5])),
    )
    for name, start, end, offset in vectors:
        sheet.arrow(start, end, name, size=3.1 * annotation_scale)
        sheet.text(
            f"{name}{index}",
            (start + end) / 2 + offset * annotation_scale,
            3.0 * annotation_scale,
            align="center",
            layer=name,
        )


def draw_velocity_pair(sheet, inlet_raw, outlet_raw, x, *, y=97.0, scale=VELOCITY_SCALE):
    inlet, outlet = [common_velocity_vertices(raw) * scale for raw in (inlet_raw, outlet_raw)]
    x_coords = np.r_[inlet[:, 0], outlet[:, 0]]
    xmin, xmax = x_coords.min(), x_coords.max()
    origin = np.array([x - (xmin + xmax) / 2, y])
    unit = scale == 1.0
    sheet.line(origin - [112 if unit else 72, 0], origin + [92 if unit else 59, 0])
    for vertices, index, reference in ((inlet, "₁", np.pi), (outlet, "₂", 0.0)):
        incoming = index == "₁"
        _, c, w = vertices
        for name, a, b, position, align in (
            (
                "C",
                np.zeros(2),
                c,
                0.67 * c + [0, 4] if incoming else 0.78 * c + [-5, -2],
                "center" if incoming else "right",
            ),
            (
                "W",
                np.zeros(2),
                w,
                0.70 * w + [-6, 0] if incoming else 0.70 * w + [6, 3],
                "right" if incoming else "left",
            ),
            ("u", w, c, (w + c) / 2 + [0, -6], "center"),
        ):
            sheet.arrow(origin + a, origin + b, name.upper(), size=4.2, filled=True)
            value = np.linalg.norm(b - a) / scale
            sheet.text(f"{name}{index}={mm(value, 1)} м/с", origin + position, 3.1, align=align)
        for radius, vector, label in (
            (61 if index == "₁" else 20, c, "α"),
            (34 if index == "₁" else 49, w, "β"),
        ):
            side = -1 if index == "₁" else 1
            if unit:
                radius = (92 if label == "α" else 53) if incoming else (36 if label == "α" else 77)
            point, angle = sheet.angle(origin, radius, vector, reference)
            elbow = point + [side * 5, -7 if label == "α" and not incoming else 0]
            if unit and label == "α" and not incoming:
                point = origin + radius * np.array([np.cos(-1.27), np.sin(-1.27)])
                elbow = origin + [15, -55]
            elif unit and label == "β" and incoming:
                mid = 0.5 * (np.arctan2(-c[1], -c[0]) + np.arctan2(-w[1], -w[0]))
                point = origin - radius * np.array([np.cos(mid), np.sin(mid)])
                elbow = point + [-22, -15]
            sheet.line(point, elbow)
            sheet.line(elbow, elbow + [side * (19 if unit else 12), 0])
            sheet.text(
                f"{label}{index}={mm(angle, 1)}°",
                elbow + [side * 1.3, 1.2],
                3.1,
                align="right" if side == -1 else "left",
            )


def local_stage_reaction(stage, cfg, section):
    # Доля располагаемого перепада от давления за СА до давления за РК
    # на одной изоэнтропе, начиная с параметров торможения перед СА.
    t0, p0, alpha = (stage[key] for key in ("T0", "p0", "alpha"))
    t1 = isentropic_T(t0, p0, section.in_p, alpha, cfg)
    t2 = isentropic_T(t0, p0, section.out_p, alpha, cfg)
    return integral(t2, t1, alpha) / integral(t2, t0, alpha)


def make_stage2_dxf(profiles, triangles, radial_sections, result, filename):
    """Строит монохромный лист А0 по расчётным данным второй ступени."""
    from ezdxf.fonts import fonts
    from matplotlib import get_data_path

    sheet = TurbineSheet()
    sheet.doc.layers.new("PROFILE_DIMS", dxfattribs={"lineweight": 18})
    style = sheet.doc.styles.get("Standard")
    style.dxf.font = "AsconComplexGOST-Italic.ttf"
    text_width = 1.14
    if not fonts.font_manager.has_font(style.dxf.font):
        style.dxf.font = "DejaVuSans-Oblique.ttf"
        text_width = 0.78
        if not fonts.font_manager.has_font(style.dxf.font):
            fonts.font_manager.scan_folder(Path(get_data_path()) / "fonts" / "ttf")
    sheet.doc.linetypes.new(
        "CENTER_LINE",
        dxfattribs={
            "description": "Штрихпунктирная осевая",
            "pattern": [11.0, 7.0, -1.5, 1.0, -1.5],
        },
    )
    sheet.doc.layers.get("AXIS").dxf.linetype = "CENTER_LINE"
    style_sheet_camber(sheet.doc, full_size=False)
    for layer in sheet.doc.layers:
        if layer.dxf.name not in ("0", "Defpoints"):
            layer.dxf.color = 7
    make_frame(sheet)
    sheet.text("Хорда b и угол γ даны по концам средней линии.", (33, 17), 3.8)
    sheet.text(
        f"Сопловой аппарат (Zса = {profiles['СА2', 0]['Z']})", (SHEET_W / 2 + 10, 801), 17, align="center"
    )
    sheet.text(
        f"Рабочее колесо (Zрк = {profiles['РК2', 0]['Z']})", (SHEET_W / 2 - 11, 552), 17, align="center"
    )

    circles = {
        (row, j): stage2_circles(profiles[row, j]) for row, _ in CAD_VENETS for j, _, _ in CAD_SECTIONS
    }
    bounds = {key: profile_sheet_bounds(profiles[key], data, key[0]) for key, data in circles.items()}
    scales = {}
    for row, _ in CAD_VENETS:
        width, height = np.max([bounds[row, j][1] - bounds[row, j][0] for j, _, _ in CAD_SECTIONS], axis=0)
        scales[row] = sheet_scale(width, height, max_width=302, max_height=150 if row == "СА2" else 166)
    channel_bounds = [
        [channel_sheet_bounds(circles[row, j]) for row, _ in CAD_VENETS] for j, _, _ in CAD_SECTIONS
    ]
    channel_height = max(np.ptp(bounds) for bounds in channel_bounds)
    channel_scale = sheet_scale(0, channel_height, max_width=0, max_height=207)

    for x, channel_y, speed_x, (j, key, label) in zip(
        SECTION_X, (232, 245, 255), (215, 593, 878), CAD_SECTIONS, strict=True
    ):
        p = profiles["СА2", j]
        rho = local_stage_reaction(result["stages"][1], result["cfg"], radial_sections.iloc[j])
        section_name = {"root": "Корневое сечение", "middle": label, "tip": "Периферийное сечение"}[key]
        sheet.text(
            f"{section_name}     r={mm(p['radius'], 4)} м     ρ={mm(rho, 3)}",
            (x, 778),
            7.3,
            align="center",
        )
        for row, y in (("СА2", 695), ("РК2", 440)):
            profile_key = row, j
            draw_profile(
                sheet,
                profiles[profile_key],
                circles[profile_key],
                (x, y),
                row,
                scales[row],
                bounds[profile_key],
                hub=(j == 0),
            )
        draw_reduced_channels(sheet, circles, x, channel_y, j, channel_scale)
        draw_velocity_pair(sheet, triangles[key, "inlet"], triangles[key, "outlet"], speed_x)
    draw_title_block(sheet, scales, channel_scale)
    digits = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    for text in sheet.msp.query("TEXT"):
        text.dxf.text = text.dxf.text.translate(digits)
        text.dxf.width = text_width

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit = sheet.doc.audit()
    if audit.errors or audit.fixes:
        raise RuntimeError("Проверка структуры DXF обнаружила ошибки")
    sheet.doc.set_modelspace_vport(SHEET_H + 12, (SHEET_W / 2, SHEET_H / 2))
    sheet.doc.saveas(path)
    return path
