"""Точные NURBS профилей, дуги кромок, средние линии и геометрия треугольников."""

import numpy as np
from scipy.optimize import brentq

from ..geometry.profiles import _book_point_distance
from .guides import add_construction_layers, draw_construction

CAD_SECTIONS = ((0, "root", "Корень"), (2, "middle", "Среднее сечение"), (4, "tip", "Периферия"))
CAD_VENETS = (("СА2", "SA2"), ("РК2", "RK2"))
CAD_VECTORS = ((0, 1, "U", "#365f68"), (1, 2, "W", "#b06932"), (0, 2, "C", "#234d7c"))


def stage2_velocity_triangles(result, radial_sections):
    """Вершины O, A, B. Окружная ось по вращению, осевая положительна по потоку."""
    omega = result["geometry"][0] * np.pi / 30
    triangles = {}
    for j, key, _ in CAD_SECTIONS:
        section = radial_sections.iloc[j]
        for prefix, station, sign in (("in", "inlet", 1.0), ("out", "outlet", -1.0)):
            c = np.array([sign * section[f"{prefix}_cu"], section[f"{prefix}_ca"]])
            u = np.array([omega * section[f"{prefix}_r"], 0.0])
            np.testing.assert_allclose(
                [np.linalg.norm(c), np.linalg.norm(c - u)],
                [section[f"{prefix}_c"], section[f"{prefix}_w"]],
                rtol=5e-5,
                atol=0.003,
            )
            # Числа в м/с становятся миллиметрами без изменения величин.
            triangles[key, station] = np.vstack((np.zeros(2), u, c))
    return triangles


def channel_samples(distance):
    return np.unique(np.searchsorted(distance, np.linspace(0.0, distance[-1], 8)))


def stage2_circles(profile):
    centers = profile["inscribed_circle_centers"] * 1000
    diameters = profile["local_width"] * 1000
    reduced = profile["reduced_width"] * 1000
    if not (profile["geometry_valid"] and len(centers) == len(diameters) == len(reduced) > 1):
        raise ValueError("Для вывода окружностей нужен проверенный канал")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    return centers, diameters, reduced, distance, channel_samples(distance)


def blade_sheet_coordinates(points, row):
    """Локальные осевая и окружная координаты в осях вида на листе."""
    axial, tangential = np.moveaxis(np.asarray(points), -1, 0)
    handedness = -1 if row.startswith("РК") else 1
    return np.stack((handedness * tangential, -axial), axis=-1)


def common_velocity_vertices(raw):
    """O, концы C и W в координатах чертежа при 1 мм = 1 м/с."""
    o, u_end, c_end = np.asarray(raw)
    c, u = c_end - o, u_end - o
    return np.vstack((np.zeros(2), -c, -(c - u)))


def velocity_angle(vector, station):
    """От левой окружной полуоси на входе и от правой на выходе, в осях листа."""
    x, y = vector
    # Модуль x скрыл бы обратную закрутку, превратив 95° в 85°.
    along = {"inlet": -x, "outlet": x}[station]
    return np.degrees(np.arctan2(-y, along))


def profile_flow_angles(profile, triangles, key, row):
    """На СА показываем α₀ и α₁, на РК — β₁ и β₂ из тех же треугольников."""
    _, c1, w1 = common_velocity_vertices(triangles[key, "inlet"])
    if row == "СА2":
        return profile["beta_in_flow"], velocity_angle(c1, "inlet")
    _, _, w2 = common_velocity_vertices(triangles[key, "outlet"])
    return velocity_angle(w1, "inlet"), velocity_angle(w2, "outlet")


def flow_rays(angles, rotor):
    """Входной луч направлен против потока, выходной — по потоку."""
    a = np.radians(angles)
    return np.column_stack(((1 if rotor else -1) * np.cos(a), [1, -1] * np.sin(a)))


PROFILE_SIDE_LAYERS = {"suction": "SUCTION", "pressure": "PRESSURE"}


def profile_metal_edges(profile):
    """Радиусы и центры кромок, направления по металлу и концы средней линии в мм."""
    r_le, r_te = 1000 * np.array([profile["rLE"], profile["rTE"]])
    nose, tail = 1000 * profile["suction"][[0, -1]]
    c_le, c_te = nose + [r_le, 0], tail - [r_te, 0]
    # На входе угол отсчитан от +y, на выходе от -y.
    theta = np.deg2rad([90 - profile["beta_in_metal"], profile["beta_out_metal"] - 90])
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    split = np.stack((c_le - r_le * directions[0], c_te + r_te * directions[1]))
    return split, directions, theta, c_le, c_te, r_le, r_te


def edge_chord(points):
    """Длина в мм и угол к фронту решётки для хорды между концами средней линии."""
    axial, tangential = points[1] - points[0]
    return np.hypot(axial, tangential), np.degrees(np.arctan2(axial, abs(tangential)))


def split_profile(profile):
    """Точные дуги кромок и параболы, между концами средней линии, в мм."""
    from scipy.interpolate import BSpline

    split, directions, theta, c_le, c_te, r_le, r_te = profile_metal_edges(profile)

    def angle(point, center):
        return np.arctan2(*(point - center)[::-1])

    def arc(center, radius, start, end):
        # Разбивка дуг на участки не длиннее 90°, положительные веса NURBS.
        angles = np.linspace(start, end, max(1, int(np.ceil(abs(end - start) / (np.pi / 2)))) + 1)
        for first, last in zip(angles[:-1], angles[1:], strict=True):
            t = np.array([first, (first + last) / 2, last])
            weights = np.array([1.0, np.cos((last - first) / 2), 1.0])
            vertices = center + radius * np.column_stack((np.cos(t), np.sin(t))) / weights[:, None]
            yield vertices, weights

    if "vinogradov_section" in profile:
        blade = profile["vinogradov_section"].blade
        (parabola,) = blade.suction.segments
        sides = {
            "suction": [(1000 * parabola.control_points, np.ones(3))],
            "pressure": [
                piece
                for segment in blade.pressure.segments
                for piece in arc(
                    1000 * segment.center, 1000 * segment.radius, segment.start_angle, segment.end_angle
                )
            ],
        }
    else:
        sides = {
            "suction": [(1000 * p, np.ones(3)) for p in profile["controls"]],
            "pressure": [(1000 * profile["pressure_control"], np.ones(3))],
        }
    walls = {}
    for side, body in sides.items():
        le_join = angle(body[0][0][0], c_le) % (2 * np.pi)
        te_join = angle(body[-1][0][-1], c_te)
        le_angle, te_angle = np.pi + theta[0], theta[1]
        between = (
            (le_join <= le_angle and te_join >= te_angle)
            if side == "suction"
            else (le_join >= le_angle and te_join <= te_angle)
        )
        if not between:
            raise ValueError("Конец средней линии находится за пределами дуги кромки")

        pieces = [*arc(c_le, r_le, le_angle, le_join), *body, *arc(c_te, r_te, te_join, te_angle)]
        for first, second in zip(pieces[:-1], pieces[1:], strict=True):
            np.testing.assert_allclose(first[0][-1], second[0][0], rtol=0, atol=1e-8)
        controls = np.vstack([pieces[0][0][0], *(points[1:] for points, _ in pieces)])
        controls[[0, -1]] = split
        weights = np.concatenate(([1.0], *(w[1:] for _, w in pieces)))
        knots = np.r_[np.zeros(3), np.repeat(np.arange(1, len(pieces)), 2), np.full(3, len(pieces))]
        homogeneous = np.column_stack((controls * weights[:, None], weights))
        curve = BSpline(knots, homogeneous, 2)
        values = curve(np.linspace(0, len(pieces), 32 * len(pieces) + 1))
        walls[side] = dict(
            controls=controls, weights=weights, knots=knots, points=values[:, :2] / values[:, 2:]
        )
    return walls, split, directions


def profile_mean_line(profile, split, directions):
    """Кубический сплайн с касательными по металлу на входе и выходе."""
    from scipy.interpolate import make_interp_spline

    sp, pr = (1000 * profile[side] for side in ("suction", "pressure"))
    # В округлениях продолжаем среднюю линию по лопаточному углу.
    # В теле профиля берём точки равного расстояния до обеих поверхностей.
    length = split[1, 0] - split[0, 0]
    x_start = max(1000 * profile["rLE"] * 1.8, length * 0.05)
    x_end = max(1000 * profile["rTE"] * 2.5, length * 0.04)
    body_x = np.linspace(split[0, 0] + x_start, split[1, 0] - x_end, 65)

    def mid_y(x):
        lower, upper = sorted(np.interp(x, side[:, 0], side[:, 1]) for side in (sp, pr))

        def distance_difference(y):
            point = np.array([x, y])
            return _book_point_distance(point, sp)[0] - _book_point_distance(point, pr)[0]

        return brentq(distance_difference, lower, upper, xtol=1e-10)

    nodes = np.vstack((split[0], np.column_stack((body_x, [mid_y(x) for x in body_x])), split[1]))
    parameters = (nodes[:, 0] - split[0, 0]) / length
    tangents = length * directions / directions[:, :1]
    curve = make_interp_spline(parameters, nodes, k=3, bc_type=([(1, tangents[0])], [(1, tangents[1])]))
    sample = (1 - np.cos(np.linspace(0, np.pi, 193))) / 2
    return curve(sample), curve


def add_profile_layers(doc):
    doc.linetypes.new(
        "CAMBER_DASH", dxfattribs={"description": "Blade mean camber line", "pattern": [4.4, 3.2, -1.2]}
    )
    doc.layers.new("CAMBER", dxfattribs={"color": 6, "linetype": "CAMBER_DASH", "lineweight": 18})
    for layer in PROFILE_SIDE_LAYERS.values():
        doc.layers.new(layer, dxfattribs={"color": 7, "lineweight": 50})
        doc.layers.new("NEIGHBOR_" + layer, dxfattribs={"color": 8, "lineweight": 35})


def style_sheet_camber(doc, *, full_size):
    """Тонкая штрихпунктирная линия. На профиле 1:1 помещается несколько штрихов."""
    if "CAMBER" not in doc.layers:
        doc.layers.new("CAMBER")
    layer = doc.layers.get("CAMBER")
    layer.dxf.lineweight = 9 if full_size else 18
    if full_size:
        doc.linetypes.new(
            "CAMBER_AXIS",
            dxfattribs={"description": "Осевая линия профиля 1:1", "pattern": [3.6, 2.2, -0.55, 0.3, -0.55]},
        )
        layer.dxf.linetype = "CAMBER_AXIS"
    else:
        layer.dxf.linetype = "CENTER_LINE"


def draw_camber(space, camber, controls):
    spline = space.add_open_spline(controls, degree=camber.k, knots=camber.t, dxfattribs={"layer": "CAMBER"})
    # Заканчиваем штрихом на дуге кромки, чтобы зазор штрихпунктира не скрывал конец линии.
    linetype = space.doc.layers.get("CAMBER").dxf.linetype
    pattern = space.doc.linetypes.get(linetype).pattern_tags.compile()
    points = np.array(list(spline.construction_tool().approximate(512)))
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    last_dash = 0.85 * pattern[0]
    periods = max(1, round((length - last_dash) / sum(pattern)))
    spline.dxf.ltscale = length / (periods * sum(pattern) + last_dash)


def draw_blade_splines(msp, walls, camber, transform, neighbor=False):
    for side, layer in PROFILE_SIDE_LAYERS.items():
        wall = walls[side]
        msp.add_rational_spline(
            transform(wall["controls"]),
            wall["weights"],
            degree=2,
            knots=wall["knots"],
            dxfattribs={"layer": "NEIGHBOR_" + layer if neighbor else layer},
        )
    draw_camber(msp, camber, transform(camber.c))


def draw_profile_pair(space, profile, walls, camber, view, *, hub, with_normals=True):
    """Один шаг решётки. На зеркальном виде РК сдвиг на шаг направлен влево."""
    shift = np.array([0.0, 1000 * profile["pitch"]])
    if hub and "vinogradov_section" in profile:
        add_construction_layers(space.doc, with_normals=with_normals)
        # В обеих парах спинка с построением должна быть снаружи канала.
        draw_construction(space, profile["vinogradov_section"], lambda xy: view(1000 * xy + shift))
    draw_blade_splines(space, walls, camber, view)
    draw_blade_splines(space, walls, camber, lambda xy: view(xy + shift), neighbor=True)
