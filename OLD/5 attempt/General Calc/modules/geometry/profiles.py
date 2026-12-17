"""Геометрия профиля, свойства сечения, канал и критерии проверки."""

import heapq
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..config import BOOK_DEFAULTS


def ukr_section_properties(polygon):
    """Интегралы Грина по замкнутому контуру; СИ, знак обхода несущественен."""
    p = np.asarray(polygon, dtype=float)
    if not np.allclose(p[0], p[-1], rtol=0, atol=1e-14):
        p = np.vstack([p, p[0]])
    # Перенос начала до интегрирования уменьшает вычитание близких чисел.
    origin = p[:-1].mean(axis=0)
    p = p - origin
    x, y = p[:-1].T
    X, Y = p[1:].T
    cross = x * Y - X * y
    signed_area = cross.sum() / 2
    if abs(signed_area) < 1e-18:
        raise ValueError("Вырожденное сечение")
    sign = np.sign(signed_area)
    cross = cross * sign
    F = abs(signed_area)
    centroid = np.array([np.sum((x + X) * cross), np.sum((y + Y) * cross)]) / (6 * F)
    Ixi = np.sum((y * y + y * Y + Y * Y) * cross) / 12 - F * centroid[1] ** 2
    Ieta = np.sum((x * x + x * X + X * X) * cross) / 12 - F * centroid[0] ** 2
    Ixy = np.sum((2 * x * y + x * Y + X * y + 2 * X * Y) * cross) / 24 - F * np.prod(centroid)
    Q = np.array([[Ieta, Ixy], [Ixy, Ixi]])
    values, axes = np.linalg.eigh(Q)
    if values[0] <= 0:
        raise ValueError("Неположительная матрица инерции сечения")
    u = axes[:, 1]
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]])
    basis = np.column_stack([u, v])
    centroid += origin
    return dict(
        F=F,
        centroid=centroid,
        centered=np.asarray(polygon) - centroid,
        Ixi=Ixi,
        Ieta=Ieta,
        Ixy=Ixy,
        Iu=values[0],
        Iv=values[1],
        principal_axes=basis,
        principal_angle_rad=math.atan2(u[1], u[0]),
    )


def _book_cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _book_point_distance(point, line):
    """Exact distance/contact to a piecewise-linear curve, not nearest vertex."""
    v = line[1:] - line[:-1]
    vv = np.einsum("ij,ij->i", v, v)
    t = np.clip(np.einsum("ij,ij->i", point - line[:-1], v) / vv, 0.0, 1.0)
    contacts = line[:-1] + t[:, None] * v
    d2 = np.einsum("ij,ij->i", contacts - point, contacts - point)
    j = int(np.argmin(d2))
    return math.sqrt(float(d2[j])), contacts[j]


def _book_inside(point, polygon):
    """Odd-even test; polygon is explicitly closed."""
    a, b = polygon[:-1], polygon[1:]
    active = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    a, b = a[active], b[active]
    if not len(a):
        return False
    x = a[:, 0] + (point[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(x > point[0]) % 2)


def _book_segments_intersect(a, b, same=False):
    """Crossings, touches and collinear overlaps, including closing segments."""
    p = a[:-1, None, :]
    q = b[None, :-1, :]
    r = (a[1:] - a[:-1])[:, None, :]
    s = (b[1:] - b[:-1])[None, :, :]
    den = _book_cross(r, s)
    qp = q - p
    scale = max(float(np.ptp(a, axis=0).max()), float(np.ptp(b, axis=0).max()))
    eps = 64 * np.finfo(float).eps * scale * scale
    nonparallel = np.abs(den) > eps
    safe_den = np.where(nonparallel, den, 1.0)
    t = _book_cross(qp, s) / safe_den
    u = _book_cross(qp, r) / safe_den
    hit = nonparallel & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
    collinear = (~nonparallel) & (np.abs(_book_cross(qp, r)) <= eps)
    rr = np.sum(r * r, axis=2)
    t0 = np.sum(qp * r, axis=2) / rr
    t1 = t0 + np.sum(s * r, axis=2) / rr
    hit |= collinear & (np.maximum(np.minimum(t0, t1), 0.0) <= np.minimum(np.maximum(t0, t1), 1.0))
    if same:
        n = len(a) - 1
        i, j = np.indices((n, n))
        hit &= (np.abs(i - j) > 1) & (np.abs(i - j) < n - 1)
    return bool(np.any(hit))


def _book_closest_lines(a, b):
    """Exact minimum between segments of two disjoint polylines."""
    best = (float("inf"), None, None)
    # For disjoint 2-D segments the closest pair has an endpoint on at least one
    # segment. Project EVERY vertex onto SEGMENTS of the other curve.
    for line, other, reverse in ((a, b, False), (b, a, True)):
        v = other[1:] - other[:-1]
        vv = np.einsum("ij,ij->i", v, v)
        # Bound temporary storage without changing the set of segment pairs.
        for k in range(0, len(line), 128):
            pts = line[k : k + 128]
            delta = pts[:, None, :] - other[None, :-1, :]
            t = np.clip(np.einsum("ijk,jk->ij", delta, v) / vv, 0.0, 1.0)
            contacts = other[None, :-1, :] + t[:, :, None] * v
            delta = contacts - pts[:, None, :]
            d2 = np.einsum("ijk,ijk->ij", delta, delta)
            i, j = np.unravel_index(int(np.argmin(d2)), d2.shape)
            distance = math.sqrt(float(d2[i, j]))
            if distance < best[0]:
                pair = (
                    (contacts[i, j].copy(), pts[i].copy())
                    if reverse
                    else (pts[i].copy(), contacts[i, j].copy())
                )
                best = (distance, *pair)
    return best


def _book_bezier(control, t):
    n = len(control) - 1
    t = np.asarray(t)
    basis = np.column_stack([math.comb(n, j) * (1 - t) ** (n - j) * t**j for j in range(n + 1)])
    return basis @ control


def _book_sample_bezier(control, tolerance):
    """Adaptive de Casteljau; convex-hull distance bounds chordal error."""
    result = [control[0].copy()]
    stack = [(control, 0)]
    while stack:
        c, depth = stack.pop()
        d = c[-1] - c[0]
        norm = float(np.linalg.norm(d))
        if norm == 0.0:
            raise ValueError("Вырожденная дуга поверхности")
        # Projection outside the segment is included in the bound.
        t = np.clip((c - c[0]) @ d / (norm * norm), 0.0, 1.0)
        flatness = float(np.max(np.linalg.norm(c - (c[0] + t[:, None] * d), axis=1)))
        if flatness <= tolerance:
            result.append(c[-1].copy())
            continue
        if depth >= 28:
            raise ValueError("Не достигнута точность дискретизации поверхности")
        row = c.copy()
        left, right = [row[0]], [row[-1]]
        for _ in range(len(c) - 1):
            row = 0.5 * (row[:-1] + row[1:])
            left.append(row[0])
            right.append(row[-1])
        stack.append((np.asarray(right[::-1]), depth + 1))
        stack.append((np.asarray(left), depth + 1))
    return np.asarray(result)


def _book_arc(center, radius, start, end, tolerance):
    angle_step = 2 * math.acos(max(-1.0, min(1.0, 1 - tolerance / radius)))
    n = max(4, int(math.ceil(abs(end - start) / angle_step)))
    phi = np.linspace(start, end, n + 1)
    return center + radius * np.column_stack((np.cos(phi), np.sin(phi)))


def _book_max_inscribed_circle(polygon, tolerance):
    """Largest disk in the measured polygon, with an explicit radius error bound.

    Branch-and-bound uses the 1-Lipschitz property of distance to the boundary;
    no assumed thickness distribution is substituted for measured thickness.
    """
    lo, hi = np.min(polygon, axis=0), np.max(polygon, axis=0)
    size = float(np.min(hi - lo))
    if size <= 0.0:
        raise ValueError("Профиль имеет нулевую площадь")
    heap = []
    serial = 0
    best = (-float("inf"), None)

    def push(x, y, h):
        nonlocal serial, best
        p = np.array([x, y])
        distance, _ = _book_point_distance(p, polygon)
        signed = distance if _book_inside(p, polygon) else -distance
        if signed > best[0]:
            best = (signed, p)
        bound = signed + math.sqrt(2) * h
        heapq.heappush(heap, (-bound, serial, x, y, h))
        serial += 1

    for x in np.arange(lo[0], hi[0], size):
        for y in np.arange(lo[1], hi[1], size):
            push(x + 0.5 * size, y + 0.5 * size, 0.5 * size)
    while heap:
        negative_bound, _, x, y, h = heapq.heappop(heap)
        if -negative_bound - best[0] <= tolerance:
            continue
        h *= 0.5
        for dx, dy in ((-h, -h), (-h, h), (h, -h), (h, h)):
            push(x + dx, y + dy, h)
    if best[0] <= 0.0:
        raise ValueError("Не найден внутренний круг профиля")
    return best[1], best[0]


def channel_geometry(profile, pitch, height_in, height_out):
    """One physical periodic passage: suction(0) against pressure(+pitch).

    Outlet throat: method-specific contact with the neighbouring trailing edge.
    Also measure the minimum clearance over
    BOTH closed solids. An upstream pinch must not terminate the diffusion
    check early. Circle diameters use the two-wall medial axis and whole-solid
    inscribed-disk checks, from the inlet through the outlet throat.
    """
    if not np.all(np.isfinite([pitch, height_in, height_out])) or min(pitch, height_in, height_out) <= 0.0:
        raise ValueError("Шаг и высоты должны быть положительны и конечны")
    S, P = profile["suction"], profile["pressure"] + np.array([0.0, pitch])
    solid0 = profile["polygon"]
    solid1 = solid0 + np.array([0.0, pitch])
    self_intersection = _book_segments_intersect(solid0, solid0, same=True)
    intersections = (
        _book_segments_intersect(solid0, solid1)
        or _book_inside(solid0[0], solid1)
        or _book_inside(solid1[0], solid0)
    )
    resolution = profile["discretization_error_m"]
    minimum_clearance, minimum_contact0, minimum_contact1 = _book_closest_lines(solid0, solid1)
    gap = profile["throat_vinogradov_m"]
    contact0, contact1 = profile["throat_book_contacts"]
    midpoint = 0.5 * (contact0 + contact1)
    # Neighbouring solids may overlap/touch. Never disguise that as a valid throat.
    if intersections:
        gap = minimum_clearance = 0.0
    facing0 = _book_point_distance(contact0, S)[0] <= 2 * resolution
    facing1 = _book_point_distance(contact1, P)[0] <= 2 * resolution
    radius = 0.5 * gap
    disk0 = _book_point_distance(midpoint, solid0)[0]
    disk1 = _book_point_distance(midpoint, solid1)[0]
    internal = bool(
        facing0
        and facing1
        and 0.0 <= midpoint[0] <= profile["bax"]
        and gap > 0.0
        and min(disk0, disk1) >= radius - 2 * resolution
        and not _book_inside(midpoint, solid0)
        and not _book_inside(midpoint, solid1)
    )
    xs, widths, centers, contacts, residuals = [], [], [], [], []
    if internal and not self_intersection and not intersections:
        # Include the inlet and actual throat. No downstream free-discharge
        # widening is classified as internal channel diffusion.
        axial = np.linspace(0.0, midpoint[0], 97)
        for x in axial[:-1]:
            lower = float(np.interp(x, S[:, 0], S[:, 1]))
            upper = float(np.interp(x, P[:, 0], P[:, 1]))
            if lower >= upper:
                internal = False
                break

            def balance(y):
                point = np.array([x, y])
                return _book_point_distance(point, S)[0] - _book_point_distance(point, P)[0]

            y = brentq(balance, lower, upper, xtol=max(1e-14, 1e-10 * profile["bax"]))
            point = np.array([x, y])
            ds, ps = _book_point_distance(point, S)
            dp, pp = _book_point_distance(point, P)
            radius = 0.5 * (ds + dp)
            d0, _ = _book_point_distance(point, solid0)
            d1, _ = _book_point_distance(point, solid1)
            # Disks must actually lie outside both SOLIDS, not just be equidistant
            # from selected sampled vertices. Reject rather than skip bad circles.
            if (
                _book_inside(point, solid0)
                or _book_inside(point, solid1)
                or min(d0, d1) < radius - 2 * resolution
            ):
                internal = False
                break
            xs.append(x)
            widths.append(2 * radius)
            centers.append(point)
            contacts.append((ps, pp))
            residuals.append(abs(ds - dp))
        if internal:
            xs.append(midpoint[0])
            widths.append(gap)
            centers.append(midpoint)
            contacts.append((contact0, contact1))
            residuals.append(0.0)
    x, local_width = np.asarray(xs), np.asarray(widths)
    heights = height_in + (height_out - height_in) * x / profile["bax"]
    reduced = local_width * heights / height_in
    # Worst downstream expansion relative to ANY upstream section, detecting
    # local diffusion even when the entire channel is globally converging.
    expansion = (
        float(np.max(reduced / np.minimum.accumulate(reduced)))
        if internal and len(reduced) > 1 and np.all(reduced > 0.0)
        else float("inf")
    )
    throat_height = height_in + (height_out - height_in) * midpoint[0] / profile["bax"]
    ratio = gap / pitch
    angle_valid = bool(0.0 <= ratio <= 1.0 and throat_height > 0.0)
    uncorrected_angle = math.degrees(math.asin(ratio)) if angle_valid else float("nan")
    # p.84: multiplicative height correction OUTSIDE arcsin, as printed.
    angle = throat_height / height_out * uncorrected_angle if angle_valid else float("nan")
    required_angle = (
        math.radians(profile["beta_out_flow"] * height_out / throat_height)
        if throat_height > 0.0
        else float("nan")
    )
    expected_gap = pitch * math.sin(required_angle) if 0.0 < required_angle <= math.pi / 2 else float("nan")
    expected = (
        BOOK_DEFAULTS["stator_te_over_throat"]
        if profile["kind"] == "СА"
        else BOOK_DEFAULTS["rotor_te_over_throat"]
    )
    geometry_valid = bool(internal and angle_valid and not intersections and not self_intersection)
    if not geometry_valid:
        expansion = float("inf")
    return dict(
        throat_m=gap,
        throat_expected_m=expected_gap,
        throat_angle_deg=angle,
        angle_error_deg=angle - profile["beta_out_flow"],
        te_over_throat=profile["te"] / gap if gap > 0.0 else float("inf"),
        book_te_over_throat=expected,
        te_recommended_m=expected * expected_gap,
        max_reduced_expansion=expansion,
        intersections=bool(intersections),
        self_intersection=bool(self_intersection),
        local_channel_x=x,
        local_width=local_width,
        reduced_width=reduced,
        throat_contacts=np.asarray([contact0, contact1]),
        throat_center=midpoint,
        throat_x_m=float(midpoint[0]),
        throat_height_m=float(throat_height),
        throat_angle_uncorrected_deg=uncorrected_angle,
        throat_height_ratio=throat_height / height_out,
        throat_error_bound_m=2 * resolution,
        minimum_clearance_m=minimum_clearance,
        minimum_clearance_contacts=np.asarray([minimum_contact0, minimum_contact1]),
        minimum_clearance_error_bound_m=2 * resolution,
        inscribed_circle_centers=np.asarray(centers).reshape((-1, 2)),
        inscribed_circle_contacts=np.asarray(contacts).reshape((-1, 2, 2)),
        circle_equidistance_residual_m=max(residuals, default=float("inf")),
        geometry_valid=geometry_valid,
        throat_internal=internal,
        overall_reduced_expansion=(
            float(np.max(reduced) / reduced[0]) if len(reduced) and reduced[0] > 0.0 else float("inf")
        ),
        geometry_method="closed-solid segment clearance; two-wall medial-axis inscribed circles; height correction outside asin",
    )


def rotor_sections(radial, delta):
    """Пять долей расхода в пределах пера. Кольцо газа до корпуса остаётся полным."""
    flows = {"in": radial["inlet"], "out": radial["outlet"]}
    f = np.linspace(0, 1, 5)
    fields = {"mass_fraction": f}
    for side, flow in flows.items():
        tip = flow.r.iloc[-1] - delta
        if tip <= flow.r.iloc[0]:
            raise ValueError("Зазор превышает высоту кольца")
        through_span = np.interp(tip, flow.r, flow.mass)
        for key in ["r", "beta", "p", "T", "w", "M_w"]:
            fields[f"{side}_{key}"] = np.interp(f * through_span, flow.mass, flow[key])
    return pd.DataFrame(fields)


def cascade_inputs(r, radials, channel):
    rows = {}
    for _, blade in channel["blade_rows"].iterrows():
        i = int(blade.stage)
        s = r["stages"][i - 1]
        rd = radials[i - 1]
        kind = blade.kind
        parts = []
        # Статор охватывает газовое кольцо, открытое РК заканчивается под зазором.
        sections = rd.get("blade_sections", rd["sections"]) if kind == "РК" else rd["sections"]
        for j, row in sections.iterrows():
            if kind == "СА":
                if i == 1:
                    beta_in = 90.0
                else:
                    # Свободный переход: угловой момент вдоль одинаковых массовых линий;
                    # осевая скорость переносится с тем же выбранным μ; подмешивания воздуха нет.
                    prev = radials[i - 2]["sections"].iloc[j]
                    ratio = r["stages"][i - 2]["G"] / s["G"]
                    f = float(row["mass_fraction"])
                    rin = math.sqrt(
                        (blade.rtip - blade.l_in) ** 2 + f * (blade.rtip**2 - (blade.rtip - blade.l_in) ** 2)
                    )
                    cu = r["cfg"].mu * ratio * float(prev.out_r) * float(prev.out_cu) / rin
                    ca = r["cfg"].mu * ratio * float(prev.out_ca)
                    beta_in = math.degrees(math.atan2(ca, cu))
                beta_out = float(row.in_alpha)
                radius = float(row.in_r)
                vel = float(row.in_c)
                T = float(row.in_T)
                p = float(row.in_p)
                mach = float(row.in_M_c)
            else:
                beta_in = float(row.in_beta)
                beta_out = float(row.out_beta)
                radius = float(row.out_r)
                vel = float(row.out_w)
                T = float(row.out_T)
                p = float(row.out_p)
                mach = float(row.out_M_w)
            parts.append(
                dict(
                    section=int(j),
                    kind=kind,
                    beta_in=beta_in,
                    beta_out=beta_out,
                    radius=radius,
                    velocity=vel,
                    T=T,
                    p=p,
                    mach=mach,
                    l_in=float(blade.l_in),
                    l_out=float(blade.l_out),
                    bax=float(blade.bax),
                )
            )
        rows[blade["name"]] = parts
    return rows


def _book_body_thickness_ratios(profile):
    """Actual wall clearance along suction arc length; not a plotted offset.

    Numerical shape guard, not a textbook correlation. It prevents a thin
    waist followed by a second thickening while retaining a finite exit cut.
    """
    suction = profile["suction"]
    pressure = profile["pressure"]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(suction, axis=0), axis=1))]
    fractions = np.array([0.2, 0.35, 0.5, 0.65, 0.8])
    samples = np.column_stack([np.interp(fractions * arc[-1], arc, suction[:, k]) for k in (0, 1)])
    start = pressure[:-1]
    segments = np.diff(pressure, axis=0)
    offset = samples[:, None, :] - start[None, :, :]
    t = np.clip(np.sum(offset * segments[None, :, :], axis=2) / np.sum(segments * segments, axis=1), 0.0, 1.0)
    distances = np.linalg.norm(offset - t[:, :, None] * segments[None, :, :], axis=2)
    return distances.min(axis=1) / profile["maximum_thickness_m"]


RELATIVE_PITCH_TYPICAL = (0.70, 0.85)
ROOT_RELATIVE_PITCH_GUIDE = 0.55


def _profile_geometry_criteria(pr, geo, section):
    target = (
        BOOK_DEFAULTS["max_thickness_stator_over_chord"]
        if pr["kind"] == "СА"
        else BOOK_DEFAULTS["max_thickness_rotor_over_chord"]
    )
    return {
        "вписанные круги": geo["geometry_valid"],
        "нет пересечений": not geo["intersections"] and not geo["self_intersection"],
        "угол горла": abs(geo["angle_error_deg"]) <= 2.0,
        "толщина выходной кромки": geo["te_over_throat"] <= 1.2 * geo["book_te_over_throat"],
        "местная диффузорность": geo["max_reduced_expansion"] <= 1.02,
        "максимальная толщина": abs(pr["relative_max_thickness"] - target) <= 0.015,
        "толщина тела без пережатия": bool(
            np.all(_book_body_thickness_ratios(pr) >= np.array([0.65, 0.60, 0.45, 0.30, 0.15]))
        ),
        "относительный шаг": (ROOT_RELATIVE_PITCH_GUIDE if section == 0 else RELATIVE_PITCH_TYPICAL[0])
        <= pr["pitch"] / pr["chord"]
        <= RELATIVE_PITCH_TYPICAL[1],
    }


def _quadratic_controls(start, end, start_tangent, end_tangent):
    lengths = np.linalg.solve(np.column_stack((start_tangent, end_tangent)), end - start)
    if np.min(lengths) <= 0:
        raise ValueError("Касательные не ограничивают контрольный треугольник")
    return np.array([start, start + lengths[0] * start_tangent, end])


def _parabola_nearest(controls, point):
    """Точная проекция на составную параболическую спинку."""
    contacts = []
    for index, (start, vertex, end) in enumerate(controls):
        a = start - 2 * vertex + end
        b = 2 * (vertex - start)
        d = start - point
        roots = np.polynomial.polynomial.polyroots([d @ b, b @ b + 2 * d @ a, 3 * a @ b, 2 * a @ a])
        t = np.array(
            [0.0, 1.0] + [root.real for root in roots if abs(root.imag) < 1e-10 and 0 < root.real < 1]
        )
        candidates = start + t[:, None] * (b + t[:, None] * a)
        distances = np.linalg.norm(candidates - point, axis=1)
        j = np.argmin(distances)
        contacts.append((distances[j], index + t[j], candidates[j], b + 2 * t[j] * a))
    return min(contacts, key=lambda record: record[0])


def independent_profile_shape(
    spec, bax, pitch, parameters, points=None, *, edge=0.0005, nose_radius_ratio=None
):
    """Две параболы спинки и независимая парабола корытца."""
    stagger, incidence, wedge_in, wedge_out, station, thickness_ratio = parameters
    radius_ratio = (
        BOOK_DEFAULTS["leading_radius_over_bax"] if nose_radius_ratio is None else nose_radius_ratio
    )
    r1, r2 = radius_ratio * bax, edge / 2
    c1 = np.array([r1, 0.0])
    c2 = np.array([bax - r2, -(bax - r1 - r2) / np.tan(np.deg2rad(stagger))])
    pressure_in = 90 - spec["beta_in"] - incidence
    pressure_out = spec["beta_out"] - spec["deviation"] - 90
    angles = np.deg2rad([pressure_in + wedge_in, pressure_in, pressure_out - wedge_out, pressure_out])
    if np.any(abs(angles) >= np.pi / 2 - 1e-4):
        raise ValueError("Касательная вышла за активную полуокружность")
    tangents = np.column_stack([np.cos(angles), np.sin(angles)])
    normals = tangents[:, ::-1] * [-1, 1]
    l, g = c1 + r1 * normals[0], c1 - r1 * normals[1]
    f, h = c2 + r2 * normals[2], c2 - r2 * normals[3]
    pressure = _quadratic_controls(g, h, tangents[1], tangents[3])
    w = (1 - station) ** 2 * g + 2 * (1 - station) * station * pressure[1] + station**2 * h
    u = (1 - station) * (pressure[1] - g) + station * (h - pressure[1])
    u /= np.linalg.norm(u)
    chord = float(np.hypot(bax, c2[1]))
    thickness = thickness_ratio * chord
    q = w + thickness * np.array([-u[1], u[0]])
    front = _quadratic_controls(l, q, tangents[0], u)
    rear = _quadratic_controls(q, f, u, tangents[2])
    controls = (front, rear)
    if any(np.any(np.diff(curve[:, 0]) <= 0) for curve in (*controls, pressure)):
        raise ValueError("Нарушен порядок участков")
    if any(_book_cross(curve[1] - curve[0], curve[2] - curve[1]) >= 0 for curve in controls):
        raise ValueError("Перегиб спинки")
    neighbor = c2 + [0, pitch]
    distance, t, P, v = _parabola_nearest(controls, neighbor)
    if not 0 < t < 2 or distance <= r2:
        raise ValueError("Горло не лежит на теле спинки")
    delta = P - neighbor
    ta = np.arctan2(delta[1], delta[0])
    if not angles[3] - np.pi / 2 <= ta <= 0:
        raise ValueError("Контакт горла вне дуги соседней выходной кромки")
    contact = neighbor + delta * r2 / distance
    gamma = np.rad2deg(np.arctan2(v[1], v[0]) - angles[2])
    le, te = np.array([0.0, 0.0]), np.array([bax, c2[1]])
    tolerance = bax / ((points or 161) - 1) ** 2
    parabolas = (*controls, pressure)
    if points is None:
        curves = [_book_bezier(c, np.linspace(0, 1, 17)) for c in parabolas]
    else:
        curves = [_book_sample_bezier(c, tolerance) for c in parabolas]
    nose_s = _book_arc(c1, r1, np.pi, angles[0] + np.pi / 2, tolerance)
    nose_p = _book_arc(c1, r1, np.pi, angles[1] + 3 * np.pi / 2, tolerance)
    tail_s = _book_arc(c2, r2, angles[2] + np.pi / 2, 0.0, tolerance)
    tail_p = _book_arc(c2, r2, angles[3] - np.pi / 2, 0.0, tolerance)
    nose_s[0] = nose_p[0] = le
    tail_s[-1] = tail_p[-1] = te
    suction = np.vstack((nose_s[:-1], curves[0], curves[1][1:], tail_s[1:]))
    pressure_side = np.vstack((nose_p[:-1], curves[2], tail_p[1:]))
    polygon = np.vstack((suction, pressure_side[-2::-1]))
    return dict(
        controls=controls,
        pressure_control=pressure,
        suction=suction,
        pressure=pressure_side,
        polygon=polygon,
        chord=chord,
        bax=bax,
        pitch=pitch,
        te=2 * r2,
        rLE=r1,
        rTE=r2,
        beta_in_metal=spec["beta_in"] + incidence,
        beta_out_metal=spec["beta_out"] - spec["deviation"],
        beta_out_flow=spec["beta_out"],
        kind=spec["kind"],
        stagger_deg=stagger,
        inlet_wedge_deg=wedge_in,
        trailing_wedge_deg=wedge_out,
        gamma_back_deg=gamma,
        throat_book_contacts=np.array([P, contact]),
        throat_vinogradov_m=distance - r2,
        discretization_error_m=tolerance,
        design_thickness_m=thickness,
        design_thickness_center=(w + q) / 2,
        thickness_contacts=np.array([w, q]),
        thickness_x_fraction=(w[0] + q[0]) / (2 * bax),
        leading_arc=np.vstack((nose_p[::-1], nose_s[1:])),
        parameters=tuple(parameters),
        deviation=spec["deviation"],
    )
