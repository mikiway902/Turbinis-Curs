"""Построение профиля по Виноградову и выбор сечений для заданного шага."""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import brentq, newton
from shapely.geometry import Polygon

from ..config import ROTOR_AREA_RATIO
from .curves import (
    BezierCurve,
    CircularArc,
    CompositeCurve,
    arc_between,
    nearest_parameter_to_point,
    tangent_intersection,
)


class ConstructionError(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class ProfileSpec:
    axial_width_m: float
    stagger_deg: float
    inlet_metal_deg: float
    outlet_metal_deg: float
    pitch_m: float
    leading_radius_m: float
    trailing_radius_m: float
    trailing_wedge_deg: float = 7.0
    throat_multiplier: float = 1.05
    origin_y_m: float = 0.1
    incidence_deg: float = 0.0
    deviation_deg: float = 0.0
    back_angle_deg: float = 7.0
    relative_thickness: float = 0.15
    thickness_location: float = 0.4

    def __post_init__(self):
        values = vars(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("profile specification must be finite")
        for name in ("axial_width_m", "pitch_m", "leading_radius_m", "trailing_radius_m"):
            if values[name] <= 0:
                raise ValueError(name + " must be positive")
        if self.leading_radius_m + self.trailing_radius_m >= self.axial_width_m:
            raise ValueError("edge circles do not fit axial width")
        if (
            not 0 < self.stagger_deg < 180
            or not 0 < self.inlet_metal_deg < 180
            or not 0 < self.outlet_metal_deg < 180
        ):
            raise ValueError("profile angles must be strictly between 0 and 180 degrees")
        if not 0 < self.trailing_wedge_deg < 90 or self.throat_multiplier <= 0:
            raise ValueError("invalid wedge or throat multiplier")
        if not 0 < self.relative_thickness < 1 or not 0 < self.thickness_location < 1:
            raise ValueError("thickness and thickness position must be fractions in (0,1)")


@dataclass(frozen=True)
class SectionProfile:
    suction: CompositeCurve
    pressure: CompositeCurve
    leading_edge: CircularArc
    trailing_edge: CircularArc
    metadata: dict[str, Any] = field(default_factory=dict)

    def contour(self, count_per_side=401):
        if count_per_side < 3:
            raise ValueError("need at least three points per side")
        edge_count = max(17, count_per_side // 8)
        pieces = (
            self.suction.sample(count_per_side),
            self.trailing_edge.sample(edge_count),
            self.pressure.sample(count_per_side)[::-1],
            self.leading_edge.sample(edge_count),
        )
        points = np.vstack([p[:-1] for p in pieces])
        return np.vstack((points, points[0]))


"""EXPERIMENTAL Vinogradov (2010), tables 2.1–3.2, pp. 19–46.

Lengths are metres; angles in the spec are degrees. The exact quadratic
replaces the book's sparse-point cubic spline, not its geometric construction.
No flow/metal-angle identity or empirical radius/pitch default is introduced.
"""


def parabolic_envelope(start, end, start_angle_rad, end_angle_rad):
    """Exact table 2.2 half-median/envelope parabola (pp. 29–33).

    For tangent intersection B, Q(t)=(1-t)^2 A+2t(1-t)B+t^2 C.
    Q(1/2)=(B+(A+C)/2)/2 and Q'(1/2)=C-A, exactly the
    printed midpoint and parallel-tangent rules, recursively on both halves.
    Tangent angles specify lines, not necessarily forward-oriented vectors.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    try:
        control = tangent_intersection(start, start_angle_rad, end, end_angle_rad)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ConstructionError(
            "Parallel endpoint tangents do not define a parabola", details={"source": "table 2.2"}
        ) from exc
    return BezierCurve(np.array([start, control, end]))


def _point(center, radius, angle):
    return center + radius * np.array([math.cos(angle), math.sin(angle)])


def build_scheme(spec: ProfileSpec) -> dict:
    """Table 2.1, items 1–41 (pp. 20–28), including circular pressure side.

    Returns SI points A/O1/O2/O2_pitch/O3/g/h/l/f/B/p, dimensional
    chord_m, pressure_radius_m, design_throat_m, and radian tangent angles.
    p is the *prescribed* throat point, not a forced point on the parabola.
    Item 19's undefined beta_2 is read as outlet metal angle: this uniquely
    reproduces printed p=(91.719,42.793) mm.
    """
    b = spec.axial_width_m
    stagger = math.radians(spec.stagger_deg)
    inlet = math.radians(spec.inlet_metal_deg)
    outlet = math.radians(spec.outlet_metal_deg)
    wedge = math.radians(spec.trailing_wedge_deg)
    chord = b / math.sin(stagger)
    slope = -1.0 / math.tan(stagger)
    r1, r2 = spec.leading_radius_m, spec.trailing_radius_m
    o1 = np.array([r1, spec.origin_y_m + slope * r1])
    o2 = np.array([b - r2, spec.origin_y_m + slope * (b - r2)])
    o2p = o2 + np.array([0.0, spec.pitch_m])
    beta_h = outlet + wedge / 2
    h = _point(o2, r2, math.pi + beta_h)
    delta = h - o1
    denominator = 2 * (np.dot(delta, [math.cos(beta_h), math.sin(beta_h)]) + r1)
    if denominator <= 0:
        raise ConstructionError(
            "Circular pressure construction has no positive radius",
            details={"denominator_m": float(denominator)},
        )
    radius = float((np.dot(delta, delta) - r1 * r1) / denominator)
    if radius <= 0:
        raise ConstructionError("Circular pressure radius is nonpositive", details={"radius_m": radius})
    o3 = h - radius * np.array([math.cos(beta_h), math.sin(beta_h)])
    theta_g = math.atan2(*(o3 - o1)[::-1]) % (2 * math.pi)
    g = _point(o1, r1, theta_g)
    pressure_inlet_angle = theta_g - 3 * math.pi / 2
    # Reflect the pressure tangent about the explicit inlet-metal direction.
    inlet_direction = math.pi / 2 - inlet
    angle_l = 2 * inlet_direction - pressure_inlet_angle
    l = _point(o1, r1, angle_l + math.pi / 2)
    theta_f = outlet - wedge / 2
    f = _point(o2, r2, theta_f)
    angle_f = theta_f + math.pi / 2
    parabola = parabolic_envelope(l, f, angle_l, angle_f)
    throat = spec.pitch_m * math.sin(outlet) / spec.throat_multiplier
    beta_p = outlet - wedge / 2 + math.radians(spec.back_angle_deg)
    p = o2p - (throat + r2) * np.array([math.sin(beta_p), math.cos(beta_p)])
    return {
        "A": np.array([0.0, spec.origin_y_m]),
        "O1": o1,
        "O2": o2,
        "O2_pitch": o2p,
        "O3": o3,
        "g": g,
        "h": h,
        "l": l,
        "f": f,
        "B": parabola.control_points[1],
        "p": p,
        "chord_m": chord,
        "pressure_radius_m": radius,
        "design_throat_m": throat,
        "inlet_wedge_deg": math.degrees(2 * (angle_l - inlet_direction)),
        "angle_l_rad": angle_l,
        "angle_f_rad": angle_f,
        "theta_g_rad": theta_g,
        "theta_h_rad": math.pi + beta_h,
        "theta_l_rad": angle_l + math.pi / 2,
        "theta_f_rad": theta_f,
        "parabola": parabola,
    }


def _throat(parabola, scheme, spec):
    """Table 3.1 items 43–47: normal contact with adjacent trailing circle."""
    center = scheme["O2_pitch"]
    t = nearest_parameter_to_point(parabola, center)
    p = parabola.evaluate(t)
    tangent = parabola.evaluate(t, 1)
    angle = math.degrees(math.atan2(tangent[1], tangent[0]))
    distance = float(np.linalg.norm(center - p))
    return {
        "throat_point_m": p.tolist(),
        "throat_parameter": t,
        "throat_circle_radius_m": distance,
        "throat_m": distance - spec.trailing_radius_m,
        "back_angle_deg": angle + 90 - spec.outlet_metal_deg + spec.trailing_wedge_deg / 2,
        "throat_contact_is_interior": bool(0 < t < 1),
    }


def _assemble(spec, scheme, pressure, parabola, method):
    leading = arc_between(scheme["O1"], pressure.evaluate(0), parabola.evaluate(0), clockwise=True)
    trailing = arc_between(scheme["O2"], parabola.evaluate(1), pressure.evaluate(1), clockwise=True)
    metadata = {
        "method": method,
        "status": "EXPERIMENTAL",
        "source": "Vinogradov 2010, tables 2.1–3.1",
        "chord_m": float(scheme["chord_m"]),
        "pressure_radius_m": float(scheme["pressure_radius_m"]),
        "inlet_wedge_deg": float(scheme["inlet_wedge_deg"]),
        "design_throat_m": float(scheme["design_throat_m"]),
        "points_m": {
            name: scheme[name].tolist()
            for name in ("A", "O1", "O2", "O2_pitch", "O3", "g", "h", "l", "f", "B", "p")
        },
        "representation": "exact quadratic half-median envelope, not book cubic spline",
        **_throat(parabola, scheme, spec),
    }
    return SectionProfile(CompositeCurve((parabola,)), pressure, leading, trailing, metadata)


def build_parabolic_profile(spec: ProfileSpec) -> SectionProfile:
    """Table 3.1 (pp. 34–43): closed parabolic suction/circular pressure.

    The actual throat/back angle are outputs. As p34 states, the initial
    prescribed throat point generally does not lie on the constructed parabola.
    Radius and pitch are explicit dimensional inputs rather than correlations.
    """
    scheme = build_scheme(spec)
    pressure = CompositeCurve((arc_between(scheme["O3"], scheme["g"], scheme["h"], clockwise=True),))
    return _assemble(spec, scheme, pressure, scheme["parabola"], "vinogradov_parabolic")


def _arc_from_tangent(start, end, tangent):
    delta = end - start
    normal = np.array([-tangent[1], tangent[0]])
    denominator = 2 * np.dot(delta, normal)
    if abs(denominator) < 1e-13 * np.linalg.norm(delta):
        raise ConstructionError(
            "Two-circle pressure degenerates to a straight segment",
            details={"normal_projection_m": float(denominator / 2)},
        )
    signed_radius = np.dot(delta, delta) / denominator
    center = start + signed_radius * normal
    return arc_between(center, start, end, clockwise=bool(signed_radius < 0))


def build_two_circle_pressure_profile(
    spec: ProfileSpec, *, inlet_wedge_deg: float, tangent_distance_ratio: float = 1.0
) -> SectionProfile:
    """Fig. 2.3 (p19), two-circle pressure alternative, EXPERIMENTAL.

    The book gives no join/radius equations or numerical example. This explicit
    G1 biarc reconstruction requires an inlet wedge and positive tangent-length
    ratio (software choice, not an empirical/source correlation). No automatic
    adjustment of either input is made to force a desired thickness.
    """
    if (
        not 0 < inlet_wedge_deg < 180
        or not math.isfinite(tangent_distance_ratio)
        or tangent_distance_ratio <= 0
    ):
        raise ConstructionError("Biarc needs an admissible inlet wedge and positive finite ratio", details={})
    scheme = build_scheme(spec)
    inlet_direction = math.pi / 2 - math.radians(spec.inlet_metal_deg)
    angle_g = inlet_direction - math.radians(inlet_wedge_deg) / 2
    angle_l = inlet_direction + math.radians(inlet_wedge_deg) / 2
    g = _point(scheme["O1"], spec.leading_radius_m, angle_g - math.pi / 2)
    l = _point(scheme["O1"], spec.leading_radius_m, angle_l + math.pi / 2)
    h = scheme["h"]
    tangent0 = np.array([math.cos(angle_g), math.sin(angle_g)])
    angle_h = math.radians(spec.outlet_metal_deg + spec.trailing_wedge_deg / 2) - math.pi / 2
    tangent1 = np.array([math.cos(angle_h), math.sin(angle_h)])
    delta = h - g
    ratio = tangent_distance_ratio
    a = 2 * ratio * (1 - np.dot(tangent0, tangent1))
    b = 2 * np.dot(delta, tangent0 + ratio * tangent1)
    c = -np.dot(delta, delta)
    if abs(a) < 1e-14:
        distance = -c / b if b > 0 else -1.0
    else:
        distance = -2 * c / (b + math.sqrt(b * b - 4 * a * c))
    if distance <= 0 or not math.isfinite(distance):
        raise ConstructionError("No positive biarc tangent distance", details={"distance_m": float(distance)})
    d0, d1 = distance, ratio * distance
    join = (d1 * (g + d0 * tangent0) + d0 * (h - d1 * tangent1)) / (d0 + d1)
    first = _arc_from_tangent(g, join, tangent0)
    backwards = _arc_from_tangent(h, join, -tangent1)
    second = CircularArc(backwards.center, backwards.radius, backwards.end_angle, backwards.start_angle)
    parabola = parabolic_envelope(l, scheme["f"], angle_l, scheme["angle_f_rad"])
    scheme.update(g=g, l=l, B=parabola.control_points[1], inlet_wedge_deg=inlet_wedge_deg)
    result = _assemble(
        spec, scheme, CompositeCurve((first, second)), parabola, "vinogradov_parabolic_two_circle_pressure"
    )
    result.metadata.update(
        {
            "source": "Vinogradov 2010, fig. 2.3, pp.18–19; explicit G1 biarc reconstruction",
            "biarc_tangent_distance_ratio": float(ratio),
            "biarc_join_m": join.tolist(),
            "pressure_radii_m": [float(first.radius), float(second.radius)],
            "biarc_join_is_software_choice": True,
        }
    )
    return result


def signed_integral(curve):
    """Интеграл x dy − y dx по дуге или квадратичной кривой Безье."""
    if isinstance(curve, CircularArc):
        displacement = curve.evaluate(1) - curve.evaluate(0)
        x, y = curve.center
        return (
            x * displacement[1]
            - y * displacement[0]
            + curve.radius**2 * (curve.end_angle - curve.start_angle)
        )
    t = 0.5 + np.array([-1.0, 1.0]) / np.sqrt(12.0)
    position, tangent = curve.evaluate(t), curve.evaluate(t, 1)
    return (position[:, 0] * tangent[:, 1] - position[:, 1] * tangent[:, 0]).mean()


@dataclass
class Section:
    spec: ProfileSpec
    blade: SectionProfile
    wedge: float
    ratio: float
    area: float
    angle: float
    contacts: np.ndarray

    @property
    def back_angle(self):
        return self.blade.metadata["back_angle_deg"]


def construct(original, stagger, wedge, outlet, ratio):
    spec = ProfileSpec(
        axial_width_m=original["bax"],
        stagger_deg=stagger,
        inlet_metal_deg=original["beta_in_metal"],
        outlet_metal_deg=outlet,
        pitch_m=original["pitch"],
        leading_radius_m=original["rLE"],
        trailing_radius_m=original["rTE"],
        trailing_wedge_deg=original["trailing_wedge_deg"],
        origin_y_m=0.0,
    )
    blade = build_two_circle_pressure_profile(spec, inlet_wedge_deg=wedge, tangent_distance_ratio=ratio)
    meta = blade.metadata
    (suction,) = blade.suction.segments
    if np.min(np.diff(suction.control_points[:, 0])) <= 0 or not meta["throat_contact_is_interior"]:
        raise ValueError("Горло или спинка вне рабочего участка")
    point = np.asarray(meta["throat_point_m"])
    edge = blade.trailing_edge
    center = edge.center + [0.0, spec.pitch_m]
    normal = point - center
    contact = center + normal * (edge.radius / np.linalg.norm(normal))
    polar_angle = np.arctan2(normal[1], normal[0])
    if (edge.start_angle - polar_angle) % (2 * np.pi) > edge.start_angle - edge.end_angle + 1e-10:
        raise ValueError("Горло касается продолжения дуги кромки")
    gap = meta["throat_m"]
    if not 0 < gap < spec.pitch_m:
        raise ValueError("Недопустимая ширина горла")
    x_fraction = (point[0] + contact[0]) / (2 * spec.axial_width_m)
    height = original["height_in"] + x_fraction * (original["height_out"] - original["height_in"])
    angle = np.degrees(np.arcsin(gap / spec.pitch_m)) * height / original["height_out"]
    area = (
        abs(
            signed_integral(suction)
            + signed_integral(edge)
            + signed_integral(blade.leading_edge)
            - sum(signed_integral(arc) for arc in blade.pressure.segments)
        )
        / 2
    )
    return Section(spec, blade, wedge, ratio, area, angle, np.array([point, contact]))


def roots_on_grid(function, grid):
    """Ищет смены знака в непрерывных допустимых интервалах."""
    previous = None
    for x in grid:
        try:
            value = function(x)
        except ValueError:
            previous = None
            continue
        if value == 0:
            yield x
        elif previous is not None and value * previous[1] < 0:
            try:
                yield brentq(function, previous[0], x, xtol=1e-10)
            except ValueError:
                pass
        previous = x, value


def candidates(original, outlet, angle_offset):
    """Угол установки замыкает горло, отношение длин касательных — площадь."""
    target = original["beta_out_actual_flow"] + angle_offset
    results = []
    for wedge in (4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 35.0, 40.0):

        def angle_residual(stagger):
            return construct(original, stagger, wedge, outlet, 1.0).angle - target

        for stagger in roots_on_grid(angle_residual, np.arange(12.0, 89.0, 4.0)):

            def area_residual(ratio):
                return construct(original, stagger, wedge, outlet, ratio).area / original["area"] - 1.0

            for ratio in roots_on_grid(area_residual, np.geomspace(0.04, 25.0, 15)):
                results.append(construct(original, stagger, wedge, outlet, ratio))
    return results


def arc_split(arc, angle):
    """Делит дугу кромки в осевой экстремальной точке по направлению обхода."""
    sweep = arc.end_angle - arc.start_angle
    offset = np.sign(sweep) * ((np.sign(sweep) * (angle - arc.start_angle)) % (2 * np.pi))
    if abs(offset) > abs(sweep):
        raise ValueError("Осевая крайняя точка лежит вне дуги кромки")
    split = arc.start_angle + offset
    return (
        CircularArc(arc.center, arc.radius, arc.start_angle, split),
        CircularArc(arc.center, arc.radius, split, arc.end_angle),
    )


def analytic_walls(section, tolerance):
    """Аппроксимация контура с ограниченной стрелой прогиба для измерения прохода."""
    blade = section.blade

    def sample(curve):
        if isinstance(curve, CircularArc):
            step = 2 * np.arccos(np.clip(1 - tolerance / curve.radius, -1, 1))
            n = max(3, int(np.ceil(abs(curve.end_angle - curve.start_angle) / step)))
        else:
            a, b, c = curve.control_points
            n = max(3, int(np.ceil(np.sqrt(np.linalg.norm(a - 2 * b + c) / (4 * tolerance)))))
        return curve.sample(n + 1)

    lower_nose, upper_nose = arc_split(blade.leading_edge, np.pi)
    upper_tail, lower_tail = arc_split(blade.trailing_edge, 0.0)
    su = [sample(upper_nose), sample(blade.suction.segments[0]), sample(upper_tail)]
    pr = [
        sample(lower_nose)[::-1],
        *(sample(arc) for arc in blade.pressure.segments),
        sample(lower_tail)[::-1],
    ]

    def join(parts):
        return np.vstack([*(part[:-1] for part in parts), parts[-1][-1]])

    return join(su), join(pr)


def main_sections(reference, design, rotor_area_ratio=ROTOR_AREA_RATIO):
    """Фиксируем втулочное сечение каждого РК. Площади линейны по доле расхода."""
    if set(reference) != set(design.index):
        raise ValueError("Набор параметров должен охватывать все сечения четырёх венцов.")
    if rotor_area_ratio != 2.0:
        raise ValueError("Для обоих РК условие проекта F втулки / F периферии = 2.")

    def build(key, ratio):
        p = design.loc[key]
        spec = {
            **reference[key],
            "bax": p["bₐ, мм"] / 1000,
            "rLE": p["Радиус входной кромки, мм"] / 1000,
            "rTE": p["Радиус выходной кромки, мм"] / 1000,
            "beta_in_metal": p["Угол входа по металлу, °"],
            "trailing_wedge_deg": p["Выходной клин, °"],
        }
        return construct(
            spec, p["Угол установки, °"], p["Входной клин, °"], p["Угол выхода по металлу, °"], ratio
        )

    sections = {key: build(key, design.loc[key, "Отношение длин касательных"]) for key in reference}
    for row in ("РК1", "РК2"):
        keys = [(row, j) for j in range(5)]
        fractions = np.array([reference[k]["mass_fraction"] for k in keys])
        np.testing.assert_allclose(fractions, np.linspace(0, 1, 5))
        root = sections[row, 0].area
        targets = root * (1 - fractions + fractions / rotor_area_ratio)
        for key, target in zip(keys, targets, strict=True):
            before = sections[key]
            if np.isclose(before.area, target, rtol=1e-10, atol=0.0):
                continue
            ratios = roots_on_grid(
                lambda ratio: build(key, ratio).area / target - 1.0, np.geomspace(0.04, 25.0, 81)
            )
            ratio = min(ratios, key=lambda x: abs(np.log(x / before.ratio)), default=None)
            if ratio is None:
                raise ValueError(f"{key}: площадь {1e6 * target:.5f} мм² недостижима при заданных углах.")
            sections[key] = build(key, ratio)
        np.testing.assert_allclose([sections[key].area for key in keys], targets, atol=0.0, rtol=1e-9)
    return sections


def fit_section(spec, area, gamma, wedge, rotor):
    """Угол замыкает горло. Дуги корыта замыкают площадь пера."""

    def make(x, k):
        return construct(spec, gamma, wedge, x, k)

    goal = spec["beta_out_actual_flow"]
    for add in (0.0, 1.5, 4.0, -1.0):
        try:
            angle = newton(
                lambda x: make(x, 1.0).angle - goal,
                goal + (3 if rotor else 1) + add,
                tol=1.0e-9,
                maxiter=12,
            )
            break
        except (ValueError, RuntimeError):
            continue
    else:
        raise ValueError("Не найден угол горла")
    ratios = [7.0]
    if rotor:
        ratios = list(
            roots_on_grid(lambda k: make(angle, k).area / area - 1, np.geomspace(0.04, 30.0, 16))
        )
    tol = spec["bax"] / 160**2
    for k in reversed(ratios):
        sec = make(angle, k)
        su, pr = analytic_walls(sec, tol)
        if min(np.diff(su[:, 0]).min(), np.diff(pr[:, 0]).min()) < -1e-12:
            continue
        p = np.vstack([su, pr[-2::-1]])
        solid = Polygon(p)
        throat = sec.blade.metadata["throat_m"]
        if not solid.is_valid or solid.distance(Polygon(p + [0, spec["pitch"]])) + 2 * tol < throat:
            continue
        return sec
    raise ValueError("Не найдена площадь без перекрытия горла")
