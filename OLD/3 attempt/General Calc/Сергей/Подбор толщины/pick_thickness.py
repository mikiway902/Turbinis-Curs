"""Fit section thickness and its location without changing the cascade or velocity data."""

from math import comb
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from drawing import export_sections
from geometry import Arc, Curve, construction, cross, measure, regular_section
from profiles import controls, normal

# axial centre / axial chord, inscribed diameter / full chord.
# The other two original profiles already have monotone surface turning.
TARGETS = {
    ("СА", "Втулка"): (0.45, 0.13),
    ("СА", "Периферия"): (0.33, 0.13),
    ("РК", "Втулка"): (0.53, 0.15),
    ("РК", "Среднее"): (0.44, 0.11),
}


def bernstein(degree, t):
    t = np.asarray(t).reshape(-1, 1)
    return np.column_stack(
        [comb(degree, i) * t[:, 0] ** i * (1 - t[:, 0]) ** (degree - i) for i in range(degree + 1)]
    )


def smooth_section(p, station, fraction):
    a, d, b, e, h, ts, tp, us, up, th, rear, front = construction(p)
    diameter = fraction * p.b
    front_guides = controls(a, h, ts, th, (1, 1))
    pressure_guides = controls(d, e, tp, up, (1, 1))
    length = np.linalg.norm(b - h)

    def flanks(z):
        suction = np.array([a, a + (front_guides[1] - a) * z[0], h + (front_guides[2] - h) * z[1], h])
        pressure = np.array(
            [d, d + (pressure_guides[1] - d) * z[2], e + (pressure_guides[2] - e) * z[3], e]
        )
        vel = 3 * (suction[3] - suction[2])
        acc = 6 * (suction[3] - 2 * suction[2] + suction[1])
        curvature = cross(vel, acc) / np.linalg.norm(vel) ** 3
        # A free quartic Bézier with the exact curvature of the front cubic at the throat.
        l1, l2, l3 = z[7:10] * length
        tail = np.array(
            [h, h + l1 * th, h + l2 * th + 4 / 3 * curvature * l1 * l1 * normal(th), b - l3 * us, b]
        )
        return suction, tail, pressure

    def contact(cp, t):
        u = 1 - t
        return (
            u**3 * cp[0] + 3 * u * u * t * cp[1] + 3 * u * t * t * cp[2] + t**3 * cp[3],
            3 * (u * u * (cp[1] - cp[0]) + 2 * t * u * (cp[2] - cp[1]) + t * t * (cp[3] - cp[2])),
        )

    def contacts(z):
        suction, _, pressure = flanks(z)
        return *contact(suction, z[4]), *contact(pressure, z[5])

    def disk_constraints(z):
        ps, ds, pp, dp = contacts(z)
        radial = np.array([np.cos(z[6]), np.sin(z[6])])
        return np.r_[
            (ps - pp - diameter * radial) / p.b,
            ds @ radial / p.b,
            dp @ radial / p.b,
            (ps[0] + pp[0]) / (2 * p.bx) - station,
        ]

    t = np.linspace(0, 1, 25)
    basis = {n: [bernstein(n - i, t) for i in (1, 2, 3)] for n in (3, 4)}

    def fields(z):
        curvature = []
        gradient = []
        weights = []
        for cp in flanks(z):
            n = len(cp) - 1
            q, dq, ddq = basis[n]
            vel = n * (q @ np.diff(cp, axis=0))
            acc = n * (n - 1) * (dq @ np.diff(cp, n=2, axis=0))
            jerk = n * (n - 1) * (n - 2) * (ddq @ np.diff(cp, n=3, axis=0))
            speed = np.linalg.norm(vel, axis=1)
            k = cross(vel, acc) / speed**3
            dk_ds = cross(vel, jerk) / speed**4 - 3 * k * np.einsum("ij,ij->i", vel, acc) / speed**3
            curvature.append(k * p.b)
            gradient.append(dk_ds * p.b**2)
            weights.append(speed / p.b)
        return np.array(curvature), np.array(gradient), np.array(weights)

    def energy(z):
        k, dk_ds, w = fields(z)
        return np.trapezoid((k**2 + 0.07 * dk_ds**2) * w, t).sum()

    def turning(z):
        k, _, _ = fields(z)
        return np.r_[(-k - 0.002).ravel(), np.diff(flanks(z)[1][:, 0]) / p.b - 0.002]

    limits = (
        [(0.08, 0.99)] * 4 + [(0.03, 0.96)] * 2 + [(0.05, 3.09), (0.06, 0.48), (0.18, 0.85), (0.06, 0.48)]
    )
    for seed in (0.66, 0.57, 0.75):
        initial = np.r_[[seed] * 4, 0.44, 0.4, 1.3, 0.24, 0.50, 0.24]
        fit = minimize(
            energy,
            initial,
            method="SLSQP",
            bounds=limits,
            constraints=[dict(type="eq", fun=disk_constraints), dict(type="ineq", fun=turning)],
            options=dict(maxiter=180, ftol=3e-9),
        )
        if (
            fit.success
            and np.max(np.abs(disk_constraints(fit.x))) < 5.0e-8
            and turning(fit.x).min() > -1.0e-7
        ):
            break
    else:
        raise ValueError(f"{p.венец}/{p.сечение}: подбор не сошёлся ({fit.message})")
    suction, tail, pressure = flanks(fit.x)
    ps, _, pp, _ = contacts(fit.x)
    params = p.copy()
    params.xm, params.ym = (ps + pp) / 2
    params.Dmax = diameter
    return params, [Curve(suction), Curve(tail), *rear, Curve(pressure[::-1]), *front]


def real_roots(poly):
    return sorted(r.real for r in poly.roots() if abs(r.imag) < 1.0e-8 and 0 < r.real < 1)


def reverse_turn(curves):
    """Integrate only increases in tangent angle, splitting at exact roots of curvature."""
    total = 0.0
    for curve in curves:
        cp = curve.points
        n = len(cp) - 1
        x, y = [Polynomial([comb(n, i) * np.diff(v, n=i)[0] for i in range(n + 1)]) for v in cp.T]
        vx, vy = x.deriv(), y.deriv()
        assert min(vx(t) for t in (0.0, 1.0, *real_roots(vx.deriv()))) > 0
        numerator = vx * vy.deriv() - vy * vx.deriv()
        knots = np.array([0, *real_roots(numerator), 1])
        slopes = np.degrees(np.arctan2(vy(knots), vx(knots)))
        total += np.maximum(np.diff(slopes), 0).sum()
    return total


def flanks_by_side(curves):
    arc = next(i for i, c in enumerate(curves) if isinstance(c, Arc))
    return curves[:arc], [c.reverse() for c in curves[arc + 2 : -2][::-1]]


def original_sections(directory=HERE.parent):
    controls_table = pd.read_csv(directory / "Контрольные точки.csv")
    original = {}
    for key, group in controls_table.groupby(["Венец", "Сечение"], sort=False):
        curves = []
        for _, seg in group.groupby("Сегмент", sort=True):
            if seg["Тип"].iloc[0] == "Дуга":
                coords = seg.iloc[0, 5:10].to_numpy(dtype=float)
                curves.append(Arc(coords[:2], coords[2], *np.radians(coords[3:])))
            else:
                curves.append(Curve(seg.sort_values("Номер точки (с 0)").iloc[:, 5:7].to_numpy()))
        original[key] = curves
    return original


def run():
    from comparison import compare_root

    original = original_sections()
    source = pd.read_csv(HERE.parent / "исходные_данные.csv")
    rows = source.copy()
    sections = []
    comparison = []
    for i, p in source.iterrows():
        key = (p.венец, p.сечение)
        if key in TARGETS:
            revised, curves = smooth_section(p, *TARGETS[key])
        else:
            revised, curves = p.copy(), regular_section(p)
        changes = ["Dmax", "xm", "ym"]
        rows.loc[i, changes] = revised[changes]
        checked = measure(revised, curves)
        sections.append((curves, checked))
        old_turns = [reverse_turn(side) for side in flanks_by_side(original[key])]
        turns = [reverse_turn(side) for side in flanks_by_side(curves)]
        if max(turns) > 1.0e-5:
            raise ValueError(f"{key}: обратный поворот {turns}")
        comparison.append(
            dict(
                венец=p.венец,
                сечение=p.сечение,
                центр_был_проц=100 * p.xm / p.bx,
                центр_стал_проц=100 * revised.xm / p.bx,
                толщина_была_проц=100 * p.Dmax / p.b,
                толщина_стала_проц=100 * revised.Dmax / p.b,
                диаметр_мм=checked["measured_diameter"],
                горло_мм=checked["measured_gap"],
                спинка_обратный_поворот_до=old_turns[0],
                корытце_обратный_поворот_до=old_turns[1],
                спинка_обратный_поворот_после=turns[0],
                корытце_обратный_поворот_после=turns[1],
            )
        )
    checks = export_sections(rows, sections, HERE, fitted=True)
    stats = pd.DataFrame(comparison)
    stats.to_csv(HERE / "Сравнение параметров.csv", index=False, encoding="utf-8-sig")
    rows.to_csv(HERE / "Параметры варианта.csv", index=False, encoding="utf-8-sig")
    root = source[(source.венец == "РК") & (source.сечение == "Втулка")].index.item()
    compare_root(original[("РК", "Втулка")], sections[root][0], source.loc[root], rows.loc[root], HERE)
    return stats, checks
