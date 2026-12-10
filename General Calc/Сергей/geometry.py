"""Reconstruct Wang flanks from the section data in Sergey's PDF. All coordinates in mm."""

from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon, Point, LineString
from shapely.affinity import translate
from shapely.ops import nearest_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Wang"))
from profiles import Curve, Arc, cross, normal, tangent, quartic_tail, trace
from measurements import camber_line


def construction(p):
    ts, tp, us, up, th = map(
        tangent,
        (
            90 - p.металл_вх + p.клин_вх,
            90 - p.металл_вх,
            p.металл_вых - 90 - p.клин_вых,
            p.металл_вых - 90,
            p.theta,
        ),
    )
    r1, r2 = p.Dle / 2, p.Dte / 2
    # In this design the chord joins the axial extrema of the edge circles.
    cy = -p.bx / np.tan(np.deg2rad(p.gamma))
    c1, c2 = np.array([r1, 0.0]), np.array([p.bx - r2, cy])
    a, d = c1 + r1 * normal(ts), c1 - r1 * normal(tp)
    b, e = c2 + r2 * normal(us), c2 - r2 * normal(up)
    throat = c2 + [0, p.t] - (p.a + r2) * normal(th)
    phase = lambda v: np.arctan2(v[1], v[0])
    rear = [Arc(c2, r2, phase(normal(us)), 0), Arc(c2, r2, 0, phase(-normal(up)))]
    front = [Arc(c1, r1, phase(-normal(tp)), -np.pi), Arc(c1, r1, -np.pi, phase(ts) - 1.5 * np.pi)]
    return a, d, b, e, throat, ts, tp, us, up, th, rear, front


def jet(points, t):
    from math import comb

    def bezier(cp):
        n = len(cp) - 1
        return sum(comb(n, i) * t**i * (1 - t) ** (n - i) * v for i, v in enumerate(cp))

    n = len(points) - 1
    return (
        bezier(points),
        n * bezier(np.diff(points, axis=0)),
        n * (n - 1) * bezier(np.diff(points, n=2, axis=0)),
    )


def regular_section(p):
    a, d, b, e, h, ts, tp, us, up, th, rear, front = construction(p)
    center = np.array([p.xm, p.ym])
    lengths = np.linalg.norm(h - a), np.linalg.norm(e - d)

    def controls(v):
        l1, l2 = v[:2] * lengths[0]
        l3, l4 = v[2:4] * lengths[1]
        return np.array([a, a + l1 * ts, h - l2 * th, h]), np.array([d, d + l3 * tp, e - l4 * up, e])

    def contact_error(v):
        suction, pressure = controls(v)
        xs, ds, _ = jet(suction, v[4])
        xp, dp, _ = jet(pressure, v[5])
        n = np.array([np.cos(v[6]), np.sin(v[6])])
        return np.r_[xs - center - p.Dmax / 2 * n, xp - center + p.Dmax / 2 * n, ds @ n, dp @ n]

    initial = np.r_[0.4, 0.4, 0.4, 0.4, np.clip(p.xm / h[0], 0.1, 0.9), p.xm / p.bx, 1.35]
    bounds = (np.r_[np.full(4, 0.005), 0.001, 0.001, 0.1], np.r_[np.full(4, 1.5), 0.999, 0.999, 3.04])
    options = dict(bounds=bounds, max_nfev=1000, gtol=1e-12, ftol=1e-12, xtol=1e-12)
    # Endpoint tangents and circle contacts leave a free handle. Select a moderate
    # handle length, then solve the geometric contact equations to numerical precision.
    fit = least_squares(lambda v: np.r_[contact_error(v), 0.0001 * (v[:4] - 0.36)], initial, **options)
    fit = least_squares(contact_error, fit.x, **options)
    np.testing.assert_allclose(contact_error(fit.x), 0, atol=1e-6, rtol=0)
    suction, pressure = controls(fit.x)
    _, v, w = jet(suction, 1.0)
    tail = quartic_tail(h, b, th, us, cross(v, w) / np.linalg.norm(v) ** 3)
    return [Curve(suction), tail, *rear, Curve(pressure[::-1]), *front]


def measure(p, curves):
    a, d, b, e, h, ts, tp, us, up, th, rear, front = construction(p)
    split = next(i for i, c in enumerate(curves) if isinstance(c, Arc))
    back = curves[split + 2 : -2]
    # Verify both sides of each edge and G2 at every internal flank junction.
    max_kerr = 0.0
    for flank in (curves[:split], back):
        for first, second in zip(flank, flank[1:]):
            x, v, w = jet(first.points, 1.0)
            y, v2, w2 = jet(second.points, 0.0)
            np.testing.assert_allclose(x, y, atol=1e-8)
            np.testing.assert_allclose(v / np.linalg.norm(v), v2 / np.linalg.norm(v2), atol=1e-8)
            max_kerr = max(
                max_kerr,
                abs(cross(v, w) / np.linalg.norm(v) ** 3 - cross(v2, w2) / np.linalg.norm(v2) ** 3),
            )
    assert max_kerr < 1e-7
    for curve, t, want in [
        (curves[0], 0, ts),
        (curves[split - 1], 1, us),
        (back[0], 0, -up),
        (back[-1], 1, -tp),
    ]:
        direction = jet(curve.points, t)[1]
        np.testing.assert_allclose(direction / np.linalg.norm(direction), want, atol=1e-8)
    tail = curves[split - 1]
    pos, v, _ = jet(tail.points, 0)
    np.testing.assert_allclose(pos, h, atol=1e-8)
    np.testing.assert_allclose(v / np.linalg.norm(v), th, atol=1e-8)
    # Exact contact of the throat normal with the neighboring circular edge.
    on_neighbor = h + p.a * normal(th)
    np.testing.assert_allclose(
        np.linalg.norm(on_neighbor - rear[0].center - [0, p.t]), p.Dte / 2, atol=1e-9
    )
    center = np.array([p.xm, p.ym])
    poly = Polygon(trace(curves, 1800))
    neighbor = translate(poly, yoff=p.t)
    assert poly.is_valid and not poly.intersects(neighbor) and poly.contains(Point(*center))
    foot1, foot2 = nearest_points(poly, neighbor)
    gap = foot1.distance(foot2)
    assert abs(gap - p.a) < 1e-4 and foot1.distance(Point(h)) < 0.01
    diameter = 2 * maximum_inscribed_circle(poly, tolerance=2e-8).length
    assert abs(diameter - p.Dmax) < 1e-4
    for flank in (curves[:split], back):
        pts = np.vstack([c.trace(np.linspace(0, 1, 1801)) for c in flank])
        assert abs(2 * LineString(pts).distance(Point(center)) - p.Dmax) < 1e-4
    rear_tip = rear[0].center + [p.Dte / 2, 0.0]
    assert abs(np.linalg.norm(rear_tip) - p.b) < 0.00015
    camber = camber_line(curves, poly, [0.0, 0.0], rear_tip)
    gap_angle = (
        np.rad2deg(np.arcsin(gap / p.t))
        * (p.h1 + (p.h2 - p.h1) * (h[0] + on_neighbor[0]) / 2 / p.bx)
        / p.h2
    )
    return dict(
        polygon=poly,
        camber=camber,
        center=center,
        diameter=p.Dmax,
        angle=gap_angle,
        gap_end=np.array([h, on_neighbor]),
        te=rear_tip,
        measured_gap=gap,
        measured_diameter=diameter,
        curvature_residual=max_kerr,
    )
