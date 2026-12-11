from math import comb, factorial
import numpy as np
from geometry import construction, Curve
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize


def root_section(p):
    """Axial cubics with continuous slope and curvature. The last suction span is quartic."""
    a, d, b, e, h, ts, tp, us, up, th, rear, front = construction(p)
    xm, ym, R = p.xm, p.ym, p.Dmax / 2
    # The two opposite contact radii are normal to this common tangent.
    # Its inclination and the auxiliary knots are fit choices for Sergey's root.
    phi = np.deg2rad(15.0)
    xs = xm - R * np.sin(phi)
    xp = xm + R * np.sin(phi)
    delta = xp - xs
    edges = (
        [a[0], (a[0] + xs) / 2, xs, 6.1, 8.8, 11.0, h[0], b[0]],
        [d[0], (d[0] + xp) / 2, xp, 6.1, 8.8, 11.0, 13.0, e[0]],
    )
    segments = [[], []]
    n = 0
    for side, knots in enumerate(edges):
        for x, y in zip(knots, knots[1:]):
            deg = 4 if side == 0 and x == h[0] else 3
            segments[side].append((x, y, deg, n))
            n += deg + 1

    def basis(seg, x, k=0):
        lo, hi, deg, idx = seg
        t = (x - lo) / (hi - lo)
        b = np.array([comb(deg - k, i) * t**i * (1 - t) ** (deg - k - i) for i in range(deg - k + 1)])
        for _ in range(k):
            b = np.convolve(b, [-1.0, 1.0])
        v = np.zeros(n)
        v[idx : idx + deg + 1] = b * factorial(deg) / factorial(deg - k) / (hi - lo) ** k
        return v

    def f(side, x, k=0):
        i = np.clip(np.searchsorted(edges[side], x, side="right") - 1, 0, len(segments[side]) - 1)
        return basis(segments[side][i], x, k)

    eq = []
    ev = []
    ineq = []
    iv = []
    smooth = []

    def equal(coef, val):
        eq.append(coef)
        ev.append(val)

    def upper(coef, val):
        ineq.append(coef)
        iv.append(val)

    for side, S in enumerate(segments):
        for L, U in zip(S, S[1:]):
            for k in range(3):
                equal(basis(L, L[1], k) - basis(U, U[0], k), 0.0)
        points = [(a, ts), (h, th), (b, us)] if side == 0 else [(d, tp), (e, up)]
        for pt, tan in points:
            equal(f(side, pt[0]), pt[1])
            equal(f(side, pt[0], 1), tan[1] / tan[0])
        xc = (xs, xp)[side]
        equal(f(side, xc), ym + (1 if side == 0 else -1) * R * np.cos(phi))
        equal(f(side, xc, 1), np.tan(phi))
        for seg in S:
            lo, hi, deg, idx = seg
            for x in np.linspace(lo, hi, 16):
                smooth.append(basis(seg, x, 2) * np.sqrt((hi - lo) / 16))
                smooth.append(basis(seg, x, 3) * 0.65 * np.sqrt((hi - lo) / 16))
                cap = 0.8
                upper(basis(seg, x, 2), cap)
                if side == 0:
                    peak = 8.0
                    upper(basis(seg, x, 1) * (-1 if x < peak else 1), 0)
                    if x >= xs:
                        upper(basis(seg, x, 2), 0)
                if side == 1:
                    if x > 7:
                        upper(basis(seg, x, 2), 0)
                    upper(basis(seg, x, 1) * (-1 if x < 9 else 1), 0)
    # Constrain thickness around the disk and the width of axial slices.
    for x in np.linspace(xm - R, xm + R, 100):
        dy = np.sqrt(max(0, R**2 - (x - xm) ** 2))
        upper(-f(0, x), -ym - dy)
        upper(f(1, x), ym - dy)
    for x in np.linspace(max(a[0], d[0] - delta), min(b[0], e[0] - delta), 160):
        thickness = f(0, x) - f(1, x + delta)
        upper(thickness, p.Dmax * np.cos(phi) - min(0.001 * (x - xs) ** 2, 0.05))
        upper(-thickness, -0.22)
    # Keep the suction surface below the offset of the adjacent trailing-edge circle.
    c = rear[0].center + [0, p.t]
    rad = p.a + rear[0].radius
    for x in np.linspace(c[0] - rad, b[0], 160):
        upper(f(0, x), c[1] - np.sqrt(max(0, rad**2 - (x - c[0]) ** 2)))
    eq, ev, A, B, L = map(np.asarray, (eq, ev, ineq, iv, smooth))
    base = np.linalg.lstsq(eq, ev, rcond=None)[0]
    N = null_space(eq)
    M = A @ N
    z = B - A @ base
    active = np.linalg.norm(M, axis=1) > 1.0e-9
    assert np.all(z[~active] >= -1.0e-8)
    M, z = M[active], z[active]
    feas = linprog(np.zeros(N.shape[1]), A_ub=M, b_ub=z + 1.0e-10, bounds=(None, None), method="highs")
    if not feas.success:
        raise RuntimeError(feas.message)
    H = L @ N
    g = L @ base
    sol = minimize(
        lambda v: sum((H @ v + g) ** 2),
        feas.x,
        jac=lambda v: 2 * H.T @ (H @ v + g),
        constraints=[dict(type="ineq", fun=lambda v: z + 1.0e-10 - M @ v, jac=lambda v: -M)],
        method="SLSQP",
        options={"ftol": 1.0e-12, "maxiter": 500},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    var = base + N @ sol.x
    assert np.max(A @ var - B) < 1.0e-7 and np.max(np.abs(eq @ var - ev)) < 1.0e-8
    sides = [
        [
            Curve(np.column_stack((np.linspace(lo, hi, deg + 1), var[idx : idx + deg + 1])))
            for lo, hi, deg, idx in S
        ]
        for S in segments
    ]
    return sides[0] + rear + [c.reverse() for c in sides[1][::-1]] + front
