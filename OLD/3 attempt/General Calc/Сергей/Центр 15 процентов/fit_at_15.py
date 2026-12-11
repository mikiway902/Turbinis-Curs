"""Constrained Wang root section with piecewise cubic flanks and the existing quartic tail."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "Подбор толщины"
sys.path.insert(0, str(PREVIOUS))
import numpy as np, pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from scipy.optimize import minimize, linprog
from pick_thickness import Curve, construction, reverse_turn, flanks_by_side, original_sections
from drawing import export_sections
from geometry import jet, trace, measure
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon, Point
from shapely.affinity import translate


def fit(p, tail, ratio, phi):
    """For a trial contact angle, solve the two surfaces jointly. All lengths are in mm.

    Each axial cubic spline represents y(x); its control ordinates enter the
    constraints linearly. Smoothness is the integral of y''² + (0.85 mm)² y'''²
    on the portions of the flanks that can change.
    """
    station = 0.15
    taper = 0.035
    a, d, b, e, h, ts, tp, us, up, th, rear, front = construction(p)
    xm = station * p.bx
    D = p.b * ratio
    R = D / 2
    phi = np.radians(phi)
    xs = xm - R * np.sin(phi)
    xp = xm + R * np.sin(phi)
    # Extra spans near the early disk allow both surfaces to meet it smoothly.
    ks = np.array([a[0], (a[0] + xs) / 2, xs, 3.8, 5.3, 7.3, 9.3, 11.3, h[0]])
    kp = np.array([d[0], (d[0] + xp) / 2, xp, 4.4, 6.1, 8.2, 10.3, 12.4, 14.4, e[0]])
    knots = [ks, kp]
    sizes = [len(k) + 2 for k in knots]
    n = sum(sizes)
    spl = []
    for i, k in enumerate(knots):
        tt = np.r_[np.repeat(k[0], 3), k, np.repeat(k[-1], 3)]
        spl.append(BSpline(tt, np.eye(n)[sum(sizes[:i]) : sum(sizes[: i + 1])], 3, extrapolate=False))
    s, k = spl
    eq = []
    ev = []
    A = []
    B = []
    loss = []
    goal = []

    def equal(w, val):
        eq.append(w)
        ev.append(val)

    def upper(w, val):
        A.extend(np.atleast_2d(w))
        B.extend(np.broadcast_to(val, (np.atleast_2d(w).shape[0],)))

    def smooth(w, val=0):
        loss.extend(np.atleast_2d(w))
        goal.extend(np.broadcast_to(val, (np.atleast_2d(w).shape[0],)))

    for fn, Q, V in [(s, a, ts), (s, h, th), (k, d, tp), (k, e, up)]:
        equal(fn(Q[0]), Q[1])
        equal(fn(Q[0], 1), V[1] / V[0])
    _, v, acc = jet(tail.points, 0.0)
    equal(s(h[0], 2), (acc[1] * v[0] - v[1] * acc[0]) / v[0] ** 3)
    equal(s(xs) - k(xp), D * np.cos(phi))
    equal(s(xs, 1), np.tan(phi))
    equal(k(xp, 1), np.tan(phi))
    for fn, breaks in zip(spl, knots):
        # y'' is linear on every cubic segment. Endpoint bounds cover every point.
        upper(fn(breaks, 2), -1e-5)
        for l, u in zip(breaks, breaks[1:]):
            x = np.linspace(l, u, 16, endpoint=False) + (u - l) / 32
            smooth(fn(x, 2) * np.sqrt((u - l) / 16))
            smooth(0.85 * fn(x, 3) * np.sqrt((u - l) / 16))
    # Throat offset around the adjacent circular trailing edge.
    c = rear[0].center + [0, p.t]
    rad = p.a + rear[0].radius
    xx = np.linspace(c[0] - rad, h[0], 100)
    upper(s(xx), c[1] - np.sqrt(np.maximum(0, rad**2 - (xx - c[0]) ** 2)))
    # Orient test chords of the inscribed disk approximately normal to the passage.
    # The maximum diameter is independently verified on the completed contour.
    txy = tail.trace(np.linspace(0, 1, 1601))
    xx = np.unique(np.r_[np.linspace(0.35, p.bx - 0.35, 370), xm])
    local_phi = np.interp(xx, [0, xm + 0.5, 6.0, 10.0, 13.0, p.bx], [phi, phi, 0.32, -0.05, -0.65, -1.0])
    off = np.clip((xx - xm) / (p.bx - xm), 0, 1)
    upper_D = D * (1 - taper * off**2 / (0.03 + off**2))  # downstream taper; zero derivative at the disk
    half = upper_D / 2 * np.sin(local_phi)
    x1, x2 = xx - half, xx + half
    mask = (x1 >= ks[0]) & (x1 <= b[0]) & (x2 >= kp[0]) & (x2 <= kp[-1])
    x1, x2 = x1[mask], x2[mask]
    vec = -k(x2)
    lim = (upper_D * np.cos(local_phi))[mask]
    fore = x1 <= h[0]
    vec[fore] += s(x1[fore])
    lim[~fore] -= np.interp(x1[~fore], txy[:, 0], txy[:, 1])
    upper(vec, lim)
    # For successive stations after the maximum, constrain the front and back slopes
    # at approximately opposed contacts. The final medial-line check uses exact distances.
    xx = np.linspace(xm + 0.015, h[0] + 0.49, 170)
    ang = np.interp(xx, [xm, xm + 0.5, 6.0, 10.0, 13.0, p.bx], [phi, phi, 0.32, -0.05, -0.65, -1.0])
    step = (xx - xm) / (p.bx - xm)
    width = D * (1 - 0.65 * step**1.5)
    x1, x2 = xx - width * 0.5 * np.sin(ang), xx + width * 0.5 * np.sin(ang)
    fit_domain = (x1 <= b[0]) & (x2 <= e[0])
    x1, x2 = x1[fit_domain], x2[fit_domain]
    step = step[fit_domain]
    vec = -k(x2, 1)
    top = -0.009 * np.minimum(step * 8, 1)
    fore = x1 <= h[0]
    vec[fore] += s(x1[fore], 1)
    dc = Curve((len(tail.points) - 1) * np.diff(tail.points, axis=0)).trace(np.linspace(0, 1, 1601))
    top[~fore] -= np.interp(x1[~fore], txy[:, 0], dc[:, 1] / dc[:, 0])
    upper(vec, top)
    # Both sides must remain separate all the way to their trailing-edge contacts.
    xx = np.linspace(d[0], e[0], 190)
    vec = k(xx)
    lim = np.full(len(xx), -0.28)
    fore = xx <= h[0]
    vec[fore] -= s(xx[fore])
    lim[~fore] += np.interp(xx[~fore], txy[:, 0], txy[:, 1])
    upper(vec, lim)
    eq, ev, A, B, L, g = map(np.asarray, (eq, ev, A, B, loss, goal))
    base = np.linalg.lstsq(eq, ev, rcond=None)[0]
    N = null_space(eq)
    M = A @ N
    z = B - A @ base
    active = np.linalg.norm(M, axis=1) > 1.0e-10
    if np.min(z[~active], initial=0) < -1e-8:
        return None
    M, z = M[active], z[active]
    feas = linprog(np.zeros(N.shape[1]), A_ub=M, b_ub=z + 1e-10, bounds=(None, None), method="highs")
    if not feas.success:
        return None
    H = L @ N
    v0 = L @ base - g
    opt = minimize(
        lambda v: sum((H @ v + v0) ** 2),
        feas.x,
        jac=lambda v: 2 * H.T @ (H @ v + v0),
        constraints=[dict(type="ineq", fun=lambda v: z + 1e-10 - M @ v, jac=lambda v: -M)],
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 160},
    )
    if not opt.success or np.max(M @ opt.x - z) > 1e-7:
        return None
    coeff = base + N @ opt.x
    np.testing.assert_allclose(eq @ coeff, ev, rtol=0, atol=2e-8)
    sides = []
    for fn, breaks in zip(spl, knots):
        flank = []
        for l, u in zip(breaks, breaks[1:]):
            ends = fn([l, u]) @ coeff
            sl = fn([l, u], 1) @ coeff * (u - l) / 3
            flank.append(
                Curve(np.c_[np.linspace(l, u, 4), [ends[0], ends[0] + sl[0], ends[1] - sl[1], ends[1]]])
            )
        sides.append(flank)
    curves = sides[0] + [tail] + rear + [c.reverse() for c in sides[1][::-1]] + front
    param = p.copy()
    param.xm = xm
    param.ym = 0.5 * ((s(xs) + k(xp)) @ coeff)
    param.Dmax = D
    return opt.fun, param, curves


def thickness_curve(m, p):
    points = np.vstack([m["camber"], [p.xm, p.ym]])
    points = points[np.argsort(points[:, 0])]
    diameter = np.array([2 * m["polygon"].exterior.distance(Point(q)) for q in points])
    return np.column_stack([points[:, 0] / p.bx, diameter])


def compare(previous, selected, lines):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.25), gridspec_kw={"width_ratios": [1, 1, 1.9]})
    fig.subplots_adjust(left=0.035, right=0.975, bottom=0.18, top=0.75, wspace=0.31)
    fig.suptitle("Втулка РК Сергея", fontsize=20, x=0.05, y=0.97, ha="left")
    fig.text(
        0.05, 0.86, "Сечения в одном масштабе. Ось потока направлена вниз.", color="#435563", fontsize=10
    )
    colors = ["#70828d", "#17536d"]
    for i, (p, curves, m) in enumerate((previous, selected)):
        ax = axes[i]
        xy = np.array(m["polygon"].exterior.coords)
        ax.fill(-xy[:, 1], -xy[:, 0], facecolor=("#f0f3f5", "#e7f2f4")[i], edgecolor=colors[i], lw=2)
        camber = m["camber"]
        ax.plot(-camber[:, 1], -camber[:, 0], c="#947f84", ls="--", lw=0.8)
        ax.add_patch(Circle((-p.ym, -p.xm), p.Dmax / 2, fill=False, edgecolor="#b16722", lw=1.5))
        ax.plot(-p.ym, -p.xm, "+", ms=6, c="#b16722")
        ax.set(aspect="equal", xlim=(-5.8, 4.7), ylim=(-17.4, 1.2))
        ax.set_title(f"Центр на {100*p.xm/p.bx:.0f}% осевой хорды", fontsize=12)
        ax.text(
            0.5,
            -0.05,
            f"Ø {p.Dmax:.3f} мм  ·  {100*p.Dmax/p.b:.1f}% хорды".replace(".", ","),
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
        )
        ax.axis("off")
    ax = axes[2]
    base_p, _, base_m = previous
    old = thickness_curve(base_m, base_p)
    ax.plot(100 * old[:, 0], old[:, 1], ls="--", c=colors[0], lw=1.5, label="Прежний центр 53%")
    for pct, line in sorted(lines.items()):
        is_selected = abs(pct - 100 * selected[0].Dmax / selected[0].b) < 1e-8
        ax.plot(
            100 * line[:, 0],
            line[:, 1],
            lw=2.5 if is_selected else 1.15,
            c=colors[1] if is_selected else ("#ad7331" if pct < 8.5 else "#828751"),
            label=f"Центр 15%, толщина {pct:g}%".replace(".", ","),
        )
    pp = selected[0]
    ax.plot(100 * pp.xm / pp.bx, pp.Dmax, "o", color=colors[1], ms=4)
    ax.set(
        title="Толщина вдоль профиля",
        xlabel="Расстояние от входа, % осевой хорды",
        ylabel="Диаметр вписанной окружности, мм",
        ylim=(0, 2.7),
        xlim=(0, 100),
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.yaxis.grid(alpha=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aab4ba")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        frameon=True,
        fontsize=8,
        ncol=2,
        facecolor="white",
        framealpha=0.9,
        edgecolor="none",
    )
    fig.savefig(HERE / "Сравнение втулки РК.png", dpi=180, facecolor="white")
    plt.close(fig)


def run(selected_percent=8.5):
    rows = pd.read_csv(PREVIOUS / "Параметры варианта.csv")
    old = original_sections(PREVIOUS)
    root_key = ("РК", "Втулка")
    row = rows.index[(rows.венец == root_key[0]) & (rows.сечение == root_key[1])].item()
    p = rows.loc[row].copy()
    baseline = old[root_key]
    tail = flanks_by_side(baseline)[0][-1]
    result = []
    best_by_pct = {}
    for pct in sorted(
        {7.5, 8.0, 8.25, 8.5, 8.75, 9.0, 9.25, 9.5, 9.75, 10.0, 11.0, 12.0, 15.0, float(selected_percent)}
    ):
        best = None
        for angle in np.arange(2.0, 31.1, 0.5):
            item = fit(p, tail, pct / 100, angle)
            if item is not None and (best is None or item[0] < best[0]):
                best = (*item, angle)
        rec = dict(толщина_проц=pct, диаметр_задан_мм=p.b * pct / 100)
        if best is None:
            result.append(dict(**rec, статус="Решение в переборе не найдено"))
            continue
        score, par, curves, angle = best
        poly = Polygon(trace(curves, 400))
        assert poly.is_valid
        mic = maximum_inscribed_circle(poly, tolerance=2.0e-7)
        reversion = [reverse_turn(side) for side in flanks_by_side(curves)]
        gap = poly.distance(translate(poly, yoff=p.t))
        np.testing.assert_allclose([2 * mic.length, gap], [par.Dmax, p.a], rtol=0, atol=0.0001)
        np.testing.assert_allclose(mic.coords[0], [par.xm, par.ym], rtol=0, atol=0.003)
        assert max(reversion) < 1.0e-6
        result.append(
            dict(
                **rec,
                статус="Проверен",
                центр_x_мм=par.xm,
                центр_y_мм=par.ym,
                угол_касания_град=angle,
                мера_изгиба=score,
                площадь_мм2=poly.area,
                горло_мм=gap,
                диаметр_измерен_мм=2 * mic.length,
                обратный_поворот_град=max(reversion),
            )
        )
        best_by_pct[pct] = (par, curves)
    stats = pd.DataFrame(result)
    stats.to_csv(HERE / "Подбор диаметра.csv", index=False, encoding="utf-8-sig")
    if selected_percent not in best_by_pct:
        raise ValueError(f"Для {selected_percent}% решение в выбранном переборе не найдено.")
    selected, curves = best_by_pct[selected_percent]
    previous = (p, baseline, measure(p, baseline))
    section_data = []
    lines = {}
    for pct in sorted({8.0, 9.0, float(selected_percent)}):
        par, trial = best_by_pct[pct]
        m = measure(par, trial)
        line = thickness_curve(m, par)
        lines[pct] = line
        after = line[line[:, 0] >= 0.15, 1]
        assert max(after - np.minimum.accumulate(after)) < 0.0005
        if pct == selected_percent:
            selected_measures = m
    rows.loc[row, ["xm", "ym", "Dmax"]] = selected[["xm", "ym", "Dmax"]]
    for i, params in rows.iterrows():
        if i == row:
            section_data.append((curves, selected_measures))
        else:
            c = old[(params.венец, params.сечение)]
            section_data.append((c, measure(params, c)))
    check = export_sections(rows, section_data, HERE, fitted=True)
    compare(previous, (selected, curves, selected_measures), lines)
    rows.to_csv(HERE / "Параметры варианта.csv", index=False, encoding="utf-8-sig")
    return stats, check
