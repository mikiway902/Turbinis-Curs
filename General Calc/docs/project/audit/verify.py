"""Проверка номинала по выгрузке без импорта расчётных модулей. Пишет только рядом с собой."""

from math import asin, atan2, cos, degrees, exp, hypot, log, pi, radians, sin, sqrt
from pathlib import Path

import ezdxf
import numpy as np
import pandas as pd
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

here = Path(__file__).resolve().parent
root = here.parents[2]


def read(name):
    return pd.read_csv(root / "export/CSV" / (name + ".csv"))


def write(frame, name):
    frame.to_csv(here / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.10g")


# Михальцев и Моляков, цикл, прил. 6. Явная подстановка и численная квадратура.
R, rpm, air = 287.4, 30700, np.inf
omega = pi * rpm / 30


def cp(T, a):
    if T < 750:
        return 4187 * (
            0.0174 / a
            + 0.2407
            + (0.0093 / a + 0.0193) * (0.0025 * T - 0.875)
            + (0.002 - 0.001056 / (a - 0.2)) * (0.000025 * T * T - 0.0275 * T + 6.5625)
        )
    return 4187 * (
        0.0267 / a
        + 0.26
        + (0.0133 / a + 0.032) * (0.001176 * T - 0.88235)
        - (0.00374 + 0.0094 / (a * a + 10)) * (0.0000055556 * T * T - 0.013056 * T + 6.67)
    )


def H(x, y, a):
    return quad(lambda t: cp(t, a), x, y, points=[750])[0]


def S(x, y, a):
    return quad(lambda t: cp(t, a) / t, x, y, points=[750])[0]


def solve(f):
    return brentq(f, 180, 1900)


tk = solve(lambda t: S(288, t, air) * 0.85 - R * log(5))
Lk = H(288, tk, air)
f = brentq(lambda x: (1 + x) * H(288, 1250, 1 / (14.61 * x)) - Lk - 0.98 * 43e6 * x, 0.01, 0.04, xtol=1e-15)
alpha = 1 / (14.61 * f)


def ideal(T, ratio, a=alpha):
    return solve(lambda t: S(T, t, a) - R * log(ratio))


def sound(T):
    return sqrt(R * T * cp(T, alpha) / (cp(T, alpha) - R))


def total(T, v):
    return solve(lambda t: H(T, t, alpha) - v * v / 2)


def critical(T, p):
    t = solve(lambda x: 2 * H(x, T, alpha) - sound(x) ** 2)
    return p * exp(S(T, t, alpha) / R) * sound(t) / (R * t)


checks = []


def check(key, actual, ref, tol):
    err = np.max(np.abs(np.asarray(actual) - np.asarray(ref)))
    checks.append((key, err, tol, err <= tol))


summary = read("nominal_summary").set_index("Параметр").Значение
st = read("stage_calculation").set_index("Параметр")
stations = read("gas_stations")
nodes = read("meridional_nodes")
Gair = summary["G воздуха"]
G = Gair * (1 - 0.0075) * (1 + f)
check("T* ЦБК, К", tk, summary["T* после ЦБК"], 1e-6)
check("Lк, кДж/кг", Lk / 1000, summary["Lк"], 1e-6)
check("Топливо, кг/ч", 3600 * Gair * 0.9925 * f, summary["G топлива"], 1e-6)
check("Расход газа, кг/с", G, summary["G газа ступени 1"], 1e-8)
check("Расход в узлах, кг/с", nodes.p * nodes.ca * nodes.A / (R * nodes["T"]), G, 1e-8)
check("Площадь колец, м²", pi * (nodes.rtip**2 - nodes.rhub**2), nodes.A, 1e-10)
print("ЦБК", tk, Lk, f, alpha, G, H(288, ideal(288, 5, air), air) / Lk)
print(
    "Тепловой КПД, экв. мощность",
    110e3 / (Gair * 0.9925 * f * 43e6),
    110 + summary["Реактивная тяга на стенде"] / 15,
)
print("cp(750−), cp(750+)", cp(749.99999, alpha), cp(750, alpha))
inlet = read("radial_inlet_distribution")
outlet = read("radial_outlet_distribution")
radial = read("radial_sections")
profiles = read("profile_checks")
angles = read("profile_angles")
opt = read("optimal_pitch")
ls = read("loss_sections")
source = pd.read_csv(root / "Виноградов/Параметры профилей.csv")
ranges = []
stage_data = {}
power = 0
T0, p0 = 1250.0, 101300 * 0.98 * 5 * 0.96
for i in [1, 2]:
    s = st[f"Ступень {i}"]
    sa, rk = nodes.iloc[1 + 5 * (i - 1)], nodes.iloc[3 + 5 * (i - 1)]
    p2 = rk.p
    hh = lambda t, T0=T0: H(t, T0, alpha)
    h0 = hh(ideal(T0, p2 / p0))
    hc = hh(ideal(T0, sa.p / p0))
    hl = H(ideal(sa["T"], p2 / sa.p), sa["T"], alpha)
    u1, u2 = [omega * (v.rhub + v.rtip) / 2 for v in (sa, rk)]
    c1 = sqrt(2 * hh(sa["T"]))
    cu = sqrt(c1 * c1 - sa.ca**2)
    w1, w2 = hypot(cu - u1, sa.ca), hypot(u2, rk.ca)
    lu = u1 * cu
    psi = w2 / sqrt(w1 * w1 + 2 * hl + u2 * u2 - u1 * u1)
    rho = 1 - hc / h0
    dm = (u1 + u2) / omega
    l = rk.rtip - rk.rhub
    gap = 1.37 * (1 + 1.6 * rho) * (1 + l / dm) * lu * 0.0005 / l
    disc = 1.07 * dm**2 * ((u1 + u2) / 200) ** 3 * (sa.p / sa["T"] + p2 / rk["T"]) / (2 * R) * 1000 / G
    lt = lu - gap - disc
    power += G * lt
    Tpost = total(rk["T"], sqrt(2 * (gap + disc)))
    Tstar = total(Tpost, rk.ca)
    pstar = p2 * exp(S(Tpost, Tstar, alpha) / R)
    check(
        f"{i} работы и потери, кДж/кг",
        np.array([h0, hc, hl, lu, lt, gap, disc]) / 1000,
        [s[x + ", кДж/кг"] for x in ("H₀", "Hc", "Hl", "Lu", "Lt", "h зазор", "h диск")],
        1e-5,
    )
    check(
        f"{i} скорости, м/с",
        [u1, u2, c1, rk.ca, w1, w2],
        [s[x + ", м/с"] for x in ("u₁", "u₂", "c₁", "c₂", "w₁", "w₂")],
        1e-5,
    )
    check(
        f"{i} коэффициенты",
        [rho, c1 / sqrt(2 * hc), psi, lu / h0, lt / h0, lt / hh(ideal(T0, pstar / p0))],
        [s[x] for x in ("Степень реактивности", "φ", "ψ", "ηu", "ηт", "η*т")],
        1e-7,
    )
    check(f"{i} энергия, Дж/кг", hh(Tstar), lt, 0.001)
    check(f"{i} p* после потерь, Па", pstar, 1000 * stations.iloc[5 + 4 * (i - 1)]["p*, кПа"], 0.001)
    print(
        i,
        "u/c0, l/D, gap/l, предварительное σ",
        u2 / sqrt(2 * h0),
        l * omega / (2 * u2),
        0.0005 / l,
        6.8e-6 * rpm**2 * rk.A,
    )
    a = inlet.query("Ступень==@i")
    b = outlet.query("Ступень==@i")
    for frame in [a, b]:
        check(
            f"{i} G " + ("вход" if frame is a else "выход") + ", кг/с",
            np.trapezoid(2 * pi * frame.r * frame.p * frame.ca / (R * frame["T"]), frame.r),
            G,
            1e-8,
        )
    check(f"{i} средняя работа, Дж/кг", omega * np.trapezoid(a.r * a.cu, a.mass) / G, lu, 0.02)
    check(
        f"{i} закрутка СА, относительная",
        a.c / a.c.iloc[0] * (a.r / a.r.iloc[0]) ** cos(radians(s["α₁, °"])) ** 2,
        1,
        1e-8,
    )
    check(
        f"{i} равновесие СА, относительная",
        np.gradient(a.p, a.r, edge_order=2) * a.r * R * a["T"] / (a.p * a.cu**2),
        1,
        0.0001,
    )
    check(f"{i} осевой выход, м/с", b.cu, 0, 1e-8)
    tmax = max(total(t, w) for frame in [a, b] for t, w in zip(frame["T"], frame.w))
    frac = np.interp(1, a.M_c.to_numpy()[::-1], a.mass.to_numpy()[::-1]) / G if a.M_c.max() > 1 else 0
    react = [1 - hh(ideal(T0, p / p0)) / h0 for p in a.p]
    entropy = [
        S(ti, to, alpha) - R * log(po / pi_)
        for ti, pi_, to, po in zip(
            np.interp(b.mass, a.mass, a["T"]), np.interp(b.mass, a.mass, a.p), b["T"], b.p
        )
    ]
    print(
        i,
        "доля M>1, ρ min/max, Δs РК min/max, Tmax",
        frac,
        min(react),
        max(react),
        min(entropy),
        max(entropy),
        tmax,
    )
    stage_data[i] = (T0, p0, tmax, lu)
    T0 = Tstar
    p0 = p2 * exp(S(Tpost, total(Tpost, 0.9 * rk.ca), alpha) / R) * 0.995
P = (0.99 * power - Lk * Gair) * 0.98
check("Мощность, Вт", P, 110000, 0.01)
print(
    "Мощность, η*т, пол. КПД турбины",
    P,
    power / G / H(ideal(1250, pstar / 476515.2), 1250, alpha),
    S(1250, T0, alpha) / (R * log(pstar / 476515.2)),
)
v = 0.95 * sqrt(2 * H(ideal(T0, 101300 / (0.99 * pstar)), T0, alpha))
check("Сопло, м/с", v, summary["c сопла"], 1e-5)
check("Тяга, Н", G * v, summary["Реактивная тяга на стенде"], 1e-5)
check(
    "Срез, см²",
    G * R * solve(lambda x: H(x, T0, alpha) - v * v / 2) / (101300 * v) * 1e4,
    summary["A сопла"],
    1e-5,
)
check("Болт, МПа", power / omega / (8 * 0.0425 * pi * 9), read("bolt_shear").iloc[0, 5], 1e-5)


# Повторное измерение по полюсам сплайна, без геометрического ядра проекта.
def measure(name, j, pitch):
    stem = ("SA" if name.startswith("СА") else "RK") + name[-1]
    model = ezdxf.readfile(root / f"export/DXF/Основной/Сечения/{stem}_{j}.dxf").modelspace()
    poles = np.array(model.query('SPLINE[layer=="SUCTION"]')[0].control_points)[:, :2]
    A, B, C = poles
    edge = max(model.query('ARC[layer=="EDGES"]'), key=lambda obj: obj.dxf.center.x)
    E = np.array(edge.dxf.center)[:2] + [0, pitch]
    point = lambda t: (1 - t) ** 2 * A + 2 * t * (1 - t) * B + t * t * C
    sol = minimize_scalar(
        lambda t: np.linalg.norm(point(t) - E), bounds=(0, 1), method="bounded", options={"xatol": 1e-14}
    )
    d = point(sol.x) - E
    x = 0.5 * (point(sol.x) + E + d * edge.dxf.radius / sol.fun)[0]
    tangent = lambda t: degrees(atan2(*((1 - t) * (B - A) + t * (C - B))[::-1]))
    return sol.fun - edge.dxf.radius, x, tangent(sol.x) - tangent(1), tangent(0) - 90


loss_rows = []
for k, name in enumerate(["СА1", "РК1", "СА2", "РК2"]):
    i = int(name[-1])
    rotor = name.startswith("РК")
    a = nodes.iloc[5 * (i - 1) + 2 * int(rotor)]
    b = nodes.iloc[5 * (i - 1) + 2 * int(rotor) + 1]
    li, lo = 1000 * (a.rtip - a.rhub), 1000 * (b.rtip - b.rhub)
    sub = radial.query("Ступень==@i")
    rows = []
    for j in range(5):
        n = k * 5 + j
        p = profiles.iloc[n]
        r, Z, ba, chord, tb, d1, s2, gap = p.iloc[2:10].astype(float)
        assert all((df.iloc[n, 0], df.iloc[n, 1]) == (name, j) for df in [profiles, ls, angles, opt, source])
        pitch = 2 * pi * r / Z
        q = angles.iloc[n]
        m1, m2, exit_angle, throat_angle = q.iloc[3:7]
        thickness = q.iloc[-1]
        g1, g2 = source.iloc[n, 8:10]
        geom, x, back, front = measure(name, j, pitch)
        height = li + (lo - li) * x / ba
        throat = degrees(asin(geom / pitch)) * height / lo
        flow = sub.iloc[j]
        front_flow = flow.in_beta if rotor else 90
        out_flow = flow.out_beta if rotor else flow.in_alpha
        M = flow.out_M_w if rotor else flow.in_M_c
        speed = flow.out_w if rotor else flow.in_c
        temp = flow.out_T if rotor else flow.in_T
        press = flow.out_p if rotor else flow.in_p
        mu = 1.716e-5 * (temp / 273.15) ** 1.5 * 383.55 / (temp + 110.4)
        Re = press / (R * temp) * speed * chord * 0.001 / mu
        target = (
            (0.60 if rotor else 0.45)
            * (180 / (180 - front_flow - out_flow) * sin(radians(front_flow)) / sin(radians(out_flow)))
            ** (1 / 3)
            * (1 - thickness / chord)
        )
        tag = f"{name}/{j}"
        check(tag + " горло DXF, мм", geom, gap, 1e-6)
        check(
            tag + " полуугол клина и угол горла, °",
            [front + m1, throat, exit_angle],
            [g1 / 2, throat_angle, out_flow],
            1e-5,
        )
        check(tag + " шаг и оптимум", [pitch / chord, target], [tb, opt.iloc[n, 7]], 1e-7)
        check(tag + " Re", Re, ls.iloc[n, 4], 0.01)

        def compare(metric, value, low, high, ref, kind="ориентир", name=name, j=j):
            delta = value - np.clip(value, low, high)
            ranges.append([name, j, j / 4, metric, value, low, high, delta, kind, ref])

        compare("δ входа, °", m1 - front_flow, -10, 5, "В20")
        compare("γ1, °", g1, 10, 45, "Т82")
        compare("γ2, °", g2, 2, 5, "Т82")
        compare("γ2, °", g2, 4, 8, "В17")
        compare("Затылочный угол, °", back, 5, 10, "В17")
        compare("Затылочный угол, максимум °", back, 0, 15, "В17")
        compare("r1/ba", d1 / (2 * ba), 0.03, 0.06 if rotor and not j else 0.04, "Т81")
        compare("r1/cmax", d1 / (2 * thickness), 0.2, 0.3, "В12")
        compare("r1, мм", d1 / 2, 1, 3, "В12", "масштабный ориентир")
        compare("r2, мм", s2 / 2, 0.08, 0.3, "В12")
        if j in (0, 4):
            compare(
                "r2/cmax", s2 / (2 * thickness), 0.05 if j == 0 else 0.08, 0.08 if j == 0 else 0.15, "В12"
            )
        compare("s2, мм", s2, 0.5, 1.6, "Т81")
        te = 0.07 if rotor else 0.055
        compare("s2/a", s2 / gap, te, te, "Т81", "точка")
        cm = 0.11 if rotor else 0.13
        compare("cmax/b", thickness / chord, cm, cm, "Т83", "точка")
        if not rotor:
            compare("cmax/b", thickness / chord, 0.1, 0.1, "В13", "точка")
            compare("ba СА/РК", ba / profiles.iloc[n + 5, 4], 1.2, 1.4, "В20")
        elif j in (0, 2, 4):
            compare("cmax/b", thickness / chord, *{0: (0.2, 0.3), 2: (0.1, 0.15), 4: (0.04, 0.05)}[j], "В13")
            if j == 4:
                compare("cmax периферии, мм", thickness, 2, np.inf, "В13", "нижний край 2–3")
        compare("t/b", tb, 0.55 if j == 0 else 0.70, 0.85, "Т83–84", "с послаблением в корне")
        compare("t/b к оптимуму", tb, target, target, "Т83", "точка")
        compare("t/b для (7)", tb, 0.5, 1, "II9", "область формулы")
        compare("Re", Re, 5e5, np.inf, "II6", "область рис. 1")
        compare("M", M, 0, 1, "II10", "граница звука")
        compare("Горло − поток, °", throat - out_flow, -2, 2, "проект", "допуск")
        compare("Местное расширение", p.iloc[12], 1, 1.02, "проект", "допуск")
        compare("l вых/b", lo / chord, 3, np.inf, "II12", "начало области 3–4")
        length = ls.iloc[n, 7]
        fr = 0.074 * Re ** (-0.2) * length / geom
        span = pitch * sin(radians(out_flow))
        edge = 0.2 * s2 / (span if rotor else geom)
        code = (fr + edge) * (1 + 2 * span / lo)
        corrected = fr * (1 + 2 * span / lo) + edge
        check(tag + " ζ проекта", code, ls.iloc[n, 13], 1e-7)
        rows.append([r, geom, height, speed**2, fr, edge, code, corrected, back, m1 - front_flow])
    r, gap, h, w, fr, edge, code, corr, backs, deltas = np.array(rows).T
    avg = lambda x, w=w: np.trapezoid(x * w) / np.trapezoid(w)
    given = read("losses").iloc[k, 5]
    check(name + " потери", sqrt(1 - avg(code)), read("losses").iloc[k, 6], 1e-7)
    loss_rows.append(
        [name, given, 1 - given**2, avg(code), avg(corr), sqrt(1 - avg(code)), sqrt(1 - avg(corr))]
    )
    print(name, "δ, затылок", deltas.round(3), backs.round(3))
    print(
        name,
        "скорость с квадратом идеальной скорости как весом",
        sqrt(1 - np.trapezoid(corr * w / (1 - corr)) / np.trapezoid(w / (1 - corr))),
    )
    if rotor:
        # Оценка по сохранению ротальпии, без потерь, на цилиндре выхода.
        flux = []
        for row in sub.itertuples():
            energy = row.in_w**2 + omega**2 * (row.out_r**2 - row.in_r**2)
            Tr = total(row.in_T, sqrt(energy))
            pr = row.in_p * exp(S(row.in_T, Tr, alpha) / R)
            flux.append(critical(Tr, pr))
        limit = Z * np.trapezoid(gap * h / lo * np.array(flux), r) * 1e-6
        print(name, "Gкр, μтреб", limit, G / limit)
    else:
        T, p = stage_data[i][:2]
        flux = critical(T, p)
        # Приближённая площадь по пяти полосам с локальной поправкой высоты.
        area = Z * np.trapezoid(gap * h / lo, r) * 1e-6
        outer = Z * np.trapezoid(gap, r) * 1e-6
        print(
            name,
            "Aгорл, без поправки, Gкр, μтреб, Gкр·φ",
            area,
            outer,
            flux * area,
            G / (area * flux),
            given * area * flux,
        )
bounds = pd.DataFrame(
    ranges,
    columns=[
        "Венец",
        "Сечение",
        "Доля G",
        "Показатель",
        "Значение",
        "Низ",
        "Верх",
        "Отклонение",
        "Критерий",
        "Источник",
    ],
)
write(bounds, "intervals")
losses = pd.DataFrame(
    loss_rows,
    columns=[
        "Венец",
        "Коэф. ступени",
        "ζ требуется",
        "ζ код",
        "ζ по трению в концевых",
        "Коэф. код",
        "Коэф. пересчёт",
    ],
)
write(losses, "losses")
print(losses.to_string(index=False))
flags = read("book_ranges")
print(flags[~flags.in_range].groupby(["metric", "row"]).size().unstack(fill_value=0))
print(
    bounds[bounds.Отклонение.abs() > 1e-8]
    .groupby(["Источник", "Показатель", "Венец"])
    .size()
    .unstack(fill_value=0)
)

# Длительная прочность по исходным точкам, без считывания готовой кривой.
data = read("material_rupture_data")


def strength(T, C=20):
    values = sorted(zip(data.T_K * (C + np.log10(data.life_h)), data.sigma_MPa))
    pts = []
    for p, sigma in values:
        if not pts or sigma < pts[-1][1]:
            pts.append((p, sigma))
    x, y = np.array(pts).T
    return np.exp(np.interp(np.asarray(T) * (C + np.log10(life_hours)), x, np.log(y), left=np.nan, right=np.nan))


def disk_ode(shape, Tc, Tr, load):
    """Решение по перемещению и радиальному усилию при непрерывной толщине."""
    radii = shape.r_mm.to_numpy() / 1000
    widths = shape.width_mm.to_numpy() / 1000
    Rm = radii[-1]

    def field(r):
        c = Tc + (Tr - Tc) * (r / Rm) ** 2 - 273.15
        E = (270760 - 138.71 * c) * 1e6
        nu = 0.313 + 0.000003 * c + 0.00000003 * c * c
        strain = 1e-6 * (11.833 * (c - 20) - 0.0003 * (c * c - 400) + 7e-6 * (c**3 - 8000) / 3)
        return E, nu, strain, np.interp(r, radii, widths)

    def ode(r, state):
        v, F = state
        E, nu, th, b = field(r)
        sr = F / (r * b)
        st = E * (v / r - th) + nu * sr
        return [(sr - nu * st) / E + th, b * (st - 8400 * omega**2 * r * r)]

    def shoot(sc):
        E, nu, th, b = field(0)
        r = 1e-7
        state = [r * (sc * (1 - nu) / E + th), r * b * sc]
        for end in radii[1:]:
            sol = solve_ivp(ode, [r, end], state, method="DOP853", rtol=1e-10, atol=[1e-14, 1e-7])
            assert sol.success
            state = sol.y[:, -1]
            r = end
        E, nu, th, b = field(r)
        sr = state[1] / (r * b)
        return sr, E * (state[0] / r - th) + nu * sr

    sc = brentq(lambda z: shoot(z)[0] - load * 1e6, -2e9, 2e9, xtol=1e-3)
    return sc / 1e6, shoot(sc)[1] / 1e6


blades = read("blisk_blades")
disks = read("disk_stresses")
life_hours, = blades.life_hours.unique()
if not (life_hours > 0 and disks.life_hours.eq(life_hours).all()):
    raise ValueError("Разные базы ресурса пера и диска")
shapes = read("disk_geometry")
loads = read("rotor_strength_span")
for i, Z, Tc in [(1, 61, 750), (2, 59, 700)]:
    tag = f"РК{i} "
    B = blades.query("rotor==@i")
    D = disks.query("rotor==@i")
    U = loads.query("РК==@i")
    T, p, tmax, lu = stage_data[i]
    check(tag + "T*отн, К", tmax, B.T_bound_K, 1e-5)
    check(tag + "момент, Н·м", Z * np.trapezoid(U.r * U.qy, U.r), G * lu / omega, 0.001)
    # Независимый интеграл моментов по 101 точке, без производной расхода.
    a = inlet.query("Ступень==@i")
    b = outlet.query("Ступень==@i")
    r = b.r.to_numpy()
    arm = r - r[0]
    mapped = lambda key, a=a, b=b: np.interp(b.mass, a.mass, a[key])
    Mx = -np.trapezoid(arm * mapped("cu") * mapped("r") / r, b.mass) / Z
    My = (
        np.trapezoid(2 * pi * r * (mapped("p") - b.p) * arm, r)
        - np.trapezoid(arm * (b.ca - mapped("ca")), b.mass)
    ) / Z
    check(tag + "газовые моменты, Н·м", [Mx, My], [B.Mx_gas_Nm.iloc[0], B.My_gas_Nm.iloc[0]], 0.0001)
    check(tag + "доли площади", B.F_mm2 / B.F_mm2.iloc[0], 1 - np.arange(5) / 8, 1e-8)
    A = PchipInterpolator(B.r_m, B.F_mm2 * 1e-6)

    def F(r, area_law=A, grid=B.r_m):
        return 8400 * omega**2 * quad(lambda t: t * area_law(t), r, grid.max(), points=grid)[0]

    check(tag + "сила пера, Н", [F(r) for r in B.r_m], B.N_N, 0.01)
    # От пространственных контуров к центру и тензору инерции по интегралам полигонов.
    for j, row in enumerate(B.itertuples()):
        x, y, z = np.loadtxt(root / f"export/TXT/blisk_sections/RK{i}/{j}.txt").T
        y = np.hypot(y, z) * np.arctan2(y, z)
        X, Y = np.roll(x, -1), np.roll(y, -1)
        w = x * Y - y * X
        area = w.sum() / 2
        mx, my = [(w * q).sum() / (6 * area) for q in (x + X, y + Y)]
        check(tag + str(j) + " площадь XYZ, мм²", abs(area), row.F_mm2, 0.0001)
        check(tag + str(j) + " центровка, мм", [mx, my], [row.x_c_mm, 0], 0.0001)
        Jxx = (w * (x * x + x * X + X * X)).sum() / 12 - area * mx**2
        Jyy = (w * (y * y + y * Y + Y * Y)).sum() / 12 - area * my**2
        Jxy = (w * ((x + X) * (y + Y) + x * y + X * Y)).sum() / 24 - area * mx * my
        grad = np.linalg.solve(
            np.sign(area) * np.array([[Jxx, Jxy], [Jxy, Jyy]]),
            1000 * np.array([-row.My_gas_Nm, row.Mx_gas_Nm]),
        )
        sigma = F(row.r_m) / abs(area) + grad[0] * (x - mx) + grad[1] * (y - my)
        check(
            tag + str(j) + " σ пера, МПа",
            [sigma.min(), sigma.max()],
            [row.sigma_min_MPa, row.sigma_normal_max_MPa],
            0.002,
        )
    load = Z * F(B.r_m.min()) / (2 * pi * B.r_m.min() * 1000 * D.h_mm.iloc[-1])
    center, rim = disk_ode(shapes.query("rotor==@i"), Tc, tmax, load)
    print(tag, "независимое решение центра и обода", center, rim)
    check(tag + "нагрузка обода, МПа", load, D.sr.iloc[-1], 1e-4)
    check(tag + "центр диска, МПа", center, D.sr.iloc[0], 0.1)
    check(tag + "непрерывный диск, МПа", [center, rim], [D.sr.iloc[0], D.st.iloc[-1]], 0.1)
    check(
        tag + "эквивалент по Мору, МПа",
        np.maximum.reduce([D.st, D.sr, 0 * D.st]) - np.minimum.reduce([D.st, D.sr, 0 * D.st]),
        D.Mohr,
        1e-6,
    )
    holes = D[D.r_mm.isin([39.5, 42.5, 45.5])]
    check(tag + "отверстия, МПа", (3 - 6 / (2 * pi * 42.5 / 8)) * holes.st - holes.sr, holes.st_hole, 1e-6)
    allow = strength(D.T_K)
    known = np.isfinite(allow)
    check(tag + "границы данных", known.astype(int), D.allow_MPa.notna().astype(int), 0)
    check(tag + "предел, МПа", allow[known], D.allow_MPa[known], 1e-4)
    check(tag + "запас диска", allow[known] / D.peak_MPa[known], D.margin[known], 1e-5)
    check(tag + "запас пера", strength(tmax) / B.sigma_normal_max_MPa.max(), B.margin.min(), 1e-6)
    print(
        tag,
        "диск, известные точки и провал, начало диапазона, первое <1.2",
        known.sum(),
        (D.margin < 1.2).sum(),
        D.r_mm[known].min(),
        D.r_mm[D.margin < 1.2].min(),
    )
    print(
        tag,
        "запас пера при C=15,20,25",
        [strength(tmax, c) / B.sigma_normal_max_MPa.max() for c in (15, 20, 25)],
    )
    s = st[f"Ступень {i}"]
    ps = losses.iloc[2 * i - 1, -1]
    candidate = s["w₂, м/с"] * ps / s["ψ"]
    print(
        tag,
        "подстановка ψ, w2, c2u, c2a при осевом выходе",
        candidate,
        sqrt(candidate**2 - s["c₂, м/с"] ** 2) - s["u₂, м/с"],
        sqrt(candidate**2 - s["u₂, м/с"] ** 2),
    )
results = pd.DataFrame(
    checks, columns=["Проверка", "Макс. абсолютная невязка", "Допуск повторного счёта", "Пройдено"]
)
write(results, "residuals")
print("Проверено", len(results))
print(results[~results.Пройдено].to_string(index=False))
# Отдельные строки с превышениями остаются в CSV и в выводе.
if not results.Пройдено.all():
    print("Есть превышения допусков. См. residuals.csv и раздел о сходимости.")
