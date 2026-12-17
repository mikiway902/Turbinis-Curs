"""Вариант ALPHA11. Запуск из General Calc командой python -m docs.project.check_alpha11."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import root

from modules.book import (
    DISK,
    PROFILE_INPUT,
    build_profiles,
    cycle,
    profile_report,
    rotor_sections,
    strength,
)
from modules.dxf.construction import export_dxf
from modules.dxf.coordinates import export_meridional_polylines
from modules.efficiency import metrics
from modules.geometry.curves import CircularArc, CompositeCurve
from modules.geometry.vinogradov import fit_section, signed_integral
from modules.selection import (
    channel_at_widths,
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.cycle import channel_station_balances, cycle_at_flow, fixed_channel
from modules.thermo.gas import (
    balances,
    h,
    inv_h,
    nozzle,
    pressure_isentropic,
    radial_stage,
)

EXPORT = Path(__file__).resolve().parents[2] / "export"
COUNTS = {"СА1": 22, "РК1": 27, "СА2": 29, "РК2": 31}
# bа и b в мм, поправка входа и оба клина в градусах, r1 и необязательный r2 в мм.
# Последние два числа — углы радиусов сопряжения от радиуса в конце корытца, рад.
# Нули у СА1 сохраняют исходное построение двумя дугами.
DESIGN = {
    "СА1": [
        (14.5, 36.5, 1, 34, 4, 0.60, 0, 0),
        (14.5, 37.25, 1, 34, 4, 0.59, 0, 0),
        (14.5, 38, 1, 34, 4, 0.58, 0, 0),
        (14.5, 38.75, 1, 34, 4, 0.57, 0, 0),
        (14.5, 39.5, 1, 34, 4, 0.57, 0, 0),
    ],
    "РК1": [
        (15.4, 30.2, 5, 12.9, 2, 0.62, 0.359978064, 0.011508527),
        (14.4, 29.65, 4.6, 18, 2, 0.59, 0.291802719, 0.009704073),
        (13.4, 29.1, 4, 23, 2, 0.54, 0.288930708, 0.019897341),
        (12.4, 28.55, 3.5, 28, 2, 0.49, 0.256413016, 0.023490308),
        (12.3, 28, 3.6, 25.6, 2, 0.41, 0.189520361, 0.017227024),
    ],
    "СА2": [
        (13.8, 27.5, 2, 36, 3, 0.54, 0.194188009, 0.002),
        (13.8, 28.5, 1, 36, 3, 0.53, 0.233993987, 0.008257087),
        (13.8, 29.5, 0, 36, 3, 0.52, 0.258506334, 0.014019004),
        (13.8, 30.5, -1, 36, 3, 0.51, 0.265664734, 0.013419849),
        (13.8, 31.5, -2, 36, 3, 0.5, 0.281145608, 0.017452729),
    ],
    "РК2": [
        (14, 25.9, 5, 16.9, 2.5, 0.85, 0.35, 0.578246891634, 0.1301093449034),
        (13.2, 25.52, 2.5, 28.5, 2, 0.79, 0.33, 0.2513010038035, 0.05984539402882),
        (12.12, 25.14, 1.9, 34.4, 2.4, 0.75, 0.31, 0.1514221527798, 0.0015),
        (10.46, 24.76, 1.3, 39.5, 2.1, 0.73, 0.29, 0.2296527222183, 0.007867030691175),
        (9.01, 24.34, -5.9, 43.7, 2, 0.71, 0.208576673, 0.016714794),
    ],
}


# Для варианта без локального утонения перед углами сопряжения указан также r2, мм.
SCALE = {"СА1": 1.10, "РК1": 1.16, "СА2": 1.20, "РК2": 1.16}
THICK = {
    "СА1": [
        (14.5, 36.5, 0.1, 25.4, 7.6, 0.5764879074206, 0.5, 0.1419724837955, 0.1407224837955),
        (14.5, 37.16, 1.2, 26.5, 7.7, 0.64, 0.47, 0.1393653749306, 0.1381153749306),
        (14.5, 37.82, 3.3, 35.5, 7.6, 0.79, 0.58, 0.08418675529608, 0.08293675529608),
        (14.5, 38.48, 2.3, 26.6, 7.2, 0.6, 0.52, 0.1295691033358, 0.1283191033358),
        (14.5, 39.14, 4.4, 25.8, 7.3, 0.63, 0.59, 0.1449176751263, 0.03418335039558),
    ],
    "РК1": [
        (15.4, 30.2, 5, 12.9, 2.6, 0.62, 0.33, 0.3751861395813, 0.2925433436753),
        (14.4, 29.65, 4.6, 18, 2.6, 0.59, 0.32, 0.6278764817517, 0.2370520463477),
        (13.4, 29.1, 4, 23, 2.6, 0.54, 0.31, 0.7769249843812, 0.1643197424657),
        (12.4, 28.55, 3.5, 28, 2.6, 0.49, 0.3, 0.6136685615351, 0.0652829125859),
        (11.81, 28, 2.3, 31.5, 2, 0.41, 0.26, 0.4757989196454, 0.04041988686406),
    ],
    "СА2": [
        (13.8, 27.5, 2.8, 27.5, 4, 0.5, 0.32, 0.3983554829618, 0.2131571344617),
        (13.8, 28.5, 3.9, 29.4, 4.3, 0.65, 0.31, 0.3528108830129, 0.1800337890444),
        (13.8, 29.5, 0, 36, 3.6, 0.52, 0.29, 0.2939095134605, 0.2186555017473),
        (13.8, 30.5, -1, 36, 3.6, 0.51, 0.29, 0.3266322535352, 0.2008684822348),
        (13.8, 31.5, -2, 36, 3.6, 0.5, 0.29, 0.2997615615515, 0.1764405804314),
    ],
    "РК2": [
        (14, 25.9, 5, 16.2, 2.3, 0.85, 0.35, 0.3571203858014, 0.2285849661131),
        (13.2, 25.52, 2.5, 28.5, 2, 0.79, 0.33, 0.2173515808831, 0.1490573812224),
        (11.72, 25.14, 1.1, 41.9, 2, 0.75, 0.31, 0.7456753893371, 0.07497699601171),
        (11.05, 24.76, 0.5, 38, 2, 0.73, 0.29, 0.2107783588691, 0.07673740784887),
        (9.01, 24.34, -5.9, 43.7, 2.3, 0.71, 0.27, 0.2952041415284, 0.03179101649983),
    ],
}


def solve(base, alphas=(11.0, 11.0)):
    """При заданных α₁ и κ найти расход воздуха и четыре высоты по мощности и неразрывности."""
    rpm = base["geometry"][0]
    diameter = 0.2045
    split = 0.513
    cfg = replace(base["cfg"], rho_stage1=0.260, rho_stage2=0.310)
    cfg.validate()
    up, pb = base["upstream"], base["p_back"]
    p21 = up["p_g"] / (up["p_g"] / pb) ** split
    geometry = (rpm, diameter, *alphas, 0.768, 0.997, split)

    def state(x):
        return cycle_at_flow(
            geometry,
            up,
            pb,
            p21,
            x[0],
            cfg,
            axial_exit=False,
            diameters=diameter - x[1:].reshape(2, 2) / 1000,
        )

    def residual(x):
        result = state(x)
        heights = [1000 * s[k] for s in result["stages"] for k in ("l_c", "l_l")]
        return np.r_[10 * (result["power_W"] / cfg.target_W - 1), heights - x[1:]]

    fit = root(residual, [0.56, 10, 15, 20, 25], tol=1e-11)
    np.testing.assert_allclose(fit.fun, 0, atol=1e-9)
    t = state(fit.x)
    t.update(nozzle=nozzle(t["stages"][-1], t["G"], diameter, cfg, area=None), exit_area_given=None)
    if not balances(t).passed.all():
        raise ValueError("Нарушен баланс цикла")
    return t


def channel(t):
    """Площади в обоих входных сечениях СА по скоростям из channel_station_balances."""
    widths = np.array([DESIGN[name][0][0] for name in COUNTS]) / 1000
    np.testing.assert_allclose(
        widths, np.array([THICK[name][0][0] for name in COUNTS]) / 1000, atol=1e-14, rtol=0
    )
    df = channel_at_widths(t, widths, 20)["stations"].copy()
    a, b = t["stages"]
    cfg = t["cfg"]
    ratio = cfg.mu * a["G"] / b["G"]
    for j, s, c, ca in [(0, a, 0.75 * a["c1a"], 0.75 * a["c1a"]), (5, b, ratio * a["c2"], ratio * a["c2a"])]:
        alpha = s["alpha"]
        temperature = inv_h(h(s["T0"], alpha, cfg) - c * c / 2, alpha, cfg)
        pressure = pressure_isentropic(s["T0"], temperature, s["p0"], alpha, cfg)
        df.loc[j, "A"] = s["G"] * cfg.R * temperature / (pressure * ca)
        df.loc[j, "rhub"] = np.sqrt(df.loc[j, "rtip"] ** 2 - df.loc[j, "A"] / np.pi)
    # Расчётное сечение после смешения за РК1 внутри неизменного осевого зазора.
    df.loc[4, "x"] = df.loc[3, "x"] + 0.00150
    result = fixed_channel(df[["station", "x", "rhub", "rtip", "A"]].values.tolist())
    result["stations"] = channel_station_balances(t, result["stations"])
    turbine = result["contour"].query("x < @df.x.iloc[9]")
    if not (-turbine.wall_angle_deg).between(-1e-9, 20).all():
        raise ValueError("Раскрытие канала вне 0–20°")
    if np.max(np.abs(result["stations"].continuity_residual)) > 1e-9:
        raise ValueError("Не выполнена неразрывность на станциях канала")
    return result


def three_arcs(section, offset1, offset2):
    """Три сопряжённые дуги. Два условия на конечную точку и одно на площадь."""
    first, last = section.blade.pressure.segments
    start, end = first.evaluate(0), last.evaluate(1)
    theta = np.array([first.start_angle, last.end_angle + offset1, last.end_angle + offset2, last.end_angle])
    if not np.all(np.diff(theta) < 0):
        raise ValueError("Нарушен порядок касательных")
    normals = np.column_stack([np.cos(theta), np.sin(theta)])
    steps = np.diff(normals, axis=0)
    target = signed_integral(first) + signed_integral(last)

    def construct(middle):
        r0, r2 = np.linalg.solve(steps[[0, 2]].T, end - start - middle * steps[1])
        arcs = []
        point = start
        for i, r in enumerate([r0, middle, r2]):
            arc = CircularArc(point - r * normals[i], r, theta[i], theta[i + 1])
            point = arc.evaluate(1)
            arcs.append(arc)
        return arcs

    # Интеграл x dy − y dx квадратичен по среднему радиусу. Ищем оба корня.
    base = end - start

    def det(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def residual(middle):
        r0, r2 = np.linalg.solve(steps[[0, 2]].T, base - middle * steps[1])
        radii = np.array([r0, middle, r2])
        d = steps * radii[:, None]
        angle = np.diff(theta)
        return (
            det(start, end)
            + det(d[0], d[1])
            + det(d[0] + d[1], base)
            + np.dot(radii**2, angle - np.sin(angle))
            - target
        )

    step = 0.03
    z, plus, minus = residual(0), residual(step), residual(-step)
    solutions = []
    for value in np.roots([0.5 * (plus + minus) - z, 0.5 * (plus - minus), z]):
        if not np.isreal(value) or value.real <= 0:
            continue
        middle = step * value.real
        r0, r2 = np.linalg.solve(steps[[0, 2]].T, base - middle * steps[1])
        if 0 < r0 < middle < r2:
            solutions.append(construct(middle))
    if len(solutions) != 1:
        raise ValueError("Нет единственного решения для возрастающих радиусов")
    arcs = solutions[0]
    np.testing.assert_allclose(arcs[-1].evaluate(1), end, atol=1e-12, rtol=0)
    difference = sum(map(signed_integral, arcs)) - target
    if abs(difference) > 1e-14:
        raise ValueError("Площадь после сопряжения изменилась")
    meta = {k: v for k, v in section.blade.metadata.items() if not k.startswith("biarc_")}
    meta.update(
        method="three_tangent_arcs",
        pressure_radii_m=[a.radius for a in arcs],
        source="Виноградов, с. 18. Радиусы и точки сопряжения подобраны в проекте.",
    )
    blade = replace(section.blade, pressure=CompositeCurve(arcs), metadata=meta)
    return replace(section, blade=blade, area=section.area + difference / 2)


def thickness(section, samples=20001):
    """Точное расстояние от каждой точки спинки до ближайшей дуги корытца, мм."""
    blade = section.blade
    pts = blade.suction.segments[0].sample(samples)
    distances = []
    for arc in blade.pressure.segments:
        v = pts - arc.center
        angle = np.arctan2(v[:, 1], v[:, 0])
        lo, hi = sorted([arc.start_angle, arc.end_angle])
        inside = (angle - lo) % (2 * np.pi) <= hi - lo
        ends = np.minimum(*(np.linalg.norm(pts - arc.evaluate(i), axis=1) for i in [0, 1]))
        distances.append(np.where(inside, abs(np.linalg.norm(v, axis=1) - arc.radius), ends))
    return pts[:, 0] / section.spec.axial_width_m * 100, np.min(distances, axis=0) * 1000


def sections(t, rd, ch, design, reference, *, thick=False):
    shape = THICK if thick else DESIGN
    profiles = {}
    for key, s in vinogradov_inputs(t, rd, ch, design, COUNTS).items():
        name, j = key
        ref = reference[key]
        target = ref["area"]
        if name.startswith("РК"):
            gap = t["stages"][int(name[-1]) - 1]["delta"]
            s["height_in"] -= gap
            s["height_out"] -= gap
            target *= ref["Z"] / COUNTS[name]
        if thick:
            target *= SCALE[name]
        if len(shape[name][j]) == 9:
            width, chord, incidence, wedge, exit_wedge, leading, trailing, x, y = shape[name][j]
        else:
            width, chord, incidence, wedge, exit_wedge, leading, x, y = shape[name][j]
            trailing = 1000 * ref["rTE"]
        s.update(
            bax=width / 1000,
            beta_in_metal=s["beta_in_flow"] + incidence,
            trailing_wedge_deg=exit_wedge,
            rLE=max(leading / 1000, ref["rLE"]),
            rTE=trailing / 1000,
        )
        angle = np.degrees(np.arcsin(width / chord))
        # Для СА также включаем подбор дуг под заданную площадь.
        section = fit_section(s, target, angle, wedge, rotor=True)
        if x:
            section = three_arcs(section, x, y)
        np.testing.assert_allclose(section.area, target, atol=1e-13, rtol=0)
        p = measure_vinogradov_section(section, s)
        if p["maximum_thickness_m"] <= ref["maximum_thickness_m"]:
            raise ValueError(f"{key} — уменьшилась максимальная толщина")
        profiles[key] = p
    stack_rotors(profiles)
    return profiles


def section_report(profiles, reference, cfg, *, thick=False):
    """Проверка по независимому измерению готовых сечений после укладки."""
    rows = []
    for (name, j), p in profiles.items():
        ref = reference[name, j]
        section = p["vinogradov_section"]
        x, depth = thickness(section)
        x0, depth0 = thickness(ref["vinogradov_section"])
        if not (np.all(np.diff(x) > 0) and np.all(np.diff(x0) > 0)):
            raise ValueError(f"{name}, {j}. Спинка немонотонна по оси")
        common = np.linspace(max(x[0], x0[0]), min(x[-1], x0[-1]), 20001)
        change = np.interp(common, x, depth) - np.interp(common, x0, depth0)
        if thick and change.min() < 0:
            raise ValueError(f"{name}, {j}. Утонение {change.min():.5f} мм")
        scale = SCALE[name] if thick else 1
        # Для толщины с одним максимумом обе накопленные огибающие дают саму толщину.
        envelope = np.minimum(np.maximum.accumulate(depth), np.maximum.accumulate(depth[::-1])[::-1])
        dip = float(np.max(envelope - depth))
        if dip > 1e-8:
            raise ValueError(f"{name}, {j}. Локальная перетяжка {dip} мм")
        root_area = profiles[name, 0]["area"]
        if name.startswith("РК"):
            np.testing.assert_allclose(p["area"] / root_area, 1 - j / 8, atol=1e-9, rtol=0)
            np.testing.assert_allclose(p["area"] * p["Z"], scale * ref["area"] * ref["Z"], atol=1e-12, rtol=0)
        else:
            np.testing.assert_allclose(p["area"], scale * ref["area"], atol=1e-13, rtol=0)
        if p["rLE"] < ref["rLE"] - 1e-14 or p["rTE"] < ref["rTE"] - 1e-14:
            raise ValueError("Уменьшился радиус кромки")

        def position(blade):
            return 100 * blade["thickness_circle_center"][0] / blade["bax"]

        rows.append(
            {
                "Венец": name,
                "Сечение": j,
                "Доля расхода, %": 25 * j,
                "Исходное Z": ref["Z"],
                "F исходная, мм²": 1e6 * ref["area"],
                "F/Fвт": p["area"] / root_area,
                "Z·F, мм²": 1e6 * p["Z"] * p["area"],
                "Исходное Z·F, мм²": 1e6 * ref["Z"] * ref["area"],
                "Исходная толщина, мм": 1000 * ref["maximum_thickness_m"],
                "Изменение толщины, мм": 1000 * (p["maximum_thickness_m"] - ref["maximum_thickness_m"]),
                "Исходный центр, % bа": position(ref),
                "Центр, % bа": position(p),
                "Глубина перетяжки, мм": dip,
                "Мин. изменение по спинке, мм": change.min(),
                "Координата мин. изменения, % bа": common[change.argmin()],
                "Начало сравнения, % bа": common[0],
                "Конец сравнения, % bа": common[-1],
                "Начало по оси, мм": p["x_le_m"] * 1000,
                "Конец по оси, мм": p["x_te_m"] * 1000,
                "Окружной сдвиг, мм": 1000 * p.get("tangential_shift_m", 0),
                **{
                    f"Радиус корытца {k + 1}, мм": arc.radius * 1000
                    for k, arc in enumerate(section.blade.pressure.segments)
                },
            }
        )
    table = profile_report(profiles, cfg).merge(
        pd.DataFrame(rows), on=["Венец", "Сечение"], validate="one_to_one"
    )
    if (
        not table["Затылочный угол, °"].between(5, 15).all()
        or not (table["ζ кромки"] < table["ζ по коэффициенту скорости"]).all()
    ):
        raise ValueError("Проверить затылок и кромочные потери")
    np.testing.assert_allclose(table["Ошибка угла горла, °"], 0, atol=1e-8)
    for name in ("РК1", "РК2"):
        edges = table[table["Венец"] == name].sort_values("Сечение")[
            ["Входная кромка, мм", "Выходная кромка, мм"]
        ]
        if not (np.diff(edges, axis=0) < 0).all():
            raise ValueError(f"{name}. Кромки должны сужаться к периферии")
    return table


def radial_check(t, rd):
    """Сетка 401 для контроля. Профили построены по 101 точке, как в BOOK90."""
    result = []
    for i, (s, coarse) in enumerate(zip(t["stages"], rd, strict=True), 1):
        fine = radial_stage(s, t["geometry"], t["cfg"], "alpha_const", points=401)
        flow = fine["inlet"]
        exit_flow = fine["outlet"]
        power = np.cos(np.radians(s["a1"])) ** 2
        np.testing.assert_allclose(flow.alpha, s["a1"], atol=1e-9, rtol=0)
        for v in (flow.ca, flow.cu):
            np.testing.assert_allclose(v / v.iloc[200], (flow.r.iloc[200] / flow.r) ** power, rtol=1e-12)
        coarse_angles = coarse["blade_sections"][["in_beta", "out_beta"]]
        fine_angles = rotor_sections(fine, s["delta"])[["in_beta", "out_beta"]]
        result.append(
            {
                "Ступень": i,
                "α₁, °": s["a1"],
                "α₂ 1D, °": s["a2"],
                "β₁ 1D, °": s["beta1"],
                "β₂ 1D, °": s["beta2"],
                "α₂ минимум, °": exit_flow.alpha.min(),
                "α₂ максимум, °": exit_flow.alpha.max(),
                "Макс. изменение β при 401 точке, °": np.abs(coarse_angles - fine_angles).to_numpy().max(),
                "Макс. M₁": flow.M_c.max(),
                "M относительный за РК макс.": exit_flow.M_w.max(),
                "Степень реактивности": s["rho"],
                "κ": s["c2a"] / s["c1a"],
                "φ": s["phi"],
                "ψ": s["psi"],
                "Высота СА, мм": 1000 * s["l_c"],
                "Высота РК по газу, мм": 1000 * s["l_l"],
                "Зазор, мм": 1000 * s["delta"],
                "H₀, кДж/кг": s["H0"] / 1000,
                "Hс, кДж/кг": s["Hc"] / 1000,
                "Hл, кДж/кг": s["Hl"] / 1000,
                "Расход за СА, невязка, кг/с": fine["mass_in_residual"],
                "Расход за РК, невязка, кг/с": fine["mass_out_residual"],
                "Ошибка Эйлера, Дж/кг": fine["euler_max_residual"],
                "Мин. требуемый ψ": fine["psi_required_min"],
                "Макс. требуемый ψ": fine["psi_required_max"],
            }
        )
    return pd.DataFrame(result)


def sweep(base):
    """Сравнение при том же D, разделении давлений, реакциях и κ. Высоты пересчитываются."""
    rows = []
    for a in range(11, 15):
        for b in range(11, 15):
            trial = solve(base, (a, b))
            record = {"α₁ СА1, °": a, "α₁ СА2, °": b, "Полный КПД, %": metrics(trial)["eta_tt_pct"]}
            try:
                channel(trial)
                record["Канал"] = "замкнут"
            except ValueError as exc:
                record["Канал"] = str(exc)
            rows.append(record)
    return pd.DataFrame(rows)


def sensitivity(base):
    """Изменение коэффициентов скорости с повторным решением высот и расхода."""
    rows = []
    for dphi, dpsi in [(0, 0), (0.001, 0), (0, 0.001), (0.0005, 0.0005), (0.001, 0.001)]:
        cfg = replace(
            base["cfg"],
            phi=tuple(v - dphi for v in base["cfg"].phi),
            psi=tuple(v - dpsi for v in base["cfg"].psi),
        )
        trial = solve(dict(base, cfg=cfg))
        channel(trial)
        rows.append(
            {
                "φ₁": cfg.phi[0],
                "φ₂": cfg.phi[1],
                "ψ₁": cfg.psi[0],
                "ψ₂": cfg.psi[1],
                "Полный КПД, %": metrics(trial)["eta_tt_pct"],
                "Мощность, кВт": trial["power_W"] / 1000,
            }
        )
    return pd.DataFrame(rows)


def export(base, t, rd, ch, reference, profiles, common, *, thick=False):
    variant = "ALPHA11-THICK" if thick else "ALPHA11"
    csv = EXPORT / "CSV" / variant
    dxf = EXPORT / "DXF" / "1TO1" / variant

    def save_table(df, name):
        df.to_csv(csv / (name + ".csv"), encoding="utf-8-sig", float_format="%.12g", index=False)

    csv.mkdir(parents=True, exist_ok=True)
    dxf.mkdir(parents=True, exist_ok=True)
    report = section_report(profiles, reference, t["cfg"], thick=thick)
    if metrics(t)["eta_tt_pct"] <= 90:
        raise ValueError("Полный КПД не выше 90%")
    save_table(report, "Сечения")
    save_table(ch["stations"], "Канал")
    save_table(balances(t), "Балансы")
    save_table(
        pd.DataFrame([{"Режим": k, **metrics(case)} for k, case in [("BOOK90", base), (variant, t)]]),
        "Режимы",
    )
    for name, table in common.items():
        save_table(table, name)
    save_table(ch["contour"], "Меридиональное сечение")
    mech = strength(t, rd, profiles, verify=True)
    save_table(mech["blades"], "Перо")
    save_table(mech["disks"], "Диски")
    save_table(mech["sections"], "Напряжения")
    save_table(mech["bolts"], "Болты")
    deeper = strength(t, rd, profiles, disk=replace(DISK, rim_depth_mm=10.0), verify=True)
    save_table(deeper["disks"].iloc[:1], "Проверка обода РК1 10 мм")
    for (name, j), p in profiles.items():
        folder = dxf / name
        folder.mkdir(exist_ok=True)
        export_dxf(p["vinogradov_section"], folder / f"{name} {25 * j:03d}.dxf")
    export_meridional_polylines(SimpleNamespace(dxf=dxf, txt=EXPORT / "TXT" / variant), ch, profiles)
    from .alpha11_figures import figures

    figures(EXPORT / "PNG" / variant, t, ch, reference, profiles)


def main():
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    if not design.index.is_unique:
        raise ValueError("Неоднозначные параметры профиля")
    base = cycle()
    _, _, reference = build_profiles(base, design)
    t = solve(base)
    ch = channel(t)
    rd = [radial_stage(s, t["geometry"], t["cfg"], "alpha_const") for s in t["stages"]]
    for s, radial in zip(t["stages"], rd, strict=True):
        radial["blade_sections"] = rotor_sections(radial, s["delta"])
    common = {"Углы": sweep(base), "Чувствительность": sensitivity(base), "Ступени": radial_check(t, rd)}
    for side, label in [("inlet", "За СА"), ("outlet", "За РК")]:
        common[label] = pd.concat([r[side].assign(Ступень=i) for i, r in enumerate(rd, 1)], ignore_index=True)
    for thick in (True, False):
        profiles = sections(t, rd, ch, design, reference, thick=thick)
        export(base, t, rd, ch, reference, profiles, common, thick=thick)
        label = "Без утонения" if thick else "Контроль с прежней площадью металла РК"
        print(
            f"{label} — {t['power_W'] / 1000:.3f} кВт, η* = {metrics(t)['eta_tt_pct']:.6f}%, {len(profiles)} сечений"
        )


if __name__ == "__main__":
    main()
