"""Обратная задача для двух ступеней. Работа и коэффициенты скорости получаются из расчёта."""

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, newton

from .config import DEFAULT_CONFIG, SearchSettings
from .design import Design
from .geometry.cascade import profile_quality_reports
from .geometry.vinogradov import construct, main_sections, roots_on_grid
from .reference import GEOMETRY
from .requirements import project_checks, rotor_fit, rotor_heights_mm
from .selection import (
    build_short_channel,
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from .thermo.cycle import channel_station_balances, cycle_at_flow
from .thermo.gas import (
    balances,
    ds,
    integral,
    isentropic_T,
    nozzle,
    radial_stage,
    upstream,
)
from .thermo.losses import cascade_loss_review, drawing_schedule


@dataclass(frozen=True)
class Layout:
    diameter_mm: float = 232.0
    pressure_split: float = 0.507
    heights_mm: tuple = (18.25, 20.38, 21.25, 23.25)
    area_factor: float = 0.82
    # Корневое и периферийное значения. Промежуточные по доле расхода.
    stagger: tuple = ((25.0, 22.2), (42.0, 34.0), (34.0, 26.0), (49.0, 41.0))
    rotor_widths_mm: tuple = ((10.6, 9.4), (14.0, 11.6))
    wedges: tuple = (30.0, 8.0, 28.0, 8.0)
    rotor_incidence_deg: float = 5.0
    exit_wedge_deg: float = 4.0


def metrics(state):
    """Общие показатели обеих ступеней в тех же сечениях, что в основном расчёте."""
    cfg = state["cfg"]
    a, b = state["stages"]
    alpha = a["alpha"]
    work = a["Lt"] + b["Lt"]

    def drop(p):
        return integral(isentropic_T(a["T0"], a["p0"], p, alpha, cfg), a["T0"], alpha)

    ht = drop(b["p2"])
    htt = drop(b["pstar"])
    return dict(
        rpm=state["geometry"][0],
        D_mm=1000 * state["geometry"][1],
        power_kW=state["power_W"] / 1000,
        air_kg_s=state["G"],
        gas_kg_s=a["G"],
        fuel_kg_h=state["m_fuel"] * 3600,
        eta_tt_pct=100 * work / htt,
        eta_ts_pct=100 * work / ht,
        eta_blade_pct=100 * (work + b["hv"]) / ht,
        eta_poly_pct=100 * ds(b["Tstar"], a["T0"], alpha) / (cfg.R * math.log(a["p0"] / b["pstar"])),
        eta_shaft_pct=100 * state["power_W"] / (cfg.Q_LHV * state["m_fuel"]),
        Hstar_kJ_kg=htt / 1000,
        Lt_kJ_kg=work / 1000,
        ct_m_s=b["c2"],
        **{f"{k}_kJ_kg": (a[k] + b[k]) / 1000 for k in ("hl", "hc_eff", "hgap", "hdisc")},
    )


def solve_rings(layout, coefficients, cfg=DEFAULT_CONFIG):
    """Решаем баланс мощности, четыре уравнения неразрывности и два уравнения для ψ."""
    h = np.array(layout.heights_mm, dtype=float) * 0.001
    q = layout.pressure_split
    d = layout.diameter_mm * 0.001
    if len(h) != 4 or min(h) <= 0 or min(np.diff(h)) <= 0 or 2 * h[-1] >= d or not 0 < q < 1:
        raise ValueError("Некорректные высоты, диаметр или доля перепада")
    phi1, psi1, phi2, psi2 = coefficients
    cfg = replace(cfg, phi=(phi1, phi2), psi=(psi1, psi2))
    cfg.validate()
    up = upstream(cfg)
    back = cfg.pa * cfg.pback_ratio
    middle = up["p_g"] / (up["p_g"] / back) ** q
    diameters = d - h.reshape(2, 2)

    def evaluate(x):
        air, r1, r2, alpha1, alpha2, k1, k2 = x
        geometry = GEOMETRY[0], d, alpha1, alpha2, k1, k2, q
        case = replace(cfg, rho_stage1=r1, rho_stage2=r2)
        return cycle_at_flow(geometry, up, back, middle, air, case, axial_exit=True, diameters=diameters)

    def residual(x):
        state = evaluate(x)
        a, b = state["stages"]
        actual = np.array([a["l_c"], a["l_l"], b["l_c"], b["l_l"]])
        return np.r_[state["power_W"] / cfg.target_W - 1, actual / h - 1, a["psi"] - psi1, b["psi"] - psi2]

    fit = least_squares(
        residual,
        [0.85, 0.22, 0.26, 9.0, 15.0, 1.04, 1.10],
        bounds=([0.4, 0.02, 0.02, 5.0, 8.0, 0.75, 0.75], [1.6, 0.65, 0.65, 25.0, 32.0, 1.4, 1.4]),
        xtol=1e-12,
        gtol=1e-12,
        ftol=1e-12,
    )
    if not fit.success or np.max(abs(fit.fun)) > 1e-9:
        raise ValueError(f"Невязки по кольцам и работе {fit.fun}")
    state = evaluate(fit.x)
    a, b = state["stages"]
    state["cfg"] = replace(state["cfg"], psi=(a["psi"], b["psi"]))
    state["nozzle"] = nozzle(b, state["G"], d, state["cfg"], area=None)
    state["exit_area_given"] = None
    return state


def geometry(layout, state):
    """Межвенцовые зазоры, независимый пересчёт параметров по высоте и контроль расхода."""
    cfg = state["cfg"]
    a, b = state["stages"]
    _, _, a1, a2, k1, k2, q = state["geometry"]
    settings = SearchSettings(
        cfg=cfg,
        min_rotor_inlet_mm=(18.0, 20.0),
        max_opening_deg=12.0,
        stator_axial_aspects=(1.19, 1.81),
        rotor_aspects=(1.55, 1.22),
        sa1_angles=(a1,),
        sa2_angles=(a2,),
        pressure_split=q,
        phi=cfg.phi,
        reaction=(a["rho"], b["rho"]),
        axial_velocity_ratios=(k1, k2),
    )
    if min(np.array(layout.heights_mm)[[0, 2]] - settings.min_rotor_inlet_mm) < 0:
        raise ValueError("Высота на входе РК ниже заданной для этой серии сравнений")
    if not rotor_fit(rotor_heights_mm(state["stages"])):
        raise ValueError("Высоты пера меньше минимума или не возрастают.")
    channel = build_short_channel(settings, state, settings.rotor_aspects, settings.max_opening_deg)
    channel_station_balances(state, channel["stations"])
    if not balances(state).passed.all():
        raise ValueError("Не сошлись балансы")
    radial = [radial_stage(s, state["geometry"], cfg, "alpha_const", points=101) for s in (a, b)]
    if any(not (0 < r["psi_required_min"] <= r["psi_required_max"] <= 1) for r in radial):
        raise ValueError("Недопустимый локальный коэффициент скорости")
    if not project_checks(state, channel, radial).passed.all():
        raise ValueError("Не выполнены условия по высотам или закону α₁ = const.")
    return channel, radial


def section(layout, key, ref, initial):
    """Угол выхода задаёт проход, отношение длин касательных задаёт площадь РК."""
    name, j = key
    i = ("СА1", "РК1", "СА2", "РК2").index(name)
    rotor = i % 2 == 1

    def at(pair):
        return pair[0] + (pair[1] - pair[0]) * j / 4

    orig = initial.spec
    width = at(layout.rotor_widths_mm[i // 2]) * 0.001 if rotor else orig.axial_width_m
    spec = dict(
        ref,
        bax=width,
        rLE=orig.leading_radius_m,
        rTE=orig.trailing_radius_m,
        beta_in_metal=ref["beta_in_flow"] + (layout.rotor_incidence_deg if rotor else 0),
        trailing_wedge_deg=layout.exit_wedge_deg,
    )
    goal = ref["beta_out_actual_flow"]

    def make(angle, ratio):
        return construct(spec, at(layout.stagger[i]), layout.wedges[i], angle, ratio)

    angle = newton(lambda x: make(x, 1.0).angle - goal, goal + (3 if rotor else 1), tol=1e-9)
    ratios = [6.0]
    if rotor:
        area = initial.area * layout.area_factor
        ratios = list(roots_on_grid(lambda k: make(angle, k).area / area - 1, np.geomspace(0.04, 30.0, 22)))
    for ratio in reversed(ratios):
        try:
            candidate = make(angle, ratio)
            profile = measure_vinogradov_section(candidate, spec)
        except ValueError:
            continue
        np.testing.assert_allclose(profile["throat_angle_deg"], goal, atol=1e-7, rtol=0)
        if rotor:
            np.testing.assert_allclose(profile["area"], area, rtol=1e-8, atol=0)
        return candidate, profile
    raise ValueError(f"{key} — нет сечения по проходу и площади")


def calculate(
    layout,
    parameters,
    counts,
    cfg=DEFAULT_CONFIG,
    initial=(0.89, 0.90, 0.92, 0.92),
    tol=5e-5,
    max_iter=14,
    *,
    manual_cascade=False,
):
    """Совместное решение по сечениям и потерям. Порядок коэффициентов СА1, РК1, СА2, РК2."""
    coef = np.array(initial, dtype=float)
    history = []
    for step in range(max_iter):
        state = solve_rings(layout, coef, cfg)
        channel, radials = geometry(layout, state)
        refs = vinogradov_inputs(state, radials, channel, parameters, counts)
        if step == 0:
            baseline = main_sections(refs, parameters)
        sections, profiles = {}, {}
        for key, ref in refs.items():
            sections[key], profiles[key] = section(layout, key, ref, baseline[key])
        stacking = stack_rotors(profiles)
        losses = cascade_loss_review(state, radials, channel, profiles, manual_cascade=manual_cascade)[
            1
        ].set_index("Венец")
        estimated = losses.loc[["СА1", "РК1", "СА2", "РК2"], "Коэффициент по потерям"].to_numpy()
        delta = estimated - coef
        error = float(np.max(abs(delta)))
        history.append(
            dict(
                iteration=step + 1,
                **metrics(state),
                phi1=coef[0],
                psi1=coef[1],
                phi2=coef[2],
                psi2=coef[3],
                max_delta=error,
            )
        )
        if error < tol:
            break
        coef += 0.71 * delta
    else:
        raise ValueError("Потери не согласованы за заданное число итераций")
    checks, taper = profile_quality_reports(profiles)
    if (
        not taper[["Площади убывают", "Входные кромки убывают", "Выходные кромки убывают", "Цель достигнута"]]
        .all()
        .all()
    ):
        raise ValueError("Нарушена геометрия РК")
    if not drawing_schedule(channel, profiles)["Мин. осевой зазор по профилям, мм"].iloc[:-1].gt(0).all():
        raise ValueError("Недостаточный осевой зазор")
    rows = channel["blade_rows"].set_index("name")
    for (name, j), p in profiles.items():
        row = rows.loc[name]
        if p["x_le_m"] < row.x_le - 1e-9 or p["x_te_m"] > row.x_te + 1e-9:
            raise ValueError(f"{name}/{j} выступает за осевой габарит венца")
    return Design(
        state, channel, radials, pd.DataFrame(history), counts, sections, profiles, stacking, checks, taper
    )


def sensitivity(layout, state, base):
    """Однократный расчёт при фиксированных коэффициентах. Не перепрофилирует решётки."""
    a, b = state["stages"]
    coefficients = np.array([a["phi"], a["psi"], b["phi"], b["psi"]])
    cases = [
        (base["geometry"][1] * 1000, layout.pressure_split, 0.0),
        (224.0, layout.pressure_split, 0.0),
        (228.0, layout.pressure_split, 0.0),
        (layout.diameter_mm, layout.pressure_split, 0.0),
        (layout.diameter_mm, base["geometry"][-1], 0.0),
        (layout.diameter_mm, layout.pressure_split, -0.01),
        (layout.diameter_mm, layout.pressure_split, 0.01),
    ]
    rows = []
    for d, q, delta in cases:
        trial = replace(layout, diameter_mm=d, pressure_split=q)
        row = dict(D_mm=d, q=q, coef_shift=delta)
        try:
            s = solve_rings(trial, coefficients + delta, state["cfg"])
            _, radials = geometry(trial, s)
            row.update(
                eta_tt_pct=metrics(s)["eta_tt_pct"],
                M_max_1=radials[0]["inlet"].M_c.max(),
                M_max_2=radials[1]["inlet"].M_c.max(),
                min_beta_diff=min((r["sections"].in_beta - r["sections"].out_beta).min() for r in radials),
            )
        except ValueError as exc:
            row.update(error=str(exc))
        rows.append(row)
    return pd.DataFrame(rows)
