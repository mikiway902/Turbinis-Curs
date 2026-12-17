"""Совместный расчёт. Модули cycle и turbine загружаются из Turbinies-Curs-NEW."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import newton

from cycle import formulas as f
from cycle.constraints import LIMITS
from turbine import constraints as limits
from turbine import vinogradov as vin
from turbine.kinematics import stage_loading

from .config import DEFAULT_CONFIG
from .design import Design
from .geometry.cascade import profile_quality_reports
from .selection import measure_vinogradov_section, search_angle_pairs, stack_rotors, vinogradov_inputs
from .thermo.gas import Bad, cp_true, ds, integral, isentropic_T
from .thermo.losses import drawing_schedule


def project_config(c, target_kw):
    """Переносим T*к NEW. Работа и топливо далее считаются на общей шкале энтальпий."""
    if c.G_OHL or c.G_RETURN or c.T_FUEL != c.T0:
        raise ValueError("Этот вариант рассчитан без охлаждения и подогрева топлива.")
    tk = f.compressor_state(c.T_A, c.PI_K, c.ETA_K)["T_k"]
    # Эквивалентный политропный КПД даёт ту же T*к в решателе General Calc.
    eta_pc = f.R_AIR * math.log(c.PI_K) / ds(c.T_A, tk)
    return replace(
        DEFAULT_CONFIG,
        target_W=1000 * target_kw,
        Ta=c.T_A,
        pa=c.P_A,
        pi_k=c.PI_K,
        Tg=c.T_G,
        R=f.R_AIR,
        eta_pc=eta_pc,
        eta_mech=c.ETA_M,
        eta_burn=c.ETA_G,
        eta_gear=c.ETA_P,
        sigma_in=c.SIGMA_IN,
        sigma_burn=c.SIGMA_G,
        g_leak=c.G_UT,
        pback_ratio=c.PI_C,
        phi_nozzle=c.PHI_C,
        Q_LHV=c.Q_RN * 1000,
        l0=c.L0,
        Tref=c.T0,
        flight_speed=c.V_FLIGHT,
    )


def cycle_checks(c, state, native):
    a, b = state["stages"]
    up, cfg = state["upstream"], state["cfg"]
    p = f.pressures(c.P_A, c.PI_K, c.SIGMA_IN, c.SIGMA_G, c.PI_C)
    np.testing.assert_allclose(
        [up["p_in"], up["p_k"], a["p0"], b["p2"], up["Tk"]],
        [p["p_in"], p["p_k"], p["p_g"], p["p_t"], native["Tk_K"]],
        rtol=1e-10,
    )
    work = (a["Lt"] + b["Lt"]) / 1000
    before = f.shaft_specific_power(work, up["Lk"] / 1000, up["f"], c.G_UT, c.G_OHL, c.ETA_M)
    after = before * c.ETA_P
    np.testing.assert_allclose(after * state["G"] * 1000, cfg.target_W, rtol=0, atol=1e-3)
    ce = f.specific_fuel_consumption(up["f"], c.G_UT, c.G_OHL, after)
    ideal = integral(isentropic_T(c.T_G, p["p_g"], b["pstar"], up["alpha"], cfg), c.T_G, up["alpha"])
    cycle = dict(
        shaft_kW=before * state["G"],
        prop_kW=after * state["G"],
        air_kg_s=state["G"],
        fuel_kg_h=3600 * state["m_fuel"],
        gas_kg_s=a["G"],
        alpha=up["alpha"],
        Tk_K=up["Tk"],
        Lk_kJ_kg=up["Lk"] / 1000,
        Lt_kJ_kg=work,
        Tt_K=b["Tpost"],
        Tt_star_K=b["Tstar"],
        pt_Pa=b["p2"],
        pg_Pa=a["p0"],
        ct_m_s=b["c2"],
        jet_m_s=state["nozzle"]["c"],
        eta_tt=work * 1000 / ideal,
        ce_kg_kWh=ce,
        eta_prop=f.efficiency_from_sfc(ce, c.Q_RN),
    )
    cp = []
    for T in (749.999, 750.0, 900.0, 1050.0, c.T_G):
        alpha = native["alpha"]
        raw, book = f.cp_products(T, alpha), cp_true(T, alpha) / 1000
        cp.append(
            dict(T_K=T, alpha=alpha, NEW_kJ_kgK=raw, project_kJ_kgK=book, diff_pct=100 * (raw / book - 1))
        )
    return cycle, pd.DataFrame(cp)


def _fit_section(key, ref, initial, area_factor, stagger_changes, root_wedge, root_offset):
    """Сохраняем ширину и радиусы CSV. Выход по горлу, в РК второе уравнение задаёт площадь."""
    name, j = key
    rotor = name.startswith("РК")
    spec = initial.spec
    inlet = ref["beta_in_flow"]
    original = dict(
        ref,
        bax=spec.axial_width_m,
        rLE=spec.leading_radius_m,
        rTE=spec.trailing_radius_m,
        beta_in_metal=float(np.clip(spec.inlet_metal_deg, inlet - 5.0, inlet + 5.0)),
        trailing_wedge_deg=spec.trailing_wedge_deg,
    )
    stagger = spec.stagger_deg + stagger_changes.get(key, 0.0)
    wedge = root_wedge[name] if rotor and j == 0 else initial.wedge
    target = ref["beta_out_actual_flow"] + (root_offset[name] if rotor and j == 0 else 0.0)

    def build(angle, ratio=1.0):
        return vin.construct(original, stagger, wedge, angle, ratio)

    # Горло задают спинка и выходная кромка соседа, независимо от дуг корытца.
    angle = newton(lambda x: build(x).angle - target, spec.outlet_metal_deg, tol=1e-9)
    ratios = [initial.ratio]
    if rotor:
        area = area_factor * initial.area
        ratios = sorted(
            vin.roots_on_grid(lambda k: build(angle, k).area / area - 1, np.geomspace(0.03, 40.0, 25)),
            key=lambda k: abs(math.log(k / initial.ratio)),
        )
    failures = []
    for k in ratios:
        try:
            section = build(angle, k)
            measured = measure_vinogradov_section(section, ref, walls=vin.analytic_walls)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        np.testing.assert_allclose(section.angle, target, atol=1e-7, rtol=0)
        if rotor:
            np.testing.assert_allclose(section.area, area, rtol=1e-8, atol=0)
        return section, measured
    raise Bad(f"{key} — нет решения по площади и горлу. {failures}")


def calculate(settings, parameters, counts, **fit):
    state, channel, radials, trials = search_angle_pairs(settings)
    refs = vinogradov_inputs(state, radials, channel, parameters, counts)
    initial = vin.main_sections(refs, parameters)
    sections, profiles = {}, {}
    for key, ref in refs.items():
        sections[key], profiles[key] = _fit_section(key, ref, initial[key], **fit)
    stacking = stack_rotors(profiles)
    checks, taper = profile_quality_reports(profiles)
    if (
        not taper[["Площади убывают", "Входные кромки убывают", "Выходные кромки убывают", "Цель достигнута"]]
        .all()
        .all()
    ):
        raise Bad("Не выполнены условия 2:1 и убывания кромок")
    if not (drawing_schedule(channel, profiles)["Мин. осевой зазор по профилям, мм"].iloc[:-1] > 0).all():
        raise Bad("Нарушен осевой зазор")
    bounds = channel["blade_rows"].set_index("name")
    for (name, j), p in profiles.items():
        row = bounds.loc[name]
        if p["x_le_m"] < row.x_le - 1e-9 or p["x_te_m"] > row.x_te + 1e-9:
            raise Bad(f"{name}/{j} выступает за осевой габарит венца")
    return Design(state, channel, radials, trials, counts, sections, profiles, stacking, checks, taper)


def check_new_limits(result, cycle):
    rows = []

    def add(part, check, value, low, high, unit, strict_min=False):
        above = value > low if strict_min else value >= low
        rows.append(
            dict(
                part=part,
                check=check,
                value=value,
                low=low,
                high=high,
                unit=unit,
                strict_min=strict_min,
                passed=bool(above and value <= high),
            )
        )

    for key, value in (
        ("eta_k_poly_centrifugal", result.state["cfg"].eta_pc),
        ("eta_t_total", cycle["eta_tt"]),
        ("c_t_transport", cycle["ct_m_s"]),
    ):
        limit = LIMITS[key]
        add("Цикл", key, value, limit.low, limit.high, limit.unit or "1")
    for i, (stage, rd) in enumerate(zip(result.state["stages"], result.radials, strict=True), 1):
        name = f"РК{i}"
        # При осевом выходе u1*c1u есть окружная работа, до потерь зазора и диска.
        load = stage_loading(
            name, stage["Lu"] / 1000, stage["u1"], stage["H0"] / 1000, stage["rho"], stage["phi"]
        )
        add(name, "max L / Lu", load.max_L_kj_kg / load.L_kj_kg, limits.KINEMATIC_MARGIN, np.inf, "1")
        add(name, "u2", stage["u2"], *limits.U_T_RANGE, "м/с")
        add(
            name,
            "D2/h2",
            stage["Dl"] / stage["l_l"],
            *(limits.D_H_RK1_RANGE if i == 1 else limits.D_H_RK2_RANGE),
            "1",
        )
        add(name, "M1 abs max", rd["inlet"].M_c.max(), 0, 1, "1")
        add(name, "M1 rel max", rd["inlet"].M_w.max(), 0, 1, "1")
        add(name, "M2 rel max", rd["outlet"].M_w.max(), 0, 1, "1")
        for j, section in rd["sections"].iterrows():
            add(f"{name}/{j}", "β1 − β2", section.in_beta - section.out_beta, 0.0, 180, "°", strict_min=True)
    for name, count in result.counts.items():
        rotor = name.startswith("РК")
        p = result.profiles[name, 2]
        add(
            name,
            "t/b при 50% расхода",
            p["pitch"] / p["chord"],
            *(limits.VINOGRADOV_PITCH_RK if rotor else limits.VINOGRADOV_PITCH_CA),
            "1",
        )
        add(name, "b при 50% расхода", p["chord"] * 1000, *limits.CHORD_B_RANGE_MM, "мм")
        parity = int(not rotor)
        add(name, "Z mod 2", count % 2, parity, parity, "1")
    return pd.DataFrame(rows)
