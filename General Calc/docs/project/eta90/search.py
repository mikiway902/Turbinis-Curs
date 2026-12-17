"""Подбор двух ступеней по среднему диаметру. Запуск из General Calc."""

import math as m
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from modules.config import DEFAULT_CONFIG as C
from modules.config import SearchSettings
from modules.reference import CHANNEL_NODES, GEOMETRY
from modules.selection import build_short_channel, solve_angle_pair
from modules.thermo.cycle import (
    axial_inlet_station,
    channel_station_balances,
    cycle_at_flow,
)
from modules.thermo.gas import (
    balances,
    h,
    integral,
    inv_h,
    isentropic_T,
    nozzle,
    pressure_isentropic,
    radial_stage,
    sound,
    stage_at_diameters,
    upstream,
)

N, D0 = GEOMETRY[:2]
UP = upstream(C)
AL = UP["alpha"]
PB = C.pa * C.pback_ratio
TAN = m.tan(m.radians(12))
DX = np.diff([node[1] for node in CHANNEL_NODES])
GAP = (DX[1] + DX[6]) / 2
POST = GAP * DX[3] / (DX[3] + DX[4])


@dataclass(frozen=True)
class Case:
    name: str
    heights: tuple = (18, 20)
    free_d: bool = False
    swirl: bool = False
    phi: tuple = (0.95, 0.96)
    psi: tuple = (0.96, 0.96)
    match: bool = False
    fuel: bool = False
    mach: float = 0.995
    gap: float = 0.5
    target: bool = False
    angle: float = 11
    exit_limit: float = 206.68


def stage(T, p, p2, mass, rho, l1, l2, D, dev, phi, cfg, axial, *, rpm=N):
    # Обратная задача. Угол и отношение осевых скоростей определяются
    # четырьмя высотами, расходом и отклонениями от осевого выхода.
    H = integral(isentropic_T(T, p, p2, AL), T, AL)
    hc = H * (1 - rho)
    c1 = phi * m.sqrt(2 * hc)
    T1 = inv_h(h(T, AL) - c1 * c1 / 2, AL)
    p1 = pressure_isentropic(T, inv_h(h(T, AL) - hc, AL), p, AL)
    ca1 = mass * C.R * T1 / (p1 * m.pi * l1 * (D - l1))
    angle = m.degrees(m.asin(ca1 / c1))
    u, v = [m.pi * rpm * (D - l) / 60 for l in (l1, l2)]
    cu1 = m.sqrt(c1 * c1 - ca1 * ca1)
    B = mass * C.R / (p2 * m.pi * l2 * (D - l2))
    t = m.tan(m.radians(dev))
    T2 = brentq(
        lambda z: integral(z, T, AL) - u * cu1 - v * t * B * z - (1 + t * t) * (B * z) ** 2 / 2, 200, T
    )
    ca2 = B * T2
    Hl = integral(isentropic_T(T1, p1, p2, AL), T1, AL)
    psi = m.hypot(v + t * ca2, ca2) / m.sqrt(ca1**2 + (cu1 - u) ** 2 + 2 * Hl + v * v - u * u)
    return stage_at_diameters(
        T,
        p,
        p2,
        H,
        rho,
        D - l1,
        D - l2,
        rpm,
        mass,
        angle,
        ca2 / ca1,
        AL,
        cfg,
        phi=phi,
        psi=psi,
        axial_exit=axial,
    )


def head(a, b):
    return integral(isentropic_T(a["T0"], a["p0"], b["pstar"], AL), a["T0"], AL)


def hub_reaction(s, p):
    return 1 - integral(isentropic_T(s["T0"], s["p0"], p, AL), s["T0"], AL) / s["H0"]


def evaluate(x, case, verify=False):
    air, q, r1, r2, z1, z2, z3, z4, d, v1, v2, gap = map(float, x)
    D = d / 5
    L = np.array([z1, z2, z3, z4]) / 50
    l1, l2, l3, l4 = L
    mass = air * C.air_burn * (1 + UP["f"])
    p21 = UP["p_g"] / (UP["p_g"] / PB) ** q
    # В опытах ниже книжного зазора масштабируется весь член потерь.
    cfg = replace(
        C, phi=case.phi, delta_min=gap / 1000, delta_rel=C.delta_rel * gap / 0.5, rho_stage1=r1, rho_stage2=r2
    )
    a = stage(C.Tg, UP["p_g"], p21, mass, r1, l1, l2, D, 20 * v1, case.phi[0], cfg, not case.swirl)
    tr = inv_h(h(a["Tpost"], AL) + (cfg.mu * a["c2"]) ** 2 / 2, AL)
    p02 = pressure_isentropic(a["Tpost"], tr, p21, AL) * cfg.sigma_mix
    b = stage(a["Tstar"], p02, PB, mass, r2, l3, l4, D, 10 * v2, case.phi[1], cfg, not case.swirl)
    work = a["Lt"] + b["Lt"]
    eta = work / head(a, b)
    power = (mass * work * cfg.eta_mech - air * UP["Lk"]) * cfg.eta_gear
    if verify:
        cfg = replace(cfg, psi=(a["psi"], b["psi"]))
        cfg.validate()
        geom = N, D, a["a1"], b["a1"], a["c2a"] / a["c1a"], b["c2a"] / b["c1a"], q
        state = cycle_at_flow(
            geom, UP, PB, p21, air, cfg, axial_exit=not case.swirl, diameters=(D - L).reshape(2, 2)
        )
        state.update(nozzle=nozzle(state["stages"][1], air, D, cfg, area=None), exit_area_given=None)
        np.testing.assert_allclose(
            [s[k] for s in state["stages"] for k in ("l_c", "l_l")], L, atol=1e-10, rtol=0
        )
        return state
    post = D / 2 - m.sqrt((D / 2) ** 2 - a["A_post"] / m.pi)
    limits = [
        l2 - l1,
        TAN * l2 / 1.65 - l2 + l1,
        TAN * POST - post + l2,
        l3 - post,
        TAN * (GAP - POST + l3 / 2) - l3 + post,
        l4 - l3,
        TAN * l4 / 1.75 - l4 + l3,
    ]
    checks = [v * 100 - 1e-5 for v in limits]
    checks.append((case.exit_limit - b["c2"]) / 200)
    for s, psi_max in zip((a, b), case.psi):
        ca = s["c2a"] / s["c1a"]
        ch = s["c1"] * (s["Dc"] / (s["Dc"] - s["l_c"])) ** m.cos(m.radians(s["a1"])) ** 2
        th = inv_h(h(s["T0"], AL) - ch**2 / 2, AL)
        ph = pressure_isentropic(s["T1"], th, s["p1"], AL)
        checks.extend(
            [
                (s["a1"] - case.angle) / 20,
                (30 - s["a1"]) / 20,
                ca - 0.8,
                1.4 - ca,
                psi_max - s["psi"] if not case.match else 1.0,
                (0.97 if case.swirl else case.mach) - ch / sound(th, AL),
                hub_reaction(s, ph) - 0.06,
            ]
        )
    if case.target:
        checks.append(eta - 0.90)
    eq = [power / C.target_W - 1]
    if case.match:
        eq.extend([a["psi"] - case.psi[0], b["psi"] - case.psi[1]])
    return (-gap if case.target else air if case.fuel else -eta), np.array(eq), np.array(checks)


def optimize(case, seeds):
    bounds = [
        (0.4, 1.55),
        (0.32, 0.68),
        (0.07, 0.65),
        (0.07, 0.65),
        (case.heights[0] / 20, 1.7),
        (0.35, 1.9),
        (case.heights[1] / 20, 1.7),
        (0.35, 1.9),
        (D0 * 5, 400 * 60 / (m.pi * N) * 5 if case.free_d else D0 * 5),
        (0, 0.88 * case.swirl),
        (0, 0.85 * case.swirl),
        (0.001 if case.target else case.gap, case.gap),
    ]

    @lru_cache(maxsize=256)
    def trial(x):
        try:
            return evaluate(x, case)
        except (ValueError, RuntimeError, ArithmeticError):
            return 10.0, np.full(3 if case.match else 1, 10.0), np.full(22 + int(case.target), -10.0)

    solutions = []
    for seed in seeds:
        result = minimize(
            lambda x: trial(tuple(x))[0],
            np.clip(seed, *zip(*bounds)),
            bounds=bounds,
            method="SLSQP",
            constraints=[
                {"type": t, "fun": lambda x, i=i: trial(tuple(x))[i]} for i, t in [(1, "eq"), (2, "ineq")]
            ],
            options={"ftol": 1e-10, "maxiter": 100},
        )
        val, err, check = trial(tuple(result.x))
        if result.success and max(abs(err)) < 1e-9 and min(check) > -1e-8:
            solutions.append((val, result.x))
    if not solutions:
        raise ValueError(f"{case.name}: {result.message}, {err}, {min(check)}")
    return min(solutions, key=lambda z: z[0])[1]


SEEDS = [
    [1.05, 0.48, 0.27, 0.34, 0.901, 0.97, 1.07, 1.16, D0 * 5, 0, 0, 0.5],
    [0.89, 0.50, 0.23, 0.27, 0.76, 0.85, 0.89, 0.98, 1.12, 0.8, 0.8, 0.35],
    [0.68, 0.50, 0.25, 0.30, 0.55, 0.62, 0.68, 0.74, 1.22, 0.95, 0.8, 0.1],
]

AUDIT = {
    "phi": (0.9204307386, 0.9421005546),
    "psi": (0.9368501419, 0.9507713297),
    "match": True,
    "mach": 0.975,
}
HIGH = {"phi": (0.97, 0.97)}
CASES = [
    Case("A"),
    Case("B", swirl=True),
    Case("C", (8, 8)),
    Case("D", (8, 8), swirl=True),
    Case("E", (8, 8), True, **AUDIT),
    Case("F", (8, 8), True, **AUDIT, fuel=True),
    Case("G", (8, 8), True),
    Case("H", (8, 8), True, **HIGH),
    Case("I", (8, 8), True, **HIGH, gap=0.3),
    Case("J", (8, 8), True, **HIGH, target=True),
    Case("K", (8, 8), True, True, **HIGH, target=True),
    Case("L", (8, 8), True, **AUDIT, gap=0.11),
    Case("M", **HIGH, gap=0.11),
]


def settings(a1, a2, q, rho, k, phi, cfg=C, heights=(18, 20)):
    return SearchSettings(cfg, heights, 12, (1.25, 2), (a1,), (a2,), (1.65, 1.75), q, phi, rho, k)


def check_channel(state, case):
    cfg = state["cfg"]
    a, b = state["stages"]
    _n, _D, a1, a2, k1, k2, q = state["geometry"]
    pars = settings(a1, a2, q, (a["rho"], b["rho"]), (k1, k2), cfg.phi, cfg, case.heights)
    nodes = build_short_channel(pars, state, pars.rotor_aspects, 12)["stations"]
    if not case.swirl:
        stations = channel_station_balances(state, nodes)
        return stations.continuity_residual.abs().max()
    # Для закрученного потока при проверке входа СА2 принимаем r*cu=const.
    # Стандартная проверка неосевой ветви задаёт скорости до выбора площадей.
    areas = nodes.A.to_numpy()
    errors = []
    for i, st in [(0, a), (5, b)]:
        diameter = nodes.rtip.iloc[i] + nodes.rhub.iloc[i]
        cu = 0 if i == 0 else a["c2u"] * a["Dl"] / diameter
        ta = inv_h(h(st["T0"], AL) - cu**2 / 2, AL)
        pa = pressure_isentropic(st["T0"], ta, st["p0"], AL)
        g, T, p, ca = axial_inlet_station(dict(st, T0=ta, p0=pa), areas[i], cfg)
        errors.append(areas[i] * ca * p / (cfg.R * T) - g)
        for j, key in enumerate(("A1", "A1", "A2", "A_post"), 1):
            errors.append(g * (areas[i + j] / st[key] - 1))
    errors.append(b["G"] * (areas[-1] / state["nozzle"]["A"] - 1))
    return max(map(abs, errors))


def report(case, state):
    cfg = state["cfg"]
    n, D, _a1, _a2, _k1, _k2, q = state["geometry"]
    a, b = state["stages"]
    checks = balances(state)
    if not checks.passed.all():
        raise ValueError(checks[~checks.passed])
    residual = check_channel(state, case)
    if residual > 1e-8 or abs(state["power_W"] - C.target_W) > 0.001:
        raise ValueError("Нарушена неразрывность или мощность")
    work = a["Lt"] + b["Lt"]
    np.testing.assert_allclose(work, integral(b["Tstar"], a["T0"], AL), atol=1e-5, rtol=0)
    eta = work / head(a, b)
    if case.target and eta < 0.9 - 1e-8:
        raise ValueError("Цель не достигнута")
    data = {
        "case": case.name,
        "eta_tt_pct": eta * 100,
        "eta_shaft_pct": 100 * state["power_W"] / (state["m_fuel"] * C.Q_LHV),
        "fuel_kg_h": 3600 * state["m_fuel"],
        "air_kg_s": state["G"],
        "gas_kg_s": a["G"],
        "power_W": state["power_W"],
        "turbine_kW": (state["N1"] + state["N2"]) / 1000,
        "compressor_kW": state["Nk"] / 1000,
        "D_mm": D * 1000,
        "u_tip_m_s": m.pi * n * D / 60,
        "delta_equiv_mm": 1000 * cfg.delta_min,
        "q": q,
        "Hstar_kJ_kg": head(a, b) / 1000,
        "Lt_kJ_kg": work / 1000,
        "c2_last_m_s": b["c2"],
        "balances": len(checks),
        "mass_max_kg_s": residual,
    }
    for key in ("hl", "hc_eff", "hgap", "hdisc"):
        data[key + "_kJ_kg"] = (a[key] + b[key]) / 1000
    rows = []
    for j, s in enumerate((a, b), 1):
        rd = radial_stage(s, state["geometry"], cfg, "alpha_const", points=101)
        im, om = rd["inlet"], rd["outlet"]
        rho = hub_reaction(s, im.p.min())
        mach = max(im.M_c.max(), im.M_w.max(), om.M_w.max(), om.M_c.max())
        if not (
            rd["psi_required_max"] <= 1
            and rd["psi_required_min"] > 0
            and np.isfinite(om.psi_required).all()
            and max(abs(rd[k]) for k in ["mass_in_residual", "mass_out_residual"]) < 1e-8
            and abs(rd["mean_euler_residual"]) < 0.01
            and rd["euler_max_residual"] < 0.01
        ):
            raise ValueError("Не прошла радиальная проверка")
        if case.name != "0" and (
            mach >= 1
            or rho < 0.05
            or om.alpha.min() < (70 if j == 1 else 80) - 1e-7
            or om.alpha.max() > 90 + 1e-7
        ):
            raise ValueError("Отклонение после радиального уточнения")
        rows.append(
            {
                "case": case.name,
                "stage": j,
                "l_in_mm": s["l_c"] * 1000,
                "l_out_mm": s["l_l"] * 1000,
                "alpha1_deg": s["a1"],
                "alpha2_deg": s["a2"],
                "kappa": s["c2a"] / s["c1a"],
                "rho": s["rho"],
                "phi": s["phi"],
                "psi": s["psi"],
                "u2_c0": s["u2"] / m.sqrt(2 * s["H0"]),
                "c2u_m_s": s["c2u"],
                "Lt_kJ_kg": s["Lt"] / 1000,
                "eta_blade_pct": (s["Lt"] + s["hv"]) * 100 / s["H0"],
                "M_max": mach,
                "M_c1_max": im.M_c.max(),
                "M_w2_max": om.M_w.max(),
                "rho_hub": rho,
                "psi_min": rd["psi_required_min"],
                "psi_max": rd["psi_required_max"],
                "alpha2_min": om.alpha.min(),
                "alpha2_max": om.alpha.max(),
                "radial_mass_kg_s": max(abs(rd["mass_in_residual"]), abs(rd["mass_out_residual"])),
                "euler_max_J_kg": rd["euler_max_residual"],
            }
        )
    print(
        case.name,
        round(eta * 100, 4),
        round(data["eta_shaft_pct"], 4),
        round(data["fuel_kg_h"], 4),
        flush=True,
    )
    return data, rows


def main():
    current = settings(11.5, 22, 0.55, (0.22, 0.45), (1.08, 1.22), (0.95, 0.96))
    base, stages = report(Case("0"), solve_angle_pair(current, 11.5, 22))
    np.testing.assert_allclose(base["eta_tt_pct"], 70.20531, rtol=0, atol=0.00001)
    summary = [base]
    for case in CASES:
        x = optimize(case, SEEDS)
        row, parts = report(case, evaluate(x, case, verify=True))
        summary.append(row)
        stages.extend(parts)
    for name, rows in [("cases", summary), ("stages", stages)]:
        pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
