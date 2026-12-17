"""Воспроизведение А20-14 для сравнения. Новый подбор находится в h16_selection."""

from dataclasses import replace
from math import log, pi

import numpy as np
import pandas as pd
from scipy.optimize import root

from .config import Config
from .design import Design
from .dxf.unit import unit_thickness_circle
from .geometry.cascade import profile_quality_reports
from .geometry.profiles import rotor_sections
from .geometry.vinogradov import main_sections
from .mechanics.materials import ZHS6K_DENSITY
from .selection import (
    channel_at_widths,
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from .thermo.cycle import channel_station_balances, cycle_at_flow, fixed_channel
from .thermo.gas import (
    balances,
    h,
    inv_h,
    nozzle,
    pressure_isentropic,
    radial_stage,
    upstream,
)
from .thermo.losses import drawing_schedule

COUNTS = {"СА1": 25, "РК1": 31, "СА2": 34, "РК2": 43}
# n, D наружный в м, α₁ обеих ступеней, отношения осевых скоростей, доля ln π.
GEOMETRY = (
    37100.0,
    0.19928454024122397,
    11.5,
    20.0,
    1.073368141441487,
    1.1699335214839226,
    0.5254192899248084,
)
CONFIG = Config(
    target_W=110000.0,
    pi_k=5.0,
    Tg=1250.0,
    Ta=288.0,
    pa=101300.0,
    eta_pc=0.86,
    eta_mech=0.9925,
    phi=(0.97, 0.97),
    psi=(0.96, 0.96),
    mu=0.90,
    delta_min=0.00025,
    Kn=2 * pi * ZHS6K_DENSITY / (3600 * (1 + log(2))) * 1e-6,
)


def axial(cfg, geometry):
    """Совместное решение по мощности, двум ψ и четырём высотам при c₂u=0."""
    cfg.validate()
    d, q = geometry[1], geometry[-1]
    up, pb = upstream(cfg), cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / pb) ** q

    def state(x):
        return cycle_at_flow(
            geometry,
            up,
            pb,
            p21,
            x[0],
            replace(cfg, rho_stage1=x[1], rho_stage2=x[2]),
            axial_exit=True,
            diameters=d - x[3:].reshape((2, 2)) / 1000,
        )

    def residual(x):
        t = state(x)
        heights = [s[k] * 1000 for s in t["stages"] for k in ("l_c", "l_l")]
        return np.r_[
            10 * (t["power_W"] / cfg.target_W - 1),
            10 * (np.array([s["psi"] for s in t["stages"]]) - cfg.psi),
            heights - x[3:],
        ]

    fit = root(residual, [0.57, 0.19, 0.33, 10, 14, 16, 20], tol=1e-11)
    np.testing.assert_allclose(fit.fun, 0, atol=1e-9)
    t = state(fit.x)
    t["cfg"].validate()
    t.update(
        nozzle=nozzle(t["stages"][-1], t["G"], d, cfg, area=None), exit_area_given=None
    )
    if not balances(t).passed.all():
        raise ValueError("Нарушен баланс режима")
    return t


def radial(t):
    rd = []
    for s in t["stages"]:
        r = radial_stage(s, t["geometry"], t["cfg"], "alpha_const")
        if not 0 < r["psi_required_min"] <= r["psi_required_max"] <= 1:
            raise ValueError("Проверить требуемый коэффициент скорости")
        cut = rotor_sections(r, s["delta"])
        # СА охватывает газовое кольцо, сечения РК заканчиваются под зазором.
        # Для векторов интерполируем компоненты на радиус пера, как на листе А20-14.
        for side, prefix in [("inlet", "in"), ("outlet", "out")]:
            flow = r[side]
            for field in ("ca", "cu", "u", "alpha", "c", "M_c"):
                cut[prefix + "_" + field] = np.interp(
                    cut[prefix + "_r"], flow.r, flow[field]
                )
        r["blade_sections"] = cut
        rd.append(r)
    return rd


def channel(t, widths):
    """Входы СА по неразрывности при тех же скоростях, что в балансе станций."""
    df = channel_at_widths(t, widths, 20)["stations"].copy()
    a, b = t["stages"]
    cfg = t["cfg"]
    ratio = cfg.mu * a["G"] / b["G"]
    for j, s, c, ca in [
        (0, a, 0.75 * a["c1a"], 0.75 * a["c1a"]),
        (5, b, ratio * a["c2"], ratio * a["c2a"]),
    ]:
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


def calculate(parameters, cfg=CONFIG, geometry=GEOMETRY, counts=COUNTS):
    t = axial(cfg, geometry)
    rd = radial(t)
    widths = np.array([parameters.loc[(name, 0), "bₐ, мм"] for name in COUNTS]) / 1000
    ch = channel(t, widths)
    reference = vinogradov_inputs(t, rd, ch, parameters, counts)
    sections = main_sections(reference, parameters)
    profiles = {}
    for key, sec in sections.items():
        p = measure_vinogradov_section(sec, reference[key])
        np.testing.assert_allclose(
            p["throat_angle_deg"], p["beta_out_actual_flow"], atol=1e-8, rtol=0.0
        )
        if key[0].endswith("2"):
            center, radius = unit_thickness_circle(p)
            p.update(
                thickness_circle_center=center / 1000,
                maximum_thickness_m=radius / 500,
                relative_max_thickness=radius / 500 / p["chord"],
            )
        profiles[key] = p
    stacking = stack_rotors(profiles)
    checks, taper = profile_quality_reports(profiles)
    for row in counts:
        direction = 1 if row.startswith("СА") else -1
        if not (
            direction * np.diff([profiles[row, j]["chord"] for j in range(5)]) > 0
        ).all():
            raise ValueError(f"{row}. Нарушено изменение хорды по высоте")
    if (
        not taper[
            [
                "Площади убывают",
                "Цель достигнута",
                "Входные кромки убывают",
                "Выходные кромки убывают",
            ]
        ]
        .all()
        .all()
    ):
        raise ValueError("Нарушена геометрия РК")
    if not (
        drawing_schedule(ch, profiles)["Мин. осевой зазор по профилям, мм"].iloc[:-1]
        > 0
    ).all():
        raise ValueError("Нарушен осевой зазор")
    trials = pd.DataFrame(
        [
            {
                "case": "А20-14",
                "rpm": geometry[0],
                "D_mm": 1000 * geometry[1],
                "alpha1_stage1_deg": geometry[2],
                "alpha1_stage2_deg": geometry[3],
                "kappa1": geometry[4],
                "kappa2": geometry[5],
                "q": geometry[6],
            }
        ]
    )
    result = Design(
        t, ch, rd, trials, dict(counts), sections, profiles, stacking, checks, taper
    )
    result.trials["height_and_alpha_ok"] = bool(result.requirements.passed.all())
    return result
