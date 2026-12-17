"""Проверка частоты N3. Запуск из General Calc: python docs/project/eta90/speed_n3.py.

При сохранении кольцевых площадей меняются параметры цикла и треугольники.
Это сравнение расчётных точек, без характеристики построенной лопаточной машины.
"""

from dataclasses import replace
from functools import lru_cache, partial
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
import rpm18 as r
import zhs6k as a
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
BASE = r.Plan("N3", mode="best")
N0 = 36750
D = r.s.D0


def fit_heights(p, x0):
    """Фиксированы D, n, зазор и высоты, варьируются расход, q, ρ1, ρ2, два отклонения."""
    x = x0.copy()
    x[9] = p.rpm[0] / 30000
    free = [0, 1, 2, 3, 10, 11]

    @lru_cache(maxsize=256)
    def trial(z):
        u = x.copy()
        u[free] = z
        try:
            return r.model(u, p)
        except (ValueError, RuntimeError, ArithmeticError):
            return 10, np.array([10.0]), np.full(27, -10.0)

    # Отклонение от оси за первой ступенью 7–16,8° на среднем диаметре.
    # Нижняя граница не даёт перейти на ветвь с обратным знаком закрутки у втулки.
    res = minimize(
        lambda v: trial(tuple(v))[0],
        x[free],
        bounds=[
            (0.43, 1.65),
            (0.29, 0.72),
            (0.06, 0.68),
            (0.07, 0.68),
            (0.35, 0.84),
            (0, 0.81),
        ],
        constraints=[
            {"type": t, "fun": lambda z, idx=i: trial(tuple(z))[idx]}
            for i, t in [(1, "eq"), (2, "ineq")]
        ],
        method="SLSQP",
        options={"ftol": 5e-10, "maxiter": 95},
    )
    _, eq, c = trial(tuple(res.x))
    if not res.success or abs(eq[0]) > 2e-9 or c.min() < -1e-8:
        raise ValueError((res.message, c.argmin(), c.min()))
    x[free] = res.x
    return x


def row(n, branch, base_x):
    diameter = D * N0 / n if branch == "tip" else D
    plan = replace(BASE, rpm=(n, n), dmin=diameter, dmax=diameter)
    x = fit_heights(plan, base_x) if branch == "ring" else r.fit(plan, [r.HOT, r.OPEN])
    t = r.model(x, plan, True)
    result, stages = r.gas_results(plan, t)
    np.testing.assert_allclose(
        [result["power_W"], result["delta_equiv_mm"], t["cfg"].pi_k],
        [110000, 0.5, 5],
        atol=1e-4,
        rtol=0,
    )
    if branch == "ring":
        np.testing.assert_allclose(x[4:8], base_x[4:8], atol=1e-9, rtol=0)
    data = {
        "branch": branch,
        "rpm": n,
        "D_mm": diameter * 1000,
        "tip_m_s": result["u_tip_m_s"],
        "eta_tt_pct": result["eta_tt_pct"],
        "eta_poly_pct": result["eta_poly_pct"],
        "eta_shaft_pct": result["eta_shaft_pct"],
        "power_W": t["power_W"],
        "balances": result["balances"],
        "air_kg_s": result["air_kg_s"],
    }
    for i, (st, info, load) in enumerate(
        zip(t["stages"], stages, r.blades(t), strict=True), 1
    ):
        blade, sigma, comb = a.blade_load(load)
        cool, hot = a.rotor_cases("calc", st, i, blade, sigma, comb)
        details = {
            "u_exit_m_s": st["u2"],
            "u_exit_over_c0": info["u2_c0"],
            "h_in_mm": st["l_c"] * 1000,
            "h_out_mm": st["l_l"] * 1000,
            "rho": st["rho"],
            "alpha1_deg": st["a1"],
            "alpha2_min_deg": info["alpha2_min"],
            "alpha2_max_deg": info["alpha2_max"],
            "M_max": info["M_max"],
            "T_upper_K": hot["T_K"],
            "T_p24_K": cool["T_K"],
            "tension_MPa": sigma,
            "bending_plus_tension_MPa": comb,
            "K_tension_hot": hot["K_tension"],
            "K_total_hot": hot["K_total"],
            "K_tension_p24": cool["K_tension"],
        }
        data.update({f"s{i}_{k}": v for k, v in details.items()})
    return data


def frozen(speed, density, reference):
    """Отдельная чувствительность на исходных температурах и геометрии диска 1."""
    ratio = (speed / N0) ** 2
    b = {
        "rho": density,
        "omega": pi * speed / 30,
        "R": reference.root_mm,
        "N": reference.force_N * (density / 8400) * ratio,
        "Z": reference.n_blades,
        "width": reference.width_mm,
    }
    req = (
        r.req
        if density == 8400
        else {
            "material": "ЖС6К",
            "life_hours": 1000,
            "curve_points": None,
            "disk_properties": partial(a.thermal_properties, flat=False),
            "required_margin": 1.2,
        }
    )
    d, _ = r.disk_case(r.disk, b, 750.0, reference.rim_K, 64, requirements=req)
    fine, _ = r.disk_case(r.disk, b, 750.0, reference.rim_K, 128, requirements=req)
    if abs(fine.peak_MPa.max() - d.peak_MPa.max()) > 0.25:
        raise ArithmeticError("Сходимость диска")
    blade_stress = reference.tension_MPa * (density / 8400) * ratio
    cap = d.allow_MPa.iloc[-1] if density == 8400 else a.strength_1000(reference.rim_K)
    return {
        "material": req["material"],
        "rpm": speed,
        "T_rim_K": reference.rim_K,
        "rim_MPa": d.peak_MPa.iloc[-1],
        "center_MPa": d.peak_MPa.iloc[0],
        "K_rim_LM": d.margin.iloc[-1],
        "tension_MPa": blade_stress,
        "K_tension": cap / blade_stress,
    }


def main():
    base_x = r.fit(BASE, [r.HOT])
    baseline = (
        pd.read_csv(HERE / "rpm18_strength.csv")
        .query("case=='N3' and stage==1 and model=='project'")
        .iloc[0]
    )
    frozen_rows = [
        frozen(n, density, baseline)
        for density in [8400, 8160]
        for n in [36750, 37100, 37500, 38000, 39000, 40000]
    ]
    np.testing.assert_allclose(
        frozen_rows[0]["K_rim_LM"], baseline.disk_k_known, atol=1e-7
    )
    estimates = []
    for branch, speeds in [
        ("ring", [36750, 37000, 37100, 37250]),
        ("resize", [36750, 37000, 37250, 37500]),
        ("tip", [38000, 40000]),
    ]:
        for n in speeds:
            record = row(n, branch, base_x)
            print(
                branch, n, record["eta_tt_pct"], record["s1_K_tension_hot"], flush=True
            )
            estimates.append(record)
    df = pd.DataFrame(estimates)
    ref = pd.read_csv(HERE / "rpm18_cases.csv").query("case=='N3'").iloc[0]
    np.testing.assert_allclose(
        df.loc[df.rpm == N0, "eta_tt_pct"], ref.eta_tt_pct, atol=1e-6, rtol=0
    )
    for name, table in [("rpm_sweep", df), ("rpm_frozen", pd.DataFrame(frozen_rows))]:
        table.to_csv(
            HERE / "audit_n3" / f"{name}.csv",
            encoding="utf-8-sig",
            index=False,
            float_format="%.11g",
        )


if __name__ == "__main__":
    main()
