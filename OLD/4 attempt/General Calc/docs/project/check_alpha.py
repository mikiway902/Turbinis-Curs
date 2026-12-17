"""Проверка α₁ = const. Из General Calc выполнить python -m docs.project.check_alpha."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from modules.book import PROFILE_INPUT, ROWS, cycle
from modules.dxf.profiles import edge_chord, profile_metal_edges
from modules.efficiency import metrics
from modules.selection import channel_at_widths
from modules.thermo.cycle import cycle_at_flow, solve_fixed_rings
from modules.thermo.gas import balances, nozzle, radial_stage

from .check_angles import check_case, neck, tip_widths, write_table

WIDTHS = np.array([row.width_mm[0] for row in ROWS.values()]) / 1000
HEIGHTS = (17.25, 19.35, 19.60, 22.20)
EXITS = (84.08, 85.42)
TRIAL = {
    **ROWS,
    "РК1": replace(ROWS["РК1"], width_mm=(10, 7.88), incidence_deg=(10, 0)),
    "РК2": replace(
        ROWS["РК2"],
        width_mm=(12.5, 10.2, 8.6),
        inlet_wedge_deg=(10, 45, 41),
        incidence_deg=(2, 0, -4),
        outlet_wedge_deg=(4, 2, 2),
    ),
}


def solve(base, heights=HEIGHTS, exits=EXITS):
    rpm, d, *_, q = base["geometry"]
    return solve_fixed_rings(
        base["cfg"], diameter_m=d, rpm=rpm, q=q, heights_m=np.array(heights) / 1000, exits=exits
    )


def complete(t):
    t.update(
        nozzle=nozzle(t["stages"][-1], t["G"], t["geometry"][1], t["cfg"], area=None), exit_area_given=None
    )
    if not balances(t).passed.all():
        raise ValueError("Нарушен баланс цикла")
    return t


def axial_case(base):
    """Отдельный предельный случай с поправкой полного давления при расчёте по высоте."""
    t = solve(base, (17, 19.1, 19.5, 22), (90, 90))
    a, b = t["stages"]
    axial = cycle_at_flow(
        t["geometry"],
        t["upstream"],
        t["p_back"],
        a["p2"],
        t["G"],
        t["cfg"],
        axial_exit=True,
        diameters=[(s["Dc"], s["Dl"]) for s in (a, b)],
    )
    np.testing.assert_allclose([s["psi"] for s in axial["stages"]], t["cfg"].psi, atol=1e-10, rtol=0)
    return complete(axial)


def radial_limits(t, points=401):
    for s in t["stages"]:
        r = radial_stage(s, t["geometry"], t["cfg"], "alpha_const", points=points)
        inlet, out = r["inlet"], r["outlet"]
        np.testing.assert_allclose(np.degrees(np.arctan2(inlet.ca, inlet.cu)), s["a1"], atol=1e-9, rtol=0)
        factor = inlet.r ** (np.cos(np.radians(s["a1"])) ** 2)
        for velocity in (inlet.ca, inlet.cu):
            product = factor * velocity
            np.testing.assert_allclose(product, product.iloc[0], rtol=1e-10)
        yield {
            "Мин. α₂ по радиусу, °": out.alpha.min(),
            "Макс. α₂ по радиусу, °": out.alpha.max(),
            "Поправка p* СА, %": r["pressure_change_pct"],
            "Макс. M₁": inlet.M_c.max(),
        }


def profiles(base):
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    if not design.index.is_unique:
        raise ValueError("Повторяются ключи сечений")
    trial = solve(base)
    if metrics(trial)["eta_tt_pct"] < metrics(base)["eta_tt_pct"]:
        raise ValueError("КПД снизился")
    axial_rows = {**ROWS, "РК2": replace(TRIAL["РК2"], width_mm=(12.5, 10.2, 8.5), incidence_deg=(2, 0, -1))}
    comparison, sections = [], []
    cases = [("BOOK90", base, ROWS), ("Подбор", trial, TRIAL), ("Осевой выход", axial_case(base), axial_rows)]
    increased = list(radial_limits(solve(base, exits=np.array(EXITS) + 0.01)))
    for label, t, rows in cases:
        results, report, blades, _ = check_case(label, t, design, rows=rows)
        if t is trial:
            write_table(list(tip_widths(blades)), "Установка после подбора.csv")
        for i, (result, limit) in enumerate(zip(results, radial_limits(t), strict=True)):
            if t is trial:
                higher = increased[i]["Макс. α₂ по радиусу, °"]
                if not limit["Макс. α₂ по радиусу, °"] < 90 < higher:
                    raise ValueError("Проверить верхнюю границу α₂")
                result["Макс. α₂ при +0,01° на обеих ступенях, °"] = higher
            comparison.append({**result, **limit, "Потери зазора, кДж/кг": metrics(t)["hgap_kJ_kg"]})
        for row in report.to_dict("records"):
            blade = blades[row["Венец"], row["Сечение"]]
            gamma = edge_chord(profile_metal_edges(blade)[0])[1]
            sections.append(
                {
                    "Вариант": label,
                    **row,
                    "Установка по концам средней линии, °": gamma,
                    "Положение максимума толщины, % bа": 100
                    * blade["thickness_circle_center"][0]
                    / blade["bax"],
                    "Местное сужение тела РК, мм": neck(blade["vinogradov_section"])
                    if row["Венец"].startswith("РК")
                    else np.nan,
                }
            )
    write_table(comparison, "Сравнение.csv")
    write_table(sections, "Сечения.csv")


def max_angles(base, pair, q, *, exit_deg=89.99, diagnostic=False):
    """Одномерный поиск при заданных α₁. В диагностике снимается только ограничение перехода."""
    rpm, d, *_, q0 = base["geometry"]
    up, pb, cfg = base["upstream"], base["p_back"], base["cfg"]
    x = channel_at_widths(base, WIDTHS, 12)["stations"].set_index("station").x
    length = x["Выход СА2"] - x["После потерь РК1, 2+"]
    slope = np.tan(np.radians(12))
    limit = length * slope

    def state(params):
        air, split, r1, r2, *_ = params
        case = replace(cfg, rho_stage1=r1, rho_stage2=r2)
        geom = (rpm, d, *pair, *params[8:], split)
        p21 = up["p_g"] / (up["p_g"] / pb) ** split
        return cycle_at_flow(
            geom,
            up,
            pb,
            p21,
            air,
            case,
            axial_exit=False,
            diameters=d - 0.02 * np.reshape(params[4:8], (2, 2)),
        )

    @lru_cache(maxsize=256)
    def residuals(params):
        t = state(params)
        a, b = t["stages"]
        heights = np.array([s[k] for s in (a, b) for k in ("l_c", "l_l")])
        eq = np.r_[
            t["power_W"] / cfg.target_W - 1,
            heights / 0.02 - params[4:8],
            (a["a2"] - exit_deg) / 20,
            (b["a2"] - exit_deg) / 20,
        ]
        post = d / 2 - np.sqrt((d / 2) ** 2 - a["A_post"] / np.pi)
        growth = heights[2] - post
        opening = heights[1::2] - heights[::2]
        bounds = np.r_[opening, WIDTHS[1::2] * slope - opening]
        if diagnostic:
            # При 25° возможен недостаток высоты СА2, при равных углах — избыток.
            objective = 1000 * growth * (-1 if pair[1] == 25 else 1)
        else:
            bounds = np.r_[bounds, growth, limit - growth]
            objective = -metrics(t)["eta_tt_pct"]
        return objective, eq, bounds / 0.02, growth

    if q is None:
        seed = [0.56, q0, 0.28, 0.36, 0.83, 0.92, 1, 1.07, 1.08, 1.14]
    elif pair[1] == 25:
        seed = [0.60, q, 0.35, 0.37, 0.45, 0.5, 0.5, 0.64, 1.14, 1.08]
    else:
        seed = [0.60, q, 0.32, 0.32, 0.45, 0.6, 0.77, 0.94, 1.06, 1.08]
    bounds = (
        [(0.4, 1), (0.33, 0.65) if q is None else (q, q), (0.08, 0.6), (0.08, 0.65)]
        + [(0.12, 1.8)] * 4
        + [(0.65, 1.5)] * 2
    )
    fit = minimize(
        lambda v: residuals(tuple(v))[0],
        seed,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": lambda v: residuals(tuple(v))[1]},
            {"type": "ineq", "fun": lambda v: residuals(tuple(v))[2]},
        ],
        options={"maxiter": 100, "ftol": 1e-11},
    )
    _, err, lim, growth = residuals(tuple(fit.x))
    if not fit.success or max(abs(err)) > 1e-8 or min(lim) < -1e-8:
        raise ValueError(f"{pair}, q={q}. Подбор не сошёлся. {fit.message}")
    t = complete(state(fit.x))
    m = metrics(t)
    a, b = t["stages"]
    result = {
        "Задача": "Проверка перехода" if diagnostic else "Подбор q и высот" if q is None else "Подбор высот",
        "α₁ СА1, °": a["a1"],
        "α₁ СА2, °": b["a1"],
        "α₂ обеих ступеней, °": exit_deg,
        "q": fit.x[1],
        "β₂ РК1, °": a["beta2"],
        "β₂ РК2, °": b["beta2"],
        "Мощность, кВт": m["power_kW"],
        "Полный КПД, %": m["eta_tt_pct"],
        "Потери зазора, кДж/кг": m["hgap_kJ_kg"],
        "Потери дисков, кДж/кг": m["hdisc_kJ_kg"],
        "Скорость на выходе, м/с": m["ct_m_s"],
        "Δh от 2+ до выхода СА2, мм": 1000 * growth,
        "Предел Δh, мм": 1000 * limit,
        **dict(zip((f"Высота {key}, мм" for key in ROWS), fit.x[4:8] * 20, strict=True)),
    }
    if diagnostic:
        result["Проверка"] = "Переход вне границ" if not 0 <= growth <= limit else "В пределах перехода"
    else:
        try:
            channel_at_widths(t, WIDTHS, 12)
            limits = list(radial_limits(t, points=101))
            result["Макс. M₁"] = max(r["Макс. M₁"] for r in limits)
            result["Макс. α₂, °"] = max(r["Макс. α₂ по радиусу, °"] for r in limits)
            result["Проверка"] = (
                "α₂ достигает 90° или выше" if result["Макс. α₂, °"] >= 90 else "По высоте α₂ < 90°"
            )
        except ValueError as exc:
            result["Проверка"] = str(exc)
    return result


def sweep(base):
    q0 = base["geometry"][-1]
    cases = [
        max_angles(base, pair, q0, exit_deg=90, diagnostic=True)
        for pair in [(11, 11), (12, 12), (14, 14), (12, 25)]
    ]
    cases.extend(
        max_angles(base, pair, None) for pair in [(11, 11), (12, 12), (14, 14), (12, 25), (14, 25), (20, 25)]
    )
    cases.extend(
        max_angles(base, pair, q, exit_deg=90)
        for pair, q in [((12, 25), 0.54), ((14, 25), q0), ((20, 25), q0)]
    )
    write_table(cases, "Максимумы.csv")


if __name__ == "__main__":
    base = cycle()
    sweep(base)
    profiles(base)
