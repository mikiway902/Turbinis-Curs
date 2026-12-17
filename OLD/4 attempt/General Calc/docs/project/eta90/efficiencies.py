"""КПД для всех вариантов из cases.csv и stages.csv. Запуск python docs/project/eta90/efficiencies.py."""

import sys
from dataclasses import replace
from math import log
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from modules.config import DEFAULT_CONFIG
from modules.reference import GEOMETRY
from modules.thermo.cycle import cycle_at_flow
from modules.thermo.gas import ds, integral, isentropic_T, nozzle, upstream


def efficiencies(case, rows):
    """Пересчёт по высотам и треугольникам, без повторного запуска оптимизатора."""
    n = GEOMETRY[0]
    D = case.D_mm / 1000
    cfg = replace(
        DEFAULT_CONFIG,
        rho_stage1=rows.rho.iloc[0],
        rho_stage2=rows.rho.iloc[1],
        phi=tuple(rows.phi),
        psi=tuple(rows.psi),
        delta_min=case.delta_equiv_mm / 1000,
        delta_rel=DEFAULT_CONFIG.delta_rel * case.delta_equiv_mm / 0.5,
    )
    u = upstream(cfg)
    al = u["alpha"]
    back = cfg.pa * cfg.pback_ratio
    middle = u["p_g"] / (u["p_g"] / back) ** case.q
    geometry = (n, D, *rows.alpha1_deg, *rows.kappa, case.q)
    diameters = D - rows[["l_in_mm", "l_out_mm"]].to_numpy() / 1000
    state = cycle_at_flow(
        geometry,
        u,
        back,
        middle,
        case.air_kg_s,
        cfg,
        axial_exit=bool(rows.c2u_m_s.eq(0).all()),
        diameters=diameters,
    )
    a, b = state["stages"]
    noz = nozzle(b, state["G"], D, cfg, area=None)

    def poly(s, t):
        return ds(t["Tstar"], s["T0"], al) / (cfg.R * log(s["p0"] / t["pstar"]))

    def drop(p):
        return integral(isentropic_T(a["T0"], a["p0"], p, al, cfg), a["T0"], al)

    ht = drop(b["p2"])
    htt = drop(b["pstar"])
    work = a["Lt"] + b["Lt"]
    fuel_kW = state["m_fuel"] * cfg.Q_LHV / 1000
    shaft = state["power_W"] / 1000
    equiv = shaft + noz["net_thrust"] / 15
    tk_is = isentropic_T(cfg.Ta, u["p_in"], u["p_k"], cfg=cfg)
    result = {
        "case": case.case,
        "H_t_kJ_kg": ht / 1000,
        "H_tt_kJ_kg": htt / 1000,
        "L_t_kJ_kg": work / 1000,
        "fuel_kW": fuel_kW,
        "shaft_kW": shaft,
        "equiv_kW": equiv,
        "t_power_pct": 100 * work / ht,
        "t_blade_pct": 100 * (work + b["hv"]) / ht,
        "t_tt_pct": 100 * work / htt,
        "t_poly_pct": 100 * poly(a, b),
        "shaft_pct": 100 * shaft / fuel_kW,
        "equiv_pct": 100 * equiv / fuel_kW,
        "compressor_pct": 100 * integral(cfg.Ta, tk_is) / u["Lk"],
        "compressor_poly_pct": 100 * cfg.eta_pc,
        "mech_pct": 100 * cfg.eta_mech,
        "gear_pct": 100 * cfg.eta_gear,
        "burn_pct": 100 * cfg.eta_burn,
        "nozzle_kinetic_pct": 100 * cfg.phi_nozzle**2,
    }
    for idx, s in enumerate((a, b), 1):
        gap_work = s["Lu"] - s["hgap"]
        # Промежуточный η* со штрихом отнесён к тому же H0*, что и окончательный.
        metrics = {
            "u": s["Lu"] / s["H0"],
            "power_gap": gap_work / s["H0"],
            "blade_gap": (gap_work + s["hv"]) / s["H0"],
            "tt_gap": gap_work / s["Hstar"],
            "power": s["Lt"] / s["H0"],
            "blade": (s["Lt"] + s["hv"]) / s["H0"],
            "tt": s["Lt"] / s["Hstar"],
            "poly": poly(s, s),
            "sa_kinetic": s["phi"] ** 2,
            "rk_kinetic": s["psi"] ** 2,
        }
        result.update({f"s{idx}_{key}_pct": 100 * v for key, v in metrics.items()})
        np.testing.assert_allclose(s["eta_u_losses"], metrics["u"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            result[f"s{idx}_blade_pct"], rows.eta_blade_pct.iloc[idx - 1], atol=1e-6, rtol=0
        )
    np.testing.assert_allclose(
        [result["t_tt_pct"], result["shaft_pct"], shaft, work / 1000],
        [case.eta_tt_pct, case.eta_shaft_pct, 110, case.Lt_kJ_kg],
        atol=1e-6,
        rtol=0,
    )
    return result


def main():
    cases = pd.read_csv(HERE / "cases.csv", dtype={"case": str})
    stages = pd.read_csv(HERE / "stages.csv", dtype={"case": str})
    totals = pd.DataFrame(
        [efficiencies(c, stages[stages.case == c.case].sort_values("stage")) for c in cases.itertuples()]
    ).set_index("case")
    # Независимая сверка с сохранённой расчётной ведомостью основного варианта.
    base = pd.read_csv(ROOT / "export/CSV/stage_calculation.csv", index_col=0)
    for k, label in [("u", "ηu"), ("power", "ηт"), ("tt", "η*т")]:
        np.testing.assert_allclose(
            totals.loc["0", [f"s1_{k}_pct", f"s2_{k}_pct"]], base.loc[label] * 100, atol=1e-6, rtol=0
        )
    totals.to_csv(HERE / "efficiencies.csv", float_format="%.9g")
    print(totals.loc[["0", "E", "H", "J"]].T.round(5).to_string())


if __name__ == "__main__":
    main()
