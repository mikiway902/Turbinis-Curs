"""Расчётные ведомости H16."""

import pandas as pd

from ..h16 import compare, reference, target_angles


def summary(results):
    goal = target_angles(reference())
    rows = []
    for label, result in results.items():
        t = result["state"]
        cfg = t["cfg"]
        table = result["table"]
        rows.append(
            dict(
                case=label,
                **compare(t, goal),
                eta_ts_pct=100 * t["ets"],
                eta_pc=cfg.eta_pc,
                air_kg_s=t["air"],
                fuel_kg_h=t["air"] * cfg.air_burn * t["up"]["f"] * 3600,
                cp=t["cp"],
                Htt_kJ_kg=t["Htt"] / 1000,
                Lt_kJ_kg=t["Lt"] / 1000,
                max_gamma_deg=table.gamma_delta.abs().max(),
                max_chord_mm=table.chord_delta.abs().max(),
                mass_error_pct=max(abs(rad["residual"]) for rad in result["radials"])
                * 100,
            )
        )
    return pd.DataFrame(rows).sort_values("rms_deg", ignore_index=True)


def diagnostics(results):
    data = []
    for label, result in results.items():
        for i, (s, rad) in enumerate(
            zip(result["state"]["stages"], result["radials"], strict=True), 1
        ):
            pressure = rad["inlet"]
            psi = rad["blade_sections"].psi_required
            remaining = s["H0"] - sum(
                s[k] for k in ("Lt", "hc_eff", "hl", "hv", "hgap", "hdisc")
            )
            data.append(
                dict(
                    case=label,
                    stage=i,
                    **s,
                    energy_error_J_kg=remaining,
                    mass_error_pct=100 * rad["residual"],
                    M1_max=pressure.M.max(),
                    rho_hub=pressure.rho.min(),
                    psi_min=psi.min(),
                    psi_max=psi.max(),
                    alpha_shortfall_deg=max(0.0, 11 - s["a1"]),
                )
            )
    return pd.DataFrame(data)
