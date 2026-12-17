"""Ведомости одного режима H16-49. Расчётные критерии отделены от ориентиров."""

import numpy as np
import pandas as pd

from ..book import DISK, _requirements, profile_report
from ..geometry.cascade import cascade_solidity_report, profile_quality_reports
from ..h16 import reference
from ..h16_selection import CASE
from ..mechanics.materials import ZHS6K_HANDBOOK, ZHS6K_RUPTURE_DATA
from ..selection import blade_count_pairs_report, optimal_pitch_report
from ..thermo.losses import drawing_schedule
from .exports import write_tables
from .h16 import diagnostics, summary
from .plots import plot_channel, plot_disks, plot_radials, plot_triangles
from .reports import profile_angle_table, strength_tables


def balances(m):
    t = m["state"]
    cfg = t["cfg"]
    rows = []

    def add(key, value, tolerance, unit):
        rows.append((key, value, tolerance, unit, abs(value) <= tolerance))

    add("Мощность за редуктором", t["power"] - cfg.target_W, 1e-5, "Вт")
    add(
        "Расход газа",
        t["G"] - t["air"] * cfg.air_burn * (1 + t["up"]["f"]),
        1e-9,
        "кг/с",
    )
    a, b = t["stages"]
    add("Передача T*", a["Tstar"] - b["T0"], 1.0e-7, "К")
    add("Передача p*", a["pnext"] - b["p0"], 1.0e-6, "Па")
    add(
        "Работа по полной температуре",
        t["Lt"] - t["cp"] * (cfg.Tg - b["Tstar"]),
        1.0e-5,
        "Дж/кг",
    )
    for i, s in enumerate(t["stages"], 1):
        for j in (1, 2):
            mass = s[f"A{j}"] * s[f"p{j}"] * s[f"c{j}a"] / (s["R"] * s[f"T{j}"])
            add(f"Ступень {i}, станция {j}", mass - t["G"], 1.0e-9, "кг/с")
        add(
            f"Энергия ступени {i}",
            s["H0"] - sum(s[k] for k in ("Lt", "hc_eff", "hl", "hv", "hgap", "hdisc")),
            1.0e-5,
            "Дж/кг",
        )
        add(f"Осевой выход РК{i}", s["c2u"], 1.0e-7, "м/с")
    add("Неразрывность на срезе сопла", t["nozzle"]["mass_residual"], 1.0e-9, "кг/с")
    add("Энергия сопла", t["nozzle"]["energy_residual"], 1.0e-5, "Дж/кг")
    return pd.DataFrame(
        rows, columns=["Проверка", "Невязка", "Допуск", "Единица", "passed"]
    )


def audit(m):
    table = m["table"].set_index(["row", "section"])
    ref = reference().reindex(table.index)
    rows = []
    for key, label in (
        ("chord_mm", "Хорда CDW, мм"),
        ("gamma_deg", "Установка CDW, °"),
        ("in_deg", "Угол входа, °"),
        ("out_deg", "Угол выхода, °"),
        ("axial_mm", "Осевая ширина, мм"),
        ("area_mm2", "F, мм²"),
        ("dmax_mm", "Dmax, мм"),
        ("pitch_mm", "Шаг, мм"),
        ("z", "Z"),
    ):
        error = np.max(abs(table[key].to_numpy() - ref[label].to_numpy()))
        rows.append((label, error, 1.0e-8))
    for i in (1, 2):
        a = table.loc[f"РК{i}"].area_mm2.to_numpy()
        rows.append(
            (
                f"Закон площадей РК{i}",
                max(abs(a / a[0] - np.linspace(1.0, 0.5, 5))),
                1.0e-8,
            )
        )
    df = pd.DataFrame(rows, columns=["Параметр", "max_abs", "tolerance"])
    return df.assign(passed=df.max_abs <= df.tolerance)


def gas_stations(t):
    cfg = t["cfg"]
    up = t["up"]
    z = t["nozzle"]
    rows = [
        ("Вход ЦБК", t["air"], cfg.Ta, up["p_in"], None, None, None, None),
        ("Выход ЦБК", t["air"], up["Tk"], up["p_k"], None, None, None, None),
    ]
    for i, s in enumerate(t["stages"], 1):
        rows.append((f"Вход СА{i}", t["G"], s["T0"], s["p0"], None, None, None, None))
        for j, name in [(1, f"Выход СА{i}"), (2, f"Кромка РК{i}")]:
            rows.append(
                (
                    name,
                    t["G"],
                    None,
                    None,
                    s[f"T{j}"],
                    s[f"p{j}"],
                    s[f"c{j}a"],
                    s[f"A{j}"],
                )
            )
        rows.append(
            (
                f"За РК{i}, 2+",
                t["G"],
                s["Tstar"],
                s["pstar"],
                s["Tpost"],
                s["p2"],
                s["c2a"],
                s["A2"] * s["Tpost"] / s["T2"],
            )
        )
    rows.append(
        ("Срез сопла", z["G"], z["T0"], z["p0"], z["Te"], z["pe"], z["c"], z["A"])
    )
    return pd.DataFrame(
        rows,
        columns=["station", "G_kg_s", "T0_K", "p0_Pa", "T_K", "p_Pa", "ca_m_s", "A_m2"],
    )


def export_tables(m, output):
    t, pr, ch = m["state"], m["profiles"], m["channel"]
    life = m["life"]
    mode = summary({CASE: m}).assign(
        gap_mm=t["cfg"].delta_min * 1000, geometry_id=m["signature"]
    )
    diag = diagnostics({CASE: m})
    req, _ = _requirements("ЖС6К")
    details, control, five = strength_tables(t, pr, {"rotor_results": m["rotors"]}, req)
    # На торце металла над пером нет нагрузки. Не выдаём интеграл по перу за полное кольцо.
    control = control.drop(columns=[c for c in control if "кольц" in c])
    quality, taper = profile_quality_reports(pr)
    solidity, counts = cascade_solidity_report(pr)
    stages = diag.drop(columns=["alpha"])

    def joined(key):
        return pd.concat(
            [rd[key].assign(Ступень=i) for i, rd in enumerate(m["radials"], 1)],
            ignore_index=True,
        )

    sections = joined("blade_sections")
    angles = []
    for i, rd in enumerate(m["radials"], 1):
        for j, label in enumerate(
            ["Втулочный", "25 %", "Средний", "75 %", "Периферийный"]
        ):
            sa, rk = pr[f"СА{i}", j], pr[f"РК{i}", j]
            angles.append(
                [
                    i,
                    label,
                    sa["radius"] * 1000,
                    rk["radius"] * 1000,
                    sa["beta_in_flow"],
                    sa["beta_out_actual_flow"],
                    rk["beta_in_flow"],
                    rk["beta_out_actual_flow"],
                    sa["beta_in_metal"],
                    sa["beta_out_metal"],
                    rk["beta_in_metal"],
                    rk["beta_out_metal"],
                ]
            )
    at = pd.DataFrame(
        angles,
        columns=[
            "Ступень",
            "Радиус",
            "r₁, мм",
            "r₂, мм",
            "α₀, °",
            "α₁, °",
            "β₁, °",
            "β₂, °",
            "α₀л, °",
            "α₁л, °",
            "β₁л, °",
            "β₂л, °",
        ],
    )
    deviations = at.iloc[:, :4].copy()
    for name in ("α₀", "α₁", "β₁", "β₂"):
        deviations[name + " металл минус поток, °"] = (
            at[name + "л, °"] - at[name + ", °"]
        )
    summary_row = mode.assign(
        **t["up"], nozzle_area_m2=t["nozzle"]["A"], nozzle_m_s=t["nozzle"]["c"]
    )
    profile = profile_report(pr, t["cfg"])
    limits = m["table"][
        ["row", "section", "back_deg", "te_throat", "throat_error_deg", "pitch_ratio"]
    ].copy()
    limits["back_5_15"] = limits.back_deg.between(5, 15)
    data = {
        "mode": mode,
        "nominal_summary": summary_row,
        "stage_calculation": stages,
        "gas_stations": gas_stations(t),
        "balances": balances(m),
        "independent_checks": audit(m),
        "project_checks": m["checks"],
        "meridional_contour": ch["contour"],
        "meridional_nodes": ch["stations"],
        "blade_rows": drawing_schedule(ch, pr).reset_index(),
        "profile_inputs": m["design"].reset_index(),
        "profiles": profile,
        "profile_checks": quality,
        "profile_angles": profile_angle_table(pr),
        "blade_stacking": m["stacking"],
        "rotor_taper": taper,
        "cascade_solidity": solidity,
        "blade_count_check": counts,
        "blade_count_pairs": blade_count_pairs_report(m["counts"]),
        "optimal_pitch": optimal_pitch_report(pr),
        "losses": diag[
            [
                "stage",
                "phi",
                "psi",
                "H0",
                "hc_eff",
                "hl",
                "hv",
                "hgap",
                "hdisc",
                "Lt",
                "energy_error_J_kg",
            ]
        ],
        "loss_sections": limits,
        "book_ranges": limits.assign(alpha_I_deg=t["stages"][0]["a1"]),
        "radial_sections": sections,
        "radial_checks": diag[
            ["stage", "mass_error_pct", "rho_hub", "M1_max", "psi_min", "psi_max"]
        ],
        "radial_inlet_distribution": joined("inlet"),
        "radial_outlet_distribution": joined("outlet"),
        "gas_ring_sections": joined("sections"),
        "stage_angles_by_radius": at,
        "deviation_angles_by_radius": deviations,
        "rotor_exit_by_radius": sections.filter(regex="^(Ступень|mass_fraction|out_)"),
        "strength": life["zones"],
        "ukr_blades": life["zones"].loc[life["zones"].zone.str.startswith("Корень")],
        "ukr_sections": life["sections"],
        "ukr_disks": life["disks"],
        "ukr_disk_fields": life["field"],
        "ukr_bolts": life["bolts"],
        "ukr_thermal": life["disks"][
            [
                "rotor",
                "T_center_K",
                "T_rim_K",
                "rim_source",
                "rim_K_LM",
                "cold_required_MPa",
            ]
        ],
        "bolt_shear": life["bolts"],
        "disk_summary": life["disks"],
        "disk_stresses": pd.concat(m["disk_tables"].values()),
        "disk_variants": pd.concat(m["disk_variants"]),
        "disk_verification": m["disk_checks"],
        "blisk_blades": pd.concat([b["data"] for b in m["blades"].values()]),
        "blade_loads": m["loads"],
        "rotor_tension_trapezoids": five,
        "rotor_strength_checks": control,
        "material_rupture_data_ZHS6K": ZHS6K_RUPTURE_DATA,
        "material_rupture_data": pd.DataFrame(
            ZHS6K_HANDBOOK, columns=["T_K", "yield_MPa", "100h_MPa", "1000h_MPa"]
        ),
        "resource_lm": pd.DataFrame(
            req["curve_points"], columns=["P_1000", "stress_MPa"]
        ),
        "sections": m["table"],
        "channel": ch["blade_rows"],
    }
    for key, stem in zip(
        (
            "geometry_table",
            "chebyshev_table",
            "ordinates_table",
            "section_table",
            "points_table",
            "span",
        ),
        (
            "section_properties",
            "chebyshev_check",
            "chebyshev_ordinates",
            "loads_and_stresses",
            "control_point_stresses",
            "strength_span",
        ),
        strict=True,
    ):
        data["rotor_" + stem] = details[key]
    for key in ("balances", "independent_checks", "project_checks"):
        if not data[key].passed.all():
            raise ValueError(data[key].loc[~data[key].passed])
    write_tables(output.csv, {k + ".csv": v for k, v in data.items()}, precision=13)
    return data


def plots(m, output):
    import matplotlib.pyplot as plt

    for func, args, key in (
        (plot_radials, (m["radials"],), "angles"),
        (plot_triangles, (m["radials"], m["state"]["n"]), "triangles"),
        (plot_channel, (m["channel"],), "meridional"),
    ):
        func(*args)
        plt.gcf().savefig(output.png / (key + ".png"), dpi=165, bbox_inches="tight")
        plt.close()
    plot_disks(DISK, m["disk_tables"], m["disk_variants"], output)
    plt.close()
