"""Подбор КПД двух ступеней на основе R37100. Из General Calc запустить
python docs/project/eta90/midpoints.py. Чертежи и исходный режим не меняются.
"""

from dataclasses import replace
from math import log, pi
from pathlib import Path

import numpy as np
import pandas as pd
import recalc_37100 as ref
from scipy.optimize import brentq, least_squares

# isort: split
from modules.config import DEFAULT_CONFIG
from modules.efficiency import metrics
from modules.thermo.cycle import axial_inlet_station, cycle_at_flow
from modules.thermo.gas import (
    balances,
    ds,
    h,
    integral,
    inv_h,
    isentropic_T,
    nozzle,
    pressure_isentropic,
    sound,
    upstream,
)

OUT = Path(__file__).resolve().parents[3] / "export/CSV/ETA916"
# Геометрия и углы выхода приняты по R37100/stage_checks, q по R37100/summary.
HEIGHTS = np.array([18.0, 20.136851431, 20.907065981, 23.797422107]) / 1000
D = ref.r.s.D0
Q = 0.48242813094
EXIT = np.array([81.969486139, 81.9])
BASE = replace(DEFAULT_CONFIG, phi=(0.97, 0.97), psi=(0.96, 0.96), Kn=ref.r.KN)
MID = replace(BASE, eta_pc=0.86, eta_mech=0.9925)
# Михальцев, Моляков, «Расчёт параметров цикла», с. 7, 9, 25.
# Для отдельных ступеней — «Теория и проектирование газовой турбины», ч. 1, с. 45.
LIMITS = {
    "eta_tt_pct": ("Турбина по полным параметрам", 87.0, 93.0),
    "eta_blade_pct": ("Лопаточный всей турбины", 88.0, 95.0),
    "eta_poly_pct": ("Политропический турбины", 90.0, 91.0),
    "blade1_pct": ("Лопаточный I ступени", 88.0, 92.0),
    "blade2_pct": ("Лопаточный II ступени", 88.0, 92.0),
    "compressor_pct": ("ЦБК по полным параметрам", 75.0, 83.0),
    "compressor_poly_pct": ("Политропический ЦБК", 85.0, 87.0),
    "mech_pct": ("Механический по мощности турбины", 99.0, 99.5),
    "gear_pct": ("Редуктор ТВД", 97.0, 99.0),
}


def solve(cfg=MID, *, gap_mm=None, target=None, q=Q, exits=EXIT, heights_m=HEIGHTS, rpm=ref.RPM):
    """Фиксированы четыре высоты и два угла выхода. Ищем расход,
    реактивности, углы СА и отношения осевых скоростей. В обратной задаче
    восьмая неизвестная масштабирует только потери от перетекания.
    """
    if (gap_mm is None) == (target is None):
        raise ValueError("Нужно задать либо потери в зазоре, либо цель по КПД")
    up = upstream(cfg)
    pb = cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / pb) ** q

    def state(x):
        air, r1, r2, a1, a2, k1, k2 = x[:7]
        factor = x[7] if target else gap_mm / (1000 * cfg.delta_min)
        case = replace(
            cfg,
            rho_stage1=r1,
            rho_stage2=r2,
            delta_min=cfg.delta_min * factor,
            delta_rel=cfg.delta_rel * factor,
        )
        geom = (rpm, D, a1, a2, k1, k2, q)
        return cycle_at_flow(
            geom, up, pb, p21, air, case, axial_exit=False, diameters=(D - heights_m).reshape(2, 2)
        )

    def residual(x):
        t = state(x)
        stages = t["stages"]
        heights = np.array([s[k] for s in stages for k in ("l_c", "l_l")])
        angles = np.array([s["a2"] for s in stages])
        err = np.r_[t["power_W"] / cfg.target_W - 1, heights / heights_m - 1, (angles - exits) / 20]
        if target:
            key, goal = target
            err = np.r_[err, (metrics(t)[key] - goal) / 10]
        return err

    count = 8 if target else 7
    fit = least_squares(
        residual,
        [0.57, 0.286, 0.347, 5.9, 9.95, 1.074, 1.115, 0.5][:count],
        bounds=(
            [0.4, 0.02, 0.02, 4, 4, 0.65, 0.65, 0][:count],
            [1.6, 0.68, 0.68, 30, 30, 1.5, 1.5, 1][:count],
        ),
        xtol=1e-12,
        gtol=1e-12,
        ftol=1e-12,
    )
    if not fit.success or np.max(np.abs(fit.fun)) > 1.0e-9:
        raise ValueError(f"Нет решения в заданных пределах, невязки {fit.fun}")
    t = state(fit.x)
    t["cfg"].validate()
    t.update(nozzle=nozzle(t["stages"][-1], t["G"], D, t["cfg"], area=None), exit_area_given=None)
    if not balances(t).passed.all():
        raise ValueError("Нарушен баланс цикла")
    return t


def evaluate(name, t):
    cfg = t["cfg"]
    up = t["upstream"]
    m = metrics(t)
    ideal = isentropic_T(cfg.Ta, up["p_in"], up["p_k"], cfg=cfg)
    m.update(
        case=name,
        compressor_pct=100 * integral(cfg.Ta, ideal) / up["Lk"],
        compressor_poly_pct=100 * cfg.eta_pc,
        gear_pct=100 * cfg.eta_gear,
        mech_pct=100 * cfg.eta_mech,
        burn_pct=100 * cfg.eta_burn,
        nozzle_kinetic_pct=100 * cfg.phi_nozzle**2,
        gap_equiv_mm=1000 * cfg.delta_min,
        gap_reduction_pct=100 * (1 - cfg.delta_min / BASE.delta_min),
        q=t["geometry"][-1],
        eta_equiv_pct=100
        * (t["power_W"] + 1000 * t["nozzle"]["net_thrust"] / 15)
        / (t["m_fuel"] * cfg.Q_LHV),
    )
    rows = []
    for i, s in enumerate(t["stages"], 1):
        gap_work = s["Lu"] - s["hgap"]
        m[f"blade{i}_pct"] = 100 * (s["Lt"] + s["hv"]) / s["H0"]
        rows.append(
            {
                "case": name,
                "stage": i,
                "alpha1": s["a1"],
                "alpha2": s["a2"],
                "rho": s["rho"],
                "phi": s["phi"],
                "psi": s["psi"],
                "u2_c0": s["u2"] / np.sqrt(2 * s["H0"]),
                "Ht_kJ_kg": s["H0"] / 1e3,
                "Lt_kJ_kg": s["Lt"] / 1e3,
                "gap_kJ_kg": s["hgap"] / 1e3,
                "disc_kJ_kg": s["hdisc"] / 1e3,
                "u_pct": 100 * s["Lu"] / s["H0"],
                "power_gap_pct": 100 * gap_work / s["H0"],
                "blade_gap_pct": 100 * (gap_work + s["hv"]) / s["H0"],
                "tt_gap_pct": 100 * gap_work / s["Hstar"],
                "power_pct": 100 * s["Lt"] / s["H0"],
                "tt_pct": 100 * s["Lt"] / s["Hstar"],
                "blade_pct": m[f"blade{i}_pct"],
                "poly_pct": 100
                * ds(s["Tstar"], s["T0"], s["alpha"])
                / (cfg.R * log(s["p0"] / s["pstar"])),
                "sa_kinetic_pct": 100 * s["phi"] ** 2,
                "rk_kinetic_pct": 100 * s["psi"] ** 2,
            }
        )
    m["in_ranges"] = all(lo - 1e-7 <= m[k] <= hi + 1e-7 for k, (_, lo, hi) in LIMITS.items())
    return m, rows


def channel_data(t, width_mm):
    a, b = t["stages"]
    _, _, a1, a2, k1, k2, q = t["geometry"]
    cfg = t["cfg"]
    settings = ref.r.s.settings(a1, a2, q, (a["rho"], b["rho"]), (k1, k2), cfg.phi, cfg)
    return ref.r.build_short_channel(settings, t, (a["l_l"] * 1000 / width_mm, 1.75), 12)


def inlet_angles(t, rd, ch, i):
    """Перенос r·cu и согласование расхода СА по пяти линиям тока.
    При изменении КПД компрессора меняется избыток воздуха.
    """
    if i == 1:
        return np.full(5, 90.0)
    s = t["stages"][1]
    node = ch["stations"].iloc[5]
    flow = rd[0]["sections"]
    frac = flow.mass_fraction.to_numpy()
    rin = np.sqrt(node.rhub**2 + node.A * frac / pi)
    sw = (flow.out_cu * flow.out_r).to_numpy() / rin
    ax = flow.out_ca.to_numpy()
    al = s["alpha"]
    R = t["cfg"].R

    def flux(u, v):
        T = brentq(lambda temp: integral(temp, s["T0"], al) - (u**2 + v**2) / 2, 200, s["T0"])
        return u * s["p0"] * np.exp(ds(s["T0"], T, al) / R) / (R * T)

    def residual(k):
        return (
            node.A * np.trapezoid([flux(x, y) for x, y in zip(k * ax, sw, strict=True)], frac) - s["G"]
        )

    scale = brentq(residual, 0.6, 1.3)
    np.testing.assert_allclose(residual(scale), 0.0, atol=1.0e-9)
    return np.degrees(np.arctan2(ax * scale, sw))


def sections(t, rd, ch, counts):
    old, orig, design = ref.r.original()
    refs = ref.vinogradov_inputs(t, rd, ch, design, counts)
    for i in (1, 2):
        for j, angle in enumerate(inlet_angles(t, rd, ch, i)):
            refs[f"СА{i}", j]["beta_in_flow"] = angle
    for key, spec in refs.items():
        name, j = key
        area = None
        if name.startswith("РК"):
            k = int(name[-1]) - 1
            area = orig[key]["area"] * (t["stages"][k]["l_l"] / old["stages"][k]["l_l"]) ** 2
        yield key, spec, design.loc[key], area


# Два независимых комплекта профилей для разных расчётных точек.
NEW_HEIGHTS = np.array([18.0, 19.85, 20.907065981, 23.797422107]) / 1000
COUNTS = {"СА1": 22, "РК1": 65, "СА2": 31, "РК2": 41}


def detailed(name, t):
    rd = ref.r.radial(t)
    ch = channel_data(t, 9.0)
    profiles = {
        key: ref.section(key, spec, inp, area) for key, spec, inp, area in sections(t, rd, ch, COUNTS)
    }
    return audit_design(name, t, rd, ch, profiles)


def audit_design(name, t, rd, ch, profiles, *, area_ratios=None):
    """Проверка уже построенных сечений. Укладка РК меняет профили на месте."""
    for row in ("РК1", "РК2"):
        np.testing.assert_allclose(
            [profiles[row, j]["area"] / profiles[row, 0]["area"] for j in range(5)],
            np.linspace(1, 0.5, 5) if area_ratios is None else area_ratios[row],
            atol=1.0e-8,
        )
        for key in ("rLE", "rTE"):
            assert (np.diff([profiles[row, j][key] for j in range(5)]) < 0).all()
    det, loss = ref.cascade_loss_review(t, rd, ch, profiles)
    table = ref.sheet.table(ref.SimpleNamespace(profiles=profiles, losses=loss))
    data = ref.mechanics(t, rd, profiles)
    schedule = ref.drawing_schedule(ch, profiles).reset_index()
    if schedule["Мин. осевой зазор по профилям, мм"].min() <= 0:
        raise ValueError("Осевая интерференция соседних венцов")
    # Ветка upper использует относительную температуру этого режима.
    # Для альтернативной оценки p24 в R37100 принята другая смесь.
    blade = (
        data["blade_strength"]
        .query("model=='upper'")
        .drop(columns=["cp_J_kgK", "needs_cooling_p24"])
        .copy()
    )
    disk = data["disk_summary"].copy()
    variants = []
    for b in blade.itertuples():
        load = {
            "R": b.R_mm,
            "width": b.width_mm,
            "Z": b.Z,
            "N": b.force_N,
            "rho": b.rho,
            "omega": t["geometry"][0] * pi / 30,
        }
        for label, geom, rim in [
            ("shape", ref.r.modified, b.T_K),
            ("cool", ref.r.disk, 1080.0),
            ("shape_cool", ref.r.modified, 1080.0),
        ]:
            if rim > b.T_K:
                continue
            for flat in [False, True] if rim > 1073.15 else [False]:
                variants.append(ref.a.disk_estimate(name, b.rotor, load, label, geom, rim, flat))
    disk["model"] = "original"
    disk["case"] = blade["case"] = name
    disk = pd.concat([disk, pd.DataFrame(variants)], ignore_index=True)
    # Отдельная оценка по ч. 2, с. 12, 14 — множитель конца канала
    # применяется только к трению, без повторного вычитания потерь из Lt.
    for ix, u in loss.iterrows():
        row = u["Венец"]
        local = det.loc[det["Венец"] == row].sort_values("Сечение")
        speed = rd[int(row[-1]) - 1]["sections"]["out_w" if row.startswith("РК") else "in_c"].to_numpy()
        w = speed**2
        f = local["Доля расхода"].to_numpy()
        corr = local["ζ профильные"] + local["ζ концевые"] * local["ζ трения"] / local["ζ профильные"]
        zeta = np.trapezoid(w * corr.to_numpy(), f) / np.trapezoid(w, f)
        capacity_kg_s = capacity(t, rd, profiles, row)
        loss.loc[ix, "G кр, кг/с"] = capacity_kg_s
        loss.loc[ix, "G / G кр"] = t["stages"][0]["G"] / capacity_kg_s
        loss.loc[ix, "Коэффициент по ч. 2"] = np.sqrt(1 - zeta)
        loss.loc[ix, "ζ целевая"] = 1 - u["Коэффициент в ступени"] ** 2
        loss.loc[ix, "ζ по ч. 2"] = zeta
    radial = []
    for i, r in enumerate(rd, 1):
        stat = t["stages"][i - 1]
        mmax = max(
            r["inlet"].M_c.max(), r["outlet"].M_w.max(), r["outlet"].M_c.max(), r["inlet"].M_w.max()
        )
        rhub = (
            1
            - integral(
                isentropic_T(stat["T0"], stat["p0"], r["inlet"].p.min(), stat["alpha"], t["cfg"]),
                stat["T0"],
                stat["alpha"],
            )
            / stat["H0"]
        )
        if not (
            0 < r["psi_required_min"] <= r["psi_required_max"] <= 1
            and max(abs(r["mass_in_residual"]), abs(r["mass_out_residual"])) < 1e-8
            and r["euler_max_residual"] < 0.01
            and rhub >= 0.05
            and mmax < 1
        ):
            raise ValueError(f"Проверить радиальную развёртку ступени {i}")
        radial.append(
            dict(stage=i, M_max=mmax, rho_hub=rhub, **{k: v for k, v in r.items() if np.isscalar(v)})
        )
    return {
        "radial_checks": pd.DataFrame(radial),
        "profiles": table,
        "losses": loss,
        "loss_sections": det,
        "blade_strength": blade,
        "blade_forces": data["blade_forces"],
        "disk_summary": disk,
        "bolts": data["bolts"],
        "schedule": schedule,
    }


def capacity(t, rd, profiles, row):
    """Идеальный критический расход по горлу. Для РК — относительное движение."""
    cfg = t["cfg"]
    index = int(row[-1]) - 1
    s = t["stages"][index]
    al = s["alpha"]
    omega = t["geometry"][0] * pi / 30
    radius = []
    flux = []
    for j, k in rd[index]["sections"].iterrows():
        p = profiles[row, j]
        T, P = s["T0"], s["p0"]
        if row.startswith("РК"):
            kinetic = (k.in_w**2 + omega**2 * (k.out_r**2 - k.in_r**2)) / 2
            T = brentq(lambda z, Tin=k.in_T, dH=kinetic: integral(Tin, z, al) - dH, k.in_T, 1900)
            P = k.in_p * np.exp(ds(k.in_T, T, al) / cfg.R)
        Tc = brentq(lambda z, T0=T: 2 * integral(z, T0, al) - sound(z, al, cfg) ** 2, 200, T)
        density = P * np.exp(ds(T, Tc, al) / cfg.R) / (cfg.R * Tc)
        radius.append(p["radius"])
        flux.append(p["throat_m"] * p["throat_height_ratio"] * density * sound(Tc, al, cfg))
    return profiles[row, 0]["Z"] * np.trapezoid(flux, radius)


def gas_stations(t, ch):
    """Расход в 11 сечениях. Перед СА2 переносим r·cu с выхода первой ступени."""
    cfg = t["cfg"]
    pts = ch["stations"].copy()
    data = []
    for i, stage in enumerate(t["stages"]):
        point = pts.iloc[i * 5]
        a = t["stages"][0]
        cu = 0 if i == 0 else a["c2u"] * a["Dl"] / (point.rhub + point.rtip)
        alpha = stage["alpha"]
        ta = inv_h(h(stage["T0"], alpha, cfg) - cu**2 / 2, alpha, cfg)
        pa = pressure_isentropic(stage["T0"], ta, stage["p0"], alpha, cfg)
        _, temp, pres, ca = axial_inlet_station(dict(stage, T0=ta, p0=pa), point.A, cfg)
        data.append((temp, pres, ca, -cu))
        data.extend([(stage["T1"], stage["p1"], stage["c1a"], stage["c1u"])] * 2)
        data.extend((stage[k], stage["p2"], stage["c2a"], -stage["c2u"]) for k in ("T2", "Tpost"))
    z = t["nozzle"]
    data.append((z["Te"], z["pe"], z["c"], 0.0))
    pts[["T_K", "p_Pa", "ca_m_s", "cu_m_s"]] = data
    pts["G_kg_s"] = pts.ca_m_s * pts.A * pts.p_Pa / (cfg.R * pts.T_K)
    pts["error_kg_s"] = pts.G_kg_s - z["G"]
    pts["h_mm"] = 1000 * (pts.rtip - pts.rhub)
    np.testing.assert_allclose(pts.error_kg_s, 0, atol=1.0e-8)
    return pts


def calculate(goal_pct=91.6):
    """Искомый коэффициент из обратного расчёта, затем прямая проверка с округлением."""
    nominal = {"heights_m": NEW_HEIGHTS}
    inverse = solve(target=("eta_tt_pct", goal_pct), **nominal)
    gap_mm = round(inverse["cfg"].delta_min * 1000, 3)
    target = solve(gap_mm=gap_mm, **nominal)
    name = "ETA916"
    frames = detailed(name, target)
    modes = {
        "R37100": solve(BASE, gap_mm=0.5),
        "Open": solve(gap_mm=0.5, **nominal),
        "T90": solve(target=("eta_tt_pct", 90), **nominal),
        "T915": solve(target=("eta_tt_pct", 91.5), **nominal),
        "P90": solve(target=("eta_poly_pct", 90), **nominal),
        "Inverse": inverse,
        name: target,
        "OldUnits": solve(BASE, gap_mm=gap_mm, **nominal),
        "P905": solve(target=("eta_poly_pct", 90.5), **nominal),
    }
    # Независимая чувствительность к первому пересчёту коэффициентов.
    # Новые треугольники не являются характеристикой уже построенной решётки.
    coef = frames["losses"].set_index("Венец")["Коэффициент по ч. 2"]
    check = replace(MID, phi=(coef["СА1"], coef["СА2"]), psi=(coef["РК1"], coef["РК2"]))
    modes["Feedback"] = solve(check, gap_mm=gap_mm, **nominal)
    modes["FeedbackOpen"] = solve(check, gap_mm=0.5, **nominal)
    modes["NoGapLimit"] = solve(check, gap_mm=0.001, **nominal)
    summaries = []
    stages = []
    checks = []
    for label, t in modes.items():
        m, pair = evaluate(label, t)
        m["cycle_only"] = label != name
        m["max_coefficient_error"] = (
            float(
                abs(
                    frames["losses"]["Коэффициент в ступени"] - frames["losses"]["Коэффициент по ч. 2"]
                ).max()
            )
            if label == name
            else np.nan
        )
        m["gas_over_SA1_capacity"] = (
            m["gas_kg_s"] / frames["losses"].set_index("Венец").at["СА1", "G кр, кг/с"]
            if label in (name, "Feedback", "FeedbackOpen", "NoGapLimit")
            else np.nan
        )
        summaries.append(m)
        stages.extend(pair)
        for key, (title, lo, hi) in LIMITS.items():
            value = m[key]
            checks.append(
                {
                    "case": label,
                    "indicator": title,
                    "key": key,
                    "low": lo,
                    "high": hi,
                    "mid": (lo + hi) / 2,
                    "value": value,
                    "delta_pp": value - (lo + hi) / 2,
                    "inside": lo - 1e-7 <= value <= hi + 1e-7,
                }
            )
    frames.update(
        summary=pd.DataFrame(summaries),
        stages=pd.DataFrame(stages),
        targets=pd.DataFrame(checks),
        balances=balances(target),
        stage_data=pd.DataFrame(target["stages"]).assign(stage=[1, 2]),
        stations=gas_stations(target, channel_data(target, 9.0)),
        configuration=pd.DataFrame(
            [
                dict(
                    vars(target["cfg"]),
                    case=name,
                    rpm=ref.RPM,
                    D_mm=1000 * D,
                    reference_gap_mm=1000 * BASE.delta_min,
                    loss_factor=gap_mm / (1000 * BASE.delta_min),
                    nominal_target_pct=goal_pct,
                    material="ЖС6К",
                    life_hours=1000,
                )
            ]
        ),
    )
    frames["configuration"].rename(
        columns={"delta_min": "delta_equiv_m", "delta_rel": "delta_rel_equiv"}, inplace=True
    )
    return frames


def export(frames):
    OUT.mkdir(exist_ok=True, parents=True)
    for name, table in frames.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")


if __name__ == "__main__":
    result = calculate()
    export(result)
    print(
        result["summary"][
            [
                "case",
                "gap_equiv_mm",
                "power_kW",
                "eta_tt_pct",
                "eta_blade_pct",
                "eta_poly_pct",
                "eta_shaft_pct",
                "fuel_kg_h",
                "in_ranges",
            ]
        ].to_string(index=False)
    )
    print(
        "Коэффициенты скорости расчётных профилей расходятся с целевыми. Ресурс дисков не подтверждён."
    )
