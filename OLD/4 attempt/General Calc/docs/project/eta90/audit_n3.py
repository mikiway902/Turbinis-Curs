"""Аудит N3. python docs/project/eta90/audit_n3.py из General Calc. Не обновляет основной расчёт."""

from math import asin, atan2, degrees, exp, hypot, log, pi, radians, sin, sqrt
from pathlib import Path

import ezdxf
import numpy as np
import pandas as pd
import rpm18 as r
import sheet_n3 as m
import zhs6k as alloy
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

# isort: split
from modules.dxf.checks import (
    check_angle_vertices,
    check_hub_construction,
    dxf_area,
    sheet_cambers,
)
from modules.dxf.profiles import edge_chord, profile_metal_edges
from modules.geometry.profiles import ukr_section_properties
from modules.geometry.vinogradov import construct
from modules.mechanics.strength import ukr_gas_loads
from modules.selection import measure_vinogradov_section
from modules.thermo.cycle import channel_station_balances
from modules.thermo.gas import balances
from modules.thermo.losses import cascade_loss_review

OUT = Path(__file__).resolve().parent / "audit_n3"
# Контрольная квадратура из ../audit/verify.py. Полиномы Ц57, аргументы в К.
R, air = 287.4, np.inf


def cp(T, a):
    if T < 750:
        return 4187 * (
            0.0174 / a
            + 0.2407
            + (0.0093 / a + 0.0193) * (0.0025 * T - 0.875)
            + (0.002 - 0.001056 / (a - 0.2)) * (0.000025 * T * T - 0.0275 * T + 6.5625)
        )
    return 4187 * (
        0.0267 / a
        + 0.26
        + (0.0133 / a + 0.032) * (0.001176 * T - 0.88235)
        - (0.00374 + 0.0094 / (a * a + 10))
        * (0.0000055556 * T * T - 0.013056 * T + 6.67)
    )


def H(x, y, a):
    return quad(lambda t: cp(t, a), x, y, points=[750])[0]


def S(x, y, a):
    return quad(lambda t: cp(t, a) / t, x, y, points=[750])[0]


def solve(f):
    return brentq(f, 180, 1900)


tk = solve(lambda t: S(288, t, air) * 0.85 - R * log(5))
Lk = H(288, tk, air)
f = brentq(
    lambda x: (1 + x) * H(288, 1250, 1 / (14.61 * x)) - Lk - 0.98 * 43e6 * x,
    0.01,
    0.04,
    xtol=1e-15,
)
alpha = 1 / (14.61 * f)


def ideal(T, ratio, a=alpha):
    return solve(lambda t: S(T, t, a) - R * log(ratio))


def sound(T):
    return sqrt(R * T * cp(T, alpha) / (cp(T, alpha) - R))


def total(T, v):
    return solve(lambda t: H(T, t, alpha) - v * v / 2)


def critical(T, p):
    t = solve(lambda x: 2 * H(x, T, alpha) - sound(x) ** 2)
    return p * exp(S(T, t, alpha) / R) * sound(t) / (R * t)


def load_check(model, rd):
    t = model.state
    old, base, _ = r.original()
    profiles = {}
    for i, st in enumerate(t["stages"], 1):
        for j in range(5):
            k = f"РК{i}", j
            if i == 1:
                b = old["stages"][0]
                f = st["l_l"] / b["l_l"]
                raw = base[k]
                z = round(raw["Z"] * st["Dl"] / b["Dl"] / f)
                profiles[k] = dict(
                    raw,
                    polygon=raw["polygon"] * f,
                    bax=raw["bax"] * f,
                    area=raw["area"] * f**2,
                    Z=z,
                    radius=rd[0]["sections"].iloc[j].out_r,
                    x_le_m=-raw["bax"] * f,
                    x_te_m=0.0,
                )
            else:
                profiles[k] = model.profiles[k].copy()
    r.stack_rotors(profiles)
    strength = r.candidate_strength(t, profiles, rd, t["cfg"], r.req)
    results, disks, sections = [], [], []
    for i, st in enumerate(t["stages"], 1):
        before = r.blade_result(i, t, profiles, rd, strength, r.disk, r.req)
        b, direct, total = alloy.blade_load(before)
        data = before["data"].copy()
        data["I_min_mm4"] = [
            np.linalg.eigvalsh([[u["Ixi"], u["Ixy"]], [u["Ixy"], u["Ieta"]]])[0] * 1e12
            for u in [
                ukr_section_properties(profiles[f"РК{i}", j]["polygon"])
                for j in range(5)
            ]
        ]
        for j, row in data.iterrows():
            sc = b["rho"] / before["rho"]
            sections.append(
                {
                    "rotor": i,
                    "j": j,
                    "Imin_mm4": row.I_min_mm4,
                    "area_mm2": row.F_mm2,
                    "r_mm": row.r_m * 1000,
                    "N_N": row.N_N * sc,
                    "tension_MPa": row.sigma_tension_MPa * sc,
                    "combined_MPa": row.sigma_normal_max_MPa
                    + row.sigma_tension_MPa * (sc - 1),
                    "Mx_Nm": row.Mx_gas_Nm,
                    "My_Nm": row.My_gas_Nm,
                }
            )
        A = PchipInterpolator(data.r_m, data.F_mm2 * 1e-6)
        N = (
            b["rho"]
            * b["omega"] ** 2
            * quad(
                lambda x, area=A: x * area(x),
                *data.r_m.iloc[[0, -1]],
                points=data.r_m.tolist(),
            )[0]
        )
        np.testing.assert_allclose(N, b["N"], rtol=1e-6)
        x = np.linspace(*data.r_m.iloc[[0, -1]], 4097)
        _, load = ukr_gas_loads(x, st, rd[i - 1], b["Z"], t["cfg"], "radial")
        check = b["Z"] * np.trapezoid(x * load, x) * b["omega"] / (st["G"] * st["Lu"])
        rows = list(alloy.rotor_cases("N3-sheet", st, i, b, direct, total))
        for row in rows:
            row.update(
                quad_N=N, Z=b["Z"], torque_rel=check - 1, rim_width_mm=b["width"]
            )
            results.append(row)
        for flat in [False, True] if b["T"] > 1073.15 else [False]:
            disks.append(
                alloy.disk_estimate("N3-sheet", i, b, "N3", r.disk, b["T"], flat)
            )
    return list(map(pd.DataFrame, (results, disks, sections)))


def inlet(st, area, cu):
    def at(ca):
        temp = solve(lambda x: H(x, st["T0"], alpha) - (cu**2 + ca**2) / 2)
        p = st["p0"] * exp(S(st["T0"], temp, alpha) / R)
        return area * ca * p / (R * temp)

    return brentq(lambda ca: at(ca) - st["G"], 1, 260), at


def gascheck(model, rd, channel, *, reference=None):
    t = model.state
    s1, s2 = t["stages"]
    n, D = t["geometry"][:2]
    omega = pi * n / 30
    comparisons = []

    def cmp(name, v, ref, eps=1e-6):
        err = abs(v - ref)
        comparisons.append([name, v, ref, err, eps, err <= eps])

    u = t["upstream"]
    G = t["G"] * 0.9925 * (1 + f)
    cmp("Компрессор, К", tk, u["Tk"])
    cmp("Работа ЦБК, Дж/кг", Lk, u["Lk"])
    cmp("Топливо, кг/ч", t["G"] * 0.9925 * f * 3600, t["m_fuel"] * 3600)
    cmp("Газ, кг/с", G, s1["G"], 1e-9)
    cmp("Вход в турбину, Па", 101300 * 0.98 * 5 * 0.96, s1["p0"])
    work = 0
    stations = channel["stations"]
    transitions = []
    angles = []
    for i, st in enumerate((s1, s2), 1):

        def test(name, x, y, tol=1e-6, stage=i):
            cmp(f"Ступень {stage}. " + name, x, y, tol)

        T, p, p2 = st["T0"], st["p0"], st["p2"]
        H0 = H(ideal(T, p2 / p), T, alpha)
        Hc = H(ideal(T, st["p1"] / p), T, alpha)
        Hl = H(ideal(st["T1"], p2 / st["p1"]), st["T1"], alpha)
        c1 = sqrt(2 * H(st["T1"], T, alpha))
        c1a, c2a = [
            G * R * st[f"T{k}"] / (st[f"p{k}"] * pi * st[d] * st[l])
            for k, d, l in [(1, "Dc", "l_c"), (2, "Dl", "l_l")]
        ]
        u1, u2 = [omega * st[d] / 2 for d in ("Dc", "Dl")]
        cu = sqrt(c1 * c1 - c1a * c1a)
        w1 = hypot(cu - u1, c1a)
        w2 = sqrt(w1**2 + 2 * H(st["T2"], st["T1"], alpha) + u2 * u2 - u1 * u1)
        cu2 = sqrt(w2 * w2 - c2a * c2a) - u2
        lu = u1 * cu + u2 * cu2
        rho = 1 - Hc / H0
        dm = (u1 + u2) / omega
        length = st["l_l"]
        gap = 1.37 * (1 + 1.6 * rho) * (1 + length / dm) * lu * 0.0005 / length
        disc = (
            1.07
            * dm**2
            * ((u1 + u2) / 200) ** 3
            * (st["p1"] / st["T1"] + p2 / st["T2"])
            / (2 * R)
            * 1000
            / G
        )
        lt = lu - gap - disc
        work += lt
        Tpost = total(st["T2"], sqrt(2 * (gap + disc)))
        Ts = total(Tpost, hypot(cu2, c2a))
        ps = p2 * exp(S(Tpost, Ts, alpha) / R)
        for key, val in {
            "H0": H0,
            "Hc": Hc,
            "Hl": Hl,
            "Lu": lu,
            "Lt": lt,
            "hgap": gap,
            "hdisc": disc,
            "c1": c1,
            "c1a": c1a,
            "c1u": cu,
            "c2a": c2a,
            "c2u": cu2,
            "w1": w1,
            "w2": w2,
            "rho": rho,
            "phi": c1 / sqrt(2 * Hc),
            "psi": w2 / sqrt(w1 * w1 + 2 * Hl + u2 * u2 - u1 * u1),
            "a1": degrees(atan2(c1a, cu)),
            "a2": degrees(atan2(c2a, cu2)),
            "beta1": degrees(atan2(c1a, cu - u1)),
            "beta2": degrees(atan2(c2a, cu2 + u2)),
            "Tpost": Tpost,
            "Tstar": Ts,
            "pstar": ps,
        }.items():
            test(
                key,
                val,
                st[key],
                1e-5 if key in ["Lt", "Lu", "pstar", "hgap", "hdisc"] else 1e-6,
            )
        test("Работа из энтальпии", H(Ts, T, alpha), lt, 1e-5)
        test(
            "Потери и работа",
            H0,
            lt + st["hc_eff"] + st["hl"] + (cu2**2 + c2a**2) / 2 + gap + disc,
            1e-5,
        )
        if i == 1:
            test("Стыковка T*", Ts, s2["T0"])
            test(
                "Стыковка p*",
                p2
                * exp(S(Tpost, total(Tpost, 0.9 * hypot(cu2, c2a)), alpha) / R)
                * 0.995,
                s2["p0"],
                1e-5,
            )
        station = stations.iloc[(i - 1) * 5]
        swirl = 0 if i == 1 else s1["c2u"] * s1["Dl"] / (station.rhub + station.rtip)
        ca, _ = inlet(st, station.A, swirl)
        guess = 0.75 * s1["c1a"] if i == 1 else 0.9 * s1["c2a"]
        alt, at = inlet(st, station.A, 0 if i == 1 else 0.9 * s1["c2u"])
        transitions.append(
            [i, swirl, ca, guess, alt, at(guess), G, (at(guess) / G - 1) * 100]
        )
        l11 = G * R * st["T1"] / (st["p1"] * pi * c1 * sin(radians(11)))
        max_l = (D - sqrt(D**2 - 4 * l11)) / 2
        transitions[-1].extend(
            [
                1000 * max_l,
                G * sin(radians(11)) / sin(radians(st["a1"])),
                pi * D * n / 60,
                dm * omega / 2 / sqrt(2 * H0),
            ]
        )
        print(
            "СТ",
            i,
            "l11",
            1000 * max_l,
            "G11",
            G * sin(radians(11)) / sin(radians(st["a1"])),
            "tip",
            pi * D * n / 60,
            "um_c0",
            dm * omega / 2 / sqrt(2 * H0),
            "u1/c0",
            u1 / sqrt(2 * H0),
        )
        rr = rd[i - 1]
        print(
            "радиус",
            i,
            {k: float(v) for k, v in rr.items() if not isinstance(v, pd.DataFrame)},
        )
        for side in ["inlet", "outlet"]:
            b = rr[side]
            test(
                "Интеграл расхода " + side,
                np.trapezoid(2 * pi * b.r * b.ca * b.p / (R * b["T"]), b.r),
                G,
                1e-8,
            )
        for j, k in rr["sections"].iterrows():
            w1u = k.in_cu - omega * k.in_r
            w2u = -k.out_cu - omega * k.out_r
            bi = degrees(atan2(k.in_ca, w1u))
            bo = degrees(atan2(k.out_ca, -w2u))
            angles.append(
                [
                    i,
                    j,
                    k.in_r * 1e3,
                    k.out_r * 1e3,
                    k.in_ca,
                    k.in_cu,
                    k.out_ca,
                    -k.out_cu,
                    w1u,
                    w2u,
                    bi,
                    bo,
                    180 - bi - bo,
                    k.in_M_c,
                    k.out_M_w,
                    k.out_psi_required,
                    degrees(atan2(k.in_ca + k.out_ca, -w1u - w2u)),
                ]
            )
            test(f"β1/{j}", bi, k.in_beta, 0.005)
            test(f"β2/{j}", bo, k.out_beta, 0.005)
    power = (G * work * 0.99 - t["G"] * Lk) * 0.98
    cmp("Мощность, Вт", power, 110000, 0.001)
    hstat = H(ideal(1250, s2["p2"] / s1["p0"]), 1250, alpha)
    ht = H(ideal(1250, s2["pstar"] / s1["p0"]), 1250, alpha)
    orig = reference
    if orig is None:
        orig = pd.read_csv(m.HERE / "rpm18_cases.csv").set_index("case").loc["N3"]
    stats = {
        "eta_power_pct": 100 * work / hstat,
        "eta_tt_pct": 100 * work / ht,
        "eta_blade_pct": 100 * (work + s2["hv"]) / hstat,
        "eta_poly_pct": 100
        * S(s2["Tstar"], 1250, alpha)
        / (R * log(s1["p0"] / s2["pstar"])),
        "eta_shaft_pct": 100 * power / (43e6 * t["m_fuel"]),
    }
    for k, v in stats.items():
        cmp(k, v, orig[k])
    print("КПД", stats, "H0,H*,L", hstat, ht, work)
    z = t["nozzle"]
    cmp(
        "Сопло, м/с",
        0.95
        * sqrt(
            2 * H(ideal(s2["Tstar"], 101300 / (s2["pstar"] * 0.99)), s2["Tstar"], alpha)
        ),
        z["c"],
    )
    cmp("Сопло, кг/с", z["A"] * z["c"] * z["pe"] / (R * z["Te"]), G, 1e-9)
    cmp("Тяга, Н", G * z["c"], z["net_thrust"])
    print("Входы", transitions)
    try:
        channel_station_balances(t, stations)
    except ValueError as exc:
        if "Неразрывность в узлах канала" not in str(exc):
            raise
        print("Стандартный перенос:", str(exc)[:155])
    return (
        pd.DataFrame(
            comparisons,
            columns=[
                "Проверка",
                "Пересчёт",
                "Модель",
                "Модуль разности",
                "Допуск",
                "Пройдено",
            ],
        ),
        pd.DataFrame(
            angles,
            columns=[
                "stage",
                "j",
                "rin_mm",
                "rout_mm",
                "c1a",
                "c1u",
                "c2a",
                "c2theta",
                "w1theta",
                "w2theta",
                "beta1_deg",
                "beta2_deg",
                "turn_deg",
                "M1",
                "Mw2",
                "psi",
                "gamma_V17",
            ],
        ),
        pd.DataFrame(
            transitions,
            columns=[
                "stage",
                "cu_check",
                "ca_check",
                "ca_default",
                "ca_needed",
                "G_default",
                "G_required",
                "error_pct",
                "h11_mm",
                "G11",
                "u_tip",
                "um_c0",
            ],
        ),
    )


def inlet_transfer(t, rd, channel, stage):
    """Проверка расхода на входе СА и согласование осевой скорости по пяти линиям."""
    b = t["stages"][stage - 1]
    node = channel["stations"].iloc[(stage - 1) * 5]
    flow = rd[0]["sections"]
    G = b["G"]
    frac = flow.mass_fraction.to_numpy()
    rin = np.sqrt(node.rhub**2 + node.A * frac / pi)
    sw = flow.out_cu.to_numpy() * flow.out_r.to_numpy() / rin
    ax = flow.out_ca.to_numpy()
    if stage == 1:
        sw = np.zeros_like(ax)
        ax = np.full_like(ax, 0.75 * b["c1a"])
    mu = 0.9 if stage == 2 else 1.0

    def gas(ux, ut):
        def flux(x, y):
            T = solve(lambda v: H(v, b["T0"], alpha) - (x**2 + y**2) / 2)
            return b["p0"] * exp(S(b["T0"], T, alpha) / R) * x / (R * T)

        return node.A * np.trapezoid([flux(x, y) for x, y in zip(ux, ut)], frac)

    mass = gas(mu * ax, mu * sw)
    k = brentq(lambda v: gas(v * ax, sw) - G, 0.6, 1.3)
    transfer = pd.DataFrame(
        {
            "mass_fraction": frac,
            "r_in_mm": rin * 1000,
            "ca_sheet": mu * ax,
            "cu_sheet_magnitude": mu * sw,
            "G_sheet_integral": mass,
            "ca_balanced": k * ax,
            "cu_balanced_magnitude": sw,
            "G_balanced_integral": gas(k * ax, sw),
            "delta_alpha_deg": np.degrees(np.arctan2(k * ax, sw) - np.arctan2(ax, sw)),
        }
    )
    return transfer


def cascade(model, rd, channel, angles, *, stage=2, balanced=False):
    t = model.state
    b = t["stages"][stage - 1]
    G = b["G"]
    ring = channel["blade_rows"].query("stage==@stage")
    sect = rd[stage - 1]["sections"]
    pp = model.profiles
    losses, _ = cascade_loss_review(t, rd, {"blade_rows": ring}, pp)
    transfer = inlet_transfer(t, rd, channel, stage)
    ax = transfer.ca_balanced if balanced else transfer.ca_sheet
    sw = transfer.cu_balanced_magnitude if balanced else transfer.cu_sheet_magnitude
    stats, rows, intervals = [], [], []
    for name in [f"СА{stage}", f"РК{stage}"]:
        rotor = name.startswith("РК")
        values = []
        for j, s in sect.iterrows():
            p = pp[name, j]
            v = losses[(losses["Венец"] == name) & (losses["Сечение"] == j)].iloc[0]
            x, y = p["beta_in_flow"], p["beta_out_actual_flow"]
            metal = p["beta_in_metal"]
            mout = p["beta_out_metal"]
            gamma = p["stagger_deg"]
            gamma_mm = 70 - 0.127 * (x - y) - 0.0041 * (x - y) ** 2
            gamma_v = (
                angles.query("stage==@stage and j==@j")["gamma_V17"].iloc[0]
                if rotor
                else degrees(atan2(s.in_ca + ax[j], s.in_cu - sw[j]))
            )
            chord, gamma_sheet = edge_chord(profile_metal_edges(p)[0])
            vane = p["vinogradov_section"].blade
            # Независимо читаем касательные в точках сопряжения, разворачиваем их относительно оси.
            beta = []
            for w in [vane.suction.segments[0], vane.pressure.segments[0]]:
                tx, ty = w.evaluate(0.0, 1)
                beta.append(degrees(atan2(tx, ty)))
            out = []
            for w in [vane.suction.segments[-1], vane.pressure.segments[-1]]:
                tx, ty = w.evaluate(1.0, 1)
                out.append(degrees(atan2(tx, -ty)))
            wedge = abs(beta[1] - beta[0])
            np.testing.assert_allclose(
                [np.mean(beta), wedge, np.mean(out), abs(out[1] - out[0])],
                [metal, p["inlet_wedge_deg"], mout, p["trailing_wedge_deg"]],
                atol=1e-8,
                rtol=0,
            )
            pitch = p["pitch"] * 1000
            gap = p["throat_m"] * 1000
            h = p["throat_height_ratio"]
            eff = degrees(asin(gap / pitch))
            span = pitch * sin(radians(y))
            speed = s.out_w if rotor else s.in_c
            temp = s.out_T if rotor else s.in_T
            pressure = s.out_p if rotor else s.in_p
            viscosity = 1.716e-5 * (temp / 273.15) ** 1.5 * 383.55 / (temp + 110.4)
            Re = pressure * speed * p["chord"] / (R * temp * viscosity)
            fr = 0.074 * Re ** (-0.2) * v["Смоченная длина, мм"] / gap
            edge = 0.2 * p["te"] * 1000 / (span if rotor else gap)
            factor = 2 * span / (1000 * p["height_out"])
            zcode = (fr + edge) * (1 + factor)
            zbook = fr * (1 + factor) + edge
            np.testing.assert_allclose([zcode, Re], [v["ζ сумма"], v["Re"]], rtol=1e-9)
            if rotor:
                omega = t["geometry"][0] * pi / 30
                Tr = total(
                    s.in_T, sqrt(s.in_w**2 + omega**2 * (s.out_r**2 - s.in_r**2))
                )
                pr = s.in_p * exp(S(s.in_T, Tr, alpha) / R)
                flux = critical(Tr, pr)
            else:
                flux = critical(b["T0"], b["p0"])
            thick = p["maximum_thickness_m"] * 1000
            rel = thick / (p["chord"] * 1000)
            tb = p["pitch"] / p["chord"]
            opt = (
                (0.6 if rotor else 0.45)
                * (180 * sin(radians(x)) / (180 - x - y) / sin(radians(y))) ** (1 / 3)
                * (1 - rel)
            )
            D = p["max_reduced_expansion"]
            area = p["area"] * 1e6
            r1, r2 = p["rLE"] * 1000, p["rTE"] * 1000
            z = p["Z"]
            row = {
                "row": name,
                "j": j,
                "Z": z,
                "r_mm": p["radius"] * 1000,
                "ba_mm": p["bax"] * 1000,
                "b_mm": p["chord"] * 1000,
                "b_sheet_mm": chord,
                "area_mm2": area,
                "thick_mm": thick,
                "c_over_b": rel,
                "pitch_mm": pitch,
                "t_b": tb,
                "t_opt": opt,
                "gap_mm": gap,
                "flow_in": x,
                "metal_in": metal,
                "incidence": metal - x,
                "flow_out": y,
                "metal_out": mout,
                "deviation": y - mout,
                "turn": 180 - x - y,
                "metal_turn": 180 - metal - mout,
                "stagger": gamma,
                "gamma_sheet": gamma_sheet,
                "gamma_V17": gamma_v,
                "gamma_T83": gamma_mm,
                "wedge": wedge,
                "back": p["gamma_back_deg"],
                "beta_V13": eff,
                "beta_T85": eff * h,
                "m_V18": span / gap,
                "Re": Re,
                "ratio_TE": 2 * r2 / gap,
                "D": D,
                "overall": p["overall_reduced_expansion"],
                "raw_expansion": p["local_width"].max() / p["local_width"][0],
                "min_gap_mm": p["minimum_clearance_m"] * 1000,
                "friction": fr,
                "edge": edge,
                "end_code": factor * (fr + edge),
                "end_TII": factor * fr,
                "zeta_code": zcode,
                "zeta_TII": zbook,
                "flow_in_alt": x
                if rotor
                else degrees(
                    atan2(transfer.ca_balanced[j], transfer.cu_balanced_magnitude[j])
                ),
            }
            rows.append(row)
            values.append(
                [row["r_mm"], gap, h, flux, speed**2, zcode, zbook, pitch, span]
            )

            def add(metric, actual, lo, hi, source, kind="ориентир", key=(name, j)):
                delta = actual - np.clip(actual, lo, hi)
                intervals.append([*key, metric, actual, lo, hi, delta, kind, source])

            add("Поправка входа, °", metal - x, -10, 5, "В20")
            add("Клин входа, °", wedge, 10, 45, "Т82")
            add("Клин выхода, °", p["trailing_wedge_deg"], 2, 5, "Т82")
            add("Клин выхода, °", p["trailing_wedge_deg"], 4, 8, "В17")
            add("Затылочный угол, °", row["back"], 5, 10, "В17")
            add("Затылочный угол, максимум", row["back"], 0, 15, "В17")
            add(
                "Радиус входа / осевая ширина",
                r1 / row["ba_mm"],
                0.03,
                0.06 if rotor and j == 0 else 0.04,
                "Т81",
            )
            add("Радиус входа / толщина", r1 / thick, 0.2, 0.3, "В12")
            add("Радиус входа, мм", r1, 1, 3, "В12", "масштаб")
            add("Радиус выхода, мм", r2, 0.08, 0.30, "В12")
            if j in (0, 4):
                add(
                    "Радиус выхода / толщина",
                    r2 / thick,
                    0.05 if j == 0 else 0.08,
                    0.08 if j == 0 else 0.15,
                    "В12",
                )
            add("Толщина кромки, мм", 2 * r2, 0.5, 1.6, "Т81")
            ref = 0.07 if rotor else 0.055
            add("Кромка / горло", row["ratio_TE"], ref, ref, "Т81", "точка")
            ref = 0.11 if rotor else 0.13
            add("Толщина / хорда", rel, ref, ref, "Т83", "точка")
            if not rotor:
                add("Толщина / хорда", rel, 0.10, 0.10, "В13", "точка")
                add(
                    "Ширина СА / РК",
                    p["bax"] / pp[f"РК{stage}", j]["bax"],
                    1.2,
                    1.4,
                    "В20",
                )
            elif j in (0, 2, 4):
                add(
                    "Толщина / хорда",
                    rel,
                    *{0: (0.20, 0.30), 2: (0.10, 0.15), 4: (0.04, 0.05)}[j],
                    "В13",
                )
                if j == 4:
                    add(
                        "Максимальная толщина на конце, мм",
                        thick,
                        2,
                        np.inf,
                        "В13",
                        "нижняя граница 2–3",
                    )
            add("Шаг / хорда", tb, 0.55 if j == 0 else 0.70, 0.85, "Т83–84")
            add("Шаг / хорда, оптимум", tb, opt, opt, "Т83", "точка")
            add("Шаг / хорда, формула 7", tb, 0.5, 1, "II9", "область")
            add("Число Рейнольдса", Re, 5e5, np.inf, "II6", "область")
            add(
                "Число Маха",
                s.out_M_w if rotor else s.in_M_c,
                0,
                1,
                "II10",
                "граница звука",
            )
            add(
                "Высота выхода / хорда",
                p["height_out"] / p["chord"],
                3,
                np.inf,
                "II12",
                "начало области 3–4",
            )
            add(
                "Множитель m при поточном угле",
                span / gap,
                1.05,
                1.10,
                "В18",
                "другая методика",
            )
            add(
                "Отношение ширины к входной",
                row["raw_expansion"],
                1,
                1.10,
                "В14",
                "верх 1,05–1,10",
            )
            add("Невязка горла, °", eff * h - y, -2, 2, "проект", "допуск")
            add("Местное расширение", D, 1, 1.02, "проект", "допуск")
        rr, gap, h, flux, w, code, corr, _pt, span = np.array(values).T
        cap = z * np.trapezoid(gap * h * flux, rr) * 1e-6
        cap05 = z * np.trapezoid(span / 1.05 * h * flux, rr) * 1e-6
        coef = [sqrt(1 - np.trapezoid(w * zz) / np.trapezoid(w)) for zz in [code, corr]]
        stats.append(
            {
                "row": name,
                "coefficient": b["psi" if rotor else "phi"],
                "code": coef[0],
                "corrected": coef[1],
                "cap_kg_s": cap,
                "needed_kg_s": G,
                "ratio": G / cap,
                "cap_m105": cap05,
                "cap_m110": cap05 * 1.05 / 1.10,
            }
        )
    return (
        transfer,
        pd.DataFrame(rows),
        pd.DataFrame(stats),
        pd.DataFrame(
            intervals,
            columns=[
                "Венец",
                "Сечение",
                "Показатель",
                "Значение",
                "Низ",
                "Верх",
                "Отклонение",
                "Критерий",
                "Источник",
            ],
        ),
    )


def trials(model, angle_table):
    from scipy.optimize import newton

    from modules.geometry.profiles import _book_body_thickness_ratios
    from modules.geometry.vinogradov import roots_on_grid

    rows = []
    samples = {}
    for j in [0, 2, 4]:
        p = model.profiles["РК2", j]
        y = p["beta_out_actual_flow"]
        g = p["stagger_deg"]
        v = angle_table.loc[(angle_table.row == "РК2") & (angle_table.j == j)].iloc[0]
        for tag, gg, ww in [
            ("N3", g, 6),
            ("клин 10", g, 10),
            ("В17", v.gamma_V17, 6),
            ("В17 и клин 10", v.gamma_V17, 10),
            ("Т83 и клин 10", v.gamma_T83, 10),
            ("клин 30", g, 30),
            ("клин 40", g, 40),
        ]:

            def mk(o, k, spec=p, gamma=gg, wedge=ww):
                return construct(spec, gamma, wedge, o, k)

            item = {"j": j, "trial": tag, "stagger": gg, "wedge": ww}
            try:
                # Находим выход по металлу для исходного горла, затем равновеликую площадь.
                outpoint = newton(
                    lambda o, fn=mk, aim=y: fn(o, 1).angle - aim, p["beta_out_metal"]
                )
                ratios = list(
                    roots_on_grid(
                        lambda k, fn=mk, o=outpoint, f=p["area"]: fn(o, k).area / f - 1,
                        np.geomspace(0.04, 25.0, 60),
                    )
                )
                if not ratios:
                    rows.append(
                        dict(**item, status="Нет корня площади на проверенной сетке")
                    )
                for z in ratios:
                    try:
                        c = mk(outpoint, z)
                        q = measure_vinogradov_section(c, p)
                        body = _book_body_thickness_ratios(q)
                        samples[j, tag] = q
                        rows.append(
                            dict(
                                **item,
                                ratio=z,
                                status="Построено",
                                out_metal=outpoint,
                                D=q["max_reduced_expansion"],
                                thickness_mm=q["maximum_thickness_m"] * 1000,
                                rel=q["relative_max_thickness"],
                                back=c.back_angle,
                                solid=all(body >= [0.65, 0.60, 0.45, 0.30, 0.15]),
                                t_b=q["pitch"] / q["chord"],
                                mismatch=q["angle_error_deg"],
                            )
                        )
                    except (ValueError, RuntimeError) as err:
                        rows.append(dict(**item, ratio=z, status=str(err)))
            except (ValueError, RuntimeError) as err:
                rows.append(dict(**item, status=str(err)))
    return pd.DataFrame(rows), samples


def dxf_check(model):
    doc = ezdxf.readfile(m.EXPORT / "DXF/N3/Основной/01_stage2_N3_A0.dxf")
    audit = doc.audit()
    if audit.errors or audit.fixes or doc.units != ezdxf.units.MM:
        raise ValueError("DXF")
    space = doc.modelspace()
    check_angle_vertices(space, sheet_cambers(space, 12), model)
    check_hub_construction(model, space, "stage2_axial_A0")
    sides = list(space.query('SPLINE[layer!="CAMBER"]'))
    rows = []
    for j in (0, 2, 4):
        for name in ("СА2", "РК2"):
            p = model.profiles[name, j]
            i = 4 * len(rows)
            area = dxf_area(sides[i : i + 2]) / 64
            other = dxf_area(sides[i + 2 : i + 4]) / 64
            shift = (
                np.asarray(sides[i + 2].control_points)
                - np.asarray(sides[i].control_points)
            ) / 8
            np.testing.assert_allclose(
                shift[:, 0],
                p["pitch"] * 1000 * (1 if name == "СА2" else -1),
                atol=1e-8,
                rtol=0,
            )
            np.testing.assert_allclose(shift[:, 1:], 0, atol=1e-8)
            np.testing.assert_allclose([area, other], p["area"] * 1e6, rtol=5e-6)
            rows.append(
                [
                    name,
                    j,
                    p["area"] * 1e6,
                    area,
                    other,
                    shift[0, 0],
                    area / (p["area"] * 1e6) - 1,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "row",
            "j",
            "model_mm2",
            "dxf_mm2",
            "neighbor_mm2",
            "signed_shift_mm",
            "area_rel",
        ],
    )


def arc_diagnostics(model):
    """Распределение поворота на стенке. Углы от оси x без дуг самих кромок."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    records = []
    ink, sea, rust = "#133e50", "#06796f", "#b74922"
    fig = Figure(figsize=(11.8, 5.5), facecolor="white")
    grid = fig.add_gridspec(
        1, 3, wspace=0.07, left=0.015, right=0.985, top=0.81, bottom=0.18
    )
    fig.text(
        0.032,
        0.907,
        "Дуги корытца    /    Поворот касательной и радиусы",
        size=19,
        weight="bold",
        color=ink,
    )
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    for name in ["СА2", "РК2"]:
        for j in range(5):
            p = model.profiles[name, j]
            v = p["vinogradov_section"].blade
            first, second = v.pressure.segments

            def arc(w):
                t = np.linspace(0, 1, 1001)
                pts = w.evaluate(t, 0)
                dv = w.evaluate(t, 1)
                dd = w.evaluate(t, 2)
                angle = np.degrees(np.unwrap(np.arctan2(dv[:, 1], dv[:, 0])))
                radius = (
                    1e3
                    * np.linalg.norm(dv, axis=1) ** 3
                    / abs(dv[:, 0] * dd[:, 1] - dv[:, 1] * dd[:, 0])
                )
                np.testing.assert_allclose(radius, radius[0], rtol=1e-7)
                return pts * 1000, angle, radius[0]

            a, ta, ra = arc(first)
            b, tb, rb = arc(second)
            np.testing.assert_allclose(a[-1], b[0], atol=1e-8, rtol=0)
            np.testing.assert_allclose(ta[-1], tb[0], atol=1e-8, rtol=0)
            turn1 = abs(ta[0] - ta[-1])
            turn2 = abs(tb[0] - tb[-1])
            join = a[-1, 0] / (p["bax"] * 1000)
            records.append(
                [
                    name,
                    j,
                    ra,
                    rb,
                    rb / ra,
                    join,
                    turn1,
                    turn2,
                    turn1 / (turn1 + turn2),
                    abs(ta[-1] - tb[0]),
                ]
            )
            pair = (name, j)
            if pair not in [("СА2", 0), ("РК2", 0), ("РК2", 4)]:
                continue
            axis = axes[0 if name == "СА2" else (1 if j == 0 else 2)]
            xy = -p["polygon"][:, ::-1] * 1000
            xy[:, 0] *= 1 if name == "РК2" else -1
            cen = (xy.max(axis=0) + xy.min(axis=0)) / 2
            xy -= cen
            axis.fill(*xy.T, fc="#e5edef", ec="#839aa0", lw=1)
            for segment, color in [(a, rust), (b, sea)]:
                line = -segment[:, ::-1].copy()
                line[:, 0] *= 1 if name == "РК2" else -1
                axis.plot(*(line - cen).T, lw=3.6, c=color, solid_capstyle="round")
            axis.scatter(*(line[0] - cen), s=70, color=ink, ec="white", zorder=4)
            axis.set(aspect="equal", xlim=(-11.8, 11.8), ylim=(-8.5, 8.5))
            axis.axis("off")
            axis.set_title(
                name + ("    •    корень" if j == 0 else "    •    конец"),
                fontsize=13,
                color=ink,
                weight="bold",
                pad=8,
            )
            for idx, (rad, turn, color) in enumerate(
                [(ra, turn1, rust), (rb, turn2, sea)]
            ):
                axis.text(
                    0.5,
                    -0.05 - 0.125 * idx,
                    (f"R = {rad:.2f} мм     Δθ = {turn:.1f}°").replace(".", ","),
                    transform=axis.transAxes,
                    color=color,
                    weight="bold",
                    ha="center",
                    fontsize=11.2,
                )
            axis.text(
                0.5,
                -0.3,
                (f"Стык на {join * 100:.1f} % осевой ширины").replace(".", ","),
                transform=axis.transAxes,
                color=ink,
                ha="center",
                fontsize=10.6,
            )
    fig.legend(
        handles=[
            Line2D([0], [0], color=c, lw=3, label=t)
            for c, t in [
                (rust, "Дуга со стороны входа"),
                (sea, "Дуга со стороны выхода"),
                (ink, "Сопряжение дуг"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.008),
        ncol=3,
        fontsize=11.5,
        frameon=False,
    )
    fig.savefig(OUT / "arcs.png", dpi=180)
    return pd.DataFrame(
        records,
        columns=[
            "row",
            "j",
            "R1_mm",
            "R2_mm",
            "R2_R1",
            "join_x_bax",
            "turn1_deg",
            "turn2_deg",
            "fraction_turn1",
            "tangent_mismatch_deg",
        ],
    )


def draw(samples):
    """Профили и развёртка канала по центрам вписанных окружностей."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle
    from matplotlib.ticker import FuncFormatter

    ink, sea, rust = "#133e50", "#06796f", "#b74922"
    fig = Figure(figsize=(11.8, 7.2), facecolor="white")
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.05, 1],
        wspace=0.14,
        hspace=0.38,
        left=0.069,
        right=0.965,
        top=0.81,
        bottom=0.115,
    )
    fig.text(
        0.046,
        0.927,
        "РК2    /    Как угол установки и клин меняют канал",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.046,
        0.873,
        "Корневое сечение    •    шаг 8,688 мм    •    площадь 38,364 мм²    •    вход потока 23,60°    •    выход 17,14°",
        size=12,
        color=ink,
    )
    chart = fig.add_subplot(grid[1, :])
    for pos, (case, label, color, dashes) in enumerate(
        [
            ("N3", "Лист N3", sea, "-"),
            ("клин 10", "Увеличен клин", "#3565a4", "--"),
            ("В17", "Изменена установка", rust, "-."),
        ]
    ):
        p = samples[0, case]
        pts = p["polygon"] * 1000
        circles = p["inscribed_circle_centers"] * 1000
        width = p["local_width"] * 1000
        pitch = p["pitch"] * 1000
        effective = p["reduced_width"] * 1000
        ratio = effective / np.minimum.accumulate(effective)
        peak = int(np.argmax(ratio))
        trough = int(np.argmin(effective[: peak + 1]))
        D = ratio[peak]
        np.testing.assert_allclose(D, p["max_reduced_expansion"], atol=1e-5)
        ax = fig.add_subplot(grid[0, pos])
        for offset in (0, pitch):
            ax.fill(-pts[:, 1] - offset, -pts[:, 0], color=color, alpha=0.16)
            ax.plot(-pts[:, 1] - offset, -pts[:, 0], color=color, lw=1.35)
        for i in [trough, peak, len(width) - 1]:
            c = -circles[i, ::-1]
            ax.add_patch(
                Circle(
                    c,
                    width[i] / 2,
                    fill=False,
                    color=ink,
                    lw=0.85,
                    linestyle=":" if i != peak else "-",
                )
            )
        ax.plot(-circles[:, 1], -circles[:, 0], color=ink, lw=0.8, ls="--")
        ax.set(xlim=(-15.5, 15.5), ylim=(-16, 4), aspect="equal")
        ax.axis("off")
        ax.text(
            0.5,
            1.08,
            label,
            transform=ax.transAxes,
            color=color,
            weight="bold",
            fontsize=12,
            ha="center",
        )
        ax.text(
            0.5,
            0.972,
            (
                f"γ = {p['stagger_deg']:.2f}°    клин {p['inlet_wedge_deg']:.0f}°"
            ).replace(".", ","),
            transform=ax.transAxes,
            color=ink,
            fontsize=10,
            ha="center",
        )
        ax.text(
            0.5,
            -0.05,
            (f"Расширение  +{100 * (D - 1):.1f} %").replace(".", ","),
            transform=ax.transAxes,
            color=color,
            weight="bold",
            fontsize=11,
            ha="center",
        )
        x = circles[:, 0] / circles[-1, 0] * 100
        chart.plot(x, effective, color=color, ls=dashes, lw=2.2, label=label)
        chart.scatter(
            x[[trough, peak]],
            effective[[trough, peak]],
            s=31,
            color=color,
            ec="white",
            zorder=4,
        )
    chart.legend(loc="lower left", frameon=False, fontsize=10)
    chart.set(
        xlim=(0, 100),
        xlabel="Осевая координата от входа до горла, %",
        ylabel="Приведённая ширина, мм",
    )
    chart.yaxis.set_major_formatter(
        FuncFormatter(lambda n, _: f"{n:g}".replace(".", ","))
    )
    chart.grid(color="#d6e1e2", lw=0.8)
    chart.set_axisbelow(True)
    chart.spines[:].set_visible(False)
    chart.tick_params(labelsize=10, length=0, colors=ink, pad=5)
    fig.text(
        0.07,
        0.018,
        "Точки отмечают локальный минимум и последующий максимум. У всех трёх пар одинаковый масштаб. Поток направлен сверху вниз.",
        fontsize=9.6,
        color=ink,
    )
    fig.savefig(OUT / "rk2.png", dpi=180)


def main():
    OUT.mkdir(exist_ok=True)
    model = m.calculate()
    t = model.state
    rd = r.radial(t)
    cfg = t["cfg"]
    s1, s2 = t["stages"]
    _, _, a1, a2, k1, k2, q = t["geometry"]
    settings = r.s.settings(a1, a2, q, (s1["rho"], s2["rho"]), (k1, k2), cfg.phi, cfg)
    channel = r.build_short_channel(settings, t, settings.rotor_aspects, 12)
    check, angles, trans = gascheck(model, rd, channel)
    transfer, profiles, losses, intervals = cascade(model, rd, channel, angles)
    strength, disk, force = load_check(model, rd)
    geometry = dxf_check(model)
    bolt, _, _, _ = r.bolt_shear(
        t, r.disk, 1, 1.0, 2.0, 700.0, {650.0: 480.0, 700.0: 280.0}
    )
    trials_df, samples = trials(model, profiles)
    tables = {
        "checks": check,
        "balances": balances(t),
        "angles": angles,
        "transitions": trans,
        "transfer": transfer,
        "stages": pd.DataFrame(t["stages"]),
        "stations": channel["stations"],
        "profiles": profiles,
        "losses": losses,
        "intervals": intervals,
        "strength": strength,
        "disk": disk,
        "forces": force,
        "dxf": geometry,
        "arcs": arc_diagnostics(model),
        "bolts": bolt.reset_index(),
        "trials": trials_df,
    }
    for name, frame in tables.items():
        frame.to_csv(
            OUT / (name + ".csv"),
            encoding="utf-8-sig",
            float_format="%.11g",
            index=False,
        )
        print(name, len(frame))
    draw(samples)
    if not check["Пройдено"].all() or not tables["balances"].passed.all():
        raise ValueError("Нарушена контрольная сверка, см. checks.csv и balances.csv")


if __name__ == "__main__":
    main()
