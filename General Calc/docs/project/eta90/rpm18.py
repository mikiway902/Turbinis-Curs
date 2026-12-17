"""Поиск режимов с растущими высотами РК. Запуск из General Calc, см. RPM18.md."""

import itertools
import math as m
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

# При автономном запуске search добавляет каталог General Calc в sys.path.
# isort: split
import search as s
from search import AL, GAP, PB, POST, TAN, UP, C, head, hub_reaction, stage

# isort: split
from modules.config import DiskGeometry
from modules.geometry.vinogradov import main_sections
from modules.mechanics.disks import blade_result, bolt_shear, disk_case, disk_fem
from modules.mechanics.materials import STRENGTH_REQUIREMENTS as req
from modules.mechanics.strength import candidate_strength, lm_sigma
from modules.selection import (
    build_short_channel,
    measure_vinogradov_section,
    solve_angle_pair,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.cycle import cycle_at_flow
from modules.thermo.gas import (
    ds,
    h,
    integral,
    inv_h,
    isentropic_T,
    nozzle,
    pressure_isentropic,
    radial_stage,
    sound,
)

HT = integral(isentropic_T(C.Tg, UP["p_g"], PB, AL), C.Tg, AL)
KN = 2 * m.pi * req["density_kg_m3"] / 3600 / (1 + m.log(2)) * 1e-6


@dataclass(frozen=True)
class Plan:
    name: str
    alpha: float = 4.0
    phi: tuple = (0.97, 0.97)
    speed: float = 426.0
    mode: str = "gap"
    dmin: float = s.D0
    dmax: float = s.D0
    rpm: tuple = (36750, 36750)
    # Границы подбора. Зазор в мм, раскрытие и углы в градусах.
    gap: float = 0.50
    psi: tuple = (0.96, 0.96)
    cap: float = 200
    mach: float = 0.970
    minhub: float = 0.064
    step: float = 0.0005
    kmax: float = 1.5
    exit_max: float = 206.68
    minhub_reaction: float = 0.06
    hmin: float = 0.018
    h3min: float = 0.020


def model(x, p, full=False):
    air, q, r1, r2, z1, z2, z3, z4, d, w, v1, v2, gap = map(float, x)
    D = d / 5
    n = w * 30000
    L = np.array([z1, z2, z3, z4]) / 50
    l1, l2, l3, l4 = L
    mass = air * C.air_burn * (1 + UP["f"])
    p21 = UP["p_g"] / (UP["p_g"] / PB) ** q
    phi = p.phi
    psi_max = p.psi
    cfg = replace(
        C,
        phi=phi,
        delta_min=gap / 1000,
        delta_rel=C.delta_rel * gap / 0.5,
        rho_stage1=r1,
        rho_stage2=r2,
        Kn=KN,
    )
    a = stage(
        C.Tg, UP["p_g"], p21, mass, r1, l1, l2, D, 20 * v1, phi[0], cfg, False, rpm=n
    )
    tr = inv_h(h(a["Tpost"], AL) + (cfg.mu * a["c2"]) ** 2 / 2, AL)
    p02 = pressure_isentropic(a["Tpost"], tr, p21, AL) * cfg.sigma_mix
    b = stage(
        a["Tstar"], p02, PB, mass, r2, l3, l4, D, 10 * v2, phi[1], cfg, False, rpm=n
    )
    work = a["Lt"] + b["Lt"]
    eta = work / head(a, b)
    poly = ds(b["Tstar"], a["T0"], AL) / (C.R * m.log(a["p0"] / b["pstar"]))
    blade = (work + b["hv"]) / HT
    power = (mass * work * cfg.eta_mech - air * UP["Lk"]) * cfg.eta_gear
    if full:
        cfg = replace(cfg, psi=(a["psi"], b["psi"]))
        cfg.validate()
        geom = n, D, a["a1"], b["a1"], a["c2a"] / a["c1a"], b["c2a"] / b["c1a"], q
        t = cycle_at_flow(
            geom,
            UP,
            PB,
            p21,
            air,
            cfg,
            axial_exit=False,
            diameters=(D - L).reshape(2, 2),
        )
        t.update(
            nozzle=nozzle(t["stages"][1], air, D, cfg, area=None), exit_area_given=None
        )
        np.testing.assert_allclose(
            [st[k] for st in t["stages"] for k in ("l_c", "l_l")], L, rtol=0, atol=1e-10
        )
        return t
    # Геометрия на кромках и после смешения потерь первой ступени.
    post = D / 2 - m.sqrt((D / 2) ** 2 - a["A_post"] / m.pi)
    limits = [
        l2 - l1 - p.step,
        TAN * l2 / 1.65 - l2 + l1,
        TAN * POST - post + l2,
        l3 - post - p.step,
        TAN * (GAP - POST + l3 / 2) - l3 + post,
        l4 - l3 - p.step,
        TAN * l4 / 1.75 - l4 + l3,
    ]
    checks = [v * 100 - 1e-5 for v in limits]
    checks.extend(
        [
            (p.exit_max - b["c2"]) / 200,
            (b["c2"] - 0) / 200,
            (D / 2 - l4 - p.minhub) * 50,
            (p.speed - n * D * m.pi / 60) / 400,
        ]
    )
    eq = [power / C.target_W - 1]
    for j, st in enumerate((a, b)):
        ca = st["c2a"] / st["c1a"]
        ch = (
            st["c1"]
            * (st["Dc"] / (st["Dc"] - st["l_c"])) ** m.cos(m.radians(st["a1"])) ** 2
        )
        th = inv_h(h(st["T0"], AL) - ch**2 / 2, AL)
        ph = pressure_isentropic(st["T1"], th, st["p1"], AL)
        amin = p.alpha
        checks.extend(
            [
                (st["a1"] - amin) / 20,
                (30 - st["a1"]) / 20,
                ca - 0.65,
                p.kmax - ca,
                psi_max[j] - st["psi"],
                p.mach - ch / sound(th, AL),
                hub_reaction(st, ph) - p.minhub_reaction,
                1 - KN * n * n * st["A2"] / p.cap,
            ]
        )
    if p.mode == "gap":
        checks.extend(
            [
                eta - 0.87,
                0.93 - eta,
                blade - 0.88,
                0.95 - blade,
                poly - 0.9,
                0.91 - poly,
            ]
        )
    val = {"best": -poly, "gap": -gap}[p.mode]
    return val, np.array(eq), np.array(checks)


# Расход, q, две реактивности, четыре высоты / 20 мм, 5D, n/30000,
# два отклонения от оси (доли 20 и 10°), эквивалент зазора в мм.
HOT = [0.55, 0.485, 0.29, 0.34, 0.90, 1.0, 1.03, 1.17, 1.08, 1.225, 0.84, 0.81, 0.085]
OPEN = [0.80, 0.45, 0.26, 0.40, 0.90, 0.93, 1.0, 1.07, 0.86, 1.42, 0.84, 0.81, 0.50]


def fit(p, starts):
    bounds = [
        (0.43, 1.65),
        (0.29, 0.72),
        (0.06, 0.68),
        (0.07, 0.68),
        (p.hmin * 50, 1.6),
        (0.9, 1.9),
        (p.h3min * 50, 1.7),
        (0.9, 1.92),
        (p.dmin * 5, p.dmax * 5),
        (p.rpm[0] / 30000, p.rpm[1] / 30000),
        (0, 0.84),
        (0, 0.81),
        (0.001 if p.mode == "gap" else p.gap, p.gap),
    ]

    @lru_cache(maxsize=256)
    def trial(x):
        try:
            return model(x, p)
        except (ValueError, RuntimeError, ArithmeticError):
            return 10.0, np.full(1, 10.0), np.full(27 + 6 * int(p.mode == "gap"), -10.0)

    solutions = []
    for seed in starts:
        result = minimize(
            lambda x: trial(tuple(x))[0],
            np.clip(seed, *zip(*bounds)),
            bounds=bounds,
            method="SLSQP",
            constraints=[
                {"type": t, "fun": lambda x, i=i: trial(tuple(x))[i]}
                for i, t in [(1, "eq"), (2, "ineq")]
            ],
            options={"ftol": 5e-10, "maxiter": 85},
        )
        val, err, check = trial(tuple(result.x))
        if result.success and max(abs(err)) < 2e-9 and min(check) > -1e-8:
            solutions.append((val, result.x))
    if not solutions:
        raise ValueError(f"{p.name}: {result.message}, {err}, {min(check)}")
    return min(solutions, key=lambda z: z[0])[1]


disk = DiskGeometry(
    8, 42.5, 6, (28.83, 35.5, 49.5), (14.78, 24.785), (12.2, 9.46), 5.75, 0.75
)


def radial(t):
    return [
        radial_stage(st, t["geometry"], t["cfg"], "alpha_const", points=101)
        for st in t["stages"]
    ]


@lru_cache(maxsize=1)
def original():
    pars = s.settings(11.5, 22, 0.55, (0.22, 0.45), (1.08, 1.22), (0.95, 0.96))
    t = solve_angle_pair(pars, 11.5, 22)
    design = pd.read_csv(
        s.HERE.parents[2] / "Виноградов/Параметры профилей.csv", encoding="utf-8-sig"
    ).set_index(["Венец", "Сечение"])
    reference = vinogradov_inputs(
        t,
        radial(t),
        build_short_channel(pars, t, pars.rotor_aspects, 12),
        design,
        {"СА1": 28, "РК1": 61, "СА2": 47, "РК2": 59},
    )
    allsec = main_sections(reference, design)
    profiles = {
        k: measure_vinogradov_section(v, reference[k])
        for k, v in allsec.items()
        if k[0].startswith("РК")
    }
    return t, profiles, design


def blades(t):
    """Оценка нагрузок при подобном масштабировании исходных профилей, без перепрофилирования."""
    ref, sections, design = original()
    rd = radial(t)
    new = {}
    for i, (st, old) in enumerate(zip(t["stages"], ref["stages"])):
        scale = st["l_l"] / old["l_l"]
        for j in range(5):
            key = (f"РК{i + 1}", j)
            pr = sections[key]
            z = round(pr["Z"] * st["Dl"] / old["Dl"] / scale)
            width = pr["bax"] * scale
            new[key] = dict(
                pr,
                polygon=pr["polygon"] * scale,
                bax=width,
                area=pr["area"] * scale**2,
                radius=rd[i]["sections"].iloc[j].out_r,
                Z=z,
                x_le_m=-width,
                x_te_m=0.0,
            )
        np.testing.assert_allclose(
            new[key[0], 0]["area"] / new[key[0], 4]["area"], 2, rtol=1e-8
        )
    stack_rotors(new)
    strength = candidate_strength(t, new, rd, t["cfg"], req)
    results = []
    for i in (1, 2):
        b = blade_result(i, t, new, rd, strength, disk, req)
        old = design.loc[f"РК{i}"]
        flow = rd[i - 1]["sections"]
        for pos, side in [("in", "входа"), ("out", "выхода")]:
            b["data"][pos + "_flow_deg"] = flow[pos + "_beta"].to_numpy()
            b["data"][pos + "_metal_deg"] = old[f"Угол {side} по металлу, °"].to_numpy()
        results.append(b)
    return results


def regimes():
    nominal = Plan(
        "N1",
        alpha=11.0,
        phi=(0.95, 0.96),
        mode="best",
        speed=400.0,
        dmin=0.163,
        dmax=0.285,
        rpm=(18000, 49000),
    )
    yield (
        nominal,
        [
            OPEN,
            [1.04, 0.45, 0.255, 0.35, 0.90, 0.96, 1.05, 1.15, 1.08, 1, 0.25, 0.25, 0.5],
        ],
    )
    yield (
        replace(nominal, name="N2", dmin=0.180, dmax=0.180, rpm=(39500, 39500)),
        [OPEN],
    )
    yield Plan("N3", mode="best"), [HOT]
    yield Plan("N4", rpm=(36500, 36500)), [HOT]
    yield Plan("N5"), [HOT]
    yield Plan("N6", rpm=(37000, 37000)), [HOT]
    yield Plan("N7", rpm=(41000, 41000), dmin=0.198, dmax=0.198), [HOT]
    yield Plan("N8", rpm=(36250, 36250)), [HOT]


def gas_results(p, t):
    # В общей проверке для исходного осевого режима сохранено обозначение «0».
    baseline = p.name == "N0"
    row, stages = s.report(s.Case("0" if baseline else p.name, swirl=not baseline), t)
    for result in (row, *stages):
        result["case"] = p.name
    a, b = t["stages"]
    n = t["geometry"][0]
    L = a["Lt"] + b["Lt"]
    row.update(
        rpm=n,
        eta_power_pct=100 * L / HT,
        eta_blade_pct=100 * (L + b["hv"]) / HT,
        eta_mech_pct=100 * t["cfg"].eta_mech,
        eta_poly_pct=100
        * ds(b["Tstar"], a["T0"], AL)
        / (C.R * m.log(a["p0"] / b["pstar"])),
        A2_m2=b["A2"],
        prelim_rpm=m.sqrt(200 / KN / b["A2"]),
        Tstar_K=b["Tstar"],
        pstar_Pa=b["pstar"],
    )
    for st, r in zip([a, b], stages):
        r.update(
            sigma_prelim_MPa=KN * n * n * st["A2"], u1_m_s=st["u1"], u2_m_s=st["u2"]
        )
    hs = np.array([r[k] for r in stages for k in ["l_in_mm", "l_out_mm"]])
    if hs[0] < 18 - 1e-7 or (np.diff(hs) <= 0).any():
        raise ValueError(hs)
    targets = [
        (row[k], lo, hi)
        for k, lo, hi in [
            ("eta_tt_pct", 87, 93),
            ("eta_blade_pct", 88, 95),
            ("eta_poly_pct", 90, 91),
            ("eta_mech_pct", 99, 99.5),
        ]
    ]
    row["eta_ok"] = all(lo - 1e-7 <= x <= hi + 1e-7 for x, lo, hi in targets)
    if p.mode == "gap" and not row["eta_ok"]:
        raise ValueError("КПД после прямого расчёта не согласуются с поиском")
    return row, stages


# Отдельная гипотеза о геометрии и теплоотводе, без изменения исходных чертежей.
modified = replace(
    disk, hub_widths=(24.0, 22.0), web_widths=(12.0, 6.0), rim_depth_mm=3.0
)
CENTERS = (750.0, 700.0)
LM_EDGE = req["curve_points"][0, 0] * 1000 / (req["C_LM"] + m.log10(req["life_hours"]))


def limits(temp):
    """Два независимых столбца. Строгий LM и условная нижняя оценка для холодных зон."""
    temp = np.asarray(temp)
    lm = lm_sigma(
        temp * (req["C_LM"] + m.log10(req["life_hours"])), req["curve_points"]
    )
    return lm, np.where(temp < LM_EDGE, req["curve_points"][0, 1], lm)


def screening(d):
    return limits(d.T_K)[1] / d.peak_MPa


def mechanics(name, t, B):
    bol, _, _, tau = bolt_shear(
        t, disk, 1, 1.0, 2.0, 700.0, {650.0: 480.0, 700.0: 280.0}
    )
    for label, geometry, rim in [
        ("project", disk, (None, None)),
        ("shape", modified, (None, None)),
        ("thermal", modified, (1080.0, None)),
    ]:
        for i, b in enumerate(B, 1):
            tc = CENTERS[i - 1]
            tm = rim[i - 1] or b["T"]
            # Уточняем до допуска §9 для каждого диска отдельно.
            d, info = disk_case(geometry, b, tc, tm, 64, requirements=req)
            for n in (64, 128, 256, 512, 1024):
                finer, ref = disk_case(geometry, b, tc, tm, 2 * n, requirements=req)
                delta = abs(info["peak_MPa"] - ref["peak_MPa"])
                if delta <= 0.25:
                    break
                d, info = finer, ref
            else:
                raise ValueError("Не достигнута сходимость напряжений диска")
            fem = disk_fem(geometry, b, tc, tm, n)
            diff = np.abs(
                fem - d[["sr", "st"]].to_numpy().reshape(-1, 2, 2).mean(axis=1)
            ).max()
            if diff > 0.25 or abs(info["force_error_N"]) > 1e-5:
                raise ValueError("Нарушена проверка МКЭ или баланса сил")
            v, _ = disk_case(geometry, b, tc, tm, n, load=1.125, requirements=req)
            sigma = b["data"].sigma_normal_max_MPa.max()
            zone = d.allow_MPa.notna()
            cap = limits(b["T"])[1]
            yield {
                "case": name,
                "stage": i,
                "model": label,
                "n_blades": b["Z"],
                "root_mm": b["R"],
                "width_mm": b["width"],
                "force_N": b["N"],
                "blade_K": b["T"],
                "tension_MPa": b["data"].sigma_tension_MPa.max(),
                "blade_MPa": sigma,
                "blade1_k_900C": 230 / sigma
                if i == 1 and b["T"] <= 1173.15
                else np.nan,
                "blade_k_LM": b["data"].margin.min(),
                "blade_k_screen": cap / sigma,
                "center_K": CENTERS[i - 1],
                "rim_K": d.T_K.iloc[-1],
                "rim_MPa": d.peak_MPa.iloc[-1],
                "center_MPa": d.peak_MPa.iloc[0],
                "hole_MPa": d.st_hole.abs().max(),
                "peak_MPa": d.peak_MPa.max(),
                "known": zone.sum(),
                "rows": len(d),
                "disk_k_known": d.margin.min(),
                "disk_k_screen": screening(d).min(),
                "disk_k_plus12_screen": screening(v).min(),
                "bolt_MPa": bol.iloc[0, 4],
                "bolt_allow_MPa": tau,
                "mesh_delta_MPa": delta,
                "FEM_diff_MPa": diff,
                "force_error_N": info["force_error_N"],
            }


def cycle_target(v):
    """η*т.п = 0,90 при заданной абсолютной скорости выхода после смешения."""

    def f(t):
        Ts = inv_h(h(t, AL) - v * v / 2, AL)
        ps = pressure_isentropic(Ts, t, PB, AL)
        return ds(t, C.Tg, AL) - 0.90 * C.R * m.log(UP["p_g"] / ps)

    t = brentq(f, 750, C.Tg)
    w = integral(t, C.Tg, AL)
    gas = (
        C.target_W
        / C.eta_gear
        / (w * C.eta_mech - UP["Lk"] / (C.air_burn * (1 + UP["f"])))
    )
    area = gas * C.R * inv_h(h(t, AL) - v * v / 2, AL) / (PB * v)
    return w, gas, area


def envelope():
    """Верхняя граница работы при α1 ≥ 11° для двух ограничений окружной скорости."""
    ang = m.radians(11)
    vm = 206.685
    work, mass, _ = cycle_target(vm)

    def static(v):
        return inv_h(h(C.Tg, AL) - v * v / 2, AL)

    sonic = brentq(lambda v: v - sound(static(v), AL), 100, 900)

    def vmax(d):
        def residual(v):
            T = static(v)
            p = pressure_isentropic(C.Tg, T, UP["p_g"], AL) * (PB / UP["p_g"]) ** 0.10
            return m.pi * 0.018 * (d - 0.018) * v * m.sin(ang) * p / (C.R * T) - mass

        return brentq(residual, 0, sonic)

    # При меньшем D оценка c1 выше, при большем выше оценка u.
    ranges = [0.1625, 0.166, 0.175, 0.19, 0.25, np.inf]
    for lo, hi in itertools.pairwise(ranges):
        v = vmax(lo)
        u = 400 * (1 - 0.018 / hi)
        first = v * (m.cos(ang) + 1.5 * m.sin(ang) * m.tan(m.radians(20)))
        last = sonic * m.cos(ang) + vm * m.sin(m.radians(10))
        # Вторая граница с тем же приближённым ограничением M у втулки, что и при поиске.
        # Для Q<=1.143 функция x/Q**(x*x) растёт на [0,1], x=cos(α).
        Q = 1 + 0.018 / (hi - 0.036)
        cu_max = sonic * m.cos(ang) / Q ** (m.cos(ang) ** 2)
        yield {
            "euler_hub426_kJ_kg": 426
            * (1 - 0.018 / hi)
            * (first + cu_max + vm * m.sin(m.radians(10)))
            / 1000,
            "D_min_mm": lo * 1000,
            "D_max_mm": hi * 1000,
            "u_max_m_s": u,
            "c1_max_m_s": v,
            "gas_max_kg_s": mass,
            "work_min_kJ_kg": work / 1000,
            "euler_upper_kJ_kg": u * (first + last) / 1000,
        }


def rim_k(b, n):
    ratio = n / (b["omega"] * 30 / m.pi)
    equiv = dict(b, N=b["N"] * ratio**2, omega=n * m.pi / 30)
    d, _ = disk_case(disk, equiv, CENTERS[0], b["T"], 64, requirements=req)
    return d.margin.iloc[-1]


def initial(t, b):
    # Фиксированная геометрия и температуры исходного блиска. n меняет центробежные силы.
    n = t["geometry"][0]
    required = req["required_margin"]
    upper = n * m.sqrt(
        b["data"].allowable_MPa.iloc[0] / required / b["data"].sigma_tension_MPa.max()
    )
    lower = brentq(lambda rpm: rim_k(b, rpm) - required, n, 60000)
    print(
        f"РК1, предел только по растяжению {upper:.2f} об/мин, обод достигает k={required} при {lower:.2f}"
    )
    w, g, area = cycle_target(150.0)
    print(f"При 150 м/с L={w / 1000:.4f} кДж/кг, Gг={g:.6f} кг/с, A2+={area:.7f} м²")
    for key, A in [("project", t["stages"][1]["A2"]), ("cycle_150", area)]:
        for sigma in (120.0, 150.0, 180.0, 200.0):
            rpm = m.sqrt(sigma / (KN * A))
            yield {
                "basis": key,
                "area_m2": A,
                "Kn": KN,
                "sigma_MPa": sigma,
                "limit_rpm": rpm,
                "fixed_rim_k": rim_k(b, rpm) if key == "project" else np.nan,
                "fixed_blade_top_rpm": upper,
                "fixed_rim_min_rpm": lower,
            }


def main():
    np.testing.assert_allclose(
        [C.pi_k, C.target_W, C.Tg, req["life_hours"], req["required_margin"]],
        [5, 110000, 1250, 1000, 1.20],
    )
    ref = original()[0]
    base_blades = blades(ref)
    results = {
        "speed": list(initial(ref, base_blades[0])),
        "bound": list(envelope()),
        "cases": [],
        "stages": [],
        "strength": [],
        "sections": [],
    }

    def record(plan, t, B):
        data, stages = gas_results(plan, t)
        results["cases"].append(data)
        results["stages"].extend(stages)
        results["strength"].extend(mechanics(plan.name, t, B))
        for b in B:
            fields = [
                "rotor",
                "section",
                "r_m",
                "F_mm2",
                "N_N",
                "sigma_tension_MPa",
                "sigma_normal_max_MPa",
                "allowable_MPa",
                "margin",
                "in_flow_deg",
                "in_metal_deg",
                "out_flow_deg",
                "out_metal_deg",
            ]
            results["sections"].extend(
                b["data"][fields].assign(case=plan.name).to_dict("records")
            )

    record(Plan("N0", mode="best"), ref, base_blades)
    np.testing.assert_allclose(
        results["cases"][0]["eta_tt_pct"], 70.20531, rtol=0, atol=0.00001
    )
    for plan, starts in regimes():
        x = fit(plan, starts)
        t = model(x, plan, True)
        B = blades(t)
        record(plan, t, B)
        if plan.name == "N5":

            def thermal(tm, blade=B[0]):
                d, _ = disk_case(modified, blade, CENTERS[0], tm, 256, requirements=req)
                return screening(d).min() - req["required_margin"]

            print("Предельная T первого обода, К", brentq(thermal, 1080.0, B[0]["T"]))
    candidates = []
    for data in results["cases"]:
        key = data["case"]
        assessed = [
            r
            for r in results["strength"]
            if r["case"] == key and r["model"] == "thermal"
        ]
        # Только отбор для дальнейшей проработки. Пробелы в LM не считаются прохождением.
        k = np.min([[r["blade_k_screen"], r["disk_k_screen"]] for r in assessed])
        data["conditional_k_min"] = k
        data["LM_complete"] = all(
            r["known"] == r["rows"] and np.isfinite(r["blade_k_LM"]) for r in assessed
        )
        if (
            data["eta_ok"]
            and abs(data["D_mm"] / 1000 - s.D0) < 1e-8
            and k >= req["required_margin"]
            and assessed[0]["blade1_k_900C"] >= req["required_margin"]
        ):
            candidates.append(data)
    if candidates:
        print(
            "Условный выбор при исходном диаметре",
            max(candidates, key=lambda row: row["delta_equiv_mm"])["case"],
        )
    for row in results["bound"]:
        row["rules_out_target"] = (
            max(row["euler_upper_kJ_kg"], row["euler_hub426_kJ_kg"])
            < row["work_min_kJ_kg"]
        )
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(
            s.HERE / ("rpm18_" + name + ".csv"), index=False, float_format="%.11g"
        )


if __name__ == "__main__":
    main()
