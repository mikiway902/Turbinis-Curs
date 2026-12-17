"""Два блиска с пересчётом профилей и потерь до сходимости. См. PROFILE_CLOSURE.md."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from math import pi, radians, sin
from pathlib import Path

import midpoints as mid
import numpy as np
import pandas as pd
from scipy.optimize import brentq

# isort: split
from modules.geometry.vinogradov import analytic_walls, fit_section
from modules.selection import measure_vinogradov_section
from modules.thermo.gas import balances

ref = mid.ref
OUT = Path(__file__).resolve().parents[3] / "export/CSV/PROFILE_CLOSURE"
ROWS = ("СА1", "РК1", "СА2", "РК2")
HEIGHTS = np.array([18.0, 19.85, 20.70, 22.00]) / 1000


@dataclass(frozen=True)
class Row:
    count: int
    root_width: float
    tip_width: float
    root_angle: float
    tip_angle: float
    incidence: float = 0.0
    area_scale: float = 1.0


@dataclass(frozen=True)
class Plan:
    name: str
    rows: tuple[Row, ...]
    gap: float
    taper: bool = False
    pressure_split: float = mid.Q
    heights_mm: tuple[float, ...] = tuple(1000 * HEIGHTS)

    def point(self, phi, psi):
        return gas_point(
            self.gap, phi, psi, q=self.pressure_split, heights_m=np.asarray(self.heights_mm) / 1000
        )


MAX_GAP_MM = 0.30
MIN_GAP_MM = 1000 * mid.MID.delta_rel * max(HEIGHTS[1::2])
TARGET = 91.5

# Размеры в мм. Установка и осевая ширина интерполируются по доле расхода.
COMPACT = (
    Row(22, 12, 12, 19, 17),
    Row(41, 10, 9, 36, 23, 4),
    Row(31, 10.45, 10.45, 25, 21),
    Row(39, 12.5, 10.5, 41, 27.5, 2, 1.05),
)
Z_ROWS = (
    Row(20, 12, 12, 18, 16),
    Row(39, 10, 8.6, 35, 22, 4, 1.22),
    Row(29, 10.45, 10.45, 24.5, 20.5),
    Row(37, 12.5, 10.5, 39.5, 26.5, 2, 1.05),
)
PLANS = [
    Plan("Insert", COMPACT, 0.30),
    *(Plan(f"Z{g}", Z_ROWS, g / 100, taper=True) for g in (30, 25, 20, 16)),
]


def gas_point(gap, phi, psi, *, q=mid.Q, heights_m=HEIGHTS):
    """Физический рабочий зазор, одинаковый для обоих РК. Относительный минимум сохраняется."""
    if heights_m.shape != (4,) or not np.all(np.diff(heights_m) > 0) or heights_m[0] <= 0:
        raise ValueError("Нужны четыре положительные возрастающие высоты канала")
    minimum = 1000 * mid.MID.delta_rel * max(heights_m[1::2])
    if not minimum <= gap <= MAX_GAP_MM:
        raise ValueError(f"Рабочий зазор вне [{minimum:g}, {MAX_GAP_MM:g}] мм")
    cfg = replace(mid.MID, phi=tuple(phi), psi=tuple(psi), delta_min=gap / 1000)
    t = mid.solve(cfg, gap_mm=gap, heights_m=heights_m, q=q)
    np.testing.assert_allclose([s["delta"] * 1000 for s in t["stages"]], gap, atol=1.0e-10, rtol=0.0)
    return t


def state(plan, coef):
    t = plan.point(coef[::2], coef[1::2])
    cfg = t["cfg"]
    rd = ref.r.radial(t)
    _, _, a1, a2, k1, k2, q = t["geometry"]
    a, b = t["stages"]
    settings = ref.r.s.settings(a1, a2, q, (a["rho"], b["rho"]), (k1, k2), cfg.phi, t["cfg"])
    aspects = np.array(plan.heights_mm) / np.array([row.root_width for row in plan.rows])
    settings = replace(
        settings, stator_axial_aspects=tuple(aspects[::2]), rotor_aspects=tuple(aspects[1::2])
    )
    ch = ref.r.build_short_channel(settings, t, settings.rotor_aspects, 12)
    return t, rd, ch


def section(spec, area, gamma, wedge, rotor):
    """Длины обводов нужны только для прежнего сравнения потерь."""
    sec = fit_section(spec, area, gamma, wedge, rotor)
    walls = analytic_walls(sec, spec["bax"] / 160**2)
    wet = sum(np.linalg.norm(np.diff(side, axis=0), axis=1).sum() for side in walls)
    return sec, wet, sec.blade.metadata["throat_m"]


def areas(plan, rd):
    ratios = {row: np.linspace(1, 0.5, 5) for row in ("РК1", "РК2")}
    if plan.taper:
        radii = rd[0]["sections"].out_r.to_numpy()
        fraction = (radii - radii[0]) / (radii[-1] - radii[0])
        ratios["РК1"] = 0.5 + 0.5 * (1 - fraction) ** 3
    return ratios


def profiles_at(plan, co):
    t, rd, ch = state(plan, co)
    counts = {n: p.count for n, p in zip(ROWS, plan.rows, strict=True)}
    zeta = {n: [] for n in ROWS}
    shapes = {}
    ratios = areas(plan, rd)
    for key, s, inp, area in mid.sections(t, rd, ch, counts):
        row, j = key
        i = ROWS.index(row)
        rotor = i % 2 == 1
        if rotor:
            area *= ratios[row][j] / (1.0 - j / 8.0)
        par = plan.rows[i]
        gamma = par.root_angle + (par.tip_angle - par.root_angle) * j / 4
        width = par.root_width + (par.tip_width - par.root_width) * j / 4
        spec = dict(
            s,
            bax=width / 1000,
            rLE=inp["Радиус входной кромки, мм"] / 1000,
            rTE=inp["Радиус выходной кромки, мм"] / 1000,
            beta_in_metal=s["beta_in_flow"] + par.incidence,
            trailing_wedge_deg=4,
        )
        flow = rd[i // 2]["sections"].iloc[j]
        T, V = (flow.out_T, flow.out_w) if rotor else (flow.in_T, flow.in_c)
        wedge = (30 if i == 0 else 28) if not rotor else 10
        try:
            a, wet, throat = section(spec, area * par.area_scale if rotor else None, gamma, wedge, rotor)
        except ValueError as exc:
            raise ValueError(f"{plan.name} {key} {exc}") from exc
        shapes[key] = (a, spec)
        chord = a.blade.metadata["chord_m"]
        Re = (
            s["Re_times_mu"]
            * chord
            / s["chord"]
            / (1.716e-5 * (T / 273.15) ** 1.5 * 383.55 / (T + 110.4))
        )
        span = spec["pitch"] * sin(radians(s["beta_out_actual_flow"]))
        fr = 0.074 * Re ** (-0.2) * wet / throat
        edge = 0.4 * spec["rTE"] / (span if rotor else throat)
        loss = fr * (1 + 2 * span / spec["height_out"]) + edge
        if not 0 < loss < 1:
            raise ValueError((key, loss))
        zeta[row].append((s["mass_fraction"], V**2, loss))
    estimated = []
    for row in ROWS:
        f, w, z = np.array(zeta[row]).T
        estimated.append(np.sqrt(1 - np.trapezoid(w * z, f) / np.trapezoid(w, f)))
    return t, rd, ch, shapes, np.array(estimated)


def converge(plan, tol=1e-5, *, target=TARGET):
    """Ускорение Андерсона для четырёх коэффициентов, с контролем невязки на полных контурах."""
    co = np.array([0.907, 0.91, 0.93, 0.93])
    history = []
    pairs = []
    for step in range(14):
        t, rd, ch, shapes, new = profiles_at(plan, co)
        delta = new - co
        pairs.append((co.copy(), delta))
        m = mid.metrics(t)
        err = float(np.max(abs(delta)))
        history.append(
            dict(
                iteration=step + 1,
                eta_tt_pct=m["eta_tt_pct"],
                G=m["gas_kg_s"],
                max_delta=err,
                **dict(zip(("phi1", "psi1", "phi2", "psi2"), co, strict=True)),
                **dict(zip(("new_phi1", "new_psi1", "new_phi2", "new_psi2"), new, strict=True)),
            )
        )
        if err < tol:
            break
        if step == 0:
            co = co + 0.65 * delta
        else:
            x, e = [np.array(z) for z in zip(*pairs[-5:], strict=True)]
            d = np.diff(e, axis=0).T
            co = new - (np.diff(x, axis=0).T + d) @ np.linalg.lstsq(d, delta, rcond=1e-4)[0]
    else:
        raise ValueError("Коэффициенты скорости не согласованы")
    profiles = {k: measure_vinogradov_section(*a) for k, a in shapes.items()}
    f = mid.audit_design(plan.name, t, rd, ch, profiles, area_ratios=areas(plan, rd))
    losses = f["losses"].set_index("Венец").loc[list(ROWS)]
    np.testing.assert_allclose(losses["Коэффициент по ч. 2"], new, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(losses["Коэффициент в ступени"], co, atol=1e-8, rtol=0.0)
    f["history"] = pd.DataFrame(history)
    f["stations"] = mid.gas_stations(t, ch)
    f["balances"] = balances(t)
    f["flow"] = pd.DataFrame(t["stages"]).assign(stage=[1, 2])
    f["stage_split"] = stage_split(f["flow"], plan.gap)
    f["profiles"]["back_angle"] = [p["gamma_back_deg"] for p in profiles.values()]
    f["profiles"]["t_b"] = [p["pitch"] / p["chord"] for p in profiles.values()]
    m, rows = mid.evaluate(plan.name, t)
    f["stages"] = pd.DataFrame(rows)
    m.update(
        max_delta=err,
        max_flow_ratio=losses["G / G кр"].max(),
        max_D=f["profiles"]["Местное расширение"].max(),
        max_back=f["profiles"].back_angle.max(),
        max_pitch=f["profiles"].t_b.max(),
        min_pitch=f["profiles"].t_b.min(),
        min_K=f["blade_strength"].K_total.min(),
        max_M=f["radial_checks"].M_max.max(),
    )
    m.pop("gap_equiv_mm")
    m.pop("gap_reduction_pct")
    nominal = plan.point(mid.MID.phi, mid.MID.psi)
    m.update(
        hot_gap_mm=plan.gap,
        shrouded=False,
        eta_preset_pct=mid.metrics(nominal)["eta_tt_pct"],
        eta_recover_gap_pct=100 * (m["Lt_kJ_kg"] + m["hgap_kJ_kg"]) / m["Hstar_kJ_kg"],
        deficit_kJ_kg=target / 100 * m["Hstar_kJ_kg"] - m["Lt_kJ_kg"],
    )
    f["summary"] = pd.DataFrame([m])
    if m["max_flow_ratio"] >= 1:
        raise ValueError("Недостаточная площадь горла")
    f["losses"]["ζ концевые по ч. 2"] = (
        f["losses"]["ζ по ч. 2"] - f["losses"]["ζ трения"] - f["losses"]["ζ кромочные"]
    )
    detail = f["loss_sections"]
    detail["ζ концевые по ч. 2"] = detail["ζ концевые"] * detail["ζ трения"] / detail["ζ профильные"]
    detail["ζ по ч. 2"] = detail["ζ профильные"] + detail["ζ концевые по ч. 2"]
    f["requirements"] = requirements(plan.gap, co, plan=plan, target=target)
    f["clearance"], f["alternative_material"] = sensitivity(f)
    if plan.name == "Z16":
        f["coordinates_Z16"] = coordinates(profiles)
    return f


def stage_split(flow, gap):
    """Доли нормированы отдельно для каждой пары. Перепад всей турбины вычисляется по крайним давлениям."""
    result = []
    for key in ("H0", "Hstar", "Lt"):
        a, b = flow[key].to_numpy() / 1000
        result.append(
            {
                "hot_gap_mm": gap,
                "quantity": key,
                "I_kJ_kg": a,
                "II_kJ_kg": b,
                "I_minus_II_kJ_kg": a - b,
                "I_pct": 100 * a / (a + b),
                "II_pct": 100 * b / (a + b),
            }
        )
    return pd.DataFrame(result)


def requirements(gap, co, *, plan=None, target=TARGET):
    """Только обратная оценка по циклу. Для гипотетических коэффициентов профили не строятся."""

    def solve(values):
        point = partial(gas_point, gap) if plan is None else plan.point
        return mid.metrics(point(values[::2], values[1::2]))["eta_tt_pct"]

    def scale(k):
        return np.sqrt(1 - k * (1 - co**2))

    k = brentq(lambda x: solve(scale(x)) - target, 0.0, 1.0)
    return pd.DataFrame(
        [
            {
                "hot_gap_mm": gap,
                "eta_ideal_first_rows_pct": solve(np.r_[1.0, 1.0, co[2:]]),
                "eta_required_pct": solve(scale(k)),
                "required_zeta_factor": k,
                "reduction_pct": 100 * (1 - k),
                **dict(zip(("phi1", "psi1", "phi2", "psi2"), scale(k), strict=True)),
            }
        ]
    )


def coordinates(profiles):
    frames = []
    for (row, j), p in profiles.items():
        poly = np.vstack((p["suction"], p["pressure"][-2::-1]))
        frames.append(
            pd.DataFrame(
                {
                    "row": row,
                    "j": j,
                    "point": np.arange(len(poly)),
                    "r_mm": p["radius"] * 1000,
                    "x_mm": poly[:, 0] * 1000,
                    "y_mm": poly[:, 1] * 1000,
                    "axial_mm": (poly[:, 0] + p["x_le_m"]) * 1000,
                    "shifted_y_mm": (poly[:, 1] + p.get("tangential_shift_m", 0)) * 1000,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def sensitivity(f):
    """Рост радиуса от 20 °C и отдельная проверка замены материала всего блиска."""
    r = ref.r
    result = []
    alternative = []
    omega = f["summary"].rpm.iloc[0] * pi / 30
    gap = f["summary"].hot_gap_mm.iloc[0]
    for b in f["blade_strength"].itertuples():
        load = {"R": b.R_mm, "width": b.width_mm, "Z": b.Z, "N": b.force_N, "rho": b.rho, "omega": omega}
        center = r.CENTERS[b.rotor - 1]
        force = f["blade_forces"].loc[f["blade_forces"].rotor == b.rotor].sort_values("r_m")
        for flat in [False, True] if b.T_K > 1073.15 else [False]:
            props = partial(ref.a.thermal_properties, flat=flat)
            req = {
                "material": "ЖС6К",
                "life_hours": b.life_h,
                "curve_points": None,
                "disk_properties": props,
                "required_margin": 1.2,
            }
            d, _ = r.disk_case(r.disk, load, center, b.T_K, 128, requirements=req)
            E, nu, eps = props(b.T_K)
            z = d.iloc[-1]
            # Осесимметричное плоское напряжённое состояние. На пере только удлинение от растяжения.
            dr = b.R_mm * (eps + 1e6 * (z.st - nu * z.sr) / E)
            dl = 1000 * np.trapezoid(eps + force.sigma_tension_MPa.to_numpy() * 1e6 / E, force.r_m)
            result.append(
                {
                    "rotor": b.rotor,
                    "E_over_800": "flat" if flat else "linear",
                    "blade_K": b.T_K,
                    "disk_growth_mm": dr,
                    "blade_growth_mm": dl,
                    "tip_growth_mm": dr + dl,
                    "example_cold_mm": MAX_GAP_MM,
                    "hot_gap_mm": gap,
                    "required_case_growth_mm": gap - MAX_GAP_MM + dr + dl,
                    "opening_limit_mm": MAX_GAP_MM - gap,
                    "closing_to_touch_mm": gap,
                }
            )
        # ЖС6У. Плотность меняет центробежные нагрузки на перо и диск, газовые изгибающие моменты прежние.
        rho = r.req["density_kg_m3"]
        ratio = rho / b.rho
        load.update(N=b.force_N * ratio, rho=rho)
        peak = (force.sigma_normal_max_MPa + force.sigma_tension_MPa * (ratio - 1)).max()
        variants = [("base", r.disk, b.T_K), ("shape", r.modified, b.T_K)]
        if b.T_K > 1080.0:
            variants.append(("shape_cooled", r.modified, 1080.0))
        for label, geom, rim in variants:
            d, info = r.disk_case(geom, load, center, rim, 128, requirements=r.req)
            strict, screen = r.limits([rim])
            alternative.append(
                {
                    "rotor": b.rotor,
                    "model": label,
                    "material": r.req["material"],
                    "rho": rho,
                    "T_blade_rim_K": rim,
                    "blade_MPa": peak,
                    "K_blade_LM": strict[0] / peak,
                    "K_blade_screen": screen[0] / peak,
                    "disk_peak_MPa": info["peak_MPa"],
                    "K_disk_known": info["known_min_margin"],
                    "unknown_fraction": info["unknown_fraction"],
                    "K_disk_screen": r.screening(d).min(),
                }
            )
    return pd.DataFrame(result), pd.DataFrame(alternative)


def calculate():
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases = list(pool.map(converge, PLANS))
    return {
        key: pd.concat(
            [f[key].assign(case=p.name) for p, f in zip(PLANS, cases, strict=True) if key in f],
            ignore_index=True,
        )
        for key in dict.fromkeys(k for f in cases for k in f)
    }


def export(frames):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")


if __name__ == "__main__":
    frames = calculate()
    export(frames)
    print(
        frames["summary"][
            ["case", "hot_gap_mm", "eta_tt_pct", "power_kW", "min_K", "max_delta"]
        ].to_string(index=False)
    )
