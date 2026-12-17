"""Два открытых РК по учебному расчёту. Источники и границы в docs/project/BOOK90.md."""

from dataclasses import dataclass, replace
from functools import partial
from math import log, pi
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BOOK_DEFAULTS, Config, DiskGeometry
from .dxf.profiles import edge_chord, profile_metal_edges
from .efficiency import metrics
from .geometry.cascade import geometry_id, rotor_taper_report
from .geometry.vinogradov import fit_section
from .mechanics.disks import alloy, bolt_shear, disk_case, disk_fem
from .mechanics.kozhukhov import strength_1000
from .mechanics.materials import (
    STRENGTH_REQUIREMENTS,
    ZHS6K_DENSITY,
    ZHS6K_HANDBOOK,
    ZHS6U_YIELD,
    zhs6k_lm_points,
    zhs6k_properties,
)
from .mechanics.strength import lm_sigma, ukr_rotor_strength
from .reference import GEOMETRY
from .selection import (
    channel_at_widths,
    measure_vinogradov_section,
    optimal_pitch_report,
    stack_rotors,
    vinogradov_inputs,
)
from .thermo.cycle import solve_fixed_rings
from .thermo.gas import balances, cp_true, radial_stage, station_table, summary_table
from .thermo.losses import drawing_schedule

PROFILE_INPUT = Path(__file__).resolve().parents[1] / "Виноградов/Параметры профилей.csv"
DISK = DiskGeometry(8, 42.5, 6, (28.83, 35.5, 49.5), (14.78, 24.785), (12.2, 9.46), 5.75, 0.75)

# Сохранены габарит 24,785 мм, посадка, радиус болтов и размеры обода.
TRIAL_DISK = replace(DISK, hub_widths=(24.0, DISK.hub_widths[1]), web_widths=(DISK.web_widths[0], 6.0))


@dataclass(frozen=True)
class Row:
    count: int
    width_mm: tuple[float, ...]
    inlet_wedge_deg: tuple[float, ...]
    stagger_deg: tuple[float, float] | None = None
    chord_mm: tuple[float, float] | None = None
    incidence_deg: tuple[float, ...] = (0.0, 0.0)
    outlet_wedge_deg: tuple[float, ...] = (4.0, 4.0)
    root_mm2: float | None = None

    def section(self, fraction):
        """СА задаётся установкой, РК — хордой b = bа / sin γ (ч. 1, с. 82)."""

        def at(values):
            return np.interp(fraction, np.linspace(0, 1, len(values)), values)

        width = at(self.width_mm)
        if self.chord_mm is None:
            angle = at(self.stagger_deg)
        else:
            chord = at(self.chord_mm)
            if not 0 < width < chord:
                raise ValueError("Для РК требуется 0 < bа < b")
            angle = np.degrees(np.arcsin(width / chord))
        return (
            width / 1000,
            angle,
            at(self.incidence_deg),
            at(self.inlet_wedge_deg),
            at(self.outlet_wedge_deg),
        )


# Размеры от втулки к периферии. Корневые площади — вход геометрии, без подбора по запасу.
ROWS = {
    "СА1": Row(20, (12, 12), (30, 30), stagger_deg=(17.3, 15.2)),
    # У РК1 β₁ < 30° на всех пяти радиусах. Рис. 29 не экстраполируем.
    "РК1": Row(
        39,
        (10, 7.6),
        (10, 12),
        chord_mm=(21.6, 20.5),
        incidence_deg=(10, -2),
        outlet_wedge_deg=(4, 2),
        root_mm2=44.6950080243,
    ),
    "СА2": Row(29, (10.45, 10.45), (28, 28), stagger_deg=(22.8, 19.0)),
    # РК2, q = 0, 0.5, 1. Внешние три клина 40°, 38°, 36° по полосе рис. 29.
    "РК2": Row(
        37,
        (12.5, 10, 8.5),
        (10, 40, 36),
        chord_mm=(22.4, 21.6),
        incidence_deg=(2, -10),
        outlet_wedge_deg=(4, 2),
        root_mm2=34.4267969018,
    ),
}


def cycle(gap_mm=0.25, *, phi=0.97, psi=0.96, mu=0.90, rpm=37100, exits=(81.969486139, 81.9)):
    """Решение при заданных высотах, углах выхода и горячем зазоре без бандажа."""
    if rpm <= 0:
        raise ValueError("Частота вращения должна быть положительной")
    if not 0 < gap_mm <= 0.30:
        raise ValueError("Рабочий зазор должен быть больше нуля и не более 0,30 мм")
    cfg = Config(
        eta_pc=0.86,
        eta_mech=0.9925,
        phi=(phi, phi),
        psi=(psi, psi),
        mu=mu,
        delta_min=gap_mm / 1000,
        Kn=2 * pi * ZHS6K_DENSITY / (3600 * (1 + log(2))) * 1e-6,
    )
    return solve_fixed_rings(
        cfg,
        diameter_m=GEOMETRY[1],
        rpm=rpm,
        q=0.48242813094,
        heights_m=np.array([18.0, 19.85, 20.70, 22.00]) / 1000,
        exits=exits,
    )


def rotor_sections(radial, delta):
    """Пять долей расхода в пределах пера. Кольцо газа до корпуса остаётся полным."""
    flows = {"in": radial["inlet"], "out": radial["outlet"]}
    f = np.linspace(0, 1, 5)
    fields = {"mass_fraction": f}
    for side, flow in flows.items():
        tip = flow.r.iloc[-1] - delta
        if tip <= flow.r.iloc[0]:
            raise ValueError("Зазор превышает высоту кольца")
        through_span = np.interp(tip, flow.r, flow.mass)
        for key in ["r", "beta", "p", "T", "w", "M_w"]:
            fields[f"{side}_{key}"] = np.interp(f * through_span, flow.mass, flow[key])
    return pd.DataFrame(fields)


def build_profiles(t, design, *, rows=None):
    """Виноградов, пять сечений по доле расхода. В расчёт φ и ψ не входят."""
    rd = [radial_stage(s, t["geometry"], t["cfg"], "alpha_const") for s in t["stages"]]
    rows = ROWS if rows is None else rows
    widths = np.array([rows[name].width_mm[0] for name in ROWS]) / 1000
    ch = channel_at_widths(t, widths, 12)
    for r, stage in zip(rd, t["stages"], strict=True):
        r["blade_sections"] = rotor_sections(r, stage["delta"])
    specs = vinogradov_inputs(t, rd, ch, design, {n: rows[n].count for n in ROWS})
    profiles = {}
    for key, s in specs.items():
        name, j = key
        row = rows[name]
        f = s["mass_fraction"]
        if row.root_mm2 is not None:
            delta = t["stages"][int(name[-1]) - 1]["delta"]
            s["height_in"] -= delta
            s["height_out"] -= delta
        inp = design.loc[key]
        width, angle, incidence, inlet_wedge, outlet_wedge = row.section(f)
        spec = dict(
            s,
            bax=width,
            rLE=inp["Радиус входной кромки, мм"] / 1000,
            rTE=inp["Радиус выходной кромки, мм"] / 1000,
            beta_in_metal=s["beta_in_flow"] + incidence,
            trailing_wedge_deg=outlet_wedge,
        )
        area = None if row.root_mm2 is None else row.root_mm2 * (1 - f / 2) * 1e-6
        try:
            candidate = fit_section(spec, area, angle, inlet_wedge, area is not None)
            profiles[key] = measure_vinogradov_section(candidate, spec)
        except ValueError as exc:
            raise ValueError(f"{name}, сечение {j}: {exc}") from exc
    stack_rotors(profiles)
    return rd, ch, profiles


def stagger_estimate(beta1, beta2):
    """Михальцев и Моляков, ч. 1, с. 82. Приближённый угол установки РК в градусах."""
    delta = beta1 - beta2
    return 70 - 0.127 * delta - 0.0041 * delta**2


def profile_report(profiles, cfg):
    """Сравнение с ориентирами ч. 1, с. 80–83 без подбора допусков к ним."""
    pitch = optimal_pitch_report(profiles)
    detail = []
    for (name, j), p in profiles.items():
        key = (
            "max_thickness_stator_over_chord"
            if name.startswith("СА")
            else "max_thickness_rotor_over_chord"
        )
        # Ч. 2, (1), (8), с. 14. Кромка уже входит в заданные φ, ψ.
        coefficient = (cfg.phi if name.startswith("СА") else cfg.psi)[int(name[-1]) - 1]
        opening = (
            p["throat_m"]
            if name.startswith("СА")
            else p["pitch"] * np.sin(np.radians(p["beta_out_actual_flow"]))
        )
        rotor = name.startswith("РК")
        beta1, beta2 = p["beta_in_flow"], p["beta_out_actual_flow"]
        gamma = stagger_estimate(beta1, beta2) if rotor else np.nan
        detail.append(
            {
                "Венец": name,
                "Сечение": j,
                "Высота на выходе, мм": 1000 * p["height_out"],
                "F, мм²": p["area"] * 1e6,
                "bа, мм": p["bax"] * 1000,
                "b на чертеже, мм": edge_chord(profile_metal_edges(p)[0])[0],
                "Угол входа по металлу, °": p["beta_in_metal"],
                "Угол выхода по металлу, °": p["beta_out_metal"],
                "Входной клин γ₁, °": p["inlet_wedge_deg"],
                "Выходной клин γ₂, °": p["trailing_wedge_deg"],
                "Вход по металлу минус поток, °": p["beta_in_metal"] - beta1,
                "β₁ в пределах рис. 29": rotor and 30 <= beta1 <= 150,
                "Установка по с. 82, °": gamma,
                "bа по с. 82 при заданной хорде, мм": p["chord"] * 1000 * np.sin(np.radians(gamma)),
                "Макс. толщина, мм": p["maximum_thickness_m"] * 1000,
                "Установка, °": p["stagger_deg"],
                "Затылочный угол, °": p["gamma_back_deg"],
                "Горло, мм": p["throat_m"] * 1000,
                "Ошибка угла горла, °": p["throat_angle_deg"] - p["beta_out_actual_flow"],
                "Местное расширение": p["max_reduced_expansion"],
                "Входная кромка, мм": 2000 * p["rLE"],
                "Выходная кромка, мм": 2000 * p["rTE"],
                "ζ по коэффициенту скорости": 1 - coefficient**2,
                "ζ кромки": 0.2 * p["te"] / opening,
                "s₂/a": p["te_over_throat"],
                "Ориентир s₂/a": p["book_te_over_throat"],
                "Ориентир cmax/b": BOOK_DEFAULTS[key],
            }
        )
    report = pitch.merge(pd.DataFrame(detail), on=["Венец", "Сечение"], validate="one_to_one")
    for name, group in report.groupby("Венец"):
        chords = group.sort_values("Сечение")[["b, мм", "b на чертеже, мм"]]
        direction = 1 if name.startswith("СА") else -1
        if not (direction * np.diff(chords, axis=0) > 0).all():
            raise ValueError(f"{name}. Нарушено изменение хорды от втулки к периферии")
    return report


def _requirements(grade):
    if grade == "ЖС6У":
        return dict(STRENGTH_REQUIREMENTS, disk_properties=alloy), ZHS6U_YIELD
    if grade != "ЖС6К":
        raise ValueError(f"Нет данных сплава {grade}")
    return {
        "life_hours": 1000,
        "C_LM": 20.0,
        "required_margin": 1.2,
        "density_kg_m3": ZHS6K_DENSITY,
        "curve_points": zhs6k_lm_points(20.0),
        "disk_properties": partial(zhs6k_properties, flat=True),
    }, ZHS6K_HANDBOOK[:, :2]


def _cold_check(d, req):
    """Порог для зон ниже данных и отдельный сценарий при граничной прочности.

    Никаких замен в allow_MPa, margin или status. Выше верхней границы
    даже условная оценка не выдаётся.
    """
    factor = req["C_LM"] + np.log10(req["life_hours"])
    lower, reference = req["curve_points"][0]
    t_min = lower * 1000 / factor
    cold = d.T_K < t_min
    cold_peak = d.loc[cold, "peak_MPa"].max() if cold.any() else 0.0
    conditional = d.allow_MPa.where(~cold, reference) / d.peak_MPa
    return {
        "LM_min_K": t_min,
        "cold_peak_MPa": cold_peak,
        "cold_required_MPa": cold_peak * req["required_margin"],
        "cold_scenario_MPa": reference,
        "K_if_cold_reference": conditional.min(skipna=False),
    }


def strength(
    t,
    rd,
    profiles,
    *,
    centers_K=(750.0, 700.0),
    rim_K=(None, None),
    rings=256,
    grade="ЖС6К",
    disk=DISK,
    verify=False,
):
    """УКР ДЗ 1 и 2. Перо и диск одного блиска имеют одну марку и плотность."""
    req, yield_table = _requirements(grade)
    density = req["density_kg_m3"]
    blades, disks, sections, fields, thermal = [], [], [], [], []
    for i, stage in enumerate(t["stages"], 1):
        row = f"РК{i}"
        blade = ukr_rotor_strength(
            t, profiles, rd, t["cfg"], {"density_kg_m3": density}, rotor=i, load_model="homework"
        )
        root = profiles[row, 0]
        load = {
            "R": root["radius"] * 1000,
            "width": root["bax"] * 1000 + 2 * disk.rim_land_mm,
            "omega": blade["omega"],
            "rho": density,
            "N": blade["span"].N.iloc[0],
            "Z": blade["Z"],
        }
        tbl = blade["section_table"]
        sections.append(tbl.assign(РК=i))
        tension = tbl["σN, МПа"].max()
        total = tbl["σΣ max, МПа"].max()
        # Кожухов, с. 24, оценка неохлаждаемой лопатки каждой ступени.
        u = (stage["u1"] + stage["u2"]) / 2
        T = 0.95 * (stage["Tstar"] + u**2 / (2 * cp_true(stage["Tstar"], stage["alpha"])))
        # На графике Кожухова нет линии ЖС6У. Не переносим ЖС6К на другой сплав.
        allowable = strength_1000(T, grade) if grade == "ЖС6К" else np.nan
        lm = float(lm_sigma(T * (req["C_LM"] + np.log10(req["life_hours"])), req["curve_points"]))
        blades.append(
            {
                "rotor": i,
                "grade": grade,
                "density_kg_m3": density,
                "required_tension_1_8_MPa": 1.8 * tension,
                "required_total_1_2_MPa": req["required_margin"] * total,
                "T_K": T,
                "N_blade_N": load["N"],
                "Z": load["Z"],
                "tension_MPa": tension,
                "total_MPa": total,
                "graph_MPa": allowable,
                "K_tension": allowable / tension,
                "K_total": allowable / total,
                "LM_MPa": lm,
                "K_LM_tension": lm / tension,
                "K_LM_total": lm / total,
                "graph_check": "нет данных"
                if not np.isfinite(allowable)
                else ("проходит" if allowable / tension >= 1.8 else "не проходит"),
            }
        )
        # Без отдельного замка нет основания вычитать из T корня перепад
        # контактного сопротивления. Условие границы, не тепловой баланс.
        rim = T if rim_K[i - 1] is None else rim_K[i - 1]
        center = centers_K[i - 1]
        d, info = disk_case(disk, load, center, rim, rings, requirements=req)
        if verify:
            fem = disk_fem(disk, load, center, rim, rings, properties=req["disk_properties"])
            mid = d[["sr", "st"]].to_numpy().reshape(-1, 2, 2).mean(axis=1)
            _, fine = disk_case(disk, load, center, rim, 2 * rings, requirements=req)
            info["fem_error_MPa"] = np.abs(fem - mid).max()
            info["mesh_error_MPa"] = abs(fine["peak_MPa"] - info["peak_MPa"])
            # Скубачевский, с. 143. Отдельно проверяем более холодную ступицу.
            cases = [(tc, disk) for tc in sorted({473.15, 523.15, 573.15, 700.0, center})]
            # Проверка запаса РК1 при более глубоком ободе и прежнем наружном радиусе.
            if i == 1 and disk.rim_depth_mm != 9.0:
                deeper = replace(disk, rim_depth_mm=9.0)
                cases.extend((tc, deeper) for tc in sorted({700.0, center}))
            for tc, shape in cases:
                field, row_info = (
                    (d, info)
                    if tc == center and shape is disk
                    else disk_case(shape, load, tc, rim, rings, requirements=req)
                )
                thermal.append(
                    dict(
                        rotor=i,
                        rim_depth_mm=shape.rim_depth_mm,
                        T_center_K=tc,
                        T_rim_K=rim,
                        peak_MPa=row_info["peak_MPa"],
                        rim_K_LM=field.margin.iloc[-1],
                        known_min_margin=row_info["known_min_margin"],
                        status=row_info["status"],
                        **_cold_check(field, req),
                    )
                )
        d["rotor"] = i
        d["yield_MPa"] = np.interp(d.T_K, *yield_table.T, left=np.nan, right=np.nan)
        d["K_yield"] = d.yield_MPa / d.peak_MPa
        fields.append(d)
        disks.append(
            dict(
                rotor=i,
                **info,
                grade=grade,
                rim_source="по корню пера" if rim_K[i - 1] is None else "отдельно задано",
                hub_center_mm=disk.hub_widths[0],
                web_outer_mm=disk.web_widths[1],
                rim_depth_mm=disk.rim_depth_mm,
                **_cold_check(d, req),
                required_margin=req["required_margin"],
                min_K_yield=d.K_yield.min(skipna=False),
                rim_MPa=d.peak_MPa.iloc[-1],
                rim_LM_MPa=d.allow_MPa.iloc[-1],
                rim_K_LM=d.margin.iloc[-1],
            )
        )
    bolts, _, _, tau = bolt_shear(t, disk, 1, 1.0, 2.0, 700.0, {650: 480, 700: 280})
    return {
        **({"thermal": pd.DataFrame(thermal)} if verify else {}),
        "blades": pd.DataFrame(blades),
        "disks": pd.DataFrame(disks),
        "sections": pd.concat(sections, ignore_index=True),
        "disk_fields": pd.concat(fields, ignore_index=True),
        "bolts": bolts.reset_index().assign(tau_allow_MPa=tau),
    }


def _compare(t, rd, profiles, base, centers_K, rim_K):
    """Один газовый режим и те же перья. Изменяем материал и толщины по отдельности."""

    def run(grade, disk, verify=False):
        return strength(
            t, rd, profiles, centers_K=centers_K, rim_K=rim_K, disk=disk, grade=grade, verify=verify
        )

    trial = run("ЖС6У", TRIAL_DISK, verify=True)
    variants = {
        "Исходный": base,
        "Только форма": run("ЖС6К", TRIAL_DISK),
        "Только сплав": run("ЖС6У", DISK),
        "Форма и сплав": trial,
    }
    comparison = pd.concat(
        [case["disks"].assign(variant=label) for label, case in variants.items()],
        ignore_index=True,
    )
    comparison["eta_tt_pct"] = metrics(t)["eta_tt_pct"]
    return {"comparison": comparison, **{f"trial_{name}": frame for name, frame in trial.items()}}


def calculate(design, *, centers_K=(750.0, 700.0), rim_K=(None, None), compare=False, rows=None, **inputs):
    """Полный расчёт без чтения предыдущих решений и без записи чертежей."""
    t = cycle(**inputs)
    rd, ch, profiles = build_profiles(t, design, rows=rows)
    tag = geometry_id(ch, profiles, t["stages"])
    base = strength(t, rd, profiles, centers_K=centers_K, rim_K=rim_K)
    comparison = _compare(t, rd, profiles, base, centers_K, rim_K) if compare else {}
    summary = dict(
        gap_mm=t["cfg"].delta_min * 1000,
        phi=t["cfg"].phi[0],
        psi=t["cfg"].psi[0],
        mu=t["cfg"].mu,
        **metrics(t),
        geometry_id=tag,
    )
    stages = pd.DataFrame(t["stages"])
    stages.insert(0, "stage", [1, 2])
    # Пункты 104, 111. При переменной cp сохраняем и невязку точного баланса.
    stages["hc_book"] = stages.hc * stages.T2ad / stages.T1
    stages["eta_u_book"] = 1 - (stages.hc_book + stages.hl + stages.hv) / stages.H0
    stages["eta_u_diff_pp"] = 100 * (stages.eta_u_book - stages.eta_u)
    stages["eta_blade"] = stages.eta_t + stages.hv / stages.H0
    stages["delta_mm"] = 1000 * stages.delta
    stages["delta_rel"] = stages.delta / stages.l_l
    checks = pd.DataFrame([{k: v for k, v in row.items() if np.isscalar(v)} for row in rd])
    checks.insert(0, "stage", [1, 2])
    return dict(
        summary=pd.DataFrame([summary]),
        stages=stages,
        balances=balances(t),
        cycle=summary_table(t),
        gas_stations=station_table(t).reset_index(),
        stations=ch["stations"],
        radial_checks=checks,
        radial=pd.concat(
            [r["sections"].assign(stage=i) for i, r in enumerate(rd, 1)], ignore_index=True
        ),
        rotor_lines=pd.concat(
            [r["blade_sections"].assign(stage=i) for i, r in enumerate(rd, 1)], ignore_index=True
        ),
        profiles=profile_report(profiles, t["cfg"]),
        taper=rotor_taper_report(profiles),
        schedule=drawing_schedule(ch, profiles).reset_index(),
        **base,
        **comparison,
    )
