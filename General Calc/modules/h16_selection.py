"""Подбор H16 и независимая проверка профилей. Не читает export или OLD."""

from dataclasses import replace
from itertools import pairwise
from math import gcd, pi

import numpy as np
import pandas as pd

from .book import DISK
from .dxf.profiles import edge_chord, profile_metal_edges
from .dxf.unit import unit_thickness_circle
from .geometry.vinogradov import main_sections
from .h16 import (
    CFG,
    REFERENCE,
    channel,
    compare,
    reference,
    sections,
    solve,
    target_angles,
)
from .mechanics.disks import disk_shape
from .mechanics.materials import ZHS6K_DENSITY
from .requirements import project_checks
from .selection import measure_vinogradov_section, stack_rotors, vinogradov_inputs

# Для утверждённого варианта заданы
# высоты газового кольца в мм в четырёх сечениях по ходу движения газа.
RINGS = ((16.3, 16.55, 17.0, 17.4),)
CASE = "H16-49"
CASES = {CASE: (49000, 162, 0.5, 0)}
MIN_RIM_MM = DISK.hub_radii[-1] + 2 + 6 + DISK.rim_depth_mm
ROWS = ("СА1", "РК1", "СА2", "РК2")


def operating_point(label=CASE, cfg=CFG):
    n, d, q, i = CASES[label]
    return solve(n, d / 1000, np.array(RINGS[i]) / 1000, q, cfg)


def loads(state, profiles):
    """УКР ДЗ 1. Растяжение по трём сечениям и нагрузка на обод ДЗ 2.

    Нагрузка на обод — граничное условие. Без температур центра и обода
    запас диска не оценивается.
    """
    rows = []
    for i in (1, 2):
        ps = [profiles[f"РК{i}", j] for j in (0, 2, 4)]
        r = np.array([p["radius"] for p in ps])
        a = np.array([p["area"] for p in ps])
        f = np.polynomial.Polynomial.fit(r, a, 2).convert()
        integral_rf = (f * np.polynomial.Polynomial([0.0, 1.0])).integ()
        force = (
            ZHS6K_DENSITY
            * (pi * state["n"] / 30) ** 2
            * (integral_rf(r[-1]) - integral_rf(r))
        )
        rim = r[0] * 1000
        width = ps[0]["bax"] * 1000 + 2 * DISK.rim_land_mm
        disk_shape(DISK, {"R": rim, "width": width})
        rows.append(
            {
                "rotor": i,
                "rim_mm": rim,
                "width_mm": width,
                "free_mm": rim - MIN_RIM_MM,
                "blade_N": force[0],
                "root_MPa": force[0] / a[0] / 1e6,
                "mid_MPa": force[1] / a[1] / 1e6,
                "rim_load_MPa": force[0] * ps[0]["Z"] / (2 * pi * rim * width),
            }
        )
    return pd.DataFrame(rows)


def build(label=CASE, cfg=CFG):
    """Перестраивает по входной таблице две дуги и параболу, измеряет горла и площади."""
    ref = reference()
    design = (
        pd.read_csv(REFERENCE.with_name("Параметры профилей.csv"))
        .set_index(["Вариант", "Венец", "Сечение"])
        .loc[label]
    )
    if not design.index.is_unique or (design.groupby(level=0).Z.nunique() != 1).any():
        raise ValueError("Повтор сечения или разные Z по высоте одного венца")
    counts = {name: int(design.loc[name, "Z"].iloc[0]) for name in ROWS}
    if not all(gcd(a, b) == 1 for a, b in pairwise(counts.values())):
        raise ValueError("Числа лопаток смежных венцов должны быть взаимно простыми")
    state = operating_point(label, cfg)
    ch = channel(state, ref)
    rd = [sections(s) for s in state["stages"]]
    specs = vinogradov_inputs(state, rd, ch, design, counts)
    profiles = {}
    records = []
    for key, sec in main_sections(specs, design).items():
        name, j = key
        p = measure_vinogradov_section(sec, specs[key])
        profiles[key] = p
        if abs(p["throat_angle_deg"] - p["beta_out_actual_flow"]) > 1e-7:
            raise ValueError(
                f"{label} {key} · нужно согласовать горло с новым углом потока"
            )
        old = ref.loc[key]
        if name.startswith("РК"):
            np.testing.assert_allclose(
                p["area"] * 1e6, old["F, мм²"], rtol=1e-8, atol=0.0
            )
        b, g = edge_chord(profile_metal_edges(p)[0])
        x = p["thickness_circle_center"][0] * 1000
        thickness = p["maximum_thickness_m"] * 1000
        if name.endswith("2"):
            center, radius = unit_thickness_circle(p)
            x, thickness = center[0], 2 * radius
        records.append(
            {
                "row": name,
                "section": j,
                "z": p["Z"],
                "in_deg": p["beta_in_flow"],
                "out_deg": p["beta_out_flow"],
                "in_ref": old["Угол входа, °"],
                "out_ref": old["Угол выхода, °"],
                "in_delta": p["beta_in_flow"] - old["Угол входа, °"],
                "out_delta": p["beta_out_flow"] - old["Угол выхода, °"],
                "gamma_deg": g,
                "gamma_ref": old["Установка CDW, °"],
                "gamma_delta": g - old["Установка CDW, °"],
                "chord_mm": b,
                "chord_ref": old["Хорда CDW, мм"],
                "chord_delta": b - old["Хорда CDW, мм"],
                "axial_mm": p["bax"] * 1000,
                "construction_deg": p["stagger_deg"],
                "construction_mm": p["chord"] * 1000,
                "inlet_metal": p["beta_in_metal"],
                "outlet_metal": p["beta_out_metal"],
                "back_deg": p["gamma_back_deg"],
                "area_mm2": p["area"] * 1e6,
                "area_ref": old["F, мм²"],
                "dmax_mm": thickness,
                "dmax_ref": old["Dmax, мм"],
                "dmax_delta": thickness - old["Dmax, мм"],
                "x_pct": 100 * x / (p["bax"] * 1000),
                "pitch_mm": p["pitch"] * 1000,
                "pitch_ratio": p["pitch"] / p["chord"],
                "throat_mm": p["throat_m"] * 1000,
                "throat_error_deg": p["throat_angle_deg"] - p["beta_out_actual_flow"],
                "le_mm": p["rLE"] * 2e3,
                "te_mm": p["rTE"] * 2e3,
                "te_throat": p["te"] / p["throat_m"],
            }
        )
    table = pd.DataFrame(records)
    if (table.dmax_delta < -1e-8).any():
        raise ValueError("Максимальная толщина меньше, чем у H16-49")
    for name in ROWS:
        rotor = name.startswith("РК")
        frame = table[table.row == name].sort_values("section")
        cols = ["chord_mm", "construction_mm"] + (["le_mm", "te_mm"] if rotor else [])
        if not ((-1 if rotor else 1) * np.diff(frame[cols], axis=0) > 0).all():
            raise ValueError(f"{name} · проверьте хорды и диаметры кромок")
        if rotor:
            np.testing.assert_allclose(
                frame.area_mm2 / frame.area_mm2.iloc[0],
                np.linspace(1, 0.5, 5),
                rtol=1e-8,
            )
    stacking = stack_rotors(profiles)
    checks = project_checks(state, ch, rd, profiles)
    if not checks.passed.all():
        raise ValueError("Не выполнены условия по высотам или закрутке")
    for rad in rd:
        if (
            rad["inlet"].rho.min() < 0
            or not rad["blade_sections"].psi_required.between(0, 1).all()
        ):
            raise ValueError("Проверьте реактивность и требуемую скорость по высоте РК")
    if ch["blade_rows"].wall_deg.max() > 20:
        raise ValueError("Угол раскрытия превышает 20°")
    return {
        "state": state,
        "stacking": stacking,
        "design": design,
        "channel": ch,
        "radials": rd,
        "profiles": profiles,
        "table": table,
        "checks": checks,
        "loads": loads(state, profiles),
    }


def sensitivity(cfg=CFG):
    """Проверка уровня φ на среднем диаметре до повторного согласования профилей."""
    data = []
    target = target_angles(reference())
    for label in CASES:
        for phi in [0.97, 0.96, 0.95]:
            state = operating_point(label, replace(cfg, phi=(phi, phi)))
            data.append({"case": label, "phi": phi, **compare(state, target)})
    return pd.DataFrame(data)
