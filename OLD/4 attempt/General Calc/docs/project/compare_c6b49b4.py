"""Сравнение с основным листом c6b49b4. Из General Calc: python -m docs.project.compare_c6b49b4.

modes.csv и shapes.csv содержат параметры отобранных вариантов. При запуске заново
решаются цикл и высоты, строятся все контуры, вычисляются прочность и углы.
"""

import io
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import root

from modules.book import (
    PROFILE_INPUT,
    build_profiles,
    cycle,
    profile_report,
    rotor_sections,
    strength,
)
from modules.dxf.profiles import edge_chord, profile_metal_edges
from modules.efficiency import metrics
from modules.geometry.vinogradov import fit_section
from modules.selection import (
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.cycle import cycle_at_flow
from modules.thermo.gas import balances, nozzle, radial_stage

from .alpha11_stage2_cdw import build_second
from .check_alpha11 import EXPORT, channel, sections, solve, thickness

INPUT = Path(__file__).with_name("angles_c6")
OUT = EXPORT / "CSV" / "C6B49B4"
OLD, CURRENT = "c6b49b4", "Текущий"
ROWS = ("СА1", "РК1", "СА2", "РК2")
REV = "c6b49b4237ba0d4d6dbc32a9bfcf5f05baf0b7ea"


def archived(name):
    raw = subprocess.check_output(
        ["git", "show", f"{REV}:General Calc/export/CSV/{name}.csv"], cwd=INPUT
    )
    return pd.read_csv(io.BytesIO(raw))


def axial(base, mode):
    """Как в старом расчёте, c2u=0 в обеих ступенях. Реакции замыкают заданные ψ."""
    cfg = base["cfg"]
    d = mode.D_mm / 1000
    up, pb = base["upstream"], base["p_back"]
    p21 = up["p_g"] / (up["p_g"] / pb) ** mode.q
    geometry = (
        base["geometry"][0],
        d,
        mode.alpha1,
        mode.alpha2,
        mode.kappa1,
        mode.kappa2,
        mode.q,
    )

    def state(x):
        return cycle_at_flow(
            geometry,
            up,
            pb,
            p21,
            x[0],
            replace(cfg, rho_stage1=x[1], rho_stage2=x[2]),
            axial_exit=True,
            diameters=d - x[3:].reshape((2, 2)) / 1000,
        )

    def residual(x):
        t = state(x)
        heights = [s[k] * 1000 for s in t["stages"] for k in ("l_c", "l_l")]
        return np.r_[
            10 * (t["power_W"] / cfg.target_W - 1),
            10 * (np.array([s["psi"] for s in t["stages"]]) - cfg.psi),
            heights - x[3:],
        ]

    fit = root(residual, [0.57, 0.19, 0.33, 10, 14, 16, 20], tol=1e-11)
    np.testing.assert_allclose(fit.fun, 0, atol=1e-9)
    t = state(fit.x)
    t["cfg"].validate()
    t.update(
        nozzle=nozzle(t["stages"][-1], t["G"], d, cfg, area=None), exit_area_given=None
    )
    if not balances(t).passed.all():
        raise ValueError("Нарушен баланс режима")
    return t


def radial(t):
    rd = []
    for s in t["stages"]:
        r = radial_stage(s, t["geometry"], t["cfg"], "alpha_const")
        if not 0 < r["psi_required_min"] <= r["psi_required_max"] <= 1:
            raise ValueError("Проверить требуемый коэффициент скорости")
        r["blade_sections"] = rotor_sections(r, s["delta"])
        rd.append(r)
    return rd


def fit_profiles(t, rd, ch, design, reference, inputs):
    z = {r: int(inputs.loc[(r, 0), "count"]) for r in ROWS}
    out = {}
    for key, s in vinogradov_inputs(t, rd, ch, design, z).items():
        name, j = key
        par = inputs.loc[key]
        if name.startswith("РК"):
            delta = t["stages"][int(name[-1]) - 1]["delta"]
            s["height_in"] -= delta
            s["height_out"] -= delta
        s.update(
            bax=par.width_mm / 1000,
            beta_in_metal=s["beta_in_flow"] + par.incidence_deg,
            trailing_wedge_deg=par.exit_wedge_deg,
            rLE=par.r1_mm / 1000,
            rTE=par.r2_mm / 1000,
        )
        if j == 0:
            np.testing.assert_allclose(s["bax"], s["row_axial_width_m"], atol=1e-12)
        target = reference[key]["area"]
        gamma = np.degrees(np.arcsin(par.width_mm / par.chord_mm))
        sec = fit_section(s, target, gamma, par.inlet_wedge_deg, rotor=True)
        p = measure_vinogradov_section(sec, s)
        np.testing.assert_allclose(p["area"], target, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            p["throat_angle_deg"], p["beta_out_actual_flow"], atol=1e-8, rtol=0
        )
        if len(sec.blade.pressure.segments) != 2 or not 5 <= sec.back_angle <= 15:
            raise ValueError(key)
        out[key] = p
    stack_rotors(out)
    for name in ("РК1", "РК2"):
        for k in ("rLE", "rTE", "area", "chord"):
            if not np.all(np.diff([out[name, j][k] for j in range(5)]) < 0):
                raise ValueError((name, k))
    return out


def old_data():
    m = archived("ETA/efficiency").set_index("case").loc["Основной"].to_dict()
    m.update(gap=0.5)
    stages = archived("stage_calculation").set_index("Параметр")
    radial_old = archived("radial_sections")
    a = archived("profile_angles").set_index(["Венец", "Сечение"])
    d = archived("profile_checks").set_index(["Венец", "Сечение"])
    sheet = archived("blade_dimensions").set_index(["row", "section"])
    rows = []
    for i in [1, 2]:
        st = stages[f"Ступень {i}"]
        m[f"H{i}"] = st["H₀, кДж/кг"]
        m[f"exit{i}"] = st["α₂, °"]
        radial_rows = radial_old[radial_old["Ступень"] == i].sort_values(
            "mass_fraction"
        )
        for j, (_, cut) in enumerate(radial_rows.iterrows()):
            for name in (f"СА{i}", f"РК{i}"):
                p = d.loc[name, j]
                g = a.loc[name, j]
                rotor = name.startswith("РК")
                inlet = cut.in_beta if rotor else 90.0
                outlet = cut.out_beta if rotor else cut.in_alpha
                np.testing.assert_allclose(
                    outlet, g["Угол потока на выходе, °"], atol=1e-7
                )
                bb = gg = np.nan
                if i == 2 and j % 2 == 0:
                    dim = sheet.loc[name, ("root", "middle", "tip")[j // 2]]
                    bb, gg = dim.chord_mm, dim.gamma_deg
                rows.append(
                    {
                        "row": name,
                        "cut": j,
                        "r": p["r, мм"],
                        "Z": p.Z,
                        "inc": inlet,
                        "ex": outlet,
                        "alpha2": cut.out_alpha if rotor else np.nan,
                        "mi": g["Угол входа по металлу, °"],
                        "mo": g["Угол выхода по металлу, °"],
                        "gamma": g["Угол установки, °"],
                        "b": p["b, мм"],
                        "ba": p["bа, мм"],
                        "pitch": 2 * np.pi * p["r, мм"] / p.Z,
                        "throat": p["Горло, мм"],
                        "area": p["F, мм²"],
                        "thick": g["Макс. толщина, мм"],
                        "d1": p["Диаметр входной кромки, мм"],
                        "d2": p["Диаметр выходной кромки, мм"],
                        "cad_b": bb,
                        "cad_gamma": gg,
                        "err": p["Ошибка угла горла, °"],
                        "expansion": p["Местное расширение"],
                    }
                )
    return m, rows


def collect(t, rd, profiles, reference):
    m = metrics(t)
    m.update(
        q=t["geometry"][-1],
        gap=t["stages"][0]["delta"] * 1000,
        M1_max=max(r["inlet"].M_c.max() for r in rd),
    )
    for i, s in enumerate(t["stages"], 1):
        for k, v in [
            ("rho", "rho"),
            ("alpha", "a1"),
            ("exit", "a2"),
            ("phi", "phi"),
            ("psi", "psi"),
        ]:
            m[f"{k}{i}"] = s[v]
        m[f"H{i}"] = s["H0"] / 1000
    profile_report(profiles, t["cfg"])
    rows = []
    for key, p in profiles.items():
        name, j = key
        flow = rd[int(name[-1]) - 1]["outlet"]
        b, g = edge_chord(profile_metal_edges(p)[0])
        x, y = thickness(p["vinogradov_section"])
        x0, y0 = thickness(reference[key]["vinogradov_section"])
        xx = np.linspace(max(x[0], x0[0]), min(x[-1], x0[-1]), 20001)
        change = np.interp(xx, x, y) - np.interp(xx, x0, y0)
        rows.append(
            {
                "row": name,
                "cut": j,
                "r": p["radius"] * 1000,
                "Z": p["Z"],
                "inc": p["beta_in_flow"],
                "ex": p["beta_out_actual_flow"],
                "alpha2": np.interp(p["radius"], flow.r, flow.alpha)
                if name.startswith("РК")
                else np.nan,
                "mi": p["beta_in_metal"],
                "mo": p["beta_out_metal"],
                "gamma": p["stagger_deg"],
                "b": p["chord"] * 1000,
                "ba": p["bax"] * 1000,
                "pitch": p["pitch"] * 1000,
                "throat": p["throat_m"] * 1000,
                "area": p["area"] * 1e6,
                "thick": p["maximum_thickness_m"] * 1000,
                "d1": p["rLE"] * 2000,
                "d2": p["rTE"] * 2000,
                "cad_b": b,
                "cad_gamma": g,
                "err": p["throat_angle_deg"] - p["beta_out_actual_flow"],
                "expansion": p["max_reduced_expansion"],
                "back": p["gamma_back_deg"],
                "wi": p["inlet_wedge_deg"],
                "wo": p["trailing_wedge_deg"],
                "local": change.min(),
                "xmax": 100 * p["thickness_circle_center"][0] / p["bax"],
            }
        )
    return m, rows


def compare():
    base = cycle()
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    _, _, ref = build_profiles(base, design)
    cur = solve(base)
    rd = radial(cur)
    ch = channel(cur)
    current = sections(cur, rd, ch, design, ref, thick=True)
    stage2, _ = build_second(cur, rd, ch, design, ref, current)
    current.update(stage2)
    modes = pd.read_csv(INPUT / "modes.csv")
    shapes = (
        pd.read_csv(INPUT / "shapes.csv").set_index(["case", "row", "cut"]).sort_index()
    )
    results = {OLD: old_data(), CURRENT: collect(cur, rd, current, current)}
    checks = []
    for name in [CURRENT, *modes.case]:
        if name == CURRENT:
            t, profiles = cur, current
        else:
            t = axial(base, modes.loc[modes.case == name].iloc[0])
            rd = radial(t)
            profiles = fit_profiles(
                t, rd, channel(t), design, current, shapes.loc[name]
            )
            results[name] = collect(t, rd, profiles, current)
        mech = strength(t, rd, profiles)
        for k in range(2):
            b = mech["blades"].iloc[k]
            d = mech["disks"].iloc[k]
            checks.append(
                {
                    "case": name,
                    "row": "РК" + str(k + 1),
                    "Z": b.Z,
                    "K_total": b.K_total,
                    "K_LM_total": b.K_LM_total,
                    "p_MPa": d.p_MPa,
                    "peak_MPa": d.peak_MPa,
                    "min_K_yield": d.min_K_yield,
                    "rim_K_LM": d.rim_K_LM,
                    "status": d.status,
                }
            )
        print(name, metrics(t)["eta_tt_pct"], flush=True)
    params = pd.DataFrame([dict(case=name, **m) for name, (m, _) in results.items()])
    cuts = pd.DataFrame(
        [dict(case=name, **row) for name, (_, rows) in results.items() for row in rows]
    )
    for (n, row), group in cuts.groupby(["case", "row"]):
        assert len(group) == 5
        if row.startswith("РК"):
            areas = group.sort_values("cut").area.to_numpy()
            np.testing.assert_allclose(
                areas / areas[0], 1 - np.arange(5) / 8, atol=1e-8, rtol=0
            )
    return params, cuts, pd.DataFrame(checks)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for name, df in zip(("modes", "profiles", "strength"), compare(), strict=True):
        df.to_csv(
            OUT / (name + ".csv"),
            encoding="utf-8-sig",
            float_format="%.12g",
            index=False,
        )
