"""Полный вариант R37100. Из General Calc выполнить python docs/project/eta90/recalc_37100.py."""

from dataclasses import asdict, replace
from functools import partial
from math import atan2, degrees, pi
from types import SimpleNamespace

import audit_n3 as audit
import ezdxf
import numpy as np
import pandas as pd
import rpm18 as r
import sheet_n3 as sheet
import speed_n3 as sp
import zhs6k as a
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, newton

# isort: split
from modules.dxf.checks import dxf_area
from modules.dxf.construction import export_dxf
from modules.geometry.vinogradov import construct, roots_on_grid
from modules.mechanics.disks import disk_shape
from modules.mechanics.strength import ukr_gas_loads, ukr_rotor_strength
from modules.output import reports as rep
from modules.output.tables import rk2_coordinates
from modules.selection import (
    blade_count_pairs_report,
    measure_vinogradov_section,
    optimal_pitch_report,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.gas import balances
from modules.thermo.losses import cascade_loss_review, drawing_schedule

LABEL = "R37100"
RPM = 37100
EXPORT = sheet.EXPORT
Z = {"СА1": 28, "РК1": 65, "СА2": 47, "РК2": 61}
OUT = EXPORT / "CSV" / LABEL


def operating_point():
    plan = replace(sp.BASE, name=LABEL, rpm=(RPM, RPM))
    base_x = r.fit(sp.BASE, [r.HOT])
    x = sp.fit_heights(plan, base_x)
    np.testing.assert_array_equal(x[4:9], base_x[4:9])
    t = r.model(x, plan, True)
    result, stages = r.gas_results(plan, t)
    # Повторный расчёт без чтения параметров режима из ведомости перебора.
    target = (
        pd.read_csv(sp.HERE / "audit_n3/rpm_sweep.csv")
        .query("branch=='ring' and rpm==@RPM")
        .iloc[0]
    )
    for k in ["eta_tt_pct", "eta_poly_pct", "eta_shaft_pct", "power_W", "air_kg_s"]:
        np.testing.assert_allclose(result[k], target[k], rtol=1e-7)
    rd = r.radial(t)
    _, _, a1, a2, k1, k2, q = t["geometry"]
    cfg = t["cfg"]
    s1, s2 = t["stages"]
    settings = r.s.settings(a1, a2, q, (s1["rho"], s2["rho"]), (k1, k2), cfg.phi, cfg)
    # Для нового профиля РК1 осевая ширина 10,2 мм. Сохранены четыре высоты и межвенцовые зазоры.
    channel = r.build_short_channel(settings, t, (s1["l_l"] / 0.0102, 1.75), 12)
    np.testing.assert_allclose(
        [
            cfg.pi_k,
            cfg.delta_min,
            s1["delta"],
            s2["delta"],
            t["geometry"][0],
            t["power_W"],
        ],
        [5, 0.00050, 0.00050, 0.00050, RPM, 110000],
        rtol=1e-8,
    )
    heights = np.array([s1["l_c"], s1["l_l"], s2["l_c"], s2["l_l"]])
    if min(np.diff(heights)) <= 0 or heights[0] < 0.018 - 1e-10:
        raise ValueError("Высоты проточной части")
    return t, rd, channel, result, stages


def section(key, ref, inp, area):
    """Эскиз с заданными кромками. Угол выхода из геометрического горла, площадь РК по двум дугам."""
    name, j = key
    rotor = name.startswith("РК")
    width = ref["row_axial_width_m"]
    if name == "РК2":
        width += (0.0115 - width) * j / 4
    incidence = {"РК1": 5, "РК2": 4 - j}.get(name, 0)
    gamma = {
        "СА1": 21 - 0.5 * j,
        "СА2": 28 - 1.25 * j,
        "РК1": 49 - 3.5 * j,
        "РК2": 45 - 2.25 * j,
    }[name]
    wedge = 10 if rotor else (30 if name == "СА1" else 28)
    spec = dict(
        ref,
        bax=width,
        rLE=inp["Радиус входной кромки, мм"] / 1000,
        rTE=inp["Радиус выходной кромки, мм"] / 1000,
        beta_in_metal=ref["beta_in_flow"] + incidence,
        trailing_wedge_deg=4,
    )
    goal = ref["beta_out_actual_flow"]

    def make(o, k):
        return construct(spec, gamma, wedge, o, k)

    out = newton(
        lambda y: make(y, 1).angle - goal, goal + (3 if rotor else 1), tol=1e-10
    )
    ratios = [7.0]
    if rotor:
        ratios = list(
            roots_on_grid(
                lambda k: make(out, k).area / area - 1, np.geomspace(0.04, 30, 22)
            )
        )
    errors = []
    for ratio in reversed(ratios):
        try:
            p = measure_vinogradov_section(make(out, ratio), spec)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        np.testing.assert_allclose(p["throat_angle_deg"], goal, atol=1e-7, rtol=0.0)
        if rotor:
            np.testing.assert_allclose(p["area"], area, rtol=1e-8, atol=0)
        return p
    raise ValueError(f"{key} — нет сечения. {errors}")


def geometry(t, rd, ch):
    old, orig, design = r.original()
    refs = vinogradov_inputs(t, rd, ch, design, Z)
    profiles = {}
    for i in [1, 2]:
        tr = audit.inlet_transfer(t, rd, ch, i)
        np.testing.assert_allclose(
            tr.G_balanced_integral, t["stages"][i - 1]["G"], rtol=0, atol=1e-9
        )
        for j in range(5):
            refs[f"СА{i}", j]["beta_in_flow"] = degrees(
                atan2(tr.ca_balanced[j], tr.cu_balanced_magnitude[j])
            )
    for key, ref in refs.items():
        name, j = key
        ix = int(name[-1]) - 1
        area = None
        if name.startswith("РК"):
            scale = t["stages"][ix]["l_l"] / old["stages"][ix]["l_l"]
            area = orig[key]["area"] * scale**2
        profiles[key] = section(key, ref, design.loc[key], area)
    for name in ["РК1", "РК2"]:
        np.testing.assert_allclose(
            [profiles[name, j]["area"] / profiles[name, 0]["area"] for j in range(5)],
            np.linspace(1, 0.5, 5),
            rtol=1e-8,
        )
    return profiles


def nodes(t, channel):
    """Скорости на входах СА замкнуты на расход и площадь. В остальных узлах взяты из ступеней."""
    pts = channel["stations"].copy()
    params = []
    for i, s in enumerate(t["stages"]):
        node = pts.iloc[i * 5]
        cu = (
            0
            if i == 0
            else t["stages"][0]["c2u"] * t["stages"][0]["Dl"] / (node.rhub + node.rtip)
        )
        ca, _ = audit.inlet(s, node.A, cu)
        T = brentq(
            lambda T0, total=s["T0"], kinetic=(cu**2 + ca**2) / 2: (
                audit.H(T0, total, audit.alpha) - kinetic
            ),
            300,
            s["T0"],
        )
        p = s["p0"] * np.exp(audit.S(s["T0"], T, audit.alpha) / audit.R)
        params.append((T, p, ca, -cu))
        params.extend([(s["T1"], s["p1"], s["c1a"], s["c1u"])] * 2)
        params.extend((s[key], s["p2"], s["c2a"], -s["c2u"]) for key in ["T2", "Tpost"])
    z = t["nozzle"]
    params.append((z["Te"], z["pe"], z["c"], 0.0))
    pts[["T_K", "p_Pa", "ca_m_s", "ctheta_m_s"]] = params
    pts["c_m_s"] = np.hypot(pts.ca_m_s, pts.ctheta_m_s)
    pts["density_kg_m3"] = pts.p_Pa / (t["cfg"].R * pts.T_K)
    pts["G_kg_s"] = pts.ca_m_s * pts.A * pts.density_kg_m3
    pts["error_kg_s"] = pts.G_kg_s - z["G"]
    pts["h_mm"] = (pts.rtip - pts.rhub) * 1000
    np.testing.assert_allclose(pts.error_kg_s, 0, atol=1e-8)
    return pts


def mechanics(t, rd, profiles):
    mat = {
        "density_kg_m3": a.ZHS6K_DENSITY,
        "material": "ЖС6К",
        "curve_points": None,
        "life_hours": 1000,
        "required_margin": a.K_DISK,
    }
    stack = stack_rotors(profiles)
    tables = {"stacking": stack}
    blade_rows = []
    disks = []
    sections = []
    forces = []
    meshes = []
    dims = []
    for i, st in enumerate(t["stages"], 1):
        rotor = ukr_rotor_strength(t, profiles, rd, t["cfg"], mat, rotor=i)
        for k in (
            "geometry_table",
            "chebyshev_table",
            "ordinates_table",
            "points_table",
            "section_table",
            "span",
            "offsets",
        ):
            tables[f"rk{i}_{k}"] = rotor[k]
        blade = r.blade_result(
            i, t, profiles, rd, {"rotor_results": {i: rotor}}, r.disk, mat
        )
        data = blade["data"].copy()
        np.testing.assert_allclose(data.My_spin_Nm, 0.0, atol=1e-8)
        direct = data.sigma_tension_MPa.iloc[0]
        total = data.sigma_normal_max_MPa.max()
        A = PchipInterpolator(data.r_m, data.F_mm2 * 1e-6)
        start, end = data.r_m.iloc[[0, -1]]
        N = (
            blade["rho"]
            * blade["omega"] ** 2
            * quad(lambda x, f=A: x * f(x), start, end, points=data.r_m.tolist())[0]
        )
        np.testing.assert_allclose(N, blade["N"], rtol=1e-6)
        x = np.linspace(start, end, 4097)
        _, load = ukr_gas_loads(x, st, rd[i - 1], blade["Z"], t["cfg"], "radial")
        check = (
            blade["Z"]
            * np.trapezoid(x * load, x)
            * blade["omega"]
            / (st["G"] * st["Lu"])
        )
        np.testing.assert_allclose(check, 1, rtol=1e-5)
        for row in a.rotor_cases(LABEL, st, i, blade, direct, total):
            row.update(
                mass_g=blade["mass"] * 1000,
                Z=blade["Z"],
                R_mm=blade["R"],
                width_mm=blade["width"],
                quad_N=N,
                torque_rel=check - 1,
            )
            blade_rows.append(row)
        sections.append(data)
        rr, hh = disk_shape(r.disk, blade)
        dims.append(pd.DataFrame({"rotor": i, "r_mm": rr, "width_mm": hh}))
        for flat in [False, True] if blade["T"] > 1073.15 else [False]:
            record = a.disk_estimate(LABEL, i, blade, LABEL, r.disk, blade["T"], flat)
            disks.append(record)
            req = dict(mat, disk_properties=partial(a.thermal_properties, flat=flat))
            d, info = r.disk_case(
                r.disk, blade, r.CENTERS[i - 1], blade["T"], 128, requirements=req
            )
            np.testing.assert_allclose(
                record["peak_MPa"], info["peak_MPa"], atol=0.25, rtol=0
            )
            meshes.append(d.assign(rotor=i, E_over_800=record["E_over_800"]))
            forces.append(info | {"rotor": i, "E_over_800": record["E_over_800"]})
    bolt, speed, Tref, tau = r.bolt_shear(
        t, r.disk, 1, 1.0, 2.0, 700.0, {650.0: 480.0, 700.0: 280.0}
    )
    tables.update(
        blade_strength=pd.DataFrame(blade_rows),
        blade_forces=pd.concat(sections),
        disk_summary=pd.DataFrame(disks),
        disk_geometry=pd.concat(dims),
        disk_stresses=pd.concat(meshes),
        disk_checks=pd.DataFrame(forces),
        bolts=bolt.reset_index().assign(rpm=speed, T_reference_C=Tref, allow_MPa=tau),
    )
    return tables


def analyze(t, rd, ch, res, stages, profiles):
    m = SimpleNamespace(state=t, profiles=profiles)
    independent, triangles, transitions = audit.gascheck(m, rd, ch, reference=res)
    bal = balances(t)
    if not independent["Пройдено"].all() or not bal.passed.all():
        raise ValueError("Невязка контрольного расчёта")
    det, m.losses = cascade_loss_review(t, rd, ch, profiles)
    rows = sheet.table(m)
    inlet, profiles_all, coeff, intervals = [], [], [], []
    for i in [1, 2]:
        tr, ps, loss, check = audit.cascade(
            m, rd, ch, triangles, stage=i, balanced=True
        )
        inlet.append(
            tr.rename(
                columns={
                    "ca_sheet": "ca_rule",
                    "cu_sheet_magnitude": "cu_rule_abs",
                    "G_sheet_integral": "G_rule_kg_s",
                }
            ).assign(stage=i)
        )
        profiles_all.append(ps)
        coeff.append(loss)
        intervals.append(check)
        np.testing.assert_allclose(ps.flow_in, ps.flow_in_alt, atol=1e-8)
    pc = pd.concat(profiles_all, ignore_index=True)
    stats = pd.concat(coeff, ignore_index=True)
    np.testing.assert_allclose(
        stats.code, m.losses["Коэффициент по потерям"], atol=1e-8
    )
    _, angles, dev, rot_ex, rad_checks, rad_sec, dist = rep.radial_tables(
        t, rd, ch, profiles
    )
    for i in [1, 2]:
        angles.loc[angles["Ступень"] == i, "α₀, °"] = [
            profiles[f"СА{i}", j]["beta_in_flow"] for j in (0, 2, 4)
        ]
    ukr = mechanics(t, rd, profiles)
    schedule = drawing_schedule(ch, profiles).reset_index()
    if schedule["Мин. осевой зазор по профилям, мм"].min() <= 0:
        raise ValueError("Осевое наложение венцов")
    cfg = t["cfg"]
    s1, s2 = t["stages"]
    # В подборе частоты сохранена исходная предварительная оценка KN для 8400 кг/м³.
    # Отдельно даём оценку с плотностью расчётного сплава и основную интегральную проверку.
    st = pd.DataFrame(t["stages"]).rename(
        columns={"sigma_MPa": "sigma_prelim_8400_MPa"}
    )
    st.insert(0, "stage", [1, 2])
    st["sigma_prelim_8160_MPa"] = st.sigma_prelim_8400_MPa * a.ZHS6K_DENSITY / 8400
    st["n_200_8160_rpm"] = RPM * np.sqrt(200 / st.sigma_prelim_8160_MPa)
    st["eta_l"] = (st.Lt + st.hv) / st.H0
    st["pi_tt"] = st.p0 / st.pstar
    st["c0"] = np.sqrt(2 * st.H0)
    st["eta_poly"] = [
        audit.S(s["Tstar"], s["T0"], audit.alpha)
        / (cfg.R * np.log(s["p0"] / s["pstar"]))
        for s in t["stages"]
    ]
    st["u2_c0"] = st.u2 / st.c0
    st["u_in_c0"] = st.u1 / st.c0
    st["rpm"] = RPM
    st["power_kW"] = st.Lt * st.G / 1000
    st["torque_Nm"] = st.power_kW * 1000 / (pi * RPM / 30)
    st["turn_deg"] = 180 - st.beta1 - st.beta2
    eff = a.efficiencies(LABEL, t)
    summary = {
        **res,
        **eff,
        "nozzle_net_thrust_N": t["nozzle"]["net_thrust"],
        "shaft_before_gear_kW": t["power_W"] / cfg.eta_gear / 1e3,
        "eta_blade_pct": res["eta_blade_pct"],
        "pi_t_tt": s1["p0"] / s2["pstar"],
        "pi_t_ts": s1["p0"] / s2["p2"],
        "Ht_ts_kJ_kg": r.HT / 1000,
        "BSFC_kg_kWh": res["fuel_kg_h"] / 110,
        "combustion_air_kg_s": t["m_air_burn"],
        "fuel_kg_s": t["m_fuel"],
        "leak_kg_s": t["G"] - t["m_air_burn"],
        "heat_kW": t["m_fuel"] * cfg.Q_LHV / 1000,
        "omega_rad_s": pi * RPM / 30,
    }
    pos = nodes(t, ch)
    points = []
    widths = []
    for (name, j), p in profiles.items():
        poly = p["polygon"]
        points.append(
            pd.DataFrame(
                {
                    "row": name,
                    "j": j,
                    "r_mm": 1000 * p["radius"],
                    "x_mm": poly[:, 0] * 1000,
                    "y_mm": poly[:, 1] * 1000,
                    "axial_mm": (poly[:, 0] + p["x_le_m"]) * 1000,
                    "shifted_y_mm": (poly[:, 1] + p.get("tangential_shift_m", 0))
                    * 1000,
                }
            )
        )
        widths.append(
            pd.DataFrame(
                {
                    "row": name,
                    "j": j,
                    "x_mm": p["inscribed_circle_centers"][:, 0] * 1000,
                    "gap_mm": p["local_width"] * 1000,
                    "reduced_mm": p["reduced_width"] * 1000,
                }
            )
        )
    coords = rk2_coordinates(profiles)
    coords.columns = [" ".join(c) for c in coords.columns]
    config = asdict(cfg)
    config["Kn_search_8400"] = config.pop("Kn")
    config.update(
        life_h=1000,
        alloy="ЖС6К",
        density_kg_m3=a.ZHS6K_DENSITY,
        rpm=RPM,
        D_m=t["geometry"][1],
        K_blade=1.8,
        K_disk=1.2,
    )
    for k in ("phi", "psi"):
        config[k + "1"], config[k + "2"] = config.pop(k)
    frames = {
        "configuration": pd.DataFrame([config]),
        "summary": pd.DataFrame([summary]),
        "upstream": pd.DataFrame([t["upstream"]]),
        "nozzle": pd.json_normalize(t["nozzle"]),
        "stages": st,
        "stage_table": rep.stage_table(t).reset_index(),
        "stage_checks": pd.DataFrame(stages).rename(
            columns={"sigma_prelim_MPa": "sigma_prelim_8400_MPa"}
        ),
        "balances": bal,
        "independent_checks": independent,
        "triangles": triangles,
        "inlet_rules": transitions,
        "inlet_transfer": pd.concat(inlet),
        "gas_stations": pos,
        "contour": ch["contour"],
        "rows": ch["blade_rows"],
        "gaps": ch["gaps"],
        "axial_schedule": schedule,
        "stage_angles": angles,
        "deviations": dev,
        "outlet_angles": rot_ex,
        "radial_checks": rad_checks,
        "radial_sections": rad_sec,
        "radial_inlet": dist["inlet"],
        "radial_outlet": dist["outlet"],
        "profiles": rows,
        "profile_angles": rep.profile_angle_table(profiles),
        "coordinates": pd.concat(points),
        "channels": pd.concat(widths),
        "profiles_detail": pc,
        "rk2_coordinates": coords.reset_index(),
        "optimal_pitch": optimal_pitch_report(profiles),
        "blade_counts": blade_count_pairs_report(Z),
        "intervals": pd.concat(intervals),
        "losses": stats,
        "loss_details": det,
        "losses_code": m.losses,
        **ukr,
    }
    return frames, m


def drawings(m, rd):
    profiles = m.profiles
    out = EXPORT / "DXF" / "1TO1" / LABEL
    out.mkdir(exist_ok=True, parents=True)
    checks = []
    for (name, j), p in profiles.items():
        fname = name.replace("СА", "SA").replace("РК", "RK") + f"_{j}.dxf"
        path = out / fname
        export_dxf(p["vinogradov_section"], path)
        doc = ezdxf.readfile(path)
        findings = doc.audit()
        if doc.units != ezdxf.units.MM or findings.errors or findings.fixes:
            raise ValueError(fname)
        area = dxf_area(list(doc.modelspace())[:5])
        np.testing.assert_allclose(area, p["area"] * 1e6, atol=0, rtol=5e-6)
        checks.append(
            [fname, name, j, p["area"] * 1e6, area, area / (p["area"] * 1e6) - 1]
        )
    second = {k: p for k, p in profiles.items() if k[0].endswith("2")}
    se = rd[1]["sections"]
    model = SimpleNamespace(
        state=m.state,
        profiles=second,
        radial=se,
        losses=m.losses,
        sections={k: p["vinogradov_section"] for k, p in second.items()},
        triangles=sheet.stage2_velocity_triangles(m.state, se),
    )
    sheet.save(model, EXPORT, tag=LABEL)
    sheet.preview(model, EXPORT, tag=LABEL)
    return pd.DataFrame(
        checks, columns=["file", "row", "j", "area_mm2", "dxf_mm2", "rel_error"]
    )


def store(frames):
    OUT.mkdir(exist_ok=True, parents=True)
    for label, frame in frames.items():
        frame.to_csv(
            OUT / f"{label}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.11g",
        )


def main():
    t, rd, ch, res, stages = operating_point()
    profiles = geometry(t, rd, ch)
    frames, model = analyze(t, rd, ch, res, stages, profiles)
    store(frames)
    frames["cad_checks"] = drawings(model, rd)
    store({"cad_checks": frames["cad_checks"]})
    print(f"Готово {len(frames)} расчётных таблиц, ведомость листа А0 и эскизы {LABEL}")


if __name__ == "__main__":
    main()
