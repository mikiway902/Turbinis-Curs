"""Полный расчёт принятой геометрии H16-49 в СИ. Прежние выгрузки не читаются."""

from math import pi

import numpy as np
import pandas as pd

from .book import DISK, _requirements
from .dxf.model import DrawingData
from .dxf.profiles import stage2_velocity_triangles
from .dxf.unit import unit_thickness_circle
from .geometry.cascade import geometry_id
from .geometry.profiles import ukr_section_properties
from .h16_selection import ROWS, build
from .mechanics.disks import solve_disks
from .mechanics.h16_life import blade_flow, check_blisks
from .mechanics.strength import ukr_rotor_strength
from .output.tables import rk2_coordinates
from .thermo.cycle import fixed_channel
from .thermo.gas import nozzle

CENTERS_K = (750.0, 700.0)
RIMS_K = (None, None)
RINGS = 512


def channel(model):
    """Фронты H16 без дополнительных станций между венцами. После РК2 размеры выпускного участка проекта 6 и 25 мм."""
    t = model["state"]
    rows = model["channel"]["blade_rows"]
    tip = t["d"] / 2
    nodes = []

    def add(name, x, h):
        nodes.append([name, x, tip - h, tip, pi * (2 * tip - h) * h])

    for row in rows.itertuples():
        add("Вход " + row.name, row.x_le, row.l_in)
        end = "Выход " if row.kind == "СА" else "Кромка "
        add(end + row.name, row.x_te, row.l_out)
    s = t["stages"][-1]
    t["nozzle"] = nozzle(s, t["air"], t["d"], t["cfg"], area=None)
    area = t["G"] * s["R"] * s["Tpost"] / (s["p2"] * s["c2a"])
    add("После потерь РК2, 2+", nodes[-1][1] + 0.006, tip - np.sqrt(tip**2 - area / pi))
    add("Срез сопла", nodes[-1][1] + 0.025, t["nozzle"]["geometry"]["l"])
    ch = fixed_channel(nodes)
    for k in ("wall_deg", "ca_in", "error_kg_s"):
        ch["blade_rows"][k] = rows[k].to_numpy()
    return ch


def radial_fields(s, rad):
    """Дополняем таблицы проекциями из тех же углов и скоростей."""
    omega = s["n"] * pi / 30
    for name in ("sections", "blade_sections"):
        a = rad[name]
        a["in_ca"] = a.in_c * np.sin(np.radians(a.in_alpha))
        a["in_cu"] = a.in_c * np.cos(np.radians(a.in_alpha))
        a["in_u"] = omega * a.in_r
        a["in_w"] = np.hypot(a.in_ca, a.in_cu - a.in_u)
        a["in_M_w"] = a.in_M_c * a.in_w / a.in_c
        a["out_u"] = omega * a.out_r
        a["out_c"] = a.out_ca
        a["out_alpha"] = 90.0
        a["out_M_c"] = a.out_M_w * a.out_c / a.out_w
    rad["blade_sections"]["rho_sa"] = rad["sections"].rho
    g = rad["inlet"]
    g["u"] = omega * g.r
    g["alpha"] = np.degrees(np.arctan2(g.ca, g.cu))
    g["beta"] = np.degrees(np.arctan2(g.ca, g.cu - g.u))
    g["c"] = np.hypot(g.ca, g.cu)
    g["w"] = np.hypot(g.ca, g.cu - g.u)
    g["M_c"] = g.M
    g["M_w"] = g.M * g.w / g.c
    a = rad["blade_sections"]
    rad["outlet"] = (
        a.filter(regex="^out_")
        .rename(columns=lambda c: c[4:])
        .assign(psi_required=a.psi_required)
    )


def calculate(model=None):
    if model is None:
        model = build()
    t = model["state"]
    t.update(geometry=(t["n"], t["d"]), power_W=t["power"])
    for s, rd in zip(t["stages"], model["radials"], strict=True):
        s["alpha"] = t["up"]["alpha"]
        radial_fields(s, rd)
    model["channel"] = channel(model)
    profiles = model["profiles"]
    for (name, j), p in profiles.items():
        if name.endswith("2"):
            center, radius = unit_thickness_circle(p)
            p.update(
                thickness_circle_center=center / 1000,
                maximum_thickness_m=radius / 500,
                relative_max_thickness=radius / 500 / p["chord"],
            )
    model["counts"] = {k: profiles[k, 0]["Z"] for k in ROWS}
    model["sections"] = {k: p["vinogradov_section"] for k, p in profiles.items()}
    model["signature"] = geometry_id(model["channel"], profiles, t["stages"])
    return model


def mechanics(model):
    """Те же три сечения УКР и тепловой сценарий, что при выборе H16-49."""
    t = model["state"]
    profiles = model["profiles"]
    life = check_blisks(model, centers_K=CENTERS_K, rim_K=RIMS_K, rings=RINGS)
    req, _ = _requirements("ЖС6К")
    flow = [blade_flow(s) for s in t["stages"]]
    results = {}
    blades = {}
    for i, rec in enumerate(life["disks"].itertuples(), 1):
        res = ukr_rotor_strength(
            t, profiles, flow, t["cfg"], req, rotor=i, load_model="radial"
        )
        results[i] = res
        data = []
        for j in range(5):
            p = profiles[f"РК{i}", j]
            x = p["x_le_m"] + ukr_section_properties(p["polygon"])["centroid"][0]
            data.append(
                {
                    "rotor": i,
                    "section": j,
                    "r_m": p["radius"],
                    "F_mm2": 1e6 * p["area"],
                    "x_c_mm": x * 1000,
                }
            )
        root = profiles[f"РК{i}", 0]
        blades[i] = {
            "data": pd.DataFrame(data),
            "R": rec.r_rim_mm,
            "width": rec.width_mm,
            "Z": rec.Z,
            "rho": req["density_kg_m3"],
            "omega": res["omega"],
            "N": rec.N_blade_N,
            "tip": p["radius"] * 1000,
            "xc": 500 * (root["x_te_m"] + root["x_le_m"]),
            "T": rec.T_rim_K,
        }
    tables, summary, variants, checks = solve_disks(
        blades, DISK, req, CENTERS_K, RIMS_K, RINGS
    )
    np.testing.assert_allclose(summary.peak_MPa, life["disks"].peak_MPa)
    model.update(
        life=life,
        blades=blades,
        rotors=results,
        disk_tables=tables,
        disk_variants=variants,
        disk_checks=checks,
    )
    return life


def drawing(model, output):
    t = model["state"]
    triangles = stage2_velocity_triangles(t, model["radials"][1]["blade_sections"])
    return DrawingData(
        state=t,
        channel=model["channel"],
        profiles=model["profiles"],
        radials=model["radials"],
        sections=model["sections"],
        blades=model["blades"],
        counts=model["counts"],
        triangles=triangles,
        coordinates=rk2_coordinates(model["profiles"]),
        disk=DISK,
        output=output,
    )
