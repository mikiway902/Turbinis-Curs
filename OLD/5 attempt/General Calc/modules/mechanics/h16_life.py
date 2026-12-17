"""Расчёт двух блисков H16 по УКР и кривым ЖС6К из проекта."""

import numpy as np
import pandas as pd

from ..book import _requirements, strength
from ..h16 import radial
from .materials import ZHS6K_RUPTURE_DATA
from .strength import lm_sigma


def blade_flow(stage):
    """Те же доли расхода, что у сечений пера в h16.sections."""
    g = radial(stage, metal=True)
    # При равномерном осевом выходе расход пропорционален площади.
    # За периферией металла полоски газовой нагрузки нет.
    hub, tip = g["y"][[0, -1]]
    r = np.linspace(hub, tip, len(g["r"]))
    outer = stage["d"] / 2
    mass = stage["G"] * (r**2 - hub**2) / (outer**2 - hub**2)
    inlet = pd.DataFrame({k: g[k] for k in ("r", "p", "ca", "cu")})
    # Только координата для сопоставления входа и выхода. Невязка
    # интеграла расхода в H16 и сами p, ca, cu остаются без изменений.
    inlet["mass"] = mass[-1] * g["m"] / g["m"][-1]
    outlet = pd.DataFrame(
        {"r": r, "mass": mass, "ca": stage["c2a"], "cu": 0.0, "p": stage["p2"]}
    )
    return {"inlet": inlet, "outlet": outlet}


def check_blisks(model, *, centers_K, rim_K, rings=512):
    """Задать обе пары граничных температур. None у обода означает сценарий по корню."""
    state = model["state"]
    stages = [dict(s, alpha=state["up"]["alpha"]) for s in state["stages"]]
    inputs = dict(
        state,
        stages=stages,
        geometry=(state["n"], state["d"]),
        N1=stages[0]["Lt"] * state["G"],
        N2=stages[1]["Lt"] * state["G"],
        power_W=state["power"],
    )
    result = strength(
        inputs,
        [blade_flow(s) for s in stages],
        model["profiles"],
        load_model="radial",
        centers_K=centers_K,
        rim_K=rim_K,
        rings=rings,
        grade="ЖС6К",
    )
    disks = result["disks"]
    np.testing.assert_allclose(disks.p_MPa, model["loads"].rim_load_MPa, rtol=1e-6)
    req, _ = _requirements("ЖС6К")
    factor = req["C_LM"] + np.log10(req["life_hours"])
    # СПЕЦИФИКАЦИЯ, прил. Б, рис. 99 Белова. Не смешиваем 800 °C
    # с 1073 К из табл. 15 Писаренко в расчёте А20-14.
    data = ZHS6K_RUPTURE_DATA
    par = (data.T_C + 273.15) * (req["C_LM"] + np.log10(data.life_h)) / 1000
    spec = np.column_stack([par, data.sigma_MPa])
    fields = result["disk_fields"].copy()
    fields["K_spec"] = lm_sigma(fields.T_K * factor, spec) / fields.peak_MPa
    records = []
    for blade in result["blades"].itertuples():
        i = blade.rotor
        d = fields.loc[fields.rotor == i]
        root = result["sections"].query("РК == @i and Сечение == 'Корневое'").iloc[0]
        root_r = model["profiles"][f"РК{i}", 0]["radius"] * 1000
        target = req["required_margin"]
        records.extend(
            [
                (i, "Корень · растяжение", root_r, blade.T_K, root["σN, МПа"], 1.8),
                (
                    i,
                    "Корень · с изгибом",
                    root_r,
                    blade.T_K,
                    root["σΣ max, МПа"],
                    target,
                ),
            ]
        )
        holes = d.loc[d.st_hole.notna()]
        for zone, point in (
            ("Обод", d.iloc[-1]),
            ("Отверстия", holes.loc[holes.peak_MPa.idxmax()]),
            ("Центр", d.iloc[0]),
        ):
            records.append((i, zone, point.r_mm, point.T_K, point.peak_MPa, target))

    zones = pd.DataFrame(
        records, columns=["rotor", "zone", "r_mm", "T_K", "stress_MPa", "target"]
    )
    zones["required_MPa"] = zones.target * zones.stress_MPa
    zones["P_1000"] = zones.T_K * factor / 1000
    for name, curve in (("LM", req["curve_points"]), ("spec", spec)):
        zones[f"allow_{name}_MPa"] = lm_sigma(zones.T_K * factor, curve)
        zones[f"K_{name}"] = zones[f"allow_{name}_MPa"] / zones.stress_MPa
    return {
        "zones": zones,
        "sections": result["sections"],
        "disks": disks[
            [
                "rotor",
                "T_center_K",
                "T_rim_K",
                "rim_source",
                "r_rim_mm",
                "width_mm",
                "Z",
                "N_blade_N",
                "p_MPa",
                "peak_MPa",
                "peak_r_mm",
                "rim_MPa",
                "rim_K_LM",
                "known_min_margin",
                "cold_required_MPa",
                "min_K_yield",
                "force_error_N",
                "balance_N",
                "status",
            ]
        ],
        "field": fields[
            [
                "rotor",
                "r_mm",
                "h_mm",
                "T_K",
                "sr",
                "st",
                "Mohr",
                "st_hole",
                "peak_MPa",
                "allow_MPa",
                "margin",
                "K_spec",
                "K_yield",
            ]
        ],
        "bolts": result["bolts"],
    }
