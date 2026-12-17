"""Расчёт цикла при заданной геометрии и проверка станций канала."""

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

from .gas import (
    Bad,
    balances,
    h,
    integral,
    inv_h,
    isentropic_T,
    nozzle,
    pressure_isentropic,
    require_match,
    root_on_valid_intervals,
    sound,
    stage_at_diameters,
    upstream,
)
from ..reference import BLADE_COUNTS, CHANNEL_NODES, STAGE_RINGS


def fixed_stage(T0, p0, p2, G, n, a1, kappa, alpha, cfg, index, *, axial_exit=False, diameters=None):
    ring = STAGE_RINGS[index]
    Dc, Dl = (ring["Dc"], ring["Dl"]) if diameters is None else diameters
    H0 = integral(isentropic_T(T0, p0, p2, alpha, cfg), T0, alpha)
    rho = (cfg.rho_stage1, cfg.rho_stage2)[index]
    return stage_at_diameters(
        T0,
        p0,
        p2,
        H0,
        rho,
        Dc,
        Dl,
        n,
        G,
        a1,
        kappa,
        alpha,
        cfg,
        phi=cfg.phi[index],
        psi=cfg.psi[index],
        axial_exit=axial_exit,
    )


def cycle_at_flow(geometry, up, back_pressure, p21, G, cfg, *, axial_exit, diameters=(None, None)):
    n, Dk, a1, a2, k1, k2, q = geometry
    pb = back_pressure
    al = up["alpha"]
    ma = G * cfg.air_burn
    mf = ma * up["f"]
    mass = ma + mf
    s1 = fixed_stage(
        cfg.Tg, up["p_g"], p21, mass, n, a1, k1, al, cfg, 0, axial_exit=axial_exit, diameters=diameters[0]
    )
    Trec = inv_h(h(s1["Tpost"], al, cfg) + (cfg.mu * s1["c2"]) ** 2 / 2, al, cfg)
    p02 = pressure_isentropic(s1["Tpost"], Trec, s1["p2"], al, cfg) * cfg.sigma_mix
    s2 = fixed_stage(
        s1["Tstar"], p02, pb, mass, n, a2, k2, al, cfg, 1, axial_exit=axial_exit, diameters=diameters[1]
    )
    N1, N2, Nk = mass * s1["Lt"], mass * s2["Lt"], G * up["Lk"]
    power = ((N1 + N2) * cfg.eta_mech - Nk) * cfg.eta_gear
    return dict(
        stages=(s1, s2),
        upstream=up,
        G=G,
        m_air_burn=ma,
        m_fuel=mf,
        N1=N1,
        N2=N2,
        Nk=Nk,
        power_W=power,
        p_back=pb,
        geometry=np.array([n, Dk, a1, a2, k1, k2, q]),
        cfg=cfg,
    )


def solve_fixed_rings(cfg, *, diameter_m, rpm, q, heights_m, exits):
    """Расход, две реакции, углы СА и отношения осевых скоростей из семи условий.
    Ограничения — мощность, четыре высоты и два угла выхода. КПД из решения.
    """
    cfg.validate()
    D = diameter_m
    heights_m = np.asarray(heights_m, dtype=float)
    up = upstream(cfg)
    pb = cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / pb) ** q

    def state(x):
        air, r1, r2, a1, a2, k1, k2 = x
        case = replace(cfg, rho_stage1=r1, rho_stage2=r2)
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
        return err

    fit = least_squares(
        residual,
        [0.57, 0.286, 0.347, 5.9, 9.95, 1.074, 1.115],
        bounds=(
            [0.4, 0.02, 0.02, 4, 4, 0.65, 0.65],
            [1.6, 0.68, 0.68, 30, 30, 1.5, 1.5],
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


def nominal_state(geometry, cfg, *, axial_exit=False):
    """Номинальная точка с заданным кольцевым каналом и мощностью на валу."""
    cfg.validate()
    n, Dk, a1, a2, k1, k2, q = geometry
    up = upstream(cfg)
    pb = cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / pb) ** q
    nozzle_area = CHANNEL_NODES[-1][-1]

    def at_flow(G, cfg, a1, a2, k1, k2):
        return cycle_at_flow((n, Dk, a1, a2, k1, k2, q), up, pb, p21, G, cfg, axial_exit=axial_exit)

    if axial_exit:
        # При фиксированных q и ρ₁ подбираем расход, углы СА, отношения c₂a/c₁a,
        # коэффициенты φ и ρ₂. Коэффициенты ψ следуют из осевого треугольника.
        def axial_state(x):
            G, a1, k1, phi1, a2, k2, phi2, rho2 = x
            trial_cfg = replace(cfg, phi=(phi1, phi2), rho_stage2=rho2)
            return at_flow(G, trial_cfg, a1, a2, k1, k2)

        def residuals(x):
            trial = axial_state(x)
            exhaust = nozzle(trial["stages"][-1], trial["G"], Dk, cfg, area=None)
            residual = [trial["power_W"] / cfg.target_W - 1, exhaust["A"] / nozzle_area - 1]
            for stage, ring in zip(trial["stages"], STAGE_RINGS, strict=True):
                residual.extend(stage[key] / ring[key] - 1 for key in ("A1", "A2"))
                # Масштабируем малую прибавку площади в 2+, чтобы учесть её при подборе.
                residual.append(100 * (stage["A_post"] / stage["A2"] - ring["A_post"] / ring["A2"]))
            return residual

        fit = least_squares(
            residuals,
            [0.82, a1, k1, cfg.phi[0], a2, k2, cfg.phi[1], cfg.rho_stage2],
            bounds=([0.4, 5, 0.7, 0.8, 10, 0.7, 0.8, 0.1], [1.1, 20, 1.3, 1.0, 30, 1.3, 1.0, 0.4]),
            xtol=1e-13,
            gtol=1e-12,
            max_nfev=150,
        )
        if not fit.success or np.max(np.abs(fit.fun)) > 1e-9:
            raise Bad("Осевой режим не замыкает заданные площади и мощность")
        state = axial_state(fit.x)
        state["cfg"] = replace(state["cfg"], psi=tuple(stage["psi"] for stage in state["stages"]))
        state["cfg"].validate()
    else:
        G = root_on_valid_intervals(
            lambda g: at_flow(g, cfg, a1, a2, k1, k2)["power_W"] - cfg.target_W,
            np.linspace(0.25, 1.25, 45),
            preferred=0.63,
        )
        state = at_flow(G, cfg, a1, a2, k1, k2)

    for index, (stage, fixed) in enumerate(zip(state["stages"], STAGE_RINGS, strict=True), 1):
        for key, val in fixed.items():
            require_match(f"Ступень {index}, {key}", stage[key], val, 2e-10)
        stage.update(fixed)
    exhaust = nozzle(state["stages"][-1], state["G"], Dk, state["cfg"], area=nozzle_area)
    state.update(nozzle=exhaust, exit_area_given=nozzle_area)
    return state


def fixed_channel(nodes_data=None):
    """Меридиональный контур по сохранённым узлам втулки и корпуса."""
    from scipy.interpolate import CubicSpline

    stations = pd.DataFrame(
        CHANNEL_NODES if nodes_data is None else nodes_data, columns=["station", "x", "rhub", "rtip", "A"]
    )
    require_match(
        "Кольцевые площади канала", np.pi * (stations.rtip**2 - stations.rhub**2), stations.A, 1e-12
    )
    nodes = stations.set_index("station")
    rows = []
    gaps = []
    for name in BLADE_COUNTS:
        kind, i = name[:-1], int(name[-1])
        inlet = nodes.loc["Вход " + name]
        outlet = nodes.loc[("Выход " if kind == "СА" else "Кромка ") + name]
        if rows:
            previous = rows[-1]
            previous["gap_after"] = inlet.x - previous["x_te"]
            gaps.append(
                dict(
                    upstream=previous["name"],
                    downstream=name,
                    x_start=previous["x_te"],
                    x_end=inlet.x,
                    delta_ax=previous["gap_after"],
                )
            )
        rows.append(
            dict(
                name=name,
                kind=kind,
                stage=i,
                x_le=inlet.x,
                x_te=outlet.x,
                bax=outlet.x - inlet.x,
                l_in=inlet.rtip - inlet.rhub,
                l_out=outlet.rtip - outlet.rhub,
                rhub=outlet.rhub,
                rtip=outlet.rtip,
                gap_after=None,
            )
        )
    segments = []
    station_rows = list(stations.itertuples())
    for start, end in zip(station_rows[:-1], station_rows[1:], strict=True):
        x = np.linspace(start.x, end.x, 41)
        if end.station == "Срез сопла":
            spline = CubicSpline([start.x, end.x], [start.rhub, end.rhub], bc_type=((1, 0.0), (1, 0.0)))
            rhub, slope = spline(x), spline(x, 1)
        else:
            slope = (end.rhub - start.rhub) / (end.x - start.x)
            fraction = (x - start.x) / (end.x - start.x)
            rhub = start.rhub + (end.rhub - start.rhub) * fraction
        segments.append(
            pd.DataFrame(dict(x=x, rhub=rhub, rtip=start.rtip, wall_angle_deg=np.degrees(np.arctan(slope))))
        )
    contour = pd.concat(segments, ignore_index=True)
    return dict(
        stations=stations,
        contour=contour,
        blade_rows=pd.DataFrame(rows),
        gaps=pd.DataFrame(gaps),
        max_angle_deg=contour.wall_angle_deg.abs().max(),
    )


def axial_inlet_station(stage, area, cfg):
    """Подзвуковое состояние на входе СА по площади и полным параметрам."""
    T0, p0, al, G = (stage[key] for key in ("T0", "p0", "alpha", "G"))

    def state(ca):
        T = inv_h(h(T0, al, cfg) - ca**2 / 2, al, cfg)
        p = pressure_isentropic(T0, T, p0, al, cfg)
        return T, p

    critical = brentq(lambda ca: ca - sound(state(ca)[0], al, cfg), 0.0, sound(T0, al, cfg))

    def mass_residual(ca):
        T, p = state(ca)
        return area * ca * p / (cfg.R * T) - G

    if mass_residual(critical) <= 0:
        raise Bad("Площадь на входе СА не пропускает заданный расход в подзвуковом режиме")
    ca = brentq(mass_residual, 0.0, critical)
    T, p = state(ca)
    return G, T, p, ca


def channel_station_balances(result, geometry_stations):
    """Газодинамические параметры и невязка расхода в фиксированных узлах."""
    cfg = result["cfg"]
    a, b = result["stages"]
    c_in = 0.75 * a["c1a"]
    T_in = inv_h(h(a["T0"], a["alpha"], cfg) - c_in**2 / 2, a["alpha"], cfg)
    p_in = pressure_isentropic(a["T0"], T_in, a["p0"], a["alpha"], cfg)
    ca_mid = cfg.mu * a["c2a"] * a["G"] / b["G"]
    c_mid = cfg.mu * a["c2"] * a["G"] / b["G"]
    T_mid = inv_h(h(b["T0"], b["alpha"], cfg) - c_mid**2 / 2, b["alpha"], cfg)
    p_mid = pressure_isentropic(b["T0"], T_mid, b["p0"], b["alpha"], cfg)
    noz = result["nozzle"]
    states = (
        (a["G"], T_in, p_in, c_in),
        (a["G"], a["T1"], a["p1"], a["c1a"]),
        (a["G"], a["T1"], a["p1"], a["c1a"]),
        (a["G"], a["T2"], a["p2"], a["c2a"]),
        (a["G"], a["Tpost"], a["p2"], a["c2a"]),
        (b["G"], T_mid, p_mid, ca_mid),
        (b["G"], b["T1"], b["p1"], b["c1a"]),
        (b["G"], b["T1"], b["p1"], b["c1a"]),
        (b["G"], b["T2"], b["p2"], b["c2a"]),
        (b["G"], b["Tpost"], b["p2"], b["c2a"]),
        (noz["G"], noz["Te"], noz["pe"], noz["c"]),
    )
    stations = geometry_stations.copy()
    if a["axial_exit"]:
        states = list(states)
        for j, stage in ((0, a), (5, b)):
            states[j] = axial_inlet_station(stage, float(stations.A.iloc[j]), cfg)
    stations[["G", "T", "p", "ca"]] = states
    stations["continuity_residual"] = (
        stations.A * stations.ca * stations.p / (cfg.R * stations["T"]) - stations.G
    )
    require_match("Неразрывность в узлах канала", stations.continuity_residual, 0.0, 1e-8)
    return stations
