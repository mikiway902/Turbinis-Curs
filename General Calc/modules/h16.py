"""Две ступени без бандажа. Михальцев и Моляков, ч. 1, §7.3 и с. 85–94.

Внутри расчёта СИ, углы в градусах от окружного направления. Уравнения
замыкаются на среднем диаметре. Радиальный расчёт проверяется отдельно.
"""

from functools import lru_cache
from math import atan2, cos, degrees, hypot, pi, radians, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, root

from .config import Config
from .requirements import rotor_fit, rotor_heights_mm
from .thermo.gas import integral, upstream

REFERENCE = Path(__file__).resolve().parents[1] / "Виноградов" / "Контроль H16-49.csv"

CFG = Config(eta_pc=0.86, eta_mech=0.9925)


@lru_cache
def inlet(cfg):
    return upstream(cfg)


def stage(cfg, i, n, d, h1, h2, p0, T0, p2, G, rho, cp):
    # Михальцев и Моляков, ч. 1, пп. 71–100.
    phi, psi = cfg.phi[i], cfg.psi[i]
    R = cfg.R
    Dc, Dl = d - h1, d - h2
    u1, u2 = pi * n * Dc / 60, pi * n * Dl / 60
    A1, A2 = pi * Dc * h1, pi * Dl * h2
    H0 = cp * T0 * (1 - (p2 / p0) ** (R / cp))
    Hc = (1 - rho) * H0
    T1ad = T0 - Hc / cp
    p1 = p0 * (T1ad / T0) ** (cp / R)
    c1 = phi * sqrt(2 * Hc)
    T1 = T0 - c1 * c1 / (2 * cp)
    c1a = G * R * T1 / (p1 * A1)
    c1u = sqrt(c1 * c1 - c1a * c1a)
    a1 = degrees(atan2(c1a, c1u))
    w1 = hypot(c1a, c1u - u1)
    beta1 = degrees(atan2(c1a, c1u - u1))
    Hl = cp * T1 * (1 - (p2 / p1) ** (R / cp))
    w2 = psi * sqrt(w1 * w1 + 2 * Hl + u2 * u2 - u1 * u1)
    T2ad = T1 - Hl / cp
    T2 = T1 - (w2 * w2 - w1 * w1 - u2 * u2 + u1 * u1) / (2 * cp)
    c2a = G * R * T2 / (p2 * A2)
    c2u = sqrt(w2 * w2 - c2a * c2a) - u2
    a2 = degrees(atan2(c2a, c2u))
    beta2 = degrees(atan2(c2a, c2u + u2))
    # Пункты 101–124. Полный подвод, мощность по Стодоле в кВт.
    Lu = c1u * u1 + c2u * u2
    hc_eff = Hc * (1 - phi * phi) * T2ad / T1
    hl = (psi**-2 - 1) * w2 * w2 / 2
    hv = (c2a**2 + c2u**2) / 2
    Dm, um = (Dc + Dl) / 2, (u1 + u2) / 2
    delta = cfg.delta_min
    hgap = 1.37 * (1 + 1.6 * rho) * (1 + h2 / Dm) * delta / h2 * Lu
    hdisc = (
        1000 * 1.07 * Dm**2 * (um / 100) ** 3 * (p1 / (R * T1) + p2 / (R * T2)) / 2 / G
    )
    Lt = Lu - hgap - hdisc
    # Пункты 125–132. Последняя ступень по пп. 138–141.
    Tpost = T2 + (hgap + hdisc) / cp
    Tstar = Tpost + hv / cp
    pstar = p2 * (Tstar / Tpost) ** (cp / R)
    pnext = p2 * (1 + cfg.mu**2 * hv / (cp * Tpost)) ** (cp / R)
    l_c, l_l = h1, h2
    return {
        "n": n,
        "d": d,
        "l_c": l_c,
        "l_l": l_l,
        "delta": delta,
        "phi": phi,
        "psi": psi,
        "G": G,
        "cp": cp,
        "R": R,
        "T0": T0,
        "T1": T1,
        "T2": T2,
        "Tpost": Tpost,
        "Tstar": Tstar,
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "pstar": pstar,
        "pnext": pnext,
        "H0": H0,
        "Hc": Hc,
        "Hl": Hl,
        "Lu": Lu,
        "Lt": Lt,
        "rho": rho,
        "Dc": Dc,
        "Dl": Dl,
        "A1": A1,
        "A2": A2,
        "a1": a1,
        "a2": a2,
        "u1": u1,
        "u2": u2,
        "c1": c1,
        "c1u": c1u,
        "c1a": c1a,
        "c2u": c2u,
        "c2a": c2a,
        "w1": w1,
        "w2": w2,
        "beta1": beta1,
        "beta2": beta2,
        "hc_eff": hc_eff,
        "hl": hl,
        "hv": hv,
        "hgap": hgap,
        "hdisc": hdisc,
    }


def solve(n, d, h, q, cfg=CFG):
    """По четырём газовым высотам в м и межступенчатому давлению.

    q задаёт p₂ первой ступени через долю общего логарифма отношения давлений.
    Ищем расход, две реактивности и среднюю cp от Tг* до Tст последней ступени.
    """
    if cfg.epsilon != 1 or cfg.delta_rel or cfg.sigma_mix != 1 or cfg.flight_speed != 0:
        raise ValueError(
            "Только полный подвод, постоянный зазор и статический режим без поправки давления"
        )
    h = tuple(map(float, h))
    if (
        len(h) != 4
        or not 0 < q < 1
        or n <= 0
        or not cfg.delta_min < min(h) <= max(h) < d / 2
    ):
        raise ValueError("Неверные размеры, обороты или давление между ступенями")
    up = inlet(cfg)
    pg = up["p_g"]
    pb = cfg.pa * cfg.pback_ratio
    p21 = pg * (pb / pg) ** q

    def balance(x, full=False):
        G, rho1, rho2, cp = map(float, x)
        a = stage(cfg, 0, n, d, h[0], h[1], pg, cfg.Tg, p21, G, rho1, cp)
        b = stage(cfg, 1, n, d, h[2], h[3], a["pnext"], a["Tstar"], pb, G, rho2, cp)
        Lt = a["Lt"] + b["Lt"]
        air = G / (cfg.air_burn * (1 + up["f"]))
        power = (G * Lt * cfg.eta_mech - air * up["Lk"]) * cfg.eta_gear
        mean = integral(b["Tpost"], cfg.Tg, up["alpha"]) / (cfg.Tg - b["Tpost"])
        if not full:
            return [
                power / cfg.target_W - 1,
                a["c2u"] / 300,
                b["c2u"] / 300,
                cp / mean - 1,
            ]
        Htt = cp * cfg.Tg * (1 - (b["pstar"] / pg) ** (cfg.R / cp))
        Hts = cp * cfg.Tg * (1 - (pb / pg) ** (cfg.R / cp))
        return {
            "stages": [a, b],
            "G": G,
            "air": air,
            "power": power,
            "Lt": Lt,
            "Htt": Htt,
            "Hts": Hts,
            "eta": Lt / Htt,
            "ets": Lt / Hts,
            "cp": cp,
            "n": n,
            "d": d,
            "q": q,
            "cfg": cfg,
            "up": up,
        }

    fit = root(balance, [0.57, 0.18, 0.32, 1160], tol=1e-10)
    if np.max(abs(fit.fun)) > 1.0e-8:
        raise ValueError("Не сошлись мощность, закрутка или теплоёмкость")
    state = balance(fit.x, True)
    if not np.all(np.isfinite(fit.x)) or not 0 < state["eta"] < 1 or state["G"] <= 0:
        raise ValueError("Нефизический режим")
    for s in state["stages"]:
        if not 0 < s["rho"] < 1 or s["Lt"] <= 0 or s["p1"] <= s["p2"]:
            raise ValueError("Нет расширения на среднем диаметре")
        loss = sum(s[k] for k in ("hc_eff", "hl", "hv", "hgap", "hdisc"))
        if abs(s["H0"] - loss - s["Lt"]) > 1e-6 or abs(s["c2u"]) > 1e-6:
            raise ValueError("Невязка работы или закрутка на выходе")
    return state


def radial(s, metal=True, points=101):
    """§7.3 и пп. 79–85. Без изменения масштаба скоростей или давления.

    На выходе принят осевой поток с постоянной c₂a и средней плотностью.
    Долю расхода на каждом торце отсчитываем в пределах выбранного кольца.
    """
    h1, h2 = s["l_c"], s["l_l"]
    tip = s["d"] / 2
    end = tip - (s["delta"] if metal else 0)
    r = np.linspace(tip - h1, end, points)
    cp, R = s["cp"], s["R"]
    w = s["n"] * pi / 30
    f = (s["Dc"] / (2 * r)) ** cos(radians(s["a1"])) ** 2
    ca = s["c1a"] * f
    cu = s["c1u"] * f
    c = np.hypot(ca, cu)
    Hc = c**2 / (2 * s["phi"] ** 2)
    T = s["T0"] - c**2 / (2 * cp)
    p = s["p0"] * (1 - Hc / (cp * s["T0"])) ** (cp / R)
    m = cumulative_trapezoid(2 * pi * r * p * ca / (T * R), r, initial=0)
    frac = np.arange(5) / 4
    x = np.interp(frac, m / m[-1], r)
    y = np.sqrt((tip - h2) ** 2 + frac * (end**2 - (tip - h2) ** 2))
    u1 = w * x
    u2 = w * y
    scale = (s["Dc"] / (2 * x)) ** cos(radians(s["a1"])) ** 2
    beta1 = np.degrees(np.arctan2(s["c1a"] * scale, s["c1u"] * scale - u1))
    beta2 = np.degrees(np.arctan2(s["c2a"], u2))
    return {
        "r": r,
        "ca": ca,
        "cu": cu,
        "T": T,
        "p": p,
        "m": m,
        "rho": 1 - Hc / s["H0"],
        "M": c / np.sqrt(cp / (cp - R) * R * T),
        "x": x,
        "y": y,
        "beta1": beta1,
        "beta2": beta2,
    }


def sections(s):
    """Сечения СА по всему кольцу, РК по высоте пера. Оценка требуемой ψ по п. 90."""
    gas = radial(s, False)
    metal = radial(s)
    cp, R = s["cp"], s["R"]
    k = cp / (cp - R)

    def table(g):
        x, y = g["x"], g["y"]
        scale = (s["Dc"] / (2 * x)) ** cos(radians(s["a1"])) ** 2
        c1 = s["c1"] * scale
        T = s["T0"] - c1**2 / (2 * cp)
        T1ad = s["T0"] - s["Hc"] * scale**2 / cp
        p = s["p0"] * (T1ad / s["T0"]) ** (cp / R)
        u1, u2 = [s["n"] * pi / 30 * r for r in (x, y)]
        w1 = np.hypot(s["c1a"] * scale, s["c1u"] * scale - u1)
        w2 = np.hypot(s["c2a"], u2)
        Hl = cp * T * (1 - (s["p2"] / p) ** (R / cp))
        psi = w2 / np.sqrt(w1**2 + 2 * Hl + u2**2 - u1**2)
        return pd.DataFrame(
            {
                "mass_fraction": np.arange(5) / 4,
                "in_r": x,
                "in_alpha": s["a1"],
                "in_c": c1,
                "in_beta": g["beta1"],
                "in_T": T,
                "in_p": p,
                "in_M_c": c1 / np.sqrt(k * R * T),
                "out_r": y,
                "out_beta": g["beta2"],
                "out_cu": 0.0,
                "out_ca": s["c2a"],
                "out_w": w2,
                "out_p": s["p2"],
                "out_T": s["T2"],
                "out_M_w": w2 / np.sqrt(k * R * s["T2"]),
                "rho": 1 - s["Hc"] * scale**2 / s["H0"],
                "psi_required": psi,
            }
        )

    return {
        "inlet": pd.DataFrame(
            {key: gas[key] for key in ("r", "ca", "cu", "p", "T", "rho", "M", "m")}
        ),
        "sections": table(gas),
        "blade_sections": table(metal),
        "residual": gas["m"][-1] / s["G"] - 1,
    }


def reference():
    data = (
        pd.read_csv(REFERENCE, converters={"Dmax, мм": float})
        .set_index(["Венец", "Сечение"])
        .sort_index()
    )
    if not data.index.is_unique:
        raise ValueError("Повтор сечения в таблице H16-49")
    return data


def target_angles(ref):
    return np.array(
        [
            [
                ref.loc["СА" + i, "Угол выхода, °"].values,
                ref.loc["РК" + i, "Угол входа, °"].values,
                ref.loc["РК" + i, "Угол выхода, °"].values,
            ]
            for i in "12"
        ]
    )


def compare(state, target):
    """Отклонение по 30 углам потока. Нулевые по условию отклонения α₂ исключены."""
    a, b = state["stages"]
    rads = [radial(s) for s in (a, b)]
    angles = np.array(
        [[np.full(5, s["a1"]), g["beta1"], g["beta2"]] for s, g in zip((a, b), rads)]
    )
    delta = angles - target
    heights = rotor_heights_mm(state["stages"])
    return {
        "rpm": state["n"],
        "D_mm": state["d"] * 1000,
        "q": state["q"],
        "eta_tt_pct": state["eta"] * 100,
        "power_kW": state["power"] / 1000,
        "G_kg_s": state["G"],
        "alpha_I": a["a1"],
        "alpha_II": b["a1"],
        "rk1_in": heights[0, 0],
        "rk1_out": heights[0, 1],
        "rk2_in": heights[1, 0],
        "rk2_out": heights[1, 1],
        "rms_deg": np.sqrt(np.mean(delta**2)),
        "max_deg": np.abs(delta).max(),
        "rho_min": min(min(g["rho"]) for g in rads),
        "rim_min_mm": state["d"] * 500 - 1000 * b["l_l"],
        "height_ok": rotor_fit(heights),
        "u_max": max(a["u1"], b["u1"]),
    }


def channel(state, ref, first_in_mm=14.5):
    """Пп. 64–69. Заданы первая высота и осевые размеры базового чертежа.

    Между выходом РК1 и выходом СА2 обвод прямой. Скорости на входах СА
    находим из расхода на дозвуковой ветви, используя полные параметры.
    """
    a, b = state["stages"]
    tip = state["d"] / 2
    roots = ref.xs(0, level=1)
    start = roots["X начала ряда, мм"] * 0.001
    width = roots["Осевая ширина, мм"] * 0.001
    end = start + width
    h0 = np.interp(start["СА2"], [end["РК1"], end["СА2"]], [a["l_l"], b["l_c"]])
    rows = []
    for i, (s, h) in enumerate([(a, first_in_mm * 0.001), (b, h0)], 1):
        for kind, hin, hout in [("СА", h, s["l_c"]), ("РК", s["l_c"], s["l_l"])]:
            name = kind + str(i)
            if not 0 < hin < hout < tip:
                raise ValueError(f"{name} · проверьте рост высот")
            T0, p0, cp, R = (s[k] for k in ("T0", "p0", "cp", "R"))
            A = pi * (2 * tip - hin) * hin
            if kind == "СА":

                def mass(v, T0=T0, cp=cp, A=A, p0=p0, R=R):
                    T = T0 - v**2 / (2 * cp)
                    return A * v * p0 * (T / T0) ** (cp / R) / (R * T)

                ca = brentq(
                    lambda v: mass(v) - state["G"],
                    0,
                    sqrt(2 * cp * R * T0 / (2 * cp - R)),
                )
                residual = mass(ca) - state["G"]
            else:
                ca = s["c1a"]
                residual = A * ca * s["p1"] / (R * s["T1"]) - state["G"]
            rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "stage": i,
                    "x_le": start[name],
                    "x_te": end[name],
                    "bax": width[name],
                    "rtip": tip,
                    "l_in": hin,
                    "l_out": hout,
                    "wall_deg": degrees(atan2(hout - hin, width[name])),
                    "ca_in": ca,
                    "error_kg_s": residual,
                }
            )
    return {"blade_rows": pd.DataFrame(rows)}
