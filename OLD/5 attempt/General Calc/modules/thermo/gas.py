"""Газовые свойства, параметры ступени, закон закрутки и балансы."""

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from ..config import DEFAULT_CONFIG


@lru_cache(maxsize=4096)
def cp_coeff(alpha, upper):
    inv = 0.0 if np.isinf(alpha) else 1 / alpha
    if not np.isinf(alpha) and alpha <= 0.2:
        raise ValueError("Аппроксимация требует α>0,2")
    if not upper:
        A = 0.0174 * inv + 0.2407
        B = 0.0093 * inv + 0.0193
        D = 0.002 - (0.0 if np.isinf(alpha) else 0.001056 / (alpha - 0.2))
        coeff = (A - 0.875 * B + 6.5625 * D, 0.0025 * B - 0.0275 * D, 0.000025 * D)
    else:
        A = 0.0267 * inv + 0.26
        B = 0.0133 * inv + 0.032
        D = 0.00374 + (0.0 if np.isinf(alpha) else 0.0094 / (alpha * alpha + 10))
        coeff = (A - 0.88235 * B - 6.67 * D, 0.001176 * B + 0.013056 * D, -0.0000055556 * D)
    return tuple(4187 * x for x in coeff)


def cp_true(T, alpha=np.inf):
    a, b, c = cp_coeff(float(alpha), T >= 750.0)
    return a + b * T + c * T * T


def _primitive(T, coeff, entropy):
    a, b, c = coeff
    return a * math.log(T) + b * T + c * T * T / 2 if entropy else a * T + b * T * T / 2 + c * T * T * T / 3


def integral(Ta, Tb, alpha=np.inf, entropy=False):
    if min(Ta, Tb) <= 0:
        raise ValueError("Требуется T>0")
    if Ta > Tb:
        return -integral(Tb, Ta, alpha, entropy)
    cuts = [Ta] + ([750.0] if Ta < 750 < Tb else []) + [Tb]
    return sum(
        _primitive(hi, cp_coeff(float(alpha), (lo + hi) / 2 >= 750), entropy)
        - _primitive(lo, cp_coeff(float(alpha), (lo + hi) / 2 >= 750), entropy)
        for lo, hi in zip(cuts[:-1], cuts[1:])
    )


def h(T, alpha=np.inf, cfg=DEFAULT_CONFIG):
    return integral(cfg.Tref, T, alpha)


def ds(Ta, Tb, alpha=np.inf):
    return integral(Ta, Tb, alpha, True)


def inv_h(value, alpha=np.inf, cfg=DEFAULT_CONFIG):
    return brentq(lambda t: h(t, alpha, cfg) - value, 180.0, 2100.0, xtol=1e-9)


def isentropic_T(Ta, pa, pb, alpha=np.inf, cfg=DEFAULT_CONFIG):
    if min(pa, pb) <= 0:
        raise ValueError("Требуется p>0")
    return brentq(lambda t: ds(Ta, t, alpha) - cfg.R * math.log(pb / pa), 180.0, 2100.0, xtol=1e-9)


def pressure_isentropic(Ta, Tb, pa, alpha=np.inf, cfg=DEFAULT_CONFIG):
    return pa * math.exp(ds(Ta, Tb, alpha) / cfg.R)


def sound(T, alpha, cfg=DEFAULT_CONFIG):
    cp = cp_true(T, alpha)
    k = cp / (cp - cfg.R)
    return math.sqrt(k * cfg.R * T)


@lru_cache(maxsize=128)
def upstream(cfg=DEFAULT_CONFIG):
    cfg.validate()
    Tk = brentq(lambda t: ds(cfg.Ta, t) - cfg.R * math.log(cfg.pi_k) / cfg.eta_pc, cfg.Ta, 1000.0)
    Lk = integral(cfg.Ta, Tk)

    def balance(f):
        aa = 1 / (f * cfg.l0)
        return (1 + f) * h(cfg.Tg, aa, cfg) - h(Tk, np.inf, cfg) - f * cfg.eta_burn * cfg.Q_LHV

    f = brentq(balance, 0.002, 0.08)
    aa = 1 / (f * cfg.l0)
    return dict(
        Tk=Tk,
        Lk=Lk,
        f=f,
        alpha=aa,
        p_in=cfg.pa * cfg.sigma_in,
        p_k=cfg.pa * cfg.sigma_in * cfg.pi_k,
        p_g=cfg.pa * cfg.sigma_in * cfg.pi_k * cfg.sigma_burn,
        burner_specific_residual=balance(f),
    )


class Bad(ValueError):
    pass


def annulus(A, Dk):
    rad = Dk * Dk - 4 * A / math.pi
    if not (np.isfinite(A) and A > 0 and rad > 0):
        raise Bad("Площадь не помещается в корпус")
    l = 2 * A / (math.pi * (Dk + math.sqrt(rad)))
    return dict(A=A, l=l, Dm=Dk - l, Dhub=Dk - 2 * l, Dtip=Dk)


def stage_at_diameters(
    T0, p0, p2, H0, rho, Dc, Dl, n, G, a1, kappa, alpha, cfg=DEFAULT_CONFIG, *, phi, psi, axial_exit=False
):
    hh = lambda T: h(T, alpha, cfg)
    T2ideal = inv_h(hh(T0) - H0, alpha, cfg)
    Hc = (1 - rho) * H0
    T1ad = inv_h(hh(T0) - Hc, alpha, cfg)
    p1 = pressure_isentropic(T0, T1ad, p0, alpha, cfg)
    c1 = phi * math.sqrt(2 * Hc)
    T1 = inv_h(hh(T0) - c1 * c1 / 2, alpha, cfg)
    c1a = c1 * math.sin(math.radians(a1))
    c1u = c1 * math.cos(math.radians(a1))
    u1 = math.pi * Dc * n / 60
    u2 = math.pi * Dl * n / 60
    w1 = math.hypot(c1a, c1u - u1)
    beta1 = math.degrees(math.atan2(c1a, c1u - u1))
    T2ad = isentropic_T(T1, p1, p2, alpha, cfg)
    Hl = hh(T1) - hh(T2ad)
    rad = w1 * w1 + 2 * Hl + u2 * u2 - u1 * u1
    if rad <= 0:
        raise Bad("Нет действительной w2")
    c2a = kappa * c1a
    if axial_exit:
        c2u = 0.0
        w2 = math.hypot(c2a, u2)
        psi = w2 / math.sqrt(rad)
    else:
        w2 = psi * math.sqrt(rad)
        if not 0 < c2a < w2:
            raise Bad("Невозможно построить выходной треугольник")
        c2u = math.sqrt(w2 * w2 - c2a * c2a) - u2
    beta2 = math.degrees(math.atan2(c2a, c2u + u2))
    c2 = math.hypot(c2a, c2u)
    a2 = math.degrees(math.atan2(c2a, c2u))
    T2 = inv_h(hh(T1) - (w2 * w2 - w1 * w1 - u2 * u2 + u1 * u1) / 2, alpha, cfg)
    v1 = cfg.R * T1 / p1
    v2 = cfg.R * T2 / p2
    A1 = G * v1 / c1a
    A2 = G * v2 / c2a
    l1 = A1 / (math.pi * Dc)
    l2 = A2 / (math.pi * Dl)
    Lu = u1 * c1u + u2 * c2u
    hc = Hc - c1 * c1 / 2
    # Обобщение книжной поправки hc'=hc*T2ad/T1 на переменную cp:
    hc_eff = hh(T2ad) - hh(T2ideal)
    hl = (psi**-2 - 1) * w2 * w2 / 2
    hv = c2 * c2 / 2
    delta = max(cfg.delta_rel * l2, cfg.delta_min)
    Dm = (Dc + Dl) / 2
    um = (u1 + u2) / 2
    hgap = 1.37 * (1 + 1.6 * rho) * (1 + l2 / Dm) * delta / l2 * Lu
    density = 0.5 * (1 / v1 + 1 / v2)
    Ndisc = (1.07 * Dm * Dm + 61 * (1 - cfg.epsilon) * Dm * l2) * (um / 100) ** 3 * density * 1000
    hdisc = Ndisc / G
    Lt = Lu - hgap - hdisc
    # Два различных сечения: 2 — кромка РК, 2+ — после смешения дополнительных потерь.
    Tpost = inv_h(hh(T2) + hgap + hdisc, alpha, cfg)
    Tstar = inv_h(hh(Tpost) + hv, alpha, cfg)
    pstar = pressure_isentropic(Tpost, Tstar, p2, alpha, cfg)
    His = hh(T0) - hh(isentropic_T(T0, p0, pstar, alpha, cfg))
    if Lt <= 0 or His <= 0:
        raise Bad("Недопустимая работа / полный теплоперепад")
    A_post = G * cfg.R * Tpost / (p2 * c2a)
    return dict(
        T0=T0,
        p0=p0,
        p2=p2,
        G=G,
        axial_exit=axial_exit,
        alpha=alpha,
        phi=phi,
        psi=psi,
        H0=H0,
        rho=rho,
        Hc=Hc,
        Hl=Hl,
        Dc=Dc,
        Dl=Dl,
        l_c=l1,
        l_l=l2,
        A1=A1,
        A2=A2,
        v1=v1,
        v2=v2,
        T1=T1,
        T1ad=T1ad,
        p1=p1,
        T2=T2,
        T2ad=T2ad,
        c1=c1,
        c1a=c1a,
        c1u=c1u,
        c2=c2,
        c2a=c2a,
        c2u=c2u,
        w1=w1,
        w2=w2,
        a1=a1,
        a2=a2,
        beta1=beta1,
        beta2=beta2,
        u1=u1,
        u2=u2,
        Lu=Lu,
        Lt=Lt,
        hc=hc,
        hc_eff=hc_eff,
        hl=hl,
        hv=hv,
        hgap=hgap,
        hdisc=hdisc,
        Ndisc=Ndisc,
        eta_u=Lu / H0,
        eta_u_losses=1 - (hc_eff + hl + hv) / H0,
        eta_t=Lt / H0,
        eta_star=Lt / His,
        Hstar=His,
        delta=delta,
        sigma_MPa=cfg.Kn * n * n * A2,
        Tpost=Tpost,
        Tstar=Tstar,
        pstar=pstar,
        A_post=A_post,
        M_c1=c1 / sound(T1, alpha, cfg),
        M_w2=w2 / sound(T2, alpha, cfg),
        M_c2=c2 / sound(T2, alpha, cfg),
        M_post=c2 / sound(Tpost, alpha, cfg),
    )


def root_on_valid_intervals(fun, grid, preferred=None):
    # Недопустимый узел РАЗРЫВАЕТ интервал; через него скобку не строим.
    brackets = []
    previous = None
    for x in grid:
        try:
            fx = float(fun(float(x)))
            if not np.isfinite(fx):
                raise Bad("Неконечная невязка")
        except (ValueError, ArithmeticError, RuntimeError):
            previous = None
            continue
        if fx == 0:
            return float(x)
        if previous is not None and fx * previous[1] < 0:
            brackets.append((previous[0], float(x)))
        previous = (float(x), fx)
    if not brackets:
        raise Bad("Корень не найден на непрерывных допустимых интервалах")
    if preferred is None:
        lo, hi = brackets[0]
    else:
        lo, hi = min(brackets, key=lambda b: abs((b[0] + b[1]) / 2 - preferred))
    # Проверка всей скобки, а не только концов; brentq также не скрывает внутренние ошибки.
    for x in np.linspace(lo, hi, 9):
        fun(float(x))
    return brentq(fun, lo, hi, xtol=1e-10)


def nozzle(s, Gair, Dk, cfg, *, area):
    al = s["alpha"]
    T0 = s["Tstar"]
    p0 = s["pstar"] * cfg.sigma_exhaust
    pa = cfg.pa
    if p0 <= pa:
        raise Bad("Нет располагаемого давления сопла")
    # Критическое состояние из h0=h*+a*²/2, без замораживания k.
    Tc = brentq(lambda T: h(T0, al, cfg) - h(T, al, cfg) - sound(T, al, cfg) ** 2 / 2, 180.0, T0)
    pc = pressure_isentropic(T0, Tc, p0, al, cfg)
    if pa <= pc:
        raise Bad("Запирание сопла: расчёт критического горла не реализован")
    Tis = isentropic_T(T0, p0, pa, al, cfg)
    c = cfg.phi_nozzle * math.sqrt(2 * integral(Tis, T0, al))
    Te = inv_h(h(T0, al, cfg) - c * c / 2, al, cfg)
    inferred = s["G"] * cfg.R * Te / (pa * c)
    A = inferred if area is None else area
    if area is not None:
        require_match("Площадь среза сопла", inferred, A, 2e-10)
    geom = annulus(A, Dk)
    thrust = s["G"] * c - Gair * cfg.flight_speed
    return dict(
        T0=T0,
        p0=p0,
        Te=Te,
        pe=pa,
        c=c,
        M=c / sound(Te, al, cfg),
        A=A,
        G=s["G"],
        alpha=al,
        geometry=geom,
        pcrit=pc,
        Tcrit=Tc,
        net_thrust=thrust,
        gross_thrust=s["G"] * c,
        energy_residual=integral(Te, T0, al) - c * c / 2,
        mass_residual=pa / (cfg.R * Te) * A * c - s["G"],
    )


def _radial_stator_state(s, law, scale, points, cfg):
    rm = s["Dc"] / 2
    radius = np.linspace(rm - s["l_c"] / 2, rm + s["l_c"] / 2, points)
    al = s["alpha"]
    if law == "alpha_const":
        # Михальцев и Моляков, ч. 1, § 7.3. Угол отсчитывается от окружного направления.
        exponent = math.cos(math.radians(s["a1"])) ** 2
        factor = scale * (rm / radius) ** exponent
        cu, ca = s["c1u"] * factor, s["c1a"] * factor
    elif law == "circulation":
        cu = s["c1u"] * rm / radius * (1.0 if s["axial_exit"] else scale)
        ca = np.full_like(radius, scale * s["c1a"])
    else:
        raise ValueError(law)
    c = np.hypot(cu, ca)
    T = np.array([inv_h(h(s["T0"], al, cfg) - v * v / 2, al, cfg) for v in c])
    # Исходное полное давление за СА из расчёта на среднем диаметре.
    pstar_sa = pressure_isentropic(s["T1"], s["T0"], s["p1"], al, cfg)
    p = np.array([pressure_isentropic(s["T0"], t, pstar_sa, al, cfg) for t in T])
    mass_density = 2 * math.pi * radius * p / (cfg.R * T) * ca
    mass = cumulative_trapezoid(mass_density, radius, initial=0.0)
    return pd.DataFrame(dict(r=radius, T=T, p=p, ca=ca, cu=cu, c=c, mass=mass))


def radial_stage(s, geometry, cfg=DEFAULT_CONFIG, law="alpha_const", points=101):
    # Расходы замыкаются интегралами при неизменных кольцевых границах.
    # Это отдельное axisymmetric-уточнение; meanline-поля не подменяются молча.
    omega = 2 * math.pi * geometry[0] / 60
    axial_alpha = s["axial_exit"] and law == "alpha_const"

    def f(scale):
        stator = _radial_stator_state(s, law, scale, points, cfg)
        if axial_alpha:
            # При осевом выходе работа равна ω r₁ c₁u. Замыкаем её среднее по расходу.
            return np.trapezoid(omega * stator.r * stator.cu, stator.mass) / stator.mass.iloc[-1] - s["Lu"]
        return stator.mass.iloc[-1] - s["G"]

    scale = root_on_valid_intervals(f, np.linspace(0.85, 1.15, 13), 1.0)
    inlet = _radial_stator_state(s, law, scale, points, cfg)
    # При α₁=const масштаб скорости уже определён мощностью. Единая поправка
    # полного давления СА замыкает расход, сохраняя изоэнтропу по радиусу.
    pressure_scale = s["G"] / inlet.mass.iloc[-1] if axial_alpha else 1.0
    if axial_alpha:
        pstar_sa = pressure_isentropic(s["T1"], s["T0"], s["p1"], s["alpha"], cfg)
        if pstar_sa * pressure_scale > s["p0"]:
            raise Bad("Замыкание расхода требует роста полного давления в СА")
    inlet[["p", "mass"]] *= pressure_scale
    F1 = inlet.mass.to_numpy() / s["G"]
    r1 = inlet.r.to_numpy()
    cu1 = inlet.cu.to_numpy()
    al = s["alpha"]
    rm2 = s["Dl"] / 2
    r2 = np.linspace(rm2 - s["l_l"] / 2, rm2 + s["l_l"] / 2, points)
    Fout = (r2 * r2 - r2[0] ** 2) / (r2[-1] ** 2 - r2[0] ** 2)
    inlet_moment = r1 * cu1
    h0 = h(s["T0"], al, cfg)
    for iteration in range(160):
        mapped_r1 = np.interp(Fout, F1, r1)
        mapped_cu1 = np.interp(Fout, F1, cu1)
        # Книжный c2u положителен против вращения.
        if s["axial_exit"]:
            cu2 = np.zeros_like(r2)
            local_work = omega * np.interp(Fout, F1, inlet_moment)
        else:
            local_work = s["Lu"]
            cu2 = (local_work - omega * mapped_r1 * mapped_cu1) / (omega * r2)
        hstar = h0 - local_work
        offset = cumulative_trapezoid(cu2 * cu2 / r2, r2, initial=0.0)
        offset -= np.interp(rm2, r2, offset)
        h_upper = np.min(hstar - cu2 * cu2 / 2 - offset) - 1e-7

        def state(hmid):
            hv = hmid + offset
            Tmid = inv_h(hmid, al, cfg)
            if s["axial_exit"]:  # c₂u=0: статические p₂ и h₂ постоянны по радиусу.
                T = np.full_like(r2, Tmid)
                p = np.full_like(r2, s["p2"])
            else:
                T = np.array([inv_h(hi, al, cfg) for hi in hv])
                p = np.array([pressure_isentropic(Tmid, t, s["p2"], al, cfg) for t in T])
            ca2sq = 2 * (hstar - hv) - cu2 * cu2
            if np.min(ca2sq) <= 0:
                raise Bad("Радиальная модель: нет действительной ca2")
            ca2 = np.sqrt(ca2sq)
            flow = cumulative_trapezoid(2 * math.pi * r2 * p / (cfg.R * T) * ca2, r2, initial=0.0)
            return T, ca2, p, flow

        delta_lo = max(3e4, s["c2a"] ** 2 * 2)
        hmid = brentq(lambda hm: state(hm)[3][-1] - s["G"], h_upper - delta_lo, h_upper, xtol=1e-7)
        T, ca2, p, flow = state(hmid)
        Fn = flow / flow[-1]
        if np.max(np.abs(Fn - Fout)) < (1e-10 if axial_alpha else 2e-8):
            Fout = Fn
            break
        Fout = 0.5 * Fout + 0.5 * Fn
    else:
        raise Bad("Не сошлось отображение массовых линий тока")
    # Распределения входа / выхода РК, пять экспортируемых массовых сечений.
    inlet["u"] = omega * inlet.r
    inlet["w"] = np.hypot(inlet.ca, inlet.cu - inlet.u)
    inlet["beta"] = np.degrees(np.arctan2(inlet.ca, inlet.cu - inlet.u))
    inlet["alpha"] = np.degrees(np.arctan2(inlet.ca, inlet.cu))
    inlet["M_c"] = [v / sound(t, al, cfg) for v, t in zip(inlet.c, inlet["T"])]
    inlet["M_w"] = [v / sound(t, al, cfg) for v, t in zip(inlet.w, inlet["T"])]
    outlet = pd.DataFrame(dict(r=r2, T=T, p=p, ca=ca2, cu=cu2, mass=flow, u=omega * r2))
    outlet["c"] = np.hypot(outlet.ca, outlet.cu)
    outlet["w"] = np.hypot(outlet.ca, outlet.cu + outlet.u)
    outlet["beta"] = np.degrees(np.arctan2(outlet.ca, outlet.cu + outlet.u))
    outlet["alpha"] = np.degrees(np.arctan2(outlet.ca, outlet.cu))
    outlet["M_c"] = [v / sound(t, al, cfg) for v, t in zip(outlet.c, outlet["T"])]
    outlet["M_w"] = [v / sound(t, al, cfg) for v, t in zip(outlet.w, outlet["T"])]
    mapped_r1 = np.interp(Fout, F1, r1)
    mapped_cu1 = np.interp(Fout, F1, cu1)
    mapped_moment = np.interp(Fout, F1, inlet_moment) if s["axial_exit"] else mapped_r1 * mapped_cu1
    euler = omega * (mapped_moment + r2 * cu2)
    h2 = np.array([h(t, al, cfg) for t in T])
    radial_eq = np.gradient(h2, r2) - cu2 * cu2 / r2
    energy_work = h0 - h2 - outlet.c.to_numpy() ** 2 / 2
    outlet["Lu"] = euler
    if law == "alpha_const":
        require_match("Постоянство угла α₁", inlet.alpha, s["a1"], 1e-9)
    if axial_alpha:
        require_match("Локальный баланс Эйлера и энергии", euler, energy_work, 1e-5)
        require_match(
            "Средняя по расходу работа Эйлера на входе", np.trapezoid(omega * inlet_moment, F1), s["Lu"], 1e-5
        )
    psi_rows = []
    for j in range(points):
        fmass = Fout[j]
        t1 = float(np.interp(fmass, F1, inlet["T"]))
        p1 = float(np.interp(fmass, F1, inlet.p))
        w1 = float(np.interp(fmass, F1, inlet.w))
        u1 = omega * mapped_r1[j]
        t2ad = isentropic_T(t1, p1, p[j], al, cfg)
        Hl = integral(t2ad, t1, al)
        ideal = w1 * w1 + 2 * Hl + outlet.u.iloc[j] ** 2 - u1 * u1
        psi_rows.append(outlet.w.iloc[j] / math.sqrt(ideal) if ideal > 0 else float("nan"))
    outlet["psi_required"] = psi_rows
    sections = []
    for fmass in np.linspace(0, 1, 5):
        a = {
            k: float(np.interp(fmass, F1, inlet[k]))
            for k in ["r", "T", "p", "ca", "cu", "c", "w", "beta", "alpha", "M_c", "M_w"]
        }
        b = {
            k: float(np.interp(fmass, Fout, outlet[k]))
            for k in ["r", "T", "p", "ca", "cu", "c", "w", "beta", "alpha", "M_c", "M_w", "psi_required"]
        }
        sections.append(
            {
                "mass_fraction": fmass,
                **{"in_" + k: v for k, v in a.items()},
                **{"out_" + k: v for k, v in b.items()},
            }
        )
    return dict(
        inlet=inlet,
        outlet=outlet,
        sections=pd.DataFrame(sections),
        scale=scale,
        iterations=iteration + 1,
        mass_in_residual=inlet.mass.iloc[-1] - s["G"],
        mass_out_residual=flow[-1] - s["G"],
        euler_max_residual=float(np.max(np.abs(euler - energy_work))),
        pressure_change_pct=(pressure_scale - 1) * 100,
        mean_euler_residual=float(np.trapezoid(euler, Fout) - s["Lu"]),
        radial_eq_relative=float(np.max(np.abs(radial_eq[1:-1])) / max(np.max(cu2 * cu2 / r2), 1.0)),
        inlet_mean_velocity_change_pct=(scale - 1) * 100,
        psi_required_min=float(np.nanmin(psi_rows)),
        psi_required_max=float(np.nanmax(psi_rows)),
    )


def balances(r):
    cfg = r["cfg"]
    up = r["upstream"]
    s1, s2 = r["stages"]
    noz = r["nozzle"]
    rows = []

    def add(key, value, unit, tol, source):
        rows.append(
            dict(
                check=key,
                residual=float(value),
                unit=unit,
                tolerance=tol,
                passed=bool(np.isfinite(value) and abs(value) <= tol),
                source=source,
            )
        )

    add("КС: массовый баланс", r["m_air_burn"] + r["m_fuel"] - s1["G"], "кг/с", 1e-9, "2014, с. 22–23")
    add(
        "КС: энергия",
        s1["G"] * h(cfg.Tg, s1["alpha"], cfg)
        - r["m_air_burn"] * h(up["Tk"], np.inf, cfg)
        - r["m_fuel"] * cfg.eta_burn * cfg.Q_LHV,
        "Вт",
        1e-4,
        "2014, с. 19–20",
    )
    add("Переход: масса без отбора/возврата", s1["G"] - s2["G"], "кг/с", 1e-9, "2014, с. 23")
    add("Переход: неизменный состав α", s2["alpha"] - s1["alpha"], "—", 1e-10, "2014, с. 20, 23")
    add(
        "Переход: полная энергия",
        s1["G"] * h(s1["Tstar"], s1["alpha"], cfg) - s2["G"] * h(s2["T0"], s2["alpha"], cfg),
        "Вт",
        1e-4,
        "Обобщение баланса энтальпии",
    )
    for i, s in enumerate(r["stages"], 1):
        al = s["alpha"]
        tag = f"Ступень {i}"
        if s["axial_exit"]:
            add(tag + ": осевой выход c₂u", s["c2u"], "м/с", 1e-9, "Граничное условие проектного расчёта")
        add(
            tag + ": Эйлер / энергия",
            integral(s["T2"], s["T0"], al) - s["c2"] ** 2 / 2 - s["Lu"],
            "Дж/кг",
            1e-5,
            "2006, пп. 91, 101; переменная cp",
        )
        add(
            tag + ": Эйлер / потери",
            s["eta_u"] - s["eta_u_losses"],
            "—",
            1e-9,
            "2006, пп. 102, 111; переменная cp",
        )
        add(
            tag + ": дополнительные потери",
            integral(s["T2"], s["Tpost"], al) - s["hgap"] - s["hdisc"],
            "Дж/кг",
            1e-5,
            "2006, п. 125; переменная cp",
        )
        add(
            tag + ": полная энергия",
            integral(s["Tstar"], s["T0"], al) - s["Lt"],
            "Дж/кг",
            1e-5,
            "2006, пп. 124–126; переменная cp",
        )
        for station, A, ca, T, p in [
            ("СА", s["A1"], s["c1a"], s["T1"], s["p1"]),
            ("РК, кромка", s["A2"], s["c2a"], s["T2"], s["p2"]),
            ("2+, после потерь", s["A_post"], s["c2a"], s["Tpost"], s["p2"]),
        ]:
            add(
                tag + ": неразрывность " + station,
                A * ca * p / (cfg.R * T) - s["G"],
                "кг/с",
                1e-9,
                "2006, пп. 80–96; сечение 2+ выделено отдельно",
            )
        for name, D, l, A in [("СА", s["Dc"], s["l_c"], s["A1"]), ("РК", s["Dl"], s["l_l"], s["A2"])]:
            add(tag + ": Dк " + name, D + l - r["geometry"][1], "м", 3e-8, "2006, с. 62")
            add(
                tag + ": кольцевая площадь " + name,
                math.pi / 4 * ((D + l) ** 2 - (D - l) ** 2) - A,
                "м²",
                1e-10,
                "Геометрия кольца",
            )
        add(
            tag + ": H0 по давлению",
            s["H0"] - integral(isentropic_T(s["T0"], s["p0"], s["p2"], al, cfg), s["T0"], al),
            "Дж/кг",
            1e-5,
            "2006, п. 140; переменная cp",
        )
    m_discard = r["G"] * cfg.g_leak
    add(
        "Глобальный массовый баланс",
        r["G"] + r["m_fuel"] - s2["G"] - m_discard,
        "кг/с",
        1e-9,
        "Глобальный баланс с невозвратными отборами",
    )
    Nt = r["N1"] + r["N2"]
    Nmech = (1 - cfg.eta_mech) * Nt
    Ngear = (1 - cfg.eta_gear) * (cfg.eta_mech * Nt - r["Nk"])
    global_energy = (
        r["G"] * h(cfg.Ta, np.inf, cfg)
        + r["m_fuel"] * cfg.eta_burn * cfg.Q_LHV
        - noz["G"] * (h(noz["Te"], noz["alpha"], cfg) + noz["c"] ** 2 / 2)
        - m_discard * h(up["Tk"], np.inf, cfg)
        - r["power_W"]
        - Nmech
        - Ngear
    )
    add(
        "Глобальная энергия установки",
        global_energy,
        "Вт",
        1e-4,
        "Вход/топливо, выпуск, отборы, вал, механические потери и редуктор",
    )
    add(
        "Мощность вала",
        ((r["N1"] + r["N2"]) * cfg.eta_mech - r["Nk"]) * cfg.eta_gear - cfg.target_W,
        "Вт",
        1e-3,
        "2014, с. 22–25",
    )
    add("Сопло: энергия", noz["energy_residual"], "Дж/кг", 1e-5, "2014, с. 24; переменная cp")
    add("Сопло: масса", noz["mass_residual"], "кг/с", 1e-9, "Неразрывность")
    add(
        "Сопло: площадь кольца",
        math.pi / 4 * (noz["geometry"]["Dtip"] ** 2 - noz["geometry"]["Dhub"] ** 2) - noz["A"],
        "м²",
        1e-10,
        "Геометрия кольца",
    )
    add("Выходное противодавление", s2["p2"] - r["p_back"], "Па", 1e-5, "2006, п. 140")
    if r["exit_area_given"] is not None:
        add("Заданная площадь сопла", noz["A"] - r["exit_area_given"], "м²", 1e-9, "Проектный баланс")
    return pd.DataFrame(rows)


def summary_table(r):
    a, b = r["stages"]
    noz = r["nozzle"]
    up = r["upstream"]
    vals = [
        ("N после редуктора", r["power_W"] / 1000, "кВт"),
        ("G воздуха", r["G"], "кг/с"),
        ("G топлива", r["m_fuel"] * 3600, "кг/ч"),
        ("ce по мощности вала", r["m_fuel"] * 3600 / (r["power_W"] / 1000), "кг/(кВт·ч)"),
        ("n", r["geometry"][0], "об/мин"),
        ("Dк", r["geometry"][1] * 1000, "мм"),
        ("p* входа ЦБК", up["p_in"] / 1000, "кПа"),
        ("p* после ЦБК", up["p_k"] / 1000, "кПа"),
        ("T* после ЦБК", up["Tk"], "К"),
        ("Lк", up["Lk"] / 1000, "кДж/кг"),
        ("G воздуха КС", r["m_air_burn"], "кг/с"),
        ("G газа ступени 1", a["G"], "кг/с"),
        ("G газа ступени 2", b["G"], "кг/с"),
        ("α перед ступенью 1", a["alpha"], "—"),
        ("α перед ступенью 2", b["alpha"], "—"),
        ("N ступени 1", r["N1"] / 1000, "кВт"),
        ("N ступени 2", r["N2"] / 1000, "кВт"),
        ("N компрессора", r["Nk"] / 1000, "кВт"),
        ("T* после турбины", b["Tstar"], "К"),
        ("p* после турбины", b["pstar"] / 1000, "кПа"),
        ("p статическое за РК2", b["p2"] / 1000, "кПа"),
        ("M непосредственно за РК2", b["M_c2"], "—"),
        ("M в сечении 2+ второй ступени", b["M_post"], "—"),
        ("A сопла", noz["A"] * 1e4, "см²"),
        ("Dвт сопла", noz["geometry"]["Dhub"] * 1000, "мм"),
        ("c сопла", noz["c"], "м/с"),
        ("M сопла", noz["M"], "—"),
        ("Реактивная тяга на стенде", noz["gross_thrust"], "Н"),
        ("Периферийная скорость РК", math.pi * r["geometry"][1] * r["geometry"][0] / 60, "м/с"),
    ]
    return pd.DataFrame(vals, columns=["Параметр", "Значение", "Ед."])


def station_table(r):
    cfg = r["cfg"]
    up = r["upstream"]
    rows = []

    def add(name, G, al, Tstar=None, pstar=None, T=None, p=None, c=None, ca=None, A=None):
        rows.append(
            {
                "Сечение": name,
                "G, кг/с": G,
                "α": al,
                "T*, K": Tstar,
                "p*, кПа": None if pstar is None else pstar / 1000,
                "T, K": T,
                "p, кПа": None if p is None else p / 1000,
                "c, м/с": c,
                "ca, м/с": ca,
                "A, см²": None if A is None else A * 1e4,
            }
        )

    add("После входного устройства / вход ЦБК", r["G"], np.inf, cfg.Ta, up["p_in"])
    add("После ЦБК", r["G"], np.inf, up["Tk"], up["p_k"])
    for i, s in enumerate(r["stages"], 1):
        add(f"Вход СА{i}", s["G"], s["alpha"], s["T0"], s["p0"])
        add(f"СА{i}, выход", s["G"], s["alpha"], T=s["T1"], p=s["p1"], c=s["c1"], ca=s["c1a"], A=s["A1"])
        Tstar_raw = inv_h(h(s["T2"], s["alpha"], cfg) + s["c2"] ** 2 / 2, s["alpha"], cfg)
        pstar_raw = pressure_isentropic(s["T2"], Tstar_raw, s["p2"], s["alpha"], cfg)
        add(
            f"РК{i}, кромка (2)",
            s["G"],
            s["alpha"],
            Tstar_raw,
            pstar_raw,
            s["T2"],
            s["p2"],
            s["c2"],
            s["c2a"],
            s["A2"],
        )
        add(
            f"РК{i}, после потерь (2+)",
            s["G"],
            s["alpha"],
            s["Tstar"],
            s["pstar"],
            s["Tpost"],
            s["p2"],
            s["c2"],
            s["c2a"],
            s["A_post"],
        )
    z = r["nozzle"]
    add("Перед соплом", z["G"], z["alpha"], z["T0"], z["p0"])
    add("Срез сопла", z["G"], z["alpha"], T=z["Te"], p=z["pe"], c=z["c"], ca=z["c"], A=z["A"])
    return pd.DataFrame(rows).set_index("Сечение")


def require_match(label, calculated, expected, tolerance):
    if not np.allclose(calculated, expected, rtol=0.0, atol=tolerance):
        raise Bad(
            f"{label}: расчёт расходится с зафиксированной проточной частью. "
            "Изменившиеся исходные данные требуют отдельного расчёта режима."
        )
