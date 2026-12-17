"""Прочность пера по УКР и расчёт длительной прочности."""

import math

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from ..thermo.gas import h, inv_h, sound
from ..geometry.profiles import ukr_section_properties


def mechanical_trapezoid_sections(r, profiles, density_kg_m3):
    """Предварительная прочность каждого из пяти сечений: составные трапеции, СИ."""
    omega = 2 * math.pi * r["geometry"][0] / 60
    rows = []
    for rotor in range(1, len(r["stages"]) + 1):
        points = [profiles[(f"РК{rotor}", j)] for j in range(5)]
        radius = np.array([p["radius"] for p in points])
        area = np.array([p["area"] for p in points])
        if np.any(np.diff(radius) <= 0) or np.any(area <= 0):
            raise ValueError("Нужны положительные площади на возрастающих радиусах")
        force = -cumulative_trapezoid(
            (density_kg_m3 * omega**2 * radius * area)[::-1], radius[::-1], initial=0.0
        )[::-1]
        for j, (rr, F, N) in enumerate(zip(radius, area, force)):
            rows.append(dict(rotor=rotor, section=j, r=rr, F=F, N=N, sigma_tension=N / F))
    return pd.DataFrame(rows)


def ukr_slice_intervals(polygon, abscissa, axis=0):
    """Ординаты пересечений контура с прямой; полуоткрытые рёбра без удвоения вершин."""
    p = np.asarray(polygon)
    a = p[:-1]
    b = p[1:]
    hit = ((a[:, axis] <= abscissa) & (abscissa < b[:, axis])) | (
        (b[:, axis] <= abscissa) & (abscissa < a[:, axis])
    )
    aa = a[hit]
    bb = b[hit]
    yy = aa[:, 1 - axis] + (abscissa - aa[:, axis]) * (bb[:, 1 - axis] - aa[:, 1 - axis]) / (
        bb[:, axis] - aa[:, axis]
    )
    yy = np.sort(yy)
    if len(yy) % 2:
        raise ValueError("Нечётное число пересечений контура")
    return yy.reshape(-1, 2)


def ukr_chebyshev(polygon):
    """Ручная схема ДЗ: шесть ординат, отдельные узлы площади, S и I."""
    p = np.asarray(polygon)
    center = (p.min(axis=0) + p.max(axis=0)) / 2
    p = p - center
    a = np.ptp(p, axis=0) / 2
    nodes_F = np.array([0.8662, 0.4225, 0.2666, -0.2666, -0.4225, -0.8662])
    nodes_S = np.array([0.9295, 0.7118, 0.4437, -0.4437, -0.7118, -0.9295])
    nodes_I = np.array([0.9410, 0.8133, 0.5030, -0.5030, -0.8133, -0.9410])

    def widths(nodes, axis):
        return np.array(
            [np.diff(ukr_slice_intervals(p, float(t * a[axis]), axis), axis=1).sum() for t in nodes]
        )

    f = widths(nodes_F, 0)
    F = 2 * a[0] * f.mean()
    S = []
    I = []
    for axis in (0, 1):
        w = widths(nodes_S, axis)
        S.append(0.1599 * a[axis] ** 2 * (w[:3].sum() - w[3:].sum()))
        I.append(a[axis] ** 3 / 9 * widths(nodes_I, axis).sum())
    c = np.asarray(S) / F
    return dict(
        F=F,
        centroid=c + center,
        Ixi=I[1] - F * c[1] ** 2,
        Ieta=I[0] - F * c[0] ** 2,
        nodes=nodes_F * a[0] + center[0],
        widths=f,
    )


def ukr_tail(r, values):
    """Интеграл от текущего радиуса до конца: первообразная PCHIP, без разности сумм сетки."""
    antiderivative = PchipInterpolator(r, values).antiderivative()
    return antiderivative(r[-1]) - antiderivative(r)


def ukr_gas_loads(r, stage, radial, Z, cfg, mode):
    if mode == "homework":
        # Свободный вихрь и постоянная осевая скорость — допущения раздела 2 ДЗ.
        c1u = stage["c1u"] * (stage["Dc"] / 2) / r
        c2u = stage["c2u"] * (stage["Dl"] / 2) / r
        c1a = np.full_like(r, stage["c1a"])
        c2a = np.full_like(r, stage["c2a"])
        pressure = []
        for index, cu in ((1, c1u), (2, c2u)):
            T = stage[f"T{index}"]
            k = sound(T, stage["alpha"], cfg) ** 2 / (cfg.R * T)
            cm = stage[f"c{index}u"]
            base = 1 + (k - 1) / 2 * (cm / sound(T, stage["alpha"], cfg)) ** 2 * (
                1 - (stage["Dc" if index == 1 else "Dl"] / 2 / r) ** 2
            )
            if np.any(base <= 0):
                raise ValueError("Свободный вихрь ДЗ: недопустимое давление по радиусу")
            pressure.append(stage[f"p{index}"] * base ** (k / (k - 1)))
        p1, p2 = pressure
        mass_per_span = 2 * math.pi * r * p1 / (cfg.R * stage["T1"]) * c1a
        c1u_equivalent = c1u
    elif mode == "radial":
        # Массовое отображение существующей осесимметричной модели на выходной радиус.
        inlet = radial["inlet"]
        outlet = radial["outlet"]
        G = stage["G"]
        f = np.interp(r, outlet.r, outlet.mass / G)

        def upstream(key):
            return np.interp(f, inlet.mass / G, inlet[key])

        p1 = upstream("p")
        p2 = np.interp(r, outlet.r, outlet.p)
        c1a = upstream("ca")
        c2a = np.interp(r, outlet.r, outlet.ca)
        c1u = upstream("cu")
        c2u = np.interp(r, outlet.r, outlet.cu)
        mass_per_span = PchipInterpolator(outlet.r, outlet.mass).derivative()(r)
        # Эквивалентный входной вихрь переносит момент количества движения к выходному цилиндру.
        c1u_equivalent = upstream("r") / r * c1u
    else:
        raise ValueError(mode)
    # Сила на ЛОПАТКУ: +eta по вращению; физический c2theta=-c2u.
    # Давление — полосочная аппроксимация ДЗ, не интеграл по поверхности 3D-лопатки.
    qx = (2 * math.pi * r * (p1 - p2) - mass_per_span * (c2a - c1a)) / Z
    qy = mass_per_span * (c1u_equivalent + c2u) / Z
    return qx, qy


def ukr_area_laws(r, F, omega, density):
    rk, rp = r[0], r[-1]
    t = (r - rk) / (rp - rk)
    chi = F[-1] / F[0]
    baseline = density * omega**2 * (rp * rp - rk * rk) / 2
    laws = []

    def add(name, area):
        sigma = density * omega**2 * ukr_tail(r, r * area) / area
        laws.append(dict(name=name, r=r, F=area, sigma=sigma, beta=float(sigma.max() / baseline)))

    add("Текущий профиль: три сечения", F)
    add("Постоянная площадь", np.full_like(r, F[0]))
    add(f"Линейный, χ={chi:.3f}", F[0] * (1 + (chi - 1) * t))
    add(f"Экспоненциальный, χ={chi:.3f}", F[0] * chi**t)

    def equal_strength(chi_value, label):
        if not 0 < chi_value < 1:
            return None
        R3sq = (rk * rk - rp * rp * math.log(chi_value)) / (1 - math.log(chi_value))
        sigma_max = density * omega**2 * (rp * rp - R3sq) / 2
        area = F[0] * chi_value * np.exp(np.maximum(R3sq - r * r, 0) * density * omega**2 / (2 * sigma_max))
        add(label, area)
        return math.sqrt(R3sq)

    transition = equal_strength(chi, "Почти равнопрочный: текущая χ")
    return laws, dict(chi=chi, baseline=baseline, transition=transition)


def ukr_balancing_offsets(r, F, qx, qy, density, omega):
    """Компенсационные выносы: газовый интеграл ВНУТРИ интеграла по высоте."""
    Phi = ukr_tail(r, r * F)
    Qx = ukr_tail(r, qx)
    Qyr = ukr_tail(r, r * qy)
    xprime = np.empty_like(r)
    vprime = np.empty_like(r)
    xprime[:-1] = Qx[:-1] / (density * omega**2 * Phi[:-1])
    vprime[:-1] = Qyr[:-1] / (density * omega**2 * r[:-1] ** 2 * Phi[:-1])
    # Пределы отношений при r -> Rп; Phi(Rп)=0, но выносы конечны.
    xprime[-1] = qx[-1] / (density * omega**2 * r[-1] * F[-1])
    vprime[-1] = qy[-1] / (density * omega**2 * r[-1] ** 2 * F[-1])
    x = cumulative_trapezoid(xprime, r, initial=0.0)
    y = r * cumulative_trapezoid(vprime, r, initial=0.0)
    Mxi_q = -(ukr_tail(r, r * qy) - r * ukr_tail(r, qy))
    Meta_q = ukr_tail(r, r * qx) - r * ukr_tail(r, qx)
    Mxi_omega = density * omega**2 * (r * ukr_tail(r, y * F) - y * Phi)
    Meta_omega = density * omega**2 * (x * Phi - ukr_tail(r, x * r * F))
    return pd.DataFrame(
        dict(r=r, x=x, y=y, Mxi_residual=Mxi_q + Mxi_omega, Meta_residual=Meta_q + Meta_omega)
    )


def ukr_rotor_strength(result, profiles, radials, cfg, material, nodes=801, load_model="radial", rotor=None):
    number = len(result["stages"]) if rotor is None else int(rotor)
    if number not in (1, 2):
        raise ValueError("Нужен номер РК 1 или 2")
    stage = result["stages"][number - 1]
    radial = radials[number - 1]
    omega = 2 * math.pi * result["geometry"][0] / 60
    density = material["density_kg_m3"]
    sections = []
    geometry_rows = []
    cheb_rows = []
    ordinate_rows = []
    for j, name in ((0, "Корневое"), (2, "Среднее"), (4, "Периферийное")):
        profile = profiles[(f"РК{number}", j)]
        poly = profile["polygon"]
        sec = ukr_section_properties(poly)
        sec.update(name=name, r=profile["radius"], polygon=poly)
        sections.append(sec)
        cheb = ukr_chebyshev(poly)
        geometry_rows.append(
            {
                "Сечение": name,
                "r, мм": sec["r"] * 1e3,
                "F, мм²": sec["F"] * 1e6,
                "ξц, мм": sec["centroid"][0] * 1e3,
                "ηц, мм": sec["centroid"][1] * 1e3,
                "Iξ, мм⁴": sec["Ixi"] * 1e12,
                "Iη, мм⁴": sec["Ieta"] * 1e12,
                "Iξη, мм⁴": sec["Ixy"] * 1e12,
                "Iu, мм⁴": sec["Iu"] * 1e12,
                "Iv, мм⁴": sec["Iv"] * 1e12,
                "φ, °": math.degrees(sec["principal_angle_rad"]),
            }
        )
        cheb_rows.append(
            {
                "Сечение": name,
                "F Чебышёв, мм²": cheb["F"] * 1e6,
                "ΔF, %": 100 * (cheb["F"] / sec["F"] - 1),
                "Δξц, мм": (cheb["centroid"][0] - sec["centroid"][0]) * 1e3,
                "Δηц, мм": (cheb["centroid"][1] - sec["centroid"][1]) * 1e3,
                "Iξ Чебышёв, мм⁴": cheb["Ixi"] * 1e12,
                "Iη Чебышёв, мм⁴": cheb["Ieta"] * 1e12,
            }
        )
        for i, (xx, ww) in enumerate(zip(cheb["nodes"], cheb["widths"]), 1):
            ordinate_rows.append({"Сечение": name, "Узел": i, "ξ, мм": xx * 1000, "f(ξ), мм": ww * 1000})
    radii = np.array([s["r"] for s in sections])
    areas = np.array([s["F"] for s in sections])
    r = np.unique(np.r_[np.linspace(radii[0], radii[-1], nodes), radii])
    area_polynomial = np.polynomial.Polynomial.fit(radii, areas, 2).convert()
    F = area_polynomial(r)
    # Квадратичный закон ДЗ должен оставаться положительным и МЕЖДУ сечениями.
    extrema = area_polynomial.deriv().roots()
    probes = np.r_[radii, extrema[(extrema >= radii[0]) & (extrema <= radii[-1])]]
    if np.any(area_polynomial(probes) <= 0):
        raise ValueError("Квадратичная F(r) неположительна; нужны другие сечения/закон")
    Phi_polynomial = (area_polynomial * np.polynomial.Polynomial([0, 1])).integ()
    N = density * omega**2 * (Phi_polynomial(r[-1]) - Phi_polynomial(r))
    Ixy_polynomial = np.polynomial.Polynomial.fit(radii, [s["Ixy"] for s in sections], 2).convert().integ()
    Tomega = density * omega**2 * (Ixy_polynomial(r[-1]) - Ixy_polynomial(r))
    Z = profiles[(f"РК{number}", 0)]["Z"]
    qx, qy = ukr_gas_loads(r, stage, radial, Z, cfg, load_model)
    Mxi = -(ukr_tail(r, r * qy) - r * ukr_tail(r, qy))
    Meta = ukr_tail(r, r * qx) - r * ukr_tail(r, qx)
    span = pd.DataFrame(
        dict(r=r, F=F, N=N, qx=qx, qy=qy, Mxi=Mxi, Meta=Meta, Tomega=Tomega, sigma_tension=N / F)
    )
    stress_rows = []
    point_rows = []
    for sec in sections:
        index = np.searchsorted(r, sec["r"])
        basis = sec["principal_axes"]
        p = sec["centered"]
        sec.update(
            N=N[index],
            Mxi=Mxi[index],
            Meta=Meta[index],
            Tomega=Tomega[index],
            sigma_tension=N[index] / sec["F"],
        )
        Mu, Mv = basis.T @ np.array([sec["Mxi"], sec["Meta"]])
        uv = p @ basis
        gradient = basis @ np.array([-Mv / sec["Iv"], Mu / sec["Iu"]])
        bending = p @ gradient
        total = sec["sigma_tension"] + bending
        sec.update(
            Mu=Mu,
            Mv=Mv,
            stress_gradient=gradient,
            sigma_bending=bending,
            sigma_total=total,
            neutral_angle_rad=math.atan2(gradient[0], -gradient[1])
            if np.linalg.norm(gradient) > 1e-10
            else None,
        )
        # A — входная кромка, B — выходная; C — максимальный прогиб контура от хорды.
        A = int(np.argmin(sec["polygon"][:, 0]))
        B = int(np.argmax(sec["polygon"][:, 0]))
        chord = p[B] - p[A]
        distance = (chord[0] * (p[:, 1] - p[A, 1]) - chord[1] * (p[:, 0] - p[A, 0])) / np.linalg.norm(chord)
        Cpoint = int(np.argmax(np.abs(distance)))
        sec["points"] = {"A": A, "B": B, "C": Cpoint}
        stress_rows.append(
            {
                "Сечение": sec["name"],
                "N, Н": sec["N"],
                "Mξ, Н·м": sec["Mxi"],
                "Mη, Н·м": sec["Meta"],
                "Mu, Н·м": Mu,
                "Mv, Н·м": Mv,
                "Mzω, Н·м": sec["Tomega"],
                "σN, МПа": sec["sigma_tension"] / 1e6,
                "σизг min, МПа": bending.min() / 1e6,
                "σизг max, МПа": bending.max() / 1e6,
                "σΣ min, МПа": total.min() / 1e6,
                "σΣ max, МПа": total.max() / 1e6,
                "β нейтр., °": math.degrees(sec["neutral_angle_rad"])
                if sec["neutral_angle_rad"] is not None
                else None,
            }
        )
        for label, vertex in sec["points"].items():
            point_rows.append(
                {
                    "Сечение": sec["name"],
                    "Точка": label,
                    "ξ−ξц, мм": p[vertex, 0] * 1000,
                    "η−ηц, мм": p[vertex, 1] * 1000,
                    "u, мм": uv[vertex, 0] * 1000,
                    "v, мм": uv[vertex, 1] * 1000,
                    "σизг, МПа": bending[vertex] / 1e6,
                    "σΣ, МПа": total[vertex] / 1e6,
                }
            )
    laws, law_info = ukr_area_laws(r, F, omega, density)
    offsets = ukr_balancing_offsets(r, F, qx, qy, density, omega)
    return dict(
        rotor=number,
        sections=sections,
        span=span,
        area_laws=laws,
        area_law_info=law_info,
        offsets=offsets,
        geometry_table=pd.DataFrame(geometry_rows),
        chebyshev_table=pd.DataFrame(cheb_rows),
        ordinates_table=pd.DataFrame(ordinate_rows),
        section_table=pd.DataFrame(stress_rows),
        points_table=pd.DataFrame(point_rows),
        omega=omega,
        density=density,
        Z=Z,
        area_coefficients=area_polynomial.coef,
        load_model=load_model,
    )


def lm_sigma(P, points):
    """P в K, результат MPa; NaN означает вне оцифрованного графика."""
    p = np.asarray(P, dtype=float) / 1000.0
    return np.where(
        (p >= points[0, 0]) & (p <= points[-1, 0]),
        np.exp(np.interp(p, points[:, 0], np.log(points[:, 1]))),
        np.nan,
    )


def lm_parameter(sigma_MPa, points):
    """Обратная интерполяция той же logσ(P), без экстраполяции."""
    s = np.asarray(sigma_MPa, dtype=float)
    valid = (s >= points[-1, 1]) & (s <= points[0, 1])
    log_s = np.log(np.where(s > 0, s, 1.0))
    return np.where(valid, 1000.0 * np.interp(log_s, np.log(points[::-1, 1]), points[::-1, 0]), np.nan)


def candidate_temperature_bound(radial, stage, cfg):
    """Maximum relative total temperature over BOTH complete radial states.

    recovery=1, no cooling: a conservative thermal bound, NOT an independently
    solved metal temperature. No user-assigned temperatures or fixed cp.
    """
    sides = {}
    for side in ("inlet", "outlet"):
        frame = radial[side]
        radius = np.asarray(frame["r"], dtype=float)
        temperature = np.asarray(frame["T"], dtype=float)
        speed = np.asarray(frame["w"], dtype=float)
        if (
            radius.ndim != 1
            or len(radius) < 2
            or temperature.shape != radius.shape
            or speed.shape != radius.shape
            or not np.all(np.isfinite(radius))
            or np.any(np.diff(radius) <= 0)
            or not np.all(np.isfinite(temperature))
            or np.any(temperature <= 0)
            or not np.all(np.isfinite(speed))
            or np.any(speed < 0)
        ):
            raise ValueError(f"{side}: недопустимые радиальные состояния r, T, w")
        relative_total = np.array(
            [
                inv_h(h(float(T), stage["alpha"], cfg) + float(w) ** 2 / 2, stage["alpha"], cfg)
                for T, w in zip(temperature, speed)
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(relative_total)) or np.any(relative_total <= 0):
            raise ValueError(f"{side}: недопустимая относительная полная температура")
        sides[side] = dict(
            r_m=radius.copy(),
            relative_total_K=relative_total,
            min_K=float(relative_total.min()),
            max_K=float(relative_total.max()),
        )
    return dict(
        min_relative_total_K=min(side["min_K"] for side in sides.values()),
        upper_K=max(side["max_K"] for side in sides.values()),
        sides=sides,
        origin="max inv_h(h(T)+w²/2) по обоим полным радиальным состояниям; "
        "recovery=1, без охлаждения; верхняя тепловая оценка, не расчёт Tмет",
    )


def _candidate_lm_rows(rotor, stresses, bound, requirements, points):
    """Evaluate only tensile normal stress; unknown allowable always fails."""
    rows = []
    temperature = bound["upper_K"]
    life = float(requirements["life_hours"])
    C = float(requirements["C_LM"])
    P = temperature * (C + np.log10(life))
    allowed = float(lm_sigma(P, points))
    known = bool(np.isfinite(allowed) and allowed > 0)
    required = float(requirements["required_margin"])
    for stress in stresses:
        sigma = float(stress["sigma_normal_max_MPa"])
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Неконечное/отрицательное расчётное растягивающее напряжение")
        # At the free tip N=M=0: infinity is valid ONLY with a known allowable.
        margin = allowed / sigma if known and sigma > 0 else (np.inf if known else np.nan)
        inverse = float(lm_parameter(sigma, points)) if sigma > 0 else np.nan
        loglife = inverse / temperature - C if np.isfinite(inverse) else np.nan
        rupture = 10.0**loglife if np.isfinite(loglife) and loglife < 308 else np.nan
        design_P = float(lm_parameter(required * sigma, points)) if sigma > 0 else np.nan
        design_loglife = design_P / temperature - C if np.isfinite(design_P) else np.nan
        design_life = 10.0**design_loglife if np.isfinite(design_loglife) and design_loglife < 308 else np.nan
        passed = bool(known and margin >= required)
        reason = (
            ""
            if passed
            else "P вне документированной LM-кривой: допуск неизвестен"
            if not known
            else "Запас длительной прочности по нормальным напряжениям ниже требования"
        )
        rows.append(
            dict(
                rotor=rotor,
                **stress,
                T_bound_K=temperature,
                life_hours=life,
                P_K=P,
                allowable_MPa=allowed,
                margin=margin,
                required_margin=required,
                rupture_hours=rupture,
                design_life_hours=design_life,
                passed=passed,
                material=requirements["material"],
                reason=reason,
                scope="Только длительная прочность по нормальным напряжениям, не общий запас",
            )
        )
    return rows


def candidate_strength(result, profiles, radials, cfg, requirements):
    """Screen actual five-section profiles of BOTH rotors, without side effects.

    requirements has mandatory material, life_hours, C_LM, curve_points
    (P/1000 in K, stress in MPa), required_margin and density_kg_m3.
    Curve provenance and material/life suitability must be justified by caller.
    Unknown requirements/allowables yield passed=False, never a green fallback.

    table contains five-section trapezoidal centrifugal tension AND three-section
    quadratic-area centrifugal tension + gas bending. Both methods must meet the
    required normal-stress LM margin. They are not summed or conflated.
    """
    rows, reasons, rotor_results, bounds = [], [], {}, {}

    def finish():
        table = pd.DataFrame(rows)
        if table.empty:
            minimum = np.nan
        else:
            margins = table["margin"].to_numpy(dtype=float)
            minimum = float(np.min(margins)) if not np.any(np.isnan(margins)) else np.nan
        passed = bool(not reasons and len(rotor_results) == 2 and not table.empty and table["passed"].all())
        return dict(
            table=table,
            passed=passed,
            min_margin=minimum,
            rotor_results=rotor_results,
            temperature_bounds=bounds,
            reasons=reasons,
        )

    required = ("material", "life_hours", "C_LM", "curve_points", "required_margin", "density_kg_m3")
    missing = [key for key in required if key not in requirements or requirements[key] is None]
    if missing:
        reasons.append("Не заданы требования: " + ", ".join(missing))
        return finish()
    try:
        if not isinstance(requirements["material"], str) or not requirements["material"].strip():
            raise ValueError("Нужна явно идентифицированная марка материала")
        life, C = float(requirements["life_hours"]), float(requirements["C_LM"])
        density = float(requirements["density_kg_m3"])
        margin = float(requirements["required_margin"])
        if not np.isfinite(life) or life <= 0 or not np.isfinite(C) or C + np.log10(life) <= 0:
            raise ValueError("Ресурс должен быть >0 ч, C_LM конечен, C_LM+log10(ресурс)>0")
        if not np.isfinite(density) or density <= 0 or not np.isfinite(margin) or margin <= 0:
            raise ValueError("Плотность и требуемый запас должны быть конечными и >0")
        points = np.asarray(requirements["curve_points"], dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or not np.all(np.isfinite(points))
            or np.any(points[:, 0] <= 0)
            or np.any(points[:, 1] <= 0)
            or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(np.diff(points[:, 1]) >= 0)
        ):
            raise ValueError("LM-кривая: возрастающие P/1000>0 и убывающие σ>0, без экстраполяции")
        if len(result["stages"]) != 2 or len(radials) != 2:
            raise ValueError("Проверка требует обе ступени и радиальные состояния обоих РК")
        # Recompute areas from the actual polygons; do not trust stale cached area.
        actual_areas = {}
        for rotor in (1, 2):
            radii = []
            for j in range(5):
                profile = profiles[(f"РК{rotor}", j)]
                polygon = np.asarray(profile["polygon"], dtype=float)
                if (
                    polygon.ndim != 2
                    or polygon.shape[1] != 2
                    or len(polygon) < 4
                    or not np.all(np.isfinite(polygon))
                ):
                    raise ValueError(f"РК{rotor}, сечение {j}: недопустимый реальный контур")
                radius = float(profile["radius"])
                if not np.isfinite(radius) or radius <= 0:
                    raise ValueError(f"РК{rotor}, сечение {j}: недопустимый радиус")
                area = ukr_section_properties(polygon)["F"]
                actual_areas[(f"РК{rotor}", j)] = dict(radius=radius, area=area)
                radii.append(radius)
            if np.any(np.diff(radii) <= 0):
                raise ValueError(f"РК{rotor}: пять радиусов должны строго возрастать")
        trapezoids = mechanical_trapezoid_sections(result, actual_areas, density_kg_m3=density)
    except (KeyError, TypeError, ValueError, IndexError, FloatingPointError, OverflowError) as error:
        reasons.append(str(error))
        return finish()

    for rotor in (1, 2):
        try:
            bound = candidate_temperature_bound(radials[rotor - 1], result["stages"][rotor - 1], cfg)
            bounds[rotor] = bound
            ukr = ukr_rotor_strength(
                result,
                profiles,
                radials,
                cfg,
                requirements,
                rotor=rotor,
                load_model="radial",
            )
            rotor_results[rotor] = ukr
            preliminary = trapezoids.loc[trapezoids["rotor"] == rotor].copy()
            stresses = []
            for entry in preliminary.itertuples(index=False):
                stresses.append(
                    dict(
                        method="trapezoid_5_tension",
                        section=int(entry.section),
                        section_name=f"Сечение {entry.section}",
                        r_m=float(entry.r),
                        sigma_tension_MPa=float(entry.sigma_tension) / 1e6,
                        sigma_bending_min_MPa=np.nan,
                        sigma_bending_max_MPa=np.nan,
                        sigma_normal_min_MPa=float(entry.sigma_tension) / 1e6,
                        sigma_normal_max_MPa=max(0.0, float(entry.sigma_tension)) / 1e6,
                    )
                )
            for index, section in zip((0, 2, 4), ukr["sections"]):
                total = np.asarray(section["sigma_total"], dtype=float)
                bending = np.asarray(section["sigma_bending"], dtype=float)
                if not np.all(np.isfinite(total)) or not np.all(np.isfinite(bending)):
                    raise ValueError("Неконечные нормальные напряжения UKR")
                stresses.append(
                    dict(
                        method="quadratic_3_tension_gas_bending",
                        section=index,
                        section_name=section["name"],
                        r_m=float(section["r"]),
                        sigma_tension_MPa=float(section["sigma_tension"]) / 1e6,
                        sigma_bending_min_MPa=float(bending.min()) / 1e6,
                        sigma_bending_max_MPa=float(bending.max()) / 1e6,
                        sigma_normal_min_MPa=float(total.min()) / 1e6,
                        sigma_normal_max_MPa=max(0.0, float(total.max())) / 1e6,
                    )
                )
            rotor_rows = _candidate_lm_rows(rotor, stresses, bound, requirements, points)
            rows.extend(rotor_rows)
            ukr["trapezoid_table"] = preliminary
            ukr["lm_table"] = pd.DataFrame(rotor_rows)
            for row in rotor_rows:
                if not row["passed"]:
                    reasons.append(f"РК{rotor}, {row['method']}, {row['section_name']}: {row['reason']}")
        except (KeyError, TypeError, ValueError, IndexError, FloatingPointError, OverflowError) as error:
            reasons.append(f"РК{rotor}: {error}")
    return finish()
