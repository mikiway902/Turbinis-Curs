"""Перо и диск блиска, болты, метод двух расчётов и контроль по МКЭ."""

import math

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..geometry.profiles import ukr_section_properties
from .strength import (
    _candidate_lm_rows,
    candidate_temperature_bound,
    lm_sigma,
    ukr_gas_loads,
    ukr_tail,
)


# Модель блиска. Обе ступени, все пять сечений. Ось x направлена вдоль потока.
def blade_result(i, state, all_profiles, radials, strength, disk, requirements, *, aligned=True):
    row = f"РК{i}"
    rotor = strength["rotor_results"][i]
    profiles = [all_profiles[row, j] for j in range(5)]
    sec = [ukr_section_properties(p["polygon"]) for p in profiles]
    r = np.array([p["radius"] for p in profiles])
    x = np.array(
        [p["x_le_m" if aligned else "unstacked_x_le_m"] + s["centroid"][0] for p, s in zip(profiles, sec)]
    )
    # Нулевой окружной вынос центров масс, фактическое осевое положение по чертежу.
    area = np.array([p["area"] for p in profiles])
    np.testing.assert_allclose([s["F"] for s in sec], area, atol=0.0, rtol=2e-6)
    rr = np.unique(np.r_[r, np.linspace(*r[[0, -1]], 1601)])
    F = PchipInterpolator(r, area)(rr)
    xx = PchipInterpolator(r, x)(rr)
    omega, rho, Z = rotor["omega"], rotor["density"], rotor["Z"]
    qx, qy = ukr_gas_loads(rr, state["stages"][i - 1], radials[i - 1], Z, state["cfg"], "radial")
    N = rho * omega**2 * ukr_tail(rr, rr * F)
    Mx = rr * ukr_tail(rr, qy) - ukr_tail(rr, rr * qy)
    My_g = ukr_tail(rr, rr * qx) - rr * ukr_tail(rr, qx)
    My_c = xx * N - rho * omega**2 * ukr_tail(rr, rr * F * xx)
    data = []
    for j, k in enumerate(np.searchsorted(rr, r)):
        s = sec[j]
        Q = np.array([[s["Ieta"], s["Ixy"]], [s["Ixy"], s["Ixi"]]])
        # ∫xσdF = −My, ∫yσdF = Mx. Контроль без поворота к главным осям.
        grad = np.linalg.solve(Q, [-My_g[k] - My_c[k], Mx[k]])
        bend = s["centered"] @ grad
        total = (N[k] / F[k] + bend) / 1e6
        data.append(
            dict(
                rotor=i,
                section=j,
                r_m=r[j],
                x_c_mm=x[j] * 1000,
                F_mm2=F[k] * 1e6,
                N_N=N[k],
                Mx_gas_Nm=Mx[k],
                My_gas_Nm=My_g[k],
                My_spin_Nm=My_c[k],
                sigma_min_MPa=total.min(),
                sigma_normal_max_MPa=total.max(),
                sigma_tension_MPa=N[k] / F[k] / 1e6,
            )
        )
    tmax = candidate_temperature_bound(radials[i - 1], state["stages"][i - 1], state["cfg"])["upper_K"]
    if requirements["curve_points"] is None:
        # Например, для ЖС6К запас можно оценить по номограмме на заданное время.
        # Силы и напряжения не требуют кривой Ларсона — Миллера.
        values = pd.DataFrame(data)
    else:
        values = pd.DataFrame(
            _candidate_lm_rows(
                i,
                [{k: v for k, v in d.items() if k != "rotor"} for d in data],
                {"upper_K": tmax},
                requirements,
                requirements["curve_points"],
            )
        )
    np.testing.assert_allclose(N[0], rotor["span"].N.iloc[0], rtol=0.01)
    return dict(
        data=values,
        T=tmax,
        N=N[0],
        Z=Z,
        omega=omega,
        rho=rho,
        R=r[0] * 1000,
        tip=r[-1] * 1000,
        mass=rho * np.trapezoid(F, rr),
        xc=(profiles[0]["x_te_m"] + profiles[0]["x_le_m"]) * 500,
        width=1000 * profiles[0]["bax"] + 2 * disk.rim_land_mm,
    )


def disk_shape(disk, b):
    """Радиус и полная осевая толщина в мм, линейная интерполяция между узлами."""
    r0, r1, r2 = disk.hub_radii
    h0, h1 = disk.hub_widths
    w0, w1 = disk.web_widths
    R, bm = b["R"], b["width"]
    rim = R - disk.rim_depth_mm
    r = np.array([0, r0, r1, r2, r2 + 2, rim - 6, rim - 2, rim, R])
    h = np.array([h0, h0, h1, h1, w0, w1, 1.3 * w1, bm, bm])
    if not (
        np.all(np.diff(r) > 0)
        and np.all(h > 0)
        and r1
        < disk.bolt_radius_mm - disk.bolt_diameter_mm / 2
        < disk.bolt_radius_mm + disk.bolt_diameter_mm / 2
        < r2
        and disk.bolt_diameter_mm < 2 * disk.bolt_radius_mm * math.sin(math.pi / disk.bolt_count)
    ):
        raise ValueError("Проверить размеры диска, расположение и шаг отверстий")
    return r, h


def alloy(t):
    # ЖС6У. Астапов и др., 2018, табл. 1. Температура на входе в К, в полиноме в °C.
    c = np.asarray(t) - 273.15
    if not np.all((20 <= c) & (c <= 1200)):
        raise ValueError("Температура вне диапазона свойств ЖС6У")
    E = (270760.0 - 138.71 * c) * 1e6
    nu = 0.313 + 3e-6 * c + 3e-8 * c**2
    primitive = lambda z: 1e-6 * (11.833 * z - 0.0003 * z * z + 7e-6 * z**3 / 3)
    return E, nu, primitive(c) - primitive(20.0)


def mesh(disk, b, n):
    r, h = disk_shape(disk, b)
    anchors = np.unique(np.r_[r, disk.bolt_radius_mm + disk.bolt_diameter_mm * np.array([-0.5, 0, 0.5])])
    x = np.r_[np.linspace(anchors[:-1], anchors[1:], n, endpoint=False).T.ravel(), r[-1]]
    return x * 0.001, np.interp(x, r, h) * 0.001


def disk_passes(disk, b, T0, Tm, n, *, grid=None, properties=alloy):
    """Два решения задачи плоского напряжённого состояния, СИ."""
    r, h = mesh(disk, b, n) if grid is None else grid
    a, z = r[:-1], r[1:]
    width = (h[:-1] + h[1:]) / 2
    temperature = lambda x: T0 + (Tm - T0) * (x / r[-1]) ** 2
    T = temperature(r)
    E, nu, _ = properties((T[:-1] + T[1:]) / 2)
    theta = properties(T)[2]
    # Интеграл тепловой деформации от внутренней границы каждого кольца.
    g, w = np.polynomial.legendre.leggauss(5)
    x = (z[:, None] + a[:, None] + (z - a)[:, None] * g) / 2
    I = ((properties(temperature(x))[2] * x) @ w) * (z - a) / 2
    # Столбцы I и II. У II нет вращения и температурной деформации.
    B = np.array([b["rho"] * b["omega"] ** 2, 0.0])
    strain = theta[:, None] * [1.0, 0.0]
    sr = np.array([120.0, 150.0]) * 1e6
    st = sr.copy()
    rows = []
    for j, (ri, ro, e, v) in enumerate(zip(a, z, E, nu)):
        if j:
            # При скачке толщины непрерывны h·σr и u/r.
            sr = sr * width[j - 1] / width[j]
            st = (st - nu[j - 1] * rows[-1][0]) * e / E[j - 1] + v * sr
        rows.append((sr, st))
        C1 = (sr + st + e * strain[j]) / 2 + (1 + v) * B * ri**2 / 4
        C2 = (C1 - sr - (3 + v) * B * ri**2 / 8) * ri**2
        term = (C2 + e * I[j] * np.array([1.0, 0.0])) / ro**2
        sr = C1 - term - (3 + v) * B * ro**2 / 8
        st = C1 + term - (1 + 3 * v) * B * ro**2 / 8 - e * strain[j + 1]
        rows.append((sr, st))
    return (
        np.column_stack([a, z]).ravel(),
        np.repeat(width, 2),
        temperature(np.column_stack([a, z]).ravel()),
        np.asarray(rows) / 1e6,
    )


def equivalent(sr, st):
    return np.maximum(np.maximum(sr, st), 0.0) - np.minimum(np.minimum(sr, st), 0.0)


def disk_case(disk, b, T0, Tm, n, load=1.0, *, requirements):
    r, h, T, fields = disk_passes(disk, b, T0, Tm, n, properties=requirements.get("disk_properties", alloy))
    traction = load * b["N"] * b["Z"] / (2 * np.pi * b["R"] * b["width"])  # Н/мм²
    k = (traction - fields[-1, 0, 0]) / fields[-1, 0, 1]
    sr, st = (fields[:, :, 0] + k * fields[:, :, 1]).T
    positions = np.array(
        [
            disk.bolt_radius_mm - disk.bolt_diameter_mm / 2,
            disk.bolt_radius_mm,
            disk.bolt_radius_mm + disk.bolt_diameter_mm / 2,
        ]
    )
    holes = np.isclose(r[:, None] * 1000, positions, rtol=0, atol=1e-7).any(axis=1)
    pitch = 2 * np.pi * disk.bolt_radius_mm / disk.bolt_count
    # УКР, ДЗ 2, с. 7. Форма без деления на σt, включая случай σt = 0.
    local = np.where(holes, (3 - disk.bolt_diameter_mm / pitch) * st - sr, np.nan)
    eq = equivalent(sr, st)
    # Отдельная оценка свободной кромки отверстия с σn = 0.
    limit = np.fmax(eq, np.abs(local))
    req = requirements
    if req["curve_points"] is None:
        # Для нового сплава может быть известно только термоупругое поведение диска.
        # Без кривой длительной прочности сохраняем напряжения и статус «неполные данные».
        allow = np.full_like(T, np.nan)
    else:
        P = T * (req["C_LM"] + np.log10(req["life_hours"]))
        allow = lm_sigma(P, req["curve_points"])
    margin = allow / np.where(limit > 0, limit, np.nan)
    table = pd.DataFrame(
        dict(
            r_mm=1000 * r,
            h_mm=1000 * h,
            T_K=T,
            sr_I=fields[:, 0, 0],
            st_I=fields[:, 1, 0],
            sr_II=fields[:, 0, 1],
            st_II=fields[:, 1, 1],
            eq_I=equivalent(*fields[:, :, 0].T),
            eq_II=equivalent(*fields[:, :, 1].T),
            sr=sr,
            st=st,
            Mohr=eq,
            Mises=np.sqrt(sr * sr + st * st - sr * st),
            st_hole=local,
            life_hours=req["life_hours"],
            peak_MPa=limit,
            allow_MPa=allow,
            margin=margin,
        )
    )
    nj = np.argmax(limit)
    known = np.isfinite(margin)
    worst = np.min(margin[known]) if known.any() else np.nan
    status = (
        "ниже ориентира"
        if worst < req["required_margin"]
        else "неполные данные"
        if not known.all()
        else "в пределах ориентира"
    )
    # Независимый интеграл равновесия половины диска, на один радиан.
    err = (
        np.trapezoid(h * (st * 1e6 - b["rho"] * b["omega"] ** 2 * r * r), r) - traction * 1e6 * h[-1] * r[-1]
    )
    jump = np.max(np.abs(np.diff((sr * h)[1:-1].reshape(-1, 2), axis=1)))
    np.testing.assert_allclose([sr[0], sr[-1]], [st[0], traction], atol=1e-7)
    if jump > 1e-8 or not np.isfinite(fields).all():
        raise ValueError("Нарушена передача усилия между кольцами")
    info = dict(
        T_center_K=T0,
        T_rim_K=Tm,
        r_rim_mm=b["R"],
        width_mm=b["width"],
        Z=b["Z"],
        N_blade_N=b["N"],
        load_factor=load,
        p_MPa=traction,
        k=k,
        sr_rim_MPa=sr[-1],
        center_MPa=sr[0],
        max_Mohr_MPa=eq.max(),
        max_hole_MPa=np.nanmax(abs(local)),
        peak_MPa=limit[nj],
        peak_r_mm=r[nj] * 1000,
        life_hours=req["life_hours"],
        known_min_margin=worst,
        unknown_fraction=1 - known.mean(),
        status=status,
        balance_N=err,
        force_error_N=2 * np.pi * r[-1] * h[-1] * sr[-1] * 1e6 - load * b["Z"] * b["N"],
    )
    return table, info


def disk_fem(disk, b, T0, Tm, n, *, properties=alloy):
    """Независимый расчёт перемещений кольцевыми конечными элементами."""
    from scipy.linalg import solve_banded

    r, h = mesh(disk, b, n)
    length = np.diff(r)
    diag = np.zeros_like(r)
    off = np.zeros_like(length)
    rhs = np.zeros_like(r)
    rhs[-1] = b["Z"] * b["N"] / (2 * np.pi)
    temp = lambda x: T0 + (Tm - T0) * (x / r[-1]) ** 2
    for t in (0.5 - 1 / np.sqrt(12), 0.5 + 1 / np.sqrt(12)):
        x = r[:-1] + t * length
        dv = x * (h[:-1] + t * np.diff(h)) * length / 2
        E, v, eth = properties(temp(x))
        D = E / (1 - v * v)
        for i, (Ni, di) in enumerate(((1 - t, -1 / length), (t, 1 / length))):
            a = slice(i, i + len(x))
            diag[a] += dv * D * (di**2 + 2 * v * di * Ni / x + (Ni / x) ** 2)
            rhs[a] += dv * (D * (1 + v) * eth * (di + Ni / x) + b["rho"] * b["omega"] ** 2 * x * Ni)
        off += dv * D * (-1 / length**2 + v * (1 - 2 * t) / (x * length) + (1 - t) * t / x**2)
    u = np.r_[0.0, solve_banded((1, 1), [np.r_[0.0, off[1:]], diag[1:], np.r_[off[1:], 0.0]], rhs[1:])]
    x = (r[:-1] + r[1:]) / 2
    E, v, eth = properties(temp(x))
    er = np.diff(u) / length - eth
    et = (u[:-1] + u[1:]) / (2 * x) - eth
    return np.column_stack((er + v * et, et + v * er)) * (E / (1 - v**2) * 1e-6)[:, None]


def solve_disks(blades, disk, requirements, center_t, rim_t, subdivisions):
    disk_tables, disk_info, disk_variants, disk_checks = {}, [], [], []
    for i, b in blades.items():
        center = center_t[i - 1]
        rim = rim_t[i - 1] if rim_t[i - 1] is not None else b["T"]
        n = subdivisions
        d, info = disk_case(disk, b, center, rim, n, requirements=requirements)
        disk_tables[i] = d.assign(rotor=i)
        disk_info.append(dict(rotor=i, **info))
        finer, ref = disk_case(disk, b, center, rim, 2 * n, requirements=requirements)
        fem = disk_fem(disk, b, center, rim, n, properties=requirements.get("disk_properties", alloy))
        err = np.abs(fem - d[["sr", "st"]].to_numpy().reshape(-1, 2, 2).mean(axis=1))
        delta = abs(info["peak_MPa"] - ref["peak_MPa"])
        disk_checks.append(
            dict(
                rotor=i,
                rings=len(fem),
                mesh_delta_MPa=delta,
                FEM_sr_MPa=err[:, 0].max(),
                FEM_st_MPa=err[:, 1].max(),
                balance_N=info["balance_N"],
                force_error_N=info["force_error_N"],
            )
        )
        for label, tc, factor in [
            ("−12,5 %", center, 0.875),
            ("номинал", center, 1.0),
            ("+12,5 %", center, 1.125),
            ("изотермический", rim, 1.0),
        ]:
            var, rec = disk_case(disk, b, tc, rim, n, factor, requirements=requirements)
            disk_variants.append(var.assign(rotor=i, variant=label, p_MPa=rec["p_MPa"]))
    disk_summary = pd.DataFrame(disk_info)
    disk_verification = pd.DataFrame(disk_checks)
    if (disk_verification[["FEM_sr_MPa", "FEM_st_MPa", "mesh_delta_MPa"]] > 0.25).any().any():
        raise ValueError("Расхождение при уточнении сетки или проверке МКЭ более 0,25 МПа")
    np.testing.assert_allclose(disk_verification.force_error_N, 0, atol=1e-5)
    return disk_tables, disk_summary, disk_variants, disk_verification


def bolt_shear(
    state,
    disk,
    bolt_shear_planes,
    bolt_moment_factor,
    bolt_safety_factor,
    bolt_temperature_C,
    bolt_rupture_data,
):
    if bolt_temperature_C > 700.0 or not math.isfinite(bolt_temperature_C):
        raise ValueError("Для расчёта ЭИ698 задайте температуру болта не выше 700 °C.")
    if disk.bolt_count < 1 or bolt_shear_planes < 1:
        raise ValueError("Количество болтов и плоскостей среза должно быть положительным.")
    if min(disk.bolt_radius_mm, bolt_moment_factor, bolt_safety_factor, disk.bolt_diameter_mm) <= 0:
        raise ValueError("Радиус, коэффициенты и проверяемый диаметр должны быть положительными.")

    # При промежуточной температуре берём данные для ближайшей большей табличной.
    bolt_reference_C = min(T for T in bolt_rupture_data if T >= bolt_temperature_C)
    bolt_tau_allow_MPa = bolt_rupture_data[bolt_reference_C] / (math.sqrt(3) * bolt_safety_factor)
    bolt_speed_rpm = state["geometry"][0]
    bolt_omega = 2 * math.pi * bolt_speed_rpm / 60
    bolt_area_mm2 = bolt_shear_planes * math.pi * disk.bolt_diameter_mm**2 / 4

    bolt_power_cases = {
        "Обе ступени, до потерь и отбора на компрессор": state["N1"] + state["N2"],
        "Только РК1": state["N1"],
        "Только РК2": state["N2"],
        "Полезная мощность перед редуктором": state["power_W"] / state["cfg"].eta_gear,
    }
    bolt_rows = []
    for joint, power_W in bolt_power_cases.items():
        moment_Nm = abs(power_W / bolt_omega)
        force_N = bolt_moment_factor * moment_Nm / (disk.bolt_count * disk.bolt_radius_mm / 1000)
        diameter_mm = math.sqrt(4 * force_N / (math.pi * bolt_shear_planes * bolt_tau_allow_MPa))
        shear_MPa = force_N / bolt_area_mm2
        bolt_rows.append(
            {
                "Передаваемый момент": joint,
                "N, кВт": power_W / 1000,
                "M, Н·м": moment_Nm,
                "F на болт, Н": force_N,
                "d мин., мм": diameter_mm,
                f"τ при Ø{disk.bolt_diameter_mm:g} мм, МПа": shear_MPa,
                "Срез при проверяемом Ø": "проходит" if shear_MPa <= bolt_tau_allow_MPa else "не проходит",
            }
        )

    bolt_shear_table = pd.DataFrame(bolt_rows).set_index("Передаваемый момент")
    return bolt_shear_table, bolt_speed_rpm, bolt_reference_C, bolt_tau_allow_MPa
