"""Таблицы параметров ступеней, радиальных сечений и ресурса."""

import numpy as np
import pandas as pd

from ..dxf.profiles import CAD_SECTIONS, edge_chord, profile_metal_edges
from ..thermo.gas import Bad
from ..mechanics.materials import (
    IN738C_REQUIREMENTS,
    IN738C_RUPTURE_DATA,
    LEGACY_LM_POINTS,
    LEGACY_ROTOR2,
    ZHS6K_DENSITY,
    ZHS6K_RUPTURE_DATA,
    ZHS6K_SOURCE,
    ZHS6K_URL,
    ZHS6U_RUPTURE_DATA,
    ZHS6U_SOURCE,
    ZHS6U_URL,
    zhs6u_lm_points,
)
from ..geometry.profiles import cascade_inputs
from ..mechanics.strength import (
    candidate_strength,
    lm_parameter,
    lm_sigma,
    mechanical_trapezoid_sections,
    ukr_gas_loads,
)


def stage_table(state):
    stage_fields = {
        "Степень реактивности": ("rho", 1),
        "H₀, кДж/кг": ("H0", 0.001),
        "Hc, кДж/кг": ("Hc", 0.001),
        "Hl, кДж/кг": ("Hl", 0.001),
        "Lu, кДж/кг": ("Lu", 0.001),
        "Lt, кДж/кг": ("Lt", 0.001),
        "φ": ("phi", 1),
        "ψ": ("psi", 1),
        "ηu": ("eta_u", 1),
        "ηт": ("eta_t", 1),
        "η*т": ("eta_star", 1),
        "α₁, °": ("a1", 1),
        "α₂, °": ("a2", 1),
        "β₁, °": ("beta1", 1),
        "β₂, °": ("beta2", 1),
        "u₁, м/с": ("u1", 1),
        "u₂, м/с": ("u2", 1),
        "c₂u, м/с": ("c2u", 1),
        "c₁, м/с": ("c1", 1),
        "c₂, м/с": ("c2", 1),
        "w₁, м/с": ("w1", 1),
        "w₂, м/с": ("w2", 1),
        "Mc₁": ("M_c1", 1),
        "Mw₂": ("M_w2", 1),
        "Радиальный рабочий зазор, мм": ("delta", 1000),
        "Входное кольцо, см²": ("A1", 1e4),
        "Выходное кольцо, см²": ("A2", 1e4),
        "Кольцо в сечении 2+, см²": ("A_post", 1e4),
        "hc, кДж/кг": ("hc", 0.001),
        "hc эффективная, кДж/кг": ("hc_eff", 0.001),
        "hl, кДж/кг": ("hl", 0.001),
        "hv, кДж/кг": ("hv", 0.001),
        "h зазор, кДж/кг": ("hgap", 0.001),
        "h диск, кДж/кг": ("hdisc", 0.001),
        "N диск, кВт": ("Ndisc", 0.001),
    }
    stage_values = pd.DataFrame(
        {
            f"Ступень {i}": {label: stage[key] * scale for label, (key, scale) in stage_fields.items()}
            for i, stage in enumerate(state["stages"], 1)
        }
    ).rename_axis("Параметр")
    return stage_values


def radial_tables(state, radials, channel, profiles):
    angle_rows, exit_rows = [], []
    cascade_specs = cascade_inputs(state, radials, channel)
    channel_blades = channel["blade_rows"].set_index("name")
    for i, rd in enumerate(radials, 1):
        stator, rotor = f"СА{i}", f"РК{i}"
        inlet, outlet = rd["inlet"], rd["outlet"]
        stator_profiles = [profiles[stator, j] for j in range(5)]
        rotor_profiles = [profiles[rotor, j] for j in range(5)]
        sa_r1 = [p["radius"] for p in stator_profiles]
        rk_r2 = [p["radius"] for p in rotor_profiles]
        rk_r1 = rd.get("blade_sections", rd["sections"])["in_r"]
        blade = channel_blades.loc[stator]
        r0_hub = blade.rtip - blade.l_in
        # На входе СА используется та же массово-площадная привязка, что в cascade_inputs.
        sa_r0 = np.sqrt(r0_hub**2 + rd["sections"]["mass_fraction"] * (blade.rtip**2 - r0_hub**2))
        for label, f in (("Втулочный", 0.0), ("Средний", 0.5), ("Периферийный", 1.0)):
            r0 = sa_r0.iloc[int(4 * f)]
            r1 = sa_r1[int(4 * f)]
            r2 = rk_r2[int(4 * f)]
            key = {"Ступень": i, "Радиус": label}
            ca2 = np.interp(r2, outlet.r, outlet.ca)
            cu2 = np.interp(r2, outlet.r, outlet.cu)
            exit_rows.append(
                {
                    **key,
                    "r₂, мм": r2 * 1000,
                    "c₂a, м/с": ca2,
                    "c₂u, м/с": cu2,
                    "α₂, °": np.degrees(np.arctan2(ca2, cu2)),
                }
            )
            angle_rows.append(
                {
                    **key,
                    "r₀, мм": r0 * 1000,
                    "r₁, мм": r1 * 1000,
                    "r₂, мм": r2 * 1000,
                    "α₀л, °": np.interp(r0, sa_r0, [p["beta_in_metal"] for p in stator_profiles]),
                    "α₀, °": np.interp(r0, sa_r0, [p["beta_in"] for p in cascade_specs[stator]]),
                    "α₁л, °": np.interp(r1, sa_r1, [p["beta_out_metal"] for p in stator_profiles]),
                    "α₁, °": np.interp(r1, inlet.r, inlet.alpha),
                    "β₁л, °": rotor_profiles[int(4 * f)]["beta_in_metal"],
                    "r₁ РК, мм": rk_r1.iloc[int(4 * f)] * 1000,
                    "β₁, °": rotor_profiles[int(4 * f)]["beta_in_flow"],
                    "β₂л, °": np.interp(r2, rk_r2, [p["beta_out_metal"] for p in rotor_profiles]),
                    "β₂, °": np.interp(r2, outlet.r, outlet.beta),
                }
            )

    stage_angles_by_radius = pd.DataFrame(angle_rows)
    deviation_angles_by_radius = stage_angles_by_radius[["Ступень", "Радиус", "r₁, мм", "r₂, мм"]].assign(
        **{
            "δα₁ = α₁ − α₁л, °": stage_angles_by_radius["α₁, °"] - stage_angles_by_radius["α₁л, °"],
            "δβ₂ = β₂ − β₂л, °": stage_angles_by_radius["β₂, °"] - stage_angles_by_radius["β₂л, °"],
        }
    )
    rotor_exit_by_radius = pd.DataFrame(exit_rows)

    radial_checks = pd.DataFrame(
        [
            {
                "Ступень": i,
                "ΔG СА, кг/с": rd["mass_in_residual"],
                "ΔG РК, кг/с": rd["mass_out_residual"],
                "max ΔLu, Дж/кг": rd["euler_max_residual"],
                "Размах α₁, °": np.ptp(rd["inlet"].alpha),
                "Отн. невязка радиального равновесия за РК": rd["radial_eq_relative"],
                "Средняя ΔLu, Дж/кг": rd["mean_euler_residual"],
                "Lu min, Дж/кг": rd["outlet"].Lu.min(),
                "Lu max, Дж/кг": rd["outlet"].Lu.max(),
                "Поправка полного давления СА, %": rd["pressure_change_pct"],
                "Поправка скорости СА, %": rd["inlet_mean_velocity_change_pct"],
                "Mc₁ max": rd["inlet"]["M_c"].max(),
                "Mw₂ max": rd["outlet"]["M_w"].max(),
                "ψ min": rd["psi_required_min"],
                "ψ max": rd["psi_required_max"],
            }
            for i, rd in enumerate(radials, 1)
        ]
    )

    radial_sections = pd.concat(
        [rd.get("blade_sections", rd["sections"]).assign(Ступень=i) for i, rd in enumerate(radials, 1)], ignore_index=True
    )

    radial_distribution = {
        side: pd.concat([rd[side].assign(Ступень=i) for i, rd in enumerate(radials, 1)], ignore_index=True)
        for side in ("inlet", "outlet")
    }
    return (
        cascade_specs,
        stage_angles_by_radius,
        deviation_angles_by_radius,
        rotor_exit_by_radius,
        radial_checks,
        radial_sections,
        radial_distribution,
    )


def profile_angle_table(profiles):
    profile_angles = pd.DataFrame(
        [
            {
                "Венец": row,
                "Сечение": j,
                "Угол установки, °": p["stagger_deg"],
                "Угол входа по металлу, °": p["beta_in_metal"],
                "Угол выхода по металлу, °": p["beta_out_metal"],
                "Угол потока на выходе, °": p["beta_out_actual_flow"],
                "Угол по горлу, °": p["throat_angle_deg"],
                "Радиус входа, мм": p["rLE"] * 1e3,
                "Радиус выхода, мм": p["rTE"] * 1e3,
                "Макс. толщина, мм": p["maximum_thickness_m"] * 1e3,
            }
            for (row, j), p in profiles.items()
        ]
    )
    return profile_angles


def strength_tables(state, profiles, strength, requirements, radials=None):
    detail_keys = (
        "geometry_table",
        "chebyshev_table",
        "ordinates_table",
        "section_table",
        "points_table",
        "span",
    )
    strength_frames = {key: [] for key in detail_keys}
    checks = []
    for i in (1, 2):
        rotor = strength["rotor_results"].get(i)
        if rotor is None:
            raise Bad(f"РК{i}: прочность не рассчитана")
        for j, section in zip((0, 2, 4), rotor["sections"], strict=True):
            np.testing.assert_array_equal(section["polygon"], profiles[f"РК{i}", j]["polygon"])
        for key in detail_keys:
            strength_frames[key].append(rotor[key].assign(РК=i))

        span = rotor["span"]
        torque = rotor["Z"] * np.trapezoid(span.r * span.qy, span.r)
        stage = state["stages"][i - 1]
        euler = stage["G"] * stage["Lu"] / rotor["omega"]
        # Сечение пера заканчивается под зазором. Сравнение по Эйлеру требует
        # интеграла по всему газовому кольцу. В нагрузку металла эту часть не вносим.
        extra = 0.0
        flow = radials[i - 1] if radials is not None else {}
        tip = span.r.iloc[-1]
        wall = flow["outlet"].r.iloc[-1] if flow else tip
        if "blade_sections" in flow and wall > tip:
            np.testing.assert_allclose(wall - tip, stage["delta"], atol=1e-10, rtol=0)
            r = np.linspace(tip, wall, 301)
            _, qy = ukr_gas_loads(r, stage, flow, rotor["Z"], state["cfg"], "radial")
            extra = rotor["Z"] * np.trapezoid(r * qy, r)
        checks.append(
            {
                "РК": i,
                "Момент по нагрузке, Н·м": torque,
                "Момент кольцевой полосы над пером, Н·м": extra,
                "Момент по полному кольцу, Н·м": torque + extra,
                "Невязка по полному кольцу, Н·м": torque + extra - euler,
                "Момент по Эйлеру, Н·м": euler,
                "Отличие момента, %": 100 * (torque / euler - 1),
                "N на свободном конце, Н": span.N.iloc[-1],
                "max |M| на свободном конце, Н·м": max(abs(span.Mxi.iloc[-1]), abs(span.Meta.iloc[-1])),
                "F(r) положительна": bool((span.F > 0).all()),
            }
        )

    strength_details = {key: pd.concat(tables, ignore_index=True) for key, tables in strength_frames.items()}
    strength_checks = pd.DataFrame(checks)

    tension_five = mechanical_trapezoid_sections(state, profiles, requirements["density_kg_m3"]).rename(
        columns={
            "rotor": "РК",
            "section": "Сечение",
            "r": "r, мм",
            "F": "F, мм²",
            "N": "N, Н",
            "sigma_tension": "σN трапеции, МПа",
        }
    )
    tension_five["r, мм"] *= 1e3
    tension_five["F, мм²"] *= 1e6
    tension_five["σN трапеции, МПа"] *= 1e-6
    return strength_details, strength_checks, tension_five


def resource_tables(state, profiles, radials, strength, requirements):
    life_target = requirements["life_hours"]
    required_margin = requirements["required_margin"]
    ref_req = dict(IN738C_REQUIREMENTS, life_hours=life_target, required_margin=required_margin)
    ref_strength = candidate_strength(state, profiles, radials, state["cfg"], ref_req)
    limit_columns = [
        "rotor",
        "material",
        "method",
        "section_name",
        "T_bound_K",
        "sigma_normal_max_MPa",
        "allowable_MPa",
        "margin",
        "rupture_hours",
        "life_hours",
        "design_life_hours",
    ]
    resource_comparison = pd.concat(
        [
            result["table"].loc[
                result["table"].groupby("rotor")["sigma_normal_max_MPa"].idxmax(), limit_columns
            ]
            for result in (strength, ref_strength)
        ],
        ignore_index=True,
    )
    resource_comparison["T_bound_C"] = resource_comparison.T_bound_K - 273.15
    resource_comparison["stress_required_at_target_MPa"] = (
        resource_comparison.sigma_normal_max_MPa * required_margin
    )
    resource_comparison["meets_model_margin"] = resource_comparison.margin.ge(required_margin)
    material_evidence = pd.DataFrame(
        [
            dict(
                material=requirements["material"],
                min_source_T_K=data.T_K.min(),
                max_source_T_K=data.T_K.max(),
                max_source_time_h=data.life_h.max(),
                source=requirements["curve_source"],
                source_url=requirements["source_url"],
            )
            for requirements, data in (
                (requirements, ZHS6U_RUPTURE_DATA),
                (IN738C_REQUIREMENTS, IN738C_RUPTURE_DATA),
            )
        ]
    )
    resource_comparison = resource_comparison.merge(material_evidence, on="material", validate="many_to_one")
    resource_comparison["within_source_temperature_range"] = resource_comparison.T_bound_K.between(
        resource_comparison.min_source_T_K, resource_comparison.max_source_T_K
    )
    resource_comparison["design_life_exceeds_source_time_range"] = (
        resource_comparison.design_life_hours > resource_comparison.max_source_time_h
    )

    resource_view = resource_comparison.copy()
    resource_view["design_life_hours"] = resource_view.apply(
        lambda row: (
            f"> {row.max_source_time_h:g} (модель)"
            if row.design_life_exceeds_source_time_range
            else f"{row.design_life_hours:.2f}"
            if np.isfinite(row.design_life_hours)
            else "—"
        ),
        axis=1,
    )

    zhs6u_limits = resource_comparison.loc[resource_comparison.material.eq(requirements["material"])]
    hotter_rows = []
    for row in zhs6u_limits.itertuples(index=False):
        data = ZHS6U_RUPTURE_DATA
        matching = data.loc[data.life_h.eq(life_target) & data.T_K.ge(row.T_bound_K)].sort_values("T_K")
        point = matching.iloc[0] if not matching.empty else None
        sigma_life = float(point.sigma_MPa) if point is not None else np.nan
        hotter_margin = sigma_life / row.sigma_normal_max_MPa
        hotter_rows.append(
            dict(
                rotor=row.rotor,
                material=row.material,
                T_bound_C=row.T_bound_C,
                life_h=life_target,
                sigma_normal_max_MPa=row.sigma_normal_max_MPa,
                required_MPa=row.stress_required_at_target_MPa,
                source_temperature_C=float(point.T_C) if point is not None else np.nan,
                source_sigma_MPa=sigma_life,
                source_margin=hotter_margin,
                source=ZHS6U_SOURCE,
                source_url=ZHS6U_URL,
                status=(
                    "нет табличной точки"
                    if point is None
                    else "ориентир выполнен"
                    if hotter_margin >= required_margin
                    else "оценка снизу недостаточна"
                ),
            )
        )
    resource_hotter_table = pd.DataFrame(hotter_rows)

    # Проверяем, насколько выбор C в принятой мастер-кривой влияет на запас при заданном ресурсе.
    sensitivity = []
    for lm_c in (15.0, requirements["C_LM"], 25.0):
        _, points = zhs6u_lm_points(ZHS6U_RUPTURE_DATA, lm_c)
        for row in zhs6u_limits.itertuples(index=False):
            parameter = row.T_bound_K * (lm_c + np.log10(life_target))
            sigma_life = float(lm_sigma(parameter, points))
            sensitivity.append(
                dict(
                    rotor=row.rotor,
                    life_h=life_target,
                    C_LM=lm_c,
                    P_K=parameter,
                    model_sigma_MPa=sigma_life,
                    model_margin=sigma_life / row.sigma_normal_max_MPa,
                )
            )
    resource_lm_sensitivity = pd.DataFrame(sensitivity)

    # РК2 при смене материала: газовый изгиб в этой модели не зависит от плотности.
    # Пересчитываем линейный по плотности вклад растяжения в каждом из двух методов.
    rotor2 = strength["table"].loc[lambda d: d.rotor.eq(2)]
    rho_ratio = ZHS6K_DENSITY / requirements["density_kg_m3"]
    sigma_zhs6k = rotor2.sigma_normal_max_MPa + (rho_ratio - 1) * rotor2.sigma_tension_MPa
    zhs6k_limit = rotor2.loc[sigma_zhs6k.idxmax()]
    zhs6k_sigma = float(sigma_zhs6k.max())
    zhs6k_t = zhs6k_limit.T_bound_K - 273.15
    zhs6k_reference_t = ZHS6K_RUPTURE_DATA.T_C.iat[0]
    log_h = np.log10(ZHS6K_RUPTURE_DATA.life_h.to_numpy())
    log_sigma = np.log10(ZHS6K_RUPTURE_DATA.sigma_MPa.to_numpy())
    slope = (log_sigma[1] - log_sigma[0]) / (log_h[1] - log_h[0])
    zhs6k_screen = 10.0 ** (log_sigma[0] + slope * (np.log10(life_target) - log_h[0]))
    reference = ZHS6K_RUPTURE_DATA.loc[ZHS6K_RUPTURE_DATA.life_h.eq(life_target)]
    if not reference.empty:
        zhs6k_screen = float(reference.sigma_MPa.iloc[0])
        status = f"Табличная точка при {zhs6k_reference_t:g} °C на {life_target:g} ч."
    elif min(log_h) < np.log10(life_target) < max(log_h):
        status = "Интерполяция по двум точкам."
    else:
        status = f"Экстраполяция по двум точкам. Требуется подтверждение на {life_target:g} ч."
    if zhs6k_t > zhs6k_reference_t:
        zhs6k_screen = np.nan
        status = "Расчётная температура превышает температуру исходных данных."
    resource_zhs6k = pd.DataFrame(
        [
            dict(
                rotor=2,
                material="ЖС6К, равноосное литьё",
                density_kg_m3=ZHS6K_DENSITY,
                T_bound_C=zhs6k_t,
                reference_T_C=zhs6k_reference_t,
                life_h=life_target,
                sigma_normal_max_MPa=zhs6k_sigma,
                reference_sigma_MPa=zhs6k_screen,
                reference_margin=zhs6k_screen / zhs6k_sigma,
                source=ZHS6K_SOURCE,
                source_url=ZHS6K_URL,
                status=status,
            )
        ]
    )

    # В прежнем файле точки графика округлены. Сохраняем и архивное, и воспроизведённое значение.
    t = LEGACY_ROTOR2["T_bound_K"]
    s = LEGACY_ROTOR2["sigma_normal_max_MPa"]
    legacy_c = LEGACY_ROTOR2["C_LM"]
    legacy_sigma = float(lm_sigma(t * (legacy_c + np.log10(life_target)), LEGACY_LM_POINTS))
    resource_historical = pd.DataFrame(
        [
            dict(
                **LEGACY_ROTOR2,
                life_h=life_target,
                required_margin=required_margin,
                recomputed_rupture_hours=10.0 ** (float(lm_parameter(s, LEGACY_LM_POINTS)) / t - legacy_c),
                design_life_hours=10.0
                ** (float(lm_parameter(required_margin * s, LEGACY_LM_POINTS)) / t - legacy_c),
                sigma_at_target_MPa=legacy_sigma,
                margin_at_target=legacy_sigma / s,
            )
        ]
    )
    return (
        resource_comparison,
        resource_view,
        resource_hotter_table,
        resource_lm_sensitivity,
        resource_zhs6k,
        resource_historical,
    )


def blade_parameters(profiles):
    stage2_parameter_blocks = {}
    section_names = ("Втулка", "Среднее", "Периферия")
    for row, inlet_label, outlet_label, flow_outlet_label, incidence_label in (
        ("СА2", "α₀л, °", "α₁л, °", "δ₁, °", "i₀, °"),
        ("РК2", "β₁л, °", "β₂л, °", "δ₂, °", "i₁, °"),
    ):
        section_values = {}
        for (j, _, _), section in zip(CAD_SECTIONS, section_names, strict=True):
            profile = profiles[row, j]
            points, *_, r_le, r_te = profile_metal_edges(profile)
            axial = 1000 * profile["bax"]
            chord_mm, gamma = edge_chord(points)
            flow_in = profile["beta_in_flow"]
            metal_in = profile["beta_in_metal"]
            section_values[section] = {
                inlet_label: metal_in,
                outlet_label: profile["beta_out_metal"],
                flow_outlet_label: profile["beta_out_actual_flow"],
                incidence_label: metal_in - flow_in,
                "γ, °": gamma,
                "Хорда по концам средней линии, мм": chord_mm,
                "Осевая проекция хорды, мм": points[1, 0] - points[0, 0],
                "Осевая ширина профиля, мм": axial,
                "Хорда расчётной схемы, мм": 1000 * profile["chord"],
                "Угол установки расчётной схемы, °": profile["stagger_deg"],
                "χ₁, °": 180 - gamma - metal_in,
                "Диаметр окружности на входе, мм": 2 * r_le,
                "Диаметр окружности на выходе, мм": 2 * r_te,
            }
        block = pd.DataFrame(section_values)
        block.columns = pd.MultiIndex.from_product([[row], section_names])
        stage2_parameter_blocks[row] = block

    stage2_blade_parameters = pd.concat(stage2_parameter_blocks, names=["Венец", "Параметр"], sort=False)
    return stage2_blade_parameters
