"""Подбор высот, углов, шага и числа лопаток. Укладка по центрам площадей."""

import math
from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .config import SearchSettings
from .geometry.cascade import fixed_profiles, profile_quality_reports, section_profile
from .geometry.profiles import (
    _book_max_inscribed_circle,
    cascade_inputs,
    channel_geometry,
    rotor_sections,
    ukr_section_properties,
)
from .geometry.vinogradov import analytic_walls
from .reference import (
    ALPHA1_GRID_DEG,
    BLADE_SECTIONS,
    CHANNEL_NODES,
    GEOMETRY,
    KAPPA1_GRID,
    KAPPA2_GRID,
    RADIAL_LAW,
    ROTOR_AXIAL_ASPECT_GRID,
    STATOR_SPEED_COEFFICIENT_GRID,
)
from .requirements import project_checks, rotor_fit, rotor_heights_mm
from .thermo.cycle import channel_station_balances, cycle_at_flow, fixed_channel
from .thermo.gas import Bad, balances, nozzle, radial_stage, require_match, upstream
from .thermo.losses import cascade_loss_review


# Для каждой пробы из непрерывности определяются четыре высоты, ещё два
# уравнения замыкают мощность и площадь среза сопла.
def solve_direct_heights(baseline, alpha1, kappa1, kappa2, phi):
    cfg = replace(baseline["cfg"], phi=phi)
    n, Dk, _, alpha2_seed, _, _, q = baseline["geometry"]
    up = upstream(cfg)
    back_pressure = cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / back_pressure) ** q
    nozzle_area = CHANNEL_NODES[-1][-1]
    tip = CHANNEL_NODES[0][3]

    def evaluate(x):
        G, alpha2, l1, l2, l3, l4 = x
        geometry = (n, Dk, alpha1, alpha2, kappa1, kappa2, q)
        diameters = ((2 * tip - l1, 2 * tip - l2), (2 * tip - l3, 2 * tip - l4))
        state = cycle_at_flow(geometry, up, back_pressure, p21, G, cfg, axial_exit=True, diameters=diameters)
        a, b = state["stages"]
        noz = nozzle(b, G, Dk, cfg, area=None)
        residual = [
            (actual - target) / 0.02
            for actual, target in zip((a["l_c"], a["l_l"], b["l_c"], b["l_l"]), x[2:], strict=True)
        ]
        residual += [state["power_W"] / cfg.target_W - 1, noz["A"] / nozzle_area - 1]
        return residual, state, noz

    x0 = [0.805, alpha2_seed, 0.018, 0.019, 0.020, 0.021]
    fit = least_squares(
        lambda x: evaluate(x)[0],
        x0,
        bounds=([0.4, 5, 0.006, 0.006, 0.006, 0.006], [1.2, 32, 0.045, 0.045, 0.045, 0.045]),
        xtol=1e-12,
        gtol=1e-11,
        max_nfev=70,
    )
    residual, state, noz = evaluate(fit.x)
    if not fit.success or np.max(np.abs(residual)) > 1e-9:
        raise Bad("Расход, мощность и геометрия не замкнулись.")
    state["cfg"] = replace(cfg, psi=tuple(stage["psi"] for stage in state["stages"]))
    state["cfg"].validate()
    return dict(state, nozzle=noz, exit_area_given=nozzle_area)


def build_short_channel(settings: SearchSettings, state, rotor_aspects, opening_deg):
    a, b = state["stages"]
    heights = (a["l_c"], a["l_l"], b["l_c"], b["l_l"])
    stator_aspects = settings.stator_axial_aspects
    widths = np.array(heights) / [stator_aspects[0], rotor_aspects[0], stator_aspects[1], rotor_aspects[1]]
    return channel_at_widths(state, widths, opening_deg)


def channel_at_widths(state, widths, opening_deg):
    """Меридиональное сечение по четырём осевым ширинам в метрах."""
    initial = pd.DataFrame(CHANNEL_NODES, columns=["station", "x", "rhub", "rtip", "A"]).set_index("station")
    casing = state["geometry"][1] / 2
    a, b = state["stages"]
    heights = (a["l_c"], a["l_l"], b["l_c"], b["l_l"])
    x0 = initial.x.to_numpy()
    steps = np.diff(x0)
    steps[[0, 2, 5, 7]] = widths

    # Зазор РК1–СА2 равен среднему зазоров СА–РК двух ступеней.
    gap_turbine = (steps[1] + steps[6]) / 2
    # Сечение 2+ сохраняет относительное положение внутри перехода.
    post_fraction = steps[3] / (steps[3] + steps[4])
    steps[3:5] = (gap_turbine * post_fraction, gap_turbine * (1 - post_fraction))
    x = np.r_[x0[0], x0[0] + np.cumsum(steps)]
    h1, h2, h3, h4 = heights
    stator1_in = h1 - widths[0] * math.tan(math.radians(opening_deg))
    post_a, post_b = (casing - math.sqrt(casing**2 - s["A_post"] / math.pi) for s in (a, b))
    stator2_in = post_a + (h3 - post_a) * (x[5] - x[4]) / (x[6] - x[4])
    nozzle_height = state["nozzle"]["geometry"]["l"]
    height = np.array((stator1_in, h1, h1, h2, post_a, stator2_in, h3, h3, h4, post_b, nozzle_height))
    if np.any(height <= 0) or np.any(np.diff(height[:-1]) < -1e-10) or height[-1] >= height[-2]:
        raise Bad("Канал сужается в турбине или не сужается в сопле.")
    nodes = list(
        zip(
            initial.index,
            x,
            casing - height,
            np.full_like(x, casing),
            math.pi * height * (2 * casing - height),
            strict=True,
        )
    )
    channel = fixed_channel(nodes)
    require_match("Максимальный угол раскрытия", -channel["contour"].wall_angle_deg.min(), opening_deg, 1e-8)
    require_match("Средний осевой зазор РК1–СА2", channel["gaps"].delta_ax.iloc[1], gap_turbine, 1e-12)
    return channel


def resized_profile_inputs(channel, radials):
    """Исходные размеры и предварительные числа для построения контуров."""
    # Исходные относительные осевые координаты сохраняются при изменении ширины каждого венца.
    reference = fixed_channel()["blade_rows"].set_index("name")
    template, counts = {}, {}
    for row in channel["blade_rows"].itertuples():
        old = reference.loc[row.name]
        factor = row.bax / old.bax
        sections = BLADE_SECTIONS[row.name]
        template[row.name] = [
            {**s, "bax": s["bax"] * factor, "xp": [row.x_le + (xp - old.x_le) * factor for xp in s["xp"]]}
            for s in sections
        ]
        mid = template[row.name][2]
        c2y = (mid["bax"] * (1 - mid["leading_ratio"]) - mid["edge"] / 2) / math.tan(
            math.radians(mid["params"][0])
        )
        chord = math.hypot(mid["bax"], c2y)
        rad = radials[row.stage - 1]["sections"].iloc[2]
        radius = rad.in_r if row.kind == "СА" else rad.out_r
        ideal = 2 * math.pi * radius / (0.78 * chord)
        choices = sorted(range(max(3, round(ideal) - 8), round(ideal) + 9), key=lambda z: abs(z - ideal))
        eligible = [z for z in choices if all(math.gcd(z, other) == 1 for other in counts.values())]
        if not eligible:
            raise Bad(f"{row.name}: в диапазоне поиска нет взаимно простого числа лопаток.")
        counts[row.name] = eligible[0]
    return template, counts


def search_short_rows(settings: SearchSettings, baseline):
    trials, successful = [], []
    axes = (ALPHA1_GRID_DEG, KAPPA1_GRID, KAPPA2_GRID, STATOR_SPEED_COEFFICIENT_GRID)
    for alpha1, kappa1, kappa2, phi in product(*axes):
        gas = {"α1 СА1, °": alpha1, "κ1": kappa1, "κ2": kappa2, "φ СА1": phi[0], "φ СА2": phi[1]}
        try:
            state = solve_direct_heights(baseline, alpha1, kappa1, kappa2, phi)
            a, b = state["stages"]
            heights = rotor_heights_mm(state["stages"]).ravel()
            gas.update(
                dict(
                    zip(
                        ("РК1 вход, мм", "РК1 выход, мм", "РК2 вход, мм", "РК2 выход, мм"),
                        heights,
                        strict=True,
                    )
                )
            )
            if not rotor_fit(heights) or np.any(heights[[0, 2]] < settings.min_rotor_inlet_mm):
                raise Bad("Высоты меньше минимума или убывают.")
            if a["A_post"] >= b["A1"]:
                raise Bad("Сужение межступенчатого перехода.")
            if not balances(state).passed.all():
                raise Bad("Баланс установки не выполнен.")
            radials = [
                radial_stage(stage, state["geometry"], state["cfg"], RADIAL_LAW, points=101)
                for stage in state["stages"]
            ]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            trials.append(dict(gas, Результат=str(error)))
            continue

        for aspects in ROTOR_AXIAL_ASPECT_GRID:
            row = dict(gas, **{"l/bₐ РК1": aspects[0], "l/bₐ РК2": aspects[1]})
            trials.append(row)
            try:
                channel = build_short_channel(settings, state, aspects, settings.max_opening_deg)
                channel_station_balances(state, channel["stations"])
                if not project_checks(state, channel, radials).passed.all():
                    raise Bad("Не выполнены условия по высотам или закону α₁ = const.")
                templates, counts = resized_profile_inputs(channel, radials)
                profiles, checks, taper = fixed_profiles(
                    state, radials, channel, templates=templates, counts=counts
                )
                _, losses = cascade_loss_review(state, radials, channel, profiles)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                row["Результат"] = str(error)
                continue
            mismatch = float(losses["Невязка коэффициента"].abs().max())
            throat = float(checks["Ошибка угла горла, °"].abs().max())
            row.update(
                {
                    "Макс. невязка коэффициента": mismatch,
                    "Макс. ошибка угла горла, °": throat,
                    "Результат": "прошёл газодинамику и проверку проходимости",
                }
            )
            rotor_widths = channel["blade_rows"].loc[lambda f: f.kind == "РК", "bax"].sum()
            successful.append(
                (
                    (rotor_widths, mismatch, throat),
                    row,
                    state,
                    channel,
                    radials,
                    profiles,
                    checks,
                    taper,
                    counts,
                )
            )
    if not successful:
        rejected = pd.DataFrame(trials)["Результат"].value_counts().to_string()
        raise Bad("В диапазонах перебора нет варианта с проходимыми профилями.\n" + rejected)
    _, chosen, state, channel, radials, profiles, checks, taper, counts = min(
        successful, key=lambda item: item[0]
    )
    chosen["Результат"] = "выбран"
    return state, channel, radials, profiles, checks, taper, counts, pd.DataFrame(trials)


def book_optimal_pitch(profile):
    """Оптимальный относительный шаг по Михальцеву и Молякову, ч. 1, с. 82."""
    inlet = profile["beta_in_flow"]
    outlet = profile["beta_out_actual_flow"]
    thickness = profile["relative_max_thickness"]
    if not (inlet > 0 and outlet > 0 and inlet + outlet < 180 and 0 <= thickness < 1):
        raise Bad("Углы потока или толщина вне области формулы оптимального шага.")
    coefficient = {"СА": 0.45, "РК": 0.60}[profile["kind"]]
    turning = 180 / (180 - inlet - outlet) * math.sin(math.radians(inlet)) / math.sin(math.radians(outlet))
    return coefficient * turning ** (1 / 3) * (1 - thickness)


def optimal_pitch_report(profiles):
    records = []
    for (row, section), p in profiles.items():
        optimum = book_optimal_pitch(p)
        pitch = optimum * p["chord"]
        records.append(
            {
                "Венец": row,
                "Сечение": section,
                "r, мм": p["radius"] * 1000,
                "Угол потока на входе, °": p["beta_in_flow"],
                "Угол потока на выходе, °": p["beta_out_actual_flow"],
                "b, мм": p["chord"] * 1000,
                "cmax/b": p["relative_max_thickness"],
                "Оптимальное t/b": optimum,
                "Оптимальный шаг, мм": pitch * 1000,
                "Расчётное Z": 2 * math.pi * p["radius"] / pitch,
                "Выбранное Z": p["Z"],
                "Фактическое t/b": p["pitch"] / p["chord"],
            }
        )
    return pd.DataFrame(records)


def blade_count_pairs_report(counts):
    from itertools import combinations

    return pd.DataFrame(
        [
            {
                "Венец 1": a,
                "Венец 2": b,
                "Z₁": counts[a],
                "Z₂": counts[b],
                "НОД": math.gcd(counts[a], counts[b]),
            }
            for a, b in combinations(counts, 2)
        ]
    )


def select_book_blade_counts(profiles):
    """Совместный выбор Z рабочих колёс при заданном шаге сопловых аппаратов."""
    rows = tuple(dict.fromkeys(row for row, _ in profiles))
    candidates = {}
    for row in rows:
        middle = profiles[row, 2]
        optimum = book_optimal_pitch(middle) * middle["chord"]
        ideal = 2 * math.pi * middle["radius"] / optimum
        if middle["kind"] == "СА":
            counts = (middle["Z"],)
        else:
            # При шаге меньше диаметра вписанной окружности соседние профили перекрываются.
            upper = min(
                math.floor(2 * math.pi * p["radius"] / p["maximum_thickness_m"])
                for (name, _), p in profiles.items()
                if name == row
            )
            counts = range(3, upper + 1)
        candidates[row] = sorted(((z / ideal - 1) ** 2, z) for z in counts)

    @lru_cache(maxsize=None)
    def rebuild_row(row, count):
        rebuilt = {}
        for (name, section), p in profiles.items():
            if name != row:
                continue
            if count == p["Z"]:
                rebuilt[name, section] = p
                continue
            spec = dict(
                kind=p["kind"],
                beta_in=p["beta_in_flow"],
                beta_out=p["beta_out_flow"],
                deviation=p["deviation"],
                bax=p["bax"],
                edge=p["te"],
                leading_ratio=p["rLE"] / p["bax"],
                l_in=p["height_in"],
                l_out=p["height_out"],
            )
            pitch = 2 * math.pi * p["radius"] / count
            try:
                geometry = section_profile(spec, p["parameters"], pitch)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                return None
            rebuilt[name, section] = {**p, **geometry, "Z": count}
        return rebuilt

    best = None
    best_error = math.inf

    def search(chosen, error):
        nonlocal best, best_error
        if len(chosen) == len(rows):
            best, best_error = chosen, error
            return
        row = rows[len(chosen)]
        for cost, count in candidates[row]:
            total = error + cost
            if total >= best_error:
                break
            if all(math.gcd(count, other) == 1 for other in chosen) and rebuild_row(row, count) is not None:
                search((*chosen, count), total)

    search((), 0.0)
    if best is None:
        raise Bad("Не найдено попарно взаимно простых чисел лопаток с проходимыми решётками.")
    counts = dict(zip(rows, best, strict=True))
    selected = {key: p for row, count in counts.items() for key, p in rebuild_row(row, count).items()}
    quality, taper = profile_quality_reports(selected)
    return selected, quality, taper, counts


def measure_vinogradov_section(candidate, original, *, walls=analytic_walls):

    spec = candidate.spec
    tolerance = spec.axial_width_m / 160**2
    suction, pressure = walls(candidate, tolerance)
    if any((np.diff(side[:, 0]) < -1e-12).any() for side in (suction, pressure)):
        raise ValueError("Поверхность выходит за осевые границы построения")
    polygon = np.vstack((suction, pressure[-2::-1]))
    profile = {
        k: original[k]
        for k in (
            "kind",
            "radius",
            "Z",
            "height_in",
            "height_out",
            "beta_in_flow",
            "beta_out_actual_flow",
            "mass_fraction",
        )
    }
    profile.update(
        suction=suction,
        pressure=pressure,
        polygon=polygon,
        bax=spec.axial_width_m,
        te=2 * spec.trailing_radius_m,
        pitch=spec.pitch_m,
        chord=candidate.blade.metadata["chord_m"],
        beta_out_flow=original["beta_out_actual_flow"],
        gamma_back_deg=candidate.back_angle,
        throat_vinogradov_m=candidate.blade.metadata["throat_m"],
        throat_book_contacts=candidate.contacts,
        discretization_error_m=tolerance,
    )
    profile.update(channel_geometry(profile, spec.pitch_m, original["height_in"], original["height_out"]))
    if profile["minimum_clearance_m"] + 2 * tolerance < profile["throat_m"]:
        raise ValueError("Перед выходным горлом есть более узкое сечение")
    if not profile["geometry_valid"]:
        raise ValueError("Контур или межлопаточный проход не прошёл проверку геометрии")
    np.testing.assert_allclose(profile["throat_angle_deg"], candidate.angle, atol=1e-9, rtol=0.0)
    # Точная площадь из интегралов по кривым. Для моментов и выгрузки сгущаем сетку.
    profile["area"] = candidate.area
    dense_su, dense_pr = walls(candidate, tolerance / 256)
    profile["polygon"] = np.vstack((dense_su, dense_pr[-2::-1]))
    np.testing.assert_allclose(
        ukr_section_properties(profile["polygon"])["F"], candidate.area, atol=0.0, rtol=2e-6
    )
    center, radius = _book_max_inscribed_circle(polygon, tolerance)
    profile["maximum_thickness_m"] = 2 * radius
    profile["relative_max_thickness"] = 2 * radius / profile["chord"]
    profile["Re_times_mu"] = original["Re_times_mu"] * profile["chord"] / original["chord"]
    x_te = original["x_te_m"]
    x_le = x_te - spec.axial_width_m
    profile.update(
        vinogradov_section=candidate,
        rLE=spec.leading_radius_m,
        rTE=spec.trailing_radius_m,
        beta_in_metal=spec.inlet_metal_deg,
        beta_out_metal=spec.outlet_metal_deg,
        stagger_deg=spec.stagger_deg,
        inlet_wedge_deg=candidate.wedge,
        trailing_wedge_deg=spec.trailing_wedge_deg,
        thickness_circle_center=center,
        x_te_m=x_te,
        x_le_m=x_le,
        row_axial_width_m=original["row_axial_width_m"],
        axial_offset_m=original["axial_offset_m"] + x_le - original["x_le_m"],
    )
    return profile


def solve_angle_pair(settings: SearchSettings, alpha1, alpha2):
    """Мощность определяет расход, четыре уравнения неразрывности определяют высоты."""
    cfg = replace(
        settings.cfg, phi=settings.phi, rho_stage1=settings.reaction[0], rho_stage2=settings.reaction[1]
    )
    n, diameter = GEOMETRY[:2]
    k1, k2 = settings.axial_velocity_ratios
    q = settings.pressure_split
    geometry = (n, diameter, alpha1, alpha2, k1, k2, q)
    up = upstream(cfg)
    back = cfg.pa * cfg.pback_ratio
    p21 = up["p_g"] / (up["p_g"] / back) ** q

    def evaluate(x):
        air = x[0]
        heights = x[1:]
        mean_diameters = diameter - heights.reshape(2, 2)
        state = cycle_at_flow(geometry, up, back, p21, air, cfg, axial_exit=True, diameters=mean_diameters)
        a, b = state["stages"]
        from_continuity = np.array([a["l_c"], a["l_l"], b["l_c"], b["l_l"]])
        return np.r_[state["power_W"] / cfg.target_W - 1, (from_continuity - heights) / 0.02], state

    fit = least_squares(
        lambda x: evaluate(x)[0],
        [0.9, 0.0185, 0.020, 0.023, 0.025],
        bounds=([0.35, 0.006, 0.006, 0.006, 0.006], [2.0, 0.06, 0.06, 0.06, 0.06]),
        xtol=1e-12,
        gtol=1e-12,
    )
    residuals, state = evaluate(fit.x)
    if not fit.success or np.max(np.abs(residuals)) > 1e-9:
        raise Bad("Мощность или неразрывность в кольцевых сечениях не замкнулась.")
    state["cfg"] = replace(cfg, psi=tuple(s["psi"] for s in state["stages"]))
    state["cfg"].validate()
    state["nozzle"] = nozzle(state["stages"][-1], state["G"], diameter, state["cfg"], area=None)
    state["exit_area_given"] = None  # Площадь среза вычисляется из расхода и противодавления.
    return state


def search_angle_pairs(settings: SearchSettings):
    """Проверяет конструктивные ограничения для двух заданных углов потока."""
    records, accepted = [], []
    for alpha1, alpha2 in product(settings.sa1_angles, settings.sa2_angles):
        row = {"α₁ СА1, °": alpha1, "α₁ СА2, °": alpha2}
        records.append(row)
        try:
            state = solve_angle_pair(settings, alpha1, alpha2)
            heights = rotor_heights_mm(state["stages"]).ravel()
            row.update(dict(zip(("РК1 вход, мм", "РК1 выход, мм", "РК2 вход, мм", "РК2 выход, мм"), heights)))
            row.update(
                {
                    "Мощность, кВт": state["power_W"] / 1000,
                    "G воздуха, кг/с": state["G"],
                    "Срез сопла, см²": state["nozzle"]["A"] * 1e4,
                }
            )
            if not rotor_fit(heights) or np.any(heights[[0, 2]] < settings.min_rotor_inlet_mm):
                raise Bad("Высоты пера меньше минимума или не возрастают.")
            channel = build_short_channel(settings, state, settings.rotor_aspects, settings.max_opening_deg)
            channel_station_balances(state, channel["stations"])
            if not balances(state).passed.all():
                raise Bad("Превышен допуск баланса.")
            radial = [
                radial_stage(s, state["geometry"], state["cfg"], RADIAL_LAW, points=101)
                for s in state["stages"]
            ]
            if any(not (0 < r["psi_required_min"] <= r["psi_required_max"] <= 1) for r in radial):
                raise Bad("Радиальный треугольник требует недопустимого коэффициента скорости.")
            if not project_checks(state, channel, radial).passed.all():
                raise Bad("Не выполнены условия по высотам или закону α₁ = const.")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            row["Результат"] = str(error)
            continue
        length = channel["blade_rows"].bax.sum()
        row.update({"Сумма осевых ширин, мм": length * 1000, "Результат": "проходит"})
        # Внутри интервала СА1 предпочтительна середина. Для СА2 выбираем компактную проточную часть.
        accepted.append(((abs(alpha1 - np.mean(settings.sa1_angles)), length), row, state, channel, radial))
    if not accepted:
        raise Bad("Нет проходимой пары углов.\n" + pd.DataFrame(records).to_string(index=False))
    _, chosen, state, channel, radial = min(accepted, key=lambda entry: entry[0])
    chosen["Результат"] = "выбран"
    return state, channel, radial, pd.DataFrame(records)


def vinogradov_inputs(state, radials, channel, design, counts):
    """Параметры потока и положение каждого сечения в новой проточной части."""
    blades = channel["blade_rows"].set_index("name")
    for stage, radial in zip(state["stages"], radials, strict=True):
        if "blade_sections" not in radial:
            radial["blade_sections"] = rotor_sections(radial, stage["delta"])
    result = {}
    for name, streamlines in cascade_inputs(state, radials, channel).items():
        row = blades.loc[name]
        gap = state["stages"][row.stage - 1]["delta"] if row.kind == "РК" else 0.0
        for flow in streamlines:
            j = flow["section"]
            width = design.loc[(name, j), "bₐ, мм"] * 0.001
            x_le = row.x_te - width
            rho_v = flow["p"] * flow["velocity"] / (state["cfg"].R * flow["T"])
            result[name, j] = dict(
                kind=flow["kind"],
                radius=flow["radius"],
                Z=counts[name],
                pitch=2 * np.pi * flow["radius"] / counts[name],
                mass_fraction=j / 4,
                height_in=row.l_in - gap,
                height_out=row.l_out - gap,
                beta_in_flow=flow["beta_in"],
                beta_out_actual_flow=flow["beta_out"],
                x_le_m=x_le,
                x_te_m=row.x_te,
                row_axial_width_m=row.bax,
                axial_offset_m=x_le - row.x_le,
                chord=width,
                Re_times_mu=rho_v * width,
            )
    return result


def stack_rotors(profiles):
    """Сдвигает профили РК по центрам площадей на месте и возвращает ведомость сдвигов."""
    stacking_rows = []
    for name in ("РК1", "РК2"):
        anchor = None
        for j in range(5):
            p = profiles[name, j]
            x, y = ukr_section_properties(p["polygon"])["centroid"]
            xc = p["x_le_m"] + x
            if anchor is None:
                anchor = xc
            dx = anchor - xc
            p["unstacked_x_le_m"] = p["x_le_m"]
            p["x_le_m"] += dx
            p["x_te_m"] += dx
            p["axial_offset_m"] += dx
            p["tangential_shift_m"] = -y
            stacking_rows.append(
                dict(
                    row=name,
                    section=j,
                    r_mm=1000 * p["radius"],
                    dx_mm=1000 * dx,
                    dy_mm=-1000 * y,
                    x_center_mm=anchor * 1000,
                    x_le_mm=1000 * p["x_le_m"],
                    x_te_mm=1000 * p["x_te_m"],
                )
            )
    stacking = pd.DataFrame(stacking_rows)
    return stacking
