"""Решётки, контроль качества, густоты, площадей и контрольная сумма геометрии."""

import math

import numpy as np
import pandas as pd

from ..config import ROTOR_AREA_RATIO
from ..thermo.gas import Bad, require_match
from .profiles import (
    RELATIVE_PITCH_TYPICAL,
    _book_max_inscribed_circle,
    _profile_geometry_criteria,
    cascade_inputs,
    channel_geometry,
    independent_profile_shape,
    ukr_section_properties,
)
from ..reference import BLADE_COUNTS, BLADE_SECTIONS, STAGE_RINGS


def section_profile(spec, parameters, pitch, *, search=False):
    """Построение исходного профиля и ограниченный перебор при нарушении геометрии горла."""

    def build(candidate, angles):
        profile = independent_profile_shape(
            candidate,
            candidate["bax"],
            pitch,
            angles,
            161,
            edge=candidate["edge"],
            nose_radius_ratio=candidate["leading_ratio"],
        )
        profile.update(channel_geometry(profile, pitch, candidate["l_in"], candidate["l_out"]))
        if not profile["geometry_valid"] or profile["intersections"] or profile["self_intersection"]:
            raise Bad("Нарушена геометрия прохода между профилями.")
        return profile

    try:
        return build(spec, parameters)
    except (ValueError, np.linalg.LinAlgError) as error:
        if not search:
            raise
        original_error = error

    # Перебираем угол установки, выходной клин и отставание около исходных значений.
    from itertools import product

    trials = product((0.0, -3.0, 3.0, -6.0, 6.0, -9.0, 9.0), (0.0, -1.0, 1.0), (0.0, -1.0, 1.0, -2.0, 2.0))
    possible = []
    for stagger, wedge, deviation in trials:
        adjusted = list(parameters)
        adjusted[0] += stagger
        adjusted[3] += wedge
        if adjusted[3] <= 0:
            continue
        candidate = {**spec, "deviation": spec["deviation"] + deviation}
        try:
            coarse = independent_profile_shape(
                candidate,
                spec["bax"],
                pitch,
                adjusted,
                edge=spec["edge"],
                nose_radius_ratio=spec["leading_ratio"],
            )
            midpoint_x = coarse["throat_book_contacts"][:, 0].mean()
            throat_height = spec["l_in"] + (spec["l_out"] - spec["l_in"]) * midpoint_x / spec["bax"]
            angle = (
                math.degrees(math.asin(coarse["throat_vinogradov_m"] / pitch)) * throat_height / spec["l_out"]
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        score = abs(angle - spec["beta_out"]) + 0.1 * (abs(stagger) + abs(wedge) + abs(deviation))
        possible.append((score, candidate, adjusted))

    for _, candidate, adjusted in sorted(possible, key=lambda trial: trial[0]):
        try:
            return build(candidate, adjusted)
        except (ValueError, np.linalg.LinAlgError):
            continue
    raise Bad("Перебор углов профиля не устранил ошибку: " + str(original_error))


def fixed_profiles(result, radials, channel, *, templates=None, counts=None):
    redesigned = templates is not None
    templates = BLADE_SECTIONS if templates is None else templates
    counts = BLADE_COUNTS if counts is None else counts
    specs = cascade_inputs(result, radials, channel)
    rows = channel["blade_rows"].set_index("name")
    profiles = {}
    for name, sections in templates.items():
        count = counts[name]
        blade = rows.loc[name]
        for j, (fixed, live) in enumerate(zip(sections, specs[name], strict=True)):
            keys = ("radius", "l_in", "l_out")
            if result["stages"][0]["axial_exit"]:
                updated = ("radius", "beta_in", "beta_out")
                if redesigned:
                    updated += ("l_in", "l_out")
                fixed = {**fixed, **{key: live[key] for key in updated}}
            require_match(
                f"{name}/{j}, радиус и высоты", [live[k] for k in keys], [fixed[k] for k in keys], 2e-8
            )
            pitch = 2 * np.pi * fixed["radius"] / count
            parameters = fixed["params"]
            if redesigned:
                parameters = list(parameters)
                parameters[2] = min(parameters[2], fixed["beta_in"] + parameters[1] - 0.1)
            try:
                p = section_profile({**fixed, "kind": blade.kind}, parameters, pitch, search=redesigned)
            except (ValueError, np.linalg.LinAlgError) as error:
                raise Bad(f"{name}, сечение {j}: {error}") from error
            center, r = _book_max_inscribed_circle(
                p["polygon"], max(1e-4 * p["bax"], p["discretization_error_m"])
            )
            x_le, x_te = fixed["xp"]
            p.update(
                radius=fixed["radius"],
                Z=count,
                axial_offset_m=x_le - blade.x_le,
                x_le_m=x_le,
                x_te_m=x_te,
                row_axial_width_m=blade.bax,
                mass_fraction=j / 4,
                Re_times_mu=live["p"] / (result["cfg"].R * live["T"]) * live["velocity"] * p["chord"],
                height_in=fixed["l_in"],
                height_out=fixed["l_out"],
                beta_in_flow=live["beta_in"],
                beta_out_actual_flow=live["beta_out"],
                area=ukr_section_properties(p["polygon"])["F"],
                maximum_thickness_m=2 * r,
                relative_max_thickness=2 * r / p["chord"],
                thickness_circle_center=center,
            )
            profiles[name, j] = p
    quality, taper = profile_quality_reports(profiles)
    return profiles, quality, taper


def profile_quality_reports(profiles, *, taper_targets=None):
    if taper_targets is None:
        taper_targets = {}
    quality = []
    for (name, j), p in profiles.items():
        checks = _profile_geometry_criteria(p, p, j)
        checks["затылочный угол 5…15°"] = 5 <= p["gamma_back_deg"] <= 15
        live_angle_error = p["throat_angle_deg"] - p["beta_out_actual_flow"]
        checks["угол горла"] = abs(live_angle_error) <= 2.0
        problems = [key for key, ok in checks.items() if not ok]
        p.update(violations=problems, accepted=not problems)
        quality.append(
            {
                "Венец": name,
                "Сечение": j,
                "r, мм": p["radius"] * 1000,
                "Z": p["Z"],
                "bа, мм": p["bax"] * 1000,
                "b, мм": p["chord"] * 1000,
                "t/b": p["pitch"] / p["chord"],
                "Диаметр входной кромки, мм": 2000 * p["rLE"],
                "Диаметр выходной кромки, мм": 2000 * p["rTE"],
                "Горло, мм": p["throat_m"] * 1000,
                "Минимальный просвет, мм": p["minimum_clearance_m"] * 1000,
                "Ошибка угла горла, °": live_angle_error,
                "Местное расширение": p["max_reduced_expansion"],
                "F, мм²": p["area"] * 1e6,
                "Замечания": ", ".join(problems),
            }
        )
    return pd.DataFrame(quality), rotor_taper_report(profiles, taper_targets)


def rotor_taper_report(profiles, taper_targets=None):
    """Проверка площадей и кромок по заданию, независимо от критериев подбора."""
    if taper_targets is None:
        taper_targets = {}
    taper = []
    for name in ("РК1", "РК2"):
        areas = np.array([profiles[name, j]["area"] for j in range(5)])
        ratio = areas[0] / areas[-1]
        target = taper_targets.get(name, ROTOR_AREA_RATIO)
        taper.append(
            {
                "Венец": name,
                "Aкор/Aпериф": ratio,
                "Цель": target,
                "Втулка, мм²": areas[0] * 1e6,
                "Периферия, мм²": areas[-1] * 1e6,
                "Площади убывают": np.all(np.diff(areas) < 0),
                "Входные кромки убывают": np.all(np.diff([profiles[name, j]["rLE"] for j in range(5)]) < 0),
                "Выходные кромки убывают": np.all(np.diff([profiles[name, j]["rTE"] for j in range(5)]) < 0),
                "Цель достигнута": np.isclose(ratio, target, rtol=1e-9, atol=0.0),
            }
        )
    return pd.DataFrame(taper)


def geometry_id(channel, profiles, stages=None):
    """Контрольная сумма размеров канала и координат контуров с точностью 0,1 мкм."""
    from hashlib import sha256

    digest = sha256()

    def record(values):
        digest.update(np.rint(np.asarray(values) * 1e7).astype("<i8").tobytes())

    record([stage["delta"] for stage in (STAGE_RINGS if stages is None else stages)])
    record(channel["stations"][["x", "rhub", "rtip"]])
    record(channel["contour"][["x", "rhub", "rtip"]])
    for (name, j), p in sorted(profiles.items()):
        digest.update(f"{name}/{j}/{p['Z']}\n".encode())
        record([p["x_le_m"], p["x_te_m"], p["radius"], p["pitch"]])
        if "tangential_shift_m" in p:
            record([p["tangential_shift_m"]])
        record(p["polygon"])
    return digest.hexdigest()


def cascade_solidity_report(profiles):
    """Густота на диаметрах корня, геометрической середины и периферии."""
    sections, counts = [], []
    labels = ("Втулка", "Геометрическая середина", "Периферия")
    lo, hi = RELATIVE_PITCH_TYPICAL
    for name in BLADE_COUNTS:
        row = [profiles[name, j] for j in range(5)]
        z = row[0]["Z"]
        diameter = 2e3 * np.array([p["radius"] for p in row])
        chord = 1e3 * np.array([p["chord"] for p in row])
        sample_diameter = np.array([diameter[0], (diameter[0] + diameter[-1]) / 2, diameter[-1]])
        sample_chord = np.interp(sample_diameter, diameter, chord)
        sample_pitch = np.pi * sample_diameter / z
        for label, d, b, t in zip(labels, sample_diameter, sample_chord, sample_pitch, strict=True):
            sections.append(
                {
                    "Венец": name,
                    "Сечение": label,
                    "Z": z,
                    "D, мм": d,
                    "b, мм": b,
                    "t, мм": t,
                    "b/t": b / t,
                    "t/b": t / b,
                }
            )
        circumference_to_chord = np.pi * diameter / chord
        lower_count = math.ceil(circumference_to_chord.max() / hi)
        upper_count = math.floor(circumference_to_chord.min() / lo)
        counts.append(
            {
                "Венец": name,
                "Z": z,
                "Z мин": lower_count,
                "Z макс": upper_count,
                "min t/b": circumference_to_chord.min() / z,
                "max t/b": circumference_to_chord.max() / z,
                "t/b периферии при Z−1": circumference_to_chord[-1] / (z - 1),
                "В типичном диапазоне": lower_count <= z <= upper_count,
            }
        )
    return pd.DataFrame(sections), pd.DataFrame(counts)
