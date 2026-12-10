"""Профили СА и РК второй ступени из листа «Мой_АЛЬФА_Урядов.xmcd».

Запуск: python mathcad_blade_profiles.py [--output-dir ПАПКА]
Требуются NumPy и Matplotlib. Длины в расчёте заданы в метрах, углы в
градусах. В CSV и на рисунке размеры даны в миллиметрах.

Параметры взяты из разделов VI–VII. Контуры построены в Python по касательным
и толщине 0,20 b. Для РК применён минимум выходной кромки 0,5 мм из примечания.
Расчётное горло t sin(α/β) и приближённый зазор между соседними построенными
профилями приведены в отдельных столбцах таблицы.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SPAN_NAMES = ("Втулка", "Среднее", "Периферия")
SPAN = np.array([-1.0, 0.0, 1.0])
D_MEAN = 0.16048008509116762
RPM = 42_000
THICKNESS_OVER_CHORD = 0.20
# Лист задаёт толщину, а положение точки на параболе корытца выбираем здесь.
THICKNESS_STATION = 0.40


@dataclass(frozen=True)
class Section:
    row: str
    span: str
    blade_count: int
    diameter_m: float
    pitch_m: float
    chord_m: float
    axial_chord_m: float
    flow_in_deg: float
    flow_out_deg: float
    metal_in_deg: float
    metal_out_deg: float
    stagger_deg: float
    design_throat_m: float
    leading_thickness_m: float
    trailing_thickness_calculated_m: float
    trailing_thickness_m: float
    leading_wedge_deg: float
    trailing_wedge_deg: float
    leading_pressure_share: float


def stage1_exit_angles(u_mean: float) -> np.ndarray:
    """Углы α₂ первой ступени для входа в СА2 (регионы 130568–130634)."""
    # В VI разделе используется высота на входе СА для диаметра перед РК.
    diameter_in = D_MEAN + SPAN * 0.013249306109072679
    diameter_out = D_MEAN + SPAN * 0.020493062982900569
    c1a_mean, c1u_mean = 117.2359348875911, 470.2076523724001
    c2a_mean, c2u_mean = 109.19696486304348, 18.209011510984
    alpha1 = np.arctan2(c1a_mean, c1u_mean)
    phi, psi, reaction_mean = 0.9725, 0.9466, 0.36
    scale = (D_MEAN / diameter_in) ** ((phi * np.cos(alpha1)) ** 2)
    u_in = u_mean * diameter_in / D_MEAN
    u_out = u_mean * diameter_out / D_MEAN
    w1 = np.hypot(c1a_mean * scale, c1u_mean * scale - u_in)
    reaction = 1 - (1 - reaction_mean) * scale**2
    heat_drop = 193991.16842550883
    temperature_ratio = 1199.5411886746783 / 1193.7793841433015
    w2 = psi * np.sqrt(w1**2 + 2 * reaction * temperature_ratio * heat_drop)
    work = u_mean * (c1u_mean + c2u_mean)
    c2u = (work - c1u_mean * scale * u_in) / u_out
    c2a = np.sqrt(w2**2 - (u_out - c2u) ** 2)
    # В среднем сечении лист берёт C₂a из поступенчатого расчёта.
    c2a[1] = c2a_mean
    return np.rad2deg(np.arctan2(c2a, c2u))


def calculate_sections() -> list[Section]:
    """Перенос расчёта параметров из разделов VI–VII."""
    diameter = D_MEAN + SPAN * 0.021484639343091222  # D_вт_2, D_ср, D_п_2
    scale = D_MEAN / diameter
    u_mean = np.pi * D_MEAN * RPM / 60
    u = u_mean / scale
    c1a, c1u = 135.98348410139073, 444.78193504363037 * scale
    c2a, c2u = 132.15666803635969, 17.911658263204686 * scale
    alpha0 = stage1_exit_angles(u_mean)
    alpha1 = np.rad2deg(np.arcsin(c1a / np.hypot(c1a, c1u)))
    # Mathcad сохраняет острую ветвь asin и знак W₁u в треугольнике скоростей.
    beta1 = np.rad2deg(np.arcsin(c1a / np.hypot(c1a, c1u - u)))
    beta2 = np.rad2deg(np.arcsin(c2a / np.hypot(c2a, c2u + u)))

    def row_sections(
        row, count, mean_axial_chord, flow_in, flow_out, metal_in, metal_out,
        leading_factors, leading_wedges, trailing_wedge, leading_pressure_share,
    ):
        turning = flow_in - flow_out
        stagger = 70 - 0.127 * turning - 0.0041 * turning**2
        stagger_sin = np.sin(np.deg2rad(stagger))
        pitch = np.pi * diameter / count
        chord_mean = mean_axial_chord / stagger_sin[1]
        outlet_sin = np.sin(np.deg2rad(flow_out))
        throat = pitch * outlet_sin
        if row == "СА2":
            chord = chord_mean * pitch / pitch[1]  # t/b = const
            trailing_raw = 0.055 * throat
            trailing = trailing_raw
        else:
            chord = np.full(3, chord_mean)  # b = const
            # Регионы 123518–123535 используют средний шаг для расчёта s_вых
            # и среднее горло в формуле для втулочной кромки.
            trailing_raw = pitch[1] * outlet_sin[[1, 1, 2]] * [0.10, 0.07, 0.04]
            trailing = np.maximum(trailing_raw, 0.0005)  # примечание 105524
        axial_chord = chord * stagger_sin
        leading = mean_axial_chord * np.asarray(leading_factors)
        return [
            Section(
                row, span, count, diameter[i], pitch[i], chord[i], axial_chord[i],
                flow_in[i], flow_out[i], metal_in[i], metal_out[i], stagger[i],
                throat[i], leading[i], trailing_raw[i], trailing[i],
                leading_wedges[i], trailing_wedge, leading_pressure_share,
            )
            for i, span in enumerate(SPAN_NAMES)
        ]

    stator = row_sections(
        "СА2", 28, 0.01555, alpha0, alpha1, np.full(3, 90.0),
        alpha1 - [0.58, 0.70, 0.80], [0.04, 0.035, 0.03], [40, 35, 27], 3, 1 / 3,
    )
    rotor = row_sections(
        "РК2", 35, 0.01588, beta1, beta2, beta1 + [2.5, 2, 1.5], beta2 - 1,
        [0.07, 0.05, 0.03], [42, 35, 25], 4, 1 / 4,
    )
    return stator + rotor


def unit_vector(angle_rad: np.ndarray) -> np.ndarray:
    return np.column_stack((np.cos(angle_rad), np.sin(angle_rad)))


def quadratic_controls(start, end, tangent_in, tangent_out):
    """Парабола Безье через пересечение касательных, как в основном расчёте."""
    lengths = np.linalg.solve(np.column_stack((tangent_in, tangent_out)), end - start)
    if np.any(lengths <= 0):
        raise ValueError("Касательные не образуют допустимую параболу")
    return np.array([start, start + lengths[0] * tangent_in, end])


def bezier(control: np.ndarray, parameter: np.ndarray) -> np.ndarray:
    t = np.asarray(parameter)[..., None]
    return (1 - t) ** 2 * control[0] + 2 * (1 - t) * t * control[1] + t**2 * control[2]


def build_profile(section: Section) -> dict[str, np.ndarray]:
    """Спинка из двух парабол, корытце из одной, кромки из дуг окружностей."""
    r_le = section.leading_thickness_m / 2
    r_te = section.trailing_thickness_m / 2
    width = section.axial_chord_m
    c_le = np.array([r_le, 0.0])
    c_te = np.array([width - r_te, -(width - r_le - r_te) / np.tan(np.deg2rad(section.stagger_deg))])

    inlet = 90 - section.metal_in_deg
    outlet = section.metal_out_deg - 90
    wedge_in_pressure = section.leading_pressure_share * section.leading_wedge_deg
    wedge_out_pressure = section.trailing_wedge_deg / 3
    angles = np.deg2rad([
        inlet + section.leading_wedge_deg - wedge_in_pressure,
        inlet - wedge_in_pressure,
        outlet - section.trailing_wedge_deg + wedge_out_pressure,
        outlet + wedge_out_pressure,
    ])
    tangents = unit_vector(angles)
    normals = tangents[:, ::-1] * [-1, 1]
    start_s, start_p = c_le + r_le * normals[0], c_le - r_le * normals[1]
    end_s, end_p = c_te + r_te * normals[2], c_te - r_te * normals[3]

    pressure = quadratic_controls(start_p, end_p, tangents[1], tangents[3])
    t = THICKNESS_STATION
    contact = bezier(pressure, t)
    direction = (1 - t) * (pressure[1] - start_p) + t * (end_p - pressure[1])
    direction /= np.linalg.norm(direction)
    normal = direction[::-1] * [-1, 1]
    junction = contact + THICKNESS_OVER_CHORD * section.chord_m * normal
    suction_in = quadratic_controls(start_s, junction, tangents[0], direction)
    suction_out = quadratic_controls(junction, end_s, direction, tangents[2])

    parameter = np.linspace(0, 1, 181)

    def arc(center, radius, begin, end):
        return center + radius * unit_vector(np.linspace(begin, end, 65))

    suction_side = np.concatenate((
        arc(c_le, r_le, np.pi, angles[0] + np.pi / 2)[:-1],
        bezier(suction_in, parameter)[:-1], bezier(suction_out, parameter),
        arc(c_te, r_te, angles[2] + np.pi / 2, 0)[1:],
    ))
    pressure_side = np.concatenate((
        arc(c_le, r_le, np.pi, angles[1] + 3 * np.pi / 2)[:-1],
        bezier(pressure, parameter), arc(c_te, r_te, angles[3] - np.pi / 2, 0)[1:],
    ))
    # Обе стороны имеют общие крайние точки и идут от входа к выходу.
    suction_side[[0, -1]] = pressure_side[[0, -1]] = [[0, 0], [width, c_te[1]]]
    if min(np.diff(suction_side[:, 0]).min(), np.diff(pressure_side[:, 0]).min()) <= 0:
        raise ValueError(f"{section.row}, {section.span}: нарушен порядок точек по оси")
    x = np.linspace(0, width, 2049)[1:-1]
    thickness = np.interp(x, *suction_side.T) - np.interp(x, *pressure_side.T)
    if thickness.min() <= 0 or thickness.max() >= section.pitch_m:
        raise ValueError(f"{section.row}, {section.span}: пересечение сторон или соседних профилей")
    return {"Спинка": suction_side, "Корытце": pressure_side}


def write_results(sections, profiles, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sections.csv").open("w", encoding="utf-8-sig", newline="") as file:
        columns = list(Section.__dataclass_fields__)
        writer = csv.writer(file)
        header = [name.removesuffix("_m") + "_mm" if name.endswith("_m") else name for name in columns]
        writer.writerow([*header, "sampled_profile_throat_mm"])
        for section, profile in zip(sections, profiles, strict=True):
            suction, pressure = profile["Спинка"], profile["Корытце"]
            neighbor = pressure + [0.0, section.pitch_m]
            offsets = suction[:, None, :] - neighbor[None, :, :]
            sampled_throat_mm = 1000 * np.sqrt(np.min(np.sum(offsets**2, axis=-1)))
            values = [
                1000 * getattr(section, name) if name.endswith("_m") else getattr(section, name)
                for name in columns
            ]
            writer.writerow([*values, sampled_throat_mm])
    with (output_dir / "coordinates.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "span", "side", "point", "x_mm", "y_mm"])
        for section, profile in zip(sections, profiles, strict=True):
            for side, points in profile.items():
                writer.writerows(
                    (section.row, section.span, side, i, f"{x:.8f}", f"{y:.8f}")
                    for i, (x, y) in enumerate(1000 * points)
                )


def draw_profiles(sections, profiles, destination):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, section, profile in zip(axes.flat, sections, profiles, strict=True):
        for (side, points), color in zip(profile.items(), ("#225b8a", "#a54625"), strict=True):
            ax.plot(*((1000 * points).T), color=color, label=side)
        ax.set_title(f"{section.row} · {section.span}")
        ax.set(xlabel="Осевая координата, мм", ylabel="Окружная координата, мм")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="best")
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "export" / "old" / "mathcad_uryadov")
    args = parser.parse_args()
    sections = calculate_sections()
    profiles = [build_profile(section) for section in sections]
    write_results(sections, profiles, args.output_dir)
    draw_profiles(sections, profiles, args.output_dir / "profiles.png")


if __name__ == "__main__":
    main()
