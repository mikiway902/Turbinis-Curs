"""Сравнить установку РК при одном режиме. Запуск из General Calc как python -m docs.project.check_stagger."""

from dataclasses import replace
from itertools import combinations
from math import gcd

import numpy as np
import pandas as pd

from modules.book import PROFILE_INPUT, ROWS, cycle
from modules.dxf.profiles import edge_chord, profile_metal_edges
from modules.efficiency import metrics

from .check_alpha import TRIAL, solve
from .check_angles import EXPORT, check_case, neck, write_table

# Для РК2 требуется как минимум 2,3 / tan(12°) = 10,82 мм осевой ширины у втулки.
HEIGHTS = (17.25, 19.35, 19.90, 22.20)
EXITS = (84.08, 85.26)


def rotors(z1, z2, chord1, chord2, width2, incidence2):
    return {
        **ROWS,
        "РК1": replace(TRIAL["РК1"], count=z1, chord_mm=chord1, width_mm=(10, 8.4), incidence_deg=(10, 6)),
        "РК2": replace(TRIAL["РК2"], count=z2, chord_mm=chord2, width_mm=width2, incidence_deg=incidence2),
    }


def thirty():
    """Цель γ = 30° на торце. Осевая ширина равна половине расчётной хорды."""
    return {
        **ROWS,
        "РК1": replace(
            TRIAL["РК1"],
            count=49,
            chord_mm=(17.2, 16.3),
            width_mm=(10, 9.3, 8.85, 8.5, 8.15),
            incidence_deg=(10, 5),
        ),
        "РК2": replace(
            TRIAL["РК2"],
            count=47,
            chord_mm=(17.6, 17),
            width_mm=(11, 10.3, 9.5, 9, 8.5),
            incidence_deg=(6, 6, 5, 0, -6),
            inlet_wedge_deg=(10, 20, 42, 43, 41),
            outlet_wedge_deg=(4, 2, 2, 2, 2),
        ),
    }


def variants():
    return {
        "39 / 37": rotors(39, 37, (21.6, 20.5), (22.4, 21.6), (12.5, 10.2, 8.6), (2, 0, -4)),
        "43 / 41": rotors(43, 41, (19.6, 18.6), (20.2, 19.5), (11.5, 9.9, 8.55), (4, 1, -8)),
        "47 / 43": rotors(47, 43, (17.9, 17), (19.3, 18.6), (11.5, 9.9, 8.55), (4, 1, -6)),
        "49 / 47": thirty(),
    }


def compare():
    base = cycle()
    t = solve(base, HEIGHTS, EXITS)
    if metrics(t)["eta_tt_pct"] < metrics(base)["eta_tt_pct"]:
        raise ValueError("КПД снизился")
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    if not design.index.is_unique:
        raise ValueError("Повторяются ключи сечений")
    summary, sections, tips = [], [], {}
    for label, rows in {"BOOK90": ROWS, **variants()}.items():
        state = base if label == "BOOK90" else t
        if not all(gcd(r.count, s.count) == 1 for r, s in combinations(rows.values(), 2)):
            raise ValueError("Проверить числа лопаток")
        stages, report, profiles, mech = check_case(label, state, design, rows=rows)
        if not report["Затылочный угол, °"].between(5, 15).all():
            raise ValueError(f"{label}. Затылочные углы вне диапазона")
        if not (report["ζ кромки"] < report["ζ по коэффициенту скорости"]).all():
            raise ValueError(f"{label}. Кромочные потери превышают принятые суммарные")
        if report["Местное расширение"].max() > 1 + 1e-7:
            raise ValueError(f"{label}. Местное расширение канала")
        for i, stage in enumerate(stages):
            name = f"РК{i + 1}"
            group = report[report["Венец"] == name].sort_values("Сечение")
            np.testing.assert_allclose(
                group["F, мм²"], ROWS[name].root_mm2 * np.linspace(1, 0.5, 5), atol=1e-7, rtol=0
            )
            disk = mech["disks"].iloc[i]
            p = profiles[name, 4]
            tips[label, name] = p
            summary.append(
                {
                    **stage,
                    "Число лопаток РК": p["Z"],
                    "b на торце, мм": 1000 * p["chord"],
                    "bа на торце, мм": 1000 * p["bax"],
                    "γ на торце по концам средней линии, °": edge_chord(profile_metal_edges(p)[0])[1],
                    "Сужение тела профиля на торце, мм": neck(p["vinogradov_section"]),
                    "Макс. толщина торца, мм": 1000 * p["maximum_thickness_m"],
                    "Сила всех перьев, кН": disk.N_blade_N * disk.Z / 1000,
                    "Напряжение обода по Мору, МПа": disk.rim_MPa,
                    "Мин. запас по текучести": disk.min_K_yield,
                    "Макс. ζ кромки РК": group["ζ кромки"].max(),
                    "Уменьшение хорды от 75% к торцу на чертеже, мм": -np.diff(group["b на чертеже, мм"])[-1],
                }
            )
        for row in report.to_dict("records"):
            p = profiles[row["Венец"], row["Сечение"]]
            sections.append(
                {
                    "Вариант": label,
                    **row,
                    "Установка по концам средней линии, °": edge_chord(profile_metal_edges(p)[0])[1],
                    "Положение максимума толщины, % bа": 100 * p["thickness_circle_center"][0] / p["bax"],
                }
            )
        print(label, "проверено", flush=True)
    write_table(summary, "Подбор установки.csv")
    write_table(sections, "Сечения при изменении установки.csv")
    return tips


def diagram(tips):
    import matplotlib.pyplot as plt

    navy, blue, grey = "#153551", "#006e75", "#526881"
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.8))
    fig.subplots_adjust(left=0.14, right=0.99, top=0.855, bottom=0.036, hspace=0.22, wspace=0.04)
    fig.text(
        0.038,
        0.947,
        "Как меняется торец при увеличении угла установки",
        color=navy,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.038,
        0.906,
        "Все сечения в одном масштабе. Ось вала направлена вниз, окружное направление вправо.",
        color=grey,
        fontsize=11.5,
    )
    for i, (label, tag) in enumerate(
        [("BOOK90", "Исходный"), ("43 / 41", "Вариант 1"), ("49 / 47", "Вариант 2")]
    ):
        for j, name in enumerate(("РК1", "РК2")):
            ax = axes[i, j]
            p = tips[label, name]
            _, _, _, le, te, *_ = profile_metal_edges(p)
            gamma = p["stagger_deg"]
            color = blue if i else grey
            ax.axis("off")
            ax.set(xlim=(-4.8, 21), ylim=(-10.7, 2.4), aspect="equal")
            if j == 0:
                ax.text(-10.2, -3.3, tag, color=navy, weight="bold", fontsize=12)
                ax.text(-10.2, -5.1, ("39 / 37" if i == 0 else label) + " лоп.", color=grey, fontsize=11)
            ax.text(
                -4.4,
                1.52,
                f"{name}     γ = {gamma:.2f}°".replace(".", ","),
                fontsize=14,
                color=color,
                weight="bold",
            )
            ax.text(
                20.3,
                1.52,
                ("Макс. толщина %.2f мм" % (1000 * p["maximum_thickness_m"])).replace(".", ","),
                ha="right",
                color=grey,
                fontsize=10.6,
            )
            ax.plot([0, 20], [0, 0], lw=1, color="#aab9c5")
            ax.plot([0, 0], [0, -9], lw=1, color="#aab9c5")
            contour = -(1000 * p["polygon"] - le)[:, ::-1]
            ax.fill(*contour.T, facecolor="#c8e7e6" if i else "#dce6ee", edgecolor=navy, lw=1.35)
            ax.plot(*np.array([[0, 0], -(te - le)[::-1]]).T, "o-", color=color, lw=1.7, ms=4)
            angle = np.linspace(0, np.radians(gamma), 60)
            ax.plot(6 * np.cos(angle), -6 * np.sin(angle), color=color, lw=1.5)
            ax.text(
                -4.4,
                -10.25,
                (
                    "Хорда {:.2f} мм     Ширина {:.2f} мм     Сужение {:.3f} мм".format(
                        p["chord"] * 1000, p["bax"] * 1000, neck(p["vinogradov_section"])
                    )
                ).replace(".", ","),
                color=grey,
                fontsize=10.2,
            )
    folder = EXPORT / "PNG/BOOK90-ANGLES"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "Увеличение установки.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    diagram(compare())
