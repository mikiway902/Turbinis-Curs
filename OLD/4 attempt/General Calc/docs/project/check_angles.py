"""Из General Calc выполнить python -m docs.project.check_angles. Чертежи только читаются."""

from pathlib import Path

import ezdxf
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from modules.book import (
    PROFILE_INPUT,
    build_profiles,
    cycle,
    profile_report,
    stagger_estimate,
    strength,
)
from modules.dxf.profiles import edge_chord, profile_metal_edges
from modules.efficiency import metrics
from modules.geometry.cascade import rotor_taper_report
from modules.geometry.vinogradov import fit_section
from modules.selection import measure_vinogradov_section
from modules.thermo.cycle import solve_fixed_rings
from modules.thermo.gas import balances
from modules.thermo.losses import drawing_schedule

EXPORT = Path(__file__).resolve().parents[2] / "export"
HEIGHTS = (18.0, 19.85, 20.7, 22.0)
VARIANTS = [
    ("BOOK90", None, HEIGHTS),
    ("Только углы", (83.1, 83.6), HEIGHTS),
    ("До 90° по радиусу, старые профилировочные параметры", (83.22, 84.93), HEIGHTS),
    ("Углы и высота СА2", (83.1, 84.75), (18.0, 19.85, 20.4, 22.0)),
    ("Углы и высоты", (83.1, 84.8), (18.0, 19.75, 20.3, 21.95)),
    ("Выше осевая скорость", (83.0, 85.0), (18.0, 19.0, 20.7, 21.0)),
    ("90° в одномерном расчёте", (90.0, 90.0), HEIGHTS),
]


def outlet_checks(stage, radial):
    """Ч. 1, с. 38. Независимая проверка по модулям C₂ и W₂, включая c₂u < 0."""
    out = radial["outlet"]
    errors = []
    for ca, cu, c, w, u, alpha, beta in (
        (stage[k] for k in ("c2a", "c2u", "c2", "w2", "u2", "a2", "beta2")),
        (out.ca, out.cu, out.c, out.w, out.u, out.alpha, out.beta),
    ):
        np.testing.assert_allclose(w * np.cos(np.radians(beta)) - u, cu, atol=1e-8, rtol=0)
        errors.extend(
            [
                np.max(abs(np.degrees(np.arccos(cu / c)) - alpha)),
                np.max(abs(np.degrees(np.arcsin(ca / w)) - beta)),
            ]
        )
    np.testing.assert_allclose(errors, 0, atol=1e-8)
    return max(errors)


def neck(section):
    """Внутренний минимум расстояния от спинки до дуг корытца, без скруглений кромок."""
    blade = section.blade
    pts = blade.suction.segments[0].sample(1501)
    distances = []
    for arc in blade.pressure.segments:
        v = pts - arc.center
        angle = np.arctan2(v[:, 1], v[:, 0])
        lo, hi = sorted([arc.start_angle, arc.end_angle])
        inside = (angle - lo) % (2 * np.pi) <= hi - lo
        ends = np.minimum(*(np.linalg.norm(pts - arc.evaluate(i), axis=1) for i in [0, 1]))
        distances.append(np.where(inside, abs(np.linalg.norm(v, axis=1) - arc.radius), ends))
    d = np.min(distances, axis=0) * 1000
    return min(d[1:-1][(d[1:-1] < d[:-2]) & (d[1:-1] < d[2:])], default=np.nan)


def tip_widths(profiles):
    """Только торцевые сечения. Треугольники, расчётная хорда, площадь, клинья и радиусы сохраняются."""
    for name in ("РК1", "РК2"):
        tip = profiles[name, 4]
        target = stagger_estimate(tip["beta_in_flow"], tip["beta_out_actual_flow"])
        width_at_target = tip["chord"] * np.sin(np.radians(target))
        prev_chord = edge_chord(profile_metal_edges(profiles[name, 3])[0])[0]
        start = int(np.floor(tip["bax"] * 10000 + 1e-8)) + 1
        for width in [tip["bax"], *np.arange(start, 121) / 10000, width_at_target]:
            angle = np.degrees(np.arcsin(width / tip["chord"]))
            spec = {**tip, "bax": width}
            entry = {
                "Венец": name,
                "Ширина, мм": width * 1000,
                "Установка по центрам, °": angle,
                "Установка по с. 82, °": target,
                "Хорда на чертеже при 75 %, мм": prev_chord,
            }
            try:
                candidate = fit_section(spec, tip["area"], angle, tip["inlet_wedge_deg"], True)
                trial = measure_vinogradov_section(candidate, spec)
            except ValueError as exc:
                yield {**entry, "Результат подбора": str(exc)}
                continue
            chord, gamma = edge_chord(profile_metal_edges(trial)[0])
            yield {
                **entry,
                "Результат подбора": "Сечение построено",
                "Установка на чертеже, °": gamma,
                "Хорда торца на чертеже, мм": chord,
                "Хорда убывает к торцу": chord < prev_chord,
                "Местное сужение тела РК, мм": neck(candidate),
                "Макс. толщина, мм": trial["maximum_thickness_m"] * 1000,
                "Затылочный угол, °": trial["gamma_back_deg"],
                "Местное расширение": trial["max_reduced_expansion"],
                "Невязка площади, мм²": (trial["area"] - tip["area"]) * 1e6,
                "Невязка горла, °": trial["throat_angle_deg"] - tip["beta_out_actual_flow"],
            }


def compare():
    base = cycle()
    rpm, diameter, *_, q = base["geometry"]
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    if not design.index.is_unique:
        raise ValueError("Повторяются ключи сечений")
    for label, angles, heights in VARIANTS:
        t = (
            base
            if angles is None
            else solve_fixed_rings(
                base["cfg"],
                diameter_m=diameter,
                rpm=rpm,
                q=q,
                heights_m=np.array(heights) / 1000,
                exits=angles,
            )
        )
        results, _, _, _ = check_case(label, t, design, scan_widths=angles is None)
        yield from results


def check_case(label, t, design, *, rows=None, scan_widths=False):
    """Проверить все сечения и вернуть показатели обеих ступеней."""
    rd, channel, profiles = build_profiles(t, design, rows=rows)
    if scan_widths:
        write_table(list(tip_widths(profiles)), "Ширина торца.csv")
    report = profile_report(profiles, t["cfg"])
    roots = report["Венец"].str.startswith("РК") & report["Сечение"].eq(0)
    pitch = report["Фактическое t/b"]
    gap = drawing_schedule(channel, profiles)["Мин. осевой зазор по профилям, мм"].min()
    if not (balances(t).passed.all() and gap > 0 and all(p["geometry_valid"] for p in profiles.values())):
        raise ValueError(f"{label}. Проверить балансы, зазоры и каналы")
    np.testing.assert_allclose(rotor_taper_report(profiles)["Aкор/Aпериф"], 2, atol=1e-7, rtol=0)
    rotor = report[report["Венец"].str.startswith("РК")]
    throat = rotor["Ошибка угла горла, °"].abs().max()
    np.testing.assert_allclose(throat, 0, atol=1e-7)
    mech = strength(t, rd, profiles)
    results = []
    for i, (s, r) in enumerate(zip(t["stages"], rd, strict=True)):
        out = r["outlet"]
        tip = r["blade_sections"].iloc[-1]
        section = rotor.loc[(rotor["Венец"] == f"РК{i + 1}") & (rotor["Сечение"] == 4)].iloc[0]
        results.append(
            {
                "Вариант": label,
                "Ступень": i + 1,
                "Высота СА, мм": 1000 * s["l_c"],
                "Высота РК, мм": 1000 * s["l_l"],
                "α₁, °": s["a1"],
                "α₂, °": s["a2"],
                "β₂, °": s["beta2"],
                "c₂a, м/с": s["c2a"],
                "c₂u, м/с": s["c2u"],
                "u₂, м/с": s["u2"],
                "α₂ торец, °": np.interp(tip.out_r, out.r, out.alpha),
                "β₂ торец, °": tip.out_beta,
                "Установка по центрам на торце, °": section["Установка, °"],
                "Ориентир с. 82 на торце, °": section["Установка по с. 82, °"],
                "Макс. α₂ в кольце, °": out.alpha.max(),
                "Мин. c₂u в кольце, м/с": out.cu.min(),
                "Невязка углов, °": outlet_checks(s, r),
                "Мощность, кВт": t["power_W"] / 1000,
                "Полный КПД турбины, %": metrics(t)["eta_tt_pct"],
                "Мин. зазор по профилям, мм": gap,
                "Мин. t/b вне корней РК": pitch[~roots].min(),
                "Макс. t/b вне корней РК": pitch[~roots].max(),
                "Мин. t/b корней РК": pitch[roots].min(),
                "Макс. t/b корней РК": pitch[roots].max(),
                "Макс. невязка горла РК, °": throat,
                "Макс. местное расширение": report["Местное расширение"].max(),
                "Мин. затылочный угол, °": report["Затылочный угол, °"].min(),
                "Макс. затылочный угол, °": report["Затылочный угол, °"].max(),
                "K пера по графику": mech["blades"].iloc[i].K_total,
                "K обода по Ларсону — Миллеру": mech["disks"].iloc[i].rim_K_LM,
            }
        )
    return results, report, profiles, mech


def write_table(rows, name):
    path = EXPORT / "CSV/BOOK90-ANGLES" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, encoding="utf-8-sig", index=False, float_format="%.11g")


def spline_points(spline, parameters):
    """Вычисление рационального сплайна DXF в однородных координатах."""
    w = np.asarray(spline.weights)
    poles = np.column_stack((spline.control_points[:, :2] * w[:, None], w))
    v = BSpline(spline.knots, poles, spline.dxf.degree)(parameters)
    return v[:, :2] / v[:, 2:]


def circle(points):
    offset = points[1:] - points[0]
    center = np.linalg.solve(2 * offset, (offset**2).sum(axis=1))
    return points[0] + center, np.linalg.norm(center)


def inclination(line):
    # X вдоль вала, Y по фронту решётки в файлах 1:1.
    return np.degrees(np.arctan2(line[0], abs(line[1])))


def read_section(path, row):
    entities = {e.dxf.layer: e for e in ezdxf.readfile(path).modelspace()}
    suction = entities["SUCTION"]
    knots = np.unique(suction.knots)
    # Первая и последняя дуги спинки. Радиусы не берём из расчётной таблицы.
    u = np.r_[np.linspace(*knots[:2], 3), np.linspace(*knots[-2:], 3)]
    points = spline_points(suction, u)
    le, r1 = circle(points[:3])
    te, r2 = circle(points[3:])
    cam = entities["CAMBER"].control_points[:, :2]
    np.testing.assert_allclose(points[[0, -1]], cam[[0, -1]], atol=1e-8, rtol=0)
    d1, d2 = cam[1] - cam[0], cam[-1] - cam[-2]
    metal = np.degrees(np.arctan2([d1[0], d2[0]], [d1[1], -d2[1]]))
    width = te[0] - le[0] + r1 + r2
    gamma = inclination(te - le)
    drawing = cam[-1] - cam[0]
    observed = [width, gamma, np.linalg.norm(drawing), *metal]
    expected = row[
        [
            "bа, мм",
            "Установка, °",
            "b на чертеже, мм",
            "Угол входа по металлу, °",
            "Угол выхода по металлу, °",
        ]
    ]
    np.testing.assert_allclose(observed, expected.to_numpy(dtype=float), atol=1e-8, rtol=0)
    np.testing.assert_allclose(width / np.sin(np.radians(gamma)), row["b, мм"], atol=1e-8, rtol=0)
    data = {
        "Венец": row["Венец"],
        "Сечение": row["Сечение"],
        "Ширина DXF, мм": width,
        "Хорда расчётная, мм": row["b, мм"],
        "Хорда на чертеже, мм": np.linalg.norm(drawing),
        "γ по центрам, °": gamma,
        "γ на чертеже, °": inclination(drawing),
        "По центрам от оси вала, °": 90 - gamma,
        "На чертеже от оси вала, °": 90 - inclination(drawing),
        "Невязка γ по центрам, °": gamma - row["Установка, °"],
        "Вход по металлу, °": metal[0],
        "Выход по металлу, °": metal[1],
    }
    if row["Венец"].startswith("РК"):
        # С. 79–80. Продлим касательные к средней линии до плоскостей входа и выхода.
        e = le - r1 * d1 / d1[0]
        a = te + r2 * d2 / d2[0]
        factor = np.linalg.solve(np.column_stack((d1, -d2)), a - e)[0]
        beta1 = row["Угол потока на входе, °"]
        beta2 = row["Угол потока на выходе, °"]
        delta = beta1 - beta2
        estimate = 70 - delta * (0.127 + 0.0041 * delta)
        np.testing.assert_allclose(estimate, row["Установка по с. 82, °"], atol=1e-8, rtol=0)
        data.update(
            {
                "β₁ поток, °": beta1,
                "β₂ поток, °": beta2,
                "γ по продолжению касательных, °": inclination(a - e),
                "Доля ширины до точки M": factor * d1[0] / width,
                "γ при M на середине, °": inclination([2, d1[1] / d1[0] + d2[1] / d2[0]]),
                "Ориентир с. 82, °": estimate,
                "Ширина по ориентиру, мм": row["b, мм"] * np.sin(np.radians(estimate)),
                "t/b при сохранении ширины и шага": row["Фактическое t/b"]
                * row["b, мм"]
                * np.sin(np.radians(estimate))
                / width,
            }
        )
    return data, (entities, le, te)


def measure():
    report = pd.read_csv(EXPORT / "CSV/BOOK90/profiles.csv")
    rows = []
    tips = {}
    for _, row in report.iterrows():
        name, j = row["Венец"], row["Сечение"]
        folder = EXPORT / "DXF/1TO1/BOOK90" / name
        (path,) = folder.glob(f"{name} — {j} *.dxf")
        data, geometry = read_section(path, row)
        rows.append(data)
        if name.startswith("РК") and j == 4:
            tips[name] = (data, *geometry)
    write_table(rows, "Установка.csv")
    return tips


def diagram(tips):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def degrees(angle):
        return f"{angle:.2f}°".replace(".", ",")

    navy, blue, orange, grey = "#142f46", "#006f88", "#bd4c13", "#536a7b"
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.5))
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.16, top=0.79, wspace=0.06)
    fig.text(0.045, 0.92, "Откуда отсчитывается угол установки γ", color=navy, fontsize=21, weight="bold")
    fig.text(
        0.045,
        0.858,
        "Периферия рабочих колёс  ·  Контуры из DXF 1:1  ·  Ось вала направлена вниз",
        color=grey,
        fontsize=12,
    )
    for ax, name in zip(axes, ("РК1", "РК2"), strict=True):
        data, entities, le, te = tips[name]
        gamma = data["γ по центрам, °"]
        estimate = data["Ориентир с. 82, °"]
        ax.set(xlim=(-4.4, 21), ylim=(-13.9, 3.4), aspect="equal")
        ax.axis("off")
        ax.text(-4, 2.45, name, weight="bold", color=navy, fontsize=16)
        ax.text(0, 2.45, "Угол на чертеже  " + degrees(data["γ на чертеже, °"]), fontsize=11, color=grey)
        for end in [(20, 0), (0, -12.9)]:
            ax.annotate("", end, (0, 0), arrowprops={"arrowstyle": "->", "color": grey, "lw": 1.2})
        ax.text(19.8, 0.48, "Окружное направление", ha="right", color=grey, fontsize=10)
        ax.text(-0.58, -12.8, "Ось вала", color=grey, rotation=90, fontsize=10)
        sides = []
        for layer in ("SUCTION", "PRESSURE"):
            side = entities[layer]
            curve = spline_points(side, np.linspace(side.knots[0], side.knots[-1], 1201))
            sides.append(-(curve - le)[:, ::-1])
        ax.fill(*np.vstack([sides[0], sides[1][::-1]]).T, color="#dbe6ef", ec=navy, lw=1.5)
        ax.plot(*np.array([[0, 0], -(te - le)[::-1]]).T, "o-", color=blue, markersize=4, lw=2, zorder=5)
        angle = np.radians(estimate)
        end = 12 * np.array([np.cos(angle), -np.sin(angle)])
        ax.plot([0, end[0]], [0, end[1]], color=orange, linestyle=(0, (4, 2)), lw=1.9)
        for arc, radius, color in [(estimate, 4.3, orange), (gamma, 8.6, blue)]:
            theta = np.linspace(0, np.radians(arc), 120)
            ax.plot(radius * np.cos(theta), -radius * np.sin(theta), color=color, lw=1.6)
        ax.text(9.2, -2.05, "γ = " + degrees(gamma), color=blue, fontsize=13, weight="bold")
        ax.text(*(end + [0.47, -0.16]), degrees(estimate), color=orange, fontsize=13, weight="bold")
        ax.text(
            20.3,
            -13.1,
            "От оси вала по центрам  " + degrees(90 - gamma),
            ha="right",
            color=grey,
            fontsize=10.5,
        )
    fig.legend(
        handles=[
            Line2D([], [], color=blue, marker="o", label="Линия центров кромок"),
            Line2D([], [], color=orange, ls="--", label="Ориентир по формуле на с. 82"),
            Line2D([], [], color=navy, label="Контур пера"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        ncol=3,
        frameon=False,
        labelcolor=navy,
        fontsize=11,
    )
    path = EXPORT / "PNG/BOOK90-ANGLES/Оси и углы.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    diagram(measure())
    write_table(list(compare()), "Варианты.csv")
