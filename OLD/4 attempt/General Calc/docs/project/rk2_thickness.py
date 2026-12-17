"""Положение наибольшей вписанной окружности РК2, от входной кромки по оси.

Запуск из General Calc через python -m docs.project.rk2_thickness [--cdw].
Сравнение при неизменном режиме ALPHA11. Исходная геометрия — ALPHA11-2ARC.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.ops import polylabel

from modules.book import (
    PROFILE_INPUT,
    build_profiles,
    cycle,
    profile_report,
    rotor_sections,
    strength,
)
from modules.dxf.construction import export_dxf
from modules.geometry.vinogradov import fit_section
from modules.kompas import blades
from modules.kompas.runtime import kompas_session, load_sdk
from modules.selection import (
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.gas import radial_stage

from .alpha11_stage2_cdw import Inputs, build_second, place_labels
from .check_alpha11 import COUNTS, EXPORT, channel, sections, solve, thickness

FOLDER = "RK2-XMAX"
# Ключ — целевое x/bа в процентах и Z. Результат численного подбора для пяти сечений.
# bа и b в мм, поправка входа и углы клиньев в градусах, r1 и r2 в мм.
# Координаты окружностей вычисляются заново по результату построения.
SHAPES = {
    (20, 31): [
        (14.0, 24.13892, 5.32345, 15.77426, 2.0, 0.89897, 0.36127),
        (12.90127, 24.01588, 3.21707, 27.68306, 1.97563, 0.8473, 0.34216),
        (11.01797, 22.5797, 2.94522, 48.34964, 2.08784, 0.8147, 0.32224),
        (9.45551, 21.641, 2.01553, 50.30479, 2.09245, 0.7878, 0.30428),
        (7.48141, 20.0368, -8.47707, 60.89438, 2.00002, 0.74469, 0.28153),
    ],
    (30, 31): [
        (13.74486, 20.01898, 6.0, 10.0, 2.6616, 1.10888, 0.3831),
        (11.60694, 18.41325, 2.49495, 21.71216, 3.02325, 1.02622, 0.35937),
        (9.64951, 17.12423, 0.32206, 36.47433, 2.01732, 0.98384, 0.33003),
        (8.27468, 17.04554, -5.0564, 38.18594, 2.01016, 0.85, 0.31),
        (6.36184, 16.86548, -10.78887, 53.84929, 2.00755, 0.83141, 0.28007),
    ],
    (20, 33): [
        (14.0, 23.82554, 4.82916, 16.21735, 2.00818, 0.89034, 0.36206),
        (12.84234, 23.59604, 3.04643, 28.15422, 2.02197, 0.83665, 0.34211),
        (11.05399, 22.28053, 2.04049, 47.00526, 2.08999, 0.81469, 0.32288),
        (9.51327, 21.20589, -0.21659, 47.80198, 2.10851, 0.77026, 0.30335),
        (7.51995, 19.31415, -7.63643, 67.82335, 2.01225, 0.7364, 0.28151),
    ],
}


def fit_rotor(t, rd, ch, design, baseline, goal, count):
    """Сохраняем площадь каждого сечения и угол горла. Шаг следует из радиуса и Z."""
    inputs = vinogradov_inputs(t, rd, ch, design, {**COUNTS, "РК2": count})
    profiles = {key: p.copy() for key, p in baseline.items()}
    for j, (width, chord, incidence, wi, wo, r1, r2) in enumerate(SHAPES[goal, count]):
        key = "РК2", j
        prev = baseline[key]
        spec = inputs[key]
        spec.update(
            bax=width / 1000,
            beta_in_metal=spec["beta_in_flow"] + incidence,
            trailing_wedge_deg=wo,
            rLE=r1 / 1000,
            rTE=r2 / 1000,
            height_in=prev["height_in"],
            height_out=prev["height_out"],
        )
        sec = fit_section(spec, prev["area"], np.degrees(np.arcsin(width / chord)), wi, rotor=True)
        profiles[key] = measure_vinogradov_section(sec, spec)
    # Укладка правит оба колеса на месте. Возвращаем только новое РК2.
    stack_rotors(profiles)
    for j in range(5):
        profiles["РК1", j] = baseline["РК1", j]
    return profiles


def inspect_rotor(profiles, baseline, cfg, goal):
    rotor = {k: v for k, v in profiles.items() if k[0] == "РК2"}
    data = []
    for (_, j), p in rotor.items():
        prev = baseline["РК2", j]
        sec = p["vinogradov_section"]
        if len(sec.blade.pressure.segments) != 2 or not p["geometry_valid"]:
            raise ValueError(f"Недопустимый профиль РК2, сечение {j}")
        np.testing.assert_allclose(p["area"], prev["area"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(p["throat_angle_deg"], prev["beta_out_actual_flow"], atol=1e-8, rtol=0)
        # Повторный поиск по сгущённому контуру отдельным алгоритмом GEOS.
        poly = Polygon(p["polygon"])
        center = polylabel(poly, tolerance=p["bax"] * 1e-6)
        position = 100 * p["thickness_circle_center"][0] / p["bax"]
        check = 100 * center.x / p["bax"]
        if goal is not None:
            np.testing.assert_allclose([position, check], goal, rtol=0, atol=0.01)
        np.testing.assert_allclose(
            2 * center.distance(poly.boundary), p["maximum_thickness_m"], rtol=0, atol=1.5e-6
        )
        x, d = thickness(sec)
        x0, d0 = thickness(prev["vinogradov_section"])
        span = np.linspace(max(x[0], x0[0]), min(x[-1], x0[-1]), 20001)
        gap = np.interp(span, x, d) - np.interp(span, x0, d0)
        peak = d.argmax()
        if (
            gap.min() < -1e-8
            or p["maximum_thickness_m"] < prev["maximum_thickness_m"] - 1e-10
            or np.any(np.diff(d[: peak + 1]) < -1e-8)
            or np.any(np.diff(d[peak:]) > 1e-8)
        ):
            raise ValueError(f"Утонение или перетяжка РК2, сечение {j}")
        data.append(
            {
                "Сечение": j,
                "Доля расхода, %": 25 * j,
                "Цель, % bа": goal,
                "Центр, % bа": position,
                "Проверка центра, % bа": check,
                "Центр от входа по оси, мм": 1000 * p["thickness_circle_center"][0],
                "Отклонение площади, мм²": 1e6 * (p["area"] - prev["area"]),
                "Мин. изменение по спинке, мм": gap.min(),
                "Начало сравнения, % bа": span[0],
                "Конец сравнения, % bа": span[-1],
                "Затылочный угол от 5 до 15°": 5 <= sec.back_angle <= 15,
                "Радиус корытца 1, мм": 1000 * sec.blade.pressure.segments[0].radius,
                "Радиус корытца 2, мм": 1000 * sec.blade.pressure.segments[1].radius,
            }
        )
    table = (
        pd.DataFrame(data)
        .merge(profile_report(rotor, cfg), on="Сечение", validate="one_to_one")
        .sort_values("Сечение")
    )
    for field in ("b, мм", "b на чертеже, мм", "Входная кромка, мм", "Выходная кромка, мм"):
        if not (np.diff(table[field]) < 0).all():
            raise ValueError(f"РК2, нет сужения по высоте. Проверить {field}")
    return table


def calculate():
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    base = cycle()
    _, _, ref = build_profiles(base, design)
    t = solve(base)
    ch = channel(t)
    rd = [radial_stage(s, t["geometry"], t["cfg"], "alpha_const") for s in t["stages"]]
    for s, r in zip(t["stages"], rd, strict=True):
        r["blade_sections"] = rotor_sections(r, s["delta"])
    previous = sections(t, rd, ch, design, ref, thick=True)
    stage2, _ = build_second(t, rd, ch, design, ref, previous)
    baseline = {**previous, **stage2}
    cases = {"ALPHA11-2ARC": baseline}
    for goal, z in SHAPES:
        cases[f"RK2-X{goal}-Z{z}"] = fit_rotor(t, rd, ch, design, baseline, goal, z)
    return t, rd, cases


def file(kind, name):
    target = EXPORT / kind / FOLDER / name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def reports(t, rd, cases):
    tables = []
    mech = {"blades": [], "disks": []}
    for (name, profiles), goal in zip(cases.items(), [None, *(g for g, z in SHAPES)], strict=True):
        table = inspect_rotor(profiles, cases["ALPHA11-2ARC"], t["cfg"], goal)
        table.insert(0, "Вариант", name)
        tables.append(table)
        print(name, table["Центр, % bа"].round(4).tolist(), flush=True)
        results = strength(t, rd, profiles, verify=True)
        for key, rows in mech.items():
            row = results[key].query("rotor==2").copy()
            row.insert(0, "Вариант", name)
            rows.append(row)
    for title, items in [("Сечения", tables), ("Перо", mech["blades"]), ("Диск", mech["disks"])]:
        pd.concat(items, ignore_index=True).to_csv(
            file("CSV", title + ".csv"), index=False, encoding="utf-8-sig", float_format="%.12g"
        )


def export_section(section, target):
    """Контур и вписанная окружность в одной системе координат от носка."""
    geometry = section["vinogradov_section"]
    export_dxf(geometry, target)
    dxf = ezdxf.readfile(target)
    layer = dxf.layers.new("MAX_THICKNESS", dxfattribs={"color": 4})
    origin = geometry.blade.leading_edge.center - [geometry.spec.leading_radius_m, 0.0]
    dxf.modelspace().add_circle(
        1000 * (section["thickness_circle_center"] - origin),
        500 * section["maximum_thickness_m"],
        dxfattribs={"layer": layer.dxf.name},
    )
    dxf.saveas(target)


def drawings(t, rd, cases, cdw):
    for name, p in cases.items():
        if name == "ALPHA11-2ARC":
            continue
        for j in range(5):
            section = p["РК2", j]
            target = file("DXF/1TO1", f"{name}/{name}-{j * 25:03d}.dxf")
            export_section(section, target)
    if not cdw:
        return
    sdk, bin_dir = load_sdk()
    with kompas_session(sdk, bin_dir) as app:
        for name, p in cases.items():
            if name == "ALPHA11-2ARC":
                continue
            target = file("CDW", name + ".cdw")
            if app.GetDocuments().GetItemByFilePath(str(target)) is not None:
                raise RuntimeError(f"Чертёж уже открыт в КОМПАС. {target}")
            with TemporaryDirectory(dir=target.parent) as tmp:
                root = Path(tmp)
                Inputs(t, rd, p).write(root)
                source = blades.Source(root)
                initial = root / "initial.cdw"
                path = root / target.name
                blades.create(app, initial, source, sdk)
                initial.replace(path)
                place_labels(app, path, sdk)
                blades.verify(app, path, source, sdk)
                image = blades.preview(app, bin_dir, path)
                path.replace(target)
                if image:
                    image.replace(file("PNG", image.name))
                    path.with_suffix(".pdf").replace(file("PDF/Основной", name + ".pdf"))
                print("КОМПАС проверил", target, flush=True)


def plot(cases):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import NullLocator

    def fmt(x, n=2):
        return f"{x:.{n}f}".replace(".", ",")

    ink = "#152e43"
    fig = plt.figure(figsize=(16.6, 11.6), facecolor="white")
    fig.text(
        0.037, 0.942, "РК2    /    Положение максимальной толщины", fontsize=23, color=ink, weight="bold"
    )
    fig.text(
        0.037,
        0.906,
        "Отсчёт от входной кромки по оси потока сверху вниз. Масштаб сечений одинаковый. Под профилем указаны центр окружности и её диаметр.",
        fontsize=11,
        color="#3c5265",
    )
    cols = (0.249, 0.408, 0.567, 0.726, 0.885)
    for x, label in zip(
        cols, ("Втулка", "25% расхода", "50% расхода", "75% расхода", "Периферия"), strict=True
    ):
        fig.text(x, 0.85, label, fontsize=12, weight="bold", ha="center", color=ink)
    labels = ("Исходный", "Центр 20%", "Центр 30%", "Центр 20%")
    for row, (name, profiles) in enumerate(cases.items()):
        col = ("#526b80", "#2063a5", "#b05824", "#087666")[row]
        bottom = 0.665 - 0.191 * row
        fig.add_artist(
            plt.Line2D(
                [0.036, 0.965], [bottom + 0.17] * 2, transform=fig.transFigure, lw=0.8, color="#cbd6dd"
            )
        )
        fig.text(0.038, bottom + 0.109, labels[row], color=col, weight="bold", fontsize=15)
        fig.text(0.038, bottom + 0.08, f"Z = {profiles['РК2', 0]['Z']}", color=ink, fontsize=13)
        angle = profiles["РК2", 4]["gamma_back_deg"]
        fig.text(
            0.038,
            bottom + 0.036,
            "Затылочный угол\nна торце " + fmt(angle) + "°",
            color="#ac421d" if angle > 15 else ink,
            fontsize=10,
            linespacing=1.35,
        )
        for j, cx in enumerate(cols):
            p = profiles["РК2", j]
            x, y = 1000 * p["polygon"].T
            xc, yc = 1000 * p["thickness_circle_center"]
            width = 1000 * p["bax"]
            radius = 500 * p["maximum_thickness_m"]
            offset = (y.min() + y.max()) / 2
            ax = fig.add_axes(
                [cx - 0.076, bottom + 0.016, 0.152, 0.147], aspect="equal", xlim=(-13, 13), ylim=(-15.4, 1.3)
            )
            ax.set_axis_off()
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
            ax.fill(offset - y, -x, ec=ink, fc="#e8eef2", lw=1.25)
            ax.add_patch(Circle((offset - yc, -xc), radius, ec=col, fc=col + "27", lw=1.4))
            ax.plot([offset - yc], [-xc], marker="o", ms=3.0, color=col)
            for h in (0, -width):
                ax.plot([-12.9, 12.9], [h, h], lw=0.64, color="#97aebe", zorder=0)
            ax.plot([-12.8, offset - yc], [-xc, -xc], color=col, ls=(0, (3, 2)), lw=0.95)
            ax.plot([-12.5, -12.5], [-width, 0], lw=0.7, color="#97aebe")
            ax.plot([-12.5, -12.5], [-xc, 0], lw=2, color=col)
            fig.text(
                cx,
                bottom + 0.006,
                f"{fmt(100 * xc / width)}%     ·     Ø {fmt(radius * 2)} мм",
                ha="center",
                color=col,
                weight="bold",
                fontsize=10.4,
            )
    fig.add_artist(
        plt.Line2D([0.036, 0.965], [0.076] * 2, transform=fig.transFigure, lw=0.8, color="#cbd6dd")
    )
    fig.text(
        0.037,
        0.046,
        "Во всех вариантах площади у втулки, в среднем сечении и на торце составляют 47,66 / 35,75 / 23,83 мм². Корытце образовано двумя сопряжёнными дугами.",
        fontsize=10.5,
        color=ink,
    )
    fig.text(
        0.037,
        0.021,
        "При 31 лопатке оба пробных варианта превышают предельный затылочный угол 15°. Вариант с 33 лопатками требует отдельной проверки ресурса диска.",
        fontsize=10.5,
        color=ink,
    )
    fig.savefig(file("PNG", "Сравнение.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cdw", action="store_true", help="Дополнительно создать и проверить листы А1 в КОМПАС"
    )
    args = parser.parse_args()
    state, radials, variants = calculate()
    reports(state, radials, variants)
    plot(variants)
    drawings(state, radials, variants, args.cdw)
