"""Два варианта второй ступени А20 с положениями Dmax из c6b49b4.

Из General Calc запустить python -m docs.project.a20_xmax [--cdw]. Входные углы, шаг
и площади относятся к А20. Подобранные параметры двух дуг лежат в angles_c6.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from modules.dxf.profiles import (
    blade_sheet_coordinates,
    edge_chord,
    profile_metal_edges,
)
from modules.dxf.unit import unit_thickness_circle
from modules.geometry.vinogradov import fit_section
from modules.kompas import blades
from modules.kompas.runtime import kompas_session, load_sdk
from modules.selection import (
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.cycle import fixed_channel

from . import compare_c6b49b4 as c
from .alpha11_stage2_cdw import Inputs

FOLDER = "A20-XMAX"
CASES = ("А20-14", "А20-16")
# x центра от самой передней точки входной кромки, % bа. Общая нормаль
# построенных по параметрам c6b49b4 профилей, в том числе на 25 и 75 % расхода.
TARGET = {
    "СА2": (34.798581, 33.338826, 33.227674, 36.873829, 37.781148),
    "РК2": (40.803137, 35.038848, 34.177857, 33.952992, 35.302583),
}


class SheetInputs(Inputs):
    def add_pair(self, p, name, tag, key, hub):
        super().add_pair(p, name, tag, key, hub)
        # Как в c6b49b4, modules/dxf/unit.py, окружность на соседней
        # лопатке. Сдвиг на шаг меняет только окружную координату.
        center = p["thickness_circle_center"] * 1000
        radius = p["maximum_thickness_m"] * 500
        nose = profile_metal_edges(p)[0][0]
        dx, dy = blade_sheet_coordinates(center + [0, p["pitch"] * 1000] - nose, name)
        self.dimensions[-1].update(max_dx_mm=dx, max_dy_mm=dy, max_r_mm=radius)


def baseline():
    mode = pd.read_csv(c.INPUT / "modes.csv").set_index("case").loc["А20"]
    design = pd.read_csv(c.PROFILE_INPUT).set_index(["Венец", "Сечение"])
    t = c.axial(c.cycle(), mode)
    rd, ch = c.radial(t), c.channel(t)

    def inputs(path):
        return (
            pd.read_csv(path).set_index(["case", "row", "cut"]).sort_index().loc["А20"]
        )

    parts = inputs(c.OUT / "profiles.csv")
    areas = {key: {"area": area / 1e6} for key, area in parts.area.items()}
    old = c.fit_profiles(t, rd, ch, design, areas, inputs(c.INPUT / "shapes.csv"))
    return t, rd, ch, design, old


def rebuild(case, t, rd, ch, design, old):
    pars = (
        pd.read_csv(c.INPUT / "a20_xmax.csv")
        .set_index(["case", "row", "cut"])
        .sort_index()
    )
    sizes = pd.concat([pars.loc["оба"], pars.loc[case]])
    # При увеличении ширины РК2 смещаем кромку и следующие за ней
    # сечения по оси, сохраняя радиусы и межвенцовый зазор.
    stations = ch["stations"][["station", "x", "rhub", "rtip", "A"]].copy()
    width = sizes.loc[("РК2", 0), "width_mm"] / 1000
    stations.loc[8:, "x"] += width - old["РК2", 0]["bax"]
    new_channel = fixed_channel(stations.values.tolist())
    counts = {name: old[name, 0]["Z"] for name in c.ROWS}
    inputs = vinogradov_inputs(t, rd, new_channel, design, counts)
    profiles = {key: p.copy() for key, p in old.items()}
    records = []
    for key, par in sizes.iterrows():
        name, j = key
        p0, spec = old[key], inputs[key]
        spec.update(
            bax=par.width_mm / 1000,
            beta_in_metal=spec["beta_in_flow"] + par.incidence_deg,
            trailing_wedge_deg=par.exit_wedge_deg,
            rLE=par.r1_mm / 1000,
            rTE=par.r2_mm / 1000,
            height_in=p0["height_in"],
            height_out=p0["height_out"],
        )
        gamma = np.degrees(np.arcsin(par.width_mm / par.chord_mm))
        sec = fit_section(spec, p0["area"], gamma, par.inlet_wedge_deg, rotor=True)
        p = measure_vinogradov_section(sec, spec)
        profiles[key] = p
        center, radius = unit_thickness_circle(p)
        # Заменяем приближение с дискретного контура точкой на общей нормали.
        p.update(
            thickness_circle_center=center / 1000,
            maximum_thickness_m=radius / 500,
            relative_max_thickness=radius / 500 / p["chord"],
        )
        pos = 100 * center[0] / par.width_mm
        np.testing.assert_allclose(pos, TARGET[name][j], atol=0.001, rtol=0)
        np.testing.assert_allclose(p["area"], p0["area"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            p["throat_angle_deg"], p0["beta_out_actual_flow"], atol=1e-8, rtol=0
        )
        back_ok = 5 <= sec.back_angle <= 15
        if not back_ok and (case != CASES[0] or name != "РК2"):
            raise ValueError(f"{case}, {key}. Затылочный угол вне 5–15°")
        if len(sec.blade.pressure.segments) != 2 or p["max_reduced_expansion"] > 1.02:
            raise ValueError(f"{case}, {key}. Проверить корытце и межлопаточный канал")
        b, angle = edge_chord(profile_metal_edges(p)[0])
        x, y = c.thickness(sec)
        x0, y0 = c.thickness(p0["vinogradov_section"])
        span = np.linspace(max(x[0], x0[0]), min(x[-1], x0[-1]), 20001)
        change = np.interp(span, x, y) - np.interp(span, x0, y0)
        records.append(
            {
                "Вариант": case,
                "Венец": name,
                "Сечение": j,
                "Доля расхода, %": 25 * j,
                "А20, % bа": p0["thickness_circle_center"][0] * 100 / p0["bax"],
                "c6b49b4, % bа": TARGET[name][j],
                "Получено, % bа": pos,
                "x центра, мм": center[0],
                "bа, мм": par.width_mm,
                "Dmax, мм": 2 * radius,
                "Dmax А20, мм": p0["maximum_thickness_m"] * 1000,
                "F, мм²": p["area"] * 1e6,
                "b CDW, мм": b,
                "γ CDW, °": angle,
                "Вход потока, °": p["beta_in_flow"],
                "Выход потока, °": p["beta_out_actual_flow"],
                "Затылочный угол, °": sec.back_angle,
                "В пределах 5–15°": back_ok,
                "Макс. расширение": p["max_reduced_expansion"],
                "Мин. Δc к А20, мм": change.min(),
                "x минимума Δc, % bа": span[change.argmin()],
            }
        )
    # Первое колесо уже уложено. Укладываем второе и возвращаем исходное первое.
    stack_rotors(profiles)
    profiles.update({k: p for k, p in old.items() if k[0] == "РК1"})
    frame = pd.DataFrame(records)
    for name in TARGET:
        chords = frame.loc[frame["Венец"] == name, "b CDW, мм"]
        if not (np.diff(chords) * (1 if name == "СА2" else -1) > 0).all():
            raise ValueError(f"{name}. Нарушено изменение хорды по высоте")
    for field in ("chord", "rLE", "rTE"):
        if not (np.diff([profiles["РК2", j][field] for j in range(5)]) < 0).all():
            raise ValueError(field)
    areas = np.array([profiles["РК2", j]["area"] for j in range(5)])
    np.testing.assert_allclose(
        areas / areas[0], 1 - np.arange(5) / 8, atol=1e-8, rtol=0
    )
    return profiles, frame


def place_labels(app, path, sdk):
    doc = app.GetDocuments().Open(str(path), False, False)
    if doc is None:
        raise RuntimeError(path)
    try:
        views = sdk.IKompasDocument2D(doc).GetViewsAndLayersManager().GetViews()
        profiles, vectors = views.GetView(1), views.GetView(2)
        scale = profiles.GetScale()
        symbols = sdk.ISymbols2DContainer(profiles)

        def move(obj, **attrs):
            blades.commit(
                blades.assign(obj, **{k: v / scale for k, v in attrs.items()})
            )

        labels = sdk.IDrawingContainer(profiles).GetDrawingTexts()
        for i, y in enumerate((581, 572, 572, 572, 438, 428, 428, 428)):
            move(labels.GetDrawingText(i), Y=y)
        for i, x in enumerate(blades.CENTERS):
            move(labels.GetDrawingText(8 + 2 * i), X=x - 44)
            move(labels.GetDrawingText(9 + 2 * i), X=x + 44)
        for i, x in ((2, 296), (8, 541)):
            move(symbols.GetLineDimensions().GetLineDimension(i), X3=x)
        chord = symbols.GetLineDimensions().GetLineDimension(15)
        move(chord, Y3=chord.GetY3() * scale - 5)
        for i in (2, 6, 10):
            diameter = symbols.GetDiametralDimensions().GetDiametralDimension(i)
            sdk.IDimensionParams(diameter).SetShelfAngle(80.0)
            blades.commit(blades.assign(diameter, Angle=80.0))
        profiles.SetCurrent(True)
        for i, x, y in [
            (2, 53, 446),
            (3, 97, 414),
            (7, 291, 450),
            (8, 289, 439),
            (9, 348, 414),
            (13, 537, 450),
            (14, 535, 439),
            (15, 598, 414),
        ]:
            dim = symbols.GetAngleDimensions().GetAngleDimension(i)
            blades.assign(dim, X3=dim.GetX3(), Y3=dim.GetY3())
            move(dim, ShelfX=x, ShelfY=y)
        scale = vectors.GetScale()
        labels = sdk.IDrawingContainer(vectors).GetDrawingTexts()
        move(labels.GetDrawingText(0), Y=150)
        leaders = sdk.ISymbols2DContainer(vectors).GetLeaders()
        for col, cx in enumerate(blades.CENTERS):
            move(labels.GetDrawingText(1 + col), Y=142)
            for i, x, y in ((1, -83, 122), (9, 81, 123)):
                leader = leaders.GetLeader(col * 12 + i)
                blades.assign(sdk.IBranchs(leader), X0=(cx + x) / scale, Y0=y / scale)
                blades.commit(leader)
        if not doc.Save():
            raise RuntimeError(path)
    finally:
        doc.Close(sdk.constants.kdDoNotSaveChanges)


def export_sheet(case, t, rd, profiles):
    folder = c.EXPORT / "CDW" / FOLDER
    folder.mkdir(exist_ok=True, parents=True)
    sdk, bin_dir = load_sdk()
    with TemporaryDirectory(dir=folder) as temp:
        root = Path(temp)
        SheetInputs(t, rd, profiles).write(root)
        source = blades.Source(root)
        path = root / f"Лопатки — {case}.cdw"
        with kompas_session(sdk, bin_dir) as app:
            if (
                app.GetDocuments().GetItemByFilePath(str(folder / path.name))
                is not None
            ):
                raise RuntimeError(f"Документ {path.name} уже открыт")
            blades.create(app, path, source, sdk)
            place_labels(app, path, sdk)
            blades.verify(app, path, source, sdk)
            image = blades.preview(app, bin_dir, path)
        path.replace(folder / path.name)
        if image:
            for src, kind in (
                (image, "PNG"),
                (path.with_suffix(".pdf"), "PDF/Основной"),
            ):
                dest = c.EXPORT / kind / FOLDER
                dest.mkdir(exist_ok=True, parents=True)
                src.replace(dest / src.name)


def compare_rotors(old, variants):
    """Наложение контуров РК2 в едином масштабе по входным кромкам."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    fig = Figure(figsize=(12, 9.5))
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.105, right=0.98, bottom=0.09, top=0.83, wspace=0.1, hspace=0.18
    )
    ink, gray = "#18344b", "#778492"
    fig.text(
        0.04,
        0.94,
        "РК2   /   Положение окружности максимальной толщины",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.894,
        "Пунктир — исходный А20. Цветом показаны новые профили. "
        "Входные кромки совмещены, масштаб одинаковый.",
        fontsize=11,
        color=ink,
    )
    for row, (case, color) in enumerate(zip(CASES, ("#007e79", "#a94a19"))):
        for col, title in enumerate(("Втулка", "Середина", "Периферия")):
            ax = axes[row, col]
            key = ("РК2", 2 * col)
            if not col:
                ax.text(
                    -0.15,
                    0.5,
                    case,
                    rotation=90,
                    transform=ax.transAxes,
                    color=color,
                    weight="bold",
                    fontsize=15,
                    ha="center",
                    va="center",
                )
            values = []
            for p, line, style in (
                (old[key], gray, "--"),
                (variants[case][key], color, "-"),
            ):
                start = p["suction"][0]
                contour = (p["polygon"] - start) * 1000
                center = (p["thickness_circle_center"] - start) * 1000
                values.append(f"{center[0] / (10 * p['bax']):.2f}%".replace(".", ","))
                ax.plot(*contour.T, color=line, ls=style, lw=1.65)
                ax.add_patch(
                    Circle(
                        center,
                        p["maximum_thickness_m"] * 500,
                        fill=False,
                        edgecolor=line,
                        ls=style,
                        lw=1.2,
                    )
                )
                ax.plot(*center, "o", ms=5, color=line)
                ax.vlines(center[0], -12.5, center[1], color=line, lw=0.9, ls=":")
            ax.set_title(
                f"{title}     {values[0]} → {values[1]}", fontsize=11, color=ink, pad=8
            )
            ax.set(
                aspect="equal",
                xlim=(-0.55, 17),
                ylim=(-12.5, 5),
                yticks=[],
                xticks=range(0, 17, 4),
            )
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#b0bfca")
            ax.tick_params(colors=gray)
    fig.text(
        0.54,
        0.023,
        "Осевая координата, мм      •      В заголовках указана доля осевой ширины от входа",
        ha="center",
        color=ink,
        fontsize=11,
    )
    folder = c.EXPORT / "PNG" / FOLDER
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / "Сравнение РК2.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cdw", action="store_true", help="Обновить чертежи обоих вариантов в КОМПАС"
    )
    args = parser.parse_args()
    state = baseline()
    t, rd = state[:2]
    output = c.EXPORT / "CSV" / FOLDER
    output.mkdir(exist_ok=True, parents=True)
    reports = {"Сечения": [], "Перо": [], "Диск": []}
    variants = {}
    for case in CASES:
        profiles, frame = rebuild(case, *state)
        variants[case] = profiles
        reports["Сечения"].append(frame)
        check = c.strength(t, rd, profiles)
        for label, key in (("Перо", "blades"), ("Диск", "disks")):
            table = check[key].copy()
            table.insert(0, "Вариант", case)
            reports[label].append(table)
        if args.cdw:
            export_sheet(case, t, rd, profiles)
    compare_rotors(state[-1], variants)
    for name, frames in reports.items():
        pd.concat(frames, ignore_index=True).to_csv(
            output / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
            float_format="%.12g",
        )


if __name__ == "__main__":
    main()
