"""Вторая ступень с корытцами из двух дуг. Запуск из General Calc через python -m docs.project.alpha11_stage2_cdw."""

from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np
import pandas as pd

from modules.book import PROFILE_INPUT, build_profiles, cycle, rotor_sections
from modules.dxf.guides import tangent_segments
from modules.dxf.profiles import (
    CAD_SECTIONS,
    CAD_VENETS,
    add_profile_layers,
    blade_sheet_coordinates,
    draw_profile_pair,
    edge_chord,
    profile_mean_line,
    profile_metal_edges,
    split_profile,
    stage2_circles,
    velocity_angle,
)
from modules.dxf.stage import local_stage_reaction
from modules.geometry.vinogradov import fit_section
from modules.kompas import blades
from modules.kompas.runtime import kompas_session, load_sdk
from modules.selection import (
    measure_vinogradov_section,
    stack_rotors,
    vinogradov_inputs,
)
from modules.thermo.gas import radial_stage

from .check_alpha11 import (
    COUNTS,
    EXPORT,
    channel,
    section_report,
    sections,
    solve,
    thickness,
)

VARIANT = "ALPHA11-2ARC"
# Осевые ширины и хорды в мм, разность входных углов металла и потока,
# углы клиньев в градусах, радиусы кромок в мм. Строки идут от втулки к торцу.
SHAPE = {
    "СА2": [
        (13.8, 26.17, -2.1, 26.7, 3.3, 0.52, 0.33),
        (13.8, 27.12, -4.6, 27.1, 3.2, 0.65, 0.34),
        (13.8, 29.04, 1.3, 35.8, 3.2, 0.58, 0.30),
        (13.8, 29.68, 1.4, 38.4, 3.0, 0.52, 0.30),
        (13.8, 30.44, 2.6, 38.9, 2.7, 0.52, 0.31),
    ],
    "РК2": [
        (14.00, 24.55, 5.0, 16.3, 2.0, 0.88, 0.36),
        (12.95, 24.35, 3.0, 28.0, 2.0, 0.83, 0.34),
        (11.24, 22.63, 0.9, 41.9, 2.0, 0.79, 0.32),
        (9.70, 21.76, 0.8, 44.5, 2.0, 0.76, 0.30),
        (7.71, 21.07, -8.4, 62.4, 2.0, 0.72, 0.28),
    ],
}


def build_second(t, rd, ch, design, ref, existing):
    profiles = {}
    for (name, j), s in vinogradov_inputs(t, rd, ch, design, COUNTS).items():
        if name not in SHAPE:
            continue
        width, chord, correction, wi, wo, r1, r2 = SHAPE[name][j]
        if name == "РК2":
            delta = t["stages"][1]["delta"]
            s["height_in"] -= delta
            s["height_out"] -= delta
        s.update(
            bax=width / 1000,
            beta_in_metal=s["beta_in_flow"] + correction,
            trailing_wedge_deg=wo,
            rLE=r1 / 1000,
            rTE=r2 / 1000,
        )
        target = existing[name, j]["area"]
        # rotor=True включает подбор двух дуг по заданной площади и для СА.
        section = fit_section(s, target, np.degrees(np.arcsin(width / chord)), wi, rotor=True)
        if len(section.blade.pressure.segments) != 2:
            raise ValueError(f"{name}, {j}. Ожидались две дуги корытца")
        np.testing.assert_allclose(section.area, target, rtol=0, atol=1.0e-13)
        p = measure_vinogradov_section(section, s)
        if p["maximum_thickness_m"] < existing[name, j]["maximum_thickness_m"]:
            raise ValueError(f"{name}, {j}. Уменьшение максимальной толщины относительно ALPHA11-THICK")
        profiles[name, j] = p
    # Общая функция укладки обращается к обоим РК. Первое оставляем без изменений.
    stack_rotors({**{("РК1", j): existing["РК1", j].copy() for j in range(5)}, **profiles})
    table = section_report(profiles, ref, t["cfg"], thick=True)
    # Сравнение с прежней трёхдуговой геометрией отдельно от проверки против BOOK90.
    comparison = []
    for key, p in profiles.items():
        prev = existing[key]
        x, d = thickness(p["vinogradov_section"])
        x0, d0 = thickness(prev["vinogradov_section"])
        common = np.linspace(max(x[0], x0[0]), min(x[-1], x0[-1]), 20001)
        change = np.interp(common, x, d) - np.interp(common, x0, d0)
        if change.min() < 0:
            raise ValueError(f"{key}. Утонение относительно ALPHA11-THICK на {-change.min():.6f} мм")
        comparison.append(
            {
                "Венец": key[0],
                "Сечение": key[1],
                "F ALPHA11-THICK, мм²": 1e6 * prev["area"],
                "Макс. толщина ALPHA11-THICK, мм": 1000 * prev["maximum_thickness_m"],
                "Мин. изменение по спинке к ALPHA11-THICK, мм": change.min(),
                "Координата минимума к ALPHA11-THICK, % bа": common[change.argmin()],
                "Начало сравнения с ALPHA11-THICK, % bа": common[0],
                "Конец сравнения с ALPHA11-THICK, % bа": common[-1],
            }
        )
    table = table.merge(pd.DataFrame(comparison), on=["Венец", "Сечение"], validate="one_to_one")
    table = table.rename(
        columns={
            "Мин. изменение по спинке, мм": "Мин. изменение по спинке к BOOK90, мм",
            "Исходная толщина, мм": "Макс. толщина BOOK90, мм",
            "Изменение толщины, мм": "Изменение макс. толщины к BOOK90, мм",
        },
    )
    return profiles, table


def calculate():
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    base = cycle()
    _, _, ref = build_profiles(base, design)
    t = solve(base)
    ch = channel(t)
    rd = [radial_stage(s, t["geometry"], t["cfg"], "alpha_const") for s in t["stages"]]
    for s, r in zip(t["stages"], rd, strict=True):
        r["blade_sections"] = rotor_sections(r, s["delta"])
    existing = sections(t, rd, ch, design, ref, thick=True)
    profiles, table = build_second(t, rd, ch, design, ref, existing)
    return t, rd, profiles, table


class Inputs:
    """Данные расчёта для исходного генератора А1. Номера венцов относятся к выбранной ступени."""

    def __init__(self, t, rd, profiles):
        self.row_names = blades.ROWS
        self.counts = {name: profiles[name, 0]["Z"] for name in self.row_names}
        self.sp = ezdxf.new("R2010", units=ezdxf.units.MM).modelspace()
        add_profile_layers(self.sp.doc)
        self.rows, self.dimensions, self.rho = [], [], []
        self.velocity, self.flow_angles, self.channels = {}, [], {}
        radial = rd[1]
        for j, key, _ in CAD_SECTIONS:
            cut = radial["blade_sections"].iloc[j]
            sa, rk = [profiles[name, j] for name in self.row_names]
            self.rho.append(local_stage_reaction(t["stages"][1], t["cfg"], cut))
            self.rows.append(
                {
                    "r₁, мм": sa["radius"] * 1000,
                    "r₂, мм": rk["radius"] * 1000,
                    "α₀, °": sa["beta_in_flow"],
                    "α₁, °": sa["beta_out_actual_flow"],
                    "β₁, °": rk["beta_in_flow"],
                    "β₂, °": rk["beta_out_actual_flow"],
                    "α₀л, °": sa["beta_in_metal"],
                    "α₁л, °": sa["beta_out_metal"],
                    "β₁л, °": rk["beta_in_metal"],
                    "β₂л, °": rk["beta_out_metal"],
                }
            )
            for side, tag, sgn in [("inlet", "in", -1), ("outlet", "out", 1)]:
                flow = radial[side]
                radius = cut[tag + "_r"]
                ca, cu, u = [np.interp(radius, flow.r, flow[field]) for field in ("ca", "cu", "u")]
                self.velocity[key, side, "C"] = np.array([sgn * cu, -ca])
                self.velocity[key, side, "W"] = self.velocity[key, side, "C"] + [u, 0]
                self.flow_angles.extend(velocity_angle(self.velocity[key, side, v], side) for v in ("C", "W"))
                np.testing.assert_allclose(self.flow_angles[-1], cut[tag + "_beta"], atol=0.002)
            for name, (_, tag) in zip(self.row_names, CAD_VENETS, strict=True):
                self.add_pair(profiles[name, j], name, tag, key, j == 0)

    def add_pair(self, p, name, tag, key, hub):
        def view(points):
            return blade_sheet_coordinates(points, name)

        walls, split, directions = split_profile(p)
        _, camber = profile_mean_line(p, split, directions)
        draw_profile_pair(self.sp, p, walls, camber, view, hub=hub, with_normals=False)
        if hub:
            count = len(list(tangent_segments(p["vinogradov_section"].blade)))
            if hasattr(self, "hub_count") and self.hub_count != count:
                raise ValueError("Разное число касательных у корней венцов")
            self.hub_count = count
        centers, diameters, reduced, distance, sample = stage2_circles(p)
        for k in sample:
            self.sp.add_circle(view(centers[k]), diameters[k] / 2, dxfattribs={"layer": "CIRCLES"})
        self.channels[tag, key] = np.column_stack((centers, distance, diameters, reduced))
        b, gamma = edge_chord(split)
        dims = {"pitch_mm": p["pitch"] * 1000, "width_mm": p["bax"] * 1000, "chord_mm": b, "gamma_deg": gamma}
        c1, c2, r1, r2 = profile_metal_edges(p)[3:]
        for label, center, r in [
            ("in", c1, r1),
            ("out", c2 + [0, dims["pitch_mm"]], r2),
            ("max", p["thickness_circle_center"] * 1000, p["maximum_thickness_m"] * 500),
        ]:
            dx, dy = view(center - split[0])
            dims.update({label + "_dx_mm": dx, label + "_dy_mm": dy, label + "_r_mm": r})
        self.dimensions.append(dims)

    def write(self, root):
        csv = root / "CSV"
        detail = root / "DXF" / "1TO1" / "Детали"
        for folder in (csv / "profiles", csv / "triangles", detail):
            folder.mkdir(exist_ok=True, parents=True)

        def save(data, filename):
            pd.DataFrame(data).to_csv(csv / filename, index=False, encoding="utf-8-sig", float_format="%.14g")

        self.sp.doc.saveas(detail / "stage2_profiles_channels.dxf")
        save([{"Венец": name, "Z": z} for name, z in self.counts.items()], "profile_checks.csv")
        save(
            [
                dict(row, Ступень=2, Радиус=tag)
                for row, tag in zip(self.rows, ("Втулочный", "Средний", "Периферийный"), strict=True)
            ],
            "stage_angles_by_radius.csv",
        )
        save(
            [
                dict(
                    row=name,
                    section=key,
                    reaction=self.rho[col],
                    **self.dimensions[2 * col + i],
                )
                for col, (_, key, _) in enumerate(CAD_SECTIONS)
                for i, name in enumerate(self.row_names)
            ],
            "blade_dimensions.csv",
        )
        save(
            [
                {"section": key, "station": side, "vertex": v, "x_mm": x, "y_mm": y}
                for (key, side, v), (x, y) in self.velocity.items()
            ],
            "triangles/common_origin_vertices.csv",
        )
        save(
            [
                {
                    "Ступень": 2,
                    "mass_fraction": i / 2,
                    "in_alpha": ia,
                    "in_beta": ib,
                    "out_alpha": oa,
                    "out_beta": ob,
                }
                for i, (ia, ib, oa, ob) in enumerate(np.array(self.flow_angles).reshape(3, 4))
            ],
            "radial_sections.csv",
        )
        for (tag, key), data in self.channels.items():
            save(
                pd.DataFrame(data, columns=["x_mm", "y_mm", "axis_mm", "diameter_mm", "reduced_diameter_mm"]),
                f"profiles/{tag}_{key}_circles.csv",
            )


def place_labels(app, path, sdk):
    """Разносим выноски на готовом листе А1 под шаг варианта 29/31. Координаты в мм на листе."""
    document = app.GetDocuments().Open(str(path), False, False)
    if document is None:
        raise RuntimeError("Не удалось открыть CDW для размещения подписей")
    try:
        views = sdk.IKompasDocument2D(document).GetViewsAndLayersManager().GetViews()
        profiles, vectors = views.GetView(1), views.GetView(2)
        scale = profiles.GetScale()
        symbols = sdk.ISymbols2DContainer(profiles)

        def move(obj, **attrs):
            blades.commit(blades.assign(obj, **{k: v / scale for k, v in attrs.items()}))

        labels = sdk.IDrawingContainer(profiles).GetDrawingTexts()
        for i, y in enumerate((580, 573, 573, 573, 433, 421, 421, 421)):
            move(labels.GetDrawingText(i), Y=y)
        for i, x in enumerate(blades.CENTERS):
            move(labels.GetDrawingText(8 + 2 * i), X=x - 46)
            move(labels.GetDrawingText(9 + 2 * i), X=x + 46)
        for i, x in ((2, 309), (8, 549), (17, 804)):
            move(symbols.GetLineDimensions().GetLineDimension(i), X3=x)
        # На торце РК2 размер хорды проходит ниже выносной линии осевой ширины.
        chord = symbols.GetLineDimensions().GetLineDimension(15)
        move(chord, Y3=chord.GetY3() * scale - 5)
        for i in (2, 6, 10):
            diameter = symbols.GetDiametralDimensions().GetDiametralDimension(i)
            sdk.IDimensionParams(diameter).SetShelfAngle(80.0)
            blades.commit(blades.assign(diameter, Angle=80.0))
        profiles.SetCurrent(True)
        for i, x, y in [
            (2, 52, 442),
            (7, 291, 465),
            (12, 799, 553),
            (13, 535, 469),
            (16, 806, 345),
            (17, 806, 321),
        ]:
            dim = symbols.GetAngleDimensions().GetAngleDimension(i)
            # КОМПАС v25 требует повторно задать точку размерной дуги при перемещении полки.
            blades.assign(dim, X3=dim.GetX3(), Y3=dim.GetY3())
            move(dim, ShelfX=x, ShelfY=y)
        scale = vectors.GetScale()
        labels = sdk.IDrawingContainer(vectors).GetDrawingTexts()
        move(labels.GetDrawingText(0), Y=148)
        leaders = sdk.ISymbols2DContainer(vectors).GetLeaders()
        for col, cx in enumerate(blades.CENTERS):
            move(labels.GetDrawingText(1 + col), Y=140)
            for i, x, y in ((1, -83, 122), (9, 81, 123)):
                leader = leaders.GetLeader(col * 12 + i)
                blades.assign(sdk.IBranchs(leader), X0=(cx + x) / scale, Y0=y / scale)
                blades.commit(leader)
        if not document.Save():
            raise RuntimeError("Не удалось сохранить размеры на листе")
    finally:
        document.Close(sdk.constants.kdDoNotSaveChanges)


def export(t, rd, profiles, table):
    cdw = EXPORT / "CDW" / VARIANT
    cdw.mkdir(exist_ok=True, parents=True)
    name = "Лопатки — ступень 2"
    with TemporaryDirectory(dir=cdw) as tmp:
        root = Path(tmp)
        Inputs(t, rd, profiles).write(root)
        source = blades.Source(root)
        path = root / (name + ".cdw")
        sdk, bin_dir = load_sdk()
        with kompas_session(sdk, bin_dir) as app:
            if app.GetDocuments().GetItemByFilePath(str(cdw / path.name)) is not None:
                raise RuntimeError("Выходной CDW уже открыт")
            original = root / "stage2.cdw"
            blades.create(app, original, source, sdk)
            original.replace(path)
            place_labels(app, path, sdk)
            blades.verify(app, path, source, sdk)
            print("Лист А1 проверен в КОМПАС", flush=True)
            image = blades.preview(app, bin_dir, path)
        files = {path: cdw / path.name}
        if image:
            files[image] = EXPORT / "PNG" / VARIANT / image.name
            pdf = path.with_suffix(".pdf")
            files[pdf] = EXPORT / "PDF" / "Основной" / VARIANT / pdf.name
        csv = root / "Сечения.csv"
        table.to_csv(csv, index=False, encoding="utf-8-sig", float_format="%.12g")
        files[csv] = EXPORT / "CSV" / VARIANT / csv.name
        for src, target in files.items():
            target.parent.mkdir(exist_ok=True, parents=True)
            src.replace(target)
            print(target)


if __name__ == "__main__":
    export(*calculate())
