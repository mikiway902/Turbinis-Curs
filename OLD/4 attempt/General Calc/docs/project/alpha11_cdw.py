"""Листы КОМПАС-3D для ALPHA11-THICK. Из General Calc запустить python -m docs.project.alpha11_cdw."""

import ctypes
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from modules.book import PROFILE_INPUT, build_profiles, cycle, rotor_sections
from modules.dxf.guides import tangent_segments
from modules.dxf.profiles import (
    blade_sheet_coordinates,
    edge_chord,
    profile_mean_line,
    profile_metal_edges,
    split_profile,
    stage2_circles,
    velocity_angle,
)
from modules.dxf.stage import local_stage_reaction
from modules.kompas.blades import (
    INDICES,
    TITLES,
    SheetView,
    assign,
    commit,
    mm,
    near,
    preview,
    unit,
)
from modules.kompas.runtime import kompas_session, load_sdk
from modules.thermo.gas import radial_stage

from .check_alpha11 import COUNTS, EXPORT, channel, sections, solve

VARIANT = "ALPHA11-THICK"
STATIONS = (0, 2, 4)
CENTERS = (165.0, 430.0, 695.0)
# Подписи и касательные выходят за габариты каждой пары в разные стороны.
PAIR_X = {
    "СА1": (174.0, 439.0, 704.0),
    "РК1": (173.0, 416.0, 665.0),
    "СА2": (174.0, 439.0, 689.0),
    "РК2": (156.0, 421.0, 674.0),
}


def calculate():
    design = pd.read_csv(PROFILE_INPUT).set_index(["Венец", "Сечение"])
    base = cycle()
    _, _, ref = build_profiles(base, design)
    t = solve(base)
    rd = [radial_stage(s, t["geometry"], t["cfg"], "alpha_const") for s in t["stages"]]
    for s, r in zip(t["stages"], rd, strict=True):
        r["blade_sections"] = rotor_sections(r, s["delta"])
    profiles = sections(t, rd, channel(t), design, ref, thick=True)
    # Не смешивать контуры разных выпусков, даже если у них совпадают имена файлов.
    csv = pd.read_csv(EXPORT / "CSV" / VARIANT / "Сечения.csv").set_index(["Венец", "Сечение"])
    if set(csv.index) != set(profiles):
        raise ValueError("Различаются наборы сечений")
    for key, p in profiles.items():
        rec = csv.loc[key]
        near(
            rec[
                ["Выбранное Z", "r, мм", "F, мм²", "bа, мм", "Макс. толщина, мм", "Горло, мм", "Установка, °"]
            ].to_numpy(float),
            [
                p["Z"],
                p["radius"] * 1000,
                p["area"] * 1e6,
                p["bax"] * 1000,
                p["maximum_thickness_m"] * 1000,
                p["throat_m"] * 1000,
                p["stagger_deg"],
            ],
        )
    return t, rd, profiles


@dataclass
class Control:
    scale: float
    placement: tuple = (0.0, 0.0, 0.0)
    curves: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    angles: list = field(default_factory=list)
    diameters: list = field(default_factory=list)


class View(SheetView):
    """Все величины для сравнения с повторно открытым CDW хранятся в координатах вида."""

    def __init__(self, sdk, doc, controls, scale, name):
        super().__init__(sdk, doc, scale, name)
        self.control = Control(scale)
        controls.append(self.control)

    def curve(self, xy, knots, weights, degree, style=1):
        obj = self.g.GetNurbses().Add()
        knots = np.asarray(knots, dtype=float)
        knots = (knots - knots[0]) / (knots[-1] - knots[0])
        xy = np.asarray(xy) / self.scale
        if not obj.SetNurbsParams(
            xy.ravel().tolist(), list(map(float, weights)), knots.tolist(), degree + 1, False
        ):
            raise ValueError("Не удалось создать сплайн")
        commit(assign(obj, Style=style))
        self.control.curves.append((xy, weights, knots, degree, style))

    def contour(self, walls, transform):
        for wall in walls.values():
            self.curve(transform(wall["controls"]), wall["knots"], wall["weights"], 2)

    def length(self, a, b, pos, mode, main, sub, value):
        self.dim(a, b, pos, mode, main, sub, accuracy=2)
        self.control.lines.append(value)

    def angle(self, o, start, end, *args):
        super().angle(o, start, end, *args)
        self.control.angles.append(end - start)

    def diameter(self, p, r, *args):
        super().diameter(p, r, *args)
        self.control.diameters.append(2 * r / self.scale)


def pair(v, p, name, col, cy):
    """Соседняя лопатка смещена на один шаг. У РК вид зеркальный, как на прежнем листе."""
    rotor = name.startswith("РК")
    sign = -1 if rotor else 1
    s = v.scale
    walls, split, dirs = split_profile(p)
    _, camber = profile_mean_line(p, split, dirs)
    centers, diameters, _, _, sample = stage2_circles(p)
    shift = np.array([0.0, p["pitch"] * 1000])
    bounds = blade_sheet_coordinates(np.vstack((p["polygon"] * 1000, p["polygon"] * 1000 + shift)), name)
    offset = np.array([PAIR_X[name][col], cy]) - s * (bounds.min(0) + bounds.max(0)) / 2

    def paper(xy):
        return offset + s * blade_sheet_coordinates(xy, name)

    for k in sample:
        v.circle(paper(centers[k]), s * diameters[k] / 2)
    v.poly(paper(centers), 3)
    for step in (0.0, shift):
        v.contour(walls, lambda x, step=step: paper(x + step))
        v.curve(paper(camber.c + step), camber.t, np.ones(len(camber.c)), camber.k, 3)
    if col == 0:
        for a, b in tangent_segments(p["vinogradov_section"].blade):
            v.line(paper(1000 * a + shift), paper(1000 * b + shift))
    front, rear = paper(split)
    inlet, tail = paper(split + shift)
    c1, c2, r1, r2 = profile_metal_edges(p)[3:]
    c1, c2 = paper(c1), paper(c2 + shift)
    r1, r2 = r1 * s, r2 * s
    for pt, r in [(c1, r1), (c2, r2)]:
        v.circle(pt, r)
    v.circle(paper(p["thickness_circle_center"] * 1000), s * 500 * p["maximum_thickness_m"])
    for pt, dy, dx in [(c1, r1, inlet[0] - front[0]), (c2, -r2, rear[0] - tail[0])]:
        left, right = sorted([pt[0], pt[0] + dx])
        v.line([left - 3, pt[1] + dy], [right + 3, pt[1] + dy])
    v.line(front, rear)
    b, gamma = edge_chord(split)
    normal = unit((rear - front)[::-1]) * [sign, -sign]
    index = INDICES[col]
    v.length(front, rear, (front + rear) / 2 + normal * 12, 0, "b", index, b)
    v.length(rear, tail, (rear + tail) / 2 - [0, 19], 1, "t", index, shift[1])
    top = c1 + [0, r1] + ([0, 0] if rotor else inlet - front)
    bottom = c2 - [0, r2] + (rear - tail if rotor else [0, 0])
    v.length(
        top,
        bottom,
        [max(top[0], bottom[0]) + (24 if rotor else (30 if name == "СА2" and col == 0 else 16)), cy],
        2,
        "b",
        "а." + index,
        p["bax"] * 1000,
    )
    v.diameter(c1, r1, 55 if rotor else 106, 1 if rotor else -1, 17)
    v.diameter(c2, r2, 245 if rotor else 296, -1 if rotor else 1, 16)
    a0, a1 = p["beta_in_flow"], p["beta_out_actual_flow"]
    if rotor:
        v.angle(inlet, 0, a0, 18, [inlet[0] - 11, cy + 48], -1, "β", "1." + index)
        v.angle(rear, -a1, 0, 13, rear + [32, 11], 1, "β", "2." + index)
        v.angle(rear, -gamma, 0, 21, rear + [32, -11], 1, "γ", index)
    else:
        v.angle(inlet, 180 - a0, 180, 16, inlet + [8, 27], 1, "α", "0." + index)
        v.angle(rear, 180, 180 + a1, 13, rear + [-23, 10], -1, "α", "1." + index)
        v.angle(rear, 180, 180 + gamma, 21, rear + [-26, -13], -1, "γ", index)


def reduced(v, profiles, stage, j, center):
    """Приведённые ширины по расстоянию между центрами вписанных окружностей."""
    x, y = center
    half = 0.0
    for sign, kind in [(-1, "СА"), (1, "РК")]:
        _, _, width, distance, sample = stage2_circles(profiles[kind + str(stage), j])
        r = width / 2
        lo, hi = np.min(-distance[sample] - r[sample]), np.max(-distance[sample] + r[sample])
        y0 = y - v.scale * (lo + hi) / 2
        half = max(half, v.scale * (hi - lo) / 2)
        start = 90.0 if sign < 0 else -90.0
        for k in sample:
            v.arc([x, y0 - v.scale * distance[k]], v.scale * r[k], start, start + 180)
        slope = np.clip(np.gradient(r, distance), -1, 1)
        v.poly(
            np.c_[x + sign * v.scale * r * np.sqrt(1 - slope**2), y0 - v.scale * (distance - r * slope)], 2
        )
        v.text((x + sign * 25, y - 21), kind)
    v.line([x, y - half - 4], [x, y + half + 4], 3)


def triangles(v, lab, t, radial, stage, col, j, cx):
    """Те же доли расхода в пределах металла, что при построении РК."""
    cut = radial["blade_sections"].iloc[j]
    reaction = local_stage_reaction(t["stages"][stage - 1], t["cfg"], cut)
    o = np.array([cx + 10.0, 199.0])
    lab.text((cx, 237.0), TITLES[col])
    v.line(o - [64, 0], o + [48, 0])
    for k, (side, tag, sgn) in enumerate([("inlet", "in", -1), ("outlet", "out", 1)]):
        flow = radial[side]
        radius = cut[tag + "_r"]
        ca, cu, u = [np.interp(radius, flow.r, flow[field]) for field in ("ca", "cu", "u")]
        c = np.array([sgn * cu, -ca])
        w = c + [u, 0]
        alpha, beta = velocity_angle(c, side), velocity_angle(w, side)
        np.testing.assert_allclose(beta, cut[tag + "_beta"], atol=0.002)
        C, W = o + v.scale * c, o + v.scale * w
        for a, b in [(o, C), (o, W), (W, C)]:
            v.line(a, b)
            v.leader(b - 4 * unit(b - a), b, 0)
        if k == 0:
            v.angle(o, 180, 180 + alpha, 58, o + [-69, 9], -1, "α", "1", False)
            v.angle(o, 180, 180 + beta, 25, o + [-27, 9], -1, "β", "1", False)
        else:
            v.angle(o, -alpha, 0, 15, o + [11, -43], 1, "α", "2", False)
            v.angle(o, -beta, 0, 36, o + [49, 9], 1, "β", "2", False)
        for i, val in enumerate([("Вход", "Выход")[k], mm(np.linalg.norm(c)), mm(np.linalg.norm(w)), mm(u)]):
            lab.text((cx + (i - 1.5) * 36, 126 - k * 12), val)
    for i, val in enumerate(["РК" + str(stage), "с, м/с", "w, м/с", "u, м/с"]):
        lab.text((cx + (i - 1.5) * 36, 138), val)
    for x in np.linspace(cx - 72, cx + 72, 5):
        lab.line([x, 110], [x, 146])
    for y in range(110, 147, 12):
        lab.line([cx - 72, y], [cx + 72, y])
    lab.text((cx, 92), "Степень реактивности    ρ = " + mm(reaction, 3))


def stage_sheet(view, t, rd, profiles, stage):
    lab = view(1.0, "Подписи и ведомости")
    lab.text((430, 571), f"Лопатки турбины. Ступень {stage}")
    for y in (424, 284, 78):
        lab.line([35, y], [824, y])
    for rotor, (prefix, title, scale, cy) in enumerate(
        [("СА", "Сопловой аппарат", 2.5 if stage == 1 else 4.0, 483.0), ("РК", "Рабочее колесо", 4.0, 343.0)]
    ):
        name = prefix + str(stage)
        v = view(scale, title + " " + name)
        lab.text((430, cy + 71), f"{title}     {name}      Z = {profiles[name, 0]['Z']}      М {mm(scale)}:1")
        for col, j in enumerate(STATIONS):
            p = profiles[name, j]
            title_x = PAIR_X[name][col] + (61 if rotor else -52)
            lab.text((title_x, cy + 55), f"{TITLES[col]}       R = {mm(1000 * p['radius'], 3)} мм")
            pair(v, p, name, col, cy)
    lab.text((430, 269), "Приведённые каналы   М 4:1        и        треугольники скоростей   0,16 мм/(м/с)")
    chan = view(4.0, "Приведённые каналы")
    vel = view(0.16, "Треугольники скоростей")
    for col, j in enumerate(STATIONS):
        reduced(chan, profiles, stage, j, [CENTERS[col] - 88.0, 171.0])
        triangles(vel, lab, t, rd[stage - 1], stage, col, j, CENTERS[col] + 40.0)
    lab.text(
        (235, 55), "1. Частота вращения 37 100 об/мин. Рабочее колесо без бандажа. Радиальный зазор 0,25 мм."
    )
    lab.text(
        (220, 40), "2. Углы потока отсчитаны от окружного направления. Радиусы указаны на выходе из венца."
    )
    lab.text((223, 25), "3. Хорда соединяет концы средней линии профиля. Размеры для справок.")
    lab.text((521, 49), "Закон закрутки за СА" + str(stage))
    lab.text((521, 32), "α", "1", " = const = 11°")


def all_sections(view, profiles):
    lab = view(1.0, "Обозначения сечений")
    lab.text((430, 571), "Профили лопаток турбины    ·    Пять сечений каждого венца    ·    М 4:1")
    for col, x in enumerate(np.linspace(150, 750, 5)):
        lab.text((x, 550), ("Втулка", "25 %", "Середина", "75 %", "Периферия")[col])
    for i, name in enumerate(COUNTS):
        y = 483 - i * 116
        lab.line([32, y - 55], [824, y - 55])
        lab.text((53, y + 7), name)
        lab.text((53, y - 6), f"Z = {profiles[name, 0]['Z']}")
        for j, x in enumerate(np.linspace(150, 750, 5)):
            p = profiles[name, j]
            v = view(4.0, f"{name}   {j * 25} %")
            # На бумаге ось X направлена вниз. В родных координатах вида
            # сохраняем укладку сечений венца без масштаба и без отражения.
            shift = 1000 * np.array(
                [p["x_le_m"] - profiles[name, 0]["x_le_m"], p.get("tangential_shift_m", 0.0)]
            )
            points = blade_sheet_coordinates(1000 * p["polygon"] + shift, "СА")
            center = np.array([x, y + 7]) - v.scale * (points.max(0) + points.min(0)) / 2
            commit(assign(v.v, X=center[0], Y=center[1], Angle=-90.0))
            v.control.placement = (*center, -90.0)
            walls, _, _ = split_profile(p)
            v.contour(walls, lambda xy, shift=shift, scale=v.scale: scale * (xy + shift))
            lab.text(
                (x, y - 35), f"R = {mm(p['radius'] * 1000, 3)} мм       F = {mm(p['area'] * 1e6, 3)} мм²"
            )
            lab.text((x, y - 46), "c", "max", f" = {mm(p['maximum_thickness_m'] * 1000, 3)} мм")
    lab.text(
        (283, 66),
        "1. Каждое сечение выполнено в отдельном виде. Контур состоит из двух сопряжённых сплайнов.",
    )
    lab.text(
        (295, 48), "2. Сечения заданы по доле расхода от втулки до торца. Радиусы указаны на выходе из венца."
    )
    lab.text(
        (287, 30),
        "3. В координатах вида X идёт вдоль оси, Y по окружности. Сдвиги сечений РК уже учтены.",
    )


def create(sdk, app, path, t, rd, profiles, stage):
    controls = []
    c = sdk.constants
    d = app.GetDocuments().Add(c.ksDocumentDrawing, False)
    if d is None:
        raise RuntimeError("Не создан документ КОМПАС")
    try:
        doc = sdk.IKompasDocument2D(d)
        assign(
            sdk.IDocument2DSettings(doc.GetDocumentSettings()),
            AngleDimensionTextFormat=c.ksDimTextFormatGDD,
            Accuracy=2,
            ShowTerminalZeros=False,
            DecimalDelimiterType=0,
        )
        sheet = d.GetLayoutSheets().GetItem(0)
        assign(sheet.GetFormat(), Format=1, VerticalOrientation=False)
        commit(sheet)

        def view(scale, name):
            return View(sdk, doc, controls, scale, name)

        if stage:
            stage_sheet(view, t, rd, profiles, stage)
        else:
            all_sections(view, profiles)
        stamp = sheet.GetStamp()
        stamp.GetText(c.ksStPartNumber).SetStr(f"Лопатки ступени {stage}" if stage else "Профили лопаток")
        stamp.GetText(c.ksStScale).SetStr("4:1")
        stamp.Update()
        if not d.SaveAs(str(path)):
            raise RuntimeError(f"Ошибка записи {path}")
    finally:
        d.Close(c.kdDoNotSaveChanges)
    return controls


def verify(sdk, app, path, checks):
    f = app.GetDocuments().Open(str(path), False, True)
    if f is None:
        raise RuntimeError(f"Не открылся {path}")
    try:
        fmt = f.GetLayoutSheets().GetItem(0).GetFormat()
        views = sdk.IKompasDocument2D(f).GetViewsAndLayersManager().GetViews()
        if fmt.GetFormat() != 1 or fmt.IsVerticalOrientation() or views.GetCount() != 1 + len(checks):
            raise ValueError("Проверить формат и состав видов на листе А1")
        for idx, c in enumerate(checks, 1):
            v = views.GetView(idx)
            near(v.GetScale(), c.scale)
            near([v.GetX(), v.GetY(), v.GetAngle() % 360], [*c.placement[:2], c.placement[2] % 360])
            curves = sdk.IDrawingContainer(v).GetNurbses()
            if curves.GetCount() != len(c.curves):
                raise ValueError("Изменилось число сплайнов")
            for i, (xy, weights, knots, deg, style) in enumerate(c.curves):
                obj = curves.GetNurbs(i)
                ok, points, w, t = obj.GetNurbsParams([], [], [])
                if (
                    not ok
                    or obj.IsClosed()
                    or obj.IsPeriodic()
                    or obj.GetDegree() != deg + 1
                    or obj.GetStyle() != style
                ):
                    raise ValueError("Проверить свойства сплайна")
                near(np.reshape(points, (-1, 2)), xy)
                near(w, weights)
                near(t, knots)
            sy = sdk.ISymbols2DContainer(v)
            for items, get, values in [
                (sy.GetLineDimensions(), "GetLineDimension", c.lines),
                (sy.GetAngleDimensions(), "GetAngleDimension", c.angles),
                (sy.GetDiametralDimensions(), "GetDiametralDimension", c.diameters),
            ]:
                if items.GetCount() != len(values):
                    raise ValueError(f"{path.name}, вид {idx}, {get}. Не все размеры сохранились")
                for i, expected in enumerate(values):
                    txt = sdk.IDimensionText(getattr(items, get)(i))
                    if not txt.IsAutoNominalValue():
                        raise ValueError("Ожидался авторазмер")
                    np.testing.assert_allclose(txt.GetNominalValue(), expected, rtol=0, atol=1.0e-6)
    finally:
        f.Close(sdk.constants.kdDoNotSaveChanges)


def export(t, rd, profiles):
    sdk, bin_dir = load_sdk()
    cdw = EXPORT / "CDW" / VARIANT
    cdw.mkdir(parents=True, exist_ok=True)
    names = ["Лопатки — ступень 1", "Лопатки — ступень 2", "Лопатки — все сечения"]
    with TemporaryDirectory(dir=cdw) as temp:
        files = {}
        with kompas_session(sdk, bin_dir) as app:
            # Как в modules.kompas.blades.create, явно передать ноль для closed в Linux SDK v25.
            fn = sdk.ksapi.INurbs_SetNurbsParams
            old = fn.argtypes
            fn.argtypes = [*old[:-1], ctypes.c_int32]
            try:
                for stage, name in zip((1, 2, None), names, strict=True):
                    path = Path(temp) / (name + ".cdw")
                    if app.GetDocuments().GetItemByFilePath(str(cdw / path.name)) is not None:
                        raise RuntimeError(f"Выходной файл {name} открыт. Экспорт прерван.")
                    print("Построение", name, flush=True)
                    checks = create(sdk, app, path, t, rd, profiles, stage)
                    files[path] = cdw / path.name
                    verify(sdk, app, path, checks)
                    print("Проверка CDW пройдена", sum(len(c.curves) for c in checks), "сплайнов", flush=True)
                    if preview(app, bin_dir, path):
                        pdf = path.with_suffix(".pdf")
                        files[pdf] = EXPORT / "PDF" / "Основной" / VARIANT / pdf.name
            finally:
                fn.argtypes = old
        archive = Path(temp) / "Лопатки ALPHA11-THICK.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for src in files:
                z.write(src, src.suffix[1:].upper() + "/" + src.name)
        files[archive] = EXPORT / "ZIP" / archive.name
        for src, target in files.items():
            target.parent.mkdir(exist_ok=True, parents=True)
            src.replace(target)
            print(target.relative_to(EXPORT))


if __name__ == "__main__":
    export(*calculate())
