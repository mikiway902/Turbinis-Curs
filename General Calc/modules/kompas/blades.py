"""Редактируемый лист «Лопатки» А1 по данным второй ступени из основного ноутбука."""

import argparse
import csv
import ctypes
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np

from ..config import SUCTION_TANGENT_COUNT
from ..dxf.guides import TANGENTS
from ..dxf.profiles import CAD_SECTIONS, CAD_VENETS, blade_sheet_coordinates, channel_samples, velocity_angle
from ..dxf.sheet import VELOCITY_SCALE
from ..dxf.stage import add_reduced_channels
from .runtime import kompas_session, load_sdk

TEXT_HEIGHT_MM = 5.0
INDEX_HEIGHT_MM = TEXT_HEIGHT_MM * 2 / 3
DIM_INDEX_HEIGHT_MM = TEXT_HEIGHT_MM * 4 / 9


def assign(obj, **attrs):
    for name, value in attrs.items():
        getattr(obj, "Set" + name)(float(value) if isinstance(value, np.floating) else value)
    return obj


def commit(obj):
    if not obj.Update():
        raise ValueError(f"КОМПАС не построил {type(obj).__name__}")
    return obj


def rich(sdk, line, main, sub="", end=""):
    if isinstance(line, sdk.IText):
        line = line.GetTextLine(0) if line.GetCount() else line.Add()
    line.SetStr(main)

    def style(item, height=TEXT_HEIGHT_MM):
        assign(sdk.ITextFont(item), FontName="GOST Type AU", Height=height, Italic=True, WidthFactor=1.0)

    style(line.GetTextItem(0))
    if sub:
        for kind, txt in ((4, ""), (5, sub), (6, end)):
            item = line.Add()
            item.SetItemType(kind)
            if kind == 4:
                item.SetSizeFactor(sdk.constants.ksTextMiddle)
            item.SetStr(txt)
            style(item, TEXT_HEIGHT_MM if kind == 6 else INDEX_HEIGHT_MM)
    # Без концевого элемента КОМПАС заменяет стиль последней строки стилем документа.
    line.Add().SetStr("")


def vec(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a)])


def normalized_knots(curve):
    knots = np.array(curve.knots)
    return (knots - knots[0]) / (knots[-1] - knots[0])


class SheetView:
    """Все отступы заданы в миллиметрах на бумаге. API принимает координаты вида."""

    def __init__(self, sdk, doc, scale, name):
        self.sdk = sdk
        v = doc.GetViewsAndLayersManager().GetViews().Add(self.sdk.constants.vt_Normal)
        commit(assign(v, X=0.0, Y=0.0, Scale=scale, Name=name))
        v.SetCurrent(True)
        self.v = v
        self.g = self.sdk.IDrawingContainer(v)
        self.sy = self.sdk.ISymbols2DContainer(v)
        self.scale = scale

    def coords(self, obj, **points):
        for suffix, p in points.items():
            x, y = np.asarray(p) / self.scale
            getattr(obj, "SetX" + suffix)(float(x))
            getattr(obj, "SetY" + suffix)(float(y))
        return obj

    def line(self, a, b, style=2):
        obj = self.g.GetLineSegments().Add()
        assign(obj, Style=style)
        commit(self.coords(obj, **{"1": a, "2": b}))

    def text(self, p, main, sub="", end=""):
        obj = self.g.GetDrawingTexts().Add()
        self.coords(obj, **{"": p})
        obj.SetAllocation(1)
        rich(self.sdk, self.sdk.IText(obj), main, sub, end)
        commit(obj)

    def circle(self, p, r):
        obj = self.coords(self.g.GetCircles().Add(), c=p)
        commit(assign(obj, Radius=r / self.scale, Style=2))

    def arc(self, p, r, start, end):
        obj = self.coords(self.g.GetArcs().Add(), c=p)
        commit(assign(obj, Radius=r / self.scale, Angle1=start, Angle2=end, Direction=False, Style=2))

    def spline(self, xy, src):
        obj = self.g.GetNurbses().Add()
        knots = normalized_knots(src)
        weights = list(src.weights) or [1.0] * len(xy)
        # В КОМПАС задаётся порядок, в DXF хранится степень сплайна.
        if not obj.SetNurbsParams(
            (xy / self.scale).ravel().tolist(), weights, knots.tolist(), src.dxf.degree + 1, False
        ):
            raise ValueError("Не удалось передать сплайн в КОМПАС")
        obj.SetStyle(3 if src.dxf.layer == "CAMBER" else 1)
        commit(obj)

    def poly(self, xy, style):
        obj = self.g.GetPolyLines2D().Add()
        obj.SetPoints((xy / self.scale).ravel().tolist())
        obj.SetStyle(style)
        commit(obj)

    def label(self, obj, main, sub):
        fmt = self.sdk.IDimensionText(obj)
        assign(fmt, Style=3, Accuracy=2, AutoNominalValue=True, DeviationOn=False, ToleranceOn=False)
        if main:
            # $s; задаёт малый нижний индекс в автоматическом размере КОМПАС.
            fmt.GetPrefix().SetStr(main + "$s;" + sub + "$=")
        return self.sdk.IDimensionParams(obj)

    def dim(self, a, b, p, mode, main, sub, *, accuracy=1, nominal=None):
        obj = self.sy.GetLineDimensions().Add()
        self.coords(obj, **{"1": a, "2": b, "3": p})
        obj.SetOrientation(mode)
        params = self.label(obj, main, sub)
        fmt = self.sdk.IDimensionText(obj)
        fmt.SetAccuracy(accuracy)
        if nominal is not None:
            fmt.SetAutoNominalValue(False)
            fmt.GetNominalText().SetStr(nominal)
        assign(params, TextType=0, ArrowType1=2, ArrowType2=2, ArrowPos=2, TextPos=0)
        commit(obj)

    def angle(self, o, start, end, r, shelf, side, main, sub, remote=True):
        o = np.array(o, dtype=float)
        obj = self.sy.GetAngleDimensions().Add(self.sdk.constants.ksDrADimension)
        self.coords(
            obj,
            c=o,
            **{"1": o + 0.001 * vec(start), "2": o + 0.001 * vec(end), "3": o + r * vec((start + end) / 2)},
        )
        obj.SetDimensionType(
            self.sdk.constants.ksADMaxAngle if end - start > 90.00001 else self.sdk.constants.ksADMinAngle
        )
        params = self.label(obj, main, sub)
        assign(
            params,
            RemoteLine1=remote,
            RemoteLine2=remote,
            ArrowType1=2,
            ArrowType2=2,
            ArrowPos=2,
            TextType=2,
            TextBase=0,
            ShelfDirection=side,
        )
        self.coords(obj, **{"3": o + r * vec((start + end) / 2)})
        assign(obj, ShelfX=shelf[0] / self.scale, ShelfY=shelf[1] / self.scale)
        commit(obj)

    def diameter(self, p, r, angle, side, length):
        obj = self.sy.GetDiametralDimensions().Add()
        self.coords(obj, c=p)
        assign(obj, Radius=r / self.scale, Angle=angle, DimensionType=False)
        params = self.label(obj, "", "")
        self.sdk.IDimensionText(obj).SetSign(1)
        assign(
            params,
            TextType=2,
            TextBase=1,
            ShelfDirection=side,
            ShelfAngle=angle,
            ShelfLength=length,
            RemoteLine1=False,
            RemoteLine2=False,
            ArrowPos=2,
            ArrowType1=2,
            ArrowType2=2,
        )
        commit(obj)

    def leader(self, p, tip, side, main="", sub="", end="", *, extra_tips=()):
        obj = self.sy.GetLeaders().Add(self.sdk.constants.ksDrLeader)
        obj.SetArrowType(2)
        br = self.sdk.IBranchs(obj)
        assign(br, X0=p[0] / self.scale, Y0=p[1] / self.scale)
        for x, y in (tip, *extra_tips):
            br.AddBranchByPoint(-1, float(x / self.scale), float(y / self.scale))
        l = self.sdk.ILeader(obj)
        l.SetShelfDirection(side)
        if main:
            rich(self.sdk, l.GetTextOnShelf(), main, sub, end)
        commit(obj)


def create(app, path, source, sdk):
    # В Linux SDK v25 однобайтовый аргумент closed на стеке порой читается
    # как True при False. Передаём полный ноль, иначе теряются узлы и замыкается контур.
    set_nurbs = sdk.ksapi.INurbs_SetNurbsParams
    types = set_nurbs.argtypes
    d = app.GetDocuments().Add(sdk.constants.ksDocumentDrawing, False)
    if d is None:
        raise RuntimeError("Не удалось создать чертёж КОМПАС")
    set_nurbs.argtypes = [*types[:-1], ctypes.c_int32]
    try:
        doc = sdk.IKompasDocument2D(d)
        assign(
            sdk.IDocument2DSettings(doc.GetDocumentSettings()),
            AngleDimensionTextFormat=sdk.constants.ksDimTextFormatGDD,
            Accuracy=2,
            ShowTerminalZeros=False,
            DecimalDelimiterType=0,
        )
        sheet = d.GetLayoutSheets().GetItem(0)
        assign(sheet.GetFormat(), Format=1, VerticalOrientation=False)
        commit(sheet)
        a = SheetView(sdk, doc, 5.0, "Профили и приведённые каналы")
        draw_profiles(a, source)
        b = SheetView(sdk, doc, VELOCITY_SCALE, "Треугольники скоростей")
        draw_vectors(b, source)
        stamp = sheet.GetStamp()
        stamp.GetText(sdk.constants.ksStScale).SetStr("5:1")
        stamp.Update()
        if not d.SaveAs(str(path.resolve())):
            raise RuntimeError(f"КОМПАС не сохранил {path}")
    finally:
        set_nurbs.argtypes = types
        d.Close(sdk.constants.kdDoNotSaveChanges)


TITLES = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")
VECTOR_TITLES = ("Втулочное сечение", *TITLES[1:])
INDICES = ("вт", "ср", "п")
CENTERS = (172.0, 427.0, 682.0)
KEYS = ("root", "middle", "tip")
ROWS = ("СА2", "РК2")
PROFILE_Y = (514.0, 368.634)
SECTION_Y = (568.5, 438.2)
TITLE_Y = (579.7, 449.4)
# Общая горизонталь габаритных середин каналов на листе А1, мм по образцу КОМПАС.
CHANNEL_CENTER_Y = 229.741
CHANNEL_ARCS = 8


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mm(x, n=2):
    if n == 0:
        return f"{x:.0f}"
    return f"{x:.{n}f}".rstrip("0").rstrip(".").replace(".", ",")


def lower_tenth(length):
    """Десятые без округления вверх, с учётом погрешности пересчёта масштаба."""
    return math.floor(length * 10 + 1e-9) / 10


def rotor_chord_nominal(length):
    """Ручной лист оставляет нижнюю десятую. В остальных случаях работает авторазмер."""
    label = mm(lower_tenth(length), 1)
    return label if label != mm(length, 1) else None


def blade_counts(checks):
    """Число лопаток каждого венца должно совпадать на всех радиусах."""
    counts = {}
    for q in checks:
        row = q["Венец"]
        if row not in ROWS:
            continue
        z = int(q["Z"])
        if z <= 0 or counts.setdefault(row, z) != z:
            raise ValueError(f"{row}. Несогласованное число лопаток")
    if len(counts) != len(ROWS):
        raise ValueError("Нужны числа лопаток СА2 и РК2")
    return counts


class Source:
    def __init__(self, export):
        detail = export / "DXF/1TO1/Детали/stage2_profiles_channels.dxf"
        self.sp = ezdxf.readfile(detail).modelspace()
        self.csv = export / "CSV"
        by_radius = {
            r["Радиус"]: r for r in read_csv(self.csv / "stage_angles_by_radius.csv") if r["Ступень"] == "2"
        }
        self.rows = [by_radius[name] for name in ("Втулочный", "Средний", "Периферийный")]
        self.counts = blade_counts(read_csv(self.csv / "profile_checks.csv"))
        radial = {
            float(r["mass_fraction"]): r
            for r in read_csv(self.csv / "radial_sections.csv")
            if r["Ступень"] == "2"
        }
        self.flow_angles = [
            float(radial[f][k])
            for f in (0.0, 0.5, 1.0)
            for k in ("in_alpha", "in_beta", "out_alpha", "out_beta")
        ]
        self.velocity = {
            (q["section"], q["station"], q["vertex"]): np.array([float(q["x_mm"]), float(q["y_mm"])])
            for q in read_csv(self.csv / "triangles/common_origin_vertices.csv")
        }
        dims = {(q["row"], q["section"]): q for q in read_csv(self.csv / "blade_dimensions.csv")}
        self.dimensions = [dims[row, key] for key in KEYS for row in ROWS]
        self.rho = [mm(float(dims["СА2", key]["reaction"]), 3) for key in KEYS]
        self.add_construction()

    def vector_angles(self, key, station):
        return tuple(velocity_angle(self.velocity[key, station, name], station) for name in ("C", "W"))

    def add_construction(self):
        """Достраиваем окружности и оси в памяти в координатах пар из файла деталей."""
        for col, (_, key, _) in enumerate(CAD_SECTIONS):
            channels = []
            for rotor, (row, tag) in enumerate(CAD_VENETS):
                idx = 2 * col + rotor
                main, _ = self.group("SPLINE", "CAMBER", 2, idx)
                front = main.control_points[0, :2]
                dims = self.dimensions[idx]
                for name, layer in (
                    ("in", "PROFILE_EDGES"),
                    ("out", "PROFILE_EDGES"),
                    ("max", "PROFILE_DMAX"),
                ):
                    offset = [float(dims[f"{name}_{axis}_mm"]) for axis in ("dx", "dy")]
                    self.sp.add_circle(
                        front + offset, float(dims[f"{name}_r_mm"]), dxfattribs={"layer": layer}
                    )

                data = np.loadtxt(
                    self.csv / "profiles" / f"{tag}_{key}_circles.csv", delimiter=",", skiprows=1
                )
                centers = blade_sheet_coordinates(data[:, :2], row)
                distance, diameter, reduced = data[:, 2:].T
                sample = channel_samples(distance)
                circles = self.group("CIRCLE", "CIRCLES", CHANNEL_ARCS, idx)
                centers += np.asarray(circles[0].dxf.center)[:2] - centers[0]
                near(centers[sample], [tuple(q.dxf.center)[:2] for q in circles])
                near(diameter[sample], [2 * q.dxf.radius for q in circles])
                self.sp.add_lwpolyline(centers, dxfattribs={"layer": "AXIS"})
                channels.append((centers, diameter, reduced, distance, sample))
            add_reduced_channels(self.sp, channels, CENTERS[col], CHANNEL_CENTER_Y, 1.0)

    def splines(self, index):
        for layer in ("SUCTION", "PRESSURE", "NEIGHBOR_SUCTION", "NEIGHBOR_PRESSURE", "CAMBER"):
            yield from self.group("SPLINE", layer, 2 if layer == "CAMBER" else 1, index)

    def group(self, kind, layer, count, index, total=6):
        # В каждой колонке сначала СА2, потом РК2.
        result = self.sp.query(kind + f'[layer=="{layer}"]')
        if len(result) != count * total:
            raise ValueError(f"Проверить слой {layer} в геометрии профилей и каналов")
        return result[count * index : count * (index + 1)]


def unit(v):
    return v / np.linalg.norm(v)


def profile_offset(source, idx):
    # Центрируем по общей рамке обеих лопаток и кругов канала, независимо от сдвига в DXF.
    points = [curve.control_points[[0, -1], :2] for curve in source.splines(idx)]
    for q in source.group("CIRCLE", "CIRCLES", 8, idx):
        center = np.asarray(q.dxf.center)[:2]
        points.append([center - q.dxf.radius, center + q.dxf.radius])
    xy = np.vstack(points)
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    col, rotor = divmod(idx, 2)
    return np.array([CENTERS[col], PROFILE_Y[rotor]]) / 5 - center


def pair_guides(source, idx):
    """Отрезки в координатах DXF. Фронты касаются окружностей кромок обеих лопаток."""
    main, other = source.group("SPLINE", "CAMBER", 2, idx)
    step = other.control_points[0, 0] - main.control_points[0, 0]
    le, te = source.group("CIRCLE", "PROFILE_EDGES", 2, idx)
    # Входная окружность взята у основной лопатки, выходная — у соседней.
    for circle, dx, sign in ((le, step, 1), (te, -step, -1)):
        x, y, _ = circle.dxf.center
        y += sign * circle.dxf.radius
        left, right = sorted((x, x + dx))
        yield np.array([[left - 1, y], [right + 1, y]])

    if idx < len(CAD_VENETS):
        # У втулки в DXF уже выбраны правый профиль СА2 и левый РК2.
        for line in source.group("LINE", TANGENTS, SUCTION_TANGENT_COUNT + 4, idx, len(CAD_VENETS)):
            yield np.array([line.dxf.start, line.dxf.end])[:, :2]


def draw_pair(a, source, col, rotor):
    idx = 2 * col + rotor
    cy = PROFILE_Y[rotor]
    row = source.rows[col]
    ind = INDICES[col]
    offset = profile_offset(source, idx)

    def paper(xy):
        return (np.asarray(xy)[..., :2] + offset) * a.scale

    for layer, count in (("CIRCLES", 8), ("PROFILE_EDGES", 2), ("PROFILE_DMAX", 1)):
        for circle in source.group("CIRCLE", layer, count, idx):
            a.circle(paper(circle.dxf.center), circle.dxf.radius * a.scale)
    for curve in source.splines(idx):
        a.spline(paper(curve.control_points), curve)
    (axis,) = source.group("LWPOLYLINE", "AXIS", 1, idx)
    a.poly(paper(axis.get_points("xy")), 3)

    main, other = source.group("SPLINE", "CAMBER", 2, idx)
    front, rear = paper(main.control_points[[0, -1]])
    inlet, tail = paper(other.control_points[[0, -1]])
    chord = rear - front
    normal = unit(chord[::-1]) * [1, -1] * (-1 if rotor else 1)
    gamma = math.degrees(math.atan2(-chord[1], abs(chord[0])))
    a.line(front, rear)
    for segment in pair_guides(source, idx):
        a.line(*paper(segment))
    nominal = rotor_chord_nominal(np.linalg.norm(chord) / a.scale) if rotor else None
    a.dim(front, rear, (front + rear) / 2 + normal * 12, 0, "b", ind, nominal=nominal)
    a.dim(rear, tail, (rear + tail) / 2 - [0, 17 if rotor else 14], 1, "t", ind)
    le, te = source.group("CIRCLE", "PROFILE_EDGES", 2, idx)
    c1, c2 = paper(le.dxf.center), paper(te.dxf.center)
    r1, r2 = le.dxf.radius * a.scale, te.dxf.radius * a.scale
    top = c1 + [0, r1] + ([0, 0] if rotor else inlet - front)
    bottom = c2 - [0, r2] + (rear - tail if rotor else [0, 0])
    right = max(top[0], bottom[0]) + (30 if rotor else 20)
    a.dim(top, bottom, [right, cy], 2, "b", "а." + ind)
    a.diameter(c1, r1, 55 if rotor else 106, 1 if rotor else -1, 17)
    a.diameter(c2, r2, 245 if rotor else 296, -1 if rotor else 1, 16)

    # Углы профилей и треугольников берём из одних и тех же векторов.
    alpha1, beta1 = source.vector_angles(KEYS[col], "inlet")
    # Оба выходных размера имеют вершину в выходном конце средней линии.
    if rotor:
        _, beta2 = source.vector_angles(KEYS[col], "outlet")
        a.angle(inlet, 0, beta1, 18, [inlet[0] - 11, cy + 55], -1, "β", "1." + ind)
        a.angle(rear, -beta2, 0, 14, rear + [36, 10], 1, "β", "2." + ind)
        a.angle(rear, -gamma, 0, 23, rear + [36, -12], 1, "γ", ind)
    else:
        alpha0 = float(row["α₀, °"])
        a.angle(inlet, 180 - alpha0, 180, 16, inlet + [8, 27], 1, "α", "0." + ind)
        a.angle(rear, 180, 180 + alpha1, 15, rear + [-23, 9], -1, "α", "1." + ind)
        a.angle(rear, 180, 180 + gamma, 25, rear + [-29, -14], -1, "γ", ind)


def profile_labels(source):
    """Положение на листе и фрагменты надписей с нижними индексами КОМПАС."""
    for rotor, row in enumerate(ROWS):
        name = ("Сопловой аппарат", "Рабочее колесо")[rotor]
        yield (CENTERS[1], TITLE_Y[rotor]), (name + " (Z", row[:2].lower(), f" = {source.counts[row]})")
        for col, cx in enumerate(CENTERS):
            data = source.rows[col]
            radius = mm(float(data[("r₁, мм", "r₂, мм")[rotor]]))
            reaction = "" if rotor else "    ρ=" + source.rho[col]
            yield (
                (cx, SECTION_Y[rotor]),
                (TITLES[col] + " R", ("вт", "ср", "пер")[col], f"={radius} мм{reaction}"),
            )


def draw_profiles(a, source):
    for point, parts in profile_labels(source):
        a.text(point, *parts)
    for col, cx in enumerate(CENTERS):
        for rotor in (0, 1):
            draw_pair(a, source, col, rotor)
        draw_channel(a, source, col, cx)


def draw_channel(a, source, col, cx):
    """Центрируем габариты СА и РК независимо, сохраняя геометрию каждого канала."""
    (axis,) = source.group("LINE", "AXIS", 1, col, 3)
    arcs = source.group("ARC", "CIRCLES", 2 * CHANNEL_ARCS, col, 3)
    outlines = source.group("LWPOLYLINE", "CHORD", 2, col, 3)
    center = np.array([cx, CHANNEL_CENTER_Y])
    half_height = 0.0
    # В DXF сначала идут дуги СА, затем РК. У обеих огибающих тот же порядок.
    for i, outline in enumerate(outlines):
        half = arcs[i * CHANNEL_ARCS : (i + 1) * CHANNEL_ARCS]
        low = min(arc.dxf.center.y - arc.dxf.radius for arc in half)
        high = max(arc.dxf.center.y + arc.dxf.radius for arc in half)
        half_height = max(half_height, (high - low) * a.scale / 2)
        origin = np.array([axis.dxf.start.x, (low + high) / 2])
        for arc in half:
            point = (np.asarray(arc.dxf.center)[:2] - origin) * a.scale + center
            a.arc(point, arc.dxf.radius * a.scale, arc.dxf.start_angle, arc.dxf.end_angle)
        a.poly((np.asarray(outline.get_points("xy")) - origin) * a.scale + center, 2)

    extension = np.array([0, half_height + 3])
    a.line(center - extension, center + extension, 3)
    for sign, label in [(-1, "СА"), (1, "РК")]:
        a.text((cx + sign * 35, 231), label)


def velocity_scale_label(scale):
    """Координаты векторов заданы в м/с, масштаб вида даёт длину на бумаге в мм."""
    return f"Масштаб {mm(scale, 6)} мм/(м/с)"


def draw_vectors(b, source):
    b.text((CENTERS[1], 161), velocity_scale_label(b.scale))
    for col, key in enumerate(KEYS):
        o = np.array([CENTERS[col] + 20, 133.0])
        b.text(o + [0, 15], VECTOR_TITLES[col])
        b.line(o - [64, 0], o + [41, 0])
        suffix = INDICES[col]
        for station, k in (("inlet", 1), ("outlet", 2)):
            C, W = (o + b.scale * source.velocity[key, station, name] for name in ("C", "W"))
            for x, y, sym in ((o, C, "C"), (o, W, "W"), (W, C, "u")):
                b.line(x, y)
                b.leader(y - 4 * unit(y - x), y, 0)
                val = mm(np.linalg.norm(y - x) / b.scale, 1)
                if sym == "C" and k == 1:
                    shelf = o + [-98, -18]
                    side = -1
                    f = 0.84
                elif sym == "W" and k == 2:
                    shelf = o + [60, -19]
                    side = 1
                    f = 0.68
                else:
                    dx = {
                        "u1": -91,
                        "W1": (-30, -16, -5.5)[col],
                        "C2": (-1.5, -9.013, -1.5)[col],
                        "u2": 54,
                    }[sym + str(k)]
                    shelf = np.array([o[0] + dx, 64.0])
                    side = 1 if dx > 0 or sym == "C" else -1
                    f = {"C": 0.74, "W": 0.72, "u": 0.5}[sym]
                b.leader(shelf, x + (y - x) * f, side, sym, str(k), "=" + val + " м/с")
            alpha, beta = source.vector_angles(key, station)
            # Полки входных углов выносим выше линий векторов.
            if k == 1:
                b.angle(o, 180, 180 + alpha, 58, o + [-81, 3], -1, "α", "1." + suffix, False)
                b.angle(o, 180, 180 + beta, 25, o + [-37, 3], -1, "β", "1." + suffix, False)
            else:
                b.angle(o, -alpha, 0, 17, o + [8, (-46, -41, -38)[col]], 1, "α", "2." + suffix, False)
                b.angle(o, -beta, 0, 36, o + [49, 3], 1, "β", "2." + suffix, False)


def verify_channels(g, source, scale):
    """Проверяем центровку и перенос каждой огибающей по сохранённому листу."""
    arcs = g.GetArcs()
    polylines = g.GetPolyLines2D()
    for col, cx in enumerate(CENTERS):
        originals = source.group("ARC", "CIRCLES", 2 * CHANNEL_ARCS, col, 3)
        outlines = source.group("LWPOLYLINE", "CHORD", 2, col, 3)
        for side, outline in enumerate(outlines):
            start = (2 * col + side) * CHANNEL_ARCS
            half = [arcs.GetArc(start + i) for i in range(CHANNEL_ARCS)]
            low = min(arc.GetYc() - arc.GetRadius() for arc in half)
            high = max(arc.GetYc() + arc.GetRadius() for arc in half)
            near((low + high) * scale / 2, CHANNEL_CENTER_Y)
            original = originals[side * CHANNEL_ARCS : (side + 1) * CHANNEL_ARCS]
            near([arc.GetRadius() for arc in half], [arc.dxf.radius for arc in original])
            near([arc.GetXc() * scale for arc in half], np.full(CHANNEL_ARCS, cx))
            # Две первые полилинии каждой колонки — оси каналов между профилями.
            saved = polylines.GetPolyLine2D(4 * col + 2 + side)
            points = np.reshape(saved.GetPoints(), (-1, 2))
            anchor = np.array([half[0].GetXc(), half[0].GetYc()])
            reference = np.asarray(original[0].dxf.center)[:2]
            near(points - anchor, np.asarray(outline.get_points("xy")) - reference)
            near(
                [arc.GetYc() - anchor[1] for arc in half],
                [arc.dxf.center.y - reference[1] for arc in original],
            )


def check_line(sdk, line, *, index_height=INDEX_HEIGHT_MM):
    """КОМПАС может изменить шрифт при сохранении, в том числе у индексов."""
    parts = []
    for item in line.GetTextItems():
        value = item.GetStr()
        if not value:
            continue
        font = sdk.ITextFont(item)
        height = index_height if item.GetItemType() == sdk.constants.ksTItLowerDeviation else TEXT_HEIGHT_MM
        if not font.IsItalic() or not math.isclose(font.GetHeight(), height, abs_tol=1e-6):
            raise ValueError(f"Ожидался наклонный шрифт {height:g} мм в «{value}»")
        parts.append(value)
    return "".join(parts)


def check_annotations(sdk, view, expected):
    texts = sdk.IDrawingContainer(view).GetDrawingTexts()
    actual = [
        check_line(sdk, sdk.IText(texts.GetDrawingText(i)).GetTextLine(0)) for i in range(texts.GetCount())
    ]
    if sorted(actual) != sorted(expected):
        raise ValueError(f"Проверить подписи вида «{view.GetName()}»")


def verify(app, path, source, sdk):
    """Проверяем именно заново открытый CDW. SDK может изменить параметры при Update."""
    document = app.GetDocuments().Open(str(path), False, True)
    if document is None:
        raise RuntimeError("Не удалось открыть сохранённый CDW")
    try:
        sheets = document.GetLayoutSheets()
        fmt = sheets.GetItem(0).GetFormat()
        if sheets.GetCount() != 1 or fmt.GetFormat() != 1 or fmt.IsVerticalOrientation():
            raise ValueError("Ожидался один горизонтальный лист А1")
        views = sdk.IKompasDocument2D(document).GetViewsAndLayersManager().GetViews()
        if views.GetCount() != 3:
            raise ValueError("Ожидалось два вида помимо системного")
        profiles, vectors = views.GetView(1), views.GetView(2)
        near([profiles.GetScale(), vectors.GetScale()], [5.0, VELOCITY_SCALE])
        g = sdk.IDrawingContainer(profiles)
        p = sdk.ISymbols2DContainer(profiles)
        v = sdk.ISymbols2DContainer(vectors)
        counts = [
            g.GetCircles(),
            g.GetArcs(),
            g.GetPolyLines2D(),
            g.GetDrawingTexts(),
            sdk.IDrawingContainer(vectors).GetLineSegments(),
            v.GetLeaders(),
        ]
        if [q.GetCount() for q in counts] != [66, 48, 12, 14, 21, 36]:
            raise ValueError("Изменился состав профилей, каналов или треугольников скоростей")

        verify_channels(g, source, profiles.GetScale())
        annotations = ["".join(parts) for _, parts in profile_labels(source)]
        check_annotations(sdk, profiles, annotations + ["СА", "РК"] * len(CENTERS))
        check_annotations(sdk, vectors, [velocity_scale_label(vectors.GetScale()), *VECTOR_TITLES])
        leaders = v.GetLeaders()
        for i in range(leaders.GetCount()):
            shelf = sdk.ILeader(leaders.GetLeader(i)).GetTextOnShelf()
            for j in range(shelf.GetCount()):
                check_line(sdk, shelf.GetTextLine(j))

        curves = g.GetNurbses()
        if curves.GetCount() != 36:
            raise ValueError("Не все 36 кривых профилей переданы в КОМПАС")
        segments = g.GetLineSegments()
        segment_index = 0
        lines, diameters, profile_angles = [], [], []
        for idx in range(6):
            col, rotor = divmod(idx, 2)
            offset = profile_offset(source, idx)
            segment_index += 1  # Хорда
            for expected in pair_guides(source, idx):
                line = segments.GetLineSegment(segment_index)
                near([[line.GetX1(), line.GetY1()], [line.GetX2(), line.GetY2()]], expected + offset)
                if line.GetStyle() != 2:
                    raise ValueError("Фронты и касательные должны быть тонкими линиями")
                segment_index += 1
            if rotor:
                segment_index += 1  # Ось приведённого канала
            cambers = []
            for i, curve in enumerate(source.splines(idx)):
                obj = curves.GetNurbs(6 * idx + i)
                ok, points, weights, knots = obj.GetNurbsParams([], [], [])
                if not ok or obj.IsClosed() or obj.IsPeriodic() or obj.GetDegree() != curve.dxf.degree + 1:
                    raise ValueError(f"Некорректный сплайн {idx + 1}, {curve.dxf.layer}")
                coordinates = np.reshape(points, (-1, 2))
                near(coordinates, curve.control_points[:, :2] + offset)
                if curve.dxf.layer == "CAMBER":
                    cambers.append(coordinates)
                near(weights, list(curve.weights) or np.ones(len(curve.control_points)))
                near(knots, normalized_knots(curve))
            dims = source.dimensions[idx]
            lines.extend(float(dims[key]) for key in ("chord_mm", "pitch_mm", "width_mm"))
            diameters.extend(2 * q.dxf.radius for q in source.group("CIRCLE", "PROFILE_EDGES", 2, idx))
            row = source.rows[col]
            tags = ("β₁л, °", "β₂л, °") if rotor else ("α₀л, °", "α₁л, °")
            main, other = cambers
            for k, point in enumerate((other[0], main[-1], main[-1])):
                dimension = p.GetAngleDimensions().GetAngleDimension(3 * idx + k)
                near([dimension.GetXc(), dimension.GetYc()], point)
            # Концевые касательные незамкнутого B-сплайна идут вдоль крайних рёбер.
            sign = 1 if rotor else -1
            for tag, tangent in zip(tags, (other[0] - other[1], main[-1] - main[-2]), strict=True):
                angle = math.degrees(math.atan2(abs(tangent[1]), sign * tangent[0]))
                near(angle, float(row[tag]))
            tags = ("β₁, °", "β₂, °") if rotor else ("α₀, °", "α₁, °")
            profile_angles.extend(
                [
                    float(row[tags[0]]),
                    float(row[tags[1]]),
                    float(dims["gamma_deg"]),
                ]
            )
        if segment_index != segments.GetCount():
            raise ValueError("Неверное количество линий построения на листе")
        check_dims(sdk, p.GetLineDimensions(), lines)
        check_dims(sdk, p.GetDiametralDimensions(), diameters)
        check_dims(sdk, p.GetAngleDimensions(), profile_angles, "ααγββγ" * 3)
        check_dims(sdk, v.GetAngleDimensions(), source.flow_angles, "αβαβ" * 3)
    finally:
        document.Close(sdk.constants.kdDoNotSaveChanges)


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-7, equal_nan=False)


def check_dims(sdk, collection, expected, symbols=""):
    if collection.GetCount() != len(expected):
        raise ValueError("Изменилось количество размеров на листе")
    if symbols:
        get_item = collection.GetAngleDimension
    elif isinstance(collection, sdk.ILineDimensions):
        get_item = collection.GetLineDimension
    else:
        get_item = collection.GetDiametralDimension
    for i, value in enumerate(expected):
        text = sdk.IDimensionText(get_item(i))
        nominal = None
        if isinstance(collection, sdk.ILineDimensions):
            if i % 6 == 3:  # b, t, bа сначала СА, затем РК.
                nominal = rotor_chord_nominal(value)
            label = nominal or mm(value, 1)
            if text.GetNominalText().GetStr() != label:
                raise ValueError(f"Изменилась подпись линейного размера {i + 1}, ожидается {label}")
        if nominal is None and not text.IsAutoNominalValue():
            raise ValueError("Размер без автоматического значения")
        check_line(sdk, text.GetPrefix(), index_height=DIM_INDEX_HEIGHT_MM)
        check_line(sdk, text.GetNominalText())
        if symbols and ("л" in text.GetPrefix().GetStr() or not text.GetPrefix().GetStr().startswith(symbols[i] + "$")):
            raise ValueError("Допустимы только углы α, β и γ")
        # Точность подписи угла на чертеже 0,01°. CSV вершин и углов округляются отдельно.
        np.testing.assert_allclose(
            text.GetNominalValue(), value, rtol=0.0, atol=0.005 if symbols else 1.0e-7, equal_nan=False
        )


def preview(app, bin_dir, path):
    """Растр для просмотра получаем из уже проверенного документа КОМПАС."""
    if not shutil.which("pdftoppm") or not (bin_dir / "libPdf2d.so").is_file():
        return None
    pdf = path.with_suffix(".pdf")
    converter = app.GetConverterByPath(str(bin_dir / "libPdf2d.so"))
    if not converter or not converter.Convert(str(path), str(pdf), 0, False):
        raise RuntimeError("КОМПАС не создал PDF для предпросмотра")
    subprocess.run(
        ["pdftoppm", "-scale-to", "3600", "-singlefile", "-png", pdf, path.with_suffix("")],
        check=True,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    return path.with_suffix(".png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "export",
        help="Каталог выгрузки основного расчёта",
    )
    parser.add_argument("--if-available", action="store_true", help="Пропустить CDW, если не установлен SDK")
    args = parser.parse_args()

    installation = load_sdk(optional=args.if_available)
    if installation is None:
        print("CDW не обновлён. Для него нужен Linux с SDK КОМПАС-3D.")
        return
    sdk, bin_dir = installation

    export_sheet(args.export.resolve(), sdk, bin_dir)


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
            commit(
                assign(obj, **{k: v / scale for k, v in attrs.items()})
            )

        labels = sdk.IDrawingContainer(profiles).GetDrawingTexts()
        for i, y in enumerate((581, 572, 572, 572, 438, 428, 428, 428)):
            move(labels.GetDrawingText(i), Y=y)
        for i, x in enumerate(CENTERS):
            move(labels.GetDrawingText(8 + 2 * i), X=x - 44)
            move(labels.GetDrawingText(9 + 2 * i), X=x + 44)
        for i, x in ((2, 296), (8, 541)):
            move(symbols.GetLineDimensions().GetLineDimension(i), X3=x)
        chord = symbols.GetLineDimensions().GetLineDimension(15)
        move(chord, Y3=chord.GetY3() * scale - 5)
        for i in (2, 6, 10):
            diameter = symbols.GetDiametralDimensions().GetDiametralDimension(i)
            sdk.IDimensionParams(diameter).SetShelfAngle(80.0)
            commit(assign(diameter, Angle=80.0))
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
            assign(dim, X3=dim.GetX3(), Y3=dim.GetY3())
            move(dim, ShelfX=x, ShelfY=y)
        scale = vectors.GetScale()
        labels = sdk.IDrawingContainer(vectors).GetDrawingTexts()
        move(labels.GetDrawingText(0), Y=150)
        leaders = sdk.ISymbols2DContainer(vectors).GetLeaders()
        for col, cx in enumerate(CENTERS):
            move(labels.GetDrawingText(1 + col), Y=142)
            for i, x, y in ((1, -83, 122), (9, 81, 123)):
                leader = leaders.GetLeader(col * 12 + i)
                assign(sdk.IBranchs(leader), X0=(cx + x) / scale, Y0=y / scale)
                commit(leader)
        if not doc.Save():
            raise RuntimeError(path)
    finally:
        doc.Close(sdk.constants.kdDoNotSaveChanges)


def export_sheet(root, sdk, bin_dir):
    """Проверяет временный лист до замены CDW в каталоге выгрузки."""
    source = Source(root)
    target = root / "CDW" / "Лопатки.cdw"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        with kompas_session(sdk, bin_dir) as app:
            if app.GetDocuments().GetItemByFilePath(str(target)) is not None:
                raise RuntimeError(
                    f"Открыт выходной файл {target}. Закройте его и повторите ячейку экспорта."
                )
            create(app, path, source, sdk)
            if source.counts == {"СА2": 34, "РК2": 43}:
                place_labels(app, path, sdk)
            verify(app, path, source, sdk)
            image = preview(app, bin_dir, path)
        path.replace(target)
        print("Проверен export/CDW/Лопатки.cdw — А1, 36 сплайнов, 60 размеров, угол атаки не показан.")
        if image:
            (root / "PNG").mkdir(exist_ok=True)
            image.replace(root / "PNG" / "blades_A1.png")
            folder = root / "PDF" / "Основной"
            folder.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".pdf").replace(folder / "Лопатки.pdf")
            print("Предпросмотр — export/PNG/blades_A1.png")
        else:
            print("Предпросмотр пропущен. Для него нужны pdftoppm и конвертер PDF КОМПАС.")


if __name__ == "__main__":
    main()
