"""Лист «Блиск» А1 по модели РК2, с редактируемыми видами и таблицами КОМПАС."""

import argparse
import ctypes
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.affinity import translate

from ..dxf.profiles import CAD_SECTIONS
from .blades import (
    SheetView,
    assign,
    commit,
    lower_tenth,
    mm,
    near,
    normalized_knots,
    preview,
    rich,
    vec,
)
from .blisk_axial import drawing_sections, read_axial, rim_corners
from .blisk_model import Arc, document, hatch_polygons, read_wheel, views
from .runtime import kompas_session, load_sdk

PROJECT = Path(__file__).resolve().parents[2]
MODEL = PROJECT / "blueprints" / "Блиск РК2.m3d"
LONGITUDINAL = MODEL.with_name("Продольник.cdw")
DETAILS = Path("DXF/1TO1/Детали")
MERIDIONAL = DETAILS / "Проточная часть/meridional_2d.dxf"
SECTIONS = ("I", "II", "III")
SECTION_SPAN = (-48.0, 38.0)  # От начала выносной линии до правой полки, мм листа.
MAIN_SCALE = 2.5
DETAIL_SCALE = 5.0
PROFILE_SCALE = 10.0
ROUGHNESS = "Ra 1,6"
HOLE_ROUGHNESS = "0,4"
NOTES_ORIGIN = (661.0, 218.0)
NOTES_STEP = 11.0


def hole_label(w):
    return f"{len(w.holes)} отв. ⌀{mm(2 * w.hole_radius)} H7*"


class View(SheetView):
    """Начало в указанной точке листа. Все отступы для надписей в мм бумаги."""

    def __init__(self, sdk, doc, scale, name, x, y):
        super().__init__(sdk, doc, scale, name)
        if x or y:
            commit(assign(self.v, X=x, Y=y))

    def title(self, x, y, label, height=8.0, align=1):
        obj = self.coords(self.g.GetDrawingTexts().Add(), **{"": (x, y)})
        obj.SetAllocation(align)
        txt = self.sdk.IText(obj)
        txt.SetStr(label)
        line = txt.GetTextLine(0)
        assign(self.sdk.ITextFont(line.GetTextItem(0)), FontName="GOST Type AU", Height=height, Italic=True)
        line.Add().SetStr("")
        commit(obj)

    def requirements(self, rows):
        """Одно поле КОМПАС с переносами и отступами исходного листа."""
        obj = self.coords(self.g.GetDrawingTexts().Add(), **{"": NOTES_ORIGIN})
        obj.SetAllocation(0)
        text = self.sdk.IText(obj)
        for i, row in enumerate(rows):
            line = text.GetTextLine(0) if i == 0 and text.GetCount() else text.Add()
            rich(self.sdk, line, row)
            line.SetStep(NOTES_STEP)
        commit(obj)

    def path(self, xy, style=1):
        if len(xy) == 2:
            self.line(*xy, style)
        else:
            self.poly(xy, style)

    def arc(self, center, radius, start, end, style=1):
        obj = self.coords(self.g.GetArcs().Add(), c=center)
        commit(
            assign(obj, Radius=radius / self.scale, Angle1=start, Angle2=end, Direction=False, Style=style)
        )

    def section(self, cut, center):
        for area in cut.areas:
            outline = self.g.GetPolyLines2D().Add()
            outline.SetPoints((np.asarray(area.exterior.coords)[:-1] - center).ravel().tolist())
            commit(assign(outline, Closed=True, Style=2))
            hatch = self.g.GetHatches().Add()
            if not self.sdk.IBoundariesObject(hatch).AddBoundaries([outline], True):
                raise ValueError("Не создана граница штриховки")
            assign(self.sdk.IHatchParam(hatch), Style=0, Step=3.5, HatchAngle=45.0)
            commit(hatch)
        for xy in cut.paths:
            self.path((xy - center) * self.scale)
        for arc in cut.arcs:
            self.arc((arc.center - center) * self.scale, arc.radius * self.scale, arc.start, arc.end)

    def diameter_at_axis(self, point, x, overrun, *, round_down=False):
        # У размера с обрывом КОМПАС не вычисляет номинал по короткому отрезку.
        obj = self.sy.GetBreakLineDimensions().Add()
        self.coords(obj, **{"1": point, "2": (x, point[1]), "3": (x, -overrun)})
        self.label(obj, "", "")
        diameter = 2 * point[1] / self.scale
        assign(
            self.sdk.IDimensionText(obj),
            Sign=1,
            Accuracy=1,
            AutoNominalValue=False,
            NominalValue=lower_tenth(diameter) if round_down else diameter,
        )
        commit(obj)

    def radial(self, radius, start, end, angle, length):
        """Радиальный размер дуги вида спереди с горизонтальной полкой."""
        obj = self.sy.GetRadialDimensions().Add()
        assign(obj, Xc=0.0, Yc=0.0, Radius=radius, Angle=angle, DimensionType=True)
        # Заменяем ветвь полной окружности на дугу, иначе линия на PDF удваивается.
        obj.AddBranchByArcParam(True, 0.0, 0.0, float(radius), start, end, True)
        obj.DeleteBranch(0)
        assign(
            self.label(obj, "", ""),
            RemoteLine1=True, RemoteLine2=False, ArrowType1=2, ArrowType2=2, ArrowPos=2,
            TextType=2, TextBase=0, ShelfDirection=-1,
        )
        x, y = (radius + length / self.scale) * vec(angle)
        assign(obj, ShelfX=x, ShelfY=y)
        self.sdk.IDimensionText(obj).SetSign(3)
        commit(obj)

    def hole_roughness(self, radius):
        mark = self.sy.GetRoughs().Add()
        assign(mark, ShelfX=2.66725526, ShelfY=-radius, Angle=90.0)
        params = self.sdk.IRoughParams(mark)
        params.SetSignType(0)
        params.GetTrendText().SetStr("Ra")
        params.GetRoughParamText().SetStr(HOLE_ROUGHNESS)
        commit(mark)

    def callout(self, point, shelf, label, side=1):
        self.leader(shelf, point, side, label)

    def table(self, x, y, data, width, row_height, merges=()):
        c = self.sdk.constants
        obj = self.sy.GetDrawingTables().Add(len(data), len(data[0]), row_height, width, c.ksTTLNotCreate)
        assign(obj, X=x, Y=y)
        grid = self.sdk.ITable(obj)
        for cells in merges:
            if not grid.GetRange(*cells).CombineCells():
                raise RuntimeError(f"Ошибка объединения ячеек {cells}")
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                if not value:
                    continue
                txt = self.sdk.IText(grid.GetCell(i, j).GetText())
                txt.SetStr(value)
                line = txt.GetTextLine(0)
                line.SetAlign(c.ksAlignCenter)
                for item in line.GetTextItems():
                    assign(self.sdk.ITextFont(item), FontName="GOST Type AU", Height=4.0, Italic=True)
        commit(obj)


def detail_centers(w):
    ends = np.vstack(w.section.paths)[:, 0]
    axis = (ends.min() + ends.max()) / 2
    hub = w.pitch if len(w.holes) else (w.rings[1] + w.rings[2]) / 2
    return ((np.array([axis, hub]), 20.5), (np.array([axis, w.rings[3] + 1.8]), 14.5))


def draw_main(a, w, section):
    scale = a.scale
    a.section(section, np.zeros(2))
    a.line((-108, 0), (110, 0), 3)
    if len(w.holes):
        a.line((-48, w.pitch * scale), (57, w.pitch * scale), 3)
    for i, (name, profile) in enumerate(zip(SECTIONS, w.profiles)):
        y = profile.radius * scale
        # Непрерывная тонкая линия через перо до начала правой полки.
        a.line((SECTION_SPAN[0], y), (SECTION_SPAN[1], y))
        # Полки линии сечения и стрелки направления взгляда.
        for sign in (-1, 1):
            x = sign * 44
            a.line((x - 6, y), (x + 6, y), 1)
            a.leader((x, y + 11), (x, y), sign)
            a.title(x + sign * 6, y + 7, name, 6.0)
        a.diameter_at_axis((SECTION_SPAN[0], y), -102 + 14 * i, 47 - i * 9, round_down=i == 0)
    for idx, (center, radius) in enumerate(detail_centers(w)):
        a.circle(center * scale, radius * scale)
        angle = -42 if idx == 0 else 5
        p = center * scale + radius * scale * vec(angle)
        shelf = p + 27 * vec(angle)
        a.line(p, shelf)
        a.line(shelf, shelf + [15, 0])
        a.title(shelf[0] + 7, shelf[1] + 4, "АБ"[idx])
    pts = np.vstack(w.section.paths)
    left, right = pts[:, 0].min(), pts[:, 0].max()
    # Справочные диаметры ступицы по видимым окружностям переднего торца.
    for i, r in enumerate(w.rings[:3]):
        start = pts[np.argmin(abs(pts[:, 1] - r))]
        a.diameter_at_axis((start[0] * scale, r * scale), -36 - 12 * i, 9 + i * 6, round_down=i == 0)
    left_arcs, right_arcs = w.section.hub_corners()
    a.dim(
        (left * scale, left_arcs[0].center[1] * scale),
        (right * scale, right_arcs[0].center[1] * scale),
        (0, -23),
        1,
        "",
        "",
        accuracy=0,
    )
    a.title(0, 298, "Осевое сечение", 8.0)


def draw_holes(a, w):
    s = a.scale
    a.arc((0, 0), w.pitch * s, 87.0, 183.0, 3)
    for x, y in w.holes:
        if x > 1e-5 or y < -1e-5:
            continue
        p = np.array([x, y]) * s
        if abs(x) < 1e-5:
            a.arc(p, w.hole_radius * s, 90.0, 270.0)
        elif abs(y) < 1e-5:
            a.arc(p, w.hole_radius * s, 0.0, 180.0)
        else:
            obj = a.coords(a.g.GetCircles().Add(), c=p)
            commit(assign(obj, Radius=w.hole_radius, Style=1))
            delta = p / np.linalg.norm(p) * (w.hole_radius * s + 5)
            a.line(p - delta, p + delta, 3)
    middle = next(p for p in w.holes if p[0] < -1e-5 and p[1] > 1e-5)
    a.callout(
        middle * (1 + w.hole_radius / w.pitch) * s,
        (-106, 101),
        hole_label(w),
        -1,
    )


def draw_front(a, w):
    s = a.scale
    rings = w.rings[:-1] if w.tips else w.rings
    for ring in rings:
        a.arc((0, 0), ring * s, 90.0, 180.0)
    for arc in w.tips:
        start, end = max(90.0, arc.start), min(180.0, arc.end)
        if start < end:
            a.arc((0, 0), arc.radius * s, start, end)
    for xy in w.front:
        a.path(xy * s)
    if len(w.holes):
        draw_holes(a, w)
    a.line((-w.tip * s - 10, 0), (12, 0), 3)
    a.line((0, -13), (0, w.tip * s + 12), 3)
    a.radial(w.rings[3], 90.0, 180.0, 165.29212608, 30.94282568)
    if len(w.holes):
        a.radial(w.pitch, 87.0, 183.0, 107.85782161, 36.10971997)
    angle = 124.0
    if w.tips:
        # Стрелка указывает на торец, даже если исходный луч попал в зазор.
        midpoints = [(arc.start + (arc.end - arc.start) % 360 / 2) % 360 for arc in w.tips]
        angle = min(midpoints, key=lambda azimuth: abs(azimuth - 124.0))
    a.callout(w.tip * s * vec(angle), (-196, 256), f"Число лопаток {w.blades}", -1)
    a.title(-135, 298, "Вид спереди", 8.0)


def draw_details(doc, sdk, w, hub_section, rim_section):
    (hub, r1), (rim, r2) = detail_centers(w)
    a = View(sdk, doc, DETAIL_SCALE, "А. Ступица", 154.0, 411.0)
    b = View(sdk, doc, DETAIL_SCALE, "Б. Обод", 571.0, 119.0)
    for view, center, radius, section, letter in (
        (a, hub, r1, hub_section, "А"),
        (b, rim, r2, rim_section, "Б"),
    ):
        view.section(section, center)
        view.circle((0, 0), radius * view.scale)
        x, dy = (0, 42) if view is a else (-0.708899, 7.601376)
        view.title(x, radius * view.scale + dy, letter + " (5:1)", 9.0)
    pts = np.vstack(w.section.paths)
    width = np.ptp(pts[:, 0]) * a.scale
    if len(w.holes):
        a.line((-111, 0), (108, 0), 3)
        a.hole_roughness(w.hole_radius)
    bottom = pts[pts[:, 1] == 0, 0]
    x1, x2 = (bottom.min() - hub[0]) * a.scale, (bottom.max() - hub[0]) * a.scale
    base1 = (x1, -np.sqrt((r1 * a.scale) ** 2 - x1**2))
    base2 = (x2, -np.sqrt((r1 * a.scale) ** 2 - x2**2))
    baseline = -114.3268075
    a.dim(base1, base2, (0, baseline), 1, "", "", accuracy=0)
    # Буртик и переходы от ступицы к полотну диска.
    left_arcs, _ = w.section.hub_corners()
    y1 = (left_arcs[0].center[1] - hub[1]) * a.scale
    a.dim((-width / 2, y1), base1, (-64.267063, baseline), 1, "", "", accuracy=0)
    web = [
        xy
        for xy in w.section.paths
        if len(xy) == 2 and np.ptp(xy[:, 1]) > 15 and xy[:, 1].min() > hub[1] and xy[:, 1].max() < w.rings[3]
    ]
    if len(web) != 2:
        raise ValueError("Для проставления толщины ожидаются две образующие полотна")
    for view, center, index, y in ((a, hub, 0, 110.6125), (b, rim, 1, -82)):
        p1, p2 = sorted((xy[np.argsort(xy[:, 1])[index]] for xy in web), key=lambda p: p[0])
        view.dim((p1 - center) * view.scale, (p2 - center) * view.scale, (0, y), 1, "", "", accuracy=0)
    # По две левые галтели на каждом выносном элементе, сверху вниз.
    rim_arcs = sorted(
        (
            arc
            for arc in w.section.arcs
            if arc.center[0] < rim[0] and arc.center[1] > rim[1] - r2 and arc.end <= 180
        ),
        key=lambda arc: -arc.center[1],
    )
    # Вторая стрелка общей выноски идёт к основанию пера из продольника.
    root_left, root_right = w.section.paths[-2]
    root_tip = (root_left + 0.12554021 * (root_right - root_left) - rim) * b.scale
    for view, center, arc, angle, shelf, extra in (
        (a, hub, left_arcs[1], 135.0, (-69.787617, 50.757095), ()),
        (a, hub, left_arcs[0], 207.0, (-67.787617, -50.107097), ()),
        (b, rim, rim_arcs[0], 135.0, (-59.923925, 54), (root_tip,)),
        (b, rim, rim_arcs[1], 24.0, (-68, -29), ()),
    ):
        pt = (arc.center + arc.radius * vec(angle) - center) * view.scale
        view.leader(shelf, pt, 1 if view is a else -1, "R" + mm(arc.radius), extra_tips=extra)
    left, right = rim_corners(w)
    b.dim((left - rim) * b.scale, (right - rim) * b.scale, (0, -98), 1, "", "")


def read_cambers(profiles, root):
    # Эскизы на блиске идут от периферии к втулке, в CAD_SECTIONS порядок обратный.
    return [
        profile.read_camber(root / DETAILS / "profiles" / f"RK2_{key}.dxf")
        for profile, (_, key, _) in zip(profiles, reversed(CAD_SECTIONS), strict=True)
    ]


def draw_profiles(a, w, cambers):
    a.title(15, 95, "Сечения пера (10:1)", 8.0)
    a.line((-85, 0), (120, 0), 3)
    a.line((0, -116), (0, 56), 3)
    a.leader((104, 0), (120, 0), 1)
    a.leader((0, 40), (0, 56), 1)
    a.text((116, 5), "X")
    a.text((-6, 49), "Y")
    for i, (profile, name, camber) in enumerate(zip(w.profiles, SECTIONS, cambers, strict=True)):
        for wall in (profile.suction, profile.pressure):
            obj = a.g.GetNurbses().Add()
            if not obj.SetNurbsParams(
                wall.points.ravel().tolist(), wall.weights.tolist(), wall.knots.tolist(), 3, False
            ):
                raise ValueError("КОМПАС не построил стенку пера")
            commit(assign(obj, Style=(1, 4, 1)[i]))
        a.spline(camber.control_points[:, :2] * a.scale, camber)
        a.callout(
            profile.suction.points[0] * a.scale,
            (-41 - i * 18, 64 - i * 12),
            name + "–" + name,
            -1 if i else 1,
        )
    # Границы развёртки, как на образце листа РК2.
    for x in (-81, 114):
        a.line((x, -108), (x, 31))
    x = np.linspace(-81, 114, 121)
    for y in (-108, 31):
        a.poly(np.column_stack((x, y + 4 * np.sin((x + 81) * 4 * np.pi / 195))), 2)


def table_data(w):
    edges = [["Сечение", "R, мм", "r вх, мм", "r вых, мм"]]
    coords = [["№"] + [""] * 12, [""] + ["Спинка", "", "Корытце", ""] * 3, [""] + ["X", "Y"] * 6]
    data = []
    for j, (p, name) in enumerate(zip(w.profiles, SECTIONS)):
        label = name + "–" + name
        edges.append([label, mm(p.radius, 3), *map(mm, p.suction.edge_radii())])
        coords[0][1 + 4 * j] = label + "   " + ("Периферийное", "Среднее", "Втулочное")[j]
        data.extend((p.suction.coordinates(), p.pressure.coordinates()))
    for i, row in enumerate(np.hstack(data), start=1):
        coords.append([str(i)] + [f"{x:.2f}".replace(".", ",") for x in row])
    return edges, coords


def draw_tables(a, w):
    edges, coords = table_data(w)
    a.title(370, 203, "Радиусы сечений и кромок, мм", 6.0)
    a.table(300.0, 193.0, edges, 35.0, 10.0)
    a.title(362, 139, "Координаты точек профиля, мм", 6.0)
    merges = [(0, 0, 2, 0)]
    for j in (1, 5, 9):
        merges.extend([(0, j, 0, j + 3), (1, j, 1, j + 1), (1, j + 2, 1, j + 3)])
    a.table(242.0, 132.0, coords, 18.5, 8.0, merges)
    a.requirements(requirement_lines(w))


def requirement_lines(w):
    rows = ["1.*   Размеры для справок."]
    items = [
        f"Число лопаток {w.blades}. Угловой шаг {mm(360 / w.blades, 4)}°.",
        "В таблице R — расстояние от оси колеса\nдо плоскости сечения пера.",
        "Начало координат X и Y совпадает с центром\nвписанной окружности каждого профиля.",
        "Точки пронумерованы от входной кромки\nк выходной по спинке и корытцу.",
        "Между сечениями обеспечить плавный\nпереход по поверхности пера.",
    ]
    for number, item in enumerate(items, 2):
        first, *rest = item.splitlines()
        rows.append(f"{number}.   {first}")
        rows.extend(f"      {line}" for line in rest)
    return rows


def stamp_fields(c, w):
    return {
        c.ksStPartNumber: "",
        c.ksStMaterial: "",
        c.ksStScale: mm(MAIN_SCALE) + ":1",
        c.ksStMass: mm(w.mass_kg, 3),
    }


def create(sdk, app, path, w, cambers):
    with document(sdk, app) as d:
        doc = sdk.IDrawingDocument(d)
        assign(
            sdk.IDocument2DSettings(doc.GetDocumentSettings()),
            Accuracy=2,
            ShowTerminalZeros=False,
            DecimalDelimiterType=0,
            RoughModification=sdk.constants.ksRoughModification2003,
        )
        sheet = d.GetLayoutSheets().GetItem(0)
        assign(sheet.GetFormat(), Format=1, VerticalOrientation=False)
        commit(sheet)
        rough = doc.GetSpecRough()
        commit(assign(rough, SignType=0, Text=ROUGHNESS, AddSign=True, Distance=2.0, AutoPlacement=True))
        main, hub, rim = drawing_sections(w, *detail_centers(w))
        draw_main(View(sdk, doc, MAIN_SCALE, "Осевое сечение", 390.0, 265.0), w, main)
        draw_front(View(sdk, doc, MAIN_SCALE, "Вид спереди", 790.0, 265.0), w)
        draw_details(doc, sdk, w, hub, rim)
        # В SDK Linux v25 последний аргумент SetNurbsParams требует полного нуля.
        setter = sdk.ksapi.INurbs_SetNurbsParams
        types = setter.argtypes
        setter.argtypes = [*types[:-1], ctypes.c_int32]
        try:
            draw_profiles(View(sdk, doc, PROFILE_SCALE, "Сечения пера", 118.0, 149.0), w, cambers)
        finally:
            setter.argtypes = types
        draw_tables(View(sdk, doc, 1.0, "Таблицы и технические требования", 0.0, 0.0), w)
        stamp = sheet.GetStamp()
        for key, text in stamp_fields(sdk.constants, w).items():
            stamp.GetText(key).SetStr(text)
        stamp.Update()
        if not d.SaveAs(str(path)):
            raise RuntimeError(f"КОМПАС не сохранил {path}")


def verify_section(sdk, view, section, center):
    """Сверяем контур, сопряжения и границу штриховки после сохранения CDW."""
    drawing = sdk.IDrawingContainer(view)
    lines = drawing.GetLineSegments()
    # Сначала в вид записывается сечение, затем оси и оформление.
    for i, xy in enumerate(p for p in section.paths if len(p) == 2):
        line = lines.GetLineSegment(i)
        if line.GetStyle() != 1:
            raise ValueError(f"Изменён стиль видимой кромки вида «{view.GetName()}»")
        near([[line.GetX1(), line.GetY1()], [line.GetX2(), line.GetY2()]], xy - center)
    arcs = drawing.GetArcs()
    if arcs.GetCount() != len(section.arcs):
        raise ValueError(f"Потеряны галтели вида «{view.GetName()}»")
    for i, ref in enumerate(section.arcs):
        arc = Arc.read(arcs.GetArc(i))
        near(arc.center, ref.center - center)
        near([arc.radius, arc.start, arc.end], [ref.radius, ref.start, ref.end])
    for area, ref in zip(hatch_polygons(sdk, drawing), section.areas, strict=True):
        if translate(area.exterior, *center).hausdorff_distance(ref.exterior) > 0.001:
            raise ValueError(f"Изменилась граница штриховки вида «{view.GetName()}»")


def verify_notes(sdk, view, w):
    texts = sdk.IDrawingContainer(view).GetDrawingTexts()
    # Два заголовка таблиц и одно многострочное поле технических требований.
    if texts.GetCount() != 3:
        raise ValueError("Технические требования должны быть одним текстовым полем")
    obj = texts.GetDrawingText(2)
    text = sdk.IText(obj)
    near([obj.GetX(), obj.GetY()], NOTES_ORIGIN)
    rows = requirement_lines(w)
    if text.GetCount() != len(rows) or text.GetStr().splitlines() != rows:
        raise ValueError("Изменились текст или переносы технических требований")
    for line in text.GetTextLines():
        font = sdk.ITextFont(line.GetTextItem(0))
        near([line.GetStep(), font.GetHeight()], [NOTES_STEP, 5.0])
        if font.GetFontName() != "GOST Type AU" or not font.IsItalic():
            raise ValueError("Изменился шрифт технических требований")


def linear_sizes(sdk, view, *precisions):
    """Проверяем подписи независимо от точных расстояний между выносными линиями."""
    dims = sdk.ISymbols2DContainer(view).GetLineDimensions()
    if dims.GetCount() != len(precisions):
        raise ValueError(f"Изменилось число линейных размеров на виде «{view.GetName()}»")
    values = []
    for i, precision in enumerate(precisions):
        label = sdk.IDimensionText(dims.GetLineDimension(i))
        value = label.GetNominalValue()
        if not label.IsAutoNominalValue() or label.GetNominalText().GetStr() != mm(value, precision):
            raise ValueError(f"Проверьте размер {i + 1} на виде «{view.GetName()}»")
        values.append(value)
    return values


def verify_callouts(sdk, w, front, hub, rim):
    symbols = sdk.ISymbols2DContainer(front)
    leaders = symbols.GetLeaders()
    labels = [sdk.ILeader(leaders.GetLeader(i)).GetTextOnShelf().GetStr() for i in range(leaders.GetCount())]
    holes = [hole_label(w)] if len(w.holes) else []
    if labels != [*holes, f"Число лопаток {w.blades}"]:
        raise ValueError("Проверьте выноски отверстий и числа лопаток")

    radial = symbols.GetRadialDimensions()
    expected = [(w.rings[3], 90.0, 180.0)]
    if len(w.holes):
        expected.append((w.pitch, 87.0, 183.0))
    if radial.GetCount() != len(expected):
        raise ValueError("Изменилось число радиальных размеров вида спереди")
    for i, (radius, start, end) in enumerate(expected):
        obj = radial.GetRadialDimension(i)
        label = sdk.IDimensionText(obj)
        if obj.GetBranchsCount() != 1 or not label.IsAutoNominalValue() or label.GetSign() != 3:
            raise ValueError("Ожидается автоматический радиальный размер с одной стрелкой")
        ok, x, y, a1, a2, direction = obj.GetBranchParam(0, 0.0, 0.0, 0.0, 0.0, False)
        if not ok or not direction or label.GetNominalText().GetStr() != mm(radius):
            raise ValueError(f"Проверьте размер R{mm(radius)}")
        near([x, y, a1, a2, label.GetNominalValue()], [0, 0, start, end, radius])

    marks = sdk.ISymbols2DContainer(hub).GetRoughs()
    if marks.GetCount() != len(holes):
        raise ValueError("Проверьте наличие обозначения шероховатости отверстия")
    if len(w.holes):
        mark = marks.GetRough(0)
        params = sdk.IRoughParams(mark)
        near([mark.GetShelfY(), mark.GetAngle()], [-w.hole_radius, 90.0])
        if params.GetTrendText().GetStr() != "Ra" or params.GetRoughParamText().GetStr() != HOLE_ROUGHNESS:
            raise ValueError(f"Ожидается шероховатость отверстия Ra {HOLE_ROUGHNESS}")
    leaders = sdk.ISymbols2DContainer(rim).GetLeaders()
    if [sdk.IBranchs(leaders.GetLeader(i)).GetBranchCount() for i in range(leaders.GetCount())] != [2, 1]:
        raise ValueError("Проверьте стрелки выносок радиусов на элементе Б")


def verify(sdk, app, path, w, cambers):
    """Проверка уже записанных объектов, включая таблицы, номиналы и узлы профиля."""
    with document(sdk, app, path) as saved:
        sheets = saved.GetLayoutSheets()
        fmt = sheets.GetItem(0).GetFormat()
        if sheets.GetCount() != 1 or fmt.GetFormat() != 1 or fmt.IsVerticalOrientation():
            raise ValueError("Ожидался один горизонтальный лист А1")
        rough = sdk.IDrawingDocument(saved).GetSpecRough()
        if (
            not rough.IsCreated()
            or rough.GetText() != ROUGHNESS
            or rough.GetSignType() != 0
            or not rough.IsAddSign()
            or not rough.IsAutoPlacement()
            or rough.IsCrossed()
        ):
            raise ValueError(f"Проверьте обозначение неуказанной шероховатости {ROUGHNESS}")
        near(rough.GetDistance(), 2.0)
        stamp = sheets.GetItem(0).GetStamp()
        for key, value in stamp_fields(sdk.constants, w).items():
            if stamp.GetText(key).GetStr() != value:
                raise ValueError(f"В графе {key} штампа ожидалось значение {value!r}")
        collection = views(sdk, saved)
        if collection.GetCount() != 7:
            raise ValueError("В листе должно быть шесть видов помимо системного")
        items = [collection.GetView(i) for i in range(1, 7)]
        main, front, hub, rim, profiles, tables = items
        verify_notes(sdk, tables, w)
        if any(v.GetViewType() != sdk.constants.vt_Normal for v in items):
            raise ValueError("В листе остались ссылки на временные виды")
        near(
            [v.GetScale() for v in items],
            [MAIN_SCALE, MAIN_SCALE, DETAIL_SCALE, DETAIL_SCALE, PROFILE_SCALE, 1],
        )
        windows = detail_centers(w)
        sections = drawing_sections(w, *windows)
        for view, cut, center in zip((main, hub, rim), sections, (np.zeros(2), windows[0][0], windows[1][0])):
            verify_section(sdk, view, cut, center)
        lines = sdk.IDrawingContainer(main).GetLineSegments()
        levels = []
        for i in range(lines.GetCount()):
            line = lines.GetLineSegment(i)
            if line.GetStyle() == 2 and line.GetX1() < 0 < line.GetX2():
                levels.append([line.GetX1(), line.GetY1(), line.GetX2(), line.GetY2()])
        x1, x2 = np.array(SECTION_SPAN) / MAIN_SCALE
        near(levels, [[x1, p.radius, x2, p.radius] for p in w.profiles])
        diameters = sdk.ISymbols2DContainer(main).GetBreakLineDimensions()
        radii = [p.radius for p in w.profiles] + w.rings[:3]
        if diameters.GetCount() != len(radii):
            raise ValueError("Потеряны диаметры в осевом сечении")
        for i, r in enumerate(radii):
            obj = diameters.GetBreakLineDimension(i)
            near(obj.GetY1(), r)
            label = sdk.IDimensionText(obj)
            # У сечения I и внутреннего диаметра оставлена нижняя десятая.
            value = lower_tenth(2 * r) if i in (0, len(w.profiles)) else 2 * r
            if label.GetSign() != 1 or label.GetNominalText().GetStr() != mm(value, 1):
                raise ValueError(f"Ошибка размера ⌀{mm(2 * r, 3)}")

        pts = np.vstack(w.section.paths)
        bottom = pts[pts[:, 1] == 0, 0]
        near(linear_sizes(sdk, main, 0), [np.ptp(pts[:, 0])])
        base, left, upper = linear_sizes(sdk, hub, 0, 0, 0)
        lower, lip = linear_sizes(sdk, rim, 0, 1)
        near([base, left], [np.ptp(bottom), bottom.min() - pts[:, 0].min()])
        near(lip, np.ptp(np.asarray(rim_corners(w))[:, 0]))
        if not 0 < lower < upper < lip:
            raise ValueError("Проверить размеры полотна диска и обода")
        verify_callouts(sdk, w, front, hub, rim)
        drawing = sdk.IDrawingContainer(front)
        lines = drawing.GetLineSegments()
        straight = []
        for i in range(lines.GetCount()):
            line = lines.GetLineSegment(i)
            if line.GetStyle() == 1:
                straight.append([[line.GetX1(), line.GetY1()], [line.GetX2(), line.GetY2()]])
        near(straight, [xy for xy in w.front if len(xy) == 2])
        outlines = drawing.GetPolyLines2D()
        expected = [xy for xy in w.front if len(xy) > 2]
        if outlines.GetCount() != len(expected):
            raise ValueError("При сохранении изменилось количество кромок")
        for i, xy in enumerate(expected):
            near(outlines.GetPolyLine2D(i).GetPoints(), xy.ravel())
        curves = sdk.IDrawingContainer(profiles).GetNurbses()
        if curves.GetCount() != 3 * len(SECTIONS):
            raise ValueError("Для каждого сечения пера нужны две стенки и средняя линия")
        for i, (p, camber) in enumerate(zip(w.profiles, cambers, strict=True)):
            for j, wall in enumerate((p.suction, p.pressure)):
                obj = curves.GetNurbs(3 * i + j)
                ok, points, weights, knots = obj.GetNurbsParams([], [], [])
                if not ok or obj.GetDegree() != 3 or obj.IsClosed():
                    raise ValueError("Изменился тип сплайна пера")
                near(points, wall.points.ravel())
                near(weights, wall.weights)
                near(knots, wall.knots)
            obj = curves.GetNurbs(3 * i + 2)
            ok, points, weights, knots = obj.GetNurbsParams([], [], [])
            if not ok or obj.GetDegree() != 4 or obj.IsClosed() or obj.IsPeriodic() or obj.GetStyle() != 3:
                raise ValueError(f"Изменились тип или стиль средней линии сечения {SECTIONS[i]}")
            near(points, camber.control_points[:, :2].ravel())
            near(weights, list(camber.weights) or np.ones(len(camber.control_points)))
            near(knots, normalized_knots(camber))
        grids = sdk.ISymbols2DContainer(tables).GetDrawingTables()
        if grids.GetCount() != 2:
            raise ValueError("Не хватает таблицы координат или радиусов")
        for k, rows in enumerate(table_data(w)):
            grid = sdk.ITable(grids.GetDrawingTable(k))
            if (grid.GetRowsCount(), grid.GetColumnsCount()) != (len(rows), len(rows[0])):
                raise ValueError("Неверный размер таблицы")
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    if value and sdk.IText(grid.GetCell(i, j).GetText()).GetStr().strip() != value:
                        raise ValueError(
                            f"Изменилась ячейка таблицы {k + 1}, строка {i + 1}, столбец {j + 1}"
                        )


def export_sheet(root, sdk, bin_dir):
    target = root / "CDW" / "Блиск.cdw"
    pdf = root / "PDF" / "Основной" / "Блиск.pdf"
    png = root / "PNG" / "blisk_A1.png"
    protected = MODEL.parent.resolve()
    for dest in (target, pdf, png):
        if any(p.resolve().is_relative_to(protected) for p in (dest.parent, dest)):
            raise ValueError("Генерация внутри blueprints запрещена")
    target.parent.mkdir(parents=True, exist_ok=True)
    original = target.read_bytes() if target.exists() else None
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        model = Path(temp) / MODEL.name
        longitudinal = Path(temp) / LONGITUDINAL.name
        # Даже файлы блокировки и выгружаемые эскизы остаются в рабочем каталоге.
        shutil.copyfile(MODEL, model)
        shutil.copyfile(LONGITUDINAL, longitudinal)
        with kompas_session(sdk, bin_dir) as app:
            if app.GetDocuments().GetItemByFilePath(str(target)) is not None:
                raise RuntimeError(f"Закройте выходной файл {target} и повторите экспорт.")
            w = read_wheel(sdk, app, model)
            w.section = read_axial(sdk, app, longitudinal, root / MERIDIONAL, w.section)
            cambers = read_cambers(w.profiles, root)
            create(sdk, app, path, w, cambers)
            verify(sdk, app, path, w, cambers)
            image = preview(app, bin_dir, path)
        if MODEL.read_bytes() != model.read_bytes() or LONGITUDINAL.read_bytes() != longitudinal.read_bytes():
            raise RuntimeError("Во время экспорта изменилась модель или продольник. Повторите построение.")
        if (target.read_bytes() if target.exists() else None) != original:
            raise RuntimeError("Во время экспорта изменился Блиск.cdw. Сохранены ручные правки.")
        if image:
            for dest in (pdf, png):
                dest.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".pdf").replace(pdf)
            image.replace(png)
        path.replace(target)
        print(
            f"Проверен export/CDW/Блиск.cdw — А1, лопаток {w.blades}, шаг {mm(360 / w.blades, 4)}°, "
            f"⌀{mm(2 * w.tip, 3)} мм, отверстий {len(w.holes)}, три сечения пера."
        )
        print(
            f"Модель — {w.material}, масса {mm(w.mass_kg, 3)} кг. Радиусы сечений I–III, мм — "
            + " / ".join(mm(p.radius, 3) for p in w.profiles)
        )
        if image:
            print("Предпросмотр — export/PDF/Основной/Блиск.pdf и export/PNG/blisk_A1.png")
        else:
            print("Для PDF и PNG нужны конвертер PDF КОМПАС и pdftoppm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=PROJECT / "export")
    parser.add_argument("--if-available", action="store_true", help="Пропустить экспорт без SDK")
    args = parser.parse_args()
    installation = load_sdk(optional=args.if_available)
    if installation is None:
        print("Блиск.cdw не обновлён. Для него нужен Linux с SDK КОМПАС-3D.")
        return
    export_sheet(args.export.resolve(), *installation)


if __name__ == "__main__":
    main()
