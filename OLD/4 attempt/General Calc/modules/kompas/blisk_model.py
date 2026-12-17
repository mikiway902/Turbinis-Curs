"""Геометрия листа РК2 из копии детали КОМПАС. Все координаты в мм."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import ezdxf
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from shapely import LineString, Point, Polygon, box

from .blades import assign, commit, near, normalized_knots


@dataclass
class Wall:
    points: np.ndarray
    weights: np.ndarray
    knots: np.ndarray

    @classmethod
    def read(cls, obj):
        ok, xy, weights, knots = obj.GetNurbsParams([], [], [])
        if not ok or obj.GetDegree() != 3 or obj.IsClosed():
            raise ValueError("Ожидался разомкнутый квадратичный сплайн стенки пера")
        # В эскизе КОМПАС ось ординат направлена против оси Y таблицы РК2.
        return cls(np.reshape(xy, (-1, 2)) * [1, -1], np.array(weights), np.array(knots))

    def edge_radii(self):
        # На крайних участках рациональной кривой Безье w = cos(угол дуги / 2).
        lengths = np.linalg.norm(self.points[[1, -2]] - self.points[[0, -1]], axis=1)
        w = self.weights[[1, -2]]
        if not np.all((0 < w) & (w < 1)):
            raise ValueError("На концах профиля нет круговых дуг")
        return lengths * w / np.sqrt(1 - w**2)

    def coordinates(self):
        # Такое же сгущение по длине дуги, как в output.tables.sample_wall_for_table.
        ctrl = np.column_stack((self.points * self.weights[:, None], self.weights))
        curve = BSpline(self.knots, ctrl, 2)
        t = np.linspace(self.knots[2], self.knots[-3], 4097)
        xyz = curve(t)
        xy = xyz[:, :2] / xyz[:, 2:]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        positions = s[-1] * (1 - np.cos(np.linspace(0, np.pi, 10))) / 2
        q = curve(np.interp(positions, s, t))
        return q[:, :2] / q[:, 2:]


@dataclass
class Profile:
    radius: float
    suction: Wall
    pressure: Wall

    @classmethod
    def read(cls, radius, drawing):
        curves = drawing.GetNurbses()
        if curves.GetCount() != 2:
            raise ValueError(f"В эскизе на R{radius:g} ожидались две стенки пера")
        walls = [Wall.read(curves.GetNurbs(i)) for i in range(2)]
        suction, pressure = sorted(walls, key=lambda w: -w.coordinates()[4, 1])
        near(suction.points[[0, -1]], pressure.points[[0, -1]])
        near(suction.edge_radii(), pressure.edge_radii())
        return cls(radius, suction, pressure)

    def read_camber(self, path):
        """Переносим среднюю линию из DXF в систему координат эскиза РК2."""
        if not path.is_file():
            raise FileNotFoundError(f"Выполните экспорт профилей в §10.1. Нет файла {path}")
        space = ezdxf.readfile(path).modelspace()

        def spline(layer, degree):
            curves = space.query(f'SPLINE[layer=="{layer}"]')
            if len(curves) != 1 or curves[0].closed or curves[0].dxf.degree != degree:
                raise ValueError(f"{path.name} — ожидался один открытый сплайн слоя {layer} степени {degree}")
            return curves[0]

        # Один сдвиг для спинки, корытца и средней линии. Проверяем весь
        # контур, чтобы заметить устаревший DXF или переставленные сечения.
        suction = spline("SUCTION", 2)
        pressure = spline("PRESSURE", 2)
        camber = spline("CAMBER", 3)
        offset = self.suction.points[0] - suction.control_points[0, :2]
        camber.translate(*offset, 0.0)
        try:
            for wall, source in ((self.suction, suction), (self.pressure, pressure)):
                near(source.control_points[:, :2] + offset, wall.points)
                near(source.weights, wall.weights)
                near(normalized_knots(source), wall.knots)
            near(camber.control_points[[0, -1], :2], self.suction.points[[0, -1]])
        except AssertionError as error:
            raise ValueError(f"{path.name} не совпадает с эскизом РК2 на R{self.radius:g}") from error
        return camber


@dataclass
class Arc:
    center: np.ndarray
    radius: float
    start: float
    end: float

    @classmethod
    def read(cls, obj):
        start, end = obj.GetAngle1(), obj.GetAngle2()
        if obj.GetDirection():
            start, end = end, start
        return cls(np.array([obj.GetXc(), obj.GetYc()]), obj.GetRadius(), start, end)


def segments(geometry):
    """Отсекаем касания при обрезке по осям и окружностям выносных элементов."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        if geometry.length > 1e-5:
            yield np.array(geometry.coords)
    elif hasattr(geometry, "geoms"):
        for piece in geometry.geoms:
            yield from segments(piece)


def paths(drawing):
    for lines, get in ((drawing.GetLineSegments(), "GetLineSegment"), (drawing.GetNurbses(), "GetNurbs")):
        for i in range(lines.GetCount()):
            obj = getattr(lines, get)(i)
            if get == "GetLineSegment":
                xy = [(obj.GetX1(), obj.GetY1()), (obj.GetX2(), obj.GetY2())]
            else:
                xy = np.reshape(obj.GetCurve2D().CalculatePolygon(0.001), (-1, 2))
            yield np.asarray(xy)


def clipped_paths(curves, region):
    for xy in curves:
        yield from segments(LineString(xy).intersection(region))


def blade_edges(curves, rim, tip):
    """Оставляем только цепочки кромок от обода до торца пера на виде спереди."""
    # КОМПАС выдаёт линии у основания и внутри пера тем же стилем, что и контур.
    # Для поиска связей ориентируем концы по радиусу, сохраняя исходные кривые.
    ends = np.array([xy[[0, -1]] for xy in curves])
    if not len(ends):
        return []
    radii = np.linalg.norm(ends, axis=2)
    reverse = radii[:, 0] > radii[:, 1]
    ends[reverse] = ends[reverse, ::-1]
    inner, outer = ends.transpose(1, 0, 2)
    tol = 1e-4  # мм, погрешность координат концов после CalculatePolygon

    def reachable(start, finish, seeds):
        tree = cKDTree(start)
        reached = set(np.flatnonzero(seeds))
        pending = list(reached)
        while pending:
            point = finish[pending.pop()]
            for i in tree.query_ball_point(point, tol):
                if i not in reached:
                    reached.add(i)
                    pending.append(i)
        return reached

    from_rim = reachable(inner, outer, radii.min(axis=1) <= rim + tol)
    from_tip = reachable(outer, inner, abs(radii.max(axis=1) - tip) <= tol)
    return [curves[i] for i in sorted(from_rim & from_tip)]


def hatch_polygons(sdk, drawing):
    hatches = drawing.GetHatches()
    for i in range(hatches.GetCount()):
        for obj in sdk.IBoundariesObject(hatches.GetHatch(i)).GetBoundaries():
            yield Polygon(np.reshape(obj.GetCurve2D().CalculatePolygon(0.001), (-1, 2)))


@dataclass
class Section:
    paths: list
    arcs: list
    areas: list

    @classmethod
    def read(cls, sdk, drawing):
        upper = box(-200, 0, 200, 200)
        curves = list(clipped_paths(paths(drawing), upper))
        arcs = drawing.GetArcs()
        rounds = [Arc.read(arcs.GetArc(i)) for i in range(arcs.GetCount()) if arcs.GetArc(i).GetYc() > 0]
        areas = []
        for polygon in hatch_polygons(sdk, drawing):
            area = polygon.intersection(upper)
            if area.area > 0:
                areas.append(area)
        if len(areas) not in (1, 2) or not rounds:
            raise ValueError("Ожидался разрез сплошной ступицы или разрез через крепёжное отверстие")
        return cls(curves, rounds, areas)

    def hub_corners(self):
        """Пары галтелей у торцов ступицы, в порядке возрастания радиуса колеса."""
        x = np.vstack(self.paths)[:, 0]
        corners = []
        for sign, end in ((-1, x.min()), (1, x.max())):
            arcs = [a for a in self.arcs if np.isclose(a.center[0] + sign * a.radius, end)]
            if len(arcs) != 2:
                raise ValueError("Ожидались две наружные галтели на каждом торце ступицы")
            corners.append(sorted(arcs, key=lambda a: a.center[1]))
        return corners

    def detail(self, center, radius):
        window = Point(center).buffer(radius, quad_segs=96)
        curves = [p for xy in self.paths for p in segments(LineString(xy).intersection(window))]
        # Окна обоих увеличенных видов выбраны так, чтобы галтели входили целиком.
        arcs = []
        for a in self.arcs:
            angles = a.start + np.linspace(0, (a.end - a.start) % 360, 65)
            t = np.radians(angles)
            xy = a.center + a.radius * np.column_stack((np.cos(t), np.sin(t)))
            inside = np.linalg.norm(xy - center, axis=1) < radius
            if inside.all():
                arcs.append(a)
            elif inside.any():
                raise ValueError("Граница выносного элемента пересекает галтель")
        areas = [a.intersection(window) for a in self.areas if a.intersects(window)]
        return Section(curves, arcs, areas)


@dataclass
class Wheel:
    profiles: list
    blades: int
    holes: np.ndarray
    hole_radius: float
    rings: list
    front: list
    tips: list
    section: Section
    material: str
    mass_kg: float

    @property
    def pitch(self):
        return float(np.linalg.norm(self.holes[0]))

    @property
    def tip(self):
        return self.rings[-1]


@contextmanager
def document(sdk, app, path=None):
    protected = Path(__file__).resolve().parents[2] / "blueprints"
    if path and Path(path).resolve().is_relative_to(protected.resolve()):
        raise ValueError("Для SDK используйте временную копию документа вне blueprints")
    docs = app.GetDocuments()
    d = docs.Open(str(path), False, True) if path else docs.Add(sdk.constants.ksDocumentDrawing, False)
    if d is None:
        raise RuntimeError(f"Не удалось открыть {path}" if path else "Не удалось создать чертёж")
    try:
        yield d
    finally:
        d.Close(sdk.constants.kdDoNotSaveChanges)


def views(sdk, d):
    return sdk.IKompasDocument2D(d).GetViewsAndLayersManager().GetViews()


def profiles_from_part(sdk, app, part, folder):
    sketches = part.GetModelContainer().GetSketchs()
    profiles = []
    for i in range(sketches.GetCount()):
        sketch = sketches.GetSketch(i)
        ok, x, r, z = sketch.GetPoint3D(0, 0, 0, 0, 0)
        if not ok or r <= 0 or hypot(x, z) > 1e-6:
            continue
        # Эскизы сечения пера расположены в плоскостях Y = const.
        near(sketch.GetPoint3D(1, 1, 0, 0, 0)[1:], [-1, r, -1])
        file = folder / f"profile-{i}.frw"
        if not sketch.WriteToFragment(str(file)):
            raise RuntimeError(f"КОМПАС не выгрузил {sketch.GetName()}")
        with document(sdk, app, file) as fragment:
            drawing = sdk.IDrawingContainer(views(sdk, fragment).GetActiveView())
            profiles.append(Profile.read(r, drawing))
    if len(profiles) != 3:
        raise ValueError("Для листа РК2 нужны три эскиза пера на оси Y")
    return sorted(profiles, key=lambda p: -p.radius)


def check_tips(arcs, radius, blades, full_circle):
    """Проверка шага на проекции по началам одинаковых дуг всех торцов."""
    if not arcs or blades <= 0:
        raise ValueError("Пустая проекция торцов")
    near([a.radius for a in arcs], radius)
    near([a.center for a in arcs], np.zeros((len(arcs), 2)))
    # При перекрытии перьев КОМПАС возвращает полную окружность и короткие дуги.
    # При зазоре каждый торец состоит из короткой и длинной дуг.
    step = 360 / blades
    starts = sorted(a.start % 360 for a in arcs if (a.end - a.start) % 360 < step / 2)
    if len(starts) != blades or len(arcs) != (1 if full_circle else 2) * blades:
        raise ValueError(f"В массиве {blades} лопаток, в проекции {len(starts)} торцов")
    np.testing.assert_allclose(np.diff([*starts, starts[0] + 360]), step, atol=1e-4)
    return [] if full_circle else arcs


def read_wheel(sdk, app, model):
    """Ассоциативные виды нужны лишь для измерений. В готовом CDW нет внешних ссылок."""
    with document(sdk, app, model) as d:
        part = sdk.IKompasDocument3D(d).GetTopPart()
        profiles = profiles_from_part(sdk, app, part, model.parent)
        material, mass = part.GetMaterial(), part.GetMass() / 1000
        patterns = part.GetModelContainer().GetFeaturePatterns()
        # У пера и его скруглений могут быть отдельные массивы с одинаковым шагом.
        counts = set()
        for i in range(patterns.GetCount()):
            ok, rows, columns = patterns.GetFeaturePattern(i).GetExemplarsCounts(0, 0)
            if ok:
                counts.add(rows * columns)
        ok, x1, y1, z1, x2, y2, z2 = part.GetGabarit(False, False, 0, 0, 0, 0, 0, 0)
        if not ok or not counts:
            raise ValueError("Проверьте габариты и массив пера в модели")
    with document(sdk, app) as draft:
        collection = views(sdk, draft)
        front = sdk.IAssociationView(collection.Add(sdk.constants.vt_Arbitrary))
        commit(
            assign(front, SourceFileName=str(model), ProjectionName="#Спереди", X=190.0, Y=280.0, Scale=1.0)
        )
        front.SetCurrent(True)
        cut = sdk.ISymbols2DContainer(front).GetCutLines().Add()
        cut.SetPoints([0.0, y2 + 10, 0.0, y1 - 10])
        cut.GetText().SetStr("А")
        commit(cut)
        view = sdk.IAssociationView(collection.Add(sdk.constants.vt_Section))
        commit(
            assign(
                view,
                BaseView=front,
                BaseObject=cut,
                Section=True,
                ProjectionLink=False,
                Scale=2.5,
                X=420.0,
                Y=280.0,
            )
        )
        section = Section.read(sdk, sdk.IDrawingContainer(view))
        drawing = sdk.IDrawingContainer(front)
        circles = drawing.GetCircles()
        rings, holes = set(), []
        for i in range(circles.GetCount()):
            circle = circles.GetCircle(i)
            x, y, r = circle.GetXc(), circle.GetYc(), circle.GetRadius()
            if hypot(x, y) < 1e-5:
                rings.add(round(r, 6))
            else:
                holes.append((x, y, r))
        arcs = drawing.GetArcs()
        tips = [Arc.read(arcs.GetArc(i)) for i in range(arcs.GetCount())]
        tip = profiles[0].radius
        full_circle = round(tip, 6) in rings
        blades = len(tips) if full_circle else len(tips) // 2
        if blades not in counts:
            raise ValueError(f"В модели не найден массив для {blades} торцов на проекции")
        tips = check_tips(tips, tip, blades, full_circle)
        rings = sorted(rings | {round(tip, 6)})
        if len(rings) != 6 or len(section.areas) != 1 + bool(holes):
            raise ValueError("Проверьте контуры диска и отверстия на виде спереди и в разрезе")
        holes = np.asarray(holes, dtype=float).reshape(-1, 3)
        hole_radius = 0.0
        if len(holes):
            if len(holes) not in counts:
                raise ValueError("Число отверстий на проекции не совпадает с массивом в модели")
            hole_radius = holes[0, 2]
            near(holes[:, 2], hole_radius)
            near(np.linalg.norm(holes[:, :2], axis=1), hypot(*holes[0, :2]))
        elif counts - {blades}:
            print("В модели есть дополнительные массивы, но в проекции и разрезе нет отверстий.")
        np.testing.assert_allclose([x2, y2, -x1, -y1, profiles[0].radius], rings[-1], atol=1e-5)
        limits = np.vstack(section.paths)
        near([limits[:, 0].min(), limits[:, 0].max()], [-z2, -z1])
        # Отбор на полном колесе сохраняет кромки, которые пересекают оси четверти.
        edges = blade_edges(list(paths(drawing)), rings[-2], tip)
        quadrant = box(x1 - 1, 0, 0, y2 + 1)
        mask = quadrant.difference(Point(0, 0).buffer(rings[-2], quad_segs=512))
        sector = list(clipped_paths(edges, mask))
        if not sector:
            raise ValueError("Нет видимых кромок пера на торцевом виде")
        return Wheel(
            profiles, blades, holes[:, :2], hole_radius, rings, sector, tips, section, material, mass
        )
