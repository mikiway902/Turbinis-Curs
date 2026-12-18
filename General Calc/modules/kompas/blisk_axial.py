"""Осевой вид РК2 и видимые кромки на выносных элементах А и Б."""

import ezdxf
import numpy as np
from shapely import Polygon

from .blades import vec
from .blisk_model import Arc, Section, document, views


def rim_line(section):
    """Точки касания наклонной поверхности обода с двумя наружными галтелями."""
    top = sorted(section.arcs, key=lambda a: a.center[1])[-2:]
    left, right = sorted(top, key=lambda a: a.center[0])
    return np.array(
        [left.center + left.radius * vec(left.start), right.center + right.radius * vec(right.end)]
    )


def flow_lines(path):
    if not path.is_file():
        raise FileNotFoundError(f"Сначала выполните экспорт проточной части в §10.1. Нет файла {path}")
    drawing = ezdxf.readfile(path)
    layers = ("MID", "RK2_LE", "RK2_TE")
    polys = drawing.modelspace().query("LWPOLYLINE")
    lines = {
        name: _unique([np.array(e.get_points("xy")) for e in polys if e.dxf.layer == name], name)
        for name in layers
    }
    return lines["MID"], np.array([lines[name][[0, -1]] for name in ("RK2_LE", "RK2_TE")])


def _unique(matches, name):
    if len(matches) != 1:
        raise ValueError(f"Осевой вид РК2. Ожидался один объект «{name}», найдено {len(matches)}")
    return matches[0]


def _near(p, q):
    return np.max(np.abs(p - q)) < 1e-5


def _objects(sdk, view, mid, edges):
    # За начало отсчёта принимаем начало средней линии проточной части.
    # На продольнике есть отражённая копия, нужна верхняя половина.
    polys = sdk.IDrawingContainer(view).GetPolyLines2D()
    origins = []
    for i in range(polys.GetCount()):
        points = np.reshape(polys.GetPolyLine2D(i).GetPoints(), (-1, 2))
        if len(points) >= 3 and _near(points[:3] - points[0], mid[:3] - mid[0]):
            origins.append(points[0] - mid[0])
    origin = _unique(origins, "средняя линия проточной части")
    low = edges.min(axis=(0, 1)) + origin - 10
    high = edges.max(axis=(0, 1)) + origin + 10
    lines, arcs = [], []
    c = sdk.constants
    for obj in view.SelectObjects(c.ksRTInside, *low, *high):
        kind = obj.GetDrawingObjectType()
        if kind == c.ksDrLineSeg:
            seg = sdk.ILineSegment(obj)
            lines.append(np.array([[seg.GetX1(), seg.GetY1()], [seg.GetX2(), seg.GetY2()]]))
        elif kind == c.ksDrArc:
            arcs.append(Arc.read(sdk.IArc(obj)))
    return lines, arcs


def _blade(lines, arcs, rim, edges):
    # Верхнюю грань совмещаем по концам, без масштабирования продольника.
    ordered = [xy[np.argsort(xy[:, 0])] for xy in lines]
    face = _unique([xy for xy in ordered if _near(xy[1] - xy[0], rim[1] - rim[0])], "обод")
    offset = face[0] - rim[0]
    local = [xy - offset for xy in ordered]
    sides = []
    for name, edge in zip(("входная кромка", "выходная кромка"), edges):
        # В продольнике кромка — прямая через крайние точки ломаной из DXF.
        dx, dy = edge[1] - edge[0]
        candidates = []
        for xy in local:
            (x0, y0), (x1, y1) = xy[np.argsort(xy[:, 1])]
            if y1 - y0 > dy / 2 and abs(x1 - x0 - (y1 - y0) * dx / dy) < 1e-5:
                candidates.append(np.array([[x0, y0], [x1, y1]]))
        sides.append(_unique(candidates, name))
    root, tip = np.array(sides).transpose(1, 0, 2)
    for name, edge in (("основание пера", root), ("торец пера", tip)):
        _unique([xy for xy in local if _near(xy, edge)], name)
    # Обе кромки перенесены с чертежа проточной части одним осевым сдвигом.
    shift = []
    for side, edge in zip(sides, edges):
        dx, dy = edge[1] - edge[0]
        shift.append(side[0, 0] - edge[0, 0] - (side[0, 1] - edge[0, 1]) * dx / dy)
    if abs(shift[0] - shift[1]) > 1e-5 or not np.allclose(tip[:, 1], tip[0, 1]):
        raise ValueError("Ширина пера на продольнике расходится с экспортом проточной части РК2")
    fillets = []
    for base in root:
        matches = []
        for arc in arcs:
            center = arc.center - offset
            for angle, other in ((arc.start, arc.end), (arc.end, arc.start)):
                if _near(center + arc.radius * vec(angle), base):
                    x, y = center + arc.radius * vec(other)
                    if abs(y - np.interp(x, *rim.T)) < 1e-5:
                        matches.append(Arc(center, arc.radius, arc.start, arc.end))
        fillets.append(_unique(matches, "сопряжение пера с ободом"))
    return [*sides, root, tip], fillets


def axial_section(section, lines, arcs, edges):
    """Диск сечётся до обода. Видимые кромки пера остаются без штриховки."""
    rim = rim_line(section)
    blade, fillets = _blade(lines, arcs, rim, edges)
    dx, dy = rim[1] - rim[0]

    def height(x):
        return rim[0, 1] + (x - rim[0, 0]) * dy / dx

    # Плоскость разреза M3D пересекает перо. Убираем в том числе оба
    # коротких участка образующей, заменяя их полной линией обода.
    paths = [xy for xy in section.paths if np.any(xy[:, 1] < height(xy[:, 0]) - 1e-5)]
    x1, x2 = np.vstack(paths)[:, 0].min() - 1, np.vstack(paths)[:, 0].max() + 1
    disk = Polygon([(x1, -1), (x2, -1), (x2, height(x2)), (x1, height(x1))])
    return Section(
        [*paths, rim, *blade], [*section.arcs, *fillets], [area.intersection(disk) for area in section.areas]
    )


def rim_corners(w):
    """Нижние углы обода. У торцов немного различаются радиусы."""
    points = np.vstack(w.section.paths)
    ends = points[abs(points[:, 1] - w.rings[3]) < 0.1]
    if len(ends) < 2 or np.ptp(ends[:, 0]) < 1e-5:
        raise ValueError("Не найдены оба нижних угла обода РК2")
    return ends[[ends[:, 0].argmin(), ends[:, 0].argmax()]]


def drawing_sections(w, hub_window, rim_window):
    """Добавляем видимые кромки к контуру разреза, сохраняя исходные штриховки."""
    cut = w.section
    hub = cut.detail(*hub_window)
    rim = cut.detail(*rim_window)
    # Торцы ступицы продолжаются поперёк отверстия на главном виде и на А.
    faces = []
    top = hub_window[0][1]
    if w.hole_radius:
        xs = np.vstack(cut.paths)[:, 0]
        top, bottom = w.pitch + w.hole_radius, w.pitch - w.hole_radius
        faces = [np.array([[x, top], [x, bottom]]) for x in (xs.min(), xs.max())]
        hub.paths.extend(faces)

    # На главном виде обе линии идут до уступов ступицы, на Б — до окружности.
    center, radius = rim_window
    sides = []
    for x, y in rim_corners(w):
        shoulders = []
        for path in cut.paths:
            if len(path) == 2 and top + 1e-5 < path[:, 1].min() and path[:, 1].max() < y - 1e-5:
                edge = path[np.argsort(path[:, 0])]
                if edge[0, 0] < x < edge[1, 0]:
                    shoulders.append(np.interp(x, *edge.T))
        end = _unique(shoulders, "уступ ступицы")
        sides.append(np.array([[x, y], [x, end]]))
        if np.hypot(x - center[0], y - center[1]) >= radius:
            raise ValueError("Нижний угол обода вне выносного элемента Б")
        limit = center[1] - np.sqrt(radius**2 - (x - center[0]) ** 2)
        rim.paths.append(np.array([[x, y], [x, limit]]))
    main = Section([*cut.paths, *faces, *sides], cut.arcs, cut.areas)
    return main, hub, rim


def read_axial(sdk, app, longitudinal, dxf, section):
    """Открываем только временную копию продольного разреза."""
    mid, edges = flow_lines(dxf)
    with document(sdk, app, longitudinal) as drawing:
        lines, arcs = _objects(sdk, views(sdk, drawing).GetView(0), mid, edges)
    return axial_section(section, lines, arcs, edges)
