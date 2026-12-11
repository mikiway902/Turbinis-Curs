"""Section dimensions and equidistant camber lines of the final Wang profiles."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from shapely import maximum_inscribed_circle
from shapely.affinity import translate
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

import profiles as planar

NAMES = ('Втулка', 'Среднее', 'Периферия')


def local_diameter(poly, le, chord, fraction):
    normal = planar.normal(planar.unit(chord))
    center = le+fraction*chord
    cut = poly.intersection(LineString([center-60*normal,center+60*normal]))
    if cut.geom_type != 'LineString' or cut.is_empty:
        raise ValueError('Неоднозначное сечение на нормали к хорде')
    best = minimize_scalar(lambda t:-poly.boundary.distance(cut.interpolate(t,normalized=True)),
                           bounds=(0,1),method='bounded',options={'xatol':1.e-9})
    return -2*best.fun


def measures(p, curves, n=1000):
    le = np.array(p['le'])
    chord = np.array(p['te'])-le
    poly = Polygon(planar.trace(curves,n))
    neighbor = translate(poly,yoff=p['pitch_mm'])
    if not poly.is_valid or poly.intersects(neighbor):
        raise ValueError('Самопересечение или перекрытие соседних профилей')
    disk = maximum_inscribed_circle(poly,tolerance=.00001)
    dmax = 2*disk.length
    first, second = nearest_points(poly,neighbor)
    ends = np.array([first.coords[0],second.coords[0]])
    gap = np.linalg.norm(ends[1]-ends[0])
    x = ends[:,0].mean()
    height_factor = (p['height_in']+(p['height_out']-p['height_in'])*x/p['bax_model_mm'])/p['height_out']
    gap_angle = np.degrees(np.arcsin(gap/p['pitch_mm']))*height_factor
    ref = planar.reference_geometry(p)
    # Confirm the reference contact is a global minimum, not a narrower
    # passage at a different chordwise station.
    if np.linalg.norm(ends[0]-ref[4]) > .025:
        raise ValueError('Минимальный просвет сместился из расчётного горла')
    np.testing.assert_allclose([dmax,gap], [p['max_thickness_mm'],p['throat_mm']],rtol=0,atol=.001)
    if abs(gap_angle-p['out_flow']) > 2.:
        raise ValueError('Угол по горлу вышел за проектный допуск 2°')
    pressure = curves[-3].points
    in_dir,out_dir = pressure[-2]-pressure[-1], pressure[0]-pressure[1]
    measured_angles = [90-np.degrees(np.arctan2(in_dir[1],in_dir[0])),
                       90+np.degrees(np.arctan2(out_dir[1],out_dir[0]))]
    np.testing.assert_allclose(measured_angles,[p['in_metal'],p['out_metal']],atol=1.e-8,rtol=0)
    return dict(polygon=poly,center=np.array(disk.coords[0]),diameter=dmax,area=poly.area,
                gap_end=ends,gap=gap,angle=gap_angle,length=np.linalg.norm(chord),
                local=[local_diameter(poly,le,chord,f) for f in (.25,.5,.75)])


def camber_line(curves, polygon, le, te):
    """Equidistant branch between the circular edge centres, extended to the chord ends."""
    rear = next(i for i, curve in enumerate(curves) if isinstance(curve, planar.Arc))
    # Split the outline at the two chord ends, including each side of both round edges.
    suction_curves = [curves[-1], *curves[:rear+1]]
    pressure_curves = curves[rear+1:-1]
    samples = np.linspace(0, 1, 1001)
    suction, pressure = [
        LineString(np.vstack([curve.trace(samples) for curve in side]))
        for side in (suction_curves, pressure_curves)
    ]
    front_center, rear_center = curves[-1].center, curves[rear].center
    ymin, ymax = polygon.bounds[1::2]

    def distance_difference(point):
        return suction.distance(point) - pressure.distance(point)

    def center_at(x):
        cut = polygon.intersection(LineString([(x, ymin-1), (x, ymax+1)]))
        if cut.geom_type != 'LineString' or cut.is_empty:
            raise ValueError('Неоднозначное поперечное сечение для средней линии')
        low, high = cut.bounds[1::2]
        y = brentq(lambda y: distance_difference(Point(x, y)), low, high, xtol=1.e-10)
        return np.array([x, y])

    # Resolve bends where the closest contact changes from one flank segment to another.
    fractions = (1 - np.cos(np.linspace(0, np.pi, 201))) / 2
    stations = front_center[0] + fractions[1:-1] * (rear_center[0] - front_center[0])
    points = [front_center, *(center_at(x) for x in stations), rear_center]
    for _ in range(10):
        refined = [points[0]]
        for start, end in zip(points, points[1:]):
            midpoint = (start + end)/2
            if abs(distance_difference(Point(midpoint))) > .00025:
                refined.append(center_at(midpoint[0]))
            refined.append(end)
        if len(refined) == len(points):
            break
        points = refined
    points = np.array([le, *points, te])
    line = LineString(points)
    if not line.is_simple or not polygon.buffer(1.e-8).covers(line):
        raise ValueError('Средняя линия выходит за контур или пересекает себя')
    for fraction in (.25, .5, .75):
        interiors = points[:-1] + fraction*np.diff(points, axis=0)
        if max(abs(distance_difference(Point(xy))) for xy in interiors) > .001:
            raise ValueError('Погрешность равноудалённости средней линии превышает 0,001 мм')
    return points


def calculate_sections(inputs):
    sections = []
    rows = []
    rotor_thickness = {0: .20, 2: .15, 4: .10}
    for p in inputs:
        if p['row'] == 'РК2':
            chord_length = np.linalg.norm(np.subtract(p['te'], p['le']))
            thickness = rotor_thickness[p['section']] * chord_length
            p = dict(p, max_thickness_mm=thickness, r_le_mm=thickness/4)
        curves = planar.section(p)
        m = measures(p, curves)
        coarse = measures(p, curves, 500)
        for key in ('area', 'gap', 'diameter'):
            np.testing.assert_allclose(m[key], coarse[key], atol=.0005, rtol=0)
        m['camber'] = camber_line(curves, m['polygon'], p['le'], p['te'])
        sections.append((p, curves, m))
        chord = np.subtract(p['te'], p['le'])
        rows.append({
            'Метод': 'Wang', 'Венец': p['row'], 'Сечение': NAMES[p['section']//2],
            'Хорда, мм': m['length'], 'Задано, %': 100*p['max_thickness_mm']/m['length'],
            'Измерено, %': 100*m['diameter']/m['length'], 'Макс. толщина, мм': m['diameter'],
            'Площадь, мм²': m['area'], 'Горло заданное, мм': p['throat_mm'],
            'Горло фактическое, мм': m['gap'], 'Угол по горлу, °': m['angle'],
            'Угол выхода потока, °': p['out_flow'], 'Ошибка угла горла, °': m['angle']-p['out_flow'],
            'Лопаточный угол входа, °': p['in_metal'], 'Лопаточный угол выхода, °': p['out_metal'],
            'Радиус входной кромки, мм': p['r_le_mm'], 'Радиус выходной кромки, мм': p['r_te_mm'],
            **{f'Толщина при {s}% хорды, мм': value for s, value in zip((25,50,75), m['local'])},
            'Центр окружности, % хорды': 100*((m['center']-p['le']) @ chord)/(chord @ chord),
        })
    table = pd.DataFrame(rows)
    areas = table.pivot(index='Венец', columns='Сечение', values='Площадь, мм²')
    ratios = (areas['Втулка']/areas['Периферия']).rename('Fвт / Fпер')
    return sections, table.join(ratios, on='Венец')
