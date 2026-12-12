"""Подбор плоского сечения для заданного шага по схеме Виноградова с рис. 2.3."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from vinogradov.curves import CircularArc
from vinogradov.models import ProfileSpec, SectionProfile
from vinogradov.parabolic_profile import build_two_circle_pressure_profile


def signed_integral(curve):
    """Интеграл x dy − y dx по дуге или квадратичной кривой Безье."""
    if isinstance(curve, CircularArc):
        displacement = curve.evaluate(1) - curve.evaluate(0)
        x, y = curve.center
        return (x*displacement[1] - y*displacement[0]
                + curve.radius**2 * (curve.end_angle - curve.start_angle))
    t = .5 + np.array([-1., 1.]) / np.sqrt(12.)
    position, tangent = curve.evaluate(t), curve.evaluate(t, 1)
    return (position[:, 0]*tangent[:, 1] - position[:, 1]*tangent[:, 0]).mean()


@dataclass
class Section:
    spec: ProfileSpec
    blade: SectionProfile
    wedge: float
    ratio: float
    area: float
    angle: float
    contacts: np.ndarray

    @property
    def back_angle(self):
        return self.blade.metadata['back_angle_deg']


def construct(original, stagger, wedge, outlet, ratio):
    spec = ProfileSpec(
        axial_width_m=original['bax'], stagger_deg=stagger,
        inlet_metal_deg=original['beta_in_metal'], outlet_metal_deg=outlet,
        pitch_m=original['pitch'], leading_radius_m=original['rLE'],
        trailing_radius_m=original['rTE'], trailing_wedge_deg=original['trailing_wedge_deg'],
        origin_y_m=0.,
    )
    blade = build_two_circle_pressure_profile(spec, inlet_wedge_deg=wedge, tangent_distance_ratio=ratio)
    meta = blade.metadata
    suction, = blade.suction.segments
    if np.min(np.diff(suction.control_points[:, 0])) <= 0 or not meta['throat_contact_is_interior']:
        raise ValueError('Горло или спинка вне рабочего участка')
    point = np.asarray(meta['throat_point_m'])
    edge = blade.trailing_edge
    center = edge.center + [0., spec.pitch_m]
    normal = point - center
    contact = center + normal * (edge.radius / np.linalg.norm(normal))
    polar_angle = np.arctan2(normal[1], normal[0])
    if (edge.start_angle-polar_angle) % (2*np.pi) > edge.start_angle-edge.end_angle + 1e-10:
        raise ValueError('Горло касается продолжения дуги кромки')
    gap = meta['throat_m']
    if not 0 < gap < spec.pitch_m:
        raise ValueError('Недопустимая ширина горла')
    x_fraction = (point[0]+contact[0]) / (2*spec.axial_width_m)
    height = original['height_in'] + x_fraction*(original['height_out']-original['height_in'])
    angle = np.degrees(np.arcsin(gap/spec.pitch_m))*height/original['height_out']
    area = abs(signed_integral(suction) + signed_integral(edge) + signed_integral(blade.leading_edge)
               - sum(signed_integral(arc) for arc in blade.pressure.segments))/2
    return Section(spec, blade, wedge, ratio, area, angle, np.array([point, contact]))


def roots_on_grid(function, grid):
    """Ищет смены знака в непрерывных допустимых интервалах."""
    previous = None
    for x in grid:
        try:
            value = function(x)
        except ValueError:
            previous = None
            continue
        if value == 0:
            yield x
        elif previous is not None and value*previous[1] < 0:
            try:
                yield brentq(function, previous[0], x, xtol=1e-10)
            except ValueError:
                pass
        previous = x, value


def candidates(original, outlet, angle_offset):
    """Угол установки замыкает горло, отношение длин касательных — площадь."""
    target = original['beta_out_actual_flow'] + angle_offset
    results = []
    for wedge in (4., 8., 12., 16., 20., 25., 30., 35., 40.):
        def angle_residual(stagger):
            return construct(original, stagger, wedge, outlet, 1.).angle - target

        for stagger in roots_on_grid(angle_residual, np.arange(12., 89., 4.)):
            def area_residual(ratio):
                return construct(original, stagger, wedge, outlet, ratio).area / original['area'] - 1.

            for ratio in roots_on_grid(area_residual, np.geomspace(.04, 25., 15)):
                results.append(construct(original, stagger, wedge, outlet, ratio))
    return results


def arc_split(arc, angle):
    """Делит дугу кромки в осевой экстремальной точке по направлению обхода."""
    sweep = arc.end_angle - arc.start_angle
    offset = np.sign(sweep)*((np.sign(sweep)*(angle-arc.start_angle)) % (2*np.pi))
    if abs(offset) > abs(sweep):
        raise ValueError('Осевая крайняя точка лежит вне дуги кромки')
    split = arc.start_angle + offset
    return (CircularArc(arc.center, arc.radius, arc.start_angle, split),
            CircularArc(arc.center, arc.radius, split, arc.end_angle))


def walls(section, tolerance):
    """Аппроксимация контура с ограниченной стрелой прогиба для измерения прохода."""
    blade = section.blade
    def sample(curve):
        if isinstance(curve, CircularArc):
            step = 2*np.arccos(np.clip(1-tolerance/curve.radius, -1, 1))
            n = max(3, int(np.ceil(abs(curve.end_angle-curve.start_angle)/step)))
        else:
            a, b, c = curve.control_points
            n = max(3, int(np.ceil(np.sqrt(np.linalg.norm(a-2*b+c)/(4*tolerance)))))
        return curve.sample(n+1)

    lower_nose, upper_nose = arc_split(blade.leading_edge, np.pi)
    upper_tail, lower_tail = arc_split(blade.trailing_edge, 0.)
    su = [sample(upper_nose), sample(blade.suction.segments[0]), sample(upper_tail)]
    pr = [sample(lower_nose)[::-1], *(sample(arc) for arc in blade.pressure.segments),
          sample(lower_tail)[::-1]]
    def join(parts):
        return np.vstack([*(part[:-1] for part in parts), parts[-1][-1]])
    return join(su), join(pr)


SUCTION_TANGENT_COUNT = 7  # Только для чертежа. Включает обе крайние касательные к спинке.
TANGENTS = 'VINOGRADOV_TANGENTS'
NORMALS = 'VINOGRADOV_NORMALS'


def tangent_segments(blade):
    """Спинка по рис. 2.2 Виноградова и касательные к дугам корытца, в метрах."""
    a, b, c = blade.suction.segments[0].control_points
    # Одноимённые деления AB и BC задают касательные к точной параболе.
    if SUCTION_TANGENT_COUNT < 2:
        raise ValueError('Нужны обе крайние касательные к спинке')
    for t in np.linspace(0., 1., SUCTION_TANGENT_COUNT):
        yield (1-t)*a + t*b, (1-t)*b + t*c
    for arc in blade.pressure.segments:
        half_angle = (arc.end_angle - arc.start_angle) / 2
        mid_angle = arc.start_angle + half_angle
        vertex = arc.center + arc.radius/np.cos(half_angle)*np.array([np.cos(mid_angle), np.sin(mid_angle)])
        yield arc.evaluate(0), vertex
        yield vertex, arc.evaluate(1)


def pressure_normals(section):
    """Направления радиусов корытца в точках касания и на стыке дуг, в метрах."""
    blade = section.blade
    arcs = blade.pressure.segments
    # Центры могут лежать за пределами вида. Обрезаем нормали со стороны канала.
    reach = .085 * section.spec.axial_width_m
    for i, arc in enumerate(arcs):
        contact = arc.evaluate(0.)
        start = blade.leading_edge.center if i == 0 else contact
        yield start, contact + (arc.center - contact) * min(1., reach / arc.radius)
    arc = arcs[-1]
    contact = arc.evaluate(1.)
    yield blade.trailing_edge.center, contact + (arc.center - contact) * min(1., reach / arc.radius)


def add_construction_layers(doc):
    for layer, color in ((TANGENTS, 150), (NORMALS, 30)):
        if layer not in doc.layers:
            doc.layers.new(layer, dxfattribs={'color': color, 'lineweight': 9})


def draw_construction(space, section, point):
    """Тонкие отключаемые слои в той же системе координат, что и контур."""
    for layer, segments in ((TANGENTS, tangent_segments(section.blade)), (NORMALS, pressure_normals(section))):
        for start, end in segments:
            space.add_line(point(start), point(end), dxfattribs={'layer': layer})


def profile_drawing(with_tangents):
    import ezdxf

    drawing = ezdxf.new('R2010', units=ezdxf.units.MM)
    for layer in ('SUCTION', 'PRESSURE', 'EDGES'):
        drawing.layers.new(layer, dxfattribs={'lineweight': 30})
    if with_tangents:
        add_construction_layers(drawing)
    return drawing


def draw_profile(space, section, offset, sheet_sign=None, *, neighbor=False, with_tangents=False):
    """Точный контур в мм. На общем листе ось X направлена по окружности."""
    blade = section.blade
    origin = blade.leading_edge.center - [section.spec.leading_radius_m, 0.]

    def point(p):
        xy = 1000*(p - origin)
        if sheet_sign is not None:
            xy = np.stack((sheet_sign*xy[..., 1], -xy[..., 0]), axis=-1)
        return offset + xy

    def layer(side):
        return {'layer': 'NEIGHBORS' if neighbor else side}

    controls = point(blade.suction.segments[0].control_points)
    space.add_open_spline(controls, degree=2, dxfattribs=layer('SUCTION'))
    for side, arcs in [('PRESSURE', blade.pressure.segments), ('EDGES', (blade.leading_edge, blade.trailing_edge))]:
        for arc in arcs:
            angles = np.degrees([arc.start_angle, arc.end_angle])
            if sheet_sign is not None:
                angles = sheet_sign*angles - 90.
            start, end = sorted(angles)
            space.add_arc(point(arc.center), 1000*arc.radius, start, end, dxfattribs=layer(side))
    if with_tangents:
        draw_construction(space, section, point)


def export_dxf(section, filename, *, blade_count=1, with_tangents=False):
    """Развёртка венца или одиночное сечение в локальных координатах 1:1."""
    from ezdxf import bbox

    drawing = profile_drawing(with_tangents)
    space = drawing.modelspace()
    draw_profile(space, section, np.zeros(2), with_tangents=with_tangents)
    if blade_count > 1:
        drawing.layers.new('NEIGHBORS', dxfattribs={'lineweight': 30})
    pitch_mm = 1000*section.spec.pitch_m
    first_pair = list(space)
    for i in range(1, blade_count):
        draw_profile(space, section, np.array([0., -i*pitch_mm]), neighbor=True)
        if i == 1:
            first_pair = list(space)

    # При открытии видны построение и один шаг. Вся развёртка доступна по Zoom Extents.
    bounds = bbox.extents(first_pair)
    drawing.set_modelspace_vport(height=1.25*max(bounds.size.x, bounds.size.y), center=bounds.center)
    drawing.saveas(filename)


def export_stage2_sheet(sections, profiles, filename):
    """По два профиля на пяти массовых линиях второй ступени в масштабе 1:1."""
    from ezdxf.enums import TextEntityAlignment

    drawing = profile_drawing(with_tangents=True)
    drawing.layers.new('NEIGHBORS', dxfattribs={'lineweight': 30})
    drawing.layers.new('CHANNEL_CIRCLES', dxfattribs={'color': 9, 'lineweight': 9})
    drawing.layers.new('CAPTIONS', dxfattribs={'lineweight': 13})
    space = drawing.modelspace()

    def caption(text, x, y, height):
        label = space.add_text(text, dxfattribs={'layer': 'CAPTIONS', 'height': height})
        label.set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)

    labels = ('Втулка', '25 % расхода', 'Среднее сечение', '75 % расхода', 'Периферия')
    columns = np.arange(len(labels))*52.
    center_x = columns.mean()
    caption('Профилирование по Виноградову   ·   1:1', center_x, 49, 3.)
    for j, (x, label) in enumerate(zip(columns, labels)):
        caption(label, x, 40, 1.8)
        for row, sign, y in (('СА2', 1, 25.), ('РК2', -1, -6.)):
            section, profile = sections[row, j], profiles[row, j]
            pitch = 1000*section.spec.pitch_m
            # Центрируем пару контуров внутри её колонки.
            tangential = profile['polygon'][:, 1] - section.blade.leading_edge.center[1]
            middle = (1000*(tangential.min()+tangential.max()) + pitch)/2
            offset = np.array([x - sign*middle, y])
            # Сдвиг на шаг даёт правую лопатку СА2 и левую лопатку зеркального вида РК2.
            draw_profile(space, section, offset + [sign*pitch, 0.], sign, with_tangents=(j == 0))
            draw_profile(space, section, offset, sign, neighbor=True)

            centers = profile['inscribed_circle_centers']
            distances = np.r_[0., np.linalg.norm(np.diff(centers, axis=0), axis=1).cumsum()]
            sample = np.unique(np.searchsorted(distances, np.linspace(0., distances[-1], 8)))
            origin = section.blade.leading_edge.center - [section.spec.leading_radius_m, 0.]
            for k in sample:
                cx, cy = 1000*(centers[k] - origin)
                space.add_circle(offset + [sign*cy, -cx], 500*profile['local_width'][k],
                                 dxfattribs={'layer': 'CHANNEL_CIRCLES'})
    caption('Сопловой аппарат СА2', center_x, 33, 2.2)
    caption('Рабочее колесо РК2', center_x, 1, 2.2)
    drawing.set_modelspace_vport(height=160, center=(center_x, 15))
    drawing.saveas(filename)


def main_sections(reference, design, rotor_area_ratio=2.):
    """Фиксируем втулочное сечение каждого РК. Площади линейны по доле расхода."""
    if set(reference) != set(design.index):
        raise ValueError('Набор параметров должен охватывать все сечения четырёх венцов.')
    if rotor_area_ratio != 2.:
        raise ValueError('Для обоих РК условие проекта F втулки / F периферии = 2.')

    def build(key, ratio):
        p = design.loc[key]
        spec = {**reference[key], 'bax': p['bₐ, мм']/1000, 'rLE': p['Радиус входной кромки, мм']/1000,
                'rTE': p['Радиус выходной кромки, мм']/1000, 'beta_in_metal': p['Угол входа по металлу, °'],
                'trailing_wedge_deg': p['Выходной клин, °']}
        return construct(spec, p['Угол установки, °'], p['Входной клин, °'], p['Угол выхода по металлу, °'], ratio)

    sections = {key: build(key, design.loc[key, 'Отношение длин касательных']) for key in reference}
    for row in ('РК1', 'РК2'):
        keys = [(row, j) for j in range(5)]
        fractions = np.array([reference[k]['mass_fraction'] for k in keys])
        np.testing.assert_allclose(fractions, np.linspace(0, 1, 5))
        root = sections[row, 0].area
        targets = root * (1 - fractions + fractions / rotor_area_ratio)
        for key, target in zip(keys, targets, strict=True):
            before = sections[key]
            if np.isclose(before.area, target, rtol=1e-10, atol=0.):
                continue
            ratios = roots_on_grid(lambda ratio: build(key, ratio).area / target - 1., np.geomspace(.04, 25., 81))
            ratio = min(ratios, key=lambda x: abs(np.log(x / before.ratio)), default=None)
            if ratio is None:
                raise ValueError(f'{key}: площадь {1e6*target:.5f} мм² недостижима при заданных углах.')
            sections[key] = build(key, ratio)
        np.testing.assert_allclose([sections[key].area for key in keys], targets, atol=0., rtol=1e-9)
    return sections
