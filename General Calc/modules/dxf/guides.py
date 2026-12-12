"""Касательные и нормали построений Виноградова."""

import numpy as np

from ..config import SUCTION_TANGENT_COUNT

TANGENTS = "VINOGRADOV_TANGENTS"
NORMALS = "VINOGRADOV_NORMALS"


def tangent_segments(blade):
    """Спинка по рис. 2.2 Виноградова и касательные к дугам корытца, в метрах."""
    a, b, c = blade.suction.segments[0].control_points
    # Одноимённые деления AB и BC задают касательные к точной параболе.
    if SUCTION_TANGENT_COUNT < 2:
        raise ValueError("Нужны обе крайние касательные к спинке")
    for t in np.linspace(0.0, 1.0, SUCTION_TANGENT_COUNT):
        yield (1 - t) * a + t * b, (1 - t) * b + t * c
    for arc in blade.pressure.segments:
        half_angle = (arc.end_angle - arc.start_angle) / 2
        mid_angle = arc.start_angle + half_angle
        vertex = arc.center + arc.radius / np.cos(half_angle) * np.array(
            [np.cos(mid_angle), np.sin(mid_angle)]
        )
        yield arc.evaluate(0), vertex
        yield vertex, arc.evaluate(1)


def pressure_normals(section):
    """Направления радиусов корытца в точках касания и на стыке дуг, в метрах."""
    blade = section.blade
    arcs = blade.pressure.segments
    # Центры могут лежать за пределами вида. Обрезаем нормали со стороны канала.
    reach = 0.085 * section.spec.axial_width_m
    for i, arc in enumerate(arcs):
        contact = arc.evaluate(0.0)
        start = blade.leading_edge.center if i == 0 else contact
        yield start, contact + (arc.center - contact) * min(1.0, reach / arc.radius)
    arc = arcs[-1]
    contact = arc.evaluate(1.0)
    yield blade.trailing_edge.center, contact + (arc.center - contact) * min(1.0, reach / arc.radius)


def add_construction_layers(doc, *, with_normals=True):
    if TANGENTS not in doc.layers:
        doc.layers.new(TANGENTS, dxfattribs={"color": 150, "lineweight": 9})
    if with_normals and NORMALS not in doc.layers:
        doc.layers.new(NORMALS, dxfattribs={"color": 30, "lineweight": 9})


def draw_construction(space, section, point):
    """Тонкие отключаемые слои в той же системе координат, что и контур."""
    for start, end in tangent_segments(section.blade):
        space.add_line(point(start), point(end), dxfattribs={"layer": TANGENTS})
    if NORMALS in space.doc.layers:
        for start, end in pressure_normals(section):
            space.add_line(point(start), point(end), dxfattribs={"layer": NORMALS})
