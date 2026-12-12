"""Аналитические сечения и парные построения по Виноградову."""

import numpy as np
import pandas as pd

from ..geometry.profiles import ukr_section_properties
from .guides import add_construction_layers, draw_construction
from .profiles import (
    draw_camber,
    profile_metal_edges,
    profile_mean_line,
    style_sheet_camber,
)


def profile_drawing(with_tangents):
    import ezdxf

    drawing = ezdxf.new("R2010", units=ezdxf.units.MM)
    for layer in ("SUCTION", "PRESSURE", "EDGES"):
        drawing.layers.new(layer, dxfattribs={"lineweight": 30})
    if with_tangents:
        add_construction_layers(drawing)
    return drawing


def draw_analytic_profile(
    space, section, offset, sheet_sign=None, *, neighbor=False, with_tangents=False, camber=None
):
    """Точный контур в мм. На общем листе ось X направлена по окружности."""
    blade = section.blade
    origin = blade.leading_edge.center - [section.spec.leading_radius_m, 0.0]

    def point(p):
        xy = 1000 * (p - origin)
        if sheet_sign is not None:
            xy = np.stack((sheet_sign * xy[..., 1], -xy[..., 0]), axis=-1)
        return offset + xy

    def layer(side):
        return {"layer": "NEIGHBORS" if neighbor else side}

    controls = point(blade.suction.segments[0].control_points)
    space.add_open_spline(controls, degree=2, dxfattribs=layer("SUCTION"))
    for side, arcs in [
        ("PRESSURE", blade.pressure.segments),
        ("EDGES", (blade.leading_edge, blade.trailing_edge)),
    ]:
        for arc in arcs:
            angles = np.degrees([arc.start_angle, arc.end_angle])
            if sheet_sign is not None:
                angles = sheet_sign * angles - 90.0
            start, end = sorted(angles)
            space.add_arc(point(arc.center), 1000 * arc.radius, start, end, dxfattribs=layer(side))
    if camber is not None:
        # point принимает метры, а сплайн для КОМПАС хранится в миллиметрах.
        draw_camber(space, camber, point(camber.c / 1000))
    if with_tangents:
        draw_construction(space, section, point)


def export_dxf(section, filename, *, blade_count=1, with_tangents=False):
    """Развёртка венца или одиночное сечение в локальных координатах 1:1."""
    from ezdxf import bbox

    drawing = profile_drawing(with_tangents)
    space = drawing.modelspace()
    draw_analytic_profile(space, section, np.zeros(2), with_tangents=with_tangents)
    if blade_count > 1:
        drawing.layers.new("NEIGHBORS", dxfattribs={"lineweight": 30})
    pitch_mm = 1000 * section.spec.pitch_m
    first_pair = list(space)
    for i in range(1, blade_count):
        draw_analytic_profile(space, section, np.array([0.0, -i * pitch_mm]), neighbor=True)
        if i == 1:
            first_pair = list(space)

    # При открытии видны построение и один шаг. Вся развёртка доступна по Zoom Extents.
    bounds = bbox.extents(first_pair)
    drawing.set_modelspace_vport(height=1.25 * max(bounds.size.x, bounds.size.y), center=bounds.center)
    drawing.saveas(filename)


def export_stage2_sheet(sections, profiles, filename):
    """По два профиля на пяти массовых линиях второй ступени в масштабе 1:1."""
    from ezdxf.enums import TextEntityAlignment

    drawing = profile_drawing(with_tangents=True)
    drawing.layers.new("NEIGHBORS", dxfattribs={"lineweight": 30})
    style_sheet_camber(drawing, full_size=True)
    drawing.layers.new("CHANNEL_CIRCLES", dxfattribs={"color": 9, "lineweight": 9})
    drawing.layers.new("CAPTIONS", dxfattribs={"lineweight": 13})
    space = drawing.modelspace()

    def caption(text, x, y, height):
        label = space.add_text(text, dxfattribs={"layer": "CAPTIONS", "height": height})
        label.set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)

    labels = ("Втулка", "25 % расхода", "Среднее сечение", "75 % расхода", "Периферия")
    columns = np.arange(len(labels)) * 52.0
    center_x = columns.mean()
    caption("Профилирование по Виноградову   ·   1:1", center_x, 49, 3.0)
    for j, (x, label) in enumerate(zip(columns, labels)):
        caption(label, x, 40, 1.8)
        for row, sign, y in (("СА2", 1, 25.0), ("РК2", -1, -6.0)):
            section, profile = sections[row, j], profiles[row, j]
            pitch = 1000 * section.spec.pitch_m
            # Центрируем пару контуров внутри её колонки.
            tangential = profile["polygon"][:, 1] - section.blade.leading_edge.center[1]
            middle = (1000 * (tangential.min() + tangential.max()) + pitch) / 2
            offset = np.array([x - sign * middle, y])
            # Сдвиг на шаг даёт правую лопатку СА2 и левую лопатку зеркального вида РК2.
            split, directions = profile_metal_edges(profile)[:2]
            _, camber = profile_mean_line(profile, split, directions)
            draw_analytic_profile(
                space, section, offset + [sign * pitch, 0.0], sign, with_tangents=(j == 0), camber=camber
            )
            draw_analytic_profile(space, section, offset, sign, neighbor=True, camber=camber)

            centers = profile["inscribed_circle_centers"]
            distances = np.r_[0.0, np.linalg.norm(np.diff(centers, axis=0), axis=1).cumsum()]
            sample = np.unique(np.searchsorted(distances, np.linspace(0.0, distances[-1], 8)))
            origin = section.blade.leading_edge.center - [section.spec.leading_radius_m, 0.0]
            for k in sample:
                cx, cy = 1000 * (centers[k] - origin)
                space.add_circle(
                    offset + [sign * cy, -cx],
                    500 * profile["local_width"][k],
                    dxfattribs={"layer": "CHANNEL_CIRCLES"},
                )
    caption("Сопловой аппарат СА2", center_x, 33, 2.2)
    caption("Рабочее колесо РК2", center_x, 1, 2.2)
    drawing.set_modelspace_vport(height=160, center=(center_x, 15))
    drawing.saveas(filename)


ROW_TAGS = {"СА1": "SA1", "РК1": "RK1", "СА2": "SA2", "РК2": "RK2"}


def export_sections(output, sections, profiles):
    (output.dxf / "Сечения").mkdir(exist_ok=True)

    geometry_rows = []
    for (row, index), section in sections.items():
        p = profiles[row, index]
        hub = row in ("СА2", "РК2") and index == 0
        export_dxf(
            section,
            output.dxf / "Сечения" / f"{ROW_TAGS[row]}_{index}.dxf",
            blade_count=p["Z"] if hub else 1,
            with_tangents=hub,
        )
        geometry_rows.append(
            {
                "Венец": row,
                "Сечение": index,
                "Доля расхода": p["mass_fraction"],
                "r, мм": 1000 * p["radius"],
                "Z": p["Z"],
                "Шаг, мм": 1000 * p["pitch"],
                "x входа, мм": 1000 * p["x_le_m"],
                "x выхода, мм": 1000 * p["x_te_m"],
                "F по дугам, мм²": 1e6 * section.area,
                "F по контуру, мм²": 1e6 * ukr_section_properties(p["polygon"])["F"],
                "Отношение длин касательных": section.ratio,
            }
        )
    section_geometry = pd.DataFrame(geometry_rows)
    section_geometry.to_csv(
        output.csv / "section_geometry.csv", index=False, encoding="utf-8-sig", float_format="%.11g"
    )
    export_stage2_sheet(sections, profiles, output.dxf / "1to1RESULT Профилирование СА2 и РК2.dxf")
    return section_geometry
