"""Координаты для импорта в CAD, меридиональные контуры и треугольники."""

import numpy as np
import pandas as pd

from .profiles import (
    CAD_SECTIONS,
    CAD_VECTORS,
    CAD_VENETS,
    add_profile_layers,
    blade_sheet_coordinates,
    common_velocity_vertices,
    draw_blade_splines,
    draw_profile_pair,
    split_profile,
    profile_metal_edges,
    profile_mean_line,
    stage2_circles,
)
from .sheet import TurbineSheet
from .stage import draw_velocity_vectors


def export_meridional_polylines(paths, channel, profiles):
    """Двумерные меридиональные ломаные DXF и координаты их вершин XY."""
    import ezdxf

    target = paths.txt / "Проточная часть"
    target.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2010", units=ezdxf.units.MM)
    doc.header["$MEASUREMENT"] = 1
    msp = doc.modelspace()
    contour = channel["contour"].drop_duplicates("x")
    x_wall, r_hub, r_tip = (contour[["x", "rhub", "rtip"]].to_numpy() * 1000).T
    x_station = channel["stations"]["x"].to_numpy() * 1000

    def walls(x):
        return np.interp(x, x_wall, r_hub), np.interp(x, x_wall, r_tip)

    def radius(x, fraction):
        hub, tip = walls(x)
        return np.sqrt(hub**2 + fraction * (tip**2 - hub**2))

    def write_polyline(path, x, r, layer, color):
        points = np.round(np.column_stack((x, r)), 9)
        np.savetxt(path, points, fmt="%.9f")
        doc.layers.new(layer, dxfattribs={"color": color})
        msp.add_lwpolyline(points, format="xy", close=False, dxfattribs={"layer": layer})

    edge_x_all, middle_x, middle_fraction = [], [], []
    for row in channel["blade_rows"].itertuples(index=False):
        edges, fractions = [], []
        for j in range(5):
            profile = profiles[row.name, j]
            split, *_ = profile_metal_edges(profile)
            axial = profile["x_le_m"] * 1000 + split[:, 0]
            edges.append(axial)
            # Сохраняем место расчётного сечения в площади кольца.
            hub, tip = walls(row.x_te * 1000)
            radial = profile["radius"] * 1000
            fraction = (radial**2 - hub**2) / (tip**2 - hub**2)
            if not -1e-8 <= fraction <= 1 + 1e-8:
                raise ValueError(f"{row.name}/{j}: радиус сечения вне расчётного венца")
            fractions.append(float(np.clip(fraction, 0, 1)))

        x_le, x_te = np.round(np.asarray(edges).T, 9)
        edge_x_all.extend((x_le, x_te))
        middle_x.extend((x_le[2], x_te[2]))
        middle_fraction.extend((fractions[2], fractions[2]))
        edge_dir = target / "Кромки" / row.name
        edge_dir.mkdir(parents=True, exist_ok=True)
        row_tag = ("SA" if row.kind == "СА" else "RK") + str(row.stage)
        for name, x, end, color in (("Передняя кромка", x_le, "LE", 3), ("Задняя кромка", x_te, "TE", 6)):
            write_polyline(edge_dir / f"{name}.txt", x, radius(x, fractions), f"{row_tag}_{end}", color)

    # Прямые стенки задаём по станциям, криволинейный участок сопла - по контуру.
    # Включаем абсциссы кромок, чтобы ломаные пересекались в опорных сечениях.
    x_guide = np.unique(
        np.round(
            np.concatenate(
                (
                    x_station,
                    x_wall[x_wall > x_station[-2]],
                    *edge_x_all,
                )
            ),
            9,
        )
    )
    middle = np.interp(x_guide, middle_x, middle_fraction)
    write_polyline(target / "Осевая линия.txt", x_guide[[0, -1]], np.zeros(2), "AXIS", 8)
    for name, fraction, layer, color in (
        ("Линия втулочного сечения", 0.0, "HUB", 5),
        ("Линия среднего сечения", middle, "MID", 4),
        ("Линия периферии", 1.0, "TIP", 1),
    ):
        write_polyline(target / f"{name}.txt", x_guide, radius(x_guide, fraction), layer, color)
    height = float(np.max(r_tip))
    doc.set_modelspace_vport(height * 1.2, (float((x_guide[0] + x_guide[-1]) / 2), height / 2))
    drawing = paths.dxf / "Проточная часть" / "meridional_2d.dxf"
    drawing.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(drawing)


def export_stage2_data(paths, profiles, triangles, strength):
    import ezdxf
    from ezdxf.enums import TextEntityAlignment

    for directory in (
        paths.csv / "profiles",
        paths.dxf / "profiles",
        paths.txt / "profiles",
        paths.csv / "triangles",
        paths.txt / "triangles",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    def new_dxf():
        doc = ezdxf.new("R2010")
        doc.units = ezdxf.units.MM
        for layer, color in (
            ("PROFILE", 7),
            ("NEIGHBOR", 8),
            ("CIRCLES", 4),
            ("THROAT", 30),
            ("U", 7),
            ("W", 30),
            ("C", 5),
            ("LABELS", 7),
        ):
            doc.layers.new(layer, dxfattribs={"color": color})
        add_profile_layers(doc)
        return doc, doc.modelspace()

    def label(msp, value, x, y, height):
        msp.add_text(value, dxfattribs={"height": height, "layer": "LABELS"}).set_placement(
            (x, y), align=TextEntityAlignment.LEFT
        )

    def point_file(path, xy):
        np.savetxt(path, np.column_stack((xy, np.zeros(len(xy)))), fmt="%.9f")

    sheet, sheet_space = new_dxf()
    for col, (j, key, _) in enumerate(CAD_SECTIONS):
        for row, (name, tag) in enumerate(CAD_VENETS):
            p = profiles[name, j]
            prefix = f"{tag}_{key}"
            contour = p["polygon"] * 1000
            walls, split, directions = split_profile(p)
            camber_points, camber = profile_mean_line(p, split, directions)
            section_name = {"root": "Втулка", "middle": "Среднее", "tip": "Периферия"}[key]
            kompas_dir = paths.txt / "Точки профилей" / name.removesuffix("2") / section_name
            kompas_dir.mkdir(parents=True, exist_ok=True)
            for suffix, title, points in (
                ("camber", "Средняя линия", camber_points),
                ("suction", "Спинка", walls["suction"]["points"]),
                ("pressure", "Корытце", walls["pressure"]["points"]),
            ):
                point_file(paths.txt / "profiles" / f"{prefix}_{suffix}.txt", points)
                point_file(kompas_dir / f"{title}.txt", points)
            np.testing.assert_allclose(contour[0], contour[-1], rtol=0, atol=1e-9)
            pd.DataFrame(contour, columns=["x_mm", "y_mm"]).to_csv(
                paths.csv / "profiles" / f"{prefix}_closed.csv", index=False, float_format="%.9f"
            )
            doc, msp = new_dxf()
            draw_blade_splines(msp, walls, camber, lambda points: points)
            doc.saveas(paths.dxf / "profiles" / f"{prefix}.dxf")

            shift = np.array([col * 145.0, -row * 155.0])
            xy = blade_sheet_coordinates(contour[:-1], name) + shift
            pitch = p["pitch"] * 1000

            def view(points):
                return blade_sheet_coordinates(points, name) + shift

            draw_profile_pair(sheet_space, p, walls, camber, view, hub=(j == 0))
            centers, diameter, reduced, distance, sample = stage2_circles(p)
            pd.DataFrame(
                {
                    "x_mm": centers[:, 0],
                    "y_mm": centers[:, 1],
                    "axis_mm": distance,
                    "diameter_mm": diameter,
                    "reduced_diameter_mm": reduced,
                }
            ).to_csv(paths.csv / "profiles" / f"{prefix}_circles.csv", index=False, float_format="%.9f")
            view_centers = blade_sheet_coordinates(centers, name) + shift
            for i in sample:
                sheet_space.add_circle(
                    tuple(view_centers[i]), diameter[i] / 2, dxfattribs={"layer": "CIRCLES"}
                )
            a, b = blade_sheet_coordinates(p["throat_contacts"] * 1000, name) + shift
            sheet_space.add_line(tuple(a), tuple(b), dxfattribs={"layer": "THROAT"})
            label(sheet_space, f"{tag} {key}", shift[0], xy[:, 1].max() + pitch + 9.0, 3.0)
    sheet.saveas(paths.dxf / "stage2_profiles_channels.dxf")

    doc, msp = new_dxf()
    records = []
    extent = np.ptp(np.vstack(list(triangles.values())), axis=0) + [130.0, 100.0]
    for col, (_, key, _) in enumerate(CAD_SECTIONS):
        for row, station in enumerate(("inlet", "outlet")):
            vertices = triangles[key, station]
            point_file(paths.txt / "triangles" / f"RK2_{key}_{station}.txt", vertices)
            shift = np.array([col, -row]) * extent
            moved = vertices + shift
            for a, b, vector, _ in CAD_VECTORS:
                msp.add_line(tuple(moved[a]), tuple(moved[b]), dxfattribs={"layer": vector})
                x, y = (moved[a] + moved[b]) / 2
                label(msp, vector.lower(), x + 7.0, y + 7.0, 13.0)
            label(msp, f"RK2 {key} {station}", shift[0], moved[:, 1].max() + 35.0, 17.0)
            for vertex, point, drawing_point in zip(("O", "A", "B"), vertices, moved):
                records.append(
                    {
                        "section": key,
                        "station": station,
                        "vertex": vertex,
                        "x_mm": point[0],
                        "y_mm": point[1],
                        "z_mm": 0.0,
                        "drawing_x_mm": drawing_point[0],
                        "drawing_y_mm": drawing_point[1],
                    }
                )
    doc.saveas(paths.dxf / "stage2_velocity_triangles.dxf")
    pd.DataFrame(records).to_csv(paths.csv / "triangles" / "vertices.csv", index=False, float_format="%.9f")

    strength["table"].loc[lambda t: t.rotor == 2].to_csv(
        paths.csv / "RK2_strength.csv", index=False, float_format="%.10g"
    )
    strength["rotor_results"][2]["geometry_table"].to_csv(
        paths.csv / "RK2_section_properties.csv", index=False, float_format="%.10g"
    )


# Лист А0. Координаты модели соответствуют миллиметрам на бумаге.


def export_common_velocity_triangles(triangles, paths):
    """Три совмещённые пары 1:1 и координаты их вершин в общей системе листа."""
    import csv

    sheet = TurbineSheet()
    filename = paths.dxf / "stage2_velocity_common_origin.dxf"
    labels = (("root", "КОРНЕВОЕ СЕЧЕНИЕ"), ("middle", "СРЕДНЕЕ СЕЧЕНИЕ"), ("tip", "ПЕРИФЕРИЙНОЕ СЕЧЕНИЕ"))
    rows = []
    for i, (key, title) in enumerate(labels):
        o = np.array([i * 1170.0, 0.0])
        sheet.text(title + "  -  1 мм = 1 м/с", o + [0, 65], 16, align="center")
        sheet.text("O", o + [0, 17], 13, align="center")
        sheet.line(o - [420, 0], o + [330, 0], "AXIS")
        for station, index in (("inlet", "1"), ("outlet", "2")):
            geometry = common_velocity_vertices(triangles[key, station])
            draw_velocity_vectors(sheet, geometry + o, index, annotation_scale=5.0)
            for vertex, xy, draw_xy in zip(("O", "C", "W"), geometry, geometry + o, strict=True):
                rows.append((key, station, vertex, *xy, 0.0, *draw_xy))
    sheet.doc.set_modelspace_vport(360, (1080, -65))
    sheet.doc.saveas(filename)
    points_path = paths.csv / "triangles" / "common_origin_vertices.csv"
    points_path.parent.mkdir(parents=True, exist_ok=True)
    with points_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("section", "station", "vertex", "x_mm", "y_mm", "z_mm", "drawing_x_mm", "drawing_y_mm")
        )
        writer.writerows(rows)
    return filename
