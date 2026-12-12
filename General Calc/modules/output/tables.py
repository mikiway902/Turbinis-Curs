"""Координатная таблица РК2 для листов DXF, CSV и КОМПАС."""

import numpy as np
import pandas as pd

from ..dxf.profiles import CAD_SECTIONS, split_profile
from ..geometry.profiles import _book_max_inscribed_circle


def sample_wall_for_table(points, count=10):
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    # Косинусное распределение целевых расстояний сгущает точки у обеих кромок.
    targets = distance[-1] * (1 - np.cos(np.linspace(0, np.pi, count))) / 2
    indices = [np.argmin(np.abs(distance - target)) for target in targets]
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Недостаточно исходных узлов для таблицы профиля")
    return points[indices]


def rk2_coordinates(profiles):
    section_labels = {"tip": "I–I Периферийное", "middle": "II–II Среднее", "root": "III–III Втулочное"}
    coordinate_points = []
    coordinate_columns = []
    for section, key, _ in reversed(CAD_SECTIONS):
        profile = profiles["РК2", section]
        # Уточняем центр на контуре для округления координат до сотых долей мм.
        center, _ = _book_max_inscribed_circle(profile["polygon"], tolerance=5e-8)
        walls, _, _ = split_profile(profile)
        for side, label in (("suction", "Спинка"), ("pressure", "Корытце")):
            coordinate_points.append(sample_wall_for_table(walls[side]["points"]) - center * 1000)
            coordinate_columns.extend((section_labels[key], label, axis) for axis in ("X", "Y"))

    coordinate_table = pd.DataFrame(
        np.hstack(coordinate_points),
        index=pd.RangeIndex(1, 11, name="№"),
        columns=pd.MultiIndex.from_tuples(coordinate_columns),
    ).round(2)
    return coordinate_table


def write_coordinates(output, coordinate_table):
    coordinate_csv = output.csv / "Координаты профиля РК2.csv"
    coordinate_tbl = output.tbl / coordinate_csv.with_suffix(".tbl").name
    csv_table = coordinate_table.copy()
    csv_table.columns = [" / ".join(label) for label in csv_table.columns]
    csv_table.to_csv(coordinate_csv, encoding="utf-8-sig", float_format="%.2f")
    return coordinate_csv, coordinate_tbl
