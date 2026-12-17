"""Данные одного комплекта основных и натуральных видов."""

from dataclasses import dataclass

import pandas as pd

from ..config import DiskGeometry
from ..output.exports import ExportPaths


@dataclass(frozen=True)
class DrawingData:
    """Ссылки на результаты текущего расчёта. Координаты передаются без копирования."""

    state: dict
    channel: dict
    profiles: dict
    radials: list
    sections: dict
    blades: dict
    counts: dict
    triangles: dict
    coordinates: pd.DataFrame
    disk: DiskGeometry
    output: ExportPaths
