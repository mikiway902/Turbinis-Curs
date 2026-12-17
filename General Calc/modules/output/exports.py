"""Структура каталога выгрузки и запись расчётных ведомостей."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..mechanics.disks import disk_shape


class ExportPaths:
    """Сначала формат файла, затем комплект чертежей или отдельный расчётный вариант."""

    def __init__(self, root, variant, *, case=None):
        self.root = Path(root)
        if case is not None and (not case or case in (".", "..") or Path(case).name != case):
            raise ValueError("Для варианта требуется имя одной вложенной папки")
        self.case = case

        def directory(ext):
            path = self.root / ext
            if ext in ("DXF", "PDF", "JPEG") or variant not in ("Основной", "1TO1"):
                path /= variant
            if case:
                path /= case
            path.mkdir(parents=True, exist_ok=True)
            return path

        self.dxf = directory("DXF")
        self.pdf = directory("PDF")
        self.jpeg = directory("JPEG")
        self.csv = directory("CSV")
        self.txt = directory("TXT")
        self.tbl = directory("TBL")
        self.png = directory("PNG")
        self.md = directory("MD")


def write_tables(folder, tables, *, precision=11):
    """Сохраняет переданные таблицы с именами файлов и заголовками для Excel."""
    for filename, frame in tables.items():
        frame.to_csv(folder / filename, index=False, encoding="utf-8-sig", float_format=f"%.{precision}g")


def write_blisk_sections(output, disk, profiles, blades, signature):
    # Связь между чертежами, расчётом и глобальными координатами укладки.
    from hashlib import sha256

    disk_nodes = []
    for i, b in blades.items():
        rs, hs = disk_shape(disk, b)
        for r, h_i in zip(rs, hs):
            disk_nodes.append(
                dict(rotor=i, r_mm=r, width_mm=h_i, x_left_mm=b["xc"] - h_i / 2, x_right_mm=b["xc"] + h_i / 2)
            )
        folder = output.txt / "blisk_sections" / f"RK{i}"
        folder.mkdir(parents=True, exist_ok=True)
        for j in range(5):
            p = profiles[f"РК{i}", j]
            xy = p["polygon"] + [p["x_le_m"], p["tangential_shift_m"]]
            # Радиус сечения постоянен. Угол развёртки в радианах, X вдоль оси.
            r = p["radius"]
            xyz = np.column_stack([xy[:, 0], r * np.sin(xy[:, 1] / r), r * np.cos(xy[:, 1] / r)]) * 1000
            np.savetxt(folder / f"{j}.txt", xyz, fmt="%.9f")
            np.testing.assert_allclose(np.hypot(xyz[:, 1], xyz[:, 2]), r * 1000, atol=1e-8)
    disk_nodes = pd.DataFrame(disk_nodes)
    blisk_id = sha256(
        signature.encode()
        + disk_nodes.to_csv(index=False, float_format="%.9f").encode()
        + str((disk.bolt_radius_mm, disk.bolt_count, disk.bolt_diameter_mm)).encode()
    ).hexdigest()
    (output.txt / "blisk_id.txt").write_text(blisk_id + "\n", encoding="utf-8")
    return disk_nodes, blisk_id
