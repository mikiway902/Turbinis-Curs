"""Дополнительные прогоны метода УКР из проекта для сравнения с verify.py."""

import math
import sys
from pathlib import Path

import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0, str(root))
from modules.config import DiskGeometry
from modules.mechanics.disks import disk_case
from modules.mechanics.materials import STRENGTH_REQUIREMENTS

disk = DiskGeometry(8, 42.5, 6, (28.83, 35.5, 49.5), (14.78, 24.785), (12.2, 9.46), 5.75, 0.75)
rows = []
for d in pd.read_csv(root / "export/CSV/disk_summary.csv").itertuples():
    b = {
        "R": d.r_rim_mm,
        "width": d.width_mm,
        "N": d.N_blade_N,
        "Z": d.Z,
        "rho": 8400,
        "omega": 30700 * math.pi / 30,
    }
    for count in (32, 64, 128, 256, 512):
        field, info = disk_case(disk, b, d.T_center_K, d.T_rim_K, count, requirements=STRENGTH_REQUIREMENTS)
        rows.append(
            [
                d.rotor,
                len(field) // 2,
                info["center_MPa"],
                field.st.iloc[-1],
                info["known_min_margin"],
                info["balance_N"],
            ]
        )
table = pd.DataFrame(
    rows, columns=["РК", "Колец", "Центр, МПа", "Обод σt, МПа", "Мин. известный запас", "Невязка, Н"]
)
table.to_csv(here / "mesh.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
print(table.to_string(index=False))
