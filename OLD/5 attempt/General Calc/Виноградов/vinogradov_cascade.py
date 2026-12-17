"""Совместимость со старыми импортами. Реализация находится в modules."""

import sys
from pathlib import Path

# Поддержка запуска из папки «Виноградов» и импорта из General Calc.
project = str(Path(__file__).resolve().parents[1])
if project not in sys.path:
    sys.path.insert(0, project)

from modules.config import SUCTION_TANGENT_COUNT
from modules.geometry.curves import CircularArc
from modules.dxf.construction import draw_analytic_profile as draw_profile
from modules.dxf.construction import (
    export_dxf,
    export_stage2_sheet,
    profile_drawing,
)
from modules.dxf.guides import (
    NORMALS,
    TANGENTS,
    add_construction_layers,
    draw_construction,
    pressure_normals,
    tangent_segments,
)
from modules.geometry.vinogradov import (
    ProfileSpec,
    Section,
    SectionProfile,
    arc_split,
    build_two_circle_pressure_profile,
    candidates,
    construct,
    main_sections,
    roots_on_grid,
    signed_integral,
)
from modules.geometry.vinogradov import analytic_walls as walls

__all__ = [
    "NORMALS",
    "SUCTION_TANGENT_COUNT",
    "TANGENTS",
    "CircularArc",
    "ProfileSpec",
    "Section",
    "SectionProfile",
    "add_construction_layers",
    "arc_split",
    "build_two_circle_pressure_profile",
    "candidates",
    "construct",
    "draw_construction",
    "draw_profile",
    "export_dxf",
    "export_stage2_sheet",
    "main_sections",
    "pressure_normals",
    "profile_drawing",
    "roots_on_grid",
    "signed_integral",
    "tangent_segments",
    "walls",
]
