"""Два комплекта чертежей и координаты одного расчёта."""

from ..dxf.assembly import sheet_four, sheet_three
from ..dxf.blisk import sheet_two
from ..dxf.checks import check_cad, verify_xyz
from ..dxf.construction import export_sections
from ..dxf.coordinates import (
    export_common_velocity_triangles,
    export_meridional_polylines,
    export_stage2_data,
)
from ..dxf.package import export_unit_set
from ..dxf.render import render_stage2_dxf
from ..dxf.stage import make_stage2_dxf
from ..primary import drawing
from .exports import write_blisk_sections, write_tables
from .release import sections
from .tables import write_coordinates


def export_drawings(model, output):
    d = drawing(model, output)
    (output.txt / "geometry_id.txt").write_text(
        model["signature"] + "\n", encoding="utf-8"
    )
    data = sections(output, d.profiles)
    geom = export_sections(output, d.sections, d.profiles)
    write_coordinates(output, d.coordinates)
    nodes, bid = write_blisk_sections(
        output, d.disk, d.profiles, d.blades, model["signature"]
    )
    verify_xyz(d)
    strength = {"table": model["life"]["zones"], "rotor_results": model["rotors"]}
    export_stage2_data(output, d.profiles, d.triangles, strength)
    export_meridional_polylines(output, d.channel, d.profiles)
    export_common_velocity_triangles(d.triangles, output)
    sheet_path = make_stage2_dxf(
        d.profiles,
        d.triangles,
        d.radials[1]["blade_sections"],
        d.state,
        output.dxf / "stage2_axial_A0.dxf",
    )
    render_stage2_dxf(
        sheet_path,
        output.pdf / (sheet_path.stem + ".pdf"),
        output.jpeg / (sheet_path.stem + ".jpeg"),
    )
    for sheet in (sheet_two, sheet_three, sheet_four):
        sheet(d)
    checks = check_cad(d)
    write_tables(
        output.csv, {"disk_geometry.csv": nodes, "cad_checks.csv": checks}, precision=12
    )
    _, unit = export_unit_set(d, checks, bid)
    return data, geom, checks, unit
