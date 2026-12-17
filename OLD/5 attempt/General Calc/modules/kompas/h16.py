"""Лист А1 второй ступени H16-49. Из General Calc запустить python -m modules.kompas.h16."""

from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
import numpy as np

from ..dxf.profiles import (
    CAD_SECTIONS,
    add_profile_layers,
    blade_sheet_coordinates,
    draw_profile_pair,
    edge_chord,
    profile_mean_line,
    profile_metal_edges,
    split_profile,
    stage2_circles,
)
from ..dxf.stage import add_reduced_channels
from ..dxf.unit import unit_thickness_circle
from ..h16_selection import build
from . import blades
from .runtime import kompas_session, load_sdk

CASE = "H16-49"
NAME = "Лопатки — ступень 2 — H16-49"


class H16Source(blades.Source):
    """Данные для штатного генератора «Лопатки» без чтения ведомостей А20-14."""

    def __init__(self, model):
        profiles = model["profiles"]
        self.counts = {name: profiles[name, 0]["Z"] for name in blades.ROWS}
        self.sp = ezdxf.new("R2010", units=ezdxf.units.MM).modelspace()
        add_profile_layers(self.sp.doc)
        self.rows, self.dimensions, self.rho = [], [], []
        self.velocity, self.flow_angles = {}, []
        omega = model["state"]["n"] * np.pi / 30
        for col, (j, key, _) in enumerate(CAD_SECTIONS):
            cut = model["radials"][1]["blade_sections"].iloc[j]
            sa, rk = [profiles[name, j] for name in blades.ROWS]
            np.testing.assert_allclose(rk["radius"], cut.out_r, rtol=0, atol=1e-10)
            # ρ подписана у СА2 на радиусе выхода СА, включая периферию зазора.
            gas = model["radials"][1]["sections"].iloc[j]
            np.testing.assert_allclose(sa["radius"], gas.in_r, rtol=0, atol=1e-10)
            self.rho.append(blades.mm(gas.rho, 3))
            self.rows.append(
                {
                    "r₁, мм": sa["radius"] * 1000,
                    "r₂, мм": rk["radius"] * 1000,
                    "α₀, °": sa["beta_in_flow"],
                    "α₁, °": sa["beta_out_actual_flow"],
                    "β₁, °": rk["beta_in_flow"],
                    "β₂, °": rk["beta_out_actual_flow"],
                    "α₀л, °": sa["beta_in_metal"],
                    "α₁л, °": sa["beta_out_metal"],
                    "β₁л, °": rk["beta_in_metal"],
                    "β₂л, °": rk["beta_out_metal"],
                }
            )
            # Сечения по долям расхода в пределах пера. Ось потока на листе направлена вниз.
            a = np.radians(cut.in_alpha)
            c1 = -cut.in_c * np.array([np.cos(a), np.sin(a)])
            c2 = np.array([cut.out_cu, -cut.out_ca])
            for side, c, r in (("inlet", c1, cut.in_r), ("outlet", c2, cut.out_r)):
                self.velocity[key, side, "C"] = c
                self.velocity[key, side, "W"] = c + [omega * r, 0]
                self.flow_angles.extend(self.vector_angles(key, side))
            np.testing.assert_allclose(
                self.flow_angles[-4:],
                [cut.in_alpha, cut.in_beta, 90.0, cut.out_beta],
                atol=1e-8,
                rtol=0,
            )
            channels = [
                self.pair(profiles[name, j], name, j == 0) for name in blades.ROWS
            ]
            add_reduced_channels(
                self.sp, channels, blades.CENTERS[col], blades.CHANNEL_CENTER_Y, 1.0
            )

    def pair(self, p, name, hub):
        def view(points):
            return blade_sheet_coordinates(points, name)

        walls, split, directions = split_profile(p)
        _, camber = profile_mean_line(p, split, directions)
        draw_profile_pair(self.sp, p, walls, camber, view, hub=hub, with_normals=False)
        b, gamma = edge_chord(split)
        pitch = 1000 * p["pitch"]
        self.dimensions.append(
            {
                "pitch_mm": pitch,
                "width_mm": 1000 * p["bax"],
                "chord_mm": b,
                "gamma_deg": gamma,
            }
        )
        centers, widths, reduced, distance, sample = stage2_circles(p)
        axis = view(centers)
        self.sp.add_lwpolyline(axis, dxfattribs={"layer": "AXIS"})
        for k in sample:
            self.sp.add_circle(axis[k], widths[k] / 2, dxfattribs={"layer": "CIRCLES"})
        c1, c2, r1, r2 = profile_metal_edges(p)[3:]
        cmax, rmax = unit_thickness_circle(p)
        shift = np.array([0.0, pitch])
        for layer, center, radius in [
            ("PROFILE_EDGES", c1, r1),
            ("PROFILE_EDGES", c2 + shift, r2),
            ("PROFILE_DMAX", cmax + shift, rmax),
        ]:
            self.sp.add_circle(view(center), radius, dxfattribs={"layer": layer})
        return axis, widths, reduced, distance, sample


def finish_sheet(app, path, source, sdk):
    """Штамп и автоматические линейные размеры до сотых для H16-49."""
    c = sdk.constants
    fields = {c.ksStDescription: CASE, c.ksStPartNumber: "Лопатки второй ступени"}
    lengths = [
        dims[key]
        for dims in source.dimensions
        for key in ("chord_mm", "pitch_mm", "width_mm")
    ]
    for read_only in (False, True):
        doc = app.GetDocuments().Open(str(path), False, read_only)
        if doc is None:
            raise RuntimeError(path)
        try:
            stamp = doc.GetLayoutSheets().GetItem(0).GetStamp()
            views = sdk.IKompasDocument2D(doc).GetViewsAndLayersManager().GetViews()
            profile, vectors = views.GetView(1), views.GetView(2)
            scale = vectors.GetScale()
            blades.near(scale, blades.VELOCITY_SCALE)
            lines = sdk.ISymbols2DContainer(profile).GetLineDimensions()
            if lines.GetCount() != len(lengths):
                raise ValueError("Неполный комплект линейных размеров")
            for key, value in fields.items():
                cell = stamp.GetText(key)
                if read_only:
                    if cell.GetStr() != value:
                        raise ValueError((key, cell.GetStr(), value))
                else:
                    cell.SetStr(value)
            for i, value in enumerate(lengths):
                dim = lines.GetLineDimension(i)
                text = sdk.IDimensionText(dim)
                if read_only:
                    if (
                        not text.IsAutoNominalValue()
                        or text.GetNominalText().GetStr() != blades.mm(value)
                    ):
                        raise ValueError((i, text.GetNominalText().GetStr(), value))
                    blades.near(text.GetNominalValue(), value)
                else:
                    text.SetAutoNominalValue(True)
                    text.SetAccuracy(2)
                    blades.commit(dim)
            if read_only:
                angles = sdk.ISymbols2DContainer(vectors).GetAngleDimensions()
                blades.check_dims(sdk, angles, source.flow_angles, "αβαβ" * 3)
                for col in range(3):
                    obj = angles.GetAngleDimension(4 * col + 2)
                    blades.near(
                        [obj.GetShelfX() * scale, obj.GetShelfY() * scale],
                        [blades.CENTERS[col] + 28, 96.0],
                    )
            else:
                # Разводим полки α₂ с линией окружной скорости на выходе.
                angles = sdk.ISymbols2DContainer(vectors).GetAngleDimensions()
                for col in range(3):
                    obj = angles.GetAngleDimension(4 * col + 2)
                    blades.assign(obj, X3=obj.GetX3(), Y3=obj.GetY3())
                    blades.commit(
                        blades.assign(
                            obj,
                            ShelfX=(blades.CENTERS[col] + 28) / scale,
                            ShelfY=96.0 / scale,
                        )
                    )
                stamp.Update()
                if not doc.Save():
                    raise RuntimeError(path)
        finally:
            doc.Close(c.kdDoNotSaveChanges)


def export():
    root = Path(__file__).resolve().parents[2] / "export"
    source = H16Source(build(CASE))
    sdk, bin_dir = load_sdk()
    targets = {
        ".cdw": root / "CDW" / CASE / (NAME + ".cdw"),
        ".pdf": root / "PDF/Основной" / CASE / (NAME + ".pdf"),
        ".png": root / "PNG/H16" / (NAME + ".png"),
    }
    with TemporaryDirectory(dir=root / "CDW") as folder:
        path = Path(folder) / (NAME + ".cdw")
        with kompas_session(sdk, bin_dir) as app:
            if app.GetDocuments().GetItemByFilePath(str(targets[".cdw"])) is not None:
                raise RuntimeError("Выходной лист H16-49 уже открыт в КОМПАС.")
            blades.create(app, path, source, sdk)
            blades.place_labels(app, path, sdk)
            blades.verify(app, path, source, sdk)
            finish_sheet(app, path, source, sdk)
            if not blades.preview(app, bin_dir, path):
                raise RuntimeError("Нужны конвертер PDF КОМПАС и pdftoppm.")
        for ext, dest in targets.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(ext).replace(dest)
            print(dest)


if __name__ == "__main__":
    export()
