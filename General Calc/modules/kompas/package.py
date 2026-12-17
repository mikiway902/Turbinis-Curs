"""Листы и фрагменты КОМПАС по расчётной геометрии, без зависимости от ручной модели."""

import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import ezdxf
import numpy as np

from ..dxf.profiles import split_profile
from ..geometry.cascade import geometry_id
from ..primary import calculate
from . import sections
from .blades import SheetView, assign, commit, near, preview
from .blisk_model import document
from .runtime import kompas_session, load_sdk

CHANNEL_ORIGIN_MM = np.array([208.0, 120.0])
CHANNEL_SCALE = 4.0

DRAWINGS = {
    "Блиск": ("02_blisk_A1", 1, "blisk_A1"),
    "Продольный разрез": ("03_longitudinal_A0", 0, "longitudinal"),
    "Поперечные разрезы": ("04_transverse_A0", 0, "transverse"),
}


def label(v, at, text, height, align=1, angle=0):
    obj = v.coords(v.g.GetDrawingTexts().Add(), **{"": at})
    assign(obj, Allocation=align, Angle=angle)
    t = v.sdk.IText(obj)
    t.SetStr(text)
    line = t.GetTextLine(0)
    assign(
        v.sdk.ITextFont(line.GetTextItem(0)),
        FontName="GOST Type AU",
        Height=height,
        Italic=True,
    )
    line.Add().SetStr("")
    commit(obj)


def render(v, item):
    """Перенос векторного листа DXF в редактируемые примитивы на бумаге."""
    d = item.dxf
    kind = item.dxftype()
    style = (
        1
        if d.layer in ("SECTION", "BLADES", "CASING", "HOLES", "FRAME")
        else 3
        if d.layer == "AXIS"
        else 2
    )
    if kind == "LINE":
        v.line(tuple(d.start)[:2], tuple(d.end)[:2], style)
    elif kind == "LWPOLYLINE":
        xy = np.array(item.get_points("xy"))
        if item.closed:
            xy = np.vstack([xy, xy[0]])
        v.poly(xy, style)
    elif kind == "CIRCLE":
        circ = v.coords(v.g.GetCircles().Add(), c=tuple(d.center)[:2])
        commit(assign(circ, Radius=d.radius, Style=style))
    elif kind == "ARC":
        arc = v.coords(v.g.GetArcs().Add(), c=tuple(d.center)[:2])
        commit(
            assign(
                arc,
                Radius=d.radius,
                Angle1=d.start_angle,
                Angle2=d.end_angle,
                Direction=True,
                Style=style,
            )
        )
    elif kind == "SPLINE":
        v.spline(item.control_points[:, :2], item)
    elif kind == "SOLID":
        v.poly(np.array([tuple(pt)[:2] for pt in item.vertices(close=True)]), 1)
    elif kind == "TEXT":
        label(
            v,
            tuple(item.get_placement()[1])[:2],
            d.text,
            d.height,
            d.halign,
            d.rotation,
        )
    else:
        raise ValueError(f"Неизвестный объект {kind}")


def paths(root):
    doc = ezdxf.readfile(root / "DXF/Основной/Проточная часть/meridional_2d.dxf")
    return {e.dxf.layer: np.array(e.get_points("xy")) for e in doc.modelspace()}


def draw_channel(sdk, doc, result, lines):
    v = SheetView(sdk, doc, CHANNEL_SCALE, "Проточная часть")
    offset = CHANNEL_ORIGIN_MM
    for key, xy in lines.items():
        v.poly(offset + CHANNEL_SCALE * xy, 3 if key in ("AXIS", "MID") else 1)
    label(v, (426, 538), "Проточная часть турбины    H16-49", 8)
    label(v, (426, 507), "М 4:1       Размеры в миллиметрах", 5)
    for row in result.channel["blade_rows"].itertuples():
        x = offset[0] + 500 * CHANNEL_SCALE * (row.x_le + row.x_te)
        label(v, (x, 469), row.name, 5)
    label(v, (426, 345), "Положение венцов", 6)
    cols = [218, 289, 373, 468, 561, 637]
    for i, row in enumerate(result.channel["blade_rows"].itertuples()):
        values = [
            row.name,
            result.counts[row.name],
            1000 * row.x_le,
            1000 * row.x_te,
            1000 * row.l_in,
            1000 * row.l_out,
        ]
        for x, value in zip(cols, values, strict=True):
            text = (
                f"{value:.3f}".replace(".", ",")
                if isinstance(value, float)
                else str(value)
            )
            label(v, (x, 280 - 27 * i), text, 5)
    for x, text in zip(
        cols, ["Венец", "Z", "x входа", "x выхода", "h входа", "h выхода"], strict=True
    ):
        label(v, (x, 307), text, 5)
    for y in range(5):
        v.line([179, 299 - 27 * y], [675, 299 - 27 * y])
    for x in [67, 143, 212, 308, 403, 485, 563]:
        v.line([x + 112, 191], [x + 112, 326])
    v.line([179, 326], [675, 326])
    label(
        v,
        (182, 86),
        "Высоты даны по газовому кольцу. Зазор над обоими РК 0,25 мм.",
        5,
        0,
    )
    label(
        v,
        (182, 64),
        "Ось X направлена по потоку от входа в СА1. Пунктиром показано среднее сечение.",
        5,
        0,
    )
    return v


def sheet(sdk, app, path, result, root, lines):
    key = path.stem
    with document(sdk, app) as d:
        doc = sdk.IKompasDocument2D(d)
        sheet = d.GetLayoutSheets().GetItem(0)
        fmt = DRAWINGS[key][1] if key in DRAWINGS else 1
        assign(
            sheet.GetFormat(),
            Format=fmt,
            VerticalOrientation=key == "Поперечные разрезы",
        )
        commit(sheet)
        if key in DRAWINGS:
            filename = DRAWINGS[key][0]
            msp = ezdxf.readfile(
                root / "DXF/Основной" / (filename + ".dxf")
            ).modelspace()
            # Штатная рамка и штамп КОМПАС заменяют рамку DXF.
            it = iter(msp)
            next(
                e
                for e in it
                if e.dxftype() == "TEXT" and e.dxf.text.startswith("ТВД.02.")
            )
            v = SheetView(sdk, doc, 1.0, key)
            for e in it:
                render(v, e)
        else:
            v = draw_channel(sdk, doc, result, lines)
        stamp = sheet.GetStamp()
        stamp.GetText(sdk.constants.ksStPartNumber).SetStr(key + "   H16-49")
        stamp.GetText(sdk.constants.ksStScale).SetStr(
            "см. лист" if key in DRAWINGS else "4:1"
        )
        stamp.Update()
        expected = (
            v.g.GetLineSegments().GetCount(),
            v.g.GetPolyLines2D().GetCount(),
            v.g.GetNurbses().GetCount(),
            v.g.GetDrawingTexts().GetCount(),
        )
        if not d.SaveAs(str(path)):
            raise ValueError(path)
    with document(sdk, app, path) as d:
        g = sdk.IDrawingContainer(
            sdk.IKompasDocument2D(d).GetViewsAndLayersManager().GetViews().GetView(1)
        )
        actual = (
            g.GetLineSegments().GetCount(),
            g.GetPolyLines2D().GetCount(),
            g.GetNurbses().GetCount(),
            g.GetDrawingTexts().GetCount(),
        )
        if d.GetLayoutSheets().GetItem(0).GetFormat().IsVerticalOrientation() != (
            key == "Поперечные разрезы"
        ):
            raise ValueError(f"Ориентация листа {path}")
        if expected != actual or not actual[1] or not actual[3]:
            raise ValueError((path, expected, actual))
        if key == "Проточная часть":
            for j, xy in enumerate(lines.values()):
                near(
                    np.reshape(
                        g.GetPolyLines2D().GetPolyLine2D(j).GetPoints(), (-1, 2)
                    ),
                    xy + CHANNEL_ORIGIN_MM / CHANNEL_SCALE,
                )


def fragment(sdk, app, path, lines=None, walls=None):
    """Фрагменты 1:1 в координатах оси двигателя и уложенного пера соответственно."""
    d = app.GetDocuments().Add(sdk.constants.ksDocumentFragment, False)
    try:
        g = sdk.IDrawingContainer(
            sdk.IKompasDocument2D(d)
            .GetViewsAndLayersManager()
            .GetViews()
            .GetActiveView()
        )
        if lines:
            for name, xy in lines.items():
                obj = g.GetPolyLines2D().Add()
                obj.SetPoints(xy.ravel().tolist())
                commit(assign(obj, Style=3 if name in ("AXIS", "MID") else 1))
        else:
            for xy, w, k in walls:
                obj = g.GetNurbses().Add()
                if not obj.SetNurbsParams(
                    xy.ravel().tolist(),
                    list(map(float, w)),
                    list(map(float, k)),
                    3,
                    False,
                ):
                    raise ValueError(path)
                commit(assign(obj, Style=1))
        if not d.SaveAs(str(path)):
            raise ValueError(path)
    finally:
        d.Close(sdk.constants.kdDoNotSaveChanges)
    with document(sdk, app, path) as d:
        g = sdk.IDrawingContainer(
            sdk.IKompasDocument2D(d)
            .GetViewsAndLayersManager()
            .GetViews()
            .GetActiveView()
        )
        if lines:
            for j, xy in enumerate(lines.values()):
                near(g.GetPolyLines2D().GetPolyLine2D(j).GetPoints(), xy.ravel())
        else:
            for j, (xy, w, k) in enumerate(walls):
                curve = g.GetNurbses().GetNurbs(j)
                ok, points, weights, knots = curve.GetNurbsParams([], [], [])
                if not ok or curve.IsClosed() or curve.GetDegree() != 3:
                    raise ValueError(path)
                near(points, xy.ravel())
                near(weights, w)
                near(knots, k)


def publish(root, result, sdk, bin_dir, only=None):
    lines = paths(root)
    with (
        TemporaryDirectory(dir=root / "CDW") as temp,
        kompas_session(sdk, bin_dir) as app,
    ):
        temp = Path(temp)
        fn = sdk.ksapi.INurbs_SetNurbsParams
        old = fn.argtypes
        fn.argtypes = [*old[:-1], ctypes.c_int32]
        try:
            for name, tag in [
                ("Лопатки — ступень 1", "stage1"),
                ("Все сечения", "sections"),
                ("Проточная часть", "channel"),
                *((k, v[2]) for k, v in DRAWINGS.items()),
            ]:
                if only and tag not in only:
                    continue
                path = temp / (name + ".cdw")
                dest = root / "CDW" / path.name
                if app.GetDocuments().GetItemByFilePath(str(dest)) is not None:
                    raise RuntimeError(f"Чертёж открыт {dest}")
                print(name, flush=True)
                if tag in ("stage1", "sections"):
                    checks = sections.create(
                        sdk,
                        app,
                        path,
                        result.state,
                        result.radials,
                        result.profiles,
                        int(tag == "stage1"),
                    )
                    sections.verify(sdk, app, path, checks)
                else:
                    sheet(sdk, app, path, result, root, lines)
                image = preview(app, bin_dir, path)
                if image:
                    image.replace(root / "PNG" / (tag + ".png"))
                    path.with_suffix(".pdf").replace(
                        root / "PDF/Основной" / (name + ".pdf")
                    )
                path.replace(dest)
            if not only or "frw" in only:
                for (row, j), p in result.profiles.items():
                    path = temp / f"{row}_{j}.frw"
                    shift = 1000 * np.array(
                        [
                            p["x_le_m"] - result.profiles[row, 0]["x_le_m"],
                            p.get("tangential_shift_m", 0.0),
                        ]
                    )
                    walls = []
                    for w in split_profile(p)[0].values():
                        k = np.array(w["knots"])
                        walls.append(
                            (
                                w["controls"] + shift,
                                w["weights"],
                                (k - k[0]) / (k[-1] - k[0]),
                            )
                        )
                    fragment(sdk, app, path, walls=walls)
                    folder = root / "FRW" / row
                    folder.mkdir(exist_ok=True, parents=True)
                    if (
                        app.GetDocuments().GetItemByFilePath(str(folder / path.name))
                        is not None
                    ):
                        raise RuntimeError(f"Фрагмент открыт {folder / path.name}")
                    path.replace(folder / path.name)
                path = temp / "Проточная часть.frw"
                fragment(sdk, app, path, lines=lines)
                if (
                    app.GetDocuments().GetItemByFilePath(str(root / "FRW" / path.name))
                    is not None
                ):
                    raise RuntimeError(f"Фрагмент открыт {root / 'FRW' / path.name}")
                path.replace(root / "FRW" / path.name)
                print("Проверены 20 сечений и меридиональный контур в FRW.")
        finally:
            fn.argtypes = old


def main(only=None):
    sdk = load_sdk(optional=True)
    if sdk is None:
        print("КОМПАС не найден. Доступны расчётные листы DXF и PDF.")
        return
    project = Path(__file__).resolve().parents[2]
    root = project / "export"
    result = SimpleNamespace(**calculate())
    if (
        geometry_id(result.channel, result.profiles, result.state["stages"])
        != (root / "TXT/geometry_id.txt").read_text().strip()
    ):
        raise ValueError("Разные расчёты для КОМПАС и DXF")
    publish(root, result, *sdk, only=only)


if __name__ == "__main__":
    import sys

    main(only=["blisk_A1"] if "--blisk" in sys.argv else None)
