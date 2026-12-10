"""Write Sergey's six sections in native, full-size DXF coordinates."""

from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.interpolate import BPoly, PPoly
import ezdxf
from ezdxf import zoom
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.config import BackgroundPolicy, Configuration
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

from geometry import regular_section, measure, Arc
from root_section import root_section
import wang_angle_drawing as cad

BASE = Path(__file__).resolve().parent
STEM = "Сергей — СА и РК силовой турбины 1к1"


def rotor_velocities(p):
    pairs, angles = [], []
    for ca, cu, u, sign in [(p.Ca1, p.Cu1, p.u1, 1.0), (p.Ca2, p.Cu2, p.u2, -1.0)]:
        c = np.array([cu, ca])
        w = c - [u, 0]
        pairs.append(np.array([[0.0, 0.0], -c, -w]))
        angles.append([np.rad2deg(np.arctan2(ca, sign * vec[0])) for vec in (c, w)])
        np.testing.assert_allclose(w + [u, 0], c, rtol=0, atol=1.0e-9)
        np.testing.assert_allclose(u, 2 * np.pi * 65000 * p.r / 60000, rtol=0, atol=0.0005)
    np.testing.assert_allclose(
        [angles[0][1], angles[1][1]], [p.поток_вх, p.поток_вых], rtol=0, atol=0.0001
    )
    return pairs, angles


def shape_extrema(curves):
    # The root flanks are piecewise polynomial graphs y(x). Count actual sign
    # changes, excluding zeros where curvature only touches zero at a knot.
    first_arc = next(i for i, c in enumerate(curves) if isinstance(c, Arc))
    result = []
    for flank in (curves[:first_arc], [c.reverse() for c in curves[first_arc + 2 : -2][::-1]]):
        signs = []
        for curve in flank:
            x, y = curve.points.T
            d = PPoly.from_bernstein_basis(BPoly(y[:, None], [x[0], x[-1]])).derivative()
            roots = [x[0], *d.roots(extrapolate=False), x[-1]]
            signs.extend(
                np.sign(d((a + b) / 2))
                for a, b in zip(roots, roots[1:])
                if b - a > 1e-6 and abs(d((a + b) / 2)) > 1.0e-8
            )
        result.append(sum(a != b for a, b in zip(signs, signs[1:])))
    return result


def create_dxf(rows, sections, velocities, output_dir=BASE, fitted=False):
    doc = ezdxf.new("R2010", setup=True, units=4)
    model = doc.modelspace()
    doc.header["$MEASUREMENT"] = 1
    doc.header["$LUPREC"] = doc.header["$AUPREC"] = 4
    doc.styles.new("SectionText", dxfattribs={"font": "Arial.ttf"})
    for name in set(cad.COLORS) | set(cad.ANGLE_LAYERS) | {"ANGLE_TEXT", "PROFILE"}:
        weight = (
            35
            if name in ("PROFILE", "ADJACENT_PROFILE")
            else 50 if name in ("VELOCITY_C", "VELOCITY_W", "VELOCITY_U") else 13
        )
        layer = doc.layers.new(name, dxfattribs={"color": 7, "lineweight": weight})
        if name in cad.COLORS:
            layer.rgb = cad.COLORS[name]
    doc.layers.get("CHORD_RAY").dxf.linetype = "DASHED"
    col_width = 10 * np.ceil((max(np.ptp(np.vstack(pair)[:, 0]) for pair, _ in velocities) + 65) / 10)
    centers = (np.arange(3) + 0.5) * col_width
    width = 3 * col_width
    bottom = 10 * np.floor((-56 + min(np.min(np.vstack(pair)[:, 1]) for pair, _ in velocities) - 40) / 10)
    ymax = 300.0
    middle = centers[1] - 210
    title = "Силовая турбина   /   СА и РК   /   Подбор толщины" if fitted else "Силовая турбина   /   Профили СА и РК"
    cad.text(model, middle, 284, title, 5.0)
    cad.text(model, middle + 420, 285, "Сергей     Wang     1:1     мм", 3.3, right=True)
    cad.text(
        model,
        middle,
        274,
        "Ось потока направлена вниз. Хорда соединяет крайние осевые точки кромок.",
        2.35,
    )
    for x, label, layer in [
        (0, "Профиль", "PROFILE"),
        (50, "Соседняя лопатка", "ADJACENT_PROFILE"),
        (125, "Средняя линия", "CAMBER"),
        (190, "Хорда", "CHORD_RAY"),
        (234, "Поток", "FLOW"),
        (277, "Металл", "METAL"),
        (328, "Касательные к спинке", "EDGE_TANGENTS"),
    ]:
        line = cad.line(model, (middle + x, 265), (middle + x + 8, 265), "SHEET")
        if layer == "PROFILE":
            line.dxf.color = 7
        else:
            line.rgb = cad.COLORS[layer]
        if layer == "CHORD_RAY":
            line.dxf.linetype = "DASHED"
            line.dxf.ltscale = 0.12
        cad.text(model, middle + x + 10, 264, label, 2.1)
    for c in centers:
        for y in (258, 145, 32):
            cad.line(model, (c - 69, y), (c + 147, y), "SHEET")
        cad.text(model, c - 150, -30, "Вход РК (1) и выход РК (2)     1 мм = 1 м/с", 5.0)
    cad.text(
        model,
        middle,
        22,
        "На профилях δ1 = α1 за СА, δ2 = β2 за РК. На треугольниках α1 относится к входу в РК.",
        2.35,
    )
    cad.text(
        model,
        middle,
        14,
        "Размеры в мм. Ømax — диаметр вписанной окружности. Геометрия СА и РК при Z = 31 и 36.",
        2.35,
    )
    angle_checks = []
    for i, ((_, r), (curves, m)) in enumerate(zip(rows.iterrows(), sections, strict=True)):
        c = centers[i % 3]
        top = 254 - 113 * (i // 3)
        p = dict(
            row="СА2" if r.венец == "СА" else "РК2",
            le=np.zeros(2),
            te=m["te"],
            pitch_mm=r.t,
            throat_mm=r.a,
            in_flow=r.поток_вх,
            out_flow=r.поток_вых,
            in_metal=r.металл_вх,
            out_metal=r.металл_вых,
            wedge_in=r.клин_вх,
            wedge_out=r.клин_вых,
            throat_tangent_deg=r.theta,
        )
        angle_checks.extend(cad.geometry(model, (p, curves, m), i, c))
        x = c + 78
        cad.text(model, x, top - 5, "Размеры сечения, мм", 2.4)
        metrics = [
            ("Ø входной кромки", r.Dle),
            ("Ø выходной кромки", r.Dte),
            ("Ø вписанной окружности", r.Dmax),
            ("Ø сечения", r.D),
        ]
        for j, (label, value) in enumerate(metrics):
            y = top - 15 - 6 * j
            cad.text(model, x, y, label, 1.93)
            cad.text(model, x + 65, y, f"{value:.4f}".replace(".", ","), 2.1, right=True)
        cad.text(model, x, top - 39, "Лопаток в венце", 1.93)
        cad.text(model, x + 65, top - 39, f"Z = {r.Z:.0f}", 2.1, right=True)
        if fitted:
            station = f"x/bₐ = {100*r.xm/r.bx:.2f}%     Dmax/b = {100*r.Dmax/r.b:.2f}%".replace(".", ",")
            cad.text(model, x, top - 45, station, 1.8)
        elif i == 3:
            cad.text(model, x, top - 45, "Центр окружности толщины   x/bₐ = 0,22", 1.8)
        cad.text(model, x, top - 57, "Касательная к спинке в горле", 2.2)
        cad.text(model, x, top - 64, "θ от осевой линии", 1.93)
        theta_text = cad.text(model, x + 65, top - 64, cad.formatted(r.theta) + "°", 2.1, right=True)
        pole = np.array([x + 30, top - 70])
        hand = 1 if i < 3 else -1
        theta = np.radians(r.theta)
        axial = np.array([0.0, -1.0])
        tangent = np.array([hand * np.sin(theta), -np.cos(theta)])
        cad.line(model, pole, pole + 19 * axial, "AXES")
        cad.line(model, pole, pole + 19 * tangent, "EDGE_TANGENTS")
        theta_arc = cad.degree_arc(
            model, pole, axial, tangent, 11.0, "θ", r.theta, "EDGE_TANGENTS", [1.5 * hand, -2.0]
        )
        angle_checks.append((theta_arc.dxf.handle, theta_text.dxf.handle, r.theta))
    # The shared drawing routine uses internal second-stage row names. Use the
    # row designations from Sergey's power turbine on the actual sheet.
    for e in model.query("TEXT"):
        if e.dxf.text == "Поворот и угол по горлу":
            e.translate(0.0, -4.3, 0.0)
        for old, new in (("СА2  /", "СА  /"), ("РК2  /", "РК  /")):
            if e.dxf.text.startswith(old):
                e.dxf.text = e.dxf.text.replace(old, new, 1)
    triangles = cad.draw_triangles(model, velocities, centers)
    ll = doc.layout()
    height = ymax - bottom
    ll.page_setup(size=(width, height), margins=(0, 0, 0, 0), units="mm", scale=(1, 1))
    doc.layers.new("VIEWPORTS", dxfattribs={"plot": 0})
    ll.add_viewport(
        center=(width / 2, height / 2),
        size=(width - 10, height - 10),
        view_center_point=(width / 2, (ymax + bottom) / 2),
        view_height=height - 10,
        status=2,
        dxfattribs={"layer": "VIEWPORTS"},
    )
    zoom.extents(model, factor=1.04)
    file = output_dir / (STEM + ".dxf")
    doc.saveas(file)
    read = ezdxf.readfile(file)
    ms = read.modelspace()
    audit = read.audit()
    assert read.units == 4 and not audit.errors and not audit.fixes
    for handle, note, value in angle_checks:
        if handle:
            d = read.entitydb[handle].dxf
            np.testing.assert_allclose((d.end_angle - d.start_angle) % 360, abs(value), rtol=0, atol=1e-7)
        assert read.entitydb[note].dxf.text == cad.formatted(value) + "°"
    for handles, vertices, arcs in triangles:
        c, w, u = [read.entitydb[h].dxf for h in handles]
        np.testing.assert_allclose(
            [np.array(e.end - e.start)[:2] for e in (c, w, u)],
            [vertices[1], vertices[2], vertices[1] - vertices[2]],
            rtol=0,
            atol=1e-8,
        )
        assert c.start.isclose(w.start) and w.end.isclose(u.start) and c.end.isclose(u.end)
        for handle, value in arcs:
            d = read.entitydb[handle].dxf
            np.testing.assert_allclose((d.end_angle - d.start_angle) % 360, value, rtol=0, atol=1.0e-8)
    by_layer = lambda name: list(ms.query(f'*[layer=="{name}"]'))
    profile, neighbor = by_layer("PROFILE"), by_layer("ADJACENT_PROFILE")
    assert len(profile) == len(neighbor) == sum(len(curves) for curves, m in sections)
    chords = by_layer("CHORD")
    dims = by_layer("PITCH_DIM")
    circles = by_layer("D_MAX")
    assert len(chords) == len(dims) == len(circles) == 6
    k = 0
    for i, ((curves, m), (_, r)) in enumerate(zip(sections, rows.iterrows(), strict=True)):
        hand = 1 if i < 3 else -1
        origin = np.array(chords[i].dxf.start)[:2]
        np.testing.assert_allclose(dims[i].get_measurement(), r.t, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            np.array(circles[i].dxf.center)[:2], origin + [hand * r.ym, -r.xm], atol=1e-8
        )
        np.testing.assert_allclose(2 * circles[i].dxf.radius, r.Dmax, rtol=0, atol=1e-9)
        for curve in curves:
            t = np.linspace(0, 1, 77)
            xy = curve.trace(t)
            for e, off in ((profile[k], 0.0), (neighbor[k], hand * r.t)):
                expected = origin + xy[:, ::-1] * [hand, -1] + [off, 0]
                if isinstance(curve, Arc):
                    actual = np.array(list(e.vertices(e.angles(len(t)))))[:, :2]
                    if np.linalg.norm(actual[0] - expected[-1]) < np.linalg.norm(actual[0] - expected[0]):
                        actual = actual[::-1]
                else:
                    actual = np.array(list(e.construction_tool().points(t)))[:, :2]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1.0e-8)
            k += 1
    # Vector PDF from the reopened DXF, using actual millimetres on its page.
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    Frontend(
        RenderContext(read),
        MatplotlibBackend(ax, adjust_figure=False),
        config=Configuration(background_policy=BackgroundPolicy.WHITE, min_lineweight=0.13),
    ).draw_layout(ms)
    ax.set(xlim=(0, width), ylim=(bottom, ymax), aspect="equal")
    ax.set_axis_off()
    fig.savefig(file.with_suffix(".pdf"), format="pdf")
    plt.close(fig)
    return file


def overview(rows, sections, velocities, output_dir=BASE):
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1, 1, 0.75]})
    for i, ((curves, m), (_, p)) in enumerate(zip(sections, rows.iterrows(), strict=True)):
        ax = axes[i // 3, i % 3]
        hand = 1 if i < 3 else -1
        xy = lambda pts: np.asarray(pts)[..., ::-1] * [hand, -1]
        contour = xy(np.array(m["polygon"].exterior.coords))
        ax.fill(*contour.T, facecolor="#e9eef1", edgecolor="#1c3446", lw=1.6)
        ax.plot(*(contour + [hand * p.t, 0]).T, color="#117963", lw=1.35)
        ax.plot(*xy([[0, 0], m["te"]]).T, color="#82929c", ls="--", lw=0.8)
        ax.plot(*xy(m["camber"]).T, color="#a52f63", lw=1)
        ax.add_patch(Circle(xy(m["center"]), p.Dmax / 2, fill=False, color="#b56e29", lw=1))
        ax.plot(*xy(m["gap_end"]).T, color="#007cac", marker="o", ms=2.2, lw=1)
        ax.set_title(f"{p.венец}   /   {p.сечение}", loc="left", size=12)
        ax.set(xlim=(-24, 18) if i < 3 else (-18, 24), ylim=(-19, 3), aspect="equal")
        ax.set_xlabel(f"Шаг {p.t:.3f} мм     Горло {p.a:.3f} мм".replace(".", ","), fontsize=8)
    for i, (pair, angles) in enumerate(velocities):
        ax = axes[2, i]
        ax.set_title("Вход и выход РК", loc="left", size=10)
        for j, (o, c, w) in enumerate(pair, 1):
            for name, start, end, col in [
                ("C", o, c, "#245677"),
                ("W", o, w, "#954c2d"),
                ("u", w, c, "#117963"),
            ]:
                ax.annotate(
                    "",
                    xy=end,
                    xytext=start,
                    arrowprops=dict(arrowstyle="-|>", lw=1.15, color=col, shrinkA=0, shrinkB=0),
                )
                pos = start + (end - start) * (0.65 if name != "u" else 0.5)
                if name == "C" and j == 2:
                    pos = start + 0.42 * (end - start)
                    off = (-12, 0)
                elif name == "W" and j == 1:
                    off = (5, 3)
                elif name == "u":
                    off = (0, -9)
                else:
                    off = (-3, 7) if name == "C" else (4, 7)
                ax.annotate(
                    f"{name}{j}", xy=pos, xytext=off, textcoords="offset points", color=col, fontsize=8
                )
        ax.set(xlim=(-495, 530), ylim=(-285, 55), aspect="equal")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Силовая турбина Сергея. Сечения СА и РК", fontsize=17, x=0.05, ha="left")
    legend = [
        ("Профиль", "#1c3446"),
        ("Соседняя лопатка", "#117963"),
        ("Средняя линия", "#a52f63"),
        ("Окружность максимальной толщины", "#b56e29"),
        ("Горло", "#007cac"),
    ]
    fig.legend(
        [Line2D([], [], color=c) for _, c in legend],
        [n for n, _ in legend],
        ncol=5,
        loc="lower center",
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.89, bottom=0.07, hspace=0.48, wspace=0.15)
    fig.savefig(output_dir / "Сечения и треугольники.png", dpi=180, facecolor="white")
    plt.close(fig)


def run():
    rows = pd.read_csv(BASE / "исходные_данные.csv")
    sections = []
    for i, p in rows.iterrows():
        curves = root_section(p) if i == 3 else regular_section(p)
        if i == 3:
            np.testing.assert_allclose(p.xm / p.bx, 0.22, rtol=0, atol=1.0e-12)
            assert shape_extrema(curves) == [1, 1]
        m = measure(p, curves)
        sections.append((curves, m))
    return export_sections(rows, sections)


def export_sections(rows, sections, output_dir=BASE, fitted=False):
    result = []
    geometry = []
    for (_, p), (curves, m) in zip(rows.iterrows(), sections, strict=True):
        result.append(
            dict(
                венец=p.венец,
                сечение=p.сечение,
                площадь_мм2=m["polygon"].area,
                горло_задано=p.a,
                горло_измерено=m["measured_gap"],
                Dmax_задано=p.Dmax,
                Dmax_измерено=m["measured_diameter"],
                центр_x=p.xm,
                центр_y=p.ym,
                хорда_измерено=np.linalg.norm(m["te"]),
                проекция=m["te"][0],
                шаг=p.t,
                угол_по_горлу=m["angle"],
                касательная_в_горле=p.theta,
                невязка_G2=m["curvature_residual"],
            )
        )
        for idx, c in enumerate(curves):
            if isinstance(c, Arc):
                geometry.append(
                    [
                        p.венец,
                        p.сечение,
                        idx + 1,
                        "Дуга",
                        None,
                        *c.center,
                        c.radius,
                        np.rad2deg(c.start),
                        np.rad2deg(c.end),
                    ]
                )
            else:
                geometry.extend(
                    [p.венец, p.сечение, idx + 1, "Безье", j, *v, None, None, None]
                    for j, v in enumerate(c.points)
                )
    velocities = [rotor_velocities(r) for _, r in rows.iloc[3:].iterrows()]
    df = pd.DataFrame(result)
    df["Fвт/Fпер"] = df.groupby("венец")["площадь_мм2"].transform(lambda x: x.iloc[0] / x.iloc[-1])
    df.to_csv(output_dir / "Проверка сечений.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "Контрольные точки.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "Венец",
                "Сечение",
                "Сегмент",
                "Тип",
                "Номер точки (с 0)",
                "x осевая, мм",
                "y окружная, мм",
                "Радиус дуги, мм",
                "Начало дуги, °",
                "Конец дуги, °",
            ]
        )
        writer.writerows(geometry)
    create_dxf(rows, sections, velocities, output_dir, fitted)
    overview(rows, sections, velocities, output_dir)
    return df


if __name__ == "__main__":
    run()
