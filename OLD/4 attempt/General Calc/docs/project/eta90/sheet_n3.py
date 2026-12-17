"""Лист 1 А0 для N3. Запуск из General Calc: python docs/project/eta90/sheet_n3.py."""

from pathlib import Path
from types import SimpleNamespace

import ezdxf
import numpy as np
import pandas as pd
import rpm18 as rpm
from pypdf import PdfReader
from scipy.optimize import brentq, newton

# rpm18 подключает пакет проекта для запуска из командной строки.
# isort: split
from modules.dxf.checks import (
    check_angle_vertices,
    check_hub_construction,
    dxf_area,
    sheet_cambers,
)
from modules.dxf.profiles import (
    CAD_SECTIONS,
    common_velocity_vertices,
    profile_flow_angles,
    stage2_circles,
    stage2_velocity_triangles,
    style_sheet_camber,
    velocity_angle,
)
from modules.dxf.render import render_stage2_dxf
from modules.dxf.sheet import mm, sheet_base
from modules.dxf.stage import (
    draw_profile,
    draw_reduced_channels,
    local_stage_reaction,
    profile_sheet_bounds,
)
from modules.geometry.profiles import _profile_geometry_criteria
from modules.geometry.vinogradov import construct
from modules.selection import measure_vinogradov_section, vinogradov_inputs
from modules.thermo.losses import cascade_loss_review

HERE = Path(__file__).resolve().parent
EXPORT = HERE.parents[2] / "export"
SA, RK = "СА2", "РК2"
STEM = "01_stage2_N3_A0"


def profile(key, ref, inputs, area):
    """Пробная геометрия, не единственная для заданных треугольников.

    Виноградов, PDF 17–19, рис. 2.2–2.3. Михальцев и Моляков, ч. 1,
    PDF 85, строка D1. Поправка по высоте вынесена за arcsin по скану.
    Радиусы кромок из исходной таблицы. Установка, клинья, разница углов
    входа металла и потока, ширина на конце РК и отношение касательных
    СА — принятые параметры эскиза. Площадь РК берётся из модели N3.
    """
    name, j = key
    rotor = name == RK
    width = ref["row_axial_width_m"]
    if rotor:
        width += (0.0115 - width) * j / 4
    spec = dict(
        ref,
        bax=width,
        rLE=inputs["Радиус входной кромки, мм"] / 1000,
        rTE=inputs["Радиус выходной кромки, мм"] / 1000,
        beta_in_metal=ref["beta_in_flow"] + (4 - j if rotor else 0),
        trailing_wedge_deg=4.0,
    )
    stagger = 48 - 3 * j if rotor else 28 - 1.25 * j
    wedge = 6 if rotor else 28
    target = ref["beta_out_actual_flow"]

    def section(out, ratio):
        return construct(spec, stagger, wedge, out, ratio)

    # Горло определяется спинкой и кромкой соседа. Дуги корытца не меняют его.
    outlet = newton(
        lambda angle: section(angle, 1).angle - target,
        target + (3 if rotor else 1),
        tol=1e-10,
    )
    ratio = 7.0
    if rotor:
        ratio = brentq(lambda r: section(outlet, r).area / area - 1, 0.5, 4.0)
    p = measure_vinogradov_section(section(outlet, ratio), ref)
    np.testing.assert_allclose(
        p["throat_m"], p["throat_expected_m"], atol=1e-10, rtol=0
    )
    if rotor:
        np.testing.assert_allclose(p["area"], area, rtol=1e-8, atol=0)
    return p


def calculate():
    plan, starts = next(pair for pair in rpm.regimes() if pair[0].name == "N3")
    t = rpm.model(rpm.fit(plan, starts), plan, True)
    radials = rpm.radial(t)
    _, _, a1, a2, k1, k2, q = t["geometry"]
    cfg = t["cfg"]
    one, two = t["stages"]
    settings = rpm.s.settings(
        a1, a2, q, (one["rho"], two["rho"]), (k1, k2), cfg.phi, cfg
    )
    channel = rpm.build_short_channel(settings, t, settings.rotor_aspects, 12)
    # Первая ступень нужна для переноса закрутки на вход СА2.
    channel["blade_rows"] = channel["blade_rows"].query("stage == 2").copy()
    old, original, inputs = rpm.original()
    base = old["stages"][1]
    scale = two["l_l"] / base["l_l"]
    z = round(original[RK, 0]["Z"] * two["Dl"] / base["Dl"] / scale)
    refs = vinogradov_inputs(t, radials, channel, inputs, {SA: 47, RK: z})
    profiles = {}
    for key, ref in refs.items():
        area = original[key]["area"] * scale**2 if key[0] == RK else None
        profiles[key] = profile(key, ref, inputs.loc[key], area)
    np.testing.assert_allclose(
        [
            cfg.pi_k,
            cfg.delta_min,
            t["geometry"][0],
            t["power_W"],
            z,
            profiles[RK, 0]["area"] / profiles[RK, 4]["area"],
        ],
        [5, 0.00050, 36750, 110000, 61, 2],
        rtol=1e-8,
        atol=1e-11,
    )
    check = (
        pd.read_csv(HERE / "rpm18_stages.csv").query("case=='N3' and stage==2").iloc[0]
    )
    np.testing.assert_allclose(
        [two["l_c"] * 1000, two["l_l"] * 1000, two["a1"]],
        [check.l_in_mm, check.l_out_mm, check.alpha1_deg],
        rtol=1e-7,
    )
    _, losses = cascade_loss_review(t, radials, channel, profiles)
    se = radials[1]["sections"]
    return SimpleNamespace(
        state=t,
        profiles=profiles,
        radial=se,
        losses=losses,
        sections={k: v["vinogradov_section"] for k, v in profiles.items()},
        triangles=stage2_velocity_triangles(t, se),
    )


def table(model):
    rows = []
    for (name, j), p in model.profiles.items():
        checks = _profile_geometry_criteria(p, p, j)
        checks["затылочный угол"] = 5 <= p["gamma_back_deg"] <= 15
        losses = model.losses.set_index("Венец").loc[name]
        rows.append(
            {
                "Венец": name,
                "Сечение": j,
                "Z": p["Z"],
                "r, мм": 1000 * p["radius"],
                "Высота вход, мм": 1000 * p["height_in"],
                "Высота выход, мм": 1000 * p["height_out"],
                "bа, мм": 1000 * p["bax"],
                "Шаг, мм": 1000 * p["pitch"],
                "F, мм²": 1e6 * p["area"],
                "Вход потока, °": p["beta_in_flow"],
                "Выход потока, °": p["beta_out_actual_flow"],
                "Угол установки по центрам кромок, °": p["stagger_deg"],
                "Вход металл, °": p["beta_in_metal"],
                "Выход металл, °": p["beta_out_metal"],
                "Радиус входной кромки, мм": 1000 * p["rLE"],
                "Радиус выходной кромки, мм": 1000 * p["rTE"],
                "Входной клин, °": p["inlet_wedge_deg"],
                "Выходной клин, °": p["trailing_wedge_deg"],
                "Отношение длин касательных": p["vinogradov_section"].ratio,
                "Горло, мм": 1000 * p["throat_m"],
                "Минимальный просвет, мм": 1000 * p["minimum_clearance_m"],
                "Невязка угла горла, °": p["angle_error_deg"],
                "Местное расширение": p["max_reduced_expansion"],
                "Коэффициент венца в цикле": losses["Коэффициент в ступени"],
                "Коэффициент венца по потерям": losses["Коэффициент по потерям"],
                "Замечания": ", ".join(k for k, v in checks.items() if not v),
            }
        )
    return pd.DataFrame(rows)


def velocities(s, model, key, x):
    """C и W имеют общее начало. U замыкает треугольник от W к C."""
    pairs = [
        common_velocity_vertices(model.triangles[key, k]) / 4
        for k in ("inlet", "outlet")
    ]
    x_coords = np.vstack(pairs)[:, 0]
    origin = np.array([x - (x_coords.max() + x_coords.min()) / 2, 104])
    s.line(origin - [66, 0], origin + [60, 0])
    for i, (_, c, w) in enumerate(pairs, 1):
        sign = -1 if i == 1 else 1
        ref = np.pi if i == 1 else 0
        for layer, start, end in (
            ("C", np.zeros(2), c),
            ("W", np.zeros(2), w),
            ("U", w, c),
        ):
            s.arrow(origin + start, origin + end, layer, size=3.8, filled=True)
        for vector, r in [(c, 58 if i == 1 else 18), (w, 18 if i == 1 else 44)]:
            s.angle(origin, r, vector, ref)
        centre = origin + (c + w) / 2
        s.text(f"U{i}", centre - [0, 8], 4, align="center")
        s.text(
            f"C{i}",
            origin + 0.80 * c + ([-3, 4] if i == 1 else [10, -2]),
            4,
            align="center",
        )
        s.text(
            f"W{i}",
            origin + (w + [-3, -8] if i == 1 else 0.73 * w + [0, 4]),
            4,
            align="center",
        )
        cv, wv, uv = [mm(np.linalg.norm(d) * 4, 1) for d in (c, w, c - w)]
        al, be = [mm(velocity_angle(d, "inlet" if i == 1 else "outlet"), 1) for d in (c, w)]
        s.text(
            f"C{i} = {cv}    W{i} = {wv}    U{i} = {uv}",
            (x + sign * 64, 51),
            4.6,
            align="center",
        )
        s.text(
            f"α{i} = {al}°     β{i} = {be}°", (x + sign * 64, 40), 4.6, align="center"
        )


def sheet(model, *, tag="N3"):
    rpm_text = f"{model.state['geometry'][0]:,.0f}".replace(",", " ")
    s = sheet_base(1189, 841, ("Профилирование 2-й", "ступени турбины"), 1, "см. лист")
    s.doc.layers.new("PROFILE_DIMS", dxfattribs={"lineweight": 18})
    style_sheet_camber(s.doc, full_size=False)
    s.text(f"{tag}    /    Эскиз", (38, 812), 9)
    s.text("Сопловой аппарат   (Zса = 47)", (602, 806), 16, align="center")
    s.text(
        f"πк = 5      n = {rpm_text} об/мин      δ = 0,50 мм",
        (1165, 813),
        6.5,
        align="right",
    )
    s.text("Рабочее колесо   (Zрк = 61)", (602, 540), 16, align="center")
    s.text("Высота РК2 на входе 20,91 мм, на выходе 23,80 мм", (39, 544), 5.5)
    s.text("ЖС6К     Fкор / Fпер = 2", (1165, 544), 5.5, align="right")
    s.line((37, 796), (1168, 796), "GRID")
    s.line((37, 529), (1168, 529), "GRID")
    circles = {k: stage2_circles(p) for k, p in model.profiles.items()}
    for x, xt, (j, key, title) in zip(
        (230, 602, 974), (183, 513, 849), CAD_SECTIONS, strict=True
    ):
        stator = model.profiles[SA, j]
        rotor = model.profiles[RK, j]
        rho = local_stage_reaction(
            model.state["stages"][1], model.state["cfg"], model.radial.iloc[j]
        )
        title = {"root": "Корневое сечение", "tip": "Периферийное сечение"}.get(
            key, title
        )
        s.text(
            f"{title}     r = {mm(1000 * stator['radius'])} мм     ρ = {mm(rho, 3)}",
            (x, 774),
            7.3,
            align="center",
        )
        s.text(
            f"{title}     r = {mm(1000 * rotor['radius'])} мм     F = {mm(1e6 * rotor['area'])} мм²",
            (x, 507),
            7.3,
            align="center",
        )
        for row, y, offset in ((SA, 679, 20), (RK, 403, 0)):
            p = model.profiles[row, j]
            circle = circles[row, j]
            draw_profile(
                s,
                p,
                circle,
                (x + offset, y),
                row,
                8,
                profile_sheet_bounds(p, circle, row),
                angles=profile_flow_angles(p, model.triangles, key, row),
                hub=j == 0,
            )
        draw_reduced_channels(s, circles, x, 207, j, 5)
        for sign, p in [(-1, stator), (1, rotor)]:
            side = x + sign * 64
            s.text(
                f"Горло  {mm(p['throat_m'] * 1000, 3)} мм",
                (side, 186),
                5.2,
                align="center",
            )
        velocities(s, model, key, xt)
    s.text("Приведённые каналы  5:1", (602, 288), 7, align="center")
    s.line((37, 130), (1168, 130), "GRID")
    s.text(
        "Треугольники скоростей РК2     /     1 мм = 4 м/с",
        (513, 115),
        6.8,
        align="center",
    )
    for j, line in enumerate(
        [
            "Профили СА2 и РК2   8:1",
            "Размеры даны в мм.",
            "Скорости даны в м/с.",
            "Поток направлен сверху вниз.",
        ]
    ):
        s.text(line, (1011, 113 - 12 * j), 5.4)
    s.text(
        "Хорда b и угол γ даны по концам средней линии. Углы потока отсчитаны от окружного направления.",
        (38, 15),
        4.7,
    )
    s.text(
        "Радиусы даны по сечениям потока. Профили РК2 показаны зеркально.",
        (964, 15),
        4.7,
        align="right",
    )
    ascon = s.doc.styles.get("Standard").dxf.font.startswith("Ascon")
    for text in s.msp.query("TEXT"):
        value = text.dxf.text
        if value == "ТВД.02.01":
            value = f"ТВД.02.01 {tag}"
        text.dxf.text = value.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
        text.dxf.width = 1.12 if ascon else 0.76
    for layer in s.doc.layers:
        if layer.dxf.name not in ("0", "Defpoints"):
            layer.dxf.color = 7
    return s.doc


def save(model, folder=EXPORT, *, tag="N3"):
    sub = Path("N3/Основной") if tag == "N3" else Path("Основной") / tag
    stem = STEM.replace("N3", tag)
    paths = {}
    for ext in ("dxf", "pdf", "jpeg"):
        path = folder / ext.upper() / sub / (stem + "." + ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        paths[ext] = path
    sheet(model, tag=tag).saveas(paths["dxf"])
    doc = ezdxf.readfile(paths["dxf"])
    audit = doc.audit()
    if audit.errors or audit.fixes or doc.units != ezdxf.units.MM:
        raise ValueError("Ошибка формата DXF")
    space = doc.modelspace()
    check_hub_construction(model, space, "stage2_axial_A0")
    check_angle_vertices(space, sheet_cambers(space, 12), model)
    # Повторно измеряем основные профили уже в записанном DXF.
    sides = list(space.query('SPLINE[layer=="SUCTION" | layer=="PRESSURE"]'))
    if len(sides) != 12:
        raise ValueError("Требуются шесть замкнутых профилей")
    for idx, (j, _, _) in enumerate(CAD_SECTIONS):
        for off, row in enumerate((SA, RK)):
            i = 4 * idx + 2 * off
            area = dxf_area(sides[i : i + 2]) / 8**2
            np.testing.assert_allclose(
                area, model.profiles[row, j]["area"] * 1e6, rtol=5e-6
            )
    render_stage2_dxf(paths["dxf"], paths["pdf"], paths["jpeg"], dpi=100)
    pdf = PdfReader(paths["pdf"])
    if len(pdf.pages) != 1:
        raise ValueError("Ожидался один лист")
    box = pdf.pages[0].mediabox
    np.testing.assert_allclose(
        np.array([float(box.width), float(box.height)]) * 25.4 / 72,
        [1189, 841],
        atol=0.01,
    )
    directory = folder / "CSV" / tag
    directory.mkdir(parents=True, exist_ok=True)
    table(model).to_csv(
        directory / f"stage2_profiles_{tag}.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )


def preview(model, folder, *, tag="N3"):
    """Те же сечения без построительных линий. Равный масштаб обеих осей."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    from modules.dxf.profiles import blade_sheet_coordinates

    fig = plt.figure(figsize=(15, 9), facecolor="white")
    ink = "#132e43"
    gray = "#455F70"

    def note(x, y, string, size, color=ink, weight="normal", align="left"):
        fig.text(
            x,
            y,
            string,
            fontsize=size,
            color=color,
            weight=weight,
            ha=align,
            va="center",
        )

    def rule(y):
        fig.add_artist(
            plt.Line2D(
                [0.035, 0.967],
                [y, y],
                transform=fig.transFigure,
                lw=0.9,
                color="#cddbe0",
            )
        )

    note(0.035, 0.943, "Профили второй ступени", 24, weight="bold")
    note(
        0.965,
        0.943,
        f"{tag}    /    {model.state['geometry'][0]:,.0f} об/мин    /    зазор 0,50 мм".replace(
            ",", " ", 1
        ),
        14,
        gray,
        align="right",
    )
    rule(0.889)
    for x, label in zip(
        [0.190, 0.50, 0.810], ("Корень", "Среднее сечение", "Периферия"), strict=True
    ):
        note(x, 0.835, label, 16, weight="bold", align="center")
    for row, y, title, col in [
        (SA, 0.492, "Сопловой аппарат   ·   47 лопаток", "#08796f"),
        (RK, 0.115, "Рабочее колесо   ·   61 лопатка", "#205584"),
    ]:
        note(0.035, y + 0.278, title, 14, col, "bold")
        for (j, key, _), x in zip(CAD_SECTIONS, [0.19, 0.50, 0.81], strict=True):
            ax = fig.add_axes((x - 0.15, y + 0.033, 0.30, 0.236))
            ax.set_aspect("equal")
            ax.set_axis_off()
            p = model.profiles[row, j]

            def coords(values, row=row):
                return blade_sheet_coordinates(values * 1000, row)

            walls = [coords(p["polygon"] + [0, offset]) for offset in (0, p["pitch"])]
            low, high = np.min(walls, axis=(0, 1)), np.max(walls, axis=(0, 1))
            cx, cy = (low + high) / 2
            ax.set_xlim(cx - 21, cx + 21)
            ax.set_ylim(cy - 7.3, cy + 12.9)
            centers, widths, _, _, sample = stage2_circles(p)
            for i in sample:
                ax.add_patch(
                    Circle(
                        blade_sheet_coordinates(centers[i], row),
                        widths[i] / 2,
                        fc="none",
                        ec="#c6d3d9",
                        lw=0.85,
                    )
                )
            for wall in walls:
                ax.fill(*wall.T, color=col, zorder=3)
            ax.plot(
                *coords(p["throat_contacts"]).T,
                lw=2.6,
                color="#cb630c",
                solid_capstyle="round",
                zorder=4,
            )
            right = (
                f"Шаг {mm(p['pitch'] * 1000)} мм"
                if row == SA
                else f"Площадь {mm(p['area'] * 1e6)} мм²"
            )
            note(
                x,
                y,
                f"Горло {mm(1000 * p['throat_m'])} мм    /    {right}",
                12,
                gray,
                align="center",
            )
    rule(0.447)
    rule(0.074)
    note(
        0.035,
        0.034,
        "Эскиз   /   Поток направлен сверху вниз. Профили РК2 показаны зеркально.",
        11,
        gray,
    )
    note(
        0.965,
        0.034,
        "Оранжевый отрезок показывает горло канала",
        11,
        "#a44603",
        align="right",
    )
    sub = Path("N3/Основной") if tag == "N3" else Path("Основной") / tag
    path = folder / "JPEG" / sub / f"{tag}_profiles.jpeg"
    fig.savefig(path, dpi=130, pil_kwargs={"quality": 96, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    design = calculate()
    save(design)
    preview(design, EXPORT)
