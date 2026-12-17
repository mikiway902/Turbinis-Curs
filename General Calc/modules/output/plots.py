"""Распределения по радиусу, треугольники, проточная часть и напряжения."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Polygon

from ..mechanics.materials import ZHS6U_RUPTURE_DATA
from ..mechanics.strength import lm_sigma

_UKR_TEAL = "#008f91"
_UKR_BLUE = "#259fc1"


def _ukr_angle_arc(ax, angle, radius, label, color="0.25"):
    """Размерная дуга от положительного направления ξ к заданному углу."""
    angle = (float(angle) + np.pi) % (2 * np.pi) - np.pi
    if abs(angle) < 1e-10:
        ax.annotate(
            label,
            (radius, 0),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
        return
    degrees = np.degrees(angle)
    ax.add_patch(
        Arc(
            (0, 0),
            2 * radius,
            2 * radius,
            theta1=min(0, degrees),
            theta2=max(0, degrees),
            color=color,
            lw=0.8,
        )
    )
    end = radius * np.array([np.cos(angle), np.sin(angle)])
    before = radius * np.array([np.cos(angle * 0.94), np.sin(angle * 0.94)])
    ax.annotate(
        "", end, before, arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8}
    )
    mid = 1.14 * radius * np.array([np.cos(angle / 2), np.sin(angle / 2)])
    ax.text(
        *mid,
        label,
        fontsize=8,
        color=color,
        ha="center",
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
    )


def _ukr_section(ax, section, neutral=False):
    p = np.asarray(section["centered"], dtype=float) * 1e3
    axes = np.asarray(section["principal_axes"], dtype=float)
    length = max(float(np.max(np.linalg.norm(p, axis=1))), np.finfo(float).eps)
    ax.add_patch(
        Polygon(
            p,
            closed=True,
            facecolor="#e6f5f3",
            edgecolor=_UKR_TEAL,
            lw=1.7,
            hatch="///",
            zorder=2,
        )
    )
    for direction, label, color in [
        (np.array([1.0, 0.0]), "ξ", _UKR_BLUE),
        (np.array([0.0, 1.0]), "η", _UKR_BLUE),
        (axes[:, 0], "u", "0.4"),
        (axes[:, 1], "v", "0.4"),
    ]:
        ax.plot(
            *np.array([-1.17 * length * direction, 1.17 * length * direction]).T,
            color=color,
            lw=0.7,
            zorder=1,
        )
        end = 1.17 * length * direction
        ax.annotate(
            label,
            end,
            xytext=(3, 3),
            textcoords="offset points",
            color=color,
            fontsize=9,
        )
    ax.scatter([0], [0], c="black", s=14, zorder=4)
    ax.annotate("O", (0, 0), xytext=(4, -12), textcoords="offset points", fontsize=8)
    for label, index in section["points"].items():
        point = p[int(index)]
        ax.scatter(*point, s=13, color=_UKR_TEAL, zorder=4)
        ax.annotate(label, point, xytext=(4, 5), textcoords="offset points", fontsize=8)
    angle = float(section["principal_angle_rad"])
    _ukr_angle_arc(ax, angle, 0.56 * length, f"φ = {np.degrees(angle):.2f}°")
    if neutral:
        gradient = np.asarray(section["stress_gradient"], dtype=float)
        norm = float(np.linalg.norm(gradient))
        if norm > 0:
            normal = gradient / norm
            tangent = np.array([-normal[1], normal[0]])
            ends = np.array([-1.3 * length * tangent, 1.3 * length * tangent])
            ax.plot(*ends.T, "--", color="#a44a00", lw=1, label="σизг = 0")
            shift = -float(section["sigma_tension"]) / norm * 1e3 * normal
            # Нулевая линия суммарных напряжений может лежать вне сечения.
            if np.linalg.norm(shift) <= 1.3 * length:
                ax.plot(*(ends + shift).T, ":", color="#942c7d", lw=1.2, label="σΣ = 0")
            else:
                ax.text(
                    0.02,
                    0.02,
                    "σΣ = 0 вне поля чертежа",
                    transform=ax.transAxes,
                    fontsize=7,
                    color="#942c7d",
                )
            beta = section.get("neutral_angle_rad")
            if beta is not None:
                _ukr_angle_arc(
                    ax, beta, 0.85 * length, f"θн = {np.degrees(beta):.2f}°", "#a44a00"
                )
            ax.legend(loc="upper left", fontsize=7, framealpha=0.85)
        else:
            ax.text(
                0.02,
                0.02,
                "Изгиб отсутствует; нейтральная линия не определена",
                transform=ax.transAxes,
                fontsize=7,
                wrap=True,
            )
    ax.set(
        xlim=(-1.42 * length, 1.42 * length),
        ylim=(-1.42 * length, 1.42 * length),
        xlabel="ξ − ξO, мм",
        ylabel="η − ηO, мм",
        title=f"{section['name']} сечение\nr = {section['r']:.4f} м",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.15)


def _ukr_epure(ax, distance, stress, title, point_distances, point_values):
    # Расстояния на ординате — мм, напряжения на абсциссе — МПа.
    y = np.asarray(distance, dtype=float) * 1e3
    x = np.asarray(stress, dtype=float) * 1e-6
    ax.fill_betweenx(
        y, 0, x, facecolor="#e6f5f3", edgecolor=_UKR_TEAL, hatch="---", linewidth=0.8
    )
    ax.plot(x, y, color=_UKR_TEAL, lw=1.5)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.axhline(0, color="0.55", lw=0.6)
    for label, distance_value in point_distances.items() if np.any(x) else ():
        value = float(point_values[label]) * 1e-6
        ordinate = float(distance_value) * 1e3
        ax.scatter([value], [ordinate], s=13, color=_UKR_TEAL, zorder=4)
        ax.annotate(
            f"{label}: {value:.3f}",
            (value, ordinate),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    low, high = float(np.min(x)), float(np.max(x))
    width = max(abs(low), abs(high), high - low)
    if width == 0:
        ax.set_xlim(-1, 1)
        ax.text(
            0.98,
            0.98,
            "A = B = C = 0 МПа",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
    else:
        ax.set_xlim(min(0.0, low) - 0.22 * width, max(0.0, high) + 0.55 * width)
        ax.text(
            0.02,
            0.98,
            f"min {low:.3f}\nmax {high:.3f} МПа",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
        )
    height = float(np.ptp(y))
    ax.set_ylim(float(np.min(y)) - 0.12 * height, float(np.max(y)) + 0.15 * height)
    ax.set(title=title, xlabel="σ, МПа", ylabel="s, мм")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.18)


def plot_ukr_stress_epures(result):
    """Эпюры по направлению градиента: растяжение, изгиб и их сумма."""
    fig, axes = plt.subplots(3, 4, figsize=(15, 11), constrained_layout=True)
    for row, section in zip(axes, result["sections"]):
        _ukr_section(row[0], section, neutral=True)
        p = np.asarray(section["centered"], dtype=float)
        gradient = np.asarray(section["stress_gradient"], dtype=float)
        norm = float(np.linalg.norm(gradient))
        # При нулевом изгибе используем v только как координату развертки;
        # никакой фиктивный наклон эпюры или нейтральной линии не вводится.
        direction = (
            gradient / norm if norm > 0 else np.asarray(section["principal_axes"])[:, 1]
        )
        distance = p @ direction
        ends = np.array([np.min(distance), np.max(distance)])
        tension = float(section["sigma_tension"])
        indices = section["points"]
        point_distances = {key: distance[int(index)] for key, index in indices.items()}
        bending_vertices = np.asarray(section["sigma_bending"]).reshape(-1)
        total_vertices = np.asarray(section["sigma_total"]).reshape(-1)
        for ax, stress, title, values in [
            (
                row[1],
                np.full(2, tension),
                "Растяжение σN = N/F",
                {key: tension for key in indices},
            ),
            (
                row[2],
                norm * ends,
                "Изгиб σизг",
                {key: bending_vertices[int(index)] for key, index in indices.items()},
            ),
            (
                row[3],
                tension + norm * ends,
                "Суммарное σΣ = σN + σизг",
                {key: total_vertices[int(index)] for key, index in indices.items()},
            ),
        ]:
            _ukr_epure(ax, ends, stress, title, point_distances, values)
        if norm == 0:
            row[2].text(
                0.5,
                0.72,
                "Градиент напряжений равен нулю",
                transform=row[2].transAxes,
                ha="center",
                fontsize=8,
            )
    fig.suptitle(
        f"РК{result['rotor']} — эпюры нормальных напряжений\n"
        "s — расстояние от центра масс вдоль ∇σ; при ∇σ = 0 — вдоль v"
    )
    return [fig]


def plot_radials(radials):
    _fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for i, rd in enumerate(radials, 1):
        for side, key, angle, style in (
            ("inlet", "M_c", "β₁", "-"),
            ("outlet", "M_w", "β₂", "--"),
        ):
            state = rd[side]
            label = f"РК{i} · {'вход' if side == 'inlet' else 'выход'}"
            axes[0].plot(state.r * 1e3, state[key], style, label=label)
            axes[1].plot(state.r * 1e3, state.beta, style, label=f"РК{i} · {angle}")
        axes[1].plot(rd["inlet"].r * 1e3, rd["inlet"].alpha, ":", label=f"СА{i} · α₁")
        axes[2].plot(rd["outlet"].r * 1e3, rd["outlet"]["psi_required"], label=f"РК{i}")
    for ax, ylabel in zip(
        axes, ("Mc₁ и Mw₂", "Угол потока, °", "Требуемый ψ"), strict=True
    ):
        ax.set(xlabel="Радиус, мм", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    if plt.get_backend().lower() != "agg":
        plt.show()


def plot_triangles(radials, rpm):
    # В каждом среднем массовом сечении вход и выход РК показываются из общего полюса.
    _fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.8), layout="constrained", sharey=True
    )
    colors = {"C": "tab:blue", "W": "tab:orange", "U": "tab:green"}
    for i, (ax, rd) in enumerate(zip(axes, radials, strict=True), 1):
        values = rd.get("blade_sections", rd["sections"]).iloc[2]
        ax.axhline(0, color="0.75", lw=0.8)
        for prefix, sign, suffix in (("in", 1, "₁"), ("out", -1, "₂")):
            key = prefix + "_"
            c = -np.array([sign * values[key + "cu"], values[key + "ca"]])
            u = np.array([-2 * np.pi * rpm / 60 * values[key + "r"], 0.0])
            w = c - u
            for name, a, b in (
                ("C", np.zeros(2), c),
                ("W", np.zeros(2), w),
                ("U", w, c),
            ):
                color = colors[name]
                ax.annotate(
                    "", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": color}
                )
                ax.annotate(
                    name + suffix,
                    (a + b) / 2,
                    xytext=(4, -8 if name == "U" else 4),
                    textcoords="offset points",
                    color=color,
                )
        ax.text(0, 8, "O", ha="center")
        ax.set(
            title=f"РК{i} · 50 % расхода",
            xlabel="Окружная координата, м/с",
            aspect="equal",
            adjustable="box",
        )
        ax.grid(alpha=0.16)
        ax.autoscale_view()
        ax.set_xlim(-650, 470)
        ax.set_ylim(-205, 32)
    axes[0].set_ylabel("Осевая координата вида, м/с")
    if plt.get_backend().lower() != "agg":
        plt.show()


def plot_channel(channel):
    _fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    stations = channel["stations"]
    contour = channel["contour"]
    ax.plot(contour.x * 1e3, contour.rhub * 1e3, label="Втулка")
    ax.plot(contour.x * 1e3, contour.rtip * 1e3, label="Корпус")
    for row in channel["blade_rows"].itertuples():
        ax.axvspan(
            row.x_le * 1e3,
            row.x_te * 1e3,
            alpha=0.13,
            color="tab:blue" if row.kind == "СА" else "tab:orange",
        )
        ax.text(
            (row.x_le + row.x_te) * 0.5e3, row.rtip * 1e3 + 1.5, row.name, ha="center"
        )
    ax.scatter(stations.x * 1e3, stations.rhub * 1e3, s=8)
    ax.set(
        xlabel="Осевая координата, мм",
        ylabel="Радиус, мм",
        title="Фиксированный меридиональный контур",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left")
    if plt.get_backend().lower() != "agg":
        plt.show()


def plot_material(strength, points_lm):
    _fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    p_axis = np.linspace(points_lm[0, 0], points_lm[-1, 0], 160)
    ax.semilogy(
        p_axis,
        lm_sigma(p_axis * 1000, points_lm),
        label="Мастер-кривая равноосного ЖС6У",
    )
    ax.scatter(
        points_lm[:, 0],
        points_lm[:, 1],
        s=16,
        label="Точки табл. 15, использованные в модели",
    )
    unused_points = ZHS6U_RUPTURE_DATA.loc[~ZHS6U_RUPTURE_DATA.used_in_lm]
    ax.scatter(
        unused_points.P_1000,
        unused_points.sigma_MPa,
        marker="o",
        facecolors="none",
        edgecolors="gray",
        s=30,
        label="Точки вне монотонной кривой",
    )
    for i, g in strength["table"].groupby("rotor"):
        row = g.iloc[0]
        ax.scatter(
            row["P_K"] / 1000,
            row["allowable_MPa"],
            marker="x",
            s=45,
            label=f"РК{i}, {row['life_hours']:g} ч",
        )
    ax.set(xlabel="P / 1000, K", ylabel="Напряжение, МПа")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    if plt.get_backend().lower() != "agg":
        plt.show()


def plot_disks(disk, disk_tables, disk_variants, output):
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), layout="constrained")
    for i, d in disk_tables.items():
        var = pd.concat(disk_variants).query("rotor == @i")
        for k, (suffix, label) in enumerate(
            [("_I", "I расчёт"), ("_II", "II расчёт"), ("", "Итог")]
        ):
            ax = axes[k, i - 1]
            for key, style, legend in [
                ("sr", "-", "Радиальное"),
                ("st", "--", "Окружное"),
                ("eq" + suffix if suffix else "Mohr", ":", "По Мору"),
            ]:
                ax.plot(
                    d.r_mm,
                    d[key + suffix if key in ["sr", "st"] else key],
                    style,
                    lw=2,
                    label=legend,
                )
            if k == 2:
                ax.scatter(
                    d.r_mm, d.st_hole, marker="x", color="black", label="У отверстия"
                )
            ax.set_title(f"РК{i}   /   {label}")
        ax = axes[-1, i - 1]
        for name, group in var.groupby("variant", sort=False):
            ax.plot(group.r_mm, group.Mohr, label=name)
        ax.set_title(f"РК{i}   /   Влияние нагрузки на обод и нагрева")
        for ax in axes[:, i - 1]:
            ax.set(xlabel="Радиус, мм", ylabel="Напряжение, МПа")
            ax.axvspan(
                disk.bolt_radius_mm - disk.bolt_diameter_mm / 2,
                disk.bolt_radius_mm + disk.bolt_diameter_mm / 2,
                color="black",
                alpha=0.05,
            )
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, ncol=2)
    fig.savefig(output.png / "disk_stresses.png", dpi=180)
    if plt.get_backend().lower() != "agg":
        plt.show()
