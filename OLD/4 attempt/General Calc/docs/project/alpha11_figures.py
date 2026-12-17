"""Иллюстрации для расчёта ALPHA11 по фактическим координатам сечений."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from modules.efficiency import metrics

INK = "#152f47"
BLUE = "#116b9c"
GREEN = "#087866"
OLD = "#8f9daa"
ORANGE = "#c35827"


def heading(fig, title, note):
    fig.text(0.045, 0.953, title, fontsize=19, weight="bold", color=INK, va="top")
    fig.text(0.045, 0.893, note, fontsize=11.2, color="#44596f", va="top")


def xy(p):
    data = p["polygon"] * 1000
    return data[:, 1] - data[0, 1], -data[:, 0]


def draw_profile(ax, p, color):
    x, y = xy(p)
    ax.fill(x, y, color=color, alpha=0.12)
    ax.plot(x, y, color=color, lw=1.6)
    cx, cy = 1000 * p["thickness_circle_center"]
    center = (cy - 1000 * p["polygon"][0, 1], -cx)
    ax.add_patch(Circle(center, 500 * p["maximum_thickness_m"], ec=ORANGE, fc="none", lw=1.1))
    ax.scatter(*center, s=5, color=ORANGE)
    ax.axis("off")
    ax.set_aspect("equal", adjustable="datalim")


def figures(folder: Path, t, ch, reference, profiles):
    folder.mkdir(exist_ok=True, parents=True)
    fig = Figure(figsize=(15, 10.5), facecolor="white")
    heading(
        fig,
        "Профили четырёх венцов при α₁ = 11°"
        + ("    ·    Без утонения" if folder.name.endswith("-THICK") else "    ·    Контрольный вариант"),
        "Все сечения в одном масштабе. Окружность показывает максимальную толщину. Под профилем указаны толщина и площадь сечения.",
    )
    for j, title in enumerate(["Втулка", "25%", "Середина", "75%", "Периферия"]):
        fig.text(0.187 + j * 0.176, 0.827, title, ha="center", color=INK, fontsize=12, weight="bold")
    for i, name in enumerate(["СА1", "РК1", "СА2", "РК2"]):
        y = 0.65 - i * 0.187
        col = GREEN if i % 2 else BLUE
        fig.text(0.03, y + 0.075, name, fontsize=15, weight="bold", color=col)
        fig.text(0.03, y + 0.047, f"Z = {profiles[name, 0]['Z']}", fontsize=11, color=INK)
        for j in range(5):
            p = profiles[name, j]
            x = 0.187 + j * 0.176
            ax = fig.add_axes((x - 0.084, y + 0.012, 0.168, 0.148))
            draw_profile(ax, p, col)
            ax.set_aspect("equal", adjustable="box")
            xx, _ = xy(p)
            xx = np.mean([xx.min(), xx.max()])
            ax.set_xlim(xx - 21.5, xx + 21.5)
            ax.set_ylim(-18, 5)
            label = f"{p['maximum_thickness_m'] * 1e3:.2f} мм    ·    {p['area'] * 1e6:.2f} мм²".replace(
                ".", ","
            )
            fig.text(x, y + 0.008, label, color=INK, ha="center", fontsize=10)
    fig.text(
        0.045,
        0.035,
        "Сечения выбраны по доле расхода. У РК торец металла отстоит от корпуса на 0,25 мм.",
        fontsize=10.5,
        color=INK,
    )
    fig.savefig(folder / "Сечения.png", dpi=155)

    fig = Figure(figsize=(13, 8.5), facecolor="white")
    heading(
        fig,
        "Как изменилась периферия рабочих лопаток",
        "Серым показан BOOK90, зелёным — новый профиль. Входные кромки совмещены. Оранжевый круг вписан в новый контур.",
    )
    from .check_alpha11 import thickness

    for i, name in enumerate(["РК1", "РК2"]):
        left = 0.075 + i * 0.495
        new, old = profiles[name, 4], reference[name, 4]
        label = f"{name}     {1000 * old['maximum_thickness_m']:.2f}  →  {1000 * new['maximum_thickness_m']:.2f} мм"
        fig.text(left, 0.785, label.replace(".", ","), color=INK, weight="bold", fontsize=15)
        ax = fig.add_axes((left - 0.026, 0.45, 0.43, 0.32))
        ax.plot(*xy(old), color=OLD, lw=1.65)
        draw_profile(ax, new, GREEN)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-26, 6)
        ax.set_ylim(-13, 2.4)
        ax = fig.add_axes((left, 0.136, 0.383, 0.252))
        for p, col in [(old, OLD), (new, GREEN)]:
            x, d = thickness(p["vinogradov_section"])
            ax.plot(x, d, color=col, lw=2.2)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 3.65)
        ax.set_ylabel("Расстояние, мм", fontsize=10, color=INK)
        ax.set_xlabel("Координата на спинке, % осевой ширины", fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bac7cf")
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(axis="y", color="#dfe6ea", lw=0.8)
        ax.set_axisbelow(True)
    fig.text(
        0.045,
        0.029,
        "График показывает кратчайшее расстояние от спинки до корытца без скруглений кромок. В заголовках указан диаметр вписанного круга.",
        color=INK,
        fontsize=10,
    )
    fig.savefig(folder / "Торцы.png", dpi=155)

    fig = Figure(figsize=(13, 5.9), facecolor="white")
    heading(
        fig,
        "Меридиональное сечение турбины",
        f"Диаметр корпуса 204,5 мм     ·     37 100 об/мин     ·     {t['power_W'] / 1000:.0f} кВт     ·     Полный КПД {metrics(t)['eta_tt_pct']:.3f}%".replace(
            ".", ","
        ),
    )
    ax = fig.add_axes((0.075, 0.165, 0.885, 0.585))
    wall = ch["contour"].drop_duplicates("x")
    x, r = wall.x * 1e3, wall.rhub * 1e3
    ax.fill_between(x, r, wall.rtip * 1e3, color="#e7eff3")
    ax.plot(x, r, color=INK, lw=2.2)
    ax.plot(x, wall.rtip * 1e3, color=INK, lw=2.2)
    for row in ch["blade_rows"].itertuples():
        col = BLUE if row.kind == "СА" else GREEN
        a, b = row.x_le * 1000, row.x_te * 1000
        tip = row.rtip * 1000 - (0.25 if row.kind == "РК" else 0)
        ax.fill([a, b, b, a], [np.interp(a, x, r), np.interp(b, x, r), tip, tip], color=col, alpha=0.18)
        ax.vlines([a, b], np.interp([a, b], x, r), tip, colors=col, lw=1.4)
        ax.text((a + b) / 2, 105, row.name, color=col, ha="center", fontsize=12, weight="bold")
        ax.text(
            (a + b) / 2,
            1000 * row.rhub - 2.8,
            f"{1000 * row.l_out:.2f}".replace(".", ","),
            color=col,
            ha="center",
            weight="bold",
        )
    ax.set(
        xlabel="Осевая координата, мм", ylabel="Радиус, мм", xlim=(-2, 111), ylim=(72, 108), aspect="equal"
    )
    ax.set_xticks(np.arange(0, 111, 10))
    ax.grid(color="#e2e8ee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.045,
        0.038,
        "Под венцами приведены выходные высоты газового канала в мм. Заливка показывает границы венцов по расчётным станциям.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(folder / "Канал.png", dpi=155)
