"""Векторный PDF, растровые листы и иллюстрации для проверки профилей."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .guides import NORMALS, TANGENTS
from .profiles import CAD_SECTIONS, CAD_VENETS, stage2_circles


def render_stage2_dxf(dxf_path, *args, **kwargs):
    """Основные листы читаем из опубликованных DXF."""
    import ezdxf

    return render_sheet(ezdxf.readfile(dxf_path), *args, **kwargs)


def render_sheet(doc, pdf_path, jpeg_path, dpi=85, SHEET_W=1189, SHEET_H=841):
    """Векторный PDF и JPEG из одной модели листа."""
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

    with plt.rc_context({"pdf.fonttype": 42}):
        figure = plt.figure(figsize=(SHEET_W / 25.4, SHEET_H / 25.4), facecolor="white")
        try:
            ax = figure.add_axes((0, 0, 1, 1))
            ax.set_axis_off()
            config = Configuration(
                background_policy=BackgroundPolicy.WHITE,
                color_policy=ColorPolicy.BLACK,
                lineweight_scaling=72 / 25.4,
                min_lineweight=0.15,
            )
            Frontend(
                RenderContext(doc), MatplotlibBackend(ax, adjust_figure=False), config=config
            ).draw_layout(doc.modelspace())
            ax.set_xlim(0, SHEET_W)
            ax.set_ylim(0, SHEET_H)
            figure.savefig(pdf_path)
            figure.savefig(jpeg_path, dpi=dpi, pil_kwargs={"quality": 95})
        finally:
            plt.close(figure)
    return Path(jpeg_path)


def render_hub_guides(dxf_path, image_path):
    """Цветная иллюстрация двух втулочных пар из сохранённого чертежа 1to1RESULT."""
    import ezdxf
    from ezdxf.path import make_path
    from matplotlib.lines import Line2D

    # Порядок export_stage2_sheet — в каждой колонке сначала СА2, затем РК2.
    # Первый сплайн SUCTION открывает пару, второй профиль записан на NEIGHBORS.
    pairs = []
    for e in ezdxf.readfile(dxf_path).modelspace():
        if e.dxf.layer == "SUCTION":
            if len(pairs) == 2:
                break
            pairs.append([])
        if pairs and e.dxftype() in ("LINE", "CIRCLE", "ARC", "SPLINE"):
            pairs[-1].append(e)

    ink = "#182635"
    styles = {
        TANGENTS: ("#096bc5", 0.95, 3, "Касательные"),
        NORMALS: ("#ce5300", 1.3, 4, "Нормали корытца"),
        "CHANNEL_CIRCLES": ("#bfccd7", 0.68, 1, "Окружности канала"),
    }
    fig = plt.figure(figsize=(11.6, 5.25), facecolor="white")
    try:
        panels = [(0.01, 0.16, 0.52, 0.70), (0.56, 0.16, 0.43, 0.70)]
        for (row, _), entities, panel in zip(CAD_VENETS, pairs, panels, strict=True):
            ax = fig.add_axes(panel)
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.margins(0.055)
            for e in entities:
                color, width, order, _ = styles.get(e.dxf.layer, (ink, 1.65, 5, ""))
                points = make_path(e).flattening(distance=0.001)
                xy = np.array([(p.x, p.y) for p in points])
                if e.dxf.layer == "CAMBER":
                    ax.plot(*xy.T, color=ink, lw=0.9, ls="-.", zorder=3)
                else:
                    ax.plot(*xy.T, color=color, lw=width, zorder=order, solid_capstyle="round")
            fig.text(
                panel[0] + panel[2] / 2,
                0.92,
                row,
                fontsize=15,
                weight="bold",
                color=ink,
                ha="center",
                va="center",
            )
        fig.add_artist(Line2D([0.55, 0.55], [0.16, 0.94], lw=0.8, color="#e1e6e9", transform=fig.transFigure))
        legend = [Line2D([], [], color=c, lw=2, label=t) for c, _, _, t in styles.values()]
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.50, 0.028),
            frameon=False,
            ncol=3,
            fontsize=11,
            labelcolor=ink,
            columnspacing=2.6,
        )
        fig.savefig(image_path, dpi=130)
    finally:
        plt.close(fig)


def render_profile_circles(profiles, space, image_path):
    """Цветная проверка шести пар по сплайнам и окружностям листа 1:1."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    # На пару приходится четыре стенки, две кромки у выносок и одна Dmax.
    walls = iter(space.query('SPLINE[layer!="CAMBER"]'))
    cambers = iter(space.query('SPLINE[layer=="CAMBER"]'))
    edges = iter(space.query('CIRCLE[layer=="PROFILE_EDGES"]'))
    maxima = iter(space.query('CIRCLE[layer=="PROFILE_DMAX"]'))
    channels = iter(space.query('CIRCLE[layer=="CIRCLES"]'))
    ink = "#162c3c"
    colors = ("#0676bb", "#c24a1c", "#00805f")
    names = ("Входная кромка", "Выходная кромка", "Максимальная толщина")

    def ring(ax, entity, color, width, order):
        c = entity.dxf.center
        ax.add_patch(
            Circle((c.x, c.y), entity.dxf.radius, fill=False, edgecolor=color, linewidth=width, zorder=order)
        )

    fig = plt.figure(figsize=(14.5, 8.55), facecolor="white")
    try:
        fig.text(
            0.04,
            0.936,
            "Средние линии и окружности профилей второй ступени",
            size=19,
            weight="bold",
            color=ink,
        )
        fig.text(0.96, 0.939, "Лист 1   /   Фрагменты DXF", size=11, ha="right", color="#476175")
        titles = ("Корневое сечение", "Среднее сечение", "Периферийное сечение")
        for col, ((j, _, _), title) in enumerate(zip(CAD_SECTIONS, titles, strict=True)):
            left = 0.096 + 0.293 * col
            fig.text(left + 0.134, 0.838, title, ha="center", color=ink, weight="bold", size=13)
            for k, (row, _) in enumerate(CAD_VENETS):
                y = 0.484 - 0.387 * k
                if col == 0:
                    fig.text(
                        0.047, y + 0.162, row, ha="center", va="center", color=ink, weight="bold", size=15
                    )
                ax = fig.add_axes([left, y, 0.268, 0.322])
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.margins(0.042)
                for _ in stage2_circles(profiles[row, j])[-1]:
                    ring(ax, next(channels), "#c7d4da", 0.67, 0)
                for curves, count, style, width in ((walls, 4, "-", 1.28), (cambers, 2, "-.", 0.93)):
                    for _ in range(count):
                        spline = next(curves).construction_tool()
                        points = spline.points(np.linspace(0.0, spline.max_t, 1501))
                        xy = np.array([(p.x, p.y) for p in points])
                        ax.plot(*xy.T, color=ink, lw=width, linestyle=style)
                maximum = next(maxima)
                for circle, color in zip((next(edges), next(edges), maximum), colors, strict=True):
                    ring(ax, circle, color, 1.65, 3)
                diameter = f"{2 * maximum.dxf.radius:.3f}".replace(".", ",")
                fig.text(
                    left + 0.134, y - 0.012, f"Dmax = {diameter} мм", ha="center", size=10.5, color=colors[2]
                )
        for y in (0.895, 0.44):
            fig.add_artist(Line2D([0.04, 0.96], [y, y], lw=0.8, color="#d1dce2", transform=fig.transFigure))
        legend = [
            Line2D([], [], color="none", marker="o", ms=10, mfc="none", mec=color, mew=1.9, label=name)
            for color, name in zip(colors, names, strict=True)
        ]
        legend.append(Line2D([], [], color=ink, lw=1.2, ls="-.", label="Средняя линия"))
        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=4,
            fontsize=12,
            frameon=False,
            bbox_to_anchor=(0.5, 0.008),
            labelcolor=ink,
            columnspacing=3.3,
            handletextpad=0.22,
        )
        fig.savefig(image_path, dpi=123)
    finally:
        plt.close(fig)
