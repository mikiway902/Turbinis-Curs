from math import comb

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np


def compare_root(old, new, old_params, new_params, out_dir):
    from pick_thickness import flanks_by_side

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1, 1, 1.9]})
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.18, top=0.76, wspace=0.31)
    fig.suptitle("Втулка рабочего колеса", fontsize=20, x=0.047, y=0.97, ha="left")
    fig.text(
        0.047, 0.86, "Сечения в одном масштабе. Ось потока направлена вниз.", color="#435563", fontsize=10
    )
    suction, pressure, ring = "#255a74", "#9c4827", "#968022"
    for i, (ax, curves, p) in enumerate(zip(axes[:2], (old, new), (old_params, new_params))):
        for c in curves:
            pts = c.trace(np.linspace(0, 1, 140))
            ax.plot(-pts[:, 1], -pts[:, 0], c="#46535c", lw=1.6)
        for side, color in zip(flanks_by_side(curves), (suction, pressure)):
            for c in side:
                x, y = c.trace(np.linspace(0, 1, 140)).T
                ax.plot(-y, -x, c=color, lw=2.2)
        ax.add_patch(Circle((-p.ym, -p.xm), p.Dmax / 2, fill=False, lw=1.3, edgecolor=ring))
        ax.plot(-p.ym, -p.xm, "+", ms=6, c=ring)
        ax.set(aspect="equal", xlim=(-5.8, 4.7), ylim=(-17.4, 1.2))
        ax.axis("off")
        ax.set_title(("Исходное" if i == 0 else "После подбора"), fontsize=13)
        label = f"x/bₐ = {100*p.xm/p.bx:.0f}%   ·   Dmax/b = {100*p.Dmax/p.b:.2f}%".replace(".", ",")
        ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center", fontsize=9)
    ax = axes[2]
    for i, curves in enumerate((old, new)):
        parts = flanks_by_side(curves)[1]
        xs = []
        angles = []
        for c in parts:
            t = np.linspace(0, 1, 140)
            x = c.trace(t)[:, 0]
            cp = c.points
            n = len(cp) - 1
            base = np.column_stack([comb(n - 1, j) * t**j * (1 - t) ** (n - 1 - j) for j in range(n)])
            vel = n * base @ np.diff(cp, axis=0)
            xs.extend(100 * x / old_params.bx)
            angles.extend(np.degrees(np.arctan2(vel[:, 1], vel[:, 0])))
        ax.plot(
            xs,
            angles,
            c=("#888e92", pressure)[i],
            ls=("--", "-")[i],
            lw=(1.7, 2.4)[i],
            label=("Исходное", "После подбора")[i],
        )
    ax.axhline(0, color="#c8ccce", lw=0.8, zorder=0)
    ax.set(
        title="Касательная к корытцу",
        xlabel="Расстояние от входа, % осевой хорды",
        ylabel="Угол к оси потока, °",
        xlim=(0, 100),
        ylim=(-62, 43),
    )
    ax.yaxis.grid(alpha=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aab4ba")
    ax.tick_params(color="#aab4ba")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.legend(
        [Line2D([], [], c=color, lw=2) for color in (suction, pressure, ring)],
        ["Спинка", "Корытце", "Окружность максимальной толщины"],
        fontsize=9,
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.034, 0.015),
    )
    fig.savefig(out_dir / "Втулка РК до и после.png", dpi=180, facecolor="white")
    plt.close(fig)
