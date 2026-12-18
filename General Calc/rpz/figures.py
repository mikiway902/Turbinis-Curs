"""Print-size plots from the same tables as the calculations."""

from io import BytesIO

from matplotlib.figure import Figure

from .data import read

BLUE, RED, GREEN = "#104e7c", "#9e3b18", "#22654a"


def picture(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    buf.seek(0)
    return buf


def contour(d):
    rows = read("meridional_contour")
    fig = Figure(figsize=(7.1, 1.98), layout="constrained")
    ax = fig.subplots()
    for ch in d.channel:
        l, r = 1000 * ch["x_le"], 1000 * ch["x_te"]
        ax.axvspan(l, r, color=BLUE if ch["kind"] == "СА" else RED, alpha=0.09, lw=0)
        ax.text((l + r) / 2, 73, ch["name"], ha="center", va="center", fontsize=10)
    for k, color, title in [("rhub", BLUE, "Втулка"), ("rtip", RED, "Корпус")]:
        ax.plot(
            [row["x"] * 1000 for row in rows],
            [row[k] * 1000 for row in rows],
            color=color,
            lw=1.6,
        )
        ax.text(
            92, 68 if k == "rhub" else 78, title, color=color, ha="center", fontsize=10
        )
    ax.set(
        xlabel="Осевая координата, мм",
        ylabel="Радиус, мм",
        ylim=(62, 83),
        xlim=(0, 110),
    )
    ax.set_yticks([65, 70, 75, 80])
    ax.grid(alpha=0.22)
    return picture(fig)


def radial(d):
    fig = Figure(figsize=(7.1, 2.9), layout="constrained")
    axes = fig.subplots(1, 2)
    for i, color, ls in [(1, BLUE, "-"), (2, RED, "--")]:
        g = [row for row in d.radial_inlet_distribution if row["Ступень"] == i]
        x = [v["r"] * 1000 for v in g]
        for ax, k, label in zip(
            axes, ["M", "rho"], ["Число Маха за СА", "Степень реактивности"]
        ):
            ax.plot(
                x, [v[k] for v in g], label=f"Ступень {i}", color=color, ls=ls, lw=1.8
            )
            ax.set(xlabel="Радиус, мм", ylabel=label)
    axes[0].axhline(1, lw=0.8, color="black", ls=":")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, frameon=False)
    return picture(fig)


def disks(d):
    fig = Figure(figsize=(7, 5.55), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for i, ax in enumerate(axes, 1):
        g = [x for x in d.ukr_disk_fields if x["rotor"] == i]
        for k, name, color, ls in [
            ("sr", "Радиальное", BLUE, "-"),
            ("st", "Окружное", RED, "--"),
            ("Mohr", "Эквивалентное", GREEN, "-."),
        ]:
            ax.plot(
                [v["r_mm"] for v in g],
                [v[k] for v in g],
                color=color,
                ls=ls,
                label=name,
                lw=1.7,
            )
        holes = [x for x in g if x["st_hole"] is not None]
        ax.scatter(
            [x["r_mm"] for x in holes],
            [x["st_hole"] for x in holes],
            color="black",
            marker="x",
            label="У отверстия",
            zorder=4,
        )
        ax.set(ylabel="Напряжение, МПа", xlim=(0, 66), ylim=(-350, 850))
        ax.text(0.98, 0.91, f"РК{i}", transform=ax.transAxes, ha="right", weight="bold")
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=9, loc="lower left", frameon=False, ncols=2)
    axes[-1].set_xlabel("Радиус, мм")
    return picture(fig)
