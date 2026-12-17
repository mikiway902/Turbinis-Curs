"""Расчётные ведомости H16. Старые листы А20-14 остаются отдельным комплектом."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..geometry.vinogradov import construct
from ..h16 import compare, reference, target_angles
from ..h16_selection import ROWS, finalists


def summary(results):
    goal = target_angles(reference())
    rows = []
    for label, result in results.items():
        t = result["state"]
        cfg = t["cfg"]
        table = result["table"]
        rows.append(
            dict(
                case=label,
                **compare(t, goal),
                eta_ts_pct=100 * t["ets"],
                eta_pc=cfg.eta_pc,
                air_kg_s=t["air"],
                fuel_kg_h=t["air"] * cfg.air_burn * t["up"]["f"] * 3600,
                cp=t["cp"],
                Htt_kJ_kg=t["Htt"] / 1000,
                Lt_kJ_kg=t["Lt"] / 1000,
                max_gamma_deg=table.gamma_delta.abs().max(),
                max_chord_mm=table.chord_delta.abs().max(),
                mass_error_pct=max(abs(rad["residual"]) for rad in result["radials"])
                * 100,
            )
        )
    return pd.DataFrame(rows).sort_values("rms_deg", ignore_index=True)


def diagnostics(results):
    data = []
    for label, result in results.items():
        for i, (s, rad) in enumerate(
            zip(result["state"]["stages"], result["radials"], strict=True), 1
        ):
            pressure = rad["inlet"]
            psi = rad["blade_sections"].psi_required
            remaining = s["H0"] - sum(
                s[k] for k in ("Lt", "hc_eff", "hl", "hv", "hgap", "hdisc")
            )
            data.append(
                dict(
                    case=label,
                    stage=i,
                    **s,
                    energy_error_J_kg=remaining,
                    mass_error_pct=100 * rad["residual"],
                    M1_max=pressure.M.max(),
                    rho_hub=pressure.rho.min(),
                    psi_min=psi.min(),
                    psi_max=psi.max(),
                    alpha_shortfall_deg=max(0.0, 11 - s["a1"]),
                )
            )
    return pd.DataFrame(data)


def write_tables(folder, results, grids):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)

    def save(name, frame):
        frame.to_csv(
            folder / (name + ".csv"),
            encoding="utf-8-sig",
            float_format="%.11g",
            index=False,
        )

    save("summary", summary(results))
    save("stages", diagnostics(results))
    for key in ["checks", "loads", "table"]:
        save(
            "sections" if key == "table" else key,
            pd.concat([r[key].assign(case=n) for n, r in results.items()]),
        )
    save(
        "channel",
        pd.concat(
            [r["channel"]["blade_rows"].assign(case=n) for n, r in results.items()]
        ),
    )
    save(
        "radial",
        pd.concat(
            [
                g["inlet"].assign(case=n, stage=i)
                for n, r in results.items()
                for i, g in enumerate(r["radials"], 1)
            ]
        ),
    )
    save(
        "triangles",
        pd.concat(
            [
                g["blade_sections"].assign(case=n, stage=i)
                for n, r in results.items()
                for i, g in enumerate(r["radials"], 1)
            ]
        ),
    )
    tops = []
    for name, data in grids.items():
        save("grid_" + name, data)
        tops.append(finalists(data, alternate=name == "K75"))
    save("selection", pd.concat(tops).sort_values("rms_deg"))


def angles_plot(results):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    names = ["А20-14", *results]
    colors = ["#49576c", "#087b77", "#c25429", "#6558b6"]
    values = [target_angles(reference())]
    for r in results.values():
        values.append(
            np.array(
                [
                    [
                        np.full(5, s["a1"]),
                        g["blade_sections"].in_beta,
                        g["blade_sections"].out_beta,
                    ]
                    for s, g in zip(r["state"]["stages"], r["radials"], strict=True)
                ]
            )
        )
    for (i, j), ax in np.ndenumerate(axes):
        for k, v in enumerate(values):
            ax.plot(
                [0, 25, 50, 75, 100],
                v[i, j],
                label=names[k],
                color=colors[k],
                ls="--" if not k else "-",
                marker="o",
                ms=4,
                lw=2,
            )
        ax.set_title(
            [
                f"СА{i + 1}   ·   α₁ на выходе",
                f"РК{i + 1}   ·   β₁ на входе",
                f"РК{i + 1}   ·   β₂ на выходе",
            ][j],
            loc="left",
            size=12,
        )
        if i == 0 and j == 0:
            ax.axhline(11, color="#888", lw=0.8, ls=":")
            ax.text(99, 10.94, "11°", ha="right", va="top", color="#555")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Угол, °")
        if i == 1:
            ax.set_xlabel("Доля расхода, %")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=4,
        frameon=False,
    )
    return fig


def profiles_plot(label, result):
    """Сравнение в локальной системе построения, x вдоль оси турбины."""
    ref = reference()
    design = pd.read_csv(
        Path(__file__).resolve().parents[2] / "Виноградов" / "Параметры профилей.csv"
    ).set_index(["Венец", "Сечение"])
    fig, axes = plt.subplots(4, 3, figsize=(12, 11))
    fig.subplots_adjust(
        left=0.055, bottom=0.035, top=0.89, right=0.97, wspace=0.07, hspace=0.22
    )
    fig.suptitle(
        f"{label}   /   Профили по высоте лопатки", fontsize=17, y=0.982, weight="bold"
    )
    for (i, col), ax in np.ndenumerate(axes):
        j = 2 * col
        name = ROWS[i]
        p = result["profiles"][name, j]
        src = design.loc[name, j]
        spec = {
            "bax": src["bₐ, мм"] / 1000,
            "pitch": ref.loc[(name, j), "Шаг, мм"] / 1000,
            "rLE": src["Радиус входной кромки, мм"] / 1000,
            "rTE": src["Радиус выходной кромки, мм"] / 1000,
            "beta_in_metal": src["Угол входа по металлу, °"],
            "trailing_wedge_deg": src["Выходной клин, °"],
            "height_in": 1.0,
            "height_out": 1.0,
        }
        # Сравниваем только формы. Высота нужна для пересчёта горла и не влияет на контур.
        old = construct(
            spec,
            src["Угол установки, °"],
            src["Входной клин, °"],
            src["Угол выхода по металлу, °"],
            src["Отношение длин касательных"],
        )
        for blade, color, title, style in [
            (p["vinogradov_section"].blade, "#087b77", label, "-"),
            (old.blade, "#ac4e26", "А20-14", "--"),
        ]:
            x, y = blade.contour().T * 1000
            ax.plot(-y, x, color=color, label=title, ls=style, lw=1.6)
            if style == "-":
                ax.fill(-y, x, color=color, alpha=0.065)
        ax.set_aspect("equal")
        ax.set_ylim(17, -1)
        ax.set_xlim(
            {"СА1": (-3, 35), "РК1": (-14, 24), "СА2": (-9, 29), "РК2": (-17, 21)}[name]
        )
        ax.axis("off")
        if col == 0:
            ax.text(
                -0.1,
                0.5,
                name,
                transform=ax.transAxes,
                ha="left",
                va="center",
                weight="bold",
                size=12,
            )
        if i == 0:
            ax.set_title(["Втулка", "Середина расхода", "Периферия"][col], size=12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.956),
        ncols=2,
        frameon=False,
    )
    return fig
