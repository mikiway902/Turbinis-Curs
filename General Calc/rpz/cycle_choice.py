"""Вариантный расчёт цикла ТВД и отдельная проверка геометрии H16-49."""

from dataclasses import replace

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from modules.h16 import channel, reference, sections
from modules.h16_selection import operating_point
from modules.requirements import project_checks
from modules.thermo.gas import upstream

from .data import check
from .equations import fmt as f
from .figures import BLUE, RED, picture

AIR, FUEL = "air_kg_s", "ce_kg_kWh"
TITLE = "Выбор степени повышения давления в компрессоре"
CHART_INTRO = "Обе зависимости приведены на рисунке @. Расход воздуха отсчитываем по левой шкале, удельный расход топлива — по правой."


def cycle_rows(d):
    """Цикл при заданных параметрах расширения [1, с. 25, 43, 45–46]."""
    state = d.state
    cfg = state["cfg"]
    p_out = d.s[-1]["pstar"]
    cp, eta = state["cp"], state["eta"]
    rows = []
    for step in range(60, 481):
        c = replace(cfg, pi_k=step / 20)
        ratio = c.pa * c.sigma_in * c.pi_k * c.sigma_burn / p_out
        row = dict(pi_k=c.pi_k, pi_t_total=ratio)
        rows.append(row)
        if ratio <= 1:
            row["status"] = "Нет расширения в турбине"
            continue
        up = upstream(c)
        lt = cp * c.Tg * (1 - ratio ** (-c.R / cp)) * eta
        gas = c.air_burn * (1 + up["f"])
        nud = (gas * lt * c.eta_mech - up["Lk"]) * c.eta_gear / 1000
        row.update(
            specific_power_kJ_kg=nud,
            f=up["f"],
            Lk_kJ_kg=up["Lk"] / 1000,
            Lt_kJ_kg=lt / 1000,
        )
        if nud <= 0:
            row["status"] = "Неположительная удельная мощность"
            continue
        air = c.target_W / 1000 / nud
        ce = 3600 * up["f"] * c.air_burn / nud
        power = (air * gas * lt * c.eta_mech - air * up["Lk"]) * c.eta_gear / 1000
        check("мощность", power, c.target_W / 1000)
        check("часовой расход топлива", ce * power, air * c.air_burn * up["f"] * 3600)
        row.update(
            status="цикл",
            air_kg_s=air,
            ce_kg_kWh=ce,
            G_kg_s=gas * air,
            fuel_kg_h=ce * power,
            power_kW=power,
        )
    df = pd.DataFrame(rows).set_index("pi_k")
    if df[[AIR, FUEL]].isna().any().any():
        raise ValueError("Проверьте границы положительной мощности")
    pick = df.loc[cfg.pi_k]
    for k in (AIR, "G_kg_s", "fuel_kg_h", "power_kW", "Lt_kJ_kg", "f"):
        check(k, pick[k], d.m[k])
    check("Cе", pick[FUEL], d.m["fuel_kg_h"] / d.m["power_kW"])
    return df.join(stage_rows(cfg))


def stage_rows(cfg):
    """Контроль исходной сетки одного ЦБК. Не сшивать её с кривыми цикла."""
    ref = reference()
    rows = []
    for step in range(60, 151):
        c = replace(cfg, pi_k=step / 20)
        row = {"pi_k": c.pi_k}
        rows.append(row)
        try:
            s = operating_point(cfg=c)
        except ValueError as exc:
            if (
                c.pi_k > 3.5
                or str(exc) != "Не сошлись мощность, закрутка или теплоёмкость"
            ):
                raise
            row["status"] = str(exc)
            continue
        rad = [sections(v) for v in s["stages"]]
        checks = project_checks(s, channel(s, ref), rad)
        if not checks.passed.all():
            raise ValueError(
                f"πк = {c.pi_k}, не выполнены условия: {checks[~checks.passed]}"
            )
        up = s["up"]
        gas = c.air_burn * (1 + up["f"])
        nud = (gas * s["Lt"] * c.eta_mech - up["Lk"]) * c.eta_gear / 1000
        air = c.target_W / 1000 / nud
        ce = 3600 * up["f"] * c.air_burn / nud
        check("расход воздуха", air, s["air"])
        check("расход газа", gas * air, s["G"])
        check(
            "часовой расход топлива",
            ce * c.target_W / 1000,
            air * c.air_burn * up["f"] * 3600,
        )
        rho1, rho2 = [v["inlet"].rho.iloc[0] for v in rad]
        row.update(
            status="сошлось",
            specific_power_kJ_kg=nud,
            f=up["f"],
            air_kg_s=air,
            ce_kg_kWh=ce,
            G_kg_s=s["G"],
            fuel_kg_h=ce * c.target_W / 1000,
            power_kW=s["power"] / 1000,
            Lk_kJ_kg=up["Lk"] / 1000,
            Lt_kJ_kg=s["Lt"] / 1000,
            rho1_root=rho1,
            rho2_root=rho2,
            M1_root=rad[0]["inlet"].M.iloc[0],
            max_mass_residual_pct=max(abs(x["residual"]) for x in rad) * 100,
        )
    df = pd.DataFrame(rows).set_index("pi_k")
    ok = df.dropna(subset=[AIR, FUEL])
    if (
        len(ok) != 80
        or ok.index[0] != 3.55
        or not all(ok[k].is_monotonic_decreasing for k in (AIR, FUEL))
    ):
        raise ValueError("Изменились область сходимости или характер кривых цикла")
    usable = ok[(ok.rho1_root >= 0) & (ok.rho2_root >= 0)]
    for k in (AIR, FUEL):
        check("выбор πк", usable[k].idxmin(), cfg.pi_k)
    return df[
        [
            AIR,
            FUEL,
            "status",
            "rho1_root",
            "rho2_root",
            "M1_root",
            "max_mass_residual_pct",
        ]
    ].rename(
        columns={
            AIR: "stage_air_kg_s",
            FUEL: "stage_ce_kg_kWh",
            "status": "stage_status",
        }
    )


def plot(rows):
    fig = Figure(figsize=(7.35, 4.35))
    fig.subplots_adjust(left=0.113, right=0.887, bottom=0.15, top=0.886)
    left = fig.subplots()
    right = left.twinx()
    left.set_xlim(3, 24)
    left.set_xticks([3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 24])
    left.set_xticks(range(3, 25), minor=True)
    left.set_xlabel("Степень повышения давления πк", fontsize=11)
    left.set_axisbelow(True)
    left.grid(axis="x", color="#dce2e7", lw=0.6)
    left.axvline(5, color="#596771", lw=1, ls=":")
    left.grid(axis="y", color="#dce2e7", lw=0.6)
    handles = []
    for ax, key, low, color, marker, unit, name in [
        (left, AIR, 0.4, BLUE, "o", "Gв, кг/с", "Расход воздуха"),
        (right, FUEL, 0.25, RED, "D", "Cе, кг/(кВт·ч)", "Удельный расход топлива"),
    ]:
        ticks = low + np.arange(10) * 0.05
        ax.set_ylim(low, low + 0.45)
        ax.set_yticks(ticks, [f(v, 2) for v in ticks])
        ax.tick_params(axis="y", colors=color, labelsize=9.6)
        ax.set_ylabel(unit, fontsize=11, color=color)
        ax.spines["top"].set_visible(False)
        (line,) = ax.plot(
            rows.index,
            rows[key],
            color=color,
            lw=2,
            ls="-" if key == AIR else (0, (4, 2)),
            label=name,
        )
        handles.append(line)
        for k in [5, rows[key].idxmin()]:
            value = rows.loc[k, key]
            y = value
            ax.scatter(
                k,
                y,
                color=color,
                marker=marker,
                s=52 if k == 5 else 30,
                edgecolors="white",
                zorder=5,
            )
            if k == 5:
                label = f(value, 5)
                offset = (10, 21) if key == AIR else (-3, -49)
            else:
                label = "min " + ("Gв" if key == AIR else "Cе") + " при πк = " + f(k, 1)
                offset = (6, 28) if key == AIR else (36, 24)
            ax.annotate(
                label,
                xy=(k, y),
                xytext=offset,
                textcoords="offset points",
                ha="left" if key == AIR else "center",
                fontsize=9.4,
                color=color,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.85),
            )
    left.text(5.35, 0.82, "πк = 5", fontsize=10, color="#36404a")
    fig.legend(
        handles=handles, ncols=2, loc="upper center", frameon=False, fontsize=10.4
    )
    return picture(fig)


def add(r, d, title="1.7 " + TITLE):
    df = cycle_rows(d)
    r.cycle_data = df
    rows = df.dropna(subset=[AIR])
    x = rows.loc[4.5]
    r.title(title, 2)
    k_air = rows[AIR].idxmin()
    k_fuel = rows[FUEL].idxmin()
    r.p(
        "Изменяем πк от 3 до 24 с шагом 0,05 при мощности 110 кВт после редуктора и температуре газа 1250 К. Для каждого варианта определяем работу компрессора и расход топлива в камере сгорания [1, с. 25, 43, 45–46]."
    )
    r.p(
        "Во всём диапазоне сохраняем параметры расширения, полученные для варианта πк = 5 [6]. Полный КПД равен "
        + f(d.state["eta"], 6)
        + ", средняя теплоёмкость газа — "
        + f(d.state["cp"], 2)
        + " Дж/(кг·К), полное давление за РК2 — "
        + f(d.s[-1]["pstar"] / 1000, 3)
        + " кПа. Работу турбины определяем по полному теплоперепаду [1, с. 25]."
    )
    r.eq(
        "Для πк = 4,5 удельный расход топлива составляет [1, с. 43]",
        "C_е",
        "3600*f*(1-g)/N_уд",
        dict(
            f=(x["f"], 8, "масса топлива на 1 кг воздуха в камере, кг/кг"),
            g=(d.state["cfg"].g_leak, 4, "доля утечки воздуха"),
            N_уд=(x["specific_power_kJ_kg"], 5, "удельная мощность, кВт/(кг/с)"),
        ),
        x[FUEL],
        6,
        "кг/(кВт·ч)",
        True,
    )
    r.table(
        "В таблице @ приведены результаты для восьми вариантов.",
        "Влияние степени повышения давления на параметры ТВД",
        ["πк", "Nуд, кДж/кг", "Gв, кг/с", "Cе, кг/(кВт·ч)", "Lт, кДж/кг"],
        [19, 36, 33, 45, 32],
        [
            [
                f(k, 2),
                f(a["specific_power_kJ_kg"], 3),
                f(a[AIR], 5),
                f(a[FUEL], 6),
                f(a["Lt_kJ_kg"], 3),
            ]
            for k, a in rows.loc[[3, 4, 4.5, 5, k_air, 12, k_fuel, 24]].iterrows()
        ],
        size=11,
        left=(),
    )
    r.new()
    r.cycle_plot = plot(rows)
    r.fig(
        CHART_INTRO,
        "Расход воздуха и удельный расход топлива при разных πк",
        r.cycle_plot,
    )
    r.p(
        "Минимальный расход воздуха "
        + f(rows.loc[k_air, AIR], 5)
        + " кг/с получен при πк = "
        + f(k_air, 1)
        + ", минимальный удельный расход топлива "
        + f(rows.loc[k_fuel, FUEL], 6)
        + " кг/(кВт·ч) — при πк = "
        + f(k_fuel, 1)
        + "."
    )
    r.p(
        "Для принятой геометрии при 49 000 об/мин отдельно проверяем ступени в диапазоне πк от 3 до 7,5 [2, с. 72, 76]. До 3,50 включительно расчёт не сошёлся. При πк = 5 реактивность у корня РК1 равна "
        + f(rows.loc[5, "rho1_root"], 5)
        + ", при πк = 5,05 она уже отрицательна ("
        + f(rows.loc[5.05, "rho1_root"], 5)
        + ")."
    )
    r.p(
        "Выбираем πк = 5 — наибольшее значение на этой сетке с неотрицательной реактивностью у корня обоих РК. Получаем расход воздуха "
        + f(rows.loc[5, AIR], 5)
        + " кг/с и удельный расход топлива "
        + f(rows.loc[5, FUEL], 6)
        + " кг/(кВт·ч)."
    )
