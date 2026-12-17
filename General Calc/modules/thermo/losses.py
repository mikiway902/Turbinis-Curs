"""Прежняя оценка потерь и ведомость размеров. В H16 эти поправки исключены."""

import math

import numpy as np
import pandas as pd

from .gas import Bad
from ..geometry.profiles import cascade_inputs

LOSS_MODEL = {
    "source": "РПЗ, п.4.5–4.6; Михальцев–Моляков, ч.2, 2008, с.8–14, формулы (8),(13)",
    "friction": "Полностью турбулентная гладкая пластина: Cf=0.074/Re^0.2; ζтр=Cf·Lсмоч/a. Приближённое замыкание по реальному контуру, не экстраполяция рис.1",
    "viscosity": "Приближение Сазерленда для воздуха: μ273=1.716e-5 Па·с, S=110.4 K; отдельное приближение для продуктов сгорания",
    "edge_factor": 0.2,
}


def cascade_loss_review(result, radials, channel, profiles, *, manual_cascade=False):
    """Потери трения + кромочные + концевые. Зазор/диск уже учтены ядром и не прибавляются повторно."""
    inputs = cascade_inputs(result, radials, channel)
    rows = []
    mean_rows = []
    for name, parts in inputs.items():
        local = []
        for spec in parts:
            j = spec["section"]
            pr = profiles[(name, j)]
            T = spec["T"]
            viscosity = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
            Re = pr["Re_times_mu"] / viscosity
            if Re < 5e4:
                raise Bad(f"{name}/{j}: Re={Re:g} вне принятого турбулентного приближения")
            wetted = sum(
                float(np.linalg.norm(np.diff(pr[side], axis=0), axis=1).sum())
                for side in ("suction", "pressure")
            )
            throat = pr["throat_m"]
            if throat <= 0 or pr["intersections"] or pr["self_intersection"]:
                raise Bad(f"{name}/{j}: потери нельзя вычислять по перекрытому каналу")
            if manual_cascade:
                # Только для сопоставления с In[34] ручного расчёта СТ.
                # Геометрию проверяем по контуру выше, в модели потерь используем эскизные оценки.
                wetted = 2 * pr["chord"]
                throat = pr["pitch"] * math.sin(math.radians(pr["beta_out_flow"]))
                if throat <= 0:
                    raise Bad(f"{name}/{j}: кинематическое горло должно быть положительным")
            Cf = 0.074 / Re**0.2
            friction = Cf * wetted / throat
            # Часть 2, с. 9 (8) для СА и с. 14 для РК.
            a_eff = (
                throat if name.startswith("СА") else pr["pitch"] * math.sin(math.radians(pr["beta_out_flow"]))
            )
            edge = LOSS_MODEL["edge_factor"] * pr["te"] / a_eff
            profile = friction + edge
            end = 2 * profile * pr["pitch"] * math.sin(math.radians(pr["beta_out_flow"])) / pr["height_out"]
            total = profile + end
            if not 0 < total < 1:
                raise Bad(
                    f"{name}/{j}: суммарные потери ζ={total:g} не дают действительного коэффициента скорости"
                )
            record = {
                "Венец": name,
                "Сечение": j,
                "Доля расхода": pr["mass_fraction"],
                "r, мм": pr["radius"] * 1000,
                "Re": Re,
                "μ, Па·с": viscosity,
                "Cf": Cf,
                "Смоченная длина, мм": wetted * 1000,
                "База кромки, мм": 1000 * a_eff,
                "ζ трения": friction,
                "ζ кромочные": edge,
                "ζ профильные": profile,
                "ζ концевые": end,
                "ζ сумма": total,
                "Коэффициент локальный": math.sqrt(1 - total),
                "V²": spec["velocity"] ** 2,
            }
            rows.append(record)
            local.append(record)
        f = np.array([v["Доля расхода"] for v in local])
        weight = np.array([v["V²"] for v in local])
        average = lambda key: float(
            np.trapezoid(np.array([v[key] for v in local]) * weight, f) / np.trapezoid(weight, f)
        )
        zeta = average("ζ сумма")
        index = int(name[-1]) - 1
        prescribed = result["cfg"].phi[index] if name.startswith("СА") else result["cfg"].psi[index]
        mean_rows.append(
            {
                "Венец": name,
                "ζ трения": average("ζ трения"),
                "ζ кромочные": average("ζ кромочные"),
                "ζ концевые": average("ζ концевые"),
                "ζ сумма": zeta,
                "Коэффициент в ступени": prescribed,
                "Коэффициент по потерям": math.sqrt(1 - zeta),
                "Невязка коэффициента": math.sqrt(1 - zeta) - prescribed,
            }
        )
    return pd.DataFrame(rows).drop(columns="V²"), pd.DataFrame(mean_rows)


def drawing_schedule(channel, profiles=None):
    """Единственная осевая ведомость: ширина профиля отдельно от межвенцового зазора."""
    rows = []
    for _, blade in channel["blade_rows"].iterrows():
        pr = None if profiles is None else profiles.get((blade["name"], 2))
        rows.append(
            {
                "Венец": blade["name"],
                "x входа, мм": blade.x_le * 1000,
                "x выхода, мм": blade.x_te * 1000,
                "b_ax, мм": blade.bax * 1000,
                "зазор после, мм": None if pd.isna(blade.gap_after) else blade.gap_after * 1000,
                "хорда среднего сечения, мм": None if pr is None else pr["chord"] * 1000,
                "Z": None if pr is None else pr["Z"],
            }
        )
    schedule = pd.DataFrame(rows).set_index("Венец")
    if profiles and all("x_le_m" in p and "x_te_m" in p for p in profiles.values()):
        leading = pd.Series(
            {
                name: min(p["x_le_m"] for (row, _), p in profiles.items() if row == name)
                for name in schedule.index
            }
        )
        trailing = pd.Series(
            {
                name: max(p["x_te_m"] for (row, _), p in profiles.items() if row == name)
                for name in schedule.index
            }
        )
        schedule["Мин. осевой зазор по профилям, мм"] = 1000 * (leading.shift(-1) - trailing)
    return schedule
