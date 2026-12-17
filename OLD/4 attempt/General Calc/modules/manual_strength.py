"""Независимая сверка формулы (63) по данным turbine_manual_calculator_pi_k=5.

Запуск из General Calc: python -m modules.manual_strength
Вложение не исполняется. Источники чисел и ограничения в docs/project/MANUAL_STRENGTH.md.
"""

import csv
import math
from pathlib import Path

CSV = Path(__file__).resolve().parents[1] / "export" / "CSV"


def screen(rpm, hub_m, tip_m, kn=6.8e-6, limit_mpa=300.0):
    """Проверка по площади кольца на выходе РК. Частота в об/мин."""
    if not all(math.isfinite(x) and x > 0 for x in (rpm, hub_m, tip_m, kn, limit_mpa)) or tip_m <= hub_m:
        raise ValueError("Нужны положительные параметры и возрастающие радиусы")
    area = math.pi * (tip_m**2 - hub_m**2)
    height = tip_m - hub_m
    diameter = tip_m + hub_m
    u = math.pi * diameter * rpm / 60
    sigma = kn * rpm**2 * area
    n_limit = math.sqrt(limit_mpa / (kn * area))
    return dict(
        rpm=rpm,
        hub_mm=1000 * hub_m,
        tip_mm=1000 * tip_m,
        area_m2=area,
        sigma_MPa=sigma,
        sigma_78_MPa=78 * height / diameter * (u / 100) ** 2,
        limit_MPa=limit_mpa,
        n_limit_rpm=n_limit,
        n_ratio=n_limit / rpm,
        stress_ratio=limit_mpa / sigma,
        below_limit=sigma < limit_mpa,
    )


def section_estimate(rpm, radius_mm, areas_mm2, density):
    """Интеграл rF(r) при кусочно-линейной площади. Возвращает Н и МПа у корня."""
    if (
        len(radius_mm) != len(areas_mm2)
        or len(radius_mm) < 2
        or not all(math.isfinite(x) and x > 0 for x in (*radius_mm, *areas_mm2, density, rpm))
    ):
        raise ValueError("Нужны радиусы и площади минимум двух сечений")
    integral = 0.0
    for i, a in enumerate(radius_mm[:-1]):
        b = radius_mm[i + 1]
        if b <= a:
            raise ValueError("Нарушен порядок сечений")
        fa, fb = areas_mm2[i : i + 2]
        integral += (b - a) * (a * fa + (a + b) * (fa + fb) + b * fb) / 6
    force_n = density * (math.pi * rpm / 30) ** 2 * integral * 1e-12
    return force_n, force_n / areas_mm2[0]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def comparisons():
    # In[20] с полной точностью повторного запуска, In[31] с точностью вывода.
    hub = 0.10358439001094019 / 2
    for name, rpm, height in (
        ("ТК", 76884.30253073208, 0.0184881233641922),
        ("СТ", 65000.0, 0.021180100361389884),
    ):
        yield dict(case="In[20]", rotor=name, **screen(rpm, hub, hub + height))
    yield dict(case="In[31] + In[34]", rotor="СТ", **screen(53272, 0.0517922, 0.0729723))
    # Отдельная чувствительность на старых сечениях. Горло корня отличается от In[35].
    for rpm in (53272, 65000):
        force, tension = section_estimate(
            rpm, (51.7922, 62.3822, 72.9723), (20.3202, 16.1067, 13.2618), 8400.0
        )
        yield dict(
            case="In[31], условно 8400 кг/м³",
            rotor="СТ",
            **screen(rpm, 0.0517922, 0.0729723),
            F_root_N=force,
            tension_MPa=tension,
        )
    variants = [("Основной", CSV), ("NEW + General Calc", CSV / "NEW")]
    for case in ("ETA", "PITCH"):
        if (CSV / case / "blisk_blades.csv").exists():
            variants.append((case, CSV / case))
    for name, path in variants:
        rpm = float(
            next(x["Значение"] for x in read_csv(path / "nominal_summary.csv") if x["Параметр"] == "n")
        )
        blades = read_csv(path / "blisk_blades.csv")
        for station in read_csv(path / "meridional_nodes.csv"):
            if not station["station"].startswith("Кромка РК"):
                continue
            rotor = station["station"].split()[-1]
            root = next(r for r in blades if r["rotor"] == rotor[2:] and r["section"] == "0")
            data = screen(rpm, float(station["rhub"]), float(station["rtip"]))
            if not math.isclose(data["area_m2"], float(station["A"]), rel_tol=1e-9):
                raise ValueError("Расхождение площади выходного кольца")
            yield dict(
                case=name,
                rotor=rotor,
                **data,
                F_root_N=float(root["N_N"]),
                tension_MPa=float(root["sigma_tension_MPa"]),
                max_normal_MPa=float(root["sigma_normal_max_MPa"]),
            )


def main():
    rows = list(comparisons())
    out = CSV / "NEW" / "manual_strength.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            row["case"],
            row["rotor"],
            *(
                round(row.get(k, 0), 5) if k in row else "—"
                for k in (
                    "rpm",
                    "sigma_MPa",
                    "n_limit_rpm",
                    "n_ratio",
                    "stress_ratio",
                    "F_root_N",
                    "tension_MPa",
                    "max_normal_MPa",
                )
            ),
        )


if __name__ == "__main__":
    main()
