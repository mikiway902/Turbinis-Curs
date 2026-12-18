"""Read a single H16-49 release, cross-check it against the calculation and drawings."""

import csv
from itertools import pairwise
from math import atan2, cos, degrees, isclose, pi, radians

from modules.h16_selection import operating_point

from .config import EXPORT, ROOT


def read(name, folder=EXPORT / "CSV"):
    def value(x):
        if not x:
            return None
        try:
            return float(x)
        except ValueError:
            return x

    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(file)]


def check(label, actual, expected, tol=1e-8):
    if not isclose(actual, expected, rel_tol=1e-9, abs_tol=tol):
        raise ValueError(f"{label}: {actual} ≠ {expected}")


class Data:
    def __init__(self):
        for name in [
            "stage_calculation",
            "gas_stations",
            "balances",
            "channel",
            "radial_sections",
            "radial_inlet_distribution",
            "sections",
            "profiles",
            "blade_count_check",
            "strength",
            "ukr_sections",
            "ukr_disks",
            "ukr_bolts",
            "rotor_strength_checks",
            "rotor_section_properties",
            "resource_lm",
            "rotor_control_point_stresses",
            "rotor_taper",
            "project_checks",
            "independent_checks",
            "ukr_disk_fields",
            "profile_inputs",
            "sections_cad",
        ]:
            setattr(self, name, read(name))
        (self.m,) = read("nominal_summary")
        (mode,) = read("mode")
        if (EXPORT / "TXT" / "geometry_id.txt").read_text(
            encoding="utf-8-sig"
        ).strip() != mode["geometry_id"]:
            raise ValueError("Разные идентификаторы геометрии")
        m = self.m
        if mode["case"] != "H16-49" or any(m[k] != v for k, v in mode.items()):
            raise ValueError("Разные варианты в mode и nominal_summary")
        self.s = self.stage_calculation
        # Resolve the assignment independently of the export we are checking.
        self.state = operating_point()
        for key, value in (
            ("rpm", self.state["n"]),
            ("D_mm", 1000 * self.state["d"]),
            ("q", self.state["q"]),
            ("gap_mm", 1000 * self.state["cfg"].delta_min),
        ):
            check(key, m[key], value)
        for src, row in zip(self.state["stages"], self.s, strict=True):
            for key, x in src.items():
                check(key, row[key], x)
        for k, x in self.state["up"].items():
            check(k, m[k], x, 1e-5)
        for key in ("G", "air", "Lt", "Htt", "eta", "ets", "power"):
            column, factor = {
                "G": ("G_kg_s", 1),
                "air": ("air_kg_s", 1),
                "Lt": ("Lt_kJ_kg", 0.001),
                "Htt": ("Htt_kJ_kg", 0.001),
                "eta": ("eta_tt_pct", 100),
                "ets": ("eta_ts_pct", 100),
                "power": ("power_kW", 0.001),
            }[key]
            check(key, m[column], self.state[key] * factor)
        self.errors = []
        for row in self.project_checks + self.balances + self.independent_checks:
            if row["passed"] != "True":
                self.errors.append(str(row))
        self.heights = []
        self.angle_errors = []
        for i, s in enumerate(self.s, 1):
            ca, rk = self.channel[2 * i - 2 : 2 * i]
            check("Стык СА/РК", ca["l_out"], rk["l_in"])
            for row, delta in [(ca, 0), (rk, s["delta"])]:
                self.heights.append(
                    [1000 * (row[k] - delta) for k in ("l_in", "l_out")]
                )
            for key, side, v in zip(("l_c", "l_l"), ("in", "out"), self.heights[-1]):
                check(key, v, 1000 * (s[key] - s["delta"]))
                check(side, v, m[f"rk{i}_{side}"])
                if v < 16:
                    self.errors.append(f"РК{i} {side}: не хватает {16 - v:.10g} мм")
            grid = [r for r in self.radial_inlet_distribution if r["Ступень"] == i]
            if len(grid) < 2 or any(x["r"] >= y["r"] for x, y in pairwise(grid)):
                raise ValueError("Нарушена радиальная сетка")
            err = max(abs(degrees(atan2(r["ca"], r["cu"])) - s["a1"]) for r in grid)
            self.angle_errors.append(err)
            if err > 1e-8:
                self.errors.append(f"СА{i}: отклонение угла {err}°")
            for r in grid:
                for k in ("ca", "cu"):
                    check(
                        k,
                        r[k],
                        grid[0][k]
                        * (grid[0]["r"] / r["r"]) ** cos(radians(s["a1"])) ** 2,
                    )
        for i, (hin, hout) in enumerate(self.heights):
            if hout <= hin:
                self.errors.append(
                    f"{self.channel[i]['name']}: прирост {hout - hin} мм"
                )
            if i >= 2 and hin <= self.heights[i - 2][1]:
                self.errors.append(
                    f"{self.channel[i]['name']}: между ступенями {hin - self.heights[i - 2][1]} мм"
                )
        orig = read("Параметры профилей", ROOT / "Виноградов")
        if len(self.sections) != 20 or len(self.radial_sections) != 10:
            raise ValueError("Неполная выгрузка сечений")
        control = read("Контроль H16-49", ROOT / "Виноградов")
        for ref, actual in zip(control, self.sections_cad, strict=True):
            for key, expected in ref.items():
                if isinstance(expected, float):
                    check(key, actual[key], expected)
                elif actual[key] != expected:
                    raise ValueError(key)
        for s, p, c, inp, source in zip(
            self.sections,
            self.profiles,
            self.sections_cad,
            self.profile_inputs,
            orig,
            strict=True,
        ):
            for k, v in source.items():
                if isinstance(v, float):
                    check(k, v, inp[k])
                elif v != (m["case"] if k == "Вариант" else inp[k]):
                    raise ValueError(k)
            if any(
                (r["Венец"], r["Сечение"]) != (s["row"], s["section"])
                for r in [p, c, inp]
            ):
                raise ValueError("Нарушен порядок профилей")
            for key, field in [
                ("area_mm2", "F, мм²"),
                ("pitch_mm", "Шаг, мм"),
                ("chord_mm", "Хорда CDW, мм"),
            ]:
                check(field, s[key], c[field])
            check("шаг", s["pitch_mm"], 2 * pi * c["R на выходе, мм"] / s["z"])
        for i, d in enumerate(self.ukr_disks, 1):
            rotor = [s for s in self.sections if s["row"] == f"РК{i}"]
            check("Z", d["Z"], rotor[0]["z"])
            check("усилие", d["N_blade_N"], self.ukr_sections[3 * (i - 1)]["N, Н"])
            check("площади", rotor[0]["area_mm2"] / rotor[-1]["area_mm2"], 2)
            for k in ("le_mm", "te_mm", "area_mm2"):
                for x, y in pairwise(rotor):
                    if x[k] <= y[k]:
                        self.errors.append(
                            f"РК{i}, {k}, сечение {y['section']}: прирост {y[k] - x[k]}"
                        )
        # This edition discusses three known margins and a specific shortfall.
        # Avoid applying its conclusions to a different thermal scenario.
        for row in self.strength:
            p = row["T_K"] * 23 / 1000
            check("Ларсон — Миллер", row["P_1000"], p)
            check(
                "Требуемая прочность",
                row["required_MPa"],
                row["target"] * row["stress_MPa"],
            )
            valid = self.resource_lm[0]["P_1000"] <= p <= self.resource_lm[-1]["P_1000"]
            if valid != (row["K_LM"] is not None):
                raise ValueError("Граница табличной модели")
            if valid:
                check("Запас", row["K_LM"], row["allow_LM_MPa"] / row["stress_MPa"])
        if (
            [i for i, x in enumerate(self.strength) if x["K_LM"] is not None]
            != [0, 1, 2]
            or self.strength[2]["K_LM"] >= self.strength[2]["target"]
            or any(x["τ при Ø6 мм, МПа"] >= x["tau_allow_MPa"] for x in self.ukr_bolts)
        ):
            raise ValueError("Изменились условия H16-49. Пересмотрите выводы записки.")
        if self.errors:
            raise ValueError(
                "Нарушены условия текущего выпуска. " + " / ".join(self.errors)
            )
