"""Независимые проверки цикла, сечений и сплошного диска."""

import numpy as np
import pandas as pd
from scipy.integrate import quad

from .mechanics.disks import alloy, disk_passes
from .thermo.gas import cp_true
from .geometry.profiles import ukr_section_properties


def independent_checks(
    state,
    profiles,
    radials,
    blades,
    disk,
    bolt_moment_factor,
    bolt_shear_table,
    cascade_specs,
    loss_sections,
    stacking,
    strength_checks,
):
    # Сверка с нераскрытыми полиномами приложения 6, PDF 57. Интегрирование Гаусса — Кронрода.
    def cp_book(t, a):
        if t < 750:
            return 4187 * (
                (0.0174 / a + 0.2407)
                + (0.0093 / a + 0.0193) * (0.0025 * t - 0.875)
                + (0.002 - 0.001056 / (a - 0.2)) * (0.000025 * t * t - 0.0275 * t + 6.5625)
            )
        return 4187 * (
            (0.0267 / a + 0.26)
            + (0.0133 / a + 0.032) * (0.001176 * t - 0.88235)
            - (0.00374 + 0.0094 / (a * a + 10)) * (0.0000055556 * t * t - 0.013056 * t + 6.67)
        )

    def integrate_book(t0, t1, a=np.inf, power=0):
        return quad(lambda t: cp_book(t, a) / t**power, t0, t1, points=[750.0], epsabs=1e-9)[0]

    audit_rows = []

    def compare(label, value, target, unit, tol, source):
        residual = float(np.max(np.abs(np.asarray(value) - target)))
        audit_rows.append(
            dict(
                check=label,
                unit=unit,
                max_error=residual,
                tolerance=tol,
                passed=residual <= tol,
                source=source,
            )
        )

    def verify_cycle():
        cfg = state["cfg"]
        s1, s2 = state["stages"]
        a = s1["alpha"]
        src = "Цикл, прил. 6, PDF 57"
        for al in (a, np.inf):
            grid = np.array([250.0, 288.0, 749.999, 750.0, 801.0, 1250.0, 1500.0])
            compare(
                f"cp, α={al:.3f}",
                [cp_true(t, al) for t in grid],
                np.array([cp_book(t, al) for t in grid]),
                "Дж/(кг·К)",
                1e-8,
                src,
            )
        Tk = state["upstream"]["Tk"]
        compare(
            "Политропа ЦБК",
            integrate_book(cfg.Ta, Tk, power=1),
            cfg.R * np.log(cfg.pi_k) / cfg.eta_pc,
            "Дж/(кг·К)",
            1e-7,
            src,
        )
        fuel = (
            s1["G"] * integrate_book(cfg.Tref, cfg.Tg, a) - state["m_air_burn"] * integrate_book(cfg.Tref, Tk)
        ) / (cfg.Q_LHV * cfg.eta_burn)
        compare("Топливо по тепловому балансу", fuel, state["m_fuel"], "кг/с", 1e-10, "Цикл, PDF 19–23")
        work = 0.0
        for i, (s, rad) in enumerate(zip(state["stages"], radials), 1):
            inc, out = rad["inlet"], rad["outlet"]
            omega = np.pi * state["geometry"][0] / 30
            for key in ["ca", "cu"]:
                invariant = inc[key] * inc.r ** np.cos(np.deg2rad(s["a1"])) ** 2
                compare(
                    f"СА{i} закон {key}", invariant / invariant.iloc[0], 1.0, "1", 1e-12, "Ч. 1, §7.3, PDF 77"
                )
            for side, df, sign in [("вход", inc, 1), ("выход", out, -1)]:
                compare(
                    f"РК{i} {side}, треугольники",
                    df.w**2,
                    df.ca**2 + (sign * df.cu - omega * df.r) ** 2,
                    "м²/с²",
                    1e-8,
                    "Ч. 1, пп. 80–96",
                )
                compare(
                    f"РК{i} {side}, расход",
                    np.trapezoid(2 * np.pi * df.r * df.ca * df.p / (cfg.R * df["T"]), df.r),
                    s["G"],
                    "кг/с",
                    1e-9,
                    "Ч. 1, пп. 80–96",
                )
            compare(
                f"РК{i} крутящий момент по газовому кольцу",
                s["G"] * s["Lu"] / omega,
                strength_checks.iloc[i - 1]["Момент по полному кольцу, Н·м"],
                "Н·м",
                0.001,
                "УКР ДЗ 1, §2",
            )
            L = integrate_book(s["Tstar"], s["T0"], a)
            compare(f"Ступень {i}, работа", L, s["Lt"], "Дж/кг", 1e-5, "Ч. 1, пп. 124–126")
            work += L * s["G"]
        shaft = (work * cfg.eta_mech - state["G"] * integrate_book(cfg.Ta, Tk)) * cfg.eta_gear
        compare("Мощность за редуктором", shaft, cfg.target_W, "Вт", 1e-3, "Цикл, PDF 22, 41–42")
        jet = state["nozzle"]
        compare(
            "Сопло, скорость",
            np.sqrt(2 * integrate_book(jet["Te"], jet["T0"], a)),
            jet["c"],
            "м/с",
            1e-6,
            "Баланс энергии",
        )
        compare(
            "Срез, площадь",
            jet["G"] * cfg.R * jet["Te"] / jet["pe"] / jet["c"],
            jet["A"],
            "м²",
            1e-11,
            "Неразрывность",
        )
        torque = work / omega
        compare(
            "Момент всех болтов",
            bolt_shear_table.iloc[0]["F на болт, Н"] * disk.bolt_count * disk.bolt_radius_mm / 1000,
            torque * bolt_moment_factor,
            "Н·м",
            1e-5,
            "Равновесие фланца",
        )

    verify_cycle()

    def verify_profile(name, j, p):
        from scipy.optimize import minimize_scalar

        b = p["vinogradov_section"].blade
        key = f"{name}/{j}"
        source = "Виноградов, PDF 17–19, рис. 2.1–2.3"
        # По всему контуру, включая обе точки стыка с каждой кромкой.
        seq = [
            (b.leading_edge, 1),
            (b.suction.segments[0], 1),
            (b.trailing_edge, 1),
            (b.pressure.segments[1], -1),
            (b.pressure.segments[0], -1),
        ]
        unit = lambda u: u / np.linalg.norm(u)
        gaps, tangents = [], []
        for (a, sa), (c, sc) in zip(seq, seq[1:] + seq[:1]):
            t, u = int(sa > 0), int(sc < 0)
            gaps.append(np.linalg.norm(a.evaluate(t) - c.evaluate(u)))
            tangents.append(np.linalg.norm(sa * unit(a.evaluate(t, 1)) - sc * unit(c.evaluate(u, 1))))
        compare(key + " замыкание", gaps, 0.0, "м", 1e-10, source)
        compare(key + " касательные", tangents, 0.0, "1", 1e-8, source)
        compare(key + " шаг", p["pitch"] * p["Z"], 2 * np.pi * p["radius"], "м", 1e-12, "Ч. 1, с. 82–83")
        # Новая дискретизация без использования массива polygon.
        A = b.contour(1601)
        compare(key + " площадь", ukr_section_properties(A)["F"] / p["area"], 1.0, "1", 0.001, source)
        contact = b.trailing_edge.center + [0, p["pitch"]]
        distance = lambda t: np.linalg.norm(b.suction.segments[0].evaluate(t) - contact)
        ts = np.linspace(0, 1, 501)
        k = np.argmin([distance(t) for t in ts])
        f = minimize_scalar(
            distance,
            bounds=(ts[max(0, k - 1)], ts[min(500, k + 1)]),
            method="bounded",
            options={"xatol": 1e-14},
        )
        gap = f.fun - b.trailing_edge.radius
        compare(key + " горло", gap, p["throat_m"], "м", 1e-9, "Виноградов, табл. 3.1, пп. 43–47")
        angle = p["throat_height_m"] / p["height_out"] * np.rad2deg(np.arcsin(gap / p["pitch"]))
        compare(key + " угол горла", angle, p["throat_angle_deg"], "°", 1e-6, "Ч. 1, PDF 85")
        if name.startswith("РК"):
            compare(
                key + " ось центров",
                p["x_le_m"] + ukr_section_properties(A)["centroid"][0],
                stacking.query("row==@name").x_center_mm.iloc[0] * 0.001,
                "м",
                2e-6,
                "УКР ДЗ 1, §§1–3",
            )
        # Индивидуальные отклонения от ориентиров, без замены расчётных значений.
        rel = p["pitch"] / p["chord"]
        group = "СА" if name.startswith("СА") else "РК"
        mach = cascade_specs[name][j]["mach"]
        ref = loss_sections[(loss_sections["Венец"] == name) & (loss_sections["Сечение"] == j)].iloc[0]
        for metric, value, lo, hi, unit_label, ref_page in (
            (
                "t/b",
                rel,
                0.55 if j == 0 else 0.70,
                0.85,
                "1",
                "Ч. 1, с. 82–83, нижний ориентир корня отдельно",
            ),
            ("s2", p["te"] * 1000, 0.5, 1.6, "мм", "Ч. 1, с. 80"),
            (
                "s2/a",
                p["te_over_throat"],
                0,
                1.2 * p["book_te_over_throat"],
                "1",
                "Ч. 1, с. 80, допуск +20 % принят",
            ),
            (
                "cmax/b",
                p["relative_max_thickness"],
                (0.13 if group == "СА" else 0.11) - 0.015,
                (0.13 if group == "СА" else 0.11) + 0.015,
                "1",
                "Ч. 1, с. 82, допуск ±0,015 принят",
            ),
            ("δ горла", angle - p["beta_out_actual_flow"], -2, 2, "°", "Ч. 1, с. 84, допуск проектный"),
            ("местное расширение", p["max_reduced_expansion"], 1, 1.02, "1", "Ч. 1, с. 83, допуск проектный"),
            ("M на выходе", mach, 0, 1, "1", "Ч. 2, с. 10, граница дозвуковой модели"),
            ("Re", ref["Re"], 5e5, np.inf, "1", "Ч. 2, с. 6–7, применимость рис. 1"),
            ("t/b для формулы (7)", rel, 0.5, 1.0, "1", "Ч. 2, с. 9"),
        ):
            guide_rows.append(
                dict(
                    row=name,
                    section=j,
                    metric=metric,
                    value=value,
                    unit=unit_label,
                    low=lo,
                    high=hi,
                    deviation=value - np.clip(value, lo, hi),
                    in_range=lo <= value <= hi,
                    source=ref_page,
                )
            )

    guide_rows = []
    for (row, j), p in profiles.items():
        verify_profile(row, j, p)
    for i, b in blades.items():
        label = f"РК{i}"
        source = "Условие проекта по площади у втулки. Проверка по контуру и нагрузке"
        actual = np.array([ukr_section_properties(profiles[label, j]["polygon"])["F"] for j in range(5)])
        compare(label + " F втулки / F периферии", actual[0] / actual[-1], 2.0, "1", 5e-6, source)
        compare(label + " закон F(q)", actual / actual[0], 1 - np.arange(5) / 8, "1", 2e-6, source)
        d = b["data"].iloc[0]
        compare(
            label + " растяжение у втулки",
            d.sigma_tension_MPa,
            1e-6 * d.N_N / actual[0],
            "МПа",
            0.001,
            source,
        )
        compare(
            label + " центробежный изгиб после укладки", b["data"].My_spin_Nm, 0.0, "Н·м", 1e-8, "УКР ДЗ 1"
        )

    def verify_flat_disk():
        """Точное решение для сплошного изотермического диска постоянной толщины."""
        b = blades[1].copy()
        radius = b["R"] * 0.001
        nodes = np.linspace(0, radius, 353)
        grid = nodes, np.full_like(nodes, 0.015)
        for omega in (0.0, blades[1]["omega"]):
            b["omega"] = omega
            for temp in (293.15, 700.0, 1142.0):
                r, h, T, fields = disk_passes(disk, b, temp, temp, 352, grid=grid)
                v = alloy(temp)[1]
                B = b["rho"] * omega**2 / 8e6
                for p in (0.0, 50.0):
                    k = (p - fields[-1, 0, 0]) / fields[-1, 0, 1]
                    sr, st = (fields[:, :, 0] + k * fields[:, :, 1]).T
                    exact_r = p + B * (3 + v) * (radius**2 - r**2)
                    exact_t = p + B * ((3 + v) * radius**2 - (1 + 3 * v) * r**2)
                    compare(
                        f"Сплошной диск ω={omega:.1f} рад/с, T={temp:g} К, p={p:g} МПа",
                        np.array([sr, st]),
                        np.array([exact_r, exact_t]),
                        "МПа",
                        1e-8,
                        "Аналитическое решение для постоянной толщины, плоское напряжённое состояние",
                    )

    verify_flat_disk()

    guide_table = pd.DataFrame(guide_rows)
    audit_table = pd.DataFrame(audit_rows)
    return guide_table, audit_table
