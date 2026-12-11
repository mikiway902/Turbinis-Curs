"""Recalculate the design point from SPEC.md and generate the CAD package.

Run with Python, NumPy, SciPy, pandas, matplotlib, ezdxf and IPython.
Pass a fresh output directory to avoid mixing data from different runs.
"""

import argparse
import csv
import io
import json
import math
import os
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "General Calc"
NOTEBOOK = PROJECT / "TVD_1CBK_2st_10000h-General-changes-wide2.ipynb"
SPEC = PROJECT / "SPEC.md"
RPM = 30700.0
DIAMETER = 0.21628855281243597
ANGLES = ((11.0, 11.5, 12.0), tuple(range(20, 26)))
PRESSURE_SPLIT = 0.55
AXIAL_RATIOS = (1.08, 1.22)
ASPECTS = np.array([1.25, 1.65, 2.0, 1.75])
COUNTS = dict(zip(("СА1", "РК1", "СА2", "РК2"), (28, 61, 47, 59), strict=True))
GAP1, GAP2 = 0.007041589719175567, 0.006469989634423912
STATIONS = (
    "Вход СА1", "Выход СА1", "Вход РК1", "Кромка РК1", "После потерь РК1, 2+",
    "Вход СА2", "Выход СА2", "Вход РК2", "Кромка РК2", "После потерь РК2, 2+", "Срез сопла",
)


class Gas:
    """Analytic integrals of the two heat-capacity polynomials in the specification."""

    def __init__(self, alpha, reference=288.0, constant=287.4):
        self.reference = reference
        self.constant = constant
        inverse = 1 / alpha
        A, B = 0.0174 * inverse + 0.2407, 0.0093 * inverse + 0.0193
        D = 0.002 - 0.001056 / (alpha - 0.2)
        self.low = 4187 * np.array([A - 0.875 * B + 6.5625 * D,
                                    0.0025 * B - 0.0275 * D, 0.000025 * D])
        A, B = 0.0267 * inverse + 0.26, 0.0133 * inverse + 0.032
        D = 0.00374 + 0.0094 / (alpha**2 + 10)
        self.high = 4187 * np.array([A - 0.88235 * B - 6.67 * D,
                                     0.001176 * B + 0.013056 * D, -0.0000055556 * D])

    def integral(self, first, last, entropy=False):
        if first > last:
            return -self.integral(last, first, entropy)
        split = min(max(750.0, first), last)

        def segment(lower, upper, coeff):
            logarithm = math.log(upper / lower)
            d1, d2, d3 = upper - lower, upper**2 - lower**2, upper**3 - lower**3
            basis = (logarithm, d1, d2 / 2) if entropy else (d1, d2 / 2, d3 / 3)
            return float(coeff @ basis)

        return segment(first, split, self.low) + segment(split, last, self.high)

    def h(self, temperature):
        return self.integral(self.reference, temperature)

    def from_h(self, enthalpy):
        return brentq(lambda t: self.h(t) - enthalpy, 180, 2100, xtol=1e-11)

    def pressure(self, initial_t, final_t, initial_p):
        exponent = self.integral(initial_t, final_t, entropy=True) / self.constant
        return initial_p * math.exp(exponent)

    def isentrope(self, initial_t, initial_p, final_p):
        entropy_change = self.constant * math.log(final_p / initial_p)
        return brentq(lambda t: self.integral(initial_t, t, entropy=True) - entropy_change,
                      180, 2100, xtol=1e-11)

    def sound(self, temperature):
        coeff = self.low if temperature < 750 else self.high
        cp = coeff @ (1, temperature, temperature**2)
        return math.sqrt(cp / (cp - self.constant) * self.constant * temperature)


def annulus(area):
    if not 0 < area < math.pi * DIAMETER**2 / 4:
        raise ValueError(f"Кольцевая площадь {area:.9g} м² вне корпуса")
    height = 2 * area / (math.pi * (DIAMETER + math.sqrt(DIAMETER**2 - 4 * area / math.pi)))
    return dict(A=area, l=height, Dm=DIAMETER - height,
                Dhub=DIAMETER - 2 * height, Dtip=DIAMETER)


class Cycle:
    """Solve continuity by elimination, then close power with an air-flow root."""

    def __init__(self, cfg):
        self.cfg = cfg
        air = Gas(math.inf, cfg.Tref, cfg.R)
        target_entropy = cfg.R * math.log(cfg.pi_k) / cfg.eta_pc
        Tk = brentq(lambda t: air.integral(cfg.Ta, t, entropy=True) - target_entropy, cfg.Ta, 1000)
        Lk = air.integral(cfg.Ta, Tk)

        def burner(fuel_ratio):
            gas = Gas(1 / (fuel_ratio * cfg.l0), cfg.Tref, cfg.R)
            return (1 + fuel_ratio) * gas.h(cfg.Tg) - air.h(Tk) - fuel_ratio * cfg.eta_burn * cfg.Q_LHV

        fuel_ratio = brentq(burner, 0.002, 0.08, xtol=1e-15)
        self.alpha = 1 / (fuel_ratio * cfg.l0)
        self.gas = Gas(self.alpha, cfg.Tref, cfg.R)
        pin = cfg.pa * cfg.sigma_in
        pk = pin * cfg.pi_k
        self.upstream = dict(Tk=Tk, Lk=Lk, f=fuel_ratio, alpha=self.alpha, p_in=pin, p_k=pk,
                             p_g=pk * cfg.sigma_burn, burner_specific_residual=burner(fuel_ratio))
        self.back = cfg.pa * cfg.pback_ratio
        self.intermediate = self.upstream["p_g"] ** (1 - PRESSURE_SPLIT) * self.back ** PRESSURE_SPLIT

    def stage(self, index, angle, mass, inlet_t, inlet_p, outlet_p):
        cfg, gas = self.cfg, self.gas
        kappa = AXIAL_RATIOS[index]
        reaction = (cfg.rho_stage1, cfg.rho_stage2)[index]
        phi = cfg.phi[index]
        ideal_t2 = gas.isentrope(inlet_t, inlet_p, outlet_p)
        H0 = gas.integral(ideal_t2, inlet_t)
        Hc = (1 - reaction) * H0
        t1_ad = gas.from_h(gas.h(inlet_t) - Hc)
        p1 = gas.pressure(inlet_t, t1_ad, inlet_p)
        c1 = phi * math.sqrt(2 * Hc)
        t1 = gas.from_h(gas.h(inlet_t) - c1**2 / 2)
        c1a, c1u = c1 * math.sin(math.radians(angle)), c1 * math.cos(math.radians(angle))
        c2 = kappa * c1a
        A1 = mass * cfg.R * t1 / (p1 * c1a)
        ring1 = annulus(A1)
        u1 = math.pi * RPM * ring1["Dm"] / 60
        w1 = math.hypot(c1a, c1u - u1)
        t2 = gas.from_h(gas.h(t1) + (w1**2 - u1**2 - c2**2) / 2)
        A2 = mass * cfg.R * t2 / (outlet_p * c2)
        ring2 = annulus(A2)
        u2 = math.pi * RPM * ring2["Dm"] / 60
        w2 = math.hypot(c2, u2)
        t2_ad = gas.isentrope(t1, p1, outlet_p)
        Hl = gas.integral(t2_ad, t1)
        psi = w2 / math.sqrt(w1**2 + 2 * Hl + u2**2 - u1**2)
        Lu = u1 * c1u
        l1, l2 = ring1["l"], ring2["l"]
        mean_d = (ring1["Dm"] + ring2["Dm"]) / 2
        delta = max(cfg.delta_rel * l2, cfg.delta_min)
        gap = 1.37 * (1 + 1.6 * reaction) * (1 + l2 / mean_d) * delta / l2 * Lu
        v1, v2 = cfg.R * t1 / p1, cfg.R * t2 / outlet_p
        disk = ((1.07 * mean_d**2 + 61 * (1 - cfg.epsilon) * mean_d * l2)
                * ((u1 + u2) / 200)**3 * (1 / v1 + 1 / v2) / 2 * 1000)
        Lt = Lu - gap - disk / mass
        tpost = gas.from_h(gas.h(t2) + gap + disk / mass)
        tstar = gas.from_h(gas.h(tpost) + c2**2 / 2)
        pstar = gas.pressure(tpost, tstar, outlet_p)
        Hstar = gas.integral(gas.isentrope(inlet_t, inlet_p, pstar), inlet_t)
        hc, hc_eff, hl, hv = Hc - c1**2 / 2, gas.integral(ideal_t2, t2_ad), (psi**-2 - 1) * w2**2 / 2, c2**2 / 2
        return dict(
            T0=inlet_t, p0=inlet_p, p2=outlet_p, G=mass, axial_exit=True, alpha=self.alpha,
            phi=phi, psi=psi, H0=H0, rho=reaction, Hc=Hc, Hl=Hl, Dc=ring1["Dm"], Dl=ring2["Dm"],
            l_c=l1, l_l=l2, A1=A1, A2=A2, v1=v1, v2=v2, T1=t1, T1ad=t1_ad, p1=p1, T2=t2, T2ad=t2_ad,
            c1=c1, c1a=c1a, c1u=c1u, c2=c2, c2a=c2, c2u=0.0, w1=w1, w2=w2, a1=angle, a2=90.0,
            beta1=math.degrees(math.atan2(c1a, c1u-u1)), beta2=math.degrees(math.atan2(c2, u2)), u1=u1, u2=u2,
            Lu=Lu, Lt=Lt, hc=hc, hc_eff=hc_eff, hl=hl, hv=hv, hgap=gap, hdisc=disk/mass, Ndisc=disk,
            eta_u=Lu/H0, eta_u_losses=1-(hc_eff+hl+hv)/H0, eta_t=Lt/H0, eta_star=Lt/Hstar, Hstar=Hstar,
            delta=delta, Tpost=tpost, Tstar=tstar, pstar=pstar, A_post=mass*cfg.R*tpost/(outlet_p*c2),
            M_c1=c1/gas.sound(t1), M_w2=w2/gas.sound(t2), M_c2=c2/gas.sound(t2), M_post=c2/gas.sound(tpost),
        )

    def at_flow(self, air, angles):
        cfg, gas = self.cfg, self.gas
        combustion_air = air * (1 - cfg.g_leak)
        fuel = combustion_air * self.upstream["f"]
        mass = combustion_air + fuel
        first = self.stage(0, angles[0], mass, cfg.Tg, self.upstream["p_g"], self.intermediate)
        recovered = gas.from_h(gas.h(first["Tpost"]) + (cfg.mu * first["c2"])**2 / 2)
        second_pressure = gas.pressure(first["Tpost"], recovered, self.intermediate) * cfg.sigma_mix
        second = self.stage(1, angles[1], mass, first["Tstar"], second_pressure, self.back)
        first_power, second_power = mass * first["Lt"], mass * second["Lt"]
        compressor = air * self.upstream["Lk"]
        return dict(
            stages=(first, second), upstream=self.upstream, G=air, m_air_burn=combustion_air, m_fuel=fuel,
            N1=first_power, N2=second_power, Nk=compressor, p_back=self.back, exit_area_given=None,
            geometry=np.array([RPM, DIAMETER, *angles, *AXIAL_RATIOS, PRESSURE_SPLIT]),
            power_W=cfg.eta_gear * (cfg.eta_mech * (first_power + second_power) - compressor),
            cfg=replace(cfg, psi=(first["psi"], second["psi"])),
        )

    def nozzle(self, state):
        cfg, gas = self.cfg, self.gas
        stage = state["stages"][1]
        t0, p0, mass = stage["Tstar"], stage["pstar"] * cfg.sigma_exhaust, stage["G"]
        tc = brentq(lambda t: gas.integral(t, t0) - gas.sound(t)**2 / 2, 180, t0)
        pc = gas.pressure(t0, tc, p0)
        if not pc < cfg.pa < p0:
            raise ValueError(f"Незатопленное сопло вне расчётной области: p*={pc:g}, p0={p0:g} Па")
        ideal = gas.isentrope(t0, p0, cfg.pa)
        speed = cfg.phi_nozzle * math.sqrt(2 * gas.integral(ideal, t0))
        t_exit = gas.from_h(gas.h(t0) - speed**2 / 2)
        area = mass * cfg.R * t_exit / (cfg.pa * speed)
        return dict(T0=t0, p0=p0, Te=t_exit, pe=cfg.pa, c=speed, M=speed/gas.sound(t_exit),
                    A=area, G=mass, alpha=self.alpha, geometry=annulus(area), pcrit=pc, Tcrit=tc,
                    net_thrust=mass*speed-state["G"]*cfg.flight_speed, gross_thrust=mass*speed,
                    energy_residual=gas.integral(t_exit, t0)-speed**2/2,
                    mass_residual=cfg.pa*area*speed/(cfg.R*t_exit)-mass)

    def solve(self, angles):
        flow = brentq(lambda air: self.at_flow(air, angles)["power_W"] - self.cfg.target_W,
                      0.35, 2.0, xtol=1e-12)
        result = self.at_flow(flow, angles)
        result["nozzle"] = self.nozzle(result)
        return result


def channel_nodes(state):
    first, second = state["stages"]
    h1, h2, h3, h4 = (first["l_c"], first["l_l"], second["l_c"], second["l_l"])
    w1, w2, w3, w4 = np.array([h1, h2, h3, h4]) / ASPECTS
    transition = (GAP1 + GAP2) / 2
    x = np.r_[0, np.cumsum([w1, GAP1, w2, 0.3*transition, 0.7*transition, w3, GAP2, w4, 0.006, 0.025])]
    post1, post2 = (annulus(stage["A_post"])["l"] for stage in (first, second))
    heights = np.array([h1-w1*math.tan(math.radians(12)), h1, h1, h2, post1,
                        np.interp(x[5], x[[4, 6]], [post1, h3]), h3, h3, h4, post2,
                        state["nozzle"]["geometry"]["l"]])
    area = math.pi * (DIAMETER - heights) * heights
    return list(zip(STATIONS, x, DIAMETER/2-heights, np.full_like(x, DIAMETER/2), area, strict=True))


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, variant, check, value=None, *, stage="", row="", section="", unit="",
            lower=None, upper=None, tolerance=None, reason="", source="ТЗ"):
        if value is None or math.isnan(value):
            status, deviation = "undefined", None
        elif tolerance is not None and abs(value) > tolerance:
            status, deviation = "balance_residual", value
        elif lower is not None and value < lower:
            status, deviation = "out_of_range", value - lower
        elif upper is not None and value > upper:
            status, deviation = "out_of_range", value - upper
        else:
            status, deviation = "ok", 0
        self.rows.append(dict(variant_id=variant, stage=stage, row=row, section=section, check=check,
                              value=value, unit=unit, lower=lower, upper=upper, tolerance=tolerance,
                              deviation=deviation, status=status, source=source, reason=reason))
        return status == "ok"

    def export(self, output):
        pd.DataFrame(self.rows).to_csv(output / "checks.csv", encoding="utf-8-sig", index=False, float_format="%.11g")


def load_cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def execute(cells, namespace, number):
    source = "".join(cells[number-1]["source"])
    exec(compile(source, f"{NOTEBOOK.name}:{number}", "exec"), namespace)


def calculate_variants(cycle, ns, checks):
    results, candidates = [], []
    for angle1, angle2 in product(*ANGLES):
        key = f"{angle1:g}/{angle2:g}"
        row = {"α₁ СА1, °": angle1, "α₁ СА2, °": angle2}
        results.append(row)
        try:
            state = cycle.solve((angle1, angle2))
            h1, h2, h3, h4 = (1000*stage[h] for stage in state["stages"] for h in ("l_c", "l_l"))
            row.update({"РК1 вход, мм": h1, "РК1 выход, мм": h2, "РК2 вход, мм": h3, "РК2 выход, мм": h4,
                        "Мощность, кВт": state["power_W"]/1000, "G воздуха, кг/с": state["G"],
                        "Срез сопла, см²": state["nozzle"]["A"]*1e4})
            nodes = channel_nodes(state)
            channel = ns["fixed_channel"](nodes)
            heights = np.array([tip-hub for _, _, hub, tip, _ in nodes])
            layout = [
                checks.add(key, "Входная высота РК1", h1, lower=18, unit="мм"),
                checks.add(key, "Входная высота РК2", h3, lower=20, unit="мм"),
                checks.add(key, "Мин. изменение высоты в турбине", 1000*min(np.diff(heights[:-1])),
                           lower=-1e-7, unit="мм"),
                checks.add(key, "Сужение сопла", 1000*(heights[-2]-heights[-1]),
                           lower=np.nextafter(0.0, 1.0), unit="мм"),
                checks.add(key, "Раскрытие втулки до сопла", -channel["contour"].wall_angle_deg.iloc[:-41].min(),
                           upper=12 + 1e-8, unit="°"),
            ]
            balances = ns["balances"](state)
            for record in balances.itertuples(index=False):
                checks.add(key, record.check, record.residual, unit=record.unit,
                           tolerance=record.tolerance, source=record.source)
            stations = ns["channel_station_balances"](state, channel["stations"])
            radials = [ns["radial_stage"](s, state["geometry"], state["cfg"], "alpha_const", points=101)
                       for s in state["stages"]]
            physical = balances.passed.all()
            for stage, radial in enumerate(radials, 1):
                physical &= checks.add(key, "Минимум ψ по радиусу", radial["psi_required_min"],
                                       stage=stage, lower=np.nextafter(0.0, 1.0), upper=1)
                physical &= checks.add(key, "Максимум ψ по радиусу", radial["psi_required_max"],
                                       stage=stage, lower=np.nextafter(0.0, 1.0), upper=1)
            length = 1000 * channel["blade_rows"].bax.sum()
            row["Сумма осевых ширин, мм"] = length
            row["Результат"] = "проходит" if all(layout) and physical else "рассчитан с замечаниями"
            candidates.append(((not physical, not all(layout), abs(angle1-11.5), length),
                               key, row, state, channel, stations, radials, balances))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            row["Результат"] = str(error)
            checks.add(key, "Замыкание расчёта", reason=str(error))
    if not candidates:
        return None, pd.DataFrame(results)
    chosen = min(candidates, key=lambda item: item[0])
    chosen[2]["Результат"] = "выбран" if chosen[2]["Результат"] == "проходит" else "выбран с замечаниями"
    return chosen, pd.DataFrame(results)


def record_section_checks(ns, checks, key):
    for (row, j), p in ns["PROFILES"].items():
        angle_error = p["throat_angle_deg"] - p["beta_out_actual_flow"]
        t_target = 0.13 if row.startswith("СА") else 0.11
        te_target = 0.055 if row.startswith("СА") else 0.070
        for check, value, lower, upper, unit in (
            ("Относительный шаг", p["pitch"]/p["chord"], 0.55 if j == 0 else 0.70, 0.85, ""),
            ("Ошибка угла горла", angle_error, -2, 2, "°"),
            ("Затылочный угол", p["gamma_back_deg"], 5, 15, "°"),
            ("Местное расширение", p["max_reduced_expansion"], None, 1.02, ""),
            ("Относительная толщина", p["relative_max_thickness"], t_target-0.015, t_target+0.015, ""),
            ("Толщина кромки / горло", p["te_over_throat"], None, 1.2*te_target, ""),
        ):
            checks.add(key, check, value, row=row, section=j, lower=lower, upper=upper, unit=unit)
        for fraction, ratio, limit in zip((.20, .35, .50, .65, .80), ns["_book_body_thickness_ratios"](p),
                                          (.65, .60, .45, .30, .15), strict=True):
            checks.add(key, f"Относительная толщина тела при {fraction:.0%}", ratio,
                       row=row, section=j, lower=limit)
    for row in ns["taper_checks"].itertuples(index=False, name=None):
        name, ratio, target, monotonic, _ = row
        checks.add(key, "Отношение площадей", ratio, row=name, lower=0.995*target, upper=1.005*target)
        checks.add(key, "Монотонность площадей", int(monotonic), row=name, lower=1)
    for first, second, _, _, gcd in ns["blade_count_pairs"].itertuples(index=False, name=None):
        checks.add(key, "НОД чисел лопаток", gcd, row=f"{first}/{second}", upper=1)
    gaps = ns["drawing_schedule"](ns["CHANNEL"], ns["PROFILES"])["Мин. осевой зазор по профилям, мм"].dropna()
    for row, gap in gaps.items():
        checks.add(key, "Минимальный осевой зазор", gap, row=row, lower=np.nextafter(0.0, 1.0), unit="мм")


def spec_table(text, start, fence):
    content = text.split(start, 1)[1]
    return pd.read_csv(io.StringIO(content.split(fence + "csv\n", 1)[1].split(fence, 1)[0].strip()))


def set_material_inputs(ns, text):
    points = spec_table(text, "### ЖС6У и ЖС6К", "~~~")
    for short, key in (("ЖС6У", "ZHS6U_RUPTURE_DATA"), ("ЖС6К", "ZHS6K_RUPTURE_DATA")):
        previous = ns[key]
        data = points.loc[points.material.eq(short), ["T_C", "life_h", "sigma_MPa"]].astype(float).reset_index(drop=True)
        if "T_K" in previous:
            data["T_K"] = data.T_C + 273.15
        for column in ("material", "source", "source_url"):
            data[column] = previous[column].iloc[0]
        ns[key] = data
    ns["ZHS6U_RUPTURE_DATA"], curve = ns["zhs6u_lm_points"](ns["ZHS6U_RUPTURE_DATA"], 20.0)
    ns["STRENGTH_REQUIREMENTS"]["curve_points"] = curve
    inco = spec_table(text, "### IN-738C", "~~~").astype(float)
    inco["T_K"] = (inco.T_F - 32) * 5 / 9 + 273.15
    inco["sigma_MPa"] = inco.stress_psi * 0.006894757293168
    inco["P_1000"] = inco.T_K * (20 + np.log10(inco.life_h)) / 1000
    ns["IN738C_RUPTURE_DATA"] = inco
    ns["IN738C_REQUIREMENTS"]["curve_points"] = inco.sort_values("P_1000")[["P_1000", "sigma_MPa"]].to_numpy()


def use_plot_export(ns, output):
    plt = ns["plt"]
    plot_count = 0

    def save_plots():
        nonlocal plot_count
        for figure_id in plt.get_fignums():
            plot_count += 1
            target = output / "Графики"
            target.mkdir(exist_ok=True)
            plt.figure(figure_id).savefig(target / f"plot-{plot_count:02}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

    plt.show = save_plots


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(PROJECT / "Виноградов"), str(ROOT.parent / "2 attempt")]
    from vinogradov_cascade import export_dxf, export_stage2_sheet, main_sections

    cells = load_cells()
    module = ModuleType("_turbinis_notebook")
    sys.modules[module.__name__] = module
    ns = vars(module)
    for number in (3, 5, 7):
        execute(cells, ns, number)
    ns["display"] = lambda *_args, **_kwargs: None
    use_plot_export(ns, output)
    cfg = ns["Config"](
        target_W=110000, pi_k=5, Ta=288, pa=101300, Tg=1250, R=287.4, eta_pc=.85,
        eta_burn=.98, eta_mech=.99, eta_gear=.98, sigma_in=.98, sigma_burn=.96,
        sigma_exhaust=.99, Q_LHV=43e6, l0=14.61, Tref=288, g_leak=.0075, phi=(.95, .96),
        mu=.90, sigma_mix=.995, delta_rel=.007, delta_min=.0005, epsilon=1, pback_ratio=1.05,
        phi_nozzle=.95, flight_speed=0, rho_stage1=.22, rho_stage2=.45,
    )
    ns["C"] = cfg
    checks = Checks()
    chosen, trials = calculate_variants(Cycle(cfg), ns, checks)
    trials.to_csv(output/"short_row_search.csv", index=False, encoding="utf-8-sig", float_format="%.11g")
    checks.export(output)
    if chosen is None:
        raise RuntimeError("Ни одна проба не дала вычислимого комплекта, см. ведомость подбора")
    _, key, _, state, channel, stations, radials, balance_table = chosen
    spec_text = SPEC.read_text(encoding="utf-8")
    design = spec_table(spec_text, "## Приложение А.", "```").set_index(["Венец", "Сечение"], verify_integrity=True)
    reference = ns["vinogradov_inputs"](state, radials, channel, design, COUNTS)
    sections = main_sections(reference, design, 2.1)
    profiles = {key: ns["measure_vinogradov_section"](section, reference[key]) for key, section in sections.items()}
    quality, taper = ns["profile_quality_reports"](profiles, taper_targets={"РК2": 2.1})
    ns.update(
        P0=state, CHANNEL=channel, CHANNEL_STATIONS=stations, RADIAL_RESULTS=radials,
        sections=sections, PROFILES=profiles, design_trials=trials, active_counts=COUNTS,
        SHORT_ROWS=True, BOOK_COUNTS_ACTIVE=True, VINOGRADOV_ACTIVE=True,
        profile_checks=quality, taper_checks=taper, optimal_pitch_table=ns["optimal_pitch_report"](profiles),
        blade_count_pairs=ns["blade_count_pairs_report"](COUNTS), signature=ns["geometry_id"](channel, profiles),
        balance_table=balance_table, project=PROJECT, output=output, export_dxf=export_dxf,
        export_stage2_sheet=export_stage2_sheet,
    )
    record_section_checks(ns, checks, key)
    checks.export(output)
    for number in (9, 11, 13, 15, 17, 18):
        execute(cells, ns, number)
    set_material_inputs(ns, spec_text)
    for number in (19, 21, 23, 24, 26, 28, 30, 32, 33):
        execute(cells, ns, number)
    for record in ns["loss_sections"].to_dict(orient="records"):
        checks.add(key, "Re для модели трения", record["Re"],
                   row=record["Венец"], section=record["Сечение"], lower=50000)
    for record in ns["strength"]["table"].itertuples(index=False):
        checks.add(key, "Запас длительной прочности", record.margin, stage=record.rotor, section=record.section,
                   lower=record.required_margin, reason=record.reason, source=record.method)
    # The notebook computes the coordinate CSV before calling the external CAD SDK.
    # A missing SDK or GUI session leaves that CSV and the other formats usable.
    try:
        execute(cells, ns, 34)
    except (RuntimeError, OSError) as error:
        checks.add(key, "Координаты профиля РК2.tbl", reason=str(error))
    checks.export(output)
    print(f"Выбранная пара {key}, рассчитаны {len(trials)} проб и {len(profiles)} профилей. {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
