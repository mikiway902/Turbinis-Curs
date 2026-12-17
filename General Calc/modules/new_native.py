"""Запуск исходных скриптов NEW и проверка возможности работы на заданных оборотах."""

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

NEW = Path(__file__).resolve().parents[2] / "Turbinies-Curs-NEW"


def run_original(output):
    """Два одноимённых constraints.py и импорты NEW из cwd требуют отдельных процессов."""
    runs = []
    for script in (
        "cycle/test_formulas.py",
        "turbine/test_design.py",
        "turbine/test_stage_loading.py",
        "turbine/test_vinogradov_book.py",
        "cycle/calculate.py",
        "turbine/calculate.py",
    ):
        result = subprocess.run(
            [sys.executable, "-B", script], cwd=NEW, capture_output=True, encoding="utf-8"
        )
        log = result.stdout + result.stderr
        (output.txt / (script.replace("/", "_")[:-3] + ".txt")).write_text(log, encoding="utf-8")
        outside = log.count("[OUT ")
        runs.append(dict(script=script, exit_code=result.returncode, outside=outside))
        # У check_ranges.py предусмотрен код 1 при выходе за диапазон.
        if not (
            script == "turbine/calculate.py" and result.returncode == 1 and outside and not result.stderr
        ):
            result.check_returncode()
    return runs


def read_inputs():
    """Считываем параметры из calculate.py без повторного задания констант в ноутбуке."""
    script = "import calculate as c, json; print(json.dumps({k:v for k,v in vars(c).items() if k.isupper()}))"
    raw = subprocess.check_output([sys.executable, "-B", "-c", script], cwd=NEW / "cycle")
    return SimpleNamespace(**json.loads(raw))


def native_cycle(c, shaft_kw):
    """Те же вызовы cycle/formulas.py, что и в исходном CLI. Мощность до редуктора."""
    from cycle import formulas as f

    comp = f.compressor_state(c.T_A, c.PI_K, c.ETA_K)
    p = f.pressures(c.P_A, c.PI_K, c.SIGMA_IN, c.SIGMA_G, c.PI_C)
    fuel = f.fuel_ratio(c.T_G, comp["T_k"], c.Q_RN, c.ETA_G, c.L0, c.T0, c.T_FUEL)
    t = f.turbine_state(c.T_G, p["p_g"], p["p_t"], c.C_T, fuel["alpha"], c.ETA_T)
    jet = f.nozzle_state(
        t["T_t"], t["T_t_star"], p["p_t"], t["p_t_star"], c.P_A, c.C_T, c.PHI_C, fuel["alpha"]
    )
    work = f.shaft_specific_power(t["L_t"], comp["L_k"], fuel["gm"], c.G_UT, c.G_OHL, c.ETA_M)
    ce = f.specific_fuel_consumption(fuel["gm"], c.G_UT, c.G_OHL, work * c.ETA_P)
    air = shaft_kw / work
    burn = air * (1 - c.G_UT - c.G_OHL)
    return dict(
        shaft_kW=shaft_kw,
        prop_kW=shaft_kw * c.ETA_P,
        air_kg_s=air,
        fuel_kg_h=3600 * burn * fuel["gm"],
        gas_kg_s=burn * (1 + fuel["gm"]),
        alpha=fuel["alpha"],
        Tk_K=comp["T_k"],
        Lk_kJ_kg=comp["L_k"],
        Lt_kJ_kg=t["L_t"],
        Tt_K=t["T_t"],
        Tt_star_K=t["T_t_star"],
        pt_Pa=p["p_t"],
        pg_Pa=p["p_g"],
        ct_m_s=c.C_T,
        jet_m_s=jet["c_c"],
        eta_tt=t["eta_t_check"],
        ce_kg_kWh=ce,
        eta_prop=f.efficiency_from_sfc(ce, c.Q_RN),
    )


def native_search(c, cycle, rpm):
    """Передача значений в глобальные переменные design.py только в дочернем процессе."""
    raw = subprocess.check_output(
        [sys.executable, "-B", str(Path(__file__).resolve())],
        cwd=NEW,
        input=json.dumps(dict(cycle=cycle, rpm=rpm, tg=c.T_G)),
        encoding="utf-8",
    )
    return json.loads(raw)


def _search(cycle, rpm, tg):
    sys.path.insert(0, str(NEW / "turbine"))
    import design as d

    def snapshot():
        best = d.candidate_designs()
        if best is None:
            return None
        row = dict(best[1])
        row.update(asdict(row.pop("counts")))
        row.pop("pitch_ratios")
        return row

    original = snapshot()
    d.G_T = cycle["gas_kg_s"]
    d.ALPHA = cycle["alpha"]
    d.L_T = cycle["Lt_kJ_kg"]
    d.T_G, d.P_G = tg, cycle["pg_Pa"]
    d.T_T, d.P_T, d.C_T = cycle["Tt_K"], cycle["pt_Pa"], cycle["ct_m_s"]
    linked = snapshot()
    # Непрерывная верхняя граница D1 по h1 >= h_min, без дискретизации D/h.
    T0, p0, cp, k, L = d.stage1_state()
    H = cp * tg * (1 - (p0 / d.P_G) ** ((k - 1) / k))
    limit = d.stage_loading("РК1", L, 1, H, d.STAGE_REACTION[0], d.PHI_STAGE)
    required = L * 1000 / limit.max_c1_m_s
    rows = []
    for ca in d.CAX1_VALUES:
        T = T0 - ca**2 / (2000 * cp)
        p = p0 * (T / T0) ** (k / (k - 1))
        area = d.G_T * d.R_GAS * T / (p * ca)
        diameter = area / (math.pi * d.H_RK1_MIN_MM / 1000)
        speed = math.pi * diameter * rpm / 60
        rows.append(
            dict(
                ca_m_s=ca,
                area_m2=area,
                max_D1_mm=diameter * 1000,
                max_u1_m_s=speed,
                required_u1_m_s=required,
                with_margin_m_s=d.KINEMATIC_MARGIN * required,
                possible_by_bound=speed >= required,
            )
        )
    return dict(original=original, linked=linked, bound=rows)


if __name__ == "__main__":
    print(json.dumps(_search(**json.load(sys.stdin))))
