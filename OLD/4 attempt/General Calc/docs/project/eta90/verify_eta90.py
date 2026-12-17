"""Проверка 90 % на двух открытых колёсах. Запуск из General Calc, см. VERIFY_90.md."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import log, radians, sin

import numpy as np
import pandas as pd
import profile_closure as pc
from scipy.integrate import quad
from scipy.optimize import brentq

# isort: split
from modules.thermo.gas import cp_true

mid = pc.mid
OUT = pc.OUT.parent / "ETA90_AUDIT"
GOAL = 90.0
BASE = next(p for p in pc.PLANS if p.name == "Z16")
CO_NAMES = ["phi1", "psi1", "phi2", "psi2"]


def check_energy(t):
    """Пересчёт по координатам треугольников, интегралам cp и полным давлениям."""
    a, b = t["stages"]
    cfg = t["cfg"]

    def heat(lo, hi):
        return quad(cp_true, lo, hi, args=(a["alpha"],))[0]

    def entropy(T):
        return quad(lambda x: cp_true(x, a["alpha"]) / x, T, a["T0"])[0] - cfg.R * log(
            a["p0"] / b["pstar"]
        )

    ts = brentq(entropy, 400, a["T0"])
    H = heat(ts, a["T0"])
    records = []
    for i, s in enumerate([a, b], 1):
        lu = s["u1"] * s["c1u"] + s["u2"] * s["c2u"]
        diam = (s["Dc"] + s["Dl"]) / 2
        u = (s["u1"] + s["u2"]) / 2
        density = (s["p1"] / s["T1"] + s["p2"] / s["T2"]) / (2 * cfg.R)
        if cfg.epsilon != 1:
            raise ValueError("Проверка рассчитана на полный подвод")
        hd = 1070 * diam**2 * (u / 100) ** 3 * density / s["G"]
        hg = 1.37 * (1 + 1.6 * s["rho"]) * (1 + s["l_l"] / diam) * s["delta"] * lu / s["l_l"]
        work = lu - hd - hg
        hl = 0.5 * s["w2"] ** 2 * (s["psi"] ** -2 - 1)
        ideal = brentq(lambda T, stage=s: heat(T, stage["T0"]) - stage["H0"], 400.0, s["T0"])
        hc = heat(ideal, s["T2ad"])
        energy = s["H0"] - hc - hl - s["c2"] ** 2 / 2 - hg - hd
        error = max(abs(work - energy), abs(work - heat(s["Tstar"], s["T0"])), abs(work - s["Lt"]))
        if error > 1e-4:
            raise ValueError("Не совпадают три оценки работы ступени")
        records.append(
            {
                "stage": i,
                "Lu": lu / 1e3,
                "hc_eff": hc / 1e3,
                "hl": hl / 1e3,
                "hgap": hg / 1e3,
                "hdisc": hd / 1e3,
                "Lt": work / 1e3,
                "check_J_kg": error,
            }
        )
    L = sum(r["Lt"] for r in records)
    metrics = mid.metrics(t)
    np.testing.assert_allclose(100 * L / (H / 1e3), metrics["eta_tt_pct"], rtol=0.0, atol=1.0e-7)
    return pd.DataFrame(records), {
        "Hstar_kJ_kg": H / 1000,
        "Lt_kJ_kg": L,
        "eta_tt_pct": 100 * L / (H / 1e3),
        "power_kW": t["power_W"] / 1000,
        "gas_kg_s": a["G"],
        "T_out_K": b["Tstar"],
        "p_out_kPa": b["pstar"] / 1000,
    }


def target_profiles(plan, co, req):
    """Обратное требование и потери заново построенных 20 сечений при требуемом расходе."""
    wanted = req[CO_NAMES].to_numpy(dtype=float)
    t, rd, ch, shapes, actual = pc.profiles_at(plan, wanted)
    profiles = {k: pc.measure_vinogradov_section(*p) for k, p in shapes.items()}
    local, _ = pc.ref.cascade_loss_review(t, rd, ch, profiles)
    records = []
    for i, row in enumerate(pc.ROWS):
        z = local.loc[local["Венец"] == row].sort_values("Сечение")
        field = rd[i // 2]["sections"]
        speed = field["out_w" if i % 2 else "in_c"].to_numpy()
        weights = speed**2
        x = z["Доля расхода"].to_numpy()

        def avg(values, w=weights, frac=x):
            return np.trapezoid(w * np.asarray(values), frac) / np.trapezoid(w, frac)

        parts = [profiles[row, j] for j in range(5)]
        end = [2 * p["pitch"] * sin(radians(p["beta_out_flow"])) / p["height_out"] for p in parts]
        fr = avg(z["ζ трения"])
        tip = avg(z["ζ кромочные"])
        wall = avg(z["ζ трения"] * np.array(end))
        limit = 1 - wanted[i] ** 2
        np.testing.assert_allclose(fr + tip + wall, 1 - actual[i] ** 2, rtol=0.0, atol=1e-8)
        gain = co.copy()
        gain[i] += 0.01
        trial = plan.point(gain[::2], gain[1::2])
        records.append(
            {
                "row": row,
                "base": co[i],
                "target": wanted[i],
                "reprofiled": actual[i],
                "zeta_base": 1 - co[i] ** 2,
                "zeta_target": limit,
                "zeta_reprofiled": fr + tip + wall,
                "friction": fr,
                "edge": tip,
                "end": wall,
                "friction_end_allowed": limit - tip,
                "friction_end_reduction_pct": 100 * (1 - (limit - tip) / (fr + wall)),
                "G_over_critical": t["stages"][0]["G"] / mid.capacity(t, rd, profiles, row),
                "throat_mid_mm": 1000 * parts[2]["throat_m"],
                "Re_min": z.Re.min(),
                "Re_max": z.Re.max(),
                "eta_plus_001_pct": mid.metrics(trial)["eta_tt_pct"],
            }
        )
    return t, pd.DataFrame(records)


def as_frame(rows):
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("mode").reset_index()


def compare_cycle(plan, co, target):
    # T90 — старый обратный подбор, в нём масштабируются обе части оценки зазора.
    first = mid.solve(mid.MID, target=("eta_tt_pct", GOAL), heights_m=mid.NEW_HEIGHTS)
    current = plan.point(co[::2], co[1::2])
    transition = replace(current["cfg"], sigma_mix=1.0, mu=1.0)
    data = {
        "T90": first,
        "preset_Z16": plan.point(mid.MID.phi, mid.MID.psi),
        "Z16": current,
        "required_90": target,
        "ideal_transition": mid.solve(
            transition,
            gap_mm=plan.gap,
            heights_m=np.array(plan.heights_mm) * 0.001,
            q=plan.pressure_split,
        ),
    }
    results = {}
    stages = []
    for mode, t in data.items():
        d, m = check_energy(t)
        st = t["stages"]
        results[mode] = dict(
            **m,
            gap_mm=st[0]["delta"] * 1000,
            phi1=st[0]["phi"],
            psi1=st[0]["psi"],
            phi2=st[1]["phi"],
            psi2=st[1]["psi"],
            alpha1=st[0]["a1"],
            alpha2=st[1]["a1"],
        )
        stages.append(d.assign(mode=mode))
    return as_frame(results), pd.concat(stages, ignore_index=True)


def variants():
    # q подбирался по H0 при коэффициентах Z16. После перестроения выводим фактическое распределение.
    smaller = tuple(
        replace(
            r,
            root_width=0.95 * r.root_width,
            tip_width=0.95 * r.tip_width,
            root_angle=r.root_angle + angle,
            tip_angle=r.tip_angle + angle,
        )
        for r, angle in zip(BASE.rows, [1.0, 1.0, 2.5, 3.0], strict=True)
    )
    return [
        BASE,
        replace(BASE, name="Rings", heights_mm=(18.0, 19.0, 20.0, 21.0)),
        replace(BASE, name="Short10", heights_mm=tuple(0.9 * np.array(BASE.heights_mm))),
        replace(BASE, name="Short20", heights_mm=tuple(0.8 * np.array(BASE.heights_mm)), rows=smaller),
        *[
            replace(BASE, name=f"Split{split}", pressure_split=q)
            for split, q in [
                (50, 0.4654142798114709),
                (48, 0.44505071411427566),
                (45, 0.41480189172798737),
            ]
        ],
        *[p for p in pc.PLANS if p.name in ("Z20", "Z25", "Z30")],
    ]


def design(plan):
    try:
        f = pc.converge(plan, target=GOAL)
    except ValueError as exc:
        if plan.name != "Split45" or "Не найден угол горла" not in str(exc):
            raise
        return {"rejected": pd.DataFrame([{"q": plan.pressure_split, "reason": str(exc)}])}
    summary = f["summary"].copy()
    for i, h in enumerate(plan.heights_mm):
        summary[f"h{i + 1}_mm"] = h
    summary["I_pct"] = f["stage_split"].iloc[0].I_pct
    summary["K1"] = f["blade_strength"].iloc[0].K_total
    summary["K2"] = f["blade_strength"].iloc[1].K_total
    summary["max_back_over_15"] = summary.max_back > 15.0
    summary["inlet_height_limits"] = plan.heights_mm[0] >= 18 and plan.heights_mm[2] >= 20
    keep = [
        "stages",
        "losses",
        "requirements",
        "blade_strength",
        "disk_summary",
        "profiles",
        "flow",
        "history",
    ]
    result = {k: f[k] for k in keep}
    result["designs"] = summary
    if plan == BASE:
        co = f["stages"][["phi", "psi"]].to_numpy().ravel()
        t, d = target_profiles(plan, co, f["requirements"].iloc[0])
        d["gain_001_pp"] = d.eta_plus_001_pct - summary.eta_tt_pct.iloc[0]
        d["throat_base_mid_mm"] = (
            f["profiles"]
            .loc[f["profiles"]["Сечение"] == 2]
            .set_index("Венец")
            .loc[list(pc.ROWS), "Горло, мм"]
            .to_numpy()
        )
        result["target_profiles"] = d
        result["cycles"], result["work"] = compare_cycle(plan, co, t)
    return result


def calculate():
    plans = variants()
    with ProcessPoolExecutor(max_workers=5) as pool:
        cases = list(pool.map(design, plans))
    return {
        key: pd.concat(
            [f[key].assign(case=p.name) for p, f in zip(plans, cases, strict=True) if key in f],
            ignore_index=True,
        )
        for key in dict.fromkeys(k for f in cases for k in f)
    }


def plot_goals(table):
    """Требования к каждому венцу и оценки в одной и той же обратной точке."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    fig.subplots_adjust(left=0.095, right=0.925, bottom=0.22, top=0.75)
    fig.text(
        0.05, 0.91, "Какие потери допускает полный КПД 90 %", weight="bold", fontsize=16, color="#142e46"
    )
    fig.text(
        0.05,
        0.84,
        "Горла перестроены для 0,567 кг/с газа  ·  37 100 об/мин  ·  110 кВт  ·  зазор 0,16 мм",
        fontsize=11,
    )
    y = np.arange(len(table))
    running = np.zeros(len(y))
    for key, label, tint in [
        ("friction", "Трение профиля", "#236089"),
        ("end", "Концевые", "#4e9889"),
        ("edge", "Кромка", "#e5b35a"),
    ]:
        ax.barh(y, table[key], left=running, label=label, color=tint, height=0.53)
        running += table[key].to_numpy()
    ax.vlines(table.zeta_target, y - 0.365, y + 0.365, color="#a71837", lw=3, label="Допустимая сумма ζ")
    for j, (goal, value) in enumerate(zip(table.zeta_target, running, strict=True)):
        ax.text(
            goal - 0.004,
            j,
            f"{goal:.3f}".replace(".", ","),
            ha="right",
            va="center",
            weight="bold",
            color="white",
            fontsize=10,
        )
        ax.text(
            value + 0.004,
            j,
            f"{value:.3f}".replace(".", ","),
            va="center",
            weight="bold",
            color="#142e46",
            fontsize=10,
        )
    ax.set_yticks(y, table.row)
    ax.set_xticks(np.arange(6) * 0.05, [f"{n * 0.05:.2f}".replace(".", ",") for n in range(6)])
    ax.set_xlim(0, 0.255)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.22)
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.055, -0.15), ncol=4, frameon=False)
    path = OUT.parents[1] / "PNG" / OUT.name / "loss_budget.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def export(frames):
    plot_goals(frames["target_profiles"])
    OUT.mkdir(parents=True, exist_ok=True)
    for key, df in frames.items():
        df.to_csv(OUT / f"{key}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")


if __name__ == "__main__":
    frames = calculate()
    export(frames)
    print(
        frames["designs"][["case", "I_pct", "eta_tt_pct", "K1", "K2", "max_back"]]
        .round(5)
        .to_string(index=False)
    )
    print(frames["target_profiles"].round(5).to_string(index=False))
