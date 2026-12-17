"""ЖС6К в N0, N3, N5. Прочность пера по рис. 1.5 Кожухова, 1000 ч."""

import math
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

# Сначала подключаем расчёт из того же каталога и модули General Calc.
# isort: split
import rpm18 as base
from kozhukhov import LINES, limit_K, strength_1000

# isort: split
from modules.mechanics.disks import disk_case, disk_fem
from modules.mechanics.materials import ZHS6K_DENSITY, zhs6k_properties as thermal_properties
from modules.thermo.gas import cp_true, integral, isentropic_T

HERE = Path(__file__).resolve().parent
K_BLADE = 1.8
K_DISK = base.req["required_margin"]
LIFE = 1000


def regimes():
    yield "N0", base.original()[0]
    for p, starts in base.regimes():
        if p.name in ("N3", "N5"):
            yield p.name, base.model(base.fit(p, starts), p, True)


def efficiencies(label, t):
    cfg = t["cfg"]
    u = base.UP
    a, b = t["stages"]
    tks = isentropic_T(cfg.Ta, u["p_in"], u["p_k"], cfg=cfg)
    Lk_is = integral(cfg.Ta, tks)
    Lt_is = base.head(a, b)
    Lt = integral(b["Tstar"], cfg.Tg, base.AL)
    np.testing.assert_allclose(Lt, a["Lt"] + b["Lt"], rtol=1e-8)
    np.testing.assert_allclose(t["power_W"], 110000, atol=0.001, rtol=0.0)
    return {
        "case": label,
        "pi_k": cfg.pi_k,
        "rpm": t["geometry"][0],
        "power_W": t["power_W"],
        "Lk_is_kJ_kg": Lk_is / 1e3,
        "Lk_kJ_kg": u["Lk"] / 1e3,
        "Lt_is_tt_kJ_kg": Lt_is / 1e3,
        "Lt_kJ_kg": Lt / 1e3,
        "eta_k_tt_pct": 100 * Lk_is / u["Lk"],
        "eta_t_tt_pct": 100 * Lt / Lt_is,
        "eta_k_poly_pct": cfg.eta_pc * 100,
        "eta_t_poly_pct": 100
        * base.ds(b["Tstar"], cfg.Tg, base.AL)
        / (cfg.R * math.log(a["p0"] / b["pstar"])),
        "eta_shaft_pct": 100 * t["power_W"] / (t["m_fuel"] * cfg.Q_LHV),
    }


def blade_load(b):
    # При укладке по центрам масс N ~ ρ, момент от газовых сил прежний.
    # Момент от центробежных сил зануляется самой укладкой.
    data = b["data"]
    np.testing.assert_allclose(data.My_spin_Nm, 0.0, atol=1.0e-9)
    ratio = ZHS6K_DENSITY / b["rho"]
    direct = data.sigma_tension_MPa * ratio
    total = direct + data.sigma_normal_max_MPa - data.sigma_tension_MPa
    np.testing.assert_allclose(direct.iloc[0], b["N"] * ratio / data.F_mm2.iloc[0])
    # Не переносим температурные допуски, запасы и ресурс исходного сплава.
    blade = {k: b[k] for k in ("R", "width", "omega", "Z", "T")}
    blade.update(rho=ZHS6K_DENSITY, N=b["N"] * ratio)
    return blade, float(direct.iloc[0]), float(total.max())


def rotor_cases(case, stage, number, b, tension, total):
    # С. 23–24. Для каждой ступени берём её выходную полную температуру
    # из замкнутого цикла, cp при этой температуре и среднюю скорость РК.
    U = (stage["u1"] + stage["u2"]) / 2
    cp = cp_true(stage["Tstar"], base.AL)
    T_book = 0.95 * (stage["Tstar"] + U**2 / (2 * cp))
    for model, T in (("p24", T_book), ("upper", b["T"])):
        s = strength_1000(T)
        yield dict(
            case=case,
            rotor=number,
            model=model,
            life_h=LIFE,
            T_K=T,
            Tstar_out_K=stage["Tstar"],
            u_mean_m_s=U,
            cp_J_kgK=cp,
            rho=b["rho"],
            force_N=b["N"],
            tension_MPa=tension,
            total_MPa=total,
            sigma1000_MPa=s,
            root_allow_MPa=s / K_BLADE,
            K_tension=s / tension,
            K_total=s / total,
            needs_cooling_p24=T > 1100,
            **{k + "_MPa": strength_1000(T, k) for k in LINES if k != "ЖС6К"},
        )


def disk_estimate(case, i, b, label, disk, rim, flat=False):
    tc = base.CENTERS[i - 1]
    props = partial(thermal_properties, flat=flat)
    req = {
        "material": "ЖС6К",
        "life_hours": LIFE,
        "curve_points": None,
        "disk_properties": props,
        "required_margin": K_DISK,
    }
    d, info = disk_case(disk, b, tc, rim, 64, requirements=req)
    for n in (64, 128, 256, 512, 1024):
        refined, check = disk_case(disk, b, tc, rim, 2 * n, requirements=req)
        delta = abs(info["peak_MPa"] - check["peak_MPa"])
        if delta < 0.25:
            break
        d, info = refined, check
    else:
        raise ValueError("Сетка диска не сошлась")
    fem = disk_fem(disk, b, tc, rim, n, properties=props)
    error = np.abs(fem - d[["sr", "st"]].to_numpy().reshape(-1, 2, 2).mean(axis=1)).max()
    if error > 0.25 or abs(info["force_error_N"]) > 1e-5 or d.allow_MPa.notna().any():
        raise ValueError("Проверить термоупругий расчёт и источник допуска")
    peak = d.iloc[d.peak_MPa.argmax()]
    return {
        "case": case,
        "rotor": i,
        "model": label,
        "E_over_800": "flat" if flat else "linear",
        "center_K": tc,
        "rim_K": rim,
        "peak_K": peak.T_K,
        "peak_r_mm": peak.r_mm,
        "center_MPa": info["center_MPa"],
        "hole_MPa": info["max_hole_MPa"],
        "rim_MPa": d.peak_MPa.iloc[-1],
        "peak_MPa": peak.peak_MPa,
        "needed_rim_MPa": K_DISK * d.peak_MPa.iloc[-1],
        "needed_at_peak_MPa": K_DISK * peak.peak_MPa,
        "disk_allow_MPa": peak.allow_MPa,
        "disk_status": info["status"],
        "mesh_delta_MPa": delta,
        "FEM_diff_MPa": error,
    }


def plot_blade(data):
    """Проверка чтения номограммы на участке температур РК1."""
    from matplotlib import pyplot as plt

    hot = data.query("case=='N5' and rotor==1 and model=='upper'").iloc[0]
    axis_temperature = np.linspace(1010.0, 1185.0, 701)
    fig, ax = plt.subplots(figsize=(9.4, 4.9), layout="constrained")
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f6f8fa")
    ax.grid(color="#e1e6eb", linewidth=0.75)
    ax.set_axisbelow(True)
    for name, color in [("ЖС6К", "#005d75"), ("ЖС6КП", "#a75a13"), ("ЭИ929", "#887aa4")]:
        ax.plot(axis_temperature, strength_1000(axis_temperature, name), color=color, lw=2.5, label=name)
    req = K_BLADE * hot.tension_MPa
    ax.axhline(req, color="#92334e", ls="--", linewidth=1.6)
    ax.text(1014, req + 9, f"Требуется {req:.0f} МПа при K = 1,8", color="#92334e")
    ax.vlines(hot.T_K, 150, hot.sigma1000_MPa, color="#516374", linestyle=":")
    ax.scatter(hot.T_K, hot.sigma1000_MPa, c="#005d75", s=56, zorder=6)
    ax.annotate(
        "РК1 при 1 142,5 К\n≈ 357 МПа",
        xy=(hot.T_K, hot.sigma1000_MPa),
        xytext=(1132, 514),
        arrowprops={"arrowstyle": "->", "color": "#005d75"},
        fontsize=11,
        color="#005d75",
        weight="bold",
    )
    ax.scatter(1073.15, 380, c="#444", marker="x", s=64, zorder=5)
    ax.annotate(
        "Точка из задания\n380 МПа при 800 °C",
        xy=(1073.15, 380),
        xytext=(1068, 226),
        arrowprops={"arrowstyle": "->", "color": "#444"},
        fontsize=10,
        color="#444",
    )
    ax.set(
        xlim=(1010, 1185), ylim=(145, 695), xlabel="Температура пера, К", ylabel="Длительная прочность, МПа"
    )
    ax.set_title(
        "РК1 на 1 000 ч   /   Чтение рис. 1.5 Кожухова для режима N5",
        loc="left",
        pad=11,
        weight="bold",
        color="#182f41",
        fontsize=14,
    )
    ax.legend(loc="upper right", ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "zhs6k.png", dpi=150)
    plt.close(fig)


def main():
    if base.req["life_hours"] != LIFE:
        raise ValueError("Оцифрована только ветвь на 1000 ч")
    tables = {"cycle": [], "blades": [], "disks": []}
    for case, t in regimes():
        tables["cycle"].append(efficiencies(case, t))
        for i, (old, stage) in enumerate(zip(base.blades(t), t["stages"], strict=True), start=1):
            b, direct, total = blade_load(old)
            rows = list(rotor_cases(case, stage, i, b, direct, total))
            tables["blades"].extend(rows)
            print(
                case,
                i,
                round(direct, 2),
                round(total, 2),
                [(round(v["T_K"], 1), round(v["K_tension"], 2)) for v in rows],
                flush=True,
            )
            if case == "N5" and i == 1:
                for k in [K_BLADE, 2.0]:
                    print(
                        f"РК1 K={k}, T при растяжении {limit_K(direct * k):.2f} K, с изгибом {limit_K(total * k):.2f} K"
                    )
            models = [("project", base.disk, b["T"])]
            if case == "N5":
                models.append(("shape", base.modified, b["T"]))
                if i == 1:
                    models.append(("thermal", base.modified, 1080.0))
            for label, disk, tm in models:
                for flat in [False, True] if tm > 1073.15 else [False]:
                    tables["disks"].append(disk_estimate(case, i, b, label, disk, tm, flat))
    plot_blade(pd.DataFrame(tables["blades"]))
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(HERE / f"zhs6k_{key}.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
