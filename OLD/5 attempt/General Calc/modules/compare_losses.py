"""Перенос отдельных предположений In[13, 15, 18, 34] на четыре венца General Calc."""

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG
from .efficiency import Layout, geometry, metrics, solve_rings
from .output.exports import write_tables

ROWS = ("СА1", "РК1", "СА2", "РК2")
CSV = Path(__file__).resolve().parents[1] / "export" / "CSV"


def cascade_estimates(folder):
    """Фиксируем поле ETA. Взвешивание по расходу и квадрату скорости одинаково во всех строках."""

    def read(name):
        return pd.read_csv(folder / (name + ".csv")).set_index(["Венец", "Сечение"])

    df = read("profile_checks").join(read("loss_sections").drop(columns=["r, мм"]))
    df = df.join(read("section_geometry")[["Шаг, мм"]])
    df = df.join(read("profile_angles")[["Угол потока на выходе, °"]])
    flow = pd.read_csv(folder / "radial_sections.csv")
    hist = []
    for name in ROWS:
        s = int(name[-1])
        stator = name.startswith("СА")
        f = flow.loc[flow["Ступень"] == s].sort_values("mass_fraction")
        d = df.loc[name].sort_index()
        x = f.mass_fraction.to_numpy()
        np.testing.assert_allclose(d["Доля расхода"], x)
        v2 = f["in_c" if stator else "out_w"].to_numpy() ** 2

        def avg(value):
            return np.trapezoid(np.asarray(value) * v2, x) / np.trapezoid(v2, x)

        length = d["Смоченная длина, мм"]
        twice_chord = 2 * d["b, мм"]
        throat = d["Горло, мм"]
        kin = d["Шаг, мм"] * np.sin(np.radians(d["Угол потока на выходе, °"]))
        edge = d["Диаметр выходной кромки, мм"]
        # Сохраняем высоту на выходе данного венца. У СТ во вложении высота постоянна.
        radius = f["in_r" if stator else "out_r"]
        height = (radius.max() - radius.min()) * 1000
        for model, surface, gap, base in [
            ("contour", length, throat, d["База кромки, мм"]),
            ("2b", twice_chord, throat, d["База кромки, мм"]),
            ("a=t sin", length, kin, kin),
            ("In[34]", twice_chord, kin, kin),
        ]:
            friction = d.Cf * surface / gap
            trailing = 0.2 * edge / base
            end = 2 * (friction + trailing) * kin / height
            total = friction + trailing + end
            if model == "contour":
                np.testing.assert_allclose(total, d["ζ сумма"], rtol=1e-8, atol=1e-9)
            if not np.all((total > 0) & (total < 1)):
                raise ValueError(f"{name}: коэффициент потерь вне диапазона")
            hist.append(
                dict(
                    model=model,
                    row=name,
                    wetted_mm=avg(surface),
                    throat_mm=avg(gap),
                    friction=avg(friction),
                    edge=avg(trailing),
                    end=avg(end),
                    total=avg(total),
                    coefficient=np.sqrt(1 - avg(total)),
                )
            )
    return pd.DataFrame(hist)


def compare(folder=CSV / "ETA"):
    estimates = cascade_estimates(folder)
    source = pd.read_csv(folder / "efficiency.csv").iloc[-1]
    reference = source[["phi1", "psi1", "phi2", "psi2"]].to_numpy(dtype=float)
    layout = Layout()
    np.testing.assert_allclose([source.D_mm, source.q], [layout.diameter_mm, layout.pressure_split])

    def coefs(model):
        if model == "contour":
            return reference

        # Сдвиг относительно той же численной точки, без добавления невязки итераций ETA.
        def values(m):
            return (
                estimates.loc[estimates.model == m].set_index("row").loc[list(ROWS), "coefficient"].to_numpy()
            )

        return reference + (values(model) - values("contour"))

    rows = []
    ideal = dict(mu=1.0, sigma_mix=1.0)
    small = dict(delta_min=0.0004)
    for label, model, opts in [
        (source["case"], "contour", {}),
        ("Только μ = 1", "contour", dict(mu=1.0)),
        ("Только σ = 1", "contour", dict(sigma_mix=1.0)),
        ("Переход без потери p*", "contour", ideal),
        ("Зазор 0,40 мм", "contour", small),
        ("Переход и зазор", "contour", ideal | small),
        ("Только длина 2b", "2b", {}),
        ("Только кинематические горла", "a=t sin", {}),
        ("Решётки по In[34]", "In[34]", {}),
        ("Переход и решётки", "In[34]", ideal),
        ("Переход, зазор и решётки", "In[34]", ideal | small),
    ]:
        cfg = replace(DEFAULT_CONFIG, **opts)
        coef = coefs(model)
        state = solve_rings(layout, coef, cfg)
        _, radials = geometry(layout, state)
        a, b = state["stages"]
        m = metrics(state)
        rows.append(
            dict(
                case=label,
                model=model,
                mu=cfg.mu,
                sigma_mix=cfg.sigma_mix,
                gap_mm=1000 * a["delta"],
                p02_over_pstar1=b["p0"] / a["pstar"],
                gain_pp=m["eta_tt_pct"] - source.eta_tt_pct,
                phi1=coef[0],
                psi1=coef[1],
                phi2=coef[2],
                psi2=coef[3],
                max_M=max(r["inlet"].M_c.max() for r in radials),
                min_beta_deg=min((r["sections"].in_beta - r["sections"].out_beta).min() for r in radials),
                **m,
            )
        )
    cases = pd.DataFrame(rows)
    np.testing.assert_allclose(cases.iloc[0].gain_pp, 0.0, atol=1e-6)
    return cases, estimates


def refit(variant):
    """Проверка с повторным построением поверхностей и уточнением расхода."""
    from .efficiency import calculate
    from .thermo.losses import cascade_loss_review
    from .thermo.gas import balances

    common = dict(mu=1.0, sigma_mix=1.0, delta_min=0.0004)
    cfg = replace(DEFAULT_CONFIG, **common)
    layout = Layout()
    counts = (28, 61, 47, 59)
    if variant in ("pitch_manual", "pitch_transition", "pitch_gap"):
        # При малом зазоре для замыкания площади на периферии меняем угол установки РК1.
        tip = 33.5 if variant == "pitch_transition" else 32.0
        layout = replace(layout, stagger=((23.0, 20.0), (40.5, tip), (34.0, 26.0), (47.3, 40.5)))
        counts = (25, 47, 37, 43)
        initial = (0.891, 0.921, 0.927, 0.942) if variant == "pitch_manual" else (0.8935, 0.909, 0.926, 0.937)
        if variant == "pitch_transition":
            cfg = replace(cfg, delta_min=0.0005)
    elif variant == "eta_manual":
        initial = (0.894, 0.913, 0.9196, 0.9337)
    elif variant == "eta_gap":
        initial = (0.894, 0.898, 0.9175, 0.9275)
    elif variant == "eta_transition":
        cfg = replace(cfg, delta_min=0.0005)
        initial = (0.893, 0.897, 0.917, 0.927)
    else:
        raise ValueError(variant)
    model = variant.endswith("_manual")
    params = pd.read_csv(CSV.parents[1] / "Виноградов" / "Параметры профилей.csv").set_index(
        ["Венец", "Сечение"]
    )
    result = calculate(layout, params, dict(zip(ROWS, counts)), cfg, initial=initial, manual_cascade=model)
    state = result.state
    sections, rows = cascade_loss_review(
        state, result.radials, result.channel, result.profiles, manual_cascade=model
    )
    audit = balances(state)
    history = result.trials.copy()
    history["mu"] = cfg.mu
    history["sigma_mix"] = cfg.sigma_mix
    history["gap_mm"] = 1000 * cfg.delta_min
    history["manual_cascade"] = model
    history["blade_counts"] = "/".join(map(str, counts))
    last = history.index[-1]
    history.loc[last, "max_M"] = max(r["inlet"].M_c.max() for r in result.radials)
    history.loc[last, "min_beta_deg"] = min(
        (r["sections"].in_beta - r["sections"].out_beta).min() for r in result.radials
    )
    history.loc[last, "max_expansion"] = result.profile_checks["Местное расширение"].max()
    if not audit.passed.all() or rows["Невязка коэффициента"].abs().max() >= 5e-5:
        raise ValueError("Не сошлись балансы или коэффициенты")
    out = CSV / ("PITCH" if variant.startswith("pitch") else "ETA") / "loss_review"
    out.mkdir(exist_ok=True, parents=True)
    write_tables(
        out,
        {
            variant + "_" + name + ".csv": frame
            for name, frame in [
                ("iterations", history),
                ("sections", sections),
                ("losses", rows),
                ("profiles", result.profile_checks),
                ("taper", result.taper_checks),
                ("balances", audit),
            ]
        },
    )
    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        choices=["eta_transition", "eta_gap", "eta_manual", "pitch_manual", "pitch_transition", "pitch_gap"],
    )
    parser.add_argument("--pitch", action="store_true", help="Сравнить коэффициенты на варианте PITCH")
    args = parser.parse_args()
    if args.refit:
        print(refit(args.refit).tail(1).T)
    else:
        folder = CSV / ("PITCH" if args.pitch else "ETA")
        cases, rows = compare(folder)
        write_tables(folder, {"loss_variants.csv": cases, "loss_models.csv": rows})
        print(
            cases[["case", "eta_tt_pct", "gain_pp", "fuel_kg_h", "max_M", "min_beta_deg"]]
            .round(4)
            .to_string(index=False)
        )
