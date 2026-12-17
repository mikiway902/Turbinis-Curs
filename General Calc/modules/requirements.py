"""Обязательные условия проекта, отдельно от невязок расчёта и рекомендаций книг."""

import numpy as np
import pandas as pd

MIN_ROTOR_MM = 16.0


def rotor_heights_mm(stages):
    """По две высоты металла на РК, вход и выход. В l_c и l_l включён зазор."""
    return np.array(
        [[1000 * (s[k] - s["delta"]) for k in ("l_c", "l_l")] for s in stages]
    )


def rotor_fit(heights):
    return np.min(heights) >= MIN_ROTOR_MM and np.all(np.diff(heights.ravel()) > 0)


def project_checks(state, channel, radials, profiles=None):
    """Сверка металла по кольцам и профилям, α₁ и обеих зависимостей §7.3."""
    rows = []

    def add(name, value, unit, relation, limit):
        test = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal}
        passed = np.isfinite(value) and test[relation](value, limit)
        rows.append(
            (
                name,
                value,
                unit,
                relation,
                limit,
                max(0.0, limit - value) if relation == ">=" else np.nan,
                passed,
            )
        )

    stages = state["stages"]
    rotor = rotor_heights_mm(stages)
    if rotor.shape != (2, 2):
        raise ValueError("Для проверки нужны обе ступени")
    geometry = channel["blade_rows"].set_index("name")
    heights = {}
    for i, (stage, radial) in enumerate(zip(stages, radials, strict=True), 1):
        for kind in ("СА", "РК"):
            name = f"{kind}{i}"
            span = geometry.loc[name, ["l_in", "l_out"]].to_numpy(dtype=float)
            if kind == "РК":
                span = span - stage["delta"]
                np.testing.assert_allclose(1000 * span, rotor[i - 1], atol=1e-8, rtol=0)
                for side, value in zip(("вход", "выход"), rotor[i - 1], strict=True):
                    add(f"{name} · {side}", value, "мм", ">=", MIN_ROTOR_MM)
            if profiles is not None:
                for j in range(5):
                    p = profiles[name, j]
                    np.testing.assert_allclose(
                        [p["height_in"], p["height_out"]],
                        span,
                        atol=1e-10,
                        rtol=0,
                        err_msg=f"{name}/{j} · высота профиля и канала различается",
                    )
            heights[name] = 1000 * span
            add(
                f"{name} · рост от входа к выходу",
                1000 * (span[1] - span[0]),
                "мм",
                ">",
                0.0,
            )
            if i == 2:
                add(
                    f"{kind} · вход 2 минус выход 1",
                    heights[name][0] - heights[kind + "1"][1],
                    "мм",
                    ">",
                    0.0,
                )

        # Михальцев и Моляков, ч. 1, §7.3, с. 76. Отсчёт от окружного направления.
        flow = radial["inlet"]
        ca, cu, r = flow[["ca", "cu", "r"]].to_numpy().T
        if len(r) < 2 or not (np.all(r > 0) and np.all(np.diff(r) > 0)):
            raise ValueError(f"СА{i} · проверьте радиальную сетку")
        angle = stage["a1"]
        error = np.max(np.abs(np.degrees(np.arctan2(ca, cu)) - angle))
        add(f"СА{i} · макс. отклонение от α₁ = {angle:g}°", error, "°", "<=", 1e-8)
        factor = (r / r[0]) ** np.cos(np.radians(angle)) ** 2
        for key, component in (("c₁a", ca), ("c₁u", cu)):
            error = np.max(np.abs(component * factor / component[0] - 1))
            add(f"СА{i} · закон {key} по радиусу", error, "1", "<=", 1e-12)
    return pd.DataFrame(
        rows,
        columns=[
            "Проверка",
            "Значение",
            "Ед.",
            "Условие",
            "Предел",
            "Не хватает, мм",
            "passed",
        ],
    )
