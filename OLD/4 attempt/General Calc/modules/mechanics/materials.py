"""Таблицы длительной прочности, источники и параметры материалов."""

import numpy as np
import pandas as pd

# INCO, Alloy IN-738, bulletin 497 (1981; Nickel Institute reprint 2020),
# p.3: плотность/термообработка; p.8 Table IX: IN-738C, 100 и 1000 ч.
# Первичный бюллетень: https://nickelinstitute.org/en/resources/technical-guides/in-738-alloy-preliminary-data-497
# Доступная копия: https://www.scribd.com/document/664099561/ni-inco-497-alloy738
IN738C_RUPTURE_DATA = pd.DataFrame(
    [
        (1350.0, 100.0, 96000.0),
        (1350.0, 1000.0, 78000.0),
        (1500.0, 100.0, 66000.0),
        (1500.0, 1000.0, 48000.0),
        (1700.0, 100.0, 31000.0),
        (1700.0, 1000.0, 20000.0),
        (1800.0, 100.0, 19000.0),
        (1800.0, 1000.0, 12000.0),
    ],
    columns=["T_F", "life_h", "stress_psi"],
)
IN738C_RUPTURE_DATA["T_K"] = (IN738C_RUPTURE_DATA.T_F - 32) * 5 / 9 + 273.15
IN738C_RUPTURE_DATA["sigma_MPa"] = IN738C_RUPTURE_DATA.stress_psi * 0.006894757293168
IN738C_RUPTURE_DATA["P_1000"] = IN738C_RUPTURE_DATA.T_K * (20 + np.log10(IN738C_RUPTURE_DATA.life_h)) / 1000
IN738C_LM_POINTS = IN738C_RUPTURE_DATA.sort_values("P_1000")[["P_1000", "sigma_MPa"]].to_numpy()
DESIGN_LIFE_HOURS = 1_000.0
IN738C_REQUIREMENTS = dict(
    material="IN-738C, вакуумное литьё",
    life_hours=DESIGN_LIFE_HOURS,
    C_LM=20.0,
    curve_points=IN738C_LM_POINTS,
    required_margin=1.2,
    density_kg_m3=8110.0,
    curve_source="INCO bulletin 497, p.8 Table IX, IN-738C (не LC): 100/1000 h; logσ(P), C=20 — принятое LM-замыкание",
    source_url="https://www.scribd.com/document/664099561/ni-inco-497-alloy738",
    heat_treatment="2050°F/2h/air cool + 1550°F/24h/air cool; INCO p.3",
    margin_basis="1.2 — выбранный предварительный проектный запас, не норматив и не статистический допуск поставки",
)

ZHS6U_SOURCE = (
    "С. Т. Кишкин и др., «Литейные жаропрочные сплавы на никелевой основе», "
    "с. 73, табл. 15, равноосный ЖС6У, средние значения с использованием экстраполяции"
)
ZHS6U_URL = (
    "https://foundry.kpi.ua/wp-content/uploads/2020/05/"
    "kyshkyn-st-lytejn%D1%8Be-zharoprochn%D1%8Be-splav%D1%8B-na-nykelevoj-osnove.pdf"
)
DENSITY_URL = "https://conf.viam.ru/sites/default/files/uploads/proceedings/1059.pdf"
ZHS6K_SOURCE = (
    "А. Ф. Белов и др., «Строение и свойства авиационных материалов», раздел о длительной прочности, рис. 99"
)
ZHS6K_URL = "https://djvu.online/file/VFveSPQ4Ogpea"

# Табл. 15. Табл. 21 относится к направленной структуре и здесь не применяется.
# Кишкин и др., табл. 14. Нижние границы диапазонов σ0,2, МПа при T в К.
ZHS6U_YIELD = np.array([[293.15, 800.0], [1173.15, 660.0], [1248.15, 520.0], [1273.15, 470.0]])

ZHS6U_RUPTURE_DATA = pd.DataFrame(
    [
        (760.0, 1000.0, 660.0),
        (800.0, 100.0, 600.0),
        (900.0, 100.0, 350.0),
        (900.0, 1000.0, 230.0),
        (900.0, 10000.0, 145.0),
        (982.0, 100.0, 200.0),
        (982.0, 1000.0, 120.0),
        (1000.0, 100.0, 170.0),
        (1000.0, 10000.0, 57.0),
        (1050.0, 100.0, 105.0),
        (1050.0, 1000.0, 60.0),
    ],
    columns=["T_C", "life_h", "sigma_MPa"],
)
ZHS6U_RUPTURE_DATA["T_K"] = ZHS6U_RUPTURE_DATA.T_C + 273.15
ZHS6U_RUPTURE_DATA["material"] = "ЖС6У, равноосное литьё"
ZHS6U_RUPTURE_DATA["source"] = ZHS6U_SOURCE
ZHS6U_RUPTURE_DATA["source_url"] = ZHS6U_URL


def zhs6u_lm_points(data, C_LM):
    """Выбираем строго убывающие точки, пропуская противоречащие им завышенные ординаты."""
    ranked = data.assign(P_1000=data.T_K * (C_LM + np.log10(data.life_h)) / 1000)
    ranked = ranked.sort_values(["P_1000", "sigma_MPa"]).reset_index(drop=True)
    sigma = ranked.sigma_MPa
    ranked["used_in_lm"] = sigma.lt(sigma.cummin().shift(fill_value=np.inf))
    return ranked, ranked.loc[ranked.used_in_lm, ["P_1000", "sigma_MPa"]].to_numpy()


ZHS6U_RUPTURE_DATA, ZHS6U_LM_POINTS = zhs6u_lm_points(ZHS6U_RUPTURE_DATA, IN738C_REQUIREMENTS["C_LM"])
STRENGTH_REQUIREMENTS = dict(
    material="ЖС6У, равноосное литьё",
    density_kg_m3=8400.0,
    density_source="ВИАМ, «Фундаментальные и прикладные исследования…», табл. 1",
    density_source_url=DENSITY_URL,
    life_hours=DESIGN_LIFE_HOURS,
    required_margin=IN738C_REQUIREMENTS["required_margin"],
    C_LM=IN738C_REQUIREMENTS["C_LM"],
    curve_points=ZHS6U_LM_POINTS,
    curve_source=ZHS6U_SOURCE,
    source_url=ZHS6U_URL,
    margin_basis="1,2 — принятый проектный ориентир. Статистический допуск отливок не задан.",
)

ZHS6K_RUPTURE_DATA = pd.DataFrame(
    [
        (800.0, 100.0, 520.0),
        (800.0, 1000.0, 380.0),
    ],
    columns=["T_C", "life_h", "sigma_MPa"],
)
ZHS6K_RUPTURE_DATA["material"] = "ЖС6К, равноосное литьё"
ZHS6K_RUPTURE_DATA["source"] = ZHS6K_SOURCE
ZHS6K_RUPTURE_DATA["source_url"] = ZHS6K_URL
ZHS6K_DENSITY = 8160.0  # ВИАМ, табл. 1, см. DENSITY_URL

# Восстановлено из прежнего ноутбука, §32.6: исходные параметры и 148,226733 ч.
LEGACY_ROTOR2 = dict(
    material="ХН70ВМТЮ (ЭИ617)",
    rotor=2,
    T_bound_K=1026.015766,
    sigma_normal_max_MPa=358.853117,
    archived_rupture_hours=148.226733,
    C_LM=20.0,
    source="Архивный §32.6. Кривая 7 из «Пример курсового/РПЗ.pdf», печатные с. 59–60, рис. 6.",
)
LEGACY_LM_POINTS = np.array(
    [
        (19.0, 750.0),
        (20.0, 660.0),
        (21.0, 550.0),
        (22.0, 440.0),
        (23.0, 335.0),
        (24.0, 235.0),
        (25.0, 160.0),
        (26.0, 100.0),
    ]
)


# Писаренко, Яковлев, Матвеев. Справочник по сопротивлению материалов,
# 1988, с. 174, табл. 15, ЖС6К. https://djvu.online/file/EUGuhYhlQWsJT
# Температуры в самой таблице в К. Не объединять с другой таблицей в °C.
# T, σ0.2, σ100, σ1000 (МПа).
ZHS6K_HANDBOOK = np.array([
    [293, 850, np.nan, np.nan],
    [1073, 840, 520, 380],
    [1173, 520, 320, 160],
    [1273, 320, 150, 65],
    [1303, 260, 120, np.nan],
])


def zhs6k_lm_points(constant):
    """Узлы P/1000 и длительной прочности по табл. 15 без экстраполяции."""
    return np.array(sorted(
        (temp * (constant + np.log10(hours)) / 1000, stress)
        for temp, _, s100, s1000 in ZHS6K_HANDBOOK
        for hours, stress in [(100, s100), (1000, s1000)]
        if np.isfinite(stress)
    ))


def zhs6k_properties(T, *, flat=False):
    """Приближённые термоупругие свойства ЖС6К, см. docs/project/eta90/ZHS6K.md."""
    c = np.asarray(T) - 273.15
    if np.any((c < 100) | (c > 1000)):
        raise ValueError("Вне таблицы 39 Р. Заббарова")
    alpha = (
        np.interp(c, [100, 300, 500, 700, 800, 900, 1000], [10.8, 12.1, 13.5, 14.2, 14.7, 15.2, 15.9])
        * 1.0e-6
    )
    # Учебная аппроксимация Е при 20 и 800 °C. Две гипотезы выше 800 °C.
    Te = np.minimum(c, 800.0) if flat else c
    E = 1e9 * (220.0 - (Te - 20.0) * (220.0 - 169.0) / 780.0)
    return E, np.full_like(c, 0.30, dtype=float), alpha * (c - 20.0)
