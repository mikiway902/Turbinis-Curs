"""Данные бланков. Номинальный режим берём из настроек расчёта H16-49."""

from pathlib import Path

from modules.h16 import CFG
from modules.h16_selection import CASE, CASES

RPM, DIAMETER_MM, _, _ = CASES[CASE]
RPM_TEXT = f"{RPM:,}".replace(",", " ")
PRESSURE_TEXT = f"{CFG.pa:,.0f}".replace(",", " ")
POWER_KW = CFG.target_W / 1000

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "export"
OUTPUT = EXPORT / "DOCX" / "РПЗ H16-49.docx"
COVER = {
    "student": "Сладков Михаил Константинович",
    "name": "Сладков М.К.",
    "group": "Э3-91",
    "teacher": "Ушаков Р.Е.",  # Ушаков Роман Евгеньевич
    "year": "2026",
    "issue_date": "« ____ » __________",
    "topic0": "Проектирование двухступенчатой",
    "topic1": "осевой турбины турбовинтового",
    "topic2": f"двигателя мощностью {POWER_KW:g} кВт",
    "task": (
        "Рассчитать двухступенчатую осевую турбину ТВД с центробежным компрессором. "
        f"После редуктора {POWER_KW:g} кВт, частота ротора турбины {RPM_TEXT} об/мин. "
        f"На входе {CFG.Ta:g} К и {PRESSURE_TEXT} Па, скорость полёта {CFG.flight_speed:g} м/с. "
        f"Степень повышения давления {CFG.pi_k:g}, перед турбиной {CFG.Tg:g} К. "
        f"Два блиска из ЖС6К, наружный диаметр {DIAMETER_MM} мм, зазор 0,25 мм. Проверить ресурс 1 000 ч."
    ),
}
