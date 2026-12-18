"""Ручные исходники КОМПАС. Оба каталога доступны генераторам только для чтения."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PRIMARY = PROJECT / "new blueprints"
PROTECTED = (PRIMARY, PROJECT / "blueprints")
FINAL = PRIMARY / "Final"
PDF = FINAL / "Pdf"
LATEST = PDF / "lastest"  # Фактическое имя папки автора.
MODEL = PRIMARY / "Блиск РК2.m3d"
MODELS = (MODEL, PRIMARY / "Спрямляющий аппарат.m3d")
LONGITUDINAL = FINAL / "Продольник 0.75 разрушенный.cdw"

# Порядок печати, название, основной CDW, PDF автора и номер страницы в нём.
SHEETS = (
    (
        "blades",
        "Лопатки второй ступени",
        PRIMARY / "Лопатки 0.75.cdw",
        PDF / "Лопатки 0.75.pdf",
        1,
    ),
    (
        "blisk",
        "Блиск РК2",
        PRIMARY / "Блиск РК2 0.75.cdw",
        PDF / "Блиск РК2 0.75.pdf",
        1,
    ),
    (
        "longitudinal",
        "Продольный разрез",
        LONGITUDINAL,
        LATEST / LONGITUDINAL.with_suffix(".pdf").name,
        1,
    ),
    (
        "transverse",
        "Поперечный разрез",
        LATEST / "Курсовой проект - Поперечный разрез.cdw",
        LATEST / "Курсовой проект - Поперечный разрез.pdf",
        1,
    ),
)


def protected(path):
    resolved = Path(path).resolve()
    return any(resolved.is_relative_to(folder.resolve()) for folder in PROTECTED)
