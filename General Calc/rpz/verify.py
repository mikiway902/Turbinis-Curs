"""Fail before replacing a report if its rendered page numbers or field targets disagree."""

import re
import shutil
import subprocess

from docx import Document


def verify_fields(path):
    doc = Document(path)
    body = doc.element.body
    targets = body.xpath(".//w:bookmarkStart/@w:name")
    if len(targets) != len(set(targets)):
        raise ValueError("Повторяющиеся закладки")
    instructions = [x.strip().split() for x in body.xpath(".//w:instrText/text()")]
    missing = {f[1] for f in instructions if f and f[0] in ("REF", "PAGEREF")} - set(
        targets
    )
    if missing:
        raise ValueError(f"Нет целей ссылок {missing}")
    if not any(f and f[0] == "TOC" for f in instructions):
        raise ValueError("Нет поля содержания")
    if any("{" in t or "}" in t for t in body.xpath(".//w:t/text()")):
        raise ValueError("Остались незаполненные поля шаблона")


def verify_pdf(pdf, report, *, contents_page=4):
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"], encoding="utf-8"
    )
    pages = text.rstrip().split("\f")
    if len(pages) != report.page:
        raise ValueError(
            f"В PDF {len(pages)} стр., по разметке {report.page}. Проверьте переносы и шрифты."
        )
    if re.search(r"Ошибка!|Error:|#REF!|Reference source not found", text):
        raise ValueError("Разорванная ссылка в PDF")
    for num, page in enumerate(pages[1:], 2):
        if page.strip().splitlines()[-1].strip() != str(num):
            raise ValueError(f"Колонтитул {num}")

    def compact(t):
        return "".join(t.lower().split())

    for _, title, n, _ in report.toc:
        if compact(
            title.replace(". ", " ") if title.startswith("Приложение") else title
        ) not in compact(pages[n - 1]):
            raise ValueError(f"Заголовок на с. {n}: {title}")
        if not any(
            compact(line).startswith(compact(title))
            and line.split(".")[-1].strip() == str(n)
            for line in pages[contents_page - 1].splitlines()
        ):
            raise ValueError(f"Содержание: {title}")
    for group, caption in [
        ("Table", "Таблица"),
        ("Figure", "Рисунок"),
        ("TableAppA", "Таблица А."),
        ("TableAppB", "Таблица Б."),
    ]:
        for n in range(1, report.count[group] + 1):
            if compact(text).count(compact(f"{caption} {n} —")) != 1:
                raise ValueError(f"{caption} {n}")
    for n in range(1, report.count["Equation"] + 1):
        if not re.search(rf"\({n}\) *$", text, re.MULTILINE):
            raise ValueError(f"Номер уравнения {n}")


def render(docx, report):
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office or not shutil.which("pdftotext"):
        raise RuntimeError("Для --pdf нужны LibreOffice и pdftotext (Poppler).")
    profile = (docx.parent / "profile").resolve().as_uri()
    subprocess.run(
        [
            office,
            "-env:UserInstallation=" + profile,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(docx.parent),
            str(docx),
        ],
        check=True,
        timeout=180,
    )
    pdf = docx.with_suffix(".pdf")
    verify_pdf(pdf, report)
    return pdf
