"""Insert worked examples into the author's edited H16-49 Word file."""

import re
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph

from . import additions, cycle_choice
from .config import EXPORT, OUTPUT
from .data import Data
from .equations import math, math_run
from .formatting import Report
from .verify import verify_fields, verify_pdf


def text(x):
    return "".join(t.text or "" for t in x.iter(qn("w:t")))


def replace(x, s):
    t = list(x.iter(qn("w:t")))
    t[0].text = s
    for v in t[1:]:
        v.text = ""


def results(instr):
    return instr.getparent().xpath("following::w:t[1]")[0]


def fields(r):
    body = r.doc.element.body
    keys = {}
    r.count = Counter()
    for x in body.xpath(".//w:p"):
        for instr in x.xpath(".//w:instrText"):
            cmd = instr.text.split()
            if cmd[0] == "SEQ":
                group = cmd[1]
                r.count[group] += 1
                key = next(
                    t
                    for t in x.xpath("./w:bookmarkStart/@w:name")
                    if t.startswith(group)
                )
                keys[key] = r.count[group]
                results(instr).text = str(keys[key])
    for instr in body.xpath(".//w:instrText"):
        cmd = instr.text.split()
        if cmd[0] == "REF":
            results(instr).text = str(keys[cmd[1]])


def contents(r):
    body = r.doc.element.body
    sdt = body.xpath("./w:sdt/w:sdtContent")[0]
    first = sdt[1]
    normal = sdt[2]
    sub = sdt[4]
    end = sdt[-1][-1]
    for v in list(sdt)[1:]:
        sdt.remove(v)
    r.toc = []
    for x in body.xpath("./w:p"):
        keys = x.xpath("./w:bookmarkStart/@w:name")
        if not any(k.startswith("Chapter") for k in keys):
            continue
        key = next(k for k in keys if k.startswith("Chapter"))
        level = 2 if re.match(r"^\d+\.\d+", text(x)) else 1
        e = deepcopy(first if not r.toc else sub if level == 2 else normal)
        link = e.xpath("w:hyperlink")[0]
        link.set(qn("w:anchor"), key)
        link.xpath(".//w:instrText")[0].text = f" PAGEREF {key} \\h "
        e.xpath(".//w:t")[0].text = text(x)
        sdt.append(e)
        r.toc.append((key, text(x), 0, level))
    sdt[-1].append(deepcopy(end))


def assemble(src):
    d = Data()
    r = Report()
    r.doc = Document(src)
    r.doc.sections[0].different_first_page_header_footer = True
    body = r.doc.element.body
    original = list(body)

    def anchor(start):
        candidates = [
            x for x in original if x.tag == qn("w:p") and text(x).startswith(start)
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Проверьте редакцию H16-49. Неоднозначный абзац «{start}»"
            )
        return candidates[0]

    def insert(before, fn):
        last = body[-2]
        fn(r, d)
        for v in list(body)[body.index(last) + 1 : -1]:
            before.addprevious(v)

    def page(x):
        Paragraph(x, r.doc).paragraph_format.page_break_before = True

    r.count.update(Equation=1000, Table=1000, Figure=1000)
    r.bookmark = max(int(x) for x in body.xpath(".//w:bookmarkStart/@w:id"))
    r.toc = [None] * 1000
    insert(anchor("Потери в механической"), additions.cycle_inputs)
    body.remove(anchor("Для расчёта с переменной теплоёмкостью решаем"))
    insert(anchor("Удельную работу компрессора"), additions.compression)
    replace(
        anchor("Мощность, которую потребляет компрессор"),
        "Расход воздуха определим из баланса мощности в подразделе 1.4. При полученном расходе мощность компрессора до отбора воздуха равна",
    )
    insert(anchor("1.3 Камера сгорания"), additions.cycle_enthalpy)
    nozzle = anchor("1.4 Выходное сопло")
    insert(nozzle, additions.turbine_cycle)
    replace(nozzle, "1.5 Выходное сопло и параметры по тракту")
    body.remove(anchor("После расширения до атмосферного"))
    stations = anchor("В таблице 2 звёздочкой")
    insert(stations, additions.jet)
    Paragraph(stations, r.doc).paragraph_format.page_break_before = False
    insert(anchor("2 Выбор параметров турбины"), additions.economy)
    # The author removed the figure and the references to several sections.
    obsolete = anchor("Меридиональное сечение проточной части показано")
    if "Figure1" not in body.xpath(".//w:bookmarkStart/@w:name"):
        body.remove(obsolete)
    replace(anchor("7.1 Центробежная"), "7.1 Геометрия сечений и нагрузка на перо")
    start = anchor("Определим угловую скорость ротора")
    insert(start, additions.blade)
    page(start)
    insert(anchor("7.3 Нагрузка на обод"), additions.bending)
    replace(
        anchor("7.4 Напряжения в дисках"), "7.4 Расчёт диска РК2 методом двух расчётов"
    )
    body.remove(anchor("Диск заменяем системой кольцевых"))
    insert(anchor("На рисунке 5 сопоставлены"), additions.disk)
    replace(
        anchor("7.5 Длительная прочность"),
        "7.5 Длительная прочность по Ларсону — Миллеру",
    )
    scaled = anchor("Для обода первого диска вычисляем")
    insert(scaled, additions.life)
    page(scaled)
    replace(
        scaled,
        "Для сопоставления с таблицей выразим параметр Ларсона — Миллера обода РК1 в том же масштабе.",
    )
    replace(
        anchor("6. Исходные данные и расчётные ведомости"),
        "6. Расчёт турбины H16-49. Расчётный блокнот Turbine-H16.ipynb, разд. 6–7. Ведомости геометрии профилей, напряжений в перьях и дисках, длительной прочности ЖС6К. Материалы курсового проекта, 2026.",
    )
    Paragraph(anchor("1.2 Сжатие"), r.doc).paragraph_format.page_break_before = False
    # Keep one number for a multi-line substitution, breaking at an operator.
    for p in list(r.doc.paragraphs):
        if p._p in original or p.style.name != "РПЗ Уравнение":
            continue
        if p.paragraph_format.space_before is None:
            p.paragraph_format.space_before = Pt(14)
        if p.paragraph_format.space_after is None:
            p.paragraph_format.space_after = Pt(14)
        eq = p._p.xpath("./m:oMath")[0]
        if not p._p.xpath(".//w:instrText") or not p._p.xpath(
            './m:oMath/m:r[1]/m:t[text()="="]'
        ):
            continue
        prev = p._p.getprevious()
        key = "".join(prev.xpath("./m:oMath//m:t/text()")).split("=")[0]
        marker = {
            "Φ(Tк)": ("+", -1),
            "C1": ("+", 0),
            "C2": ("·", -1),
            "σtI": ("−", -1),
            "σt2": ("+", 0),
        }.get(key)
        if marker:
            sign, which = marker
            ops = [
                v for v in eq if v.tag == qn("m:r") and v.find(qn("m:t")).text == sign
            ]
            idx = eq.index(ops[which])
            line = p.insert_paragraph_before(style=p.style)
            line.paragraph_format.space_before = Pt(0)
            line.paragraph_format.space_after = Pt(5)
            line.add_run("\t")
            math(line, *list(eq)[:idx], math_run(sign if sign != "·" else "×"))
            if sign == "·":
                eq[0].find(qn("m:t")).text = "×"
    return r


def insert_choice(r, d):
    body = r.doc.element.body
    chapter = next(
        p for p in r.doc.paragraphs if p.text.startswith("2 Выбор параметров турбины")
    )
    previous = next(
        (p for p in r.doc.paragraphs if p.text.startswith("1.7 " + cycle_choice.TITLE)),
        None,
    )
    if previous:
        for x in list(body)[body.index(previous._p) : body.index(chapter._p)]:
            body.remove(x)
        # Do not keep obsolete plots in the DOCX package on repeated builds.
        used = set(body.xpath(".//@r:embed|.//@r:id"))
        for rel in list(r.doc.part.rels.values()):
            if rel.reltype.endswith("/image") and rel.rId not in used:
                r.doc.part.drop_rel(rel.rId)
    for p in r.doc.paragraphs:
        if p.text.startswith(
            (
                "Расчёт повторяем при других значениях πк.",
                "Полученные расходы и параметры газа перед СА1",
            )
        ):
            replace(
                p._p,
                "При πк = 5 результаты расчёта цикла согласованы с расчётом обеих ступеней. Чтобы оценить влияние πк на расход воздуха и топлива, рассмотрим более широкий диапазон степеней повышения давления.",
            )
        if p.text.startswith("Сначала определяем параметры цикла"):
            replace(
                p._p,
                text(p._p).replace(
                    "Сначала определяем параметры цикла по пособию [1].",
                    "Сначала рассчитываем цикл при нескольких степенях повышения давления и по расходам воздуха и топлива выбираем вариант [1].",
                ),
            )
        elif p.text.startswith("Давление на выходе из компрессора определяем"):
            replace(
                p._p,
                "Давление за компрессором определяем для одного из вариантов ряда при πк = 5. Сравнение вариантов приведено в подразделе 1.7.",
            )
        elif (
            p.text.startswith(
                "Для турбовинтового двигателя с центробежным компрессором рассчитана"
            )
            and "выбрано πк" not in p.text
        ):
            replace(
                p._p,
                text(p._p).replace(
                    "При расходе воздуха",
                    "По результатам вариантного расчёта выбрано πк = 5. При расходе воздуха",
                ),
            )
        elif p.text.startswith("6. Расчёт турбины H16-49"):
            replace(
                p._p,
                "6. Расчёт цикла и турбины H16-49. Turbinis-Cycle_1CBK.ipynb, разд. 3–5.1 (сетка и порядок сравнения вариантов). Turbine-H16.ipynb, расчёт ступеней и прочности. Ведомости параметров цикла, геометрии профилей и напряжений. Материалы курсового проекта, 2026.",
            )
        for t in p._p.xpath("./w:r/w:t"):
            if t.text and "приведены коэффициенты для расчёта цикла" in t.text:
                t.text = " приведены общие для всех вариантов коэффициенты [1, с. 6–9, 21–25]."
    r.bookmark = max(int(x) for x in body.xpath(".//w:bookmarkStart/@w:id"))
    r.count = Counter(Equation=2000, Table=2000, Figure=2000)
    r.toc = [None] * 2000
    last = body[-2]
    cycle_choice.add(r, d)
    for v in list(body)[body.index(last) + 1 : -1]:
        chapter._p.addprevious(v)
    contents(r)
    fields(r)
    return r


def render_file(docx):
    subprocess.run(
        [
            "soffice",
            "-env:UserInstallation=" + (docx.parent / "profile").resolve().as_uri(),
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
    pages = (
        subprocess.check_output(
            ["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8"
        )
        .rstrip()
        .split("\f")
    )
    return pdf, pages


def update(r, pages):
    def norm(s):
        return "".join(s.lower().split())

    b = r.doc.element.body
    r.page = len(pages)
    toc = []
    for key, title, _, level in r.toc:
        candidates = [
            i for i, t in enumerate(pages, 1) if i > 3 and norm(title) in norm(t)
        ]
        if not candidates:
            raise ValueError(title)
        toc.append((key, title, candidates[0], level))
    r.toc = toc
    numbers = {k: n for k, _, n, _ in toc}
    for v in b.xpath(".//w:instrText"):
        cmd = v.text.split()
        if cmd[0] == "PAGEREF":
            results(v).text = str(numbers[cmd[1]])
        elif cmd[0] == "NUMPAGES":
            results(v).text = str(r.page)


def remove_definitions(r):
    """Leave the mathematical objects, captions and discussion intact."""
    main = False
    for p in list(r.doc.paragraphs):
        if p.text.startswith("1 Расчёт термодинамического"):
            main = True
        if p.text == "ЗАКЛЮЧЕНИЕ":
            main = False
        if not main:
            continue
        name = p.style.name
        if name == "РПЗ Определение":
            p._p.getparent().remove(p._p)
            continue
        if name == "РПЗ Уравнение" and p._p.xpath(".//w:instrText"):
            p.paragraph_format.keep_with_next = False
            last = p._p.xpath(".//m:t")[-1]
            if last.text.endswith(","):
                last.text = last.text[:-1] + "."
        if name in ("РПЗ Текст", "РПЗ Строка", "РПЗ Раздел 2"):
            p.paragraph_format.page_break_before = p.text.startswith(
                (
                    "Для сопоставления ступеней модули",
                    "1.7 " + cycle_choice.TITLE,
                    cycle_choice.CHART_INTRO.split("@")[0],
                )
            )
        if name == "РПЗ Строка":
            p.paragraph_format.keep_with_next = True
    for t in r.doc.tables[2:]:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def generate(src=OUTPUT):
    names = ["с расшифровками", "без расшифровок"]
    targets = [OUTPUT.with_stem(OUTPUT.stem + " — " + name) for name in names]
    if Path(src).resolve() in [p.resolve() for p in targets]:
        raise ValueError("Исходный файл должен отличаться от результата")
    if (
        src == OUTPUT
        and targets[0].exists()
        and (
            not OUTPUT.exists()
            or not Document(OUTPUT).element.body.xpath("./w:sdt/w:sdtContent")
        )
    ):
        # При удалении исходника сохраняем правки в полной редакции и обновляем §1.7.
        r = Report()
        r.doc = Document(targets[0])
    else:
        r = assemble(src)
    insert_choice(r, Data())
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        pairs = []
        for i, dest in enumerate(targets):
            if i:
                remove_definitions(r)
            docx = Path(tmp) / dest.name
            r.doc.save(docx)
            verify_fields(docx)
            _, pages = render_file(docx)
            update(r, pages)
            r.doc.save(docx)
            verify_fields(docx)
            pdf, pages = render_file(docx)
            verify_pdf(pdf, r, contents_page=3)
            pairs.extend([(pdf, EXPORT / "PDF" / "Основной" / pdf.name), (docx, dest)])
            print(dest, r.page, dict(r.count))
        png = Path(tmp) / "cycle_1cbk_pi.png"
        png.write_bytes(r.cycle_plot.getvalue())
        pairs.append((png, EXPORT / "PNG" / png.name))
        csv = Path(tmp) / "cycle_1cbk_pi.csv"
        r.cycle_data.to_csv(csv, encoding="utf-8-sig", float_format="%.13g")
        pairs.append((csv, EXPORT / "CSV" / csv.name))
        for path, dest in pairs:
            path.replace(dest)
