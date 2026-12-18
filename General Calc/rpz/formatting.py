"""Word styles, cached Word fields and a paginated calculation report."""

from collections import Counter
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.text import WD_TAB_ALIGNMENT as Tab
from docx.enum.text import WD_TAB_LEADER
from docx.shared import Mm, Pt, RGBColor
from docx.text.paragraph import Paragraph

from .config import COVER, EXPORT
from .equations import expression, field, math, node, symbol


def style(
    doc,
    name,
    align=A.LEFT,
    indent=0,
    size=14,
    line=1.5,
    before=0,
    after=0,
    bold=False,
    keep=False,
):
    s = doc.styles.add_style("РПЗ " + name, WD_STYLE_TYPE.PARAGRAPH)
    s.base_style = doc.styles["Normal"]
    s.font.name = "Times New Roman"
    s.font.size = Pt(size)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.font.bold, s.font.italic = bold, False
    f = s.paragraph_format
    f.alignment, f.first_line_indent = align, Mm(indent)
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing, f.keep_with_next = line, keep
    f.widow_control = True
    return s


def marker(p, kind, instr=None):
    p.add_run()._r.append(node("w:fldChar", **{"w:fldCharType": kind}))
    if instr:
        a = node("w:instrText", **{"xml:space": "preserve"})
        a.text = " " + instr + " "
        p.add_run()._r.append(a)


class Report:
    def __init__(self):
        d = self.doc = Document(Path(__file__).with_name("forms.docx"))
        self.total = None
        for t in d.element.body.xpath(".//w:t"):
            if t.text == "{total}":
                self.total = t
            else:
                t.text = t.text.format(**COVER)
        from datetime import datetime, timezone

        d.core_properties.created = d.core_properties.modified = datetime.now(
            timezone.utc  # noqa: UP017 — поддержка Python 3.10
        )
        d.core_properties.revision = 1
        d.core_properties.author = COVER["student"]
        d.core_properties.title = (
            "Проектирование двухступенчатой осевой турбины турбовинтового двигателя"
        )
        d.core_properties.subject = "Курсовой проект. Лопаточные машины. Часть 2"
        section = d.add_section()
        section.different_first_page_header_footer = False
        for e in section._sectPr.xpath("./w:pgNumType"):
            section._sectPr.remove(e)
        section.right_margin = Mm(15)
        section.footer_distance = Mm(10)
        section.footer.is_linked_to_previous = False
        style(d, "Номер", A.CENTER, size=12, line=1)
        p = section.footer.paragraphs[0]
        p.style = "РПЗ Номер"
        field(p, "PAGE", 3)
        style(d, "Текст", A.JUSTIFY, 12.5)
        style(d, "Строка", A.LEFT)
        style(d, "Центр", A.CENTER, after=8)
        style(d, "Заголовок", A.CENTER, after=12, bold=True, keep=True)
        for level in [1, 2]:
            s = style(
                d, "Раздел " + str(level), A.LEFT, 12.5, after=10, bold=True, keep=True
            )
            s.element.get_or_add_pPr().append(
                node("w:outlineLvl", **{"w:val": level - 1})
            )
        style(d, "Таблица", line=1, before=8, after=6, keep=True)
        style(d, "Ячейка", A.CENTER, size=12, line=1, before=4, after=4)
        style(d, "Иллюстрация", A.CENTER, line=1, before=8, keep=True)
        style(d, "Рисунок", A.CENTER, line=1, before=6, after=10)
        style(d, "Определение", indent=12.5).paragraph_format.tab_stops.add_tab_stop(
            Mm(25)
        )
        f = style(
            d, "Уравнение", size=13, line=1, before=24, after=24, keep=True
        ).paragraph_format
        f.tab_stops.add_tab_stop(Mm(82.5), Tab.CENTER)
        f.tab_stops.add_tab_stop(Mm(165), Tab.RIGHT)
        f = style(d, "Содержание", size=13, line=1, after=1).paragraph_format
        f.tab_stops.add_tab_stop(Mm(164), Tab.RIGHT, WD_TAB_LEADER.DOTS)
        self.app = ""
        # Word uses these template styles when a reader refreshes the TOC.
        from copy import deepcopy

        for level in (1, 2):
            target = d.styles[f"toc {level}"]
            for attr in ["pPr", "rPr"]:
                child = getattr(target.element, attr)
                if child is not None:
                    target.element.remove(child)
                target.element.append(
                    deepcopy(getattr(d.styles["РПЗ Содержание"].element, attr))
                )
            if level == 2:
                target.paragraph_format.left_indent = Mm(6)
        self.page = 3
        self.toc = []
        self.count = Counter()
        self.pending = False
        self.keys = {}
        self.bookmark = 0

    def new(self):
        if self.pending:
            raise ValueError("Пустой лист")
        self.page += 1
        self.pending = True

    def p(self, text="", kind="Текст"):
        p = self.doc.add_paragraph(style="РПЗ " + kind)
        if self.pending:
            p.paragraph_format.page_break_before = True
            self.pending = False
        if text:
            p.add_run(text)
        return p

    def mark(self, p, key, insert):
        self.bookmark += 1
        p._p.append(node("w:bookmarkStart", **{"w:id": self.bookmark, "w:name": key}))
        insert()
        p._p.append(node("w:bookmarkEnd", **{"w:id": self.bookmark}))

    def title(self, text, level=0, include=True, new=True):
        if new:
            self.new()
        p = self.p("", f"Раздел {level}" if level else "Заголовок")
        if include:
            if not level:
                p._p.get_or_add_pPr().append(node("w:outlineLvl", **{"w:val": 0}))
            key = f"Chapter{len(self.toc) + 1}"
            self.toc.append((key, text, self.page, level))
            self.mark(p, key, lambda: p.add_run(text))
        else:
            p.add_run(text)

    def sequence(self, group):
        return group + {"": "", "А": "AppA", "Б": "AppB"}[self.app]

    def number(self, p, group):
        group = self.sequence(group)
        if self.app:
            p.add_run(self.app + ".")
        self.count[group] += 1
        key = group + str(self.count[group])
        self.keys[key] = self.count[group]
        self.mark(
            p, key, lambda: field(p, "SEQ " + group + " \\* ARABIC", self.keys[key])
        )
        return key

    def ref(self, p, key):
        field(p, f"REF {key} \\h", self.keys[key])

    def intro(self, text, group):
        p = self.p()
        p.paragraph_format.keep_with_next = True
        group = self.sequence(group)
        for i, chunk in enumerate(text.split("@")):
            if i and self.app:
                p.add_run(self.app + ".")
            if i:
                field(
                    p, f"REF {group}{self.count[group] + 1} \\h", self.count[group] + 1
                )
            p.add_run(chunk)
        if "@" not in text:
            raise ValueError(text)

    def table(self, intro, name, heads, widths, rows, left=(0,), size=12):
        self.intro(intro, "Table")
        p = self.p("Таблица ", "Таблица")
        self.number(p, "Table")
        p.add_run(" — " + name)
        t = self.doc.add_table(rows=0, cols=len(widths))
        t.autofit = False
        for c, w in zip(t.columns, widths):
            c.width = Mm(164.8 * w / sum(widths))
        border = node("w:tblBorders")
        for side in ["top", "bottom", "left", "right", "insideH", "insideV"]:
            border.append(
                node(
                    "w:" + side, **{"w:val": "single", "w:sz": "5", "w:color": "000000"}
                )
            )
        t._tbl.tblPr.append(border)
        for j, row in enumerate([heads, *rows]):
            tr = t.add_row()
            pr = tr._tr.get_or_add_trPr()
            pr.append(node("w:cantSplit"))
            if not j:
                pr.append(node("w:tblHeader"))
            for i, (c, v) in enumerate(zip(tr.cells, row, strict=True)):
                c.width = t.columns[i].width
                c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p = c.paragraphs[0]
                p.style = "РПЗ Ячейка"
                if i in left and j:
                    p.alignment = A.LEFT
                if size < 12:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = (
                        Pt(2 if self.app else 3)
                    )
                p.add_run(str(v)).font.size = Pt(size)
                if not j:
                    p.paragraph_format.keep_with_next = True

    def fig(self, intro, name, filename, width=163):
        self.intro(intro, "Figure")
        self.p("", "Иллюстрация").add_run().add_picture(
            str(EXPORT / "PNG" / (filename + ".png"))
            if isinstance(filename, str)
            else filename,
            width=Mm(width),
        )
        p = self.p("Рисунок ", "Рисунок")
        self.number(p, "Figure")
        p.add_run(" — " + name)

    def eq(self, intro, key, expr, values, expected, digits, unit, split=False):
        self.p(intro).paragraph_format.keep_with_next = True
        lines, defs = expression(key, expr, values, expected, digits, unit, split)
        for i, parts in enumerate(lines):
            p = self.p("", "Уравнение")
            if i:
                p.paragraph_format.space_before = Pt(0)
            p.add_run("\t")
            math(p, *parts)
            if i == len(lines) - 1:
                p.add_run("\t(")
                label = self.number(p, "Equation")
                p.add_run(")")
            else:
                p.paragraph_format.space_after = Pt(5)
        for i, (name, desc) in enumerate(defs.items()):
            p = self.p("где\t" if not i else "\t", "Определение")
            p.paragraph_format.keep_with_next = i < len(defs) - 1
            math(p, symbol(name))
            p.add_run(" — " + desc + ("." if i == len(defs) - 1 else ","))
        return label

    def by_formula(self, key, text):
        p = self.p("По формуле (")
        self.ref(p, key)
        p.add_run(") " + text)

    def finish(self, sources, apps):
        # Keep the underlined result run in the university form.
        original = self.total.getparent()
        p = Paragraph(original.getparent(), self.doc)
        after = list(p._p)[list(p._p).index(original) + 1 :]
        marker(p, "begin", "NUMPAGES")
        marker(p, "separate")
        self.total.text = str(self.page)
        p._p.append(original)
        marker(p, "end")
        p._p.extend(after)
        field(self.summary, "NUMPAGES", self.page)
        self.summary.add_run(
            f" с., {self.count['Figure']} рис., {sum(n for k, n in self.count.items() if k.startswith('Table'))} табл., "
            f"{sources} источников, {apps} прил."
        )
        for i, (key, text, page, level) in enumerate(self.toc):
            p = self.p("", "Содержание")
            self.toc_anchor._p.addprevious(p._p)
            if i == 0:
                marker(p, "begin", r"TOC \u \h \z")
                marker(p, "separate")
            if level == 2:
                p.paragraph_format.left_indent = Mm(6)
            p.add_run(text + "\t")
            field(p, f"PAGEREF {key} \\h", page)
            if i == len(self.toc) - 1:
                marker(p, "end")
