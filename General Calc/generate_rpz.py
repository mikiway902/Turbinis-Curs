"""Generate the editable H16-49 report from the current export without running CAD."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from rpz import sections
from rpz.config import EXPORT, OUTPUT
from rpz.data import Data
from rpz.formatting import Report
from rpz.verify import render, verify_fields


def build():
    d = Data()
    r = Report()
    for part in (
        sections.start,
        sections.cycle,
        sections.geometry,
        sections.stages,
        sections.radial,
        sections.profiles,
        sections.efficiency,
        sections.strength,
        sections.closing,
    ):
        part(r, d)
    r.finish(len(sections.SOURCES), 2)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Проверить в LibreOffice и сохранить контрольный PDF",
    )
    parser.add_argument(
        "--edited",
        nargs="?",
        const=OUTPUT,
        type=Path,
        help="Дополнить авторскую редакцию H16-49 и проверить отдельные DOCX и PDF",
    )
    args = parser.parse_args()
    if args.edited:
        from rpz.revision import generate

        return generate(args.edited)
    r = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        docx = Path(tmp) / OUTPUT.name
        r.doc.save(docx)
        verify_fields(docx)
        if args.pdf:
            pdf = render(docx, r)
            dest = EXPORT / "PDF" / "Основной" / pdf.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            pdf.replace(dest)
        docx.replace(OUTPUT)
    print(OUTPUT, r.page, "стр.", dict(r.count))


if __name__ == "__main__":
    main()
