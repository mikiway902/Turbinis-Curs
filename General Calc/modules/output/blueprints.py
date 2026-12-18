"""Комплект для печати из авторских PDF и точные копии исходников КОМПАС."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfReader, PdfWriter

from ..blueprints import MODELS, SHEETS, protected

COMBINED = Path("PDF/Основной/Итоговые чертежи H16-49.pdf")


def publish(root):
    """Брать только выбранные листы. Вторая страница продольника устарела."""
    root = Path(root).resolve()
    if protected(root):
        raise ValueError("Экспорт внутрь blueprints запрещён")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        combined = PdfWriter()
        for source in MODELS:
            target = stage / "M3D/Final" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        for i, (key, title, source, pdf, page_number) in enumerate(SHEETS, 1):
            target = stage / "CDW/Final" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            reader = PdfReader(pdf)
            page = reader.pages[page_number - 1]
            box = page.mediabox
            if abs(float(box.width) - 2384) > 6 or abs(float(box.height) - 1684) > 6:
                raise ValueError(f"{pdf} · ожидался альбомный формат А1")
            combined.add_page(page)
            combined.add_outline_item(f"{i}. {title}", i - 1)
            sheet = stage / "PDF/Основной/Final" / f"{key}.pdf"
            sheet.parent.mkdir(parents=True, exist_ok=True)
            if len(reader.pages) == 1:
                shutil.copyfile(pdf, sheet)
            else:
                single = PdfWriter()
                single.add_page(page)
                single.write(sheet)
        combined.write(stage / COMBINED)
        previews = stage / "PNG/Final"
        previews.mkdir(parents=True)
        for i, (key, *_) in enumerate(SHEETS, 1):
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(i),
                    "-singlefile",
                    "-scale-to",
                    "3200",
                    "-png",
                    str(stage / COMBINED),
                    str(previews / key),
                ],
                check=True,
                capture_output=True,
            )
        for path in stage.rglob("*"):
            if path.is_file():
                dest = root / path.relative_to(stage)
                if protected(dest.parent) or protected(dest):
                    raise ValueError(f"Защищённый путь {dest}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.is_file() or path.read_bytes() != dest.read_bytes():
                    path.replace(dest)
