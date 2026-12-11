"""Чтение Markdown-экспортов по номеру страницы PDF. Нужен только Python 3.10+."""

import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOKS = {
    "cycle": "mikhaltsev-cycle-parameters",
    "turbine": "mikhaltsev-gas-turbine-part-1",
    "vinogradov": "vinogradov-turbine-blades",
}


def pages(filename, prefix):
    text = (HERE / filename).read_text(encoding="utf-8")
    markers = list(re.finditer(rf'^<a id="{prefix}-(\d+)"></a>\s*$', text, re.M))
    result = {}
    for i, marker in enumerate(markers):
        number = int(marker[1])
        if number in result:
            raise ValueError(f"В {filename} повторяется якорь {prefix}-{number}")
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        result[number] = text[marker.end():end].strip()
    if not result:
        raise ValueError(f"В {filename} нет якорей {prefix}-N")
    return result


def find_text(book, phrase):
    # Не обрезаем формулы при чтении страниц. Здесь выводим только фрагмент для навигации.
    pattern = re.compile(re.escape(phrase), re.I)
    found = False
    for number, content in book.items():
        match = pattern.search(content)
        if match:
            start, end = max(0, match.start() - 55), match.end() + 85
            print(f"PDF {number}  {' '.join(content[start:end].split())}")
            found = True
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", choices=BOOKS)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--page", type=int, help="страница PDF, начиная с 1")
    target.add_argument("--find", help="фрагмент текста или LaTeX без учёта регистра")
    parser.add_argument("--record", help="добавить одну запись сверки, например D1")
    parser.add_argument("--math", action="store_true", help="добавить всю сверку страницы")
    args = parser.parse_args()
    if args.math and args.record is not None:
        parser.error("Выберите либо --math, либо --record")
    stem = BOOKS[args.book]
    book = pages(f"{stem}.md", "pdf")
    if args.find is not None:
        if args.math or args.record is not None:
            parser.error("Для сверки укажите --page")
        if not args.find.strip():
            parser.error("Укажите текст для поиска")
        if not find_text(book, args.find):
            parser.exit(1, "Совпадений в тексте книги нет. Попробуйте часть слова или соседнюю страницу.\n")
        return

    n = args.page
    if n not in book:
        parser.error(f"Нет страницы PDF {n}. В книге страницы {min(book)}–{max(book)}")
    print(f"{stem}.md#pdf-{n}\n\n{book[n]}")
    if not args.math and args.record is None:
        return
    filename = f"formula-math-{args.book}.md"
    checks = pages(filename, "math-pdf")
    if n not in checks:
        if args.record is not None:
            parser.error(f"Для PDF {n} нет таблицы сверки")
        print("\nОтдельной сверки для этой страницы нет. Смотрите скан и соседние страницы.")
        return
    print(f"\n{filename}#math-pdf-{n}\n")
    if args.record is None:
        print(checks[n])
        return
    row_id = args.record.strip().upper()
    rows = [s for s in checks[n].splitlines() if s.startswith(f"| {row_id} |")]
    if len(rows) != 1:
        parser.error(f"Проверьте код записи {row_id} на PDF {n} через --math")
    print(rows[0])


if __name__ == "__main__":
    main()
