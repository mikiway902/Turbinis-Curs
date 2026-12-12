# Литература по расчёту турбины

[Инструкция для ИИ](AGENTS.md) · [Сверка формул](review/formula-logic.md) · [Поиск по страницам](tools/read_literature.py)

## Книги

| Автор и тема | Оригинал | Текст по страницам | Сверка формул |
|---|---|---|---|
| [Михальцев и Моляков. Расчёт параметров цикла](books/cycle/) | [PDF](<books/cycle/Михальцев_В_Е_Расчет_параметров_цикла_при_проектировании_газотурбинных.pdf>) | [Markdown, 60 стр.](books/cycle/book.md) | [По страницам](books/cycle/formulas.md) |
| [Михальцев и Моляков. Теория и проектирование газовой турбины, ч. 1](books/turbine/) | [PDF](<books/turbine/Михальцев В.Е.Теория и проектирование газовой турбины,ч.1.pdf>) | [Markdown, 105 стр.](books/turbine/book.md) | [По страницам](books/turbine/formulas.md) |
| [Михальцев и Моляков. Теория и проектирование газовой турбины, ч. 2](books/turbine-part-2/) | [PDF](<books/turbine-part-2/Михальцев В.Е.Теория и проектирование газовой турбины.Ч.2. 2008г.pdf>) | Только PDF | — |
| [Виноградов. Проектирование лопаток турбин](books/vinogradov/) | [PDF](<books/vinogradov/Виноградов_Л_В_Автоматизированное_проектирование_лопаток_турбин.pdf>) | [Markdown, 88 стр.](books/vinogradov/book.md) | [По страницам](books/vinogradov/formulas.md) |

Папки книг с распознанным текстом содержат `book.md`, `formulas.md` и сканы `pages/pNNN/source.jpg`. Фрагменты для проверки отдельных формул хранятся в `evidence/`. Номер в имени папки соответствует странице PDF.

## Быстрый поиск

Команды выполняются из `General Calc/docs/Literature-results` с Python 3.10 или новее. Дополнительные библиотеки не нужны.

```bash
python3 tools/read_literature.py turbine --find 'arcsin(a/t)'
python3 tools/read_literature.py turbine --page 85 --record D1
python3 tools/read_literature.py cycle --page 57 --math
python3 tools/read_literature.py vinogradov --page 19
```

## Отчёты и исходные данные

- [Сводка математической проверки](review/formula-logic.md) объясняет, как читать статусы формул.
- [Отчёт о распознавании](review/recognition.md) содержит показатели по книгам и страницам.
- [Повторная сверка OCR](review/formula-audit.md) и [сравнение 45 фрагментов](review/formula-review-45.md) показывают историю исправлений.
- [Журнал JSON](review/formula-audit.json) содержит 3 763 записи. Относительные пути в нём отсчитываются от папки `review/`.

[Условия проекта](../project/SPEC.md) · [Расчёт на прочность](../УКР/) · [Пример курсача](<../Пример курсача/>)
