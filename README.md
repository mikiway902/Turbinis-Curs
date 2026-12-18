# Двухступенчатая турбина · H16-49

**Основной вариант проекта** — два открытых блиска с радиальным зазором 0,25 мм. Выбранные профили, углы и размеры зафиксированы для пяти сечений каждого венца. Расчёт даёт **110 кВт после редуктора и полный КПД 89,557 %** при 49 000 об/мин и наружном диаметре 162 мм.

**[Скачать четыре листа А1 одним PDF](<General Calc/export/PDF/Основной/Итоговые чертежи H16-49.pdf>)** · [Полный комплект ZIP](<General Calc/export/ZIP/Турбина H16-49.zip>) · [Обзор](<General Calc/export/HTML/index.html>) · [Указатель файлов](<General Calc/export/MD/README.md>)

## Основные чертежи и модели КОМПАС

Исходники находятся в [new blueprints](<General Calc/new blueprints/>). В таблице приведены выбранные редакции каждого листа. Для печати используйте общий PDF или отдельные листы А1.

| Лист | Чертёж | КОМПАС | Печать |
|---:|---|---|---|
| 1 | Лопатки второй ступени | [CDW](<General Calc/new blueprints/Лопатки 0.75.cdw>) | [PDF](<General Calc/export/PDF/Основной/Final/blades.pdf>) |
| 2 | Блиск РК2 | [CDW](<General Calc/new blueprints/Блиск РК2 0.75.cdw>) | [PDF](<General Calc/export/PDF/Основной/Final/blisk.pdf>) |
| 3 | Продольный разрез | [CDW](<General Calc/new blueprints/Final/Продольник 0.75 разрушенный.cdw>) | [PDF](<General Calc/export/PDF/Основной/Final/longitudinal.pdf>) |
| 4 | Поперечный разрез | [CDW](<General Calc/new blueprints/Final/Pdf/lastest/Курсовой проект - Поперечный разрез.cdw>) | [PDF](<General Calc/export/PDF/Основной/Final/transverse.pdf>) |

**Модели** · [Блиск РК2](<General Calc/new blueprints/Блиск РК2.m3d>) · [Спрямляющий аппарат](<General Calc/new blueprints/Спрямляющий аппарат.m3d>)

Для листа 3 взята первая страница продольника. Лист 4 взят из отдельного поперечного разреза в [Final/Pdf/lastest](<General Calc/new blueprints/Final/Pdf/lastest/>). Вторая страница продольника содержит предыдущий вариант поперечного разреза.

| 1. Лопатки второй ступени | 2. Блиск РК2 |
|:---:|:---:|
| ![Профили СА2 и РК2 и треугольники скоростей](<General Calc/export/PNG/Final/blades.png>) | ![Осевое сечение блиска, вид спереди и сечения пера](<General Calc/export/PNG/Final/blisk.png>) |
| **3. Продольный разрез** | **4. Поперечный разрез** |
| ![Продольный разрез турбины](<General Calc/export/PNG/Final/longitudinal.png>) | ![Поперечный разрез турбины](<General Calc/export/PNG/Final/transverse.png>) |

## Расчётно-пояснительная записка

| Вариант | Word | PDF |
|---|---|---|
| С расшифровками обозначений | [DOCX](<General Calc/export/DOCX/РПЗ H16-49 — с расшифровками.docx>) | [76 страниц](<General Calc/export/PDF/Основной/РПЗ H16-49 — с расшифровками.pdf>) |
| Без расшифровок | [DOCX](<General Calc/export/DOCX/РПЗ H16-49 — без расшифровок.docx>) | [58 страниц](<General Calc/export/PDF/Основной/РПЗ H16-49 — без расшифровок.pdf>) |

[Техническое задание](<General Calc/docs/project/SPEC.md>) · [Генератор РПЗ](<General Calc/rpz/README.md>) · [Расчёт в Jupyter](<General Calc/Turbine-H16.ipynb>)

## Параметры турбины

В подразделе 1.7 приведён [общий график расходов](<General Calc/export/PNG/cycle_1cbk_pi.png>) для [421 значения πк от 3 до 24](<General Calc/export/CSV/cycle_1cbk_pi.csv>). Для выбранной компоновки принято πк = 5. Расход воздуха составляет 0,59726 кг/с, удельный расход топлива — 0,414971 кг/(кВт·ч).

| Параметр | Ступень 1 | Ступень 2 |
|---|---:|---:|
| Число лопаток СА / РК | 21 / 29 | 30 / 41 |
| Угол α₁ от окружного направления, постоянный по высоте | 9,122° | 17,321° |
| Высота пера РК на входе → на выходе, мм | 16,05 → 16,30 | 16,75 → 17,15 |
| Площадь пера у втулки / в середине / на периферии, мм² | 74,89 / 56,17 / 37,44 | 47,66 / 35,75 / 23,83 |
| Теплоперепад H₀, кДж/кг | 246,53 | 215,14 |

## Расчётные чертежи и таблицы

- [Лопатки первой ступени](<General Calc/export/CDW/Лопатки — ступень 1.cdw>) · [Все 20 сечений](<General Calc/export/CDW/Все сечения.cdw>) · [Проточная часть](<General Calc/export/CDW/Проточная часть.cdw>)
- [Листы 1:1](<General Calc/export/PDF/1TO1/course_drawings_1TO1.pdf>) · [Чертежи для измерений](<General Calc/export/DXF/1TO1/Детали/>)
- [Углы и хорды в Excel](<General Calc/export/XLSX/outputs/H16-49/Углы и хорды турбины.xlsx>) · [Установочные параметры и толщины](<General Calc/export/CSV/sections_cad.csv>) · [Проверка совпадения с выбранными профилями](<General Calc/export/CSV/independent_checks.csv>)

## Что проверено

[Высоты, их рост и закон α₁ = const](<General Calc/export/CSV/project_checks.csv>) и [отношение площадей 2:1, кромки](<General Calc/export/CSV/rotor_taper.csv>) проверены до округления. Для повторного построения используются [входные параметры Виноградова](<General Calc/Виноградов/Параметры профилей.csv>) и [контрольная геометрия H16-49](<General Calc/Виноградов/Контроль H16-49.csv>).

Заданные 110 кВт после редуктора получены при номинальной частоте 49 000 об/мин. КПД получен с принятыми φ = 0,97 и ψ = 0,96. По [Ларсону — Миллеру](<General Calc/docs/project/BLISK_REVIEW.md>) при принятой температуре обода РК1 запас с изгибом у корня пера равен 1,963, на ободе 1,158 при цели 1,20. РК2 выходит за область данных по температуре. Подтверждения ресурса 1 000 ч нет.

## Обновление комплекта

Для синхронизации чертежей, превью, указателя, HTML и ZIP по готовым файлам выполните из корня репозитория

```bash
cd "General Calc"
python -m modules.output.release
```

Команда читает ручные исходники из `new blueprints` и записывает результат в `export`. После правок в КОМПАС сначала сохраните соответствующие PDF. [Карта исходников](<General Calc/modules/blueprints.py>) определяет, какие файлы используются при сборке.

## Повторный запуск расчёта

Из папки `General Calc` выполните все ячейки [ноутбука](<General Calc/Turbine-H16.ipynb>) по порядку. [Подготовка среды и состав выгрузки](<General Calc/docs/project/architecture.md>) · [Модули и тесты](<General Calc/modules/README.md>) · [Задание](<General Calc/docs/project/SPEC.md>) · [Документация](<General Calc/docs/README.md>).

[Прежние варианты](OLD/README.md) сохранены отдельно. Комплект до утверждения H16-49 находится в [OLD/5 attempt](<OLD/5 attempt/>). Предыдущие исходники в [blueprints](<General Calc/blueprints/>) сохранены отдельно и не входят в комплект.
