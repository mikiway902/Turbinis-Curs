# Двухступенчатая турбина · H16-49

**Основной вариант проекта** — два открытых блиска с радиальным зазором 0,25 мм. Выбранные профили, углы и размеры зафиксированы для пяти сечений каждого венца. Расчёт даёт **110 кВт после редуктора и полный КПД 89,557 %** при 49 000 об/мин и наружном диаметре 162 мм.

[Выполненный расчёт](<General Calc/Turbine-H16.ipynb>) · [Обзор](<General Calc/export/HTML/index.html>) · [Указатель файлов](<General Calc/export/MD/README.md>) · [Комплект экспорта ZIP](<General Calc/export/ZIP/Турбина H16-49.zip>)

| Параметр | Ступень 1 | Ступень 2 |
|---|---:|---:|
| Число лопаток СА / РК | 21 / 29 | 30 / 41 |
| Угол α₁ от окружного направления, постоянный по высоте | 9,122° | 17,321° |
| Высота пера РК на входе → на выходе, мм | 16,05 → 16,30 | 16,75 → 17,15 |
| Площадь пера у втулки / в середине / на периферии, мм² | 74,89 / 56,17 / 37,44 | 47,66 / 35,75 / 23,83 |
| Теплоперепад H₀, кДж/кг | 246,53 | 215,14 |

[Техническое задание H16-49](<General Calc/docs/project/SPEC.md>) · [РПЗ в Word](<General Calc/export/DOCX/РПЗ H16-49.docx>) · [Контрольный PDF](<General Calc/export/PDF/Основной/РПЗ H16-49.pdf>) · [Генератор записки](<General Calc/rpz/README.md>)

## Итоговые чертежи

**[Четыре листа А1 в одном PDF](<General Calc/export/PDF/Основной/Итоговые чертежи H16-49.pdf>)** · [Исходники КОМПАС в Final](<General Calc/new blueprints/Final/>)

| 1. Лопатки второй ступени · [CDW](<General Calc/new blueprints/Final/Лопатки 0.75.cdw>) | 2. Блиск РК2 · [CDW](<General Calc/new blueprints/Final/Блиск РК2 0.75.cdw>) |
|:---:|:---:|
| ![Профили СА2 и РК2 и треугольники скоростей](<General Calc/export/PNG/Final/blades.png>) | ![Осевое сечение блиска, вид спереди и сечения пера](<General Calc/export/PNG/Final/blisk.png>) |
| **3. Продольный разрез** | **4. Поперечный разрез** |
| ![Продольный разрез турбины и выносные элементы А–Г](<General Calc/export/PNG/Final/longitudinal.png>) | ![Поперечный разрез турбины и сечения узлов](<General Calc/export/PNG/Final/transverse.png>) |

Оба разреза находятся в [одном файле КОМПАС](<General Calc/new blueprints/Final/Продольник 0.75.cdw>). На первом листе — продольный разрез, на втором — поперечный.

## Расчётные чертежи и таблицы

- [Лопатки первой ступени](<General Calc/export/CDW/Лопатки — ступень 1.cdw>) · [Все 20 сечений](<General Calc/export/CDW/Все сечения.cdw>) · [Проточная часть](<General Calc/export/CDW/Проточная часть.cdw>)
- [Листы 1:1](<General Calc/export/PDF/1TO1/course_drawings_1TO1.pdf>) · [Чертежи для измерений](<General Calc/export/DXF/1TO1/Детали/>)
- [Углы и хорды в Excel](<General Calc/export/XLSX/outputs/H16-49/Углы и хорды турбины.xlsx>) · [Установочные параметры и толщины](<General Calc/export/CSV/sections_cad.csv>) · [Проверка совпадения с выбранными профилями](<General Calc/export/CSV/independent_checks.csv>)

## Что проверено

[Высоты, их рост и закон α₁ = const](<General Calc/export/CSV/project_checks.csv>) и [отношение площадей 2:1, кромки](<General Calc/export/CSV/rotor_taper.csv>) проверены до округления. Для повторного построения используются [входные параметры Виноградова](<General Calc/Виноградов/Параметры профилей.csv>) и [контрольная геометрия H16-49](<General Calc/Виноградов/Контроль H16-49.csv>).

Заданные 110 кВт после редуктора получены при номинальной частоте 49 000 об/мин. КПД получен с принятыми φ = 0,97 и ψ = 0,96. По [Ларсону — Миллеру](<General Calc/docs/project/BLISK_REVIEW.md>) при принятой температуре обода РК1 запас с изгибом у корня пера равен 1,963, на ободе 1,158 при цели 1,20. РК2 выходит за область данных по температуре. Подтверждения ресурса 1 000 ч нет.

## Повторный запуск

Из папки `General Calc` выполните все ячейки [ноутбука](<General Calc/Turbine-H16.ipynb>) по порядку. [Подготовка среды и состав выгрузки](<General Calc/docs/project/architecture.md>) · [Модули и тесты](<General Calc/modules/README.md>) · [Задание](<General Calc/docs/project/SPEC.md>) · [Документация](<General Calc/docs/README.md>).

[Прежние варианты](OLD/README.md) сохранены отдельно. Комплект до утверждения H16-49 находится в [OLD/5 attempt](<OLD/5 attempt/>). Ручные чертежи и модель в [blueprints](<General Calc/blueprints/>) исключены из генерации и архивации.
