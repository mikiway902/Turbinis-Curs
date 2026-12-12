# Модули расчёта турбины

В [ноутбуке](../TVD_1CBK_2st_10000h-General-changes-wide2.ipynb) задаются условия, выбирается вариант и выводятся результаты. Для запуска из папки расчёта или корня репозитория нужны соседние папки `modules` и `Виноградов`. После изменения Python-файлов перезапустите ядро и выполните все ячейки, чтобы не использовать ранее импортированный код. [Установка и запуск](../../README.md#запуск).

## Где что менять

| Задача | Код |
|---|---|
| Исходные параметры | §1 ноутбука, [config.py](config.py) и [reference.py](reference.py) для исходной геометрии сравнения |
| Сборка основного варианта | [design.py](design.py), [selection.py](selection.py), [cycle.py](thermo/cycle.py) и [gas.py](thermo/gas.py) |
| Построение решёток | [curves.py](geometry/curves.py), [vinogradov.py](geometry/vinogradov.py), [profiles.py](geometry/profiles.py), [cascade.py](geometry/cascade.py) |
| Потери, материалы, перо и диск | [losses.py](thermo/losses.py), [materials.py](mechanics/materials.py), [strength.py](mechanics/strength.py), [disks.py](mechanics/disks.py) |
| Ведомости, графики и независимая проверка | [reports.py](output/reports.py), [tables.py](output/tables.py), [exports.py](output/exports.py), [plots.py](output/plots.py), [checks.py](checks.py) |
| Профили, точки и листы DXF | [Геометрия](dxf/profiles.py), [координаты](dxf/coordinates.py), [лист А0](dxf/stage.py), [листы 1:1](dxf/unit.py) и [публикация комплекта](dxf/package.py) |
| Листы блиска и разрезов | [Общие данные](dxf/model.py), [блиск](dxf/blisk.py), [разрезы](dxf/assembly.py) |
| Чтение и измерение DXF | [Основные листы](dxf/checks.py) и [модели листов 1:1 и PDF](dxf/check_unit.py) |
| КОМПАС-3D | [Лист А1](kompas/blades.py), [таблица](kompas/table.py), [сеанс SDK](kompas/runtime.py), [запуск из Python](kompas/runner.py) |

В §1 ноутбука `PROFILE_INPUTS` задаёт путь к [таблице 20 сечений](<../Виноградов/Параметры профилей.csv>). Чтобы рассчитать другой набор параметров, укажите другой файл. После выполнения §1 можно вызвать расчёт из Python.

```python
import pandas as pd

from modules.design import calculate_design
from modules.output.tables import rk2_coordinates

parameters = pd.read_csv(PROFILE_INPUTS, encoding="utf-8-sig").set_index(["Венец", "Сечение"], verify_integrity=True)
result = calculate_design(search_settings, parameters, DESIGN_BLADE_COUNTS)
coordinates = rk2_coordinates(result.profiles)
```

`calculate_design` возвращает режим, канал, радиальные распределения, варианты подбора и профили с проверками. Расчёт прочности пера и диска остаётся отдельными шагами. В расчёте используются метры, в данных чертежей и таблице координат — миллиметры. Размерности параметров указаны в именах полей и заголовках ведомостей.

## Профили и углы

На кромках концы средней линии лежат на окружностях. Направления касательных задаются углами по металлу из `beta_in_metal` и `beta_out_metal` для обоих венцов. На листе они обозначены α₀л, α₁л для СА и β₁л, β₂л для РК. Хорда соединяет концы средней линии. В треугольниках применяются углы потока. См. [Виноградов, рис. 1.2, с. 7](../docs/Literature-results/books/vinogradov/book.md#pdf-7).

Числа лопаток в заголовках берутся из [ведомости профилей](../export/CSV/profile_checks.csv). Местная диффузорность сохраняется в этой ведомости в графе «Местное расширение». На чертежи её не выводим. Приведённая ширина канала учитывает высоту лопатки по [Михальцеву и Молякову, ч. 1, с. 83](../docs/Literature-results/books/turbine/book.md#pdf-84). В проекте Dр — максимум отношения приведённой ширины к её минимуму от входа до текущей точки. При Dр = 1 местного расширения нет. Например, Dр = 1,00047 означает расширение примерно на 0,047 %.

## Экспорт и проверка

В [DXF/1TO1/Детали](../export/DXF/1TO1/Детали/) остаются отдельные построения. Четыре листа 1:1 формируются в памяти для [печати](../export/PDF/1TO1/) и [просмотра](../export/JPEG/1TO1/). Для повторной сборки CDW генератор читает [пары профилей](../export/DXF/1TO1/Детали/stage2_profiles_channels.dxf), [размеры и окружности](../export/CSV/blade_dimensions.csv) и другие ведомости CSV.

Запускайте команды из `General Calc`. Первые две используют уже рассчитанные файлы из `export`. После изменения геометрии сначала выполните весь ноутбук.

```bash
python export_blades_cdw.py
python export_rk2_kompas_table.py "export/CSV/Координаты профиля РК2.csv" "export/TBL/Координаты профиля РК2.tbl"
python -m unittest discover -s tests -v
```

Для вызова из Python доступны `modules.kompas.export_blades(root)` и `modules.kompas.export_table(csv_path, target)`. SDK загружается в отдельном процессе. В Linux каталог `Bin` определяется в `/opt/ascon` или задаётся через `KOMPAS_BIN`. При отсутствии установки ноутбук пропускает CDW и TBL. Для предпросмотра CDW нужны конвертер PDF КОМПАС и `pdftoppm`.

На листе А1 генератор выравнивает все три пары приведённых каналов по одной горизонтали. Середину каждой половины СА и РК он определяет по верхней и нижней границам полуокружностей. Огибающая смещается вместе с дугами. При повторном чтении CDW проверяются центровка, радиусы, расстояния между центрами и положение огибающих.

Генератор строит временный лист и повторно открывает его в КОМПАС. Он проверяет состав, подписи, координаты сплайнов, вершины углов, концевые касательные и автоматические размеры. После успешной проверки он заменяет [Лопатки.cdw](../export/CDW/Лопатки.cdw). Ручные чертежи и модель в [blueprints](../blueprints/) в генерации не участвуют.
