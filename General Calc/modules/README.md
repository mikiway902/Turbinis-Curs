# Модули расчёта H16-49

[Ноутбук](../Turbine-H16.ipynb) · [Порядок запуска](../docs/project/architecture.md) · [Сводка по методике](../docs/project/BLISK_REVIEW.md)

| Задача | Реализация |
|---|---|
| Сборка основного варианта, меридиональный контур, данные чертежей | [primary.py](primary.py) |
| Режим, баланс мощности, закон α₁ = const и проверка расхода | [h16.py](h16.py), [свойства газа и сопло](thermo/gas.py) |
| Размеры колец, 20 сечений по Виноградову, законы изменения площадей и хорд | [h16_selection.py](h16_selection.py), [vinogradov.py](geometry/vinogradov.py), [укладка](selection.py) |
| Высоты, рост, распределение скоростей | [requirements.py](requirements.py) |
| Перо и диск, нагрев и пределы интерполяции | [h16_life.py](mechanics/h16_life.py), [book.py](book.py), [strength.py](mechanics/strength.py), [disks.py](mechanics/disks.py), [materials.py](mechanics/materials.py) |
| Ведомости, контроль углов и графики | [output/primary.py](output/primary.py), [общие таблицы](output/tables.py) |
| Листы, сечения и контрольное чтение | [output/drawings.py](output/drawings.py), [DXF](dxf/checks.py), [масштаб 1:1](dxf/check_unit.py) |
| Лист второй ступени | [Адаптер H16-49](kompas/h16.py), [генератор листа](kompas/blades.py) |
| Первая ступень, сечения, остальные CDW и фрагменты | [sections.py](kompas/sections.py), [package.py](kompas/package.py) |
| [Основные чертежи](<../new blueprints/>) | [Карта исходников](blueprints.py), [сборка PDF, превью и копий КОМПАС](output/blueprints.py) |
| Сводка и архив | [release.py](output/release.py), [книга Excel](output/profiles.mjs) |

## Расчёт без записи файлов

Выполняйте из папки `General Calc`. Все размеры в расчёте даны в СИ, размерности выходных таблиц приведены в их заголовках.

```python
from modules.primary import calculate, mechanics
from modules.output.primary import audit, balances

model = calculate()
print(model["checks"], audit(model), balances(model))
life = mechanics(model)
print(life["zones"], life["disks"])
```

Геометрия строится из [входной таблицы](<../Виноградов/Параметры профилей.csv>). Контрольная хорда CDW соединяет концы средней линии на кромках. Угол установки измеряется от окружного направления. Углы потока и углы металла приведены раздельно в [ведомости](../export/CSV/stage_angles_by_radius.csv).

## Отдельные команды

После полного расчёта отдельные листы можно перевыпустить командами ниже. Для пересборки сводки и архива затем выполните §10.4 ноутбука. После изменения исходных данных повторяйте весь расчёт.

```bash
python export_blades_cdw.py
python export_blisk_cdw.py
python -m modules.kompas.package
python export_rk2_kompas_table.py "export/CSV/Координаты профиля РК2.csv" "export/TBL/Координаты профиля РК2.tbl"
python -m unittest discover -s tests -v
```

Вторую ступень выпускает `export_blades_cdw.py`. Остальные шесть листов и 21 фрагмент формирует `modules.kompas.package`. SDK запускается в отдельном процессе. Варианты до выбора H16-49 перенесены в [OLD](<../../OLD/5 attempt/>).
