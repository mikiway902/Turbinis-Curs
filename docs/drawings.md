# Чертежи двухступенчатой турбины

[К проекту](../README.md) · [Руководство по расчёту](calculation.md)

Для просмотра удобно открыть [четыре листа с увеличенными видами](<../General Calc/export/PDF/Основной/course_drawings.pdf>). Для печати в натуральную величину используйте [комплект 1:1](<../General Calc/export/PDF/1TO1/course_drawings_1TO1.pdf>) без подгонки под размер бумаги.

| № | Содержание | Общий вид | Печать 1:1 | CAD 1:1 |
|:---:|---|---|---|---|
| 01 | Профили второй ступени | [PDF](<../General Calc/export/PDF/Основной/stage2_axial_A0.pdf>) | [A0](<../General Calc/export/PDF/1TO1/01_stage2_A0.pdf>) | [DXF](<../General Calc/export/DXF/1TO1/01_stage2_A0.dxf>) |
| 02 | Блиск второго рабочего колеса | [PDF](<../General Calc/export/PDF/Основной/02_blisk_A1.pdf>) | [A2](<../General Calc/export/PDF/1TO1/02_blisk_A2.pdf>) | [DXF](<../General Calc/export/DXF/1TO1/02_blisk_A2.dxf>) |
| 03 | Продольный разрез | [PDF](<../General Calc/export/PDF/Основной/03_longitudinal_A0.pdf>) | [A2](<../General Calc/export/PDF/1TO1/03_longitudinal_A2.pdf>) | [DXF](<../General Calc/export/DXF/1TO1/03_longitudinal_A2.dxf>) |
| 04 | Поперечный разрез | [PDF](<../General Calc/export/PDF/Основной/04_transverse_A0.pdf>) | [A3](<../General Calc/export/PDF/1TO1/04_transverse_A3.pdf>) | [DXF](<../General Calc/export/DXF/1TO1/04_transverse_A3.dxf>) |

На листе 01 [средние линии](<../General Calc/export/PNG/stage2_profile_circles.png>) показаны тонким штрихпунктиром на обеих лопатках каждой пары СА2 и РК2. На листе 02 они видны в трёх сечениях пера РК2. В DXF их можно скрыть, выключив слой `CAMBER`.

## Лопатки в КОМПАС

[Редактируемый лист А1](<../General Calc/export/CDW/Лопатки.cdw>) · [Предпросмотр](<../General Calc/export/PNG/blades_A1.png>) · [Генератор](<../General Calc/modules/kompas/blades.py>)

В §10.2 ноутбук строит два ряда профилей в масштабе 5:1. У соплового аппарата и рабочего колеса в заголовках указано число лопаток. У сечений указаны радиусы, у СА2 также приведена степень реактивности ρ. Местное расширение канала можно проверить в [ведомости профилей](<../General Calc/export/CSV/profile_checks.csv>).

Лопаточные углы α₀л, α₁л, β₁л и β₂л измеряются от окружного направления до касательных к средней линии на кромках. Угол установки γ задан по хорде. Углы потока указаны на треугольниках скоростей в масштабе 1:4. Угол атаки i на чертёж не выводится.

## Координаты пера РК2

[![Втулочное, среднее и периферийное сечения РК2](images/rotor.png)](<../General Calc/export/CSV/profiles/>)

[Втулочное сечение](<../General Calc/export/CSV/profiles/RK2_root_closed.csv>) · [Среднее сечение](<../General Calc/export/CSV/profiles/RK2_middle_closed.csv>) · [Периферийное сечение](<../General Calc/export/CSV/profiles/RK2_tip_closed.csv>)

Сечения показаны в едином масштабе. [Скрипт построения](plot_rotor.py) читает контуры из CSV и средние линии из TXT. Диаметры входной кромки РК2 составляют 1,26, 1,10 и 0,86 мм, выходной — 0,58, 0,54 и 0,50 мм. [Таблица диаметров для всех сечений](<../General Calc/export/CSV/profile_checks.csv>). Для построения в исходной системе координат используйте столбцы `x_mm` и `y_mm` соответствующего CSV.

[Рабочие чертежи и модель КОМПАС](<../General Calc/blueprints/>) хранятся отдельно от [экспорта из ноутбука](<../General Calc/export/>).
