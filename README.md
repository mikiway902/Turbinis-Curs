# Двухступенчатая турбина турбовинтового двигателя

Курсовой проект · Газовая динамика, профилирование и прочность · Python и Jupyter

**[Открыть расчёт](<General Calc/TVD_1CBK_2st_10000h-General-changes-wide2.ipynb>)** · **[Чертежи КОМПАС-3D](#чертежи-компас-3d)** · [Четыре расчётных листа в PDF](<General Calc/export/PDF/Основной/course_drawings.pdf>) · [Чертежи 1:1](<General Calc/export/PDF/1TO1/course_drawings_1TO1.pdf>) · [Запуск](#запуск) · [Документация](<General Calc/docs/README.md>) · [Модули Python](<General Calc/modules/README.md>)

Для двигателя с центробежным компрессором рассчитаны две ступени турбины. В каждой ступени рабочие лопатки и диск образуют единую деталь — блиск. Для обоих колёс задано отношение площадей сечений пера у втулки и на периферии **2:1**.

## Чертежи КОМПАС-3D

**Лопатки второй ступени, А1** · [Лопатки.cdw](<General Calc/export/CDW/Лопатки.cdw>)

[![Лист «Лопатки» А1. Профили СА2 и РК2, приведённые каналы и треугольники скоростей](<General Calc/export/PNG/blades_A1.png>)](<General Calc/export/PNG/blades_A1.png>)

**Блиск РК2, А1** · [Блиск.cdw](<General Calc/export/CDW/Блиск.cdw>) · [Блиск.pdf](<General Calc/export/PDF/Основной/Блиск.pdf>)

[![Лист «Блиск РК2» А1. Осевое сечение, вид спереди, выносные элементы ступицы и обода, три сечения пера со средними линиями](<General Calc/export/PNG/blisk_A1.png>)](<General Calc/export/PNG/blisk_A1.png>)

**Продольный разрез турбины, А0** · [Продольник.cdw](<General Calc/blueprints/Продольник.cdw>)

[![Продольный разрез турбины с выносными элементами А–Ж и сечением К–К](<General Calc/export/PNG/longitudinal_A0.png>)](<General Calc/export/PNG/longitudinal_A0.png>)

**Поперечный разрез турбины, А1** · [Поперечник.cdw](<General Calc/export/CDW/Поперечник.cdw>) · [Поперечник.pdf](<General Calc/export/PDF/Основной/Поперечник.pdf>)

[![Поперечный разрез турбины с опорными стойками, подшипником и лопаточным венцом](<General Calc/export/PNG/transverse_A1.png>)](<General Calc/export/PNG/transverse_A1.png>)

## Номинальный режим

| Исходные условия | Параметры расчёта |
|---|---|
| Мощность после редуктора 110 кВт | Расход воздуха 1,146 кг/с |
| Частота вращения 30 700 об/мин | Наружный диаметр проточной части 216,289 мм |
| Температура перед турбиной 1 250 К | Число лопаток в рабочих колёсах 61 и 59 |

[Сводка режима](<General Calc/export/CSV/nominal_summary.csv>) · [Балансы и невязки](<General Calc/export/CSV/balances.csv>) · [Площади сечений](<General Calc/export/CSV/rotor_taper.csv>)

## От профиля к проверке прочности

В каждом из четырёх венцов построено по пять сечений. На [листе «Лопатки»](<General Calc/export/CDW/Лопатки.cdw>) показаны корневое, среднее и периферийное сечения соплового аппарата и рабочего колеса второй ступени. Контуры построены по [координатам профилей](<General Calc/export/CSV/profiles/>). Для переноса в CAD доступны [сечения в DXF](<General Calc/export/DXF/Основной/Сечения/>) и [точки для КОМПАС-3D](<General Calc/export/TXT/Точки профилей/>).

[Лист «Блиск» А1](<General Calc/export/CDW/Блиск.cdw>) строится по [модели РК2](<General Calc/blueprints/Блиск РК2.m3d>). Вид пера на осевом сечении взят из [продольника](<General Calc/blueprints/Продольник.cdw>) и сверен с экспортом проточной части. [PDF из КОМПАС](<General Calc/export/PDF/Основной/Блиск.pdf>) и [предпросмотр](<General Calc/export/PNG/blisk_A1.png>) публикуются отдельно от расчётного листа 2.

**Потребный ресурс 1 000 ч пока не подтверждён.** В принятом температурном поле расчётный запас на ободе первого диска равен 0,77 при ориентире 1,20. Для части сечений не хватает данных длительной прочности. [Проверка пера и диска с допущениями](<General Calc/docs/project/BLISK_REVIEW.md>).

[Задание](<General Calc/docs/project/SPEC.md>) · [Указатель расчётных файлов](<General Calc/export/MD/README.md>) · [Предыдущие варианты](OLD/README.md) · [Портфолио Михаила Сладкова](https://mikiway902.github.io/)

## Запуск

В корне репозитория создайте окружение с Python 3.10 или новее. Для Linux выполните команды ниже.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd "General Calc"
python -m unittest discover -s tests -v
python -m jupyterlab TVD_1CBK_2st_10000h-General-changes-wide2.ipynb
```

В JupyterLab выберите **Restart Kernel and Run All Cells**. Режим задаётся в §1, характеристики профилей загружаются из [CSV для 20 сечений](<General Calc/Виноградов/Параметры профилей.csv>). Для обновления CDW и TBL нужен установленный КОМПАС-3D с SDK для Linux. [Как собрать чертёж и таблицу отдельно](<General Calc/modules/README.md#экспорт-и-проверка>).

## Карта проекта

| Где | Что находится внутри |
|---|---|
| [General Calc](<General Calc/>) | Основной ноутбук и три команды экспорта КОМПАС |
| [Виноградов](<General Calc/Виноградов/>) | Исходные параметры профилей и прежний путь импорта построителя |
| [modules](<General Calc/modules/README.md>) · [tests](<General Calc/tests/>) | Расчёт, построение и проверка результатов |
| [docs](<General Calc/docs/README.md>) | Задание, методика, отчёт, книги и образцы чертежей |
| [export](<General Calc/export/MD/README.md>) | Автоматическая выгрузка по форматам, включая [листы 1:1](<General Calc/export/PDF/1TO1/>) и [детали DXF](<General Calc/export/DXF/1TO1/Детали/>) |
| [blueprints](<General Calc/blueprints/>) | Ручные чертежи и 3D-модель КОМПАС. Генератор эту папку не изменяет |
| [OLD](OLD/README.md) | Три предыдущих варианта проекта |

## Стек

- **Python и Jupyter.** В [расчётном ноутбуке](<General Calc/TVD_1CBK_2st_10000h-General-changes-wide2.ipynb>) NumPy и SciPy используются для расчёта цикла, решения уравнений ступеней и интегрирования нагрузок. pandas сводит результаты в таблицы.
- **Matplotlib и ezdxf.** По координатам профилей строятся графики и чертежи. [Выгрузка](<General Calc/export/MD/README.md>) включает таблицы, контуры DXF и листы PDF.
- **КОМПАС-3D.** Ноутбук создаёт два редактируемых листа А1 — [«Лопатки»](<General Calc/export/CDW/Лопатки.cdw>) и [«Блиск РК2»](<General Calc/export/CDW/Блиск.cdw>). Для построения лопаток подготовлены [точки профилей](<General Calc/export/TXT/Точки профилей/>). [Модель и рабочие чертежи](<General Calc/blueprints/>) хранятся отдельно от автоматической выгрузки.

## Литература и методика

[Все книги и сверка формул](<General Calc/docs/Literature-results/README.md>) · [Инструкция для ИИ](<General Calc/docs/Literature-results/AGENTS.md>)

| Задача | Источник и место в тексте |
|---|---|
| Термодинамический цикл | В. Е. Михальцев, В. Д. Моляков. «Расчет параметров цикла при проектировании газотурбинных двигателей и комбинированных установок», 2014. [Приложение 6, PDF-с. 57](<General Calc/docs/Literature-results/books/cycle/book.md#pdf-57>) содержит зависимости для теплоёмкости. |
| Изменение параметров по высоте лопатки | В. Е. Михальцев, В. Д. Моляков. «Теория и проектирование газовой турбины», ч. 1. [§ 7.3, PDF-с. 77](<General Calc/docs/Literature-results/books/turbine/book.md#pdf-77>). |
| Потери в решётках | [«Теория и проектирование газовой турбины», ч. 2](<General Calc/docs/Literature-results/books/turbine-part-2/Михальцев В.Е.Теория и проектирование газовой турбины.Ч.2. 2008г.pdf#page=4>), 2008, с. 6–14, рис. 1 и формулы (6)–(15). |
| Геометрия профиля | Л. В. Виноградов. «Автоматизированное проектирование лопаток турбин», МГТУ «МАМИ», 2010. [Построение профиля, рис. 2.2–2.3, PDF-с. 17–19](<General Calc/docs/Literature-results/books/vinogradov/book.md#pdf-17>). |

Для проверки прочности пера и диска использованы разные [материалы курса УКР](<General Calc/docs/УКР/>). В [отчёте о блисках](<General Calc/docs/project/BLISK_REVIEW.md#что-проверено-по-источникам>) указаны разделы заданий, принятые допущения и результаты сверки. [Параметры задания](<General Calc/docs/project/SPEC.md>) приведены отдельно.
