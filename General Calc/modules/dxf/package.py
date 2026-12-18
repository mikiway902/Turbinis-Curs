"""Публикация проверенного комплекта 1:1 и указателя файлов."""

from pathlib import Path

from ..config import SUCTION_TANGENT_COUNT
from ..output.exports import ExportPaths
from .check_unit import check_unit_set
from .model import DrawingData
from .profiles import CAD_SECTIONS, CAD_VENETS, edge_chord, profile_metal_edges
from .render import render_hub_guides, render_profile_circles
from .sheet import UNIT_SHEETS
from .stage import local_stage_reaction
from .unit import make_unit_sheet


def write_blade_dimensions(model, space, path):
    """Данные для КОМПАС в мм относительно входного конца средней линии каждой пары."""
    import csv

    cambers = iter(space.query('SPLINE[layer=="CAMBER"]'))
    edges = iter(space.query('CIRCLE[layer=="PROFILE_EDGES"]'))
    maxima = iter(space.query('CIRCLE[layer=="PROFILE_DMAX"]'))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "row",
                "section",
                "reaction",
                "pitch_mm",
                "width_mm",
                "chord_mm",
                "gamma_deg",
                *(f"{name}_{key}_mm" for name in ("in", "out", "max") for key in ("dx", "dy", "r")),
            ]
        )
        for j, key, _ in CAD_SECTIONS:
            rho = local_stage_reaction(
                model.state["stages"][1], model.state["cfg"], model.radials[1].get("blade_sections", model.radials[1]["sections"]).iloc[j]
            )
            for row, _ in CAD_VENETS:
                p = model.profiles[row, j]
                origin = next(cambers).control_points[0]
                next(cambers)  # Соседняя лопатка
                values = [rho, p["pitch"] * 1000, p["bax"] * 1000, *edge_chord(profile_metal_edges(p)[0])]
                for circle in (next(edges), next(edges), next(maxima)):
                    x, y, _ = circle.dxf.center - origin
                    values.extend((x, y, circle.dxf.radius))
                writer.writerow([row, key, *(f"{value:.12g}" for value in values)])


def export_unit_set(model: DrawingData, cad_checks, blisk_id):
    """Экспорт итоговых файлов из того же расчёта без изменения масштабов основных листов."""
    import shutil

    from pypdf import PdfReader, PdfWriter

    output = model.output
    unit = ExportPaths(output.root, "1TO1", case=output.case)
    writer = PdfWriter()
    sheets = {}
    for number, (stem, w, h, paper, title) in UNIT_SHEETS.items():
        sheets[number] = make_unit_sheet(model, number, unit)
        page = PdfReader(unit.pdf / (stem + ".pdf")).pages[0]
        writer.add_page(page)
        writer.add_outline_item(f"{number}. {' '.join(title)}", number - 1)
    writer.write(unit.pdf / "course_drawings_1TO1.pdf")
    checks = check_unit_set(model, unit, sheets)
    write_blade_dimensions(model, sheets[1].modelspace(), unit.csv / "blade_dimensions.csv")
    render_profile_circles(model.profiles, sheets[1].modelspace(), unit.png / "stage2_profile_circles.png")

    # В комплект 1:1 входят только проверенные детали, без листов с увеличенными видами.
    source_sheets = {
        "stage2_axial_A0.dxf",
        "02_blisk_A1.dxf",
        "03_longitudinal_A0.dxf",
        "04_transverse_A0.dxf",
    }
    verified = cad_checks.loc[(cad_checks.units == "mm") & (cad_checks.errors == 0), "file"]
    sources = [output.root / name for name in verified if Path(name).name not in source_sheets]
    if len(sources) != 31:
        raise ValueError("Неполный комплект исходных чертежей 1:1")
    details = unit.dxf / "Детали"
    for source in sources:
        dest = details / source.relative_to(output.dxf)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if source.read_bytes() != dest.read_bytes():
            raise ValueError(f"Ошибка копирования {source}")
    render_hub_guides(details / "1to1RESULT Профилирование СА2 и РК2.dxf", unit.png / "hub_guides.png")
    if output.case:
        # У альтернативных вариантов свой указатель и нет общих листов КОМПАС.
        return unit, checks
    write_index(output, blisk_id)
    return unit, checks


def write_index(output, blisk_id):
    """Обновить указатель и без повторного построения DXF."""
    from ..blueprints import SHEETS

    final_drawings = ""
    if (output.root / "PDF/Основной/Итоговые чертежи H16-49.pdf").is_file():
        final_drawings = """## Основной комплект · new blueprints

[Четыре листа А1 в одном PDF](<../PDF/Основной/Итоговые чертежи H16-49.pdf>) · [Чертежи КОМПАС](../CDW/Final/) · [Модели КОМПАС](../M3D/Final/)

| Лист | Чертёж | Печать | Просмотр |
|---|---|---|---|
"""
        for i, (key, title, source, _, _) in enumerate(SHEETS, 1):
            final_drawings += (
                f"| {i} | [{title}](<../CDW/Final/{source.name}>) | "
                f"[PDF](../PDF/Основной/Final/{key}.pdf) | [PNG](../PNG/Final/{key}.png) |\n"
            )
        final_drawings += """
Для листа 3 используйте первую страницу продольника. Лист 4 взят из отдельного поперечного разреза.

## Расчётные материалы

"""
    (output.md / "README.md").write_text(
        f"""# Турбина H16-49 · два открытых блиска

{final_drawings}| Формат | Что открыть |
|---|---|
| Техническое задание | 110 кВт после редуктора при 49 000 об/мин. Два блиска из ЖС6К, наружный диаметр 162 мм, зазор 0,25 мм. |
| РПЗ с расшифровками | [Word](<../DOCX/РПЗ H16-49 — с расшифровками.docx>) · [PDF](<../PDF/Основной/РПЗ H16-49 — с расшифровками.pdf>) |
| РПЗ без расшифровок | [Word](<../DOCX/РПЗ H16-49 — без расшифровок.docx>) · [PDF](<../PDF/Основной/РПЗ H16-49 — без расшифровок.pdf>) |
| Выбор πк | [График расходов](../PNG/cycle_1cbk_pi.png) · [Ведомость цикла](../CSV/cycle_1cbk_pi.csv) |
| Проверка условий | [Высота пера РК не менее 16 мм, рост высот и α₁ = const](../CSV/project_checks.csv) |
| Итоги | [Обзор расчёта](../HTML/index.html) · [Углы и хорды в Excel](<../XLSX/outputs/H16-49/Углы и хорды турбины.xlsx>) · [Архив](<../ZIP/Турбина H16-49.zip>) |
| [PDF](../PDF/) | [Все листы 1:1](../PDF/1TO1/course_drawings_1TO1.pdf) · [Все листы с увеличенными видами](../PDF/Основной/course_drawings.pdf) |
| [CDW](../CDW/) | [Лопатки, А1](../CDW/Лопатки.cdw) · [Предпросмотр](../PNG/blades_A1.png) · [Размеры и окружности](../CSV/blade_dimensions.csv) · [PDF](../PDF/Основной/Лопатки.pdf) · КОМПАС-3D с SDK, §10.2 ноутбука |
| [CDW](../CDW/) | [Блиск РК2, А1](../CDW/Блиск.cdw) · [PDF](../PDF/Основной/Блиск.pdf) · [Предпросмотр](../PNG/blisk_A1.png) · По расчётному листу РК2 с 41 лопаткой |
| [CDW](../CDW/) | [Первая ступень](<../CDW/Лопатки — ступень 1.cdw>) · [Все 20 сечений](<../CDW/Все сечения.cdw>) · [Проточная часть](<../CDW/Проточная часть.cdw>) · [Продольный разрез](<../CDW/Продольный разрез.cdw>) · [Поперечные разрезы](<../CDW/Поперечные разрезы.cdw>) |
| [FRW](../FRW/) | По пять сечений каждого венца и [меридиональный контур](<../FRW/Проточная часть.frw>) в миллиметрах |
| [Расчёт](../CSV/) | [Режим](../CSV/mode.csv) · [Сечения](../CSV/profiles.csv) · [Координаты центров](../CSV/sections_cad.csv) · [Потери](../CSV/losses.csv) · [Перо](../CSV/ukr_blades.csv) · [Диск](../CSV/disk_summary.csv) |
| [DXF](../DXF/) | [Детали 1:1](../DXF/1TO1/Детали/) · [Основной комплект](../DXF/Основной/) |
| [JPEG](../JPEG/) | [Листы 1:1](../JPEG/1TO1/) · [Увеличенные виды](../JPEG/Основной/) |
| [PNG](../PNG/) | [Средние линии и окружности СА2 и РК2](../PNG/stage2_profile_circles.png) · [Построения у втулки](../PNG/hub_guides.png) · [Напряжения в дисках](../PNG/disk_stresses.png) |
| [CSV](../CSV/) | [Балансы](../CSV/balances.csv) · [Площади сечений](../CSV/rotor_taper.csv) · [Контроль DXF](../CSV/cad_checks.csv) · [Контроль масштаба](../CSV/scale_checks.csv) |
| [TXT](../TXT/) | [Точки профилей](<../TXT/Точки профилей/>) · [Проточная часть](<../TXT/Проточная часть/>) · [Сечения блисков](../TXT/blisk_sections/) |
| [TBL](../TBL/) | [Таблица РК2 для КОМПАС](<../TBL/Координаты профиля РК2.tbl>) при наличии SDK · [Координаты в CSV](<../CSV/Координаты профиля РК2.csv>) |

## Чертежи 1:1

В пространстве модели DXF одна единица соответствует одному миллиметру. Для треугольников скоростей 1 мм соответствует 1 м/с. При печати выберите бумагу по размеру страницы и масштаб 100 % без подгонки. Измерьте контрольную линейку внизу слева.

| Лист PDF | Формат, мм | Линейка |
|---|---|---|
| [1. Профили и треугольники скоростей](../PDF/1TO1/01_stage2_A0.pdf) | А0, 1189 × 841 | 100 мм |
| [2. Блиск РК2 и сечения пера](../PDF/1TO1/02_blisk_A2.pdf) | А2, 594 × 420 | 100 мм |
| [3. Продольный разрез, стык и меридиональное сечение](../PDF/1TO1/03_longitudinal_A2.pdf) | А2, 594 × 420 | 100 мм |
| [4. Поперечные разрезы](../PDF/1TO1/04_transverse_A3.pdf) | А3, 297 × 420 | 50 мм |

[Отдельные построения](../DXF/1TO1/Детали/) включают [20 сечений](../DXF/1TO1/Детали/Сечения/), [профили с осевыми линиями](../DXF/1TO1/Детали/profiles/), [общий чертёж второй ступени](<../DXF/1TO1/Детали/1to1RESULT Профилирование СА2 и РК2.dxf>), [каналы](../DXF/1TO1/Детали/stage2_profiles_channels.dxf), [треугольники](../DXF/1TO1/Детали/stage2_velocity_triangles.dxf), [совмещённые векторы](../DXF/1TO1/Детали/stage2_velocity_common_origin.dxf) и [меридиональный контур](<../DXF/1TO1/Детали/Проточная часть/meridional_2d.dxf>).

На [листе 1](../PDF/1TO1/01_stage2_A0.pdf) три колонки соответствуют корневому, среднему и периферийному сечениям. Под каждой парой СА2 размещены пара РК2 и приведённый канал. Размеры и углы нанесены у профилей. В таблице под каналами значения приведены с точностью до трёх знаков после запятой.

На листе 1 вершины входного и выходного углов лежат на концах средней линии на дугах кромок. Лучи показывают углы потока α₀ и α₁ у СА2, β₁ и β₂ у РК2. Значения α₁, β₁ и β₂ определены по векторам треугольников скоростей. В заголовках указано число лопаток Z. Хорда `b` соединяет эти точки одной лопатки. Угол `γ` отсчитывается от окружного направления в выходном конце. Осевая ширина `ba` измеряется по габариту. В расчёте решётки сохранены исходные параметры построения профиля.

На обоих РК диаметры кромок убывают от втулки к периферии. [Размеры всех сечений, мм](../CSV/profile_checks.csv) · [Проверка убывания кромок и площадей](../CSV/rotor_taper.csv).

На обоих профилях каждой пары СА2 и РК2 и в сечениях пера на листе 2 средняя линия показана тонким штрихпунктиром. В деталях DXF её можно скрыть на слое `CAMBER`. Для обоих комплектов чертежей и точек КОМПАС используется один и тот же кубический сплайн.

Во всех трёх сечениях на слое `PROFILE_EDGES` показаны только окружности кромок со стрелками диаметров. У СА2 входная окружность расположена на левой лопатке, выходная — на правой. У РК2 входная окружность расположена на правой лопатке, выходная — на левой. На слое `PROFILE_DMAX` окружность максимальной толщины показана на правой лопатке СА2 и левой лопатке РК2. Её диаметр в таблице листа уточнён по общей нормали к спинке и корытцу на аналитических кривых.

В «Лопатки.cdw» у всех шести пар профилей показаны входной и выходной фронты решётки. На этом чертеже, на первом листе и в парных построениях вспомогательные линии у втулки показаны на правом профиле СА2 и левом профиле РК2. На слое `VINOGRADOV_TANGENTS` показаны касательные к спинке и обеим дугам корытца. На первом листе обоих комплектов сохранены оси каналов. Короткие нормали к дугам корытца на слое `VINOGRADOV_NORMALS` есть только в отдельных построениях. В [цветном фрагменте](../PNG/hub_guides.png) из общего DXF видно построение каждой спинки по {SUCTION_TANGENT_COUNT} касательным. Число касательных задаётся в [modules/config.py](../../modules/config.py) параметром `SUCTION_TANGENT_COUNT`. Для импорта чистых контуров используйте [профили](../DXF/1TO1/Детали/profiles/).

JPEG предназначены для просмотра. Для измерений используйте DXF из папки «Детали». Координаты сечений пера РК2 даны на листе 2. Корпус и стык показаны условно, как на [расчётных листах](../PDF/Основной/course_drawings.pdf). [Расчёт и ограничения](../../docs/project/BLISK_REVIEW.md).

Идентификатор блисков `{blisk_id}`.
""",
        encoding="utf-8",
    )
