"""Данные для импорта в КОМПАС и проверяемый архив одного расчёта."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ..dxf.profiles import (
    edge_chord,
    profile_mean_line,
    profile_metal_edges,
    split_profile,
)


def sections(output, profiles):
    """Те же сдвиги, что в отдельных видах CDW и фрагментах FRW."""
    rows = []
    for (name, j), p in profiles.items():
        offset = 1000 * np.array(
            [
                p["x_le_m"] - profiles[name, 0]["x_le_m"],
                p.get("tangential_shift_m", 0.0),
            ]
        )
        folder = output.txt / "Сечения" / name / str(j)
        folder.mkdir(parents=True, exist_ok=True)
        walls, ends, dirs = split_profile(p)
        mean, _ = profile_mean_line(p, ends, dirs)
        for label, pts in (
            ("Спинка", walls["suction"]["points"]),
            ("Корытце", walls["pressure"]["points"]),
            ("Средняя линия", mean),
        ):
            np.savetxt(folder / (label + ".txt"), pts + offset, fmt="%.9f")
        diameter = 1000 * p["maximum_thickness_m"]
        center = 1000 * p["thickness_circle_center"]
        chord, gamma = edge_chord(profile_metal_edges(p)[0])
        rows.append(
            [
                name,
                j,
                j * 25,
                p["Z"],
                p["radius"] * 1000,
                profiles[name, 0]["x_le_m"] * 1000,
                *offset,
                p["bax"] * 1000,
                p["pitch"] * 1000,
                p["area"] * 1e6,
                chord,
                gamma,
                *center,
                diameter,
                center[0] / (10 * p["bax"]),
                p["beta_in_flow"],
                p["beta_out_actual_flow"],
                p["gamma_back_deg"],
            ]
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "Венец",
            "Сечение",
            "Доля расхода, %",
            "Z",
            "R на выходе, мм",
            "X начала ряда, мм",
            "Сдвиг X в файле, мм",
            "Сдвиг Y в файле, мм",
            "Осевая ширина, мм",
            "Шаг, мм",
            "F, мм²",
            "Хорда CDW, мм",
            "Установка CDW, °",
            "X центра, мм",
            "Y центра, мм",
            "Dmax, мм",
            "X центра, % bа",
            "Угол входа, °",
            "Угол выхода, °",
            "Затылочный угол, °",
        ],
    )
    table.to_csv(
        output.csv / "sections_cad.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    return table


def workbook(root, inputs):
    """Записать сводку из тех же чисел, что и CSV, и проверить её повторным чтением."""
    default = (
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
    )
    deps = Path(os.environ.get("ARTIFACT_NODE_ROOT", default)).resolve()
    if not (deps / "node_modules/@oai/artifact-tool").is_dir():
        print(
            "Для XLSX требуется @oai/artifact-tool. Данные записаны в CSV/sections_cad.csv."
        )
        return None
    target = root / "XLSX/outputs/H16-49/Углы и хорды турбины.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        (folder / "node_modules").symlink_to(
            deps / "node_modules", target_is_directory=True
        )
        builder = Path(__file__).with_name("profiles.mjs")
        script = shutil.copyfile(builder, folder / builder.name)
        records = folder / "sections.json"
        inputs.to_json(
            records, orient="records", double_precision=14, force_ascii=False
        )
        file = folder / target.name
        subprocess.run(
            [deps / "bin/node", script, records, file],
            check=True,
            timeout=90,
            stdout=subprocess.PIPE,
        )
        file.replace(target)
    return target


def finalize(output, *, reuse_xlsx=False):
    """Проверка артефактов текущего варианта, сводка и переносимый архив."""
    from ..h16_selection import CASE, CASES

    from ..blueprints import SHEETS
    from ..dxf.package import write_index
    from .blueprints import COMBINED, publish

    root = output.root
    reports = [
        (root / folder / f"РПЗ H16-49 — {variant}.{ext}", f"РПЗ {variant} ({label})")
        for variant in ("с расшифровками", "без расшифровок")
        for folder, ext, label in (("DOCX", "docx", "Word"), ("PDF/Основной", "pdf", "PDF"))
    ]
    final_pdf = root / COMBINED
    html = root / "HTML"
    html.mkdir(exist_ok=True)
    inputs = pd.read_csv(output.csv / "sections_cad.csv")
    if len(inputs) != 20 or inputs.duplicated(["Венец", "Сечение"]).any():
        raise ValueError("Требуются 20 разных сечений")
    data = pd.read_csv(output.csv / "mode.csv").iloc[0]
    checks = pd.read_csv(output.csv / "project_checks.csv")
    status = (
        "Условия по высотам и закону α₁ выполнены."
        if checks.passed.all()
        else "Вариант для сравнения. Обязательные условия проекта не выполнены."
    )
    for name in ("balances", "independent_checks"):
        if not pd.read_csv(output.csv / f"{name}.csv").passed.all():
            raise ValueError(name)
    if (
        data["case"] != CASE
        or data.rpm != CASES[CASE][0]
        or data.geometry_id != (root / "TXT/geometry_id.txt").read_text().strip()
    ):
        raise ValueError("Разные варианты расчёта в CSV и чертежах")
    if not checks.passed.all():
        raise ValueError("Условия проекта не выполнены")
    # В ZIP входят и ручные листы. Фиксированное число файлов относится только к генераторам.
    extra_drawings = {
        root / "PDF/Основной/РПЗ H16-49.pdf",
        *(p for p, _ in reports),
        final_pdf,
        root / "CDW/Блиск РК2.cdw",
        root / "PDF/Основной/Блиск РК2.pdf",
    }
    for folder, ext, count in (
        ("CDW", "cdw", 7),
        ("FRW", "frw", 21),
        ("TBL", "tbl", 1),
        ("PDF/Основной", "pdf", 12),
        ("PDF/1TO1", "pdf", 5),
        ("DXF", "dxf", 66),
        ("JPEG", "jpeg", 8),
    ):
        files = [
            p
            for p in (root / folder).rglob("*." + ext)
            if not p.name.startswith("~") and p not in extra_drawings and p.parent not in (root / "CDW/Final", root / "PDF/Основной/Final")
        ]
        if len(files) != count:
            raise ValueError(f"{folder} · получено {len(files)} из {count} файлов")
    # A text-only revision of the assignment leaves the control points unchanged.
    xlsx = (
        root / "XLSX/outputs/H16-49/Углы и хорды турбины.xlsx"
        if reuse_xlsx
        else workbook(root, inputs)
    )
    if xlsx is None or not xlsx.is_file():
        raise RuntimeError("Не удалось сформировать XLSX для полного комплекта")
    publish(root)
    write_index(output, (root / "TXT/blisk_id.txt").read_text().strip())
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Турбина H16-49</title>
<style>body{{font:16px system-ui;color:#163042;margin:3vw}}h1,h2{{color:#075e61}}nav a{{margin-right:1em}}
table{{border-collapse:collapse;font-size:14px}}th,td{{padding:.5em .8em;border-bottom:1px solid #d6e5ec;text-align:right}}th{{background:#163042;color:white}}tr:nth-child(even){{background:#eef6fa}}section{{overflow:auto}}p{{max-width:76ch}}</style>
<h1>Двухступенчатая турбина H16-49</h1>
<p><strong>{status}</strong></p>
<p>{f"{data.rpm:,.0f}".replace(",", " ")} об/мин · {data.power_kW:.0f} кВт · Полный КПД {f"{data.eta_tt_pct:.2f}".replace(".", ",")} %</p>
<p>Номинальный режим соответствует техническому заданию H16-49. Два открытых блиска из ЖС6К, наружный диаметр 162 мм, зазор 0,25 мм. Полный КПД относится к заданным φ = 0,97 и ψ = 0,96. Коэффициенты реальных решёток требуют проверки. Запас обода РК1 при принятой температуре составляет 1,16 при цели 1,20. У РК2 температура ниже диапазона данных Ларсона — Миллера. Ресурс 1 000 ч не подтверждён.</p>
<nav>"""
    if final_pdf.is_file():
        page += f'<a href="../{final_pdf.relative_to(root).as_posix()}">Итоговые чертежи А1</a>'
    page += """<a href="../PDF/Основной/course_drawings.pdf">Расчётные листы</a>
<a href="../PDF/1TO1/course_drawings_1TO1.pdf">Листы 1:1</a><a href="../CDW/">КОМПАС</a>
<a href="../CSV/">Ведомости</a>"""
    if xlsx:
        page += (
            f'<a href="../{xlsx.relative_to(root).as_posix()}">Углы и хорды в Excel</a>'
        )
    for report, label in reports:
        if report.is_file():
            page += f'<a href="../{report.relative_to(root).as_posix()}">{label}</a>'
    page += """<a href="../PNG/cycle_1cbk_pi.png">График расходов</a></nav>
<h2>Основной комплект · new blueprints</h2>
<p><a href="../CDW/Final/">Чертежи КОМПАС</a> · <a href="../M3D/Final/">Модели КОМПАС</a></p>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px">"""
    for i, (key, title, source, _, _) in enumerate(SHEETS, 1):
        page += (
            f'<div><strong>{i}. {title}</strong> · <a href="../CDW/Final/{source.name}">CDW</a>'
            f' · <a href="../PDF/Основной/Final/{key}.pdf">PDF</a>'
            f'<a href="../PNG/Final/{key}.png"><img style="width:100%;margin-top:8px" '
            f'src="../PNG/Final/{key}.png" alt="{title}"></a></div>'
        )
    page += "</div>"
    checks["Результат"] = checks.pop("passed").map({True: "Да", False: "Нет"})
    checks["Предел"] = checks["Предел"].map(lambda x: f"{x:g}")
    for title, table in [
        ("Высота пера и закон профилирования", checks),
        (
            "Невязка расхода по высоте и параметры потока",
            pd.read_csv(output.csv / "radial_checks.csv"),
        ),
        ("Решётки и потери, Дж/кг", pd.read_csv(output.csv / "losses.csv")),
        ("Сечения и углы", inputs),
        ("Перо по УКР", pd.read_csv(output.csv / "ukr_blades.csv")),
        (
            "Диски",
            pd.read_csv(output.csv / "disk_summary.csv")[
                ["rotor", "T_rim_K", "peak_MPa", "min_K_yield", "rim_K_LM", "status"]
            ],
        ),
    ]:
        page += (
            f"<h2>{title}</h2><section>"
            + table.to_html(
                index=False,
                na_rep="нет данных",
                float_format=lambda v: f"{v:.4f}".replace(".", ","),
            )
            + "</section>"
        )
    (html / "index.html").write_text(page, encoding="utf-8")
    bundle = root / "ZIP"
    bundle.mkdir(exist_ok=True)
    target = bundle / "Турбина H16-49.zip"
    formats = {
        "csv",
        "txt",
        "md",
        "jpeg",
        "dxf",
        "cdw",
        "m3d",
        "frw",
        "tbl",
        "pdf",
        "png",
        "html",
    }
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix[1:].lower() in formats
        and p != root / "PDF/Основной/РПЗ H16-49.pdf"
        and not p.name.startswith(
            (
                "~",
                "АИ-9В_",
                "Проверка_опор_",
                "Выноски_опоры_",
                "Поперечник.pdf",
                "transverse_A1.png",
                "longitudinal_A0.png",
            )
        )
    )
    paths.extend(p for p, _ in reports if p.suffix == ".docx" and p.is_file())
    if xlsx:
        paths.append(xlsx)
    with TemporaryDirectory(dir=bundle) as folder:
        tmp = Path(folder) / target.name
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
            for p in paths:
                if not p.stat().st_size:
                    raise ValueError(p)
                z.write(p, p.relative_to(root))
        with ZipFile(tmp) as z:
            if z.testzip() is not None or len(z.namelist()) != len(paths):
                raise ValueError("Ошибка проверки ZIP")
        tmp.replace(target)
    return f"{target.name} · В архиве файлов — {len(paths)}"


if __name__ == "__main__":
    from .exports import ExportPaths

    output = ExportPaths(Path(__file__).resolve().parents[2] / "export", "Основной")
    print(finalize(output, reuse_xlsx=True))
