"""Изоляция SDK от процесса Jupyter и единые команды экспорта."""

import subprocess
import sys
from pathlib import Path


def _run(module, *args, timeout):
    result = subprocess.run(
        [sys.executable, "-m", "modules.kompas." + module, *args, "--if-available"],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
    return result.stdout.strip()


def export_table(csv_path, target):
    """Сохраняет поведение расчёта при недоступном КОМПАС. CSV уже записан."""
    try:
        return _run(
            "table", Path(csv_path).resolve(), Path(target).resolve(), timeout=60
        )
    except subprocess.TimeoutExpired:
        return "TBL не обновлена. Истекло время ожидания SDK."
    except RuntimeError as error:
        return f"TBL не обновлена. {error}"


def export_blades(root):
    """Публикует лист А1 из параметров принятого расчёта H16-49."""
    if Path(root).resolve() != Path(__file__).resolve().parents[2] / "export":
        raise ValueError("Для H16-49 нужен каталог проекта export")
    return _run("h16", timeout=360)


def export_blisk(root):
    """Выгрузка листа блиска из расчётного DXF H16-49."""
    if (Path(root) / "CSV/mode.csv").exists():
        return _run("package", "--blisk", timeout=180)
    return _run("blisk", "--export", Path(root).resolve(), timeout=180)
