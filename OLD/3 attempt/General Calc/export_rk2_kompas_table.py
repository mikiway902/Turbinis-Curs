"""Export the RK2 coordinate CSV as an editable KOMPAS table on Linux."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep


def drawing_tables(document, sdk):
    view = sdk.IKompasDocument2D(document).GetViewsAndLayersManager().GetViews().GetActiveView()
    return sdk.ISymbols2DContainer(view).GetDrawingTables()


@contextmanager
def kompas_session(sdk, bin_dir):
    app = sdk.GetKompas()
    if app is not None:
        yield app
        return

    program = next((bin_dir / name for name in ("kStudy", "kKompas") if (bin_dir / name).is_file()), None)
    if program is None:
        raise RuntimeError("В папке Bin не найдено приложение КОМПАС-3D.")
    with TemporaryDirectory(prefix="rk2-kompas-") as config:
        # Сохраняем настройки установленного КОМПАС в изолированном сеансе экспорта.
        preferences = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ascon"
        if preferences.is_dir():
            shutil.copytree(preferences, Path(config) / "ascon")
        env = dict(os.environ, XDG_CONFIG_HOME=config)
        if env.get("DISPLAY"):
            env.setdefault("QT_QPA_PLATFORM", "xcb")
        process = subprocess.Popen([str(program)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = monotonic() + 30
            while process.poll() is None and monotonic() < deadline:
                app = sdk.GetKompas()
                if app is not None:
                    try:
                        yield app
                    finally:
                        # The SDK finalizer releases document handles over the live connection.
                        app.fin()
                    return
                sleep(0.5)
            raise RuntimeError("Не удалось запустить КОМПАС-3D для экспорта таблицы.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def export_table(rows, target, sdk, app):
    c = sdk.constants
    document = None
    verification = None
    try:
        documents = app.GetDocuments()
        document = documents.Add(c.ksDocumentFragment, False)
        if document is None:
            raise RuntimeError("Не удалось создать временный фрагмент КОМПАС.")
        table = drawing_tables(document, sdk).Add(14, 13, 6, 12, c.ksTTLNotCreate)
        if table is None:
            raise RuntimeError("Не удалось создать таблицу КОМПАС.")
        grid = sdk.ITable(table)

        labels = {(0, 0): "Координаты профиля РК2, мм", (1, 0): "№"}
        merges = [(0, 0, 0, 12), (1, 0, 3, 0)]
        for column, name in zip(
            (1, 5, 9), ("I–I  Периферийное", "II–II  Среднее", "III–III  Втулочное")
        ):
            labels[1, column] = name
            labels[2, column] = "Спинка"
            labels[2, column + 2] = "Корытце"
            merges.extend([
                (1, column, 1, column + 3),
                (2, column, 2, column + 1),
                (2, column + 2, 2, column + 3),
            ])
        for column in range(1, 13):
            labels[3, column] = "X" if column % 2 else "Y"
        for row, values in enumerate(rows, start=4):
            for column, value in enumerate(values):
                labels[row, column] = value.replace(".", ",")

        for merge in merges:
            if not grid.GetRange(*merge).CombineCells():
                raise RuntimeError(f"Не удалось объединить ячейки {merge}.")
        for (row, column), label in labels.items():
            text = sdk.IText(grid.GetCell(row, column).GetText())
            text.SetStr(label)
            line = text.GetTextLine(0)
            line.SetAlign(c.ksAlignCenter)
            for item in line.GetTextItems():
                font = sdk.ITextFont(item)
                font.SetHeight(2.5)
                font.SetBold(row < 2)

        if not table.Update():
            raise RuntimeError("Не удалось обновить таблицу КОМПАС.")
        with TemporaryDirectory(dir=target.parent) as temp:
            candidate = Path(temp) / target.name
            if not table.Save(str(candidate)):
                raise RuntimeError("КОМПАС не сохранил файл таблицы.")
            verification = documents.Add(c.ksDocumentFragment, False)
            if verification is None:
                raise RuntimeError("Не удалось создать фрагмент для проверки таблицы.")
            loaded = drawing_tables(verification, sdk).Load(str(candidate))
            if loaded is None:
                raise RuntimeError("КОМПАС не загрузил сохранённую таблицу.")
            restored = sdk.ITable(loaded)
            if (restored.GetRowsCount(), restored.GetColumnsCount()) != (14, 13):
                raise RuntimeError("При загрузке изменилось число строк или столбцов.")
            for (row, column), expected in labels.items():
                actual = sdk.IText(restored.GetCell(row, column).GetText()).GetStr()
                if actual.strip() != expected:
                    raise RuntimeError(f"При загрузке изменилось содержимое ячейки {row + 1}:{column + 1}.")
            candidate.replace(target)
    finally:
        for fragment in (verification, document):
            if fragment is not None:
                fragment.Close(c.kdDoNotSaveChanges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CSV из ячейки координат РК2")
    parser.add_argument("target", type=Path, help="путь для файла .tbl")
    parser.add_argument("--if-available", action="store_true", help="пропустить экспорт без КОМПАС")
    args = parser.parse_args()

    configured = os.environ.get("KOMPAS_BIN")
    candidates = [Path(configured)] if configured else sorted(
        Path("/opt/ascon").glob("kompas3d-v*/Bin"), reverse=True,
    )
    bin_dir = next((p for p in candidates if (p / "ksapi.py").is_file()), None)
    if bin_dir is None:
        message = "Для экспорта .tbl запустите скрипт на Linux с установленным КОМПАС-3D."
        if args.if_available and not configured:
            print(message)
            return
        parser.exit(1, message + " Папку Bin можно задать через KOMPAS_BIN.\n")

    with args.source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        rows = list(reader)
    if len(rows) != 10 or any(len(row) != 13 for row in rows):
        parser.error("В CSV ожидается 10 строк с номером точки и 12 координатами.")
    if args.target.suffix.lower() != ".tbl":
        parser.error("У выходного файла должно быть расширение .tbl.")

    os.environ.setdefault("ASCON_INSTALL_PATH", str(bin_dir.resolve().parents[1]))
    sys.path.insert(0, str(bin_dir.resolve()))
    import ksapi

    target = args.target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with kompas_session(ksapi, bin_dir.resolve()) as app:
        export_table(rows, target, ksapi, app)
    print(f"Таблица КОМПАС сохранена и проверена: {target.name}")


if __name__ == "__main__":
    main()
