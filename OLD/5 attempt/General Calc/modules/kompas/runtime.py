"""Поиск SDK и общий сеанс КОМПАС. Импорт модуля не запускает приложение."""

import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep


def load_sdk(*, optional=False):
    """Возвращает пару SDK, Bin или None при отсутствии необязательной установки."""
    configured = os.environ.get("KOMPAS_BIN")
    candidates = (
        [Path(configured)] if configured else sorted(Path("/opt/ascon").glob("kompas3d-v*/Bin"), reverse=True)
    )
    bin_dir = next((p.resolve() for p in candidates if (p / "ksapi.py").is_file()), None)
    if bin_dir is None:
        if optional and not configured:
            return None
        raise FileNotFoundError("Укажите каталог Bin с ksapi.py через KOMPAS_BIN.")
    os.environ.setdefault("ASCON_INSTALL_PATH", str(bin_dir.parent))
    sys.path.insert(0, str(bin_dir))
    try:
        import ksapi
    finally:
        sys.path.pop(0)
    return ksapi, bin_dir


@contextmanager
def kompas_session(sdk, bin_dir):
    app = sdk.GetKompas()
    if app is not None:
        yield app
        return

    program = next((bin_dir / name for name in ("kStudy", "kKompas") if (bin_dir / name).is_file()), None)
    if program is None:
        raise RuntimeError("В папке Bin не найдено приложение КОМПАС-3D.")
    with TemporaryDirectory(prefix="turbine-kompas-") as config:
        # Сохраняем настройки установленного КОМПАС в изолированном сеансе экспорта.
        preferences = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ascon"
        if preferences.is_dir():
            # Файл рабочего стола восстанавливает вкладки и блокирует оригиналы при запуске.
            shutil.copytree(
                preferences, Path(config) / "ascon", ignore=shutil.ignore_patterns("*.dsk", "recent_files.xml")
            )
        env = dict(os.environ, XDG_CONFIG_HOME=config)
        if env.get("DISPLAY"):
            env.setdefault("QT_QPA_PLATFORM", "xcb")
        process = subprocess.Popen(
            [str(program)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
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
            raise RuntimeError("Не удалось запустить КОМПАС-3D для экспорта.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
