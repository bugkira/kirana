"""Точка входа для запуска приложения Kirana через python -m kirana.

Использование:     python -m kirana api          # Запустить только API
python -m kirana streamlit    # Запустить только Streamlit     python -m
kirana              # Показать справку
"""

import os
import subprocess
import sys
from pathlib import Path

# Определяем путь к директории проекта
KIRANA_DIR = Path(__file__).parent
# Определяем корневую директорию src/ для установки PYTHONPATH
SRC_DIR = KIRANA_DIR.parent

# Минимум аргументов CLI: команда + подкоманда (api/streamlit)
MIN_CLI_ARGS = 2

# Устанавливаем PYTHONPATH для правильного импорта модулей
if str(SRC_DIR) not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"


def _api_command() -> list[str]:
    """Аргументы для запуска API (только литералы и пути, без пользовательского
    ввода)."""
    from kirana.config.settings import settings

    return [
        sys.executable,
        "-m",
        "uvicorn",
        "kirana.api.main:app",
        "--reload",
        "--host",
        settings.api_host,
        "--port",
        str(settings.api_port),
    ]


def run_api() -> None:
    """Запустить API сервер."""
    subprocess.run(
        _api_command(),
        cwd=KIRANA_DIR,
        check=False,
    )


def _streamlit_command() -> list[str]:
    """Аргументы для запуска Streamlit (только литералы и пути, без
    пользовательского ввода)."""
    from kirana.config.settings import settings

    streamlit_app = KIRANA_DIR / "streamlit_app.py"
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(streamlit_app),
        "--server.port",
        "8501",
        "--server.address",
        settings.api_host,
    ]


def run_streamlit() -> None:
    """Запустить Streamlit веб-интерфейс."""
    streamlit_app = KIRANA_DIR / "streamlit_app.py"
    if not streamlit_app.exists():
        sys.exit(1)
    subprocess.run(
        _streamlit_command(),
        cwd=KIRANA_DIR,
        check=False,
    )


def show_help() -> None:
    """Показать справку."""


def main() -> None:
    """Главная функция."""
    if len(sys.argv) < MIN_CLI_ARGS:
        show_help()
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "api":
        run_api()
    elif command == "streamlit":
        run_streamlit()
    else:
        show_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
