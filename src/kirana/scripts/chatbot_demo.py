"""Демо чат-бота по тексту: загружает короткий рассказ, запускает обработку,
задаёт вопросы через RAG. Запуск: python scripts/chatbot_demo.py.

Требования:
- API Kirana запущен (uvicorn или make run-app)
- Celery worker запущен (обрабатывает документы)
- PostgreSQL, Elasticsearch, Qdrant, Redis (или RabbitMQ) доступны
- LLM настроен в .env (например LLM_PROVIDER=local, OPENAI_BASE_URL=http://192.168.1.151:1234, LLM_MODEL_NAME=qwen/qwen3-1.7b)

Запуск:
  cd src/kirana && python scripts/chatbot_demo.py
  # или с указанием URL API:
  KIRANA_API_URL=http://localhost:8000 python scripts/chatbot_demo.py
"""

import contextlib
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit(1)

_SRC = Path(__file__).resolve().parent.parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kirana.config.settings import settings

# Путь к рассказу (рядом со скриптом)
SCRIPT_DIR = Path(__file__).resolve().parent
STORY_PATH = SCRIPT_DIR / "chatbot_demo_story.txt"
# Каталог для загрузок (как в Streamlit); путь должен быть доступен и API, и Celery worker
LIBRARY_RAW = Path(__file__).resolve().parent.parent / "library" / "raw"

API_URL = settings.kirana_api_url.rstrip("/")
API_V1 = f"{API_URL}/api/v1"
POLL_INTERVAL = settings.chatbot_demo_poll_interval_sec
POLL_MAX_WAIT = settings.chatbot_demo_poll_max_wait_sec

QUESTIONS = [
    "Где жил Иван?",
    "Что Иван нашёл на берегу?",
    "Как звали девочку и что за кораблик?",
    "Как часто Мария приезжала к Ивану?",
]


def main() -> None:
    if not STORY_PATH.exists():
        sys.exit(1)

    LIBRARY_RAW.mkdir(parents=True, exist_ok=True)
    dest = LIBRARY_RAW / f"demo_story_{int(time.time())}.txt"
    dest.write_text(STORY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    # Когда API и Celery в Docker, путь к файлу — внутри контейнера (volume: library -> /app/src/kirana/library)
    filepath_for_api = settings.kirana_filepath_for_api or f"/app/src/kirana/library/raw/{dest.name}"

    # 1) Отправить документ на обработку
    try:
        r = requests.post(
            f"{API_V1}/documents/process",
            json={
                "filepath": filepath_for_api,
                "chunk_size": 500,
                "chunk_overlap": 50,
                "chunker_strategy": "recursive_character",
            },
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        source_id = data.get("source_id")
        if not source_id:
            sys.exit(1)
    except requests.RequestException as e:
        if hasattr(e, "response") and e.response is not None:
            with contextlib.suppress(Exception):
                pass
        sys.exit(1)

    # 2) Ждать завершения обработки
    start = time.time()
    while time.time() - start < POLL_MAX_WAIT:
        try:
            r = requests.get(f"{API_V1}/documents/{source_id}/status", timeout=10)
            r.raise_for_status()
            st = r.json().get("status")
            if st == "completed":
                break
            if st == "failed":
                r.json().get("error_message", "Неизвестная ошибка")
                sys.exit(1)
        except requests.RequestException:
            pass
        time.sleep(POLL_INTERVAL)
    else:
        sys.exit(1)

    # 3) RAG-вопросы
    for q in QUESTIONS:
        try:
            r = requests.post(
                f"{API_V1}/rag/query",
                json={"query": q},
                timeout=60,
            )
            r.raise_for_status()
            r.json().get("answer", "—")
        except requests.RequestException as e:
            if hasattr(e, "response") and e.response is not None:
                with contextlib.suppress(Exception):
                    pass


if __name__ == "__main__":
    main()
