#!/usr/bin/env python3
# ruff: noqa: T201, PLR0911, PLR2004 — CLI smoke script
"""Сквозная проверка MVP: POST /documents/process → poll status → POST /rag/query.

Требования:
  - Запущены API, Celery worker, PostgreSQL, Redis, RabbitMQ, Elasticsearch, Qdrant.
  - LLM доступен с теми же настройками, что у воркера.
  - Файл mvp_golden.fb2 доступен по переданному пути на машине, где выполняется
    валидация API (и по тому же пути видит Celery worker).

Примеры:
  python scripts/mvp_e2e_smoke.py --base-url http://localhost:8000
  # API в Docker, скрипт с хоста — путь как внутри контейнера, без проверки файла на хосте:
  python scripts/mvp_e2e_smoke.py \\
    --base-url http://127.0.0.1:8000 \\
    --container-filepath /app/src/kirana/library/raw/mvp_golden.fb2
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

try:
    import httpx
except ImportError as e:
    print("Нужен пакет httpx: poetry add httpx или pip install httpx", file=sys.stderr)
    raise SystemExit(1) from e


def _default_fb2_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    fixture = root / "tests" / "fixtures" / "mvp_golden.fb2"
    if fixture.is_file():
        return fixture
    return root / "src" / "kirana" / "library" / "raw" / "mvp_golden.fb2"


def main() -> int:
    parser = argparse.ArgumentParser(description="Kirana MVP e2e smoke (FB2 → RAG)")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Базовый URL API (без завершающего /)",
    )
    path_group = parser.add_mutually_exclusive_group()
    path_group.add_argument(
        "--filepath",
        type=Path,
        default=None,
        help="Путь к .fb2 на этой машине (resolve + проверка exists); для API в Docker см. --container-filepath",
    )
    path_group.add_argument(
        "--container-filepath",
        type=str,
        default="",
        metavar="PATH",
        help="Путь к .fb2 как видит контейнер API/worker; не проверяется на хосте",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Максимум секунд ожидания completed",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=3.0,
        help="Интервал опроса статуса, сек",
    )
    args = parser.parse_args()

    container_fp = (args.container_filepath or "").strip()
    if container_fp:
        path_for_api = container_fp
    else:
        filepath = (args.filepath or _default_fb2_path()).resolve()
        if not filepath.is_file():
            print(f"Файл не найден: {filepath}", file=sys.stderr)
            return 2
        path_for_api = str(filepath)

    base = args.base_url.rstrip("/")
    api_v1 = f"{base}/api/v1"

    payload: dict[str, Any] = {
        "filepath": path_for_api,
        "chunk_size": 500,
        "chunk_overlap": 50,
        "chunker_strategy": "recursive_character",
        "process_only_chunks": True,
    }

    with httpx.Client(timeout=120.0) as client:
        health = client.get(f"{api_v1}/health/")
        health.raise_for_status()

        proc = client.post(f"{api_v1}/documents/process", json=payload)
        if proc.status_code != 202:
            print(proc.text, file=sys.stderr)
            proc.raise_for_status()
        source_id = UUID(proc.json()["source_id"])
        print(f"process accepted: source_id={source_id}")

        deadline = time.monotonic() + args.timeout
        status_payload: dict[str, Any] = {}
        while time.monotonic() < deadline:
            st = client.get(f"{api_v1}/documents/{source_id}/status")
            st.raise_for_status()
            status_payload = st.json()
            status = status_payload.get("status", "")
            print(f"status: {status}")
            if status in ("completed", "completed_with_warnings"):
                break  # см. ProcessingStatus в kirana.processing.common.models
            if status == "failed":
                print(status_payload, file=sys.stderr)
                return 3
            time.sleep(args.poll_interval)
        else:
            print("Таймаут ожидания completed", file=sys.stderr)
            return 4

        rag_body = {
            "query": "О чём эталонный тестовый текст Kirana MVP?",
            "filter_metadata": {"source_id": str(source_id)},
        }
        rag = client.post(f"{api_v1}/rag/query", json=rag_body)
        if rag.status_code == 503:
            print(
                "RAG недоступен (503): проверьте LLM при старте API (OPENAI_BASE_URL / ключ).",
                file=sys.stderr,
            )
            return 5
        rag.raise_for_status()
        answer = rag.json().get("answer", "")
        print("rag answer (prefix):", (answer[:500] + "…") if len(answer) > 500 else answer)

    print("MVP smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
