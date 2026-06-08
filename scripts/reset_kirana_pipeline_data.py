#!/usr/bin/env python3
"""CLI: сброс данных пайплайна Kirana (PG + ES chunks + Qdrant points).

Пример::

    export $(grep -v '^#' .env | xargs)  # осторожно с пробелами в значениях
    poetry run python scripts/reset_kirana_pipeline_data.py --yes

Переменные окружения (если не переданы флаги):

- POSTGRES_URL
- ELASTICSEARCH_HOSTS (первая строка URL или одна строка)
- Qdrant: QDRANT_HOST, QDRANT_PORT или KIRANA_MVP_QDRANT_URL
- QDRANT_COLLECTION_NAME
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# корень репозитория → PYTHONPATH для kirana
_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from kirana.reset_pipeline_data import reset_pipeline_data_sync


def _es_base_url() -> str:
    raw = os.environ.get("ELASTICSEARCH_HOSTS", "http://127.0.0.1:9200")
    if isinstance(raw, str) and "," in raw:
        return raw.split(",")[0].strip().rstrip("/")
    return str(raw).rstrip("/")


def _qdrant_base_url() -> str:
    explicit = os.environ.get("KIRANA_MVP_QDRANT_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    host = os.environ.get("QDRANT_HOST", "127.0.0.1")
    port = os.environ.get("QDRANT_PORT", "6333")
    return f"http://{host}:{port}".rstrip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description="Сброс данных пайплайна Kirana")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Подтвердить деструктивное действие (обязательно)",
    )
    parser.add_argument("--postgres-url", default=os.environ.get("POSTGRES_URL", ""))
    parser.add_argument("--elasticsearch", default=None, help="Базовый URL ES")
    parser.add_argument("--qdrant", default=None, help="Базовый URL Qdrant HTTP")
    parser.add_argument(
        "--collection",
        default=os.environ.get("QDRANT_COLLECTION_NAME", "kirana_chunks_default"),
    )
    args = parser.parse_args()

    if not args.yes:
        print("Отказ: укажите --yes для подтверждения сброса.", file=sys.stderr)
        return 2

    if not args.postgres_url:
        print("Отказ: задайте POSTGRES_URL или --postgres-url.", file=sys.stderr)
        return 2

    es_url = (args.elasticsearch or _es_base_url()).rstrip("/")
    qdrant_url = (args.qdrant or _qdrant_base_url()).rstrip("/")

    report = reset_pipeline_data_sync(
        postgres_dsn=args.postgres_url,
        elasticsearch_base_url=es_url,
        qdrant_base_url=qdrant_url,
        qdrant_collection_name=args.collection,
    )

    print("PostgreSQL:", report.postgres)
    print("Elasticsearch:", report.elasticsearch)
    print("Qdrant:", report.qdrant)
    if report.errors:
        for err in report.errors:
            print("ОШИБКА:", err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
