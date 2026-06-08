#!/usr/bin/env python3
"""Диагностика рассинхрона PG / Elasticsearch chunks / Qdrant (план «потеря чанков в ES»).

Сверяет URL из `kirana.config.settings` с тем, что реально отвечает в ES, и опционально
проверяет документ по `chunk_id` или выборку по `source_id` (как страница «Путь данных»).

Запуск из корня репозитория (подхватывается `.env` в CWD через Settings)::

    poetry run python scripts/diagnose_rag_storage.py
    poetry run python scripts/diagnose_rag_storage.py --chunk-id 4623b55e-d3af-4c0a-aa3e-33adcc2f1b4f
    poetry run python scripts/diagnose_rag_storage.py --source-id 2175f366-9f65-4ed2-915a-cb9bdd676b64

Корреляция с логами воркера (подставьте свой source_id)::

    docker compose -f src/kirana/infra/docker/docker-compose.yml logs celery-worker 2>&1 \\
      | rg -i 'Индексация|проиндексированы|bulk chunk|2175f366'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from kirana.config.settings import settings  # noqa: E402
from kirana.database.elastic_search.client import (  # noqa: E402
    CHUNK_INDEX,
    es_chunk_source_id_filter_clause,
)


def _print_config() -> None:
    print("=== Settings (как у процесса, из .env + окружение) ===")
    print(f"  elasticsearch_url:     {settings.elasticsearch_url!r}")
    print(f"  elasticsearch_hosts:   {settings.elasticsearch_hosts!r}")
    print(f"  elasticsearch_base_url: {settings.elasticsearch_base_url()}")
    print(f"  chunk index name:      {CHUNK_INDEX!r}")
    print(f"  qdrant (effective):      {settings.qdrant_http_base_url()}")
    print(f"  qdrant_collection_name: {settings.qdrant_collection_name!r}")
    print(f"  postgres_url (masked):  {_mask_dsn(settings.postgres_url)}")
    print()


def _mask_dsn(url: str) -> str:
    if "@" not in url:
        return url
    head, tail = url.rsplit("@", 1)
    if "://" in head:
        scheme, rest = head.split("://", 1)
        if ":" in rest:
            user, _ = rest.split(":", 1)
            return f"{scheme}://{user}:***@{tail}"
    return "***@" + tail


def _parse_http_body(r: httpx.Response) -> Any:
    if not r.content:
        return None
    try:
        return r.json()
    except ValueError:
        pass
    try:
        return json.loads(r.text)
    except (json.JSONDecodeError, TypeError):
        return r.text


def _get_json(client: httpx.Client, url: str) -> tuple[int, Any]:
    r = client.get(url)
    return r.status_code, _parse_http_body(r)


def _post_json(client: httpx.Client, url: str, payload: dict[str, Any]) -> tuple[int, Any]:
    r = client.post(url, json=payload)
    return r.status_code, _parse_http_body(r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Диагностика ES chunks / Qdrant / настроек RAG.")
    parser.add_argument(
        "--chunk-id",
        type=str,
        default="",
        help="UUID чанка: GET .../chunks/_doc/{id}",
    )
    parser.add_argument(
        "--source-id",
        type=str,
        default="",
        help="UUID source_documents: поиск с фильтром source_id (+ .keyword для старых индексов)",
    )
    args = parser.parse_args()

    _print_config()
    base = settings.elasticsearch_base_url().rstrip("/")

    print("=== Запросы к Elasticsearch ===")
    with httpx.Client(timeout=30.0) as client:
        count_url = f"{base}/{CHUNK_INDEX}/_count"
        status, body = _get_json(client, count_url)
        print(f"GET {count_url}")
        print(f"  HTTP {status}")
        print(f"  {json.dumps(body, ensure_ascii=False, indent=2) if isinstance(body, dict) else body!r}")

        if args.chunk_id.strip():
            try:
                cid = UUID(args.chunk_id.strip())
            except ValueError:
                print(f"\n--chunk-id: некорректный UUID: {args.chunk_id!r}", file=sys.stderr)
                return 2
            doc_url = f"{base}/{CHUNK_INDEX}/_doc/{cid}"
            st2, body2 = _get_json(client, doc_url)
            print(f"\nGET {doc_url}")
            print(f"  HTTP {st2}")
            if isinstance(body2, dict):
                print(json.dumps(body2, ensure_ascii=False, indent=2)[:4000])
            else:
                print(repr(body2)[:4000])

        if args.source_id.strip():
            sid = args.source_id.strip()
            search_url = f"{base}/{CHUNK_INDEX}/_search"
            query_body = {
                "query": es_chunk_source_id_filter_clause(sid),
                "size": 5,
                "track_total_hits": True,
            }
            st3, body3 = _post_json(client, search_url, query_body)
            print(f"\nPOST {search_url}")
            print(f"  body: {json.dumps(query_body, ensure_ascii=False)}")
            print(f"  HTTP {st3}")
            if isinstance(body3, dict):
                total = body3.get("hits", {}).get("total", {})
                tot = total.get("value", total) if isinstance(total, dict) else total
                print(f"  hits.total: {tot}")
                hits = body3.get("hits", {}).get("hits", [])
                preview_len = 120
                for i, h in enumerate(hits[:3]):
                    src = (h.get("_source") or {}).get("text_content_original", "")
                    preview = (src[:preview_len] + "…") if len(str(src)) > preview_len else src
                    print(f"  hit[{i}] _id={h.get('_id')!r} text_preview={preview!r}")
            else:
                print(repr(body3)[:2000])

    print("\n=== Подсказка по логам Celery ===")
    print(
        "Ищите успех/ошибку индексации чанков (подставьте свой source_id):\n"
        "  docker compose -f src/kirana/infra/docker/docker-compose.yml logs celery-worker 2>&1 \\\n"
        "    | rg -i 'Индексация|проиндексированы|Elasticsearch|bulk chunk|StorageError|source_id'",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
