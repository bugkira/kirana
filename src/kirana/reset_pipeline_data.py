"""Сброс данных пайплайна: PostgreSQL (строки документов), индекс ES chunks, точки Qdrant.

Не трогает ``ner_entity_categories`` и ``alembic_version``.

Модуль лежит в корне пакета ``kirana``, чтобы был доступен в Docker-образе Streamlit
(``COPY src/``), даже если подпакет ``kirana.tools`` отсутствует в старом слое образа.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from http import HTTPStatus

import asyncpg
import httpx

from kirana.config.settings import settings

CHUNKS_INDEX = "chunks"
_ES_DELETE_MAX_ATTEMPTS = 8
_ES_DELETE_BASE_DELAY_SEC = 2.0
_ES_DELETE_MAX_DELAY_SEC = 60.0

__all__ = [
    "CHUNKS_INDEX",
    "ResetPipelineReport",
    "postgres_dsn_for_asyncpg",
    "reset_elasticsearch_chunks",
    "reset_pipeline_data_async",
    "reset_pipeline_data_sync",
    "reset_postgres_source_documents",
    "reset_qdrant_points",
]


def postgres_dsn_for_asyncpg(dsn: str) -> str:
    """asyncpg ожидает ``postgresql://``, не ``postgresql+asyncpg://``."""
    return dsn.replace("postgresql+asyncpg://", "postgresql://", 1)


@dataclass
class ResetPipelineReport:
    """Краткий отчёт о шагах сброса."""

    postgres: str = ""
    elasticsearch: str = ""
    qdrant: str = ""
    errors: list[str] = field(default_factory=list)

    def ok(self) -> bool:
        return not self.errors


async def reset_postgres_source_documents(dsn: str) -> str:
    """TRUNCATE source_documents CASCADE — все зависимые таблицы пайплайна."""
    conn = await asyncpg.connect(postgres_dsn_for_asyncpg(dsn))
    try:
        await conn.execute("TRUNCATE TABLE source_documents CASCADE")
    finally:
        await conn.close()
    return "TRUNCATE source_documents CASCADE выполнен."


def _delete_by_query_sleep_after_retry(response: httpx.Response, attempt: int) -> None:
    """Пауза после 429/503: Retry-After или экспоненциальный backoff."""
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            wait_sec = min(float(retry_after), _ES_DELETE_MAX_DELAY_SEC)
        except ValueError:
            pass
        else:
            time.sleep(wait_sec)
            return
    delay = min(
        _ES_DELETE_BASE_DELAY_SEC * (2**attempt),
        _ES_DELETE_MAX_DELAY_SEC,
    )
    time.sleep(delay)


def reset_elasticsearch_chunks(base_url: str, *, rps: float | None = None) -> str:
    """Удаляет все документы из индекса ``chunks`` (delete_by_query match_all).

    Троттлинг ``requests_per_second`` и повторы при 429/503 снижают отказы ES.
    """
    base = base_url.rstrip("/")
    eff_rps = settings.kirana_es_delete_by_query_rps if rps is None else rps
    try:
        rps_val = float(eff_rps)
    except (TypeError, ValueError):
        rps_val = 500.0
    url = f"{base}/{CHUNKS_INDEX}/_delete_by_query"
    params = {"requests_per_second": str(rps_val), "wait_for_completion": "true"}
    body: dict = {"query": {"match_all": {}}}
    with httpx.Client(timeout=300.0) as client:
        for attempt in range(_ES_DELETE_MAX_ATTEMPTS):
            r = client.post(url, params=params, json=body)
            if r.status_code == HTTPStatus.NOT_FOUND:
                return "Индекс chunks отсутствует — пропуск."
            if r.status_code in (HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE):
                if attempt + 1 >= _ES_DELETE_MAX_ATTEMPTS:
                    r.raise_for_status()
                _delete_by_query_sleep_after_retry(r, attempt)
                continue
            r.raise_for_status()
            data = r.json()
            deleted = data.get("deleted", 0)
            return f"Elasticsearch chunks: удалено документов (deleted)={deleted}."
        msg = "Elasticsearch delete_by_query: цикл завершился без ответа"
        raise RuntimeError(msg)


def reset_qdrant_points(base_url: str, collection_name: str) -> str:
    """Удаляет все точки в коллекции (filter {{}} = все точки)."""
    base = base_url.rstrip("/")
    url = f"{base}/collections/{collection_name}/points/delete"
    body: dict = {"filter": {}}
    with httpx.Client(timeout=120.0) as client:
        r = client.post(url, json=body, params={"wait": "true"})
        if r.status_code == HTTPStatus.NOT_FOUND:
            return f"Коллекция Qdrant {collection_name!r} не найдена — пропуск."
        r.raise_for_status()
        return f"Qdrant коллекция {collection_name!r}: точки удалены (filter=all)."


async def reset_pipeline_data_async(
    *,
    postgres_dsn: str,
    elasticsearch_base_url: str,
    qdrant_base_url: str,
    qdrant_collection_name: str,
) -> ResetPipelineReport:
    """Полный сброс: PG → ES → Qdrant. Ошибка на шаге добавляется в ``errors``."""
    report = ResetPipelineReport()
    try:
        report.postgres = await reset_postgres_source_documents(postgres_dsn)
    except Exception as e:  # noqa: BLE001
        report.errors.append(f"PostgreSQL: {e!s}")
        report.postgres = f"Ошибка: {e!s}"

    try:
        report.elasticsearch = reset_elasticsearch_chunks(elasticsearch_base_url)
    except Exception as e:  # noqa: BLE001
        report.errors.append(f"Elasticsearch: {e!s}")
        report.elasticsearch = f"Ошибка: {e!s}"

    try:
        report.qdrant = reset_qdrant_points(qdrant_base_url, qdrant_collection_name)
    except Exception as e:  # noqa: BLE001
        report.errors.append(f"Qdrant: {e!s}")
        report.qdrant = f"Ошибка: {e!s}"

    return report


def reset_pipeline_data_sync(
    *,
    postgres_dsn: str,
    elasticsearch_base_url: str,
    qdrant_base_url: str,
    qdrant_collection_name: str,
) -> ResetPipelineReport:
    """Синхронная обёртка для Streamlit и скриптов без своего event loop."""
    return asyncio.run(
        reset_pipeline_data_async(
            postgres_dsn=postgres_dsn,
            elasticsearch_base_url=elasticsearch_base_url,
            qdrant_base_url=qdrant_base_url,
            qdrant_collection_name=qdrant_collection_name,
        ),
    )
