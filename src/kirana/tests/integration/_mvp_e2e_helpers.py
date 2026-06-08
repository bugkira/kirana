"""Общая логика MVP end-to-end: HTTP-пайплайн и наблюдаемые проверки PG/ES/Qdrant.

Используется из test_mvp_e2e_api.py при KIRANA_MVP_E2E / KIRANA_MVP_E2E_OBSERVABLE.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import UUID

import asyncpg
import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from kirana.config.settings import settings
from kirana.database.qdrant.rest_payloads import qdrant_count_points_response_total

HTTP_ACCEPTED = 202
HTTP_SERVICE_UNAVAILABLE = 503


@dataclass
class MvpE2ETimingReport:
    """Замеры стеночного времени для MVP e2e (HTTP + опрос статуса + RAG)."""

    health_sec: float = 0.0
    process_sec: float = 0.0
    poll_count: int = 0
    poll_http_sec: float = 0.0
    poll_sleep_sec: float = 0.0
    poll_wall_sec: float = 0.0
    status_segments: list[dict[str, Any]] = field(default_factory=list)
    rag_sec: float = 0.0
    total_sec: float = 0.0

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "health_sec": round(self.health_sec, 3),
            "process_sec": round(self.process_sec, 3),
            "poll_count": self.poll_count,
            "poll_http_sec": round(self.poll_http_sec, 3),
            "poll_sleep_sec": round(self.poll_sleep_sec, 3),
            "poll_wall_sec": round(self.poll_wall_sec, 3),
            "status_segments": [
                {
                    "status": s.get("status"),
                    "pipeline_stage": s.get("pipeline_stage"),
                    "duration_sec": round(float(s.get("duration_sec", 0)), 3),
                }
                for s in self.status_segments
            ],
            "rag_sec": round(self.rag_sec, 3),
            "total_sec": round(self.total_sec, 3),
        }


def _mvp_e2e_timing_enabled() -> bool:
    return settings.kirana_mvp_e2e_timing


def _print_mvp_e2e_timing_report(report: MvpE2ETimingReport) -> None:
    payload = report.to_jsonable()
    print(
        "[kirana MVP e2e timing] " + json.dumps(payload, ensure_ascii=False),
        file=sys.stderr,
        flush=True,
    )
    lines = [
        "[kirana MVP e2e timing] human:",
        f"  health:        {report.health_sec:8.2f}s",
        f"  process POST:  {report.process_sec:8.2f}s",
        f"  poll loop:     {report.poll_wall_sec:8.2f}s wall "
        f"(HTTP {report.poll_http_sec:.2f}s + sleep {report.poll_sleep_sec:.2f}s, "
        f"{report.poll_count} GETs)",
        f"  RAG POST:      {report.rag_sec:8.2f}s",
        f"  total:         {report.total_sec:8.2f}s",
        "  segments (status / pipeline_stage → duration):",
    ]
    for seg in report.status_segments:
        lines.append(
            f"    {seg.get('status')!r} / {seg.get('pipeline_stage')!r} → "
            f"{float(seg.get('duration_sec', 0)):.2f}s"
        )
    print("\n".join(lines), file=sys.stderr, flush=True)


def mvp_process_payload(filepath: str) -> dict[str, Any]:
    return {
        "filepath": filepath,
        "chunk_size": 500,
        "chunk_overlap": 50,
        "chunker_strategy": "recursive_character",
        "process_only_chunks": True,
    }


def mvp_poll_interval_and_timeout() -> tuple[float, int]:
    return (settings.kirana_mvp_poll_sec, settings.kirana_mvp_timeout_sec)


def mvp_process_filepath_candidates(primary: str) -> list[str]:
    """Пути для POST /documents/process: хостовый (если файл есть), путь внутри типового Docker-тома, опционально env."""
    out: list[str] = []
    seen: set[str] = set()
    p = Path(primary)

    first = str(p.resolve()) if p.is_file() else str(primary)
    if first not in seen:
        seen.add(first)
        out.append(first)

    in_container = f"/app/src/kirana/library/raw/{p.name}"
    if in_container not in seen:
        seen.add(in_container)
        out.append(in_container)

    docker_fp = settings.kirana_mvp_docker_filepath.strip()
    if docker_fp and docker_fp not in seen:
        seen.add(docker_fp)
        out.append(docker_fp)

    return out


def run_process_poll_rag(
    api_base: str,
    payload: dict[str, Any],
) -> tuple[UUID, str, dict[str, Any]]:
    """POST process → poll status → POST RAG. Возвращает source_id, финальный status, тело RAG JSON."""
    poll, timeout_sec = mvp_poll_interval_and_timeout()
    base = api_base.rstrip("/")
    api_v1 = f"{base}/api/v1"
    timing = _mvp_e2e_timing_enabled()
    t_all0 = perf_counter()
    report = MvpE2ETimingReport() if timing else None
    poll_started_at = 0.0
    out: tuple[UUID, str, dict[str, Any]] | None = None
    err: BaseException | None = None

    try:
        with httpx.Client(timeout=120.0) as client:
            # API в compose может быть "healthy", но всё ещё прогреваться (модели, ES, и т.п.).
            # Для стабильности live E2E подождём health с ретраями вместо мгновенного падения.
            t0 = perf_counter()
            last_health_err: BaseException | None = None
            for attempt in range(1, 31):
                try:
                    client.get(f"{api_v1}/health/").raise_for_status()
                    last_health_err = None
                    break
                except httpx.HTTPError as e:  # connection reset/refused/read timeout etc.
                    last_health_err = e
                    time.sleep(2.0)
            if last_health_err is not None:
                raise last_health_err
            if report is not None:
                report.health_sec = perf_counter() - t0

            filepath = str(payload["filepath"])
            candidates = mvp_process_filepath_candidates(filepath)
            proc: httpx.Response | None = None
            errors: list[str] = []
            t0 = perf_counter()
            for fp in candidates:
                body = {**payload, "filepath": fp}
                proc = client.post(f"{api_v1}/documents/process", json=body)
                if proc.status_code == HTTP_ACCEPTED:
                    break
                snippet = (proc.text or "")[:800]
                errors.append(f"{fp!r} -> HTTP {proc.status_code}: {snippet}")
                if proc.status_code != 422 or "Файл не найден" not in (proc.text or ""):
                    break
            if report is not None:
                report.process_sec = perf_counter() - t0
            assert proc is not None
            assert proc.status_code == HTTP_ACCEPTED, (
                "POST /documents/process не принят. Попытки:\n"
                + "\n".join(errors)
                + "\nПодсказка: для Docker задайте INGEST_FILEPATH_HOST_PREFIX (корень репозитория на "
                "хосте) и INGEST_FILEPATH_CONTAINER_PREFIX=/app в .env рядом с compose, либо "
                "KIRANA_MVP_DOCKER_FILEPATH=/app/src/kirana/library/raw/mvp_golden.fb2"
            )
            source_id = UUID(proc.json()["source_id"])

            deadline = time.monotonic() + timeout_sec
            status = ""
            last_payload: dict[str, Any] = {}
            verbose_poll = settings.kirana_mvp_e2e_verbose
            poll_n = 0
            last_progress_log = time.monotonic()
            segment_key: tuple[str, str | None] | None = None
            segment_t0 = perf_counter()
            poll_started_at = perf_counter()
            t_poll_loop0 = poll_started_at

            def _flush_segment(end_wall: float) -> None:
                if report is None or segment_key is None:
                    return
                report.status_segments.append(
                    {
                        "status": segment_key[0],
                        "pipeline_stage": segment_key[1],
                        "duration_sec": end_wall - segment_t0,
                    },
                )

            while time.monotonic() < deadline:
                t_get0 = perf_counter()
                st = client.get(f"{api_v1}/documents/{source_id}/status")
                if report is not None:
                    report.poll_http_sec += perf_counter() - t_get0
                st.raise_for_status()
                last_payload = st.json()
                status = last_payload["status"]
                stage = last_payload.get("pipeline_stage")
                poll_n += 1
                if report is not None:
                    report.poll_count = poll_n
                    pair = (status, stage if isinstance(stage, str) else None)
                    if segment_key is None:
                        segment_key = pair
                        segment_t0 = perf_counter()
                    elif pair != segment_key:
                        _flush_segment(perf_counter())
                        segment_key = pair
                        segment_t0 = perf_counter()
                if verbose_poll and (
                    poll_n == 1 or time.monotonic() - last_progress_log >= 30.0
                ):
                    last_progress_log = time.monotonic()
                    remain = max(0.0, deadline - time.monotonic())
                    print(
                        "[kirana MVP e2e] "
                        f"source_id={source_id} status={status!r} "
                        f"poll#{poll_n} ~{remain:.0f}s left to timeout",
                        flush=True,
                    )
                if status in ("completed", "completed_with_warnings"):
                    if report is not None:
                        _flush_segment(perf_counter())
                    break
                if status == "failed":
                    if report is not None:
                        report.poll_wall_sec = perf_counter() - t_poll_loop0
                    msg = f"Pipeline failed: {last_payload}"
                    raise AssertionError(msg)
                t_sleep0 = perf_counter()
                time.sleep(poll)
                if report is not None:
                    report.poll_sleep_sec += perf_counter() - t_sleep0
            else:
                if report is not None:
                    report.poll_wall_sec = perf_counter() - t_poll_loop0
                msg = f"Timeout waiting for completed, last status={status!r}"
                raise AssertionError(msg)

            if report is not None:
                report.poll_wall_sec = perf_counter() - t_poll_loop0

            t0 = perf_counter()
            rag = client.post(
                f"{api_v1}/rag/query",
                json={
                    "query": "О чём эталонный тестовый текст Kirana MVP?",
                    "filter_metadata": {"source_id": str(source_id)},
                },
            )
            if report is not None:
                report.rag_sec = perf_counter() - t0
            assert rag.status_code != HTTP_SERVICE_UNAVAILABLE, "RAG chain not initialized (LLM / startup)"
            rag.raise_for_status()
            rag_body = rag.json()

            out = (source_id, status, rag_body)
    except BaseException as e:
        err = e
    finally:
        if report is not None:
            if poll_started_at > 0.0 and report.poll_wall_sec == 0.0:
                report.poll_wall_sec = perf_counter() - poll_started_at
            report.total_sec = perf_counter() - t_all0
            _print_mvp_e2e_timing_report(report)
        if err is not None:
            raise err

    assert out is not None
    return out


def assert_rag_response_observable(
    body: dict[str, Any],
    *,
    soft_retrieval: bool = True,
    require_fanout: bool = False,
) -> None:
    """L1: answer присутствует и непустой."""
    assert "answer" in body
    assert isinstance(body["answer"], str)
    assert body["answer"].strip(), "RAG answer is empty"
    assert "query" in body
    if soft_retrieval:
        chunks = body.get("chunks_used") or []
        sources = body.get("sources") or []
        if not chunks and not sources:
            pass
    if require_fanout:
        sources = body.get("sources") or []
        any_fanout = any(
            bool((s.get("metadata") or {}).get("fanout"))
            for s in sources
            if isinstance(s, dict)
        )
        assert any_fanout, (
            "Fan-out expected, but response sources don't contain metadata.fanout=true. "
            "Hint: set env in API process: RAG_ENABLE_QUERY_FANOUT=1 (+ RAG_NUM_PARAPHRASES, RAG_ENABLE_HYDE)."
        )


@dataclass(frozen=True)
class PGObservableSnapshot:
    source_processing_status: str
    processed_doc_id: UUID
    structural_units_count: int
    chunks_count: int
    ner_mentions_count: int


def _postgres_url_for_asyncpg() -> str:
    raw = settings.postgres_url
    return raw.replace("postgresql+asyncpg://", "postgresql://")


def _postgres_url_for_sqlalchemy() -> str:
    return settings.postgres_url


async def _fetch_pg_snapshot_asyncpg(source_id: UUID) -> PGObservableSnapshot:
    dsn = _postgres_url_for_asyncpg()
    conn = await asyncpg.connect(dsn)
    try:
        src = await conn.fetchrow(
            "SELECT processing_status FROM source_documents WHERE source_id = $1",
            source_id,
        )
        assert src is not None, f"source_documents row missing for {source_id}"
        proc = await conn.fetchrow(
            "SELECT processed_doc_id FROM processed_documents WHERE source_id = $1",
            source_id,
        )
        assert proc is not None, f"processed_documents row missing for {source_id}"
        processed_doc_id = proc["processed_doc_id"]
        su = await conn.fetchval(
            "SELECT COUNT(*)::int FROM structural_units WHERE processed_doc_id = $1",
            processed_doc_id,
        )
        ch = await conn.fetchval(
            "SELECT COUNT(*)::int FROM chunks WHERE processed_doc_id = $1",
            processed_doc_id,
        )
        ner = await conn.fetchval(
            """
            SELECT COUNT(*)::int FROM named_entity_mentions nm
            INNER JOIN chunks c ON nm.chunk_id = c.chunk_id
            WHERE c.processed_doc_id = $1
            """,
            processed_doc_id,
        )
        return PGObservableSnapshot(
            source_processing_status=src["processing_status"] or "",
            processed_doc_id=processed_doc_id,
            structural_units_count=int(su or 0),
            chunks_count=int(ch or 0),
            ner_mentions_count=int(ner or 0),
        )
    finally:
        await conn.close()


async def fetch_pg_snapshot(source_id: UUID) -> PGObservableSnapshot:
    """Снимок строк PG для одного source_id (asyncpg)."""
    return await _fetch_pg_snapshot_asyncpg(source_id)


def assert_pg_snapshot(snapshot: PGObservableSnapshot, *, api_reported_status: str) -> None:
    assert snapshot.source_processing_status == api_reported_status, (
        f"PG processing_status {snapshot.source_processing_status!r} != API {api_reported_status!r}"
    )
    assert snapshot.structural_units_count >= 1, "expected at least one structural_unit"
    assert snapshot.chunks_count >= 1, "expected at least one chunk after storage_step"


async def assert_chunks_join_units(engine: AsyncEngine, processed_doc_id: UUID) -> None:
    """Орфанных chunk.unit_id относительно processed_doc быть не должно."""
    async with engine.connect() as conn:
        row = await conn.execute(
            text(
                """
                SELECT COUNT(*)::int FROM chunks c
                INNER JOIN structural_units u ON c.unit_id = u.unit_id
                WHERE c.processed_doc_id = CAST(:pid AS uuid) AND u.processed_doc_id = CAST(:pid AS uuid)
                """,
            ),
            {"pid": str(processed_doc_id)},
        )
        joined = row.scalar_one()
        row2 = await conn.execute(
            text("SELECT COUNT(*)::int FROM chunks WHERE processed_doc_id = CAST(:pid AS uuid)"),
            {"pid": str(processed_doc_id)},
        )
        total = row2.scalar_one()
    assert joined == total, f"chunk/unit join mismatch: joined={joined} total_chunks={total}"


def _elasticsearch_base_url() -> str:
    return settings.elasticsearch_base_url()


def _qdrant_base_url() -> str:
    return settings.qdrant_http_base_url()


def count_es_chunks_by_source_id(
    source_id: UUID,
    *,
    retries: int = 4,
    delay_sec: float = 2.0,
    expect_at_least: int | None = None,
) -> int:
    """Число документов в индексе chunks с term по source_id (retry: refresh ES / догон по expect_at_least)."""
    base = _elasticsearch_base_url()
    url = f"{base}/chunks/_search"
    body: dict[str, Any] = {
        "size": 0,
        "track_total_hits": True,
        "query": {"term": {"source_id": str(source_id)}},
    }
    last_err: str | None = None
    last_val = 0
    with httpx.Client(timeout=30.0) as client:
        for attempt in range(retries):
            try:
                r = client.post(url, json=body)
                r.raise_for_status()
                data = r.json()
                total = data.get("hits", {}).get("total", {})
                last_val = (
                    int(total.get("value", 0)) if isinstance(total, dict) else int(total)
                )
                if expect_at_least is None or last_val >= expect_at_least:
                    return last_val
                if attempt < retries - 1:
                    time.sleep(delay_sec)
            except (httpx.HTTPError, ValueError, TypeError) as e:
                last_err = str(e)
                if attempt < retries - 1:
                    time.sleep(delay_sec)
    if last_err and last_val == 0:
        msg = f"ES chunks count failed after {retries} attempts: {last_err}"
        raise AssertionError(msg)
    return last_val


def count_qdrant_points_by_source_id(source_id: UUID, collection_name: str) -> int:
    """POST /collections/{name}/points/count с фильтром по payload.source_id."""
    base = _qdrant_base_url()
    url = f"{base}/collections/{collection_name}/points/count"
    body: dict[str, Any] = {
        "filter": {
            "must": [
                {
                    "key": "source_id",
                    "match": {"value": str(source_id)},
                },
            ],
        },
        "exact": True,
    }
    with httpx.Client(timeout=30.0) as client:
        r = client.post(url, json=body)
        r.raise_for_status()
        data = r.json()
        return qdrant_count_points_response_total(data)


def run_observable_e2e(api_base: str, filepath: str) -> None:
    """Полный сценарий: HTTP + PG; ES/Qdrant по env-флагам."""
    timing = _mvp_e2e_timing_enabled()
    payload = mvp_process_payload(filepath)
    source_id, api_status, rag_body = run_process_poll_rag(api_base, payload)
    assert_rag_response_observable(rag_body)

    t0 = perf_counter()
    snapshot = asyncio.run(fetch_pg_snapshot(source_id))
    pg_snap_sec = perf_counter() - t0 if timing else 0.0
    assert_pg_snapshot(snapshot, api_reported_status=api_status)

    t0 = perf_counter()
    engine = create_async_engine(_postgres_url_for_sqlalchemy(), pool_pre_ping=True)
    try:
        asyncio.run(assert_chunks_join_units(engine, snapshot.processed_doc_id))
    finally:
        asyncio.run(engine.dispose())
    chunks_join_sec = perf_counter() - t0 if timing else 0.0

    es_sec = 0.0
    if settings.kirana_mvp_e2e_check_es:
        t0 = perf_counter()
        es_count = count_es_chunks_by_source_id(
            source_id,
            expect_at_least=snapshot.chunks_count,
        )
        if timing:
            es_sec = perf_counter() - t0
        assert es_count == snapshot.chunks_count, (
            f"ES chunks index count {es_count} != PG chunks {snapshot.chunks_count}"
        )

    qdrant_sec = 0.0
    if settings.kirana_mvp_e2e_check_qdrant:
        coll = settings.qdrant_collection_name
        t0 = perf_counter()
        q_count = count_qdrant_points_by_source_id(source_id, coll)
        if timing:
            qdrant_sec = perf_counter() - t0
        assert q_count >= 1, f"Qdrant: expected at least 1 point for source_id, got {q_count}"

    if timing:
        extra = {
            "pg_snapshot_sec": round(pg_snap_sec, 3),
            "chunks_join_check_sec": round(chunks_join_sec, 3),
            "es_count_sec": round(es_sec, 3),
            "qdrant_count_sec": round(qdrant_sec, 3),
        }
        print(
            "[kirana MVP e2e timing] observable_followup " + json.dumps(extra, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
