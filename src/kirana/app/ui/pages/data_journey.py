"""Песочница «Путь данных»: сброс хранилищ, обработка golden FB2, превью PG/ES/Qdrant, RAG."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import streamlit as st

from kirana.app import api_client, config
from kirana.app.ui import theme
from kirana.config.settings import settings
from kirana.database.elastic_search.client import es_chunk_source_id_filter_clause
from kirana.database.qdrant.rest_payloads import qdrant_count_points_response_total
from kirana.reset_pipeline_data import postgres_dsn_for_asyncpg, reset_pipeline_data_sync

CUSTOM_CSS = theme.CUSTOM_CSS

_DEFAULT_GOLDEN_DOCKER = "/app/src/kirana/library/raw/mvp_golden.fb2"


def _journey_stage_label(snapshot: dict[str, Any]) -> str:
    raw = snapshot.get("pipeline_stage")
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    return "(этап не указан)"


def _render_journey_poll_progress(
    *,
    snap: dict[str, Any],
    stt: str,
    completed_segments: list[tuple[str, float]],
    open_stage: str | None,
    open_started_at: float | None,
    poll_start: float,
    done: bool,
) -> str:
    """Текст markdown: статус, индексация, список закрытых этапов и длительность текущего открытого."""
    stage_now = _journey_stage_label(snap)
    lines: list[str] = [
        f"**Статус:** `{stt}`",
        f"**Этап (сейчас):** `{stage_now}`",
    ]
    if snap.get("indexing_status"):
        lines.append(f"**Индексация:** `{snap['indexing_status']}`")
    if snap.get("indexing_error"):
        lines.append(f"**Ошибка индексации:** `{snap['indexing_error']}`")

    lines.append(
        "\n**Этапы по времени** (отрезок закрывается при смене `pipeline_stage` в API; шаг опроса 5 с):\n",
    )
    if not completed_segments:
        lines.append("- *ещё нет завершённых отрезков — смены этапа не было*\n")
    else:
        for idx, (seg, sec) in enumerate(completed_segments, start=1):
            lines.append(f"{idx}. `{seg}` — **{sec:.1f}** с")

    now = time.monotonic()
    if not done and open_stage is not None and open_started_at is not None:
        cur_elapsed = now - open_started_at
        lines.append(f"\n**Идёт сейчас** (`{open_stage}`): **{cur_elapsed:.1f}** с")

    total = now - poll_start
    lines.append(f"\n_С начала опроса UI: **{total:.1f}** с_")
    return "\n".join(lines)


def _postgres_url() -> str:
    return settings.postgres_url.strip()


def _elasticsearch_base_url() -> str:
    return settings.elasticsearch_base_url()


def _qdrant_base_url() -> str:
    return settings.qdrant_http_base_url()


def _qdrant_collection() -> str:
    return settings.qdrant_collection_name


def _jsonify_row(r: Any) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in dict(r).items():
        if isinstance(v, uuid.UUID):
            d[k] = str(v)
        elif isinstance(v, datetime):
            d[k] = v.isoformat()
        else:
            d[k] = v
    return d


def _default_golden_path() -> str:
    candidate = Path(config.LIBRARY_RAW_DIR) / "mvp_golden.fb2"
    if candidate.is_file():
        return str(candidate.resolve())
    return _DEFAULT_GOLDEN_DOCKER


async def _pg_snapshot(source_id: uuid.UUID) -> dict[str, Any]:
    """Счётчики и короткие выборки по source_id."""
    dsn = _postgres_url()
    if not dsn:
        return {"_error": "POSTGRES_URL не задан"}
    conn = await asyncpg.connect(postgres_dsn_for_asyncpg(dsn))
    try:
        out: dict[str, Any] = {}

        src = await conn.fetchrow(
            "SELECT source_id, filepath, original_filename, processing_status, error_message, "
            "added_timestamp FROM source_documents WHERE source_id = $1",
            source_id,
        )
        out["source_documents"] = [_jsonify_row(src)] if src else []

        proc = await conn.fetchrow(
            "SELECT * FROM processed_documents WHERE source_id = $1",
            source_id,
        )
        out["processed_documents"] = [_jsonify_row(proc)] if proc else []

        if not proc:
            out["_note"] = "Нет processed_documents — дальше пусто до завершения пайплайна."
            return out

        pid = proc["processed_doc_id"]

        n_units = await conn.fetchval(
            "SELECT COUNT(*)::int FROM structural_units WHERE processed_doc_id = $1",
            pid,
        )
        n_chunks = await conn.fetchval(
            "SELECT COUNT(*)::int FROM chunks WHERE processed_doc_id = $1",
            pid,
        )
        n_mentions = await conn.fetchval(
            """
            SELECT COUNT(*)::int FROM named_entity_mentions nm
            JOIN chunks c ON nm.chunk_id = c.chunk_id
            WHERE c.processed_doc_id = $1
            """,
            pid,
        )
        n_entities = await conn.fetchval(
            "SELECT COUNT(*)::int FROM entities WHERE processed_doc_id = $1",
            pid,
        )
        n_links = await conn.fetchval(
            """
            SELECT COUNT(*)::int FROM internal_links il
            JOIN chunks c ON il.source_chunk_id = c.chunk_id
            WHERE c.processed_doc_id = $1
            """,
            pid,
        )
        out["counts"] = {
            "structural_units": n_units,
            "chunks": n_chunks,
            "named_entity_mentions": n_mentions,
            "entities": n_entities,
            "internal_links": n_links,
        }

        units = await conn.fetch(
            "SELECT unit_id, unit_type, sequence_order, title FROM structural_units "
            "WHERE processed_doc_id = $1 ORDER BY sequence_order LIMIT 8",
            pid,
        )
        out["structural_units_sample"] = [_jsonify_row(r) for r in units]

        chunks = await conn.fetch(
            "SELECT chunk_id, unit_id, sequence_order_in_unit, chunking_method, token_count "
            "FROM chunks WHERE processed_doc_id = $1 ORDER BY sequence_order_in_unit LIMIT 8",
            pid,
        )
        out["chunks_sample"] = [_jsonify_row(r) for r in chunks]

        mentions = await conn.fetch(
            """
            SELECT nm.entity_text, nm.entity_type, nm.confidence_score
            FROM named_entity_mentions nm
            JOIN chunks c ON nm.chunk_id = c.chunk_id
            WHERE c.processed_doc_id = $1
            LIMIT 12
            """,
            pid,
        )
        out["mentions_sample"] = [_jsonify_row(r) for r in mentions]

        return out
    finally:
        await conn.close()


def _run_pg_snapshot(source_id: str) -> dict[str, Any]:
    try:
        sid = uuid.UUID(source_id)
    except ValueError:
        return {"_error": f"Некорректный source_id: {source_id}"}
    return asyncio.run(_pg_snapshot(sid))


def _es_search_sample(source_id: str) -> dict[str, Any]:
    base = _elasticsearch_base_url()
    url = f"{base}/chunks/_search"
    body: dict[str, Any] = {
        "size": 2,
        "query": es_chunk_source_id_filter_clause(source_id),
        "track_total_hits": True,
    }
    try:
        with httpx.Client(timeout=30.0) as client:
            r = client.post(url, json=body)
            if r.status_code == HTTPStatus.NOT_FOUND:
                return {
                    "_error": "Индекс chunks не найден",
                    "raw_status": HTTPStatus.NOT_FOUND.value,
                }
            r.raise_for_status()
            data = r.json()
            total = data.get("hits", {}).get("total", {})
            total_val = total.get("value", 0) if isinstance(total, dict) else int(total)
            hits = data.get("hits", {}).get("hits", [])
            slim = []
            for h in hits:
                src = h.get("_source", {})
                slim.append(
                    {
                        "_id": h.get("_id"),
                        "source_id": src.get("source_id"),
                        "chunk_id": src.get("chunk_id"),
                        "keys": list(src.keys())[:20],
                    },
                )
            return {"total": total_val, "sample_hits": slim, "raw_first_hit_source": hits[0]["_source"] if hits else None}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def _qdrant_sample(source_id: str) -> dict[str, Any]:
    base = _qdrant_base_url()
    coll = _qdrant_collection()
    count_url = f"{base}/collections/{coll}/points/count"
    count_body = {
        "filter": {
            "must": [{"key": "source_id", "match": {"value": source_id}}],
        },
        "exact": True,
    }
    try:
        with httpx.Client(timeout=30.0) as client:
            cr = client.post(count_url, json=count_body)
            if cr.status_code == HTTPStatus.NOT_FOUND:
                return {"_error": f"Коллекция {coll} не найдена", "count": 0}
            cr.raise_for_status()
            count = qdrant_count_points_response_total(cr.json())

            scroll_url = f"{base}/collections/{coll}/points/scroll"
            sr = client.post(
                scroll_url,
                json={
                    "filter": {
                        "must": [{"key": "source_id", "match": {"value": source_id}}],
                    },
                    "limit": 2,
                    "with_payload": True,
                    "with_vector": False,
                },
            )
            sr.raise_for_status()
            points = sr.json().get("result", {}).get("points", [])
            shown = []
            for p in points:
                pl = dict(p.get("payload") or {})
                if "vector" in pl:
                    pl["vector"] = f"<{len(pl['vector'])} dims>" if isinstance(pl["vector"], list) else pl["vector"]
                shown.append({"id": p.get("id"), "payload": pl})
            return {"count": count, "sample_points": shown}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e), "count": 0}


def page_data_journey() -> None:  # noqa: C901, PLR0912, PLR0915 — линейный сценарий из нескольких шагов UI
    st.header("🧭 Путь данных")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        "Пошагово: **очистить** следы пайплайна в PostgreSQL / Elasticsearch / Qdrant, "
        "запустить **обработку** эталонного FB2, посмотреть **что появилось** в каждом хранилище, "
        "затем задать **вопрос RAG** и увидеть сырой JSON ответа.",
    )

    if "journey_source_id" not in st.session_state:
        st.session_state.journey_source_id = ""

    st.subheader("Шаг 0 · Переменные окружения")
    pg = _postgres_url()
    if not pg:
        st.error(
            "Для чтения PostgreSQL задайте **postgres_url** в `.env` / окружении "
            "(в docker-compose для streamlit переменные должны совпадать с API). "
            "Сброс и превью PG без DSN недоступны.",
        )
    else:
        st.caption("postgres_url задан — превью PG доступно.")
    st.caption(f"Elasticsearch: `{_elasticsearch_base_url()}` · Qdrant: `{_qdrant_base_url()}` / `{_qdrant_collection()}`")

    st.divider()
    st.subheader("Шаг 1 · Сброс данных пайплайна")
    st.warning("Удаляются все **source_documents** (CASCADE), все документы в индексе **chunks**, все точки в коллекции Qdrant. **ner_entity_categories** не трогаем.")
    confirm = st.checkbox("Понимаю последствия и хочу выполнить сброс", key="journey_confirm_reset")
    if st.button("Выполнить сброс", type="primary", disabled=not confirm or not pg):
        if not pg:
            st.error("Нет POSTGRES_URL.")
        else:
            with st.spinner("Сброс…"):
                report = reset_pipeline_data_sync(
                    postgres_dsn=pg,
                    elasticsearch_base_url=_elasticsearch_base_url(),
                    qdrant_base_url=_qdrant_base_url(),
                    qdrant_collection_name=_qdrant_collection(),
                )
            st.text(report.postgres)
            st.text(report.elasticsearch)
            st.text(report.qdrant)
            if report.errors:
                for e in report.errors:
                    st.error(e)
            else:
                st.success("Сброс завершён.")
            st.session_state.journey_source_id = ""

    st.divider()
    st.subheader("Шаг 2 · Обработка эталонного FB2")
    default_path = _default_golden_path()
    filepath = st.text_input("Путь к FB2 (в контейнере API/worker)", value=default_path, key="journey_fb2_path")
    if st.button("Отправить в обработку"):
        result = api_client.process_document(
            filepath,
            chunk_size=500,
            chunk_overlap=50,
            chunker_strategy="recursive_character",
            process_only_chunks=True,
        )
        if result.get("_client_error"):
            st.error(result["_client_error"])
        else:
            sid = result.get("source_id")
            if sid:
                st.session_state.journey_source_id = str(sid)
                st.success(f"Принято. source_id: `{sid}`")
            else:
                st.json(result)

    st.text_input(
        "source_id (подставляется после отправки; можно вставить вручную)",
        key="journey_source_id",
    )
    sid = (st.session_state.journey_source_id or "").strip()

    if sid and st.button("Опрашивать статус до завершения (до ~10 мин)"):
        prog = st.progress(0)
        detail_box = st.empty()
        max_checks = 120
        poll_start = time.monotonic()
        open_stage: str | None = None
        open_started_at: float | None = None
        completed_segments: list[tuple[str, float]] = []

        for i in range(max_checks):
            snap = api_client.get_document_status(sid)
            if snap and snap.get("_client_error"):
                detail_box.error(snap["_client_error"])
                break
            if not snap:
                time.sleep(5)
                continue
            stt = snap.get("status", "?")
            now = time.monotonic()
            stage_label = _journey_stage_label(snap)

            if open_stage is None:
                open_stage = stage_label
                open_started_at = now
            elif stage_label != open_stage and open_started_at is not None:
                completed_segments.append((open_stage, now - open_started_at))
                open_stage = stage_label
                open_started_at = now

            terminal = stt in ("completed", "completed_with_warnings", "failed")
            display_completed = list(completed_segments)
            display_open_stage = open_stage
            display_open_start = open_started_at
            if terminal and open_stage is not None and open_started_at is not None:
                display_completed = [*completed_segments, (open_stage, now - open_started_at)]
                display_open_stage = None
                display_open_start = None

            detail_box.markdown(
                _render_journey_poll_progress(
                    snap=snap,
                    stt=stt,
                    completed_segments=display_completed,
                    open_stage=display_open_stage,
                    open_started_at=display_open_start,
                    poll_start=poll_start,
                    done=terminal,
                ),
            )
            prog.progress(min(100, int(100 * (i + 1) / max_checks)))
            if terminal:
                if open_stage is not None and open_started_at is not None:
                    completed_segments.append((open_stage, now - open_started_at))
                    open_stage = None
                    open_started_at = None
                st.json(snap)
                break
            time.sleep(5)
        else:
            st.warning("Таймаут опроса — проверьте Flower или страницу «Документы».")

    st.divider()
    st.subheader("Шаг 3 · PostgreSQL (по source_id)")
    if sid and pg and st.button("Загрузить снимок PG"):
        snap = _run_pg_snapshot(sid)
        if snap.get("_error"):
            st.error(snap["_error"])
        else:
            st.json(snap)
    elif not sid:
        st.caption("Укажите source_id после обработки.")
    else:
        st.caption("Нет POSTGRES_URL — пропуск.")

    st.divider()
    st.subheader("Шаг 4 · Elasticsearch (индекс chunks)")
    if sid and st.button("Запрос к ES"):
        st.json(_es_search_sample(sid))

    st.divider()
    st.subheader("Шаг 5 · Qdrant")
    if sid and st.button("Счётчик и образцы точек"):
        st.json(_qdrant_sample(sid))

    st.divider()
    st.subheader("Шаг 6 · RAG")
    if not sid:
        st.caption("Нужен source_id для фильтра.")
    else:
        q = st.text_input(
            "Вопрос",
            value="О чём эталонный тестовый текст Kirana MVP?",
            key="journey_rag_q",
        )
        if st.button("Спросить ассистента"):
            fm = {"source_id": sid}
            resp = api_client.rag_query(q, top_k=5, filter_metadata=fm)
            if resp and resp.get("_client_error"):
                st.error(resp["_client_error"])
            elif resp:
                st.markdown("### Ответ")
                st.write(resp.get("answer", "—"))
                with st.expander("Полный JSON ответа"):
                    st.code(json.dumps(resp, ensure_ascii=False, indent=2), language="json")
            else:
                st.warning("Пустой ответ.")
