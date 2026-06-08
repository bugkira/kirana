# src/kirana/rag/retriever.py

import asyncio
import logging
import operator
import time
from typing import TYPE_CHECKING, Any, Optional, cast
from uuid import UUID

import nest_asyncio
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from qdrant_client.http import models as rest_models

from kirana.core.cache import generate_cache_key, get_from_cache, set_to_cache
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError
from kirana.database.qdrant.client import VectorDBClient
from kirana.processing.vectorizers.base import BaseVectorizer
from kirana.rag.text_enrichment import fetch_chunk_texts_bulk

logger = logging.getLogger(__name__)

# Константа сглаживания для RRF (Reciprocal Rank Fusion). Стандартное значение в литературе и ES.
RRF_K = 60
GRAPH_MIN_GUARANTEED_SLOTS_DEFAULT = 3


def _filter_metadata_for_vector_text_search(
    filter_metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Копия filter_metadata для vector/BM25 (все ключи — условия индекса)."""
    if not filter_metadata:
        return None
    return dict(filter_metadata)


def _rrf_merge_many(
    ranked_lists: list[list[tuple[UUID, float, dict[str, Any]]]],
) -> list[tuple[UUID, float, dict[str, Any]]]:
    """Глобальный RRF по множеству ранжированных списков.

    Каждый список считается 1-based по позиции. Сырые scores в списках не используются
    (RRF не требует калибровки), но метаданные объединяются.
    """
    if not ranked_lists:
        return []
    score_by_id: dict[UUID, float] = {}
    meta_by_id: dict[UUID, dict[str, Any]] = {}
    for lst in ranked_lists:
        for i, (chunk_id, _score, meta) in enumerate(lst):
            rank = i + 1
            score_by_id[chunk_id] = score_by_id.get(chunk_id, 0.0) + (1.0 / (RRF_K + rank))
            if meta:
                prev = meta_by_id.get(chunk_id)
                meta_by_id[chunk_id] = (prev or {}) | dict(meta)
    merged = [(cid, score, meta_by_id.get(cid, {})) for cid, score in score_by_id.items()]
    merged.sort(key=operator.itemgetter(1), reverse=True)
    return merged


def _resolve_chunk_text_for_candidate(
    chunk_id: UUID,
    id_to_text: dict[UUID, str],
    meta: dict[str, Any],
) -> str | None:
    """Текст чанка для RAG: сначала ES mget, иначе метаданные гибридного поиска.

    В payload Qdrant у чанка есть поле ``text``; в хитах ES — ``text_content_original``.
    Если mget не находит документ (рассинхрон индексов, сбой ES), без этого fallback
    кандидаты из векторного поиска отбрасывались и RAG возвращал пустой контекст.
    """
    bulk = id_to_text.get(chunk_id)
    if bulk is not None and str(bulk).strip():
        return str(bulk)
    if not meta:
        return None
    for key in ("text_content_original", "text_content_resolved", "text"):
        raw = meta.get(key)
        if raw is not None and str(raw).strip():
            return str(raw)
    return None


async def _resolve_processed_doc_id_from_filter(
    session: Any,
    filter_metadata: dict[str, Any] | None,
) -> UUID | None:
    """Map filter_metadata to processed_doc_id for graph expansion.

    Eval and API pass ``source_id`` (source_documents PK). Graph tables are keyed
    by ``processed_doc_id``; resolve via ProcessedDocument when needed.
    """
    if not filter_metadata:
        return None
    raw_pd = filter_metadata.get("processed_doc_id")
    if raw_pd is not None and str(raw_pd).strip():
        return UUID(str(raw_pd))
    raw_sid = filter_metadata.get("source_id")
    if raw_sid is None or not str(raw_sid).strip():
        return None
    from kirana.database.postgres.models import ProcessedDocument
    from sqlalchemy import select

    source_id = UUID(str(raw_sid))
    result = await session.execute(
        select(ProcessedDocument.processed_doc_id).where(
            ProcessedDocument.source_id == source_id,
        ),
    )
    processed_doc_id = result.scalar_one_or_none()
    if processed_doc_id is None:
        logger.warning(
            "graph_expand: no ProcessedDocument for source_id=%s",
            source_id,
        )
    return processed_doc_id


def _compact_text_for_reranker(text: str) -> str:
    """Укорачивает текст чанка для reranker.

    Практическая причина: reranker-модели обычно имеют ограничение контекста и
    могут обрезать документ, «не дойдя» до ключевой цитаты, которая часто
    находится ближе к середине/концу чанка. Простое head+tail покрывает
    распространённый случай без зависимости от токенизатора модели.
    """
    s = (text or "").strip()
    if not s:
        return s
    # Conservative defaults: keep enough context but avoid pathological long chunks.
    max_chars = 6000
    head = 3000
    tail = 2500
    if len(s) <= max_chars:
        return s
    # Keep both ends; separator helps the model not to treat it as a single contiguous fragment.
    return f"{s[:head]}\n\n…\n\n{s[-tail:]}"


# Циклический импорт: reranker импортируется только при type checking
if TYPE_CHECKING:
    from kirana.rag.reranker import AsyncReranker


class HybridRetriever(BaseRetriever):
    """Гибридный retriever, объединяющий векторный поиск (Qdrant) и текстовый
    поиск (Elasticsearch).

    Использует reranker (локальный Qwen3-Reranker или HTTP /v1/rerank) для улучшения качества
    ранжирования результатов. Использует LangChain BaseRetriever
    интерфейс для интеграции с LangChain chains.
    """

    def __init__(
        self,
        *,
        vector_db_client: VectorDBClient,
        es_client: ElasticsearchClient,
        embedding_vectorizer: BaseVectorizer,
        qdrant_collection_name: str,
        top_k_vector: int = 5,  # Количество результатов из векторного поиска
        top_k_text: int = 5,  # Количество результатов из текстового поиска
        reranker: Optional["AsyncReranker"] = None,  # Опционально: улучшает ранжирование
        top_k_candidates: int = 20,  # Количество кандидатов для reranker
        graph_context_searcher: Any | None = None,
        graph_session_factory: Any | None = None,
        graph_min_guaranteed_slots: int = GRAPH_MIN_GUARANTEED_SLOTS_DEFAULT,
    ):
        """Инициализация гибридного retriever.

        Args:
            vector_db_client: Клиент для векторной БД (Qdrant)
            es_client: Клиент для Elasticsearch
            embedding_vectorizer: Векторизатор для преобразования запросов в векторы
            qdrant_collection_name: Имя коллекции в Qdrant
            top_k_vector: Количество результатов из векторного поиска
            top_k_text: Количество результатов из текстового поиска
            reranker: Опциональный reranker для улучшения ранжирования
            top_k_candidates: Количество кандидатов для передачи в reranker
        """
        super().__init__()
        self._vector_db_client = vector_db_client
        self._es_client = es_client
        self._embedding_vectorizer = embedding_vectorizer
        self._qdrant_collection_name = qdrant_collection_name
        self._top_k_vector = top_k_vector
        self._top_k_text = top_k_text
        self._reranker = reranker
        self._top_k_candidates = top_k_candidates
        self._graph_context_searcher = graph_context_searcher
        self._graph_session_factory = graph_session_factory
        self._graph_min_guaranteed_slots = max(0, graph_min_guaranteed_slots)

    @staticmethod
    def _dedupe_graph_chunks_by_relation(
        graph_results: list[tuple[UUID, float, dict[str, Any]]],
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """Не более одного chunk на relation_id (лучший score)."""
        best_by_relation: dict[str, tuple[UUID, float, dict[str, Any]]] = {}
        no_relation: list[tuple[UUID, float, dict[str, Any]]] = []
        for chunk_id, score, meta in sorted(graph_results, key=lambda t: (-t[1], str(t[0]))):
            rel_id = str((meta or {}).get("graph_relation_id") or "")
            if not rel_id:
                no_relation.append((chunk_id, score, meta))
                continue
            prev = best_by_relation.get(rel_id)
            if prev is None or score > prev[1]:
                best_by_relation[rel_id] = (chunk_id, score, meta)
        ordered = sorted(best_by_relation.values(), key=lambda t: (-t[1], str(t[0])))
        return ordered + no_relation

    @staticmethod
    def _promote_graph_slots_in_candidates(
        candidates: list[tuple[UUID, float, dict[str, Any]]],
        graph_results: list[tuple[UUID, float, dict[str, Any]]],
        *,
        min_slots: int,
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """Гарантирует min_slots graph-чанков в начале пула кандидатов."""
        if min_slots <= 0 or not graph_results:
            return candidates
        graph_deduped = HybridRetriever._dedupe_graph_chunks_by_relation(graph_results)
        promoted_ids = [cid for cid, _score, _meta in graph_deduped[:min_slots]]
        if not promoted_ids:
            return candidates
        by_id: dict[UUID, tuple[UUID, float, dict[str, Any]]] = {
            cid: (cid, score, meta) for cid, score, meta in candidates
        }
        for cid, score, meta in graph_deduped:
            by_id.setdefault(cid, (cid, score, meta))
        promoted = [by_id[cid] for cid in promoted_ids if cid in by_id]
        promoted_set = {cid for cid, _score, _meta in promoted}
        rest = [item for item in candidates if item[0] not in promoted_set]
        return promoted + rest

    @staticmethod
    def _qdrant_chunk_type_condition() -> rest_models.FieldCondition:
        """RAG ищет только чанки; векторные точки юнитов не попадают в top-k."""
        return rest_models.FieldCondition(
            key="object_type",
            match=rest_models.MatchValue(value="chunk"),
        )

    @staticmethod
    def _entity_payload_conditions(filter_metadata: dict[str, Any]) -> list[rest_models.Condition]:
        """Условия по payload.entity_ids: ``entity_ids_all`` (AND) или ``entity_ids_any`` (OR)."""
        entity_all = filter_metadata.get("entity_ids_all")
        if isinstance(entity_all, list | tuple) and entity_all:
            str_ids = [str(x) for x in entity_all if x is not None and str(x).strip()]
            if str_ids:
                return [
                    rest_models.FieldCondition(
                        key="entity_ids",
                        match=rest_models.MatchValue(value=sid),
                    )
                    for sid in str_ids
                ]
        entity_any = filter_metadata.get("entity_ids_any")
        if isinstance(entity_any, list | tuple) and entity_any:
            str_ids = [str(x) for x in entity_any if x is not None and str(x).strip()]
            if str_ids:
                return [
                    rest_models.FieldCondition(
                        key="entity_ids",
                        match=rest_models.MatchAny(any=str_ids),
                    ),
                ]
        return []

    @staticmethod
    def _build_qdrant_filter(
        filter_metadata: dict[str, Any] | None,
    ) -> rest_models.Filter:
        """Строит Qdrant Filter: всегда ``object_type=chunk`` и опционально scope
        по source_id / source_ids."""
        chunk_type = HybridRetriever._qdrant_chunk_type_condition()
        if not filter_metadata:
            return rest_models.Filter(must=[chunk_type])

        entity_conds = HybridRetriever._entity_payload_conditions(filter_metadata)

        source_ids = filter_metadata.get("source_ids")
        if isinstance(source_ids, list) and source_ids:
            scope_or = rest_models.Filter(
                should=[
                    rest_models.FieldCondition(
                        key="source_id",
                        match=rest_models.MatchValue(value=str(sid)),
                    )
                    for sid in source_ids
                ],
            )
            return rest_models.Filter(must=[chunk_type, scope_or, *entity_conds])

        sid = filter_metadata.get("source_id")
        if sid is not None:
            return rest_models.Filter(
                must=[
                    chunk_type,
                    rest_models.FieldCondition(
                        key="source_id",
                        match=rest_models.MatchValue(value=str(sid)),
                    ),
                    *entity_conds,
                ],
            )

        if entity_conds:
            return rest_models.Filter(must=[chunk_type, *entity_conds])

        return rest_models.Filter(must=[chunk_type])

    async def _vector_search(
        self,
        query: str,
        filter_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[UUID, float, dict[str, Any]]], dict[str, int]]:
        """Выполняет векторный поиск в Qdrant с кэшированием.

        Второй элемент кортежа — разбивка времени (мс): ``vector_embed_ms``,
        ``vector_qdrant_ms``; при попадании в кэш — нули и ``vector_cached=1``.
        Дополнительно: ``vector_cache_redis_get_ms`` / ``vector_cache_redis_set_ms``,
        ``vector_search_wall_ms`` (полная длительность корутины).
        """
        wall_start = time.perf_counter()
        cpu_start = time.process_time()

        def _wall_ms() -> int:
            return int((time.perf_counter() - wall_start) * 1000)

        def _cpu_ms() -> int:
            return int((time.process_time() - cpu_start) * 1000)

        zero_timings: dict[str, int] = {
            "vector_embed_ms": 0,
            "vector_qdrant_ms": 0,
            "vector_cached": 0,
            "vector_cache_redis_get_ms": 0,
            "vector_cache_redis_set_ms": 0,
            "vector_search_wall_ms": 0,
            # wall - (embed + qdrant + redis_get + redis_set)
            # Большое residual обычно означает блокировку event loop / contention.
            "vector_search_residual_ms": 0,
            # CPU time spent by this coroutine's process slice.
            # If wall is huge but cpu small, the process was likely descheduled / CPU starved.
            "vector_search_cpu_ms": 0,
            "vector_search_descheduled_ms": 0,
        }

        # Генерируем ключ кэша с учётом scope (разные фильтры — разный кэш)
        cache_key = generate_cache_key(
            "vector_search",
            query=query,
            top_k=self._top_k_vector,
            filter=filter_metadata,
        )

        t_redis_get = time.perf_counter()
        cached_result = await get_from_cache(cache_key)
        redis_get_ms = int((time.perf_counter() - t_redis_get) * 1000)

        # Пытаемся получить из кэша (пустой список не используем: раньше он кэшировался
        # до индексации и блокировал поиск до TTL).
        if cached_result:
            hits = cast(
                "list[tuple[UUID, float, dict[str, Any]]]",
                [(UUID(item[0]), item[1], item[2]) for item in cached_result],
            )
            wall = _wall_ms()
            cpu = _cpu_ms()
            return hits, {
                **zero_timings,
                "vector_cached": 1,
                "vector_cache_redis_get_ms": redis_get_ms,
                "vector_search_wall_ms": wall,
                "vector_search_residual_ms": max(0, wall - redis_get_ms),
                "vector_search_cpu_ms": cpu,
                "vector_search_descheduled_ms": max(0, wall - cpu),
            }

        redis_set_ms = 0
        embed_ms = 0
        qdrant_ms = 0
        try:
            t_embed = time.perf_counter()
            query_vector_result = await self._embedding_vectorizer.vectorize(
                items_to_vectorize=[(0, query)],
                text_type="query",
            )
            embed_ms = int((time.perf_counter() - t_embed) * 1000)
            if not query_vector_result or 0 not in query_vector_result:
                logger.warning("Не удалось векторизовать запрос для векторного поиска")
                return [], {
                    **zero_timings,
                    "vector_embed_ms": embed_ms,
                    "vector_cache_redis_get_ms": redis_get_ms,
                    "vector_search_wall_ms": _wall_ms(),
                }

            query_vector = query_vector_result[0]
            scope_filter = _filter_metadata_for_vector_text_search(filter_metadata)
            query_filter = self._build_qdrant_filter(scope_filter)

            t_qdrant = time.perf_counter()
            try:
                query_response = await self._vector_db_client.search(
                    collection_name=self._qdrant_collection_name,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=self._top_k_vector,
                    with_payload=True,
                    with_vectors=False,
                )
            finally:
                # Важно: фиксируем qdrant_ms даже на исключениях/таймаутах.
                # Иначе "qdrant_ms=0 + residual=30s" вводит в заблуждение при ReadTimeout.
                qdrant_ms = int((time.perf_counter() - t_qdrant) * 1000)

            # Преобразуем результаты в формат (UUID, score, metadata)
            results: list[tuple[UUID, float, dict[str, Any]]] = []
            for point in query_response.points:
                if isinstance(point.id, str):
                    chunk_id = UUID(point.id)
                elif isinstance(point.id, UUID):
                    chunk_id = point.id
                else:
                    chunk_id = UUID(int=point.id)
                score = point.score
                payload = point.payload or {}
                results.append((chunk_id, score, payload))

            # Кэшируем только непустые результаты: иначе после появления данных в индексе
            # долго возвращается пустой ответ, записанный до индексации (TTL до 1 ч).
            if results:
                cache_data = [(str(chunk_id), score, metadata) for chunk_id, score, metadata in results]
                t_redis_set = time.perf_counter()
                await set_to_cache(cache_key, cache_data, ttl=3600)  # 1 час для векторного поиска
                redis_set_ms = int((time.perf_counter() - t_redis_set) * 1000)
        except (DatabaseError, OSError, ConnectionError, TimeoutError, RuntimeError):
            logger.exception("Ошибка при векторном поиске")
            wall = _wall_ms()
            cpu = _cpu_ms()
            accounted = embed_ms + qdrant_ms + redis_get_ms + redis_set_ms
            return [], {
                **zero_timings,
                "vector_embed_ms": embed_ms,
                "vector_qdrant_ms": qdrant_ms,
                "vector_cache_redis_get_ms": redis_get_ms,
                "vector_cache_redis_set_ms": redis_set_ms,
                "vector_search_wall_ms": wall,
                "vector_search_residual_ms": max(0, wall - accounted),
                "vector_search_cpu_ms": cpu,
                "vector_search_descheduled_ms": max(0, wall - cpu),
            }
        else:
            wall = _wall_ms()
            cpu = _cpu_ms()
            accounted = embed_ms + qdrant_ms + redis_get_ms + redis_set_ms
            return results, {
                "vector_embed_ms": embed_ms,
                "vector_qdrant_ms": qdrant_ms,
                "vector_cached": 0,
                "vector_cache_redis_get_ms": redis_get_ms,
                "vector_cache_redis_set_ms": redis_set_ms,
                "vector_search_wall_ms": wall,
                "vector_search_residual_ms": max(0, wall - accounted),
                "vector_search_cpu_ms": cpu,
                "vector_search_descheduled_ms": max(0, wall - cpu),
            }

    async def _text_search(
        self,
        query: str,
        filter_metadata: dict[str, Any] | None = None,
    ) -> tuple[list[tuple[UUID, float, dict[str, Any]]], dict[str, int]]:
        """Выполняет текстовый поиск в Elasticsearch с кэшированием.

        Второй элемент — ``text_es_ms`` и при кэше ``text_cached=1`` (время 0).
        Дополнительно: ``text_cache_redis_get_ms`` / ``text_cache_redis_set_ms``,
        ``text_search_wall_ms``.
        """
        wall_start = time.perf_counter()
        cpu_start = time.process_time()

        def _wall_ms() -> int:
            return int((time.perf_counter() - wall_start) * 1000)

        def _cpu_ms() -> int:
            return int((time.process_time() - cpu_start) * 1000)

        zero_timings: dict[str, int] = {
            "text_es_ms": 0,
            "text_cached": 0,
            "text_cache_redis_get_ms": 0,
            "text_cache_redis_set_ms": 0,
            "text_search_wall_ms": 0,
            "text_search_residual_ms": 0,
            "text_search_cpu_ms": 0,
            "text_search_descheduled_ms": 0,
        }

        # Генерируем ключ кэша с учётом scope
        cache_key = generate_cache_key(
            "text_search",
            query=query,
            top_k=self._top_k_text,
            filter=filter_metadata,
        )

        t_redis_get = time.perf_counter()
        cached_result = await get_from_cache(cache_key)
        redis_get_ms = int((time.perf_counter() - t_redis_get) * 1000)

        if cached_result:
            hits = cast(
                "list[tuple[UUID, float, dict[str, Any]]]",
                [(UUID(item[0]), item[1], item[2]) for item in cached_result],
            )
            wall = _wall_ms()
            cpu = _cpu_ms()
            return hits, {
                **zero_timings,
                "text_cached": 1,
                "text_cache_redis_get_ms": redis_get_ms,
                "text_search_wall_ms": wall,
                "text_search_residual_ms": max(0, wall - redis_get_ms),
                "text_search_cpu_ms": cpu,
                "text_search_descheduled_ms": max(0, wall - cpu),
            }

        redis_set_ms = 0
        es_ms = 0
        try:
            scope_filter = _filter_metadata_for_vector_text_search(filter_metadata)
            t_es = time.perf_counter()
            results: list[tuple[UUID, float, dict[str, Any]]] = await self._es_client.search_chunks(
                query=query,
                filter_metadata=scope_filter,
                limit=self._top_k_text,
            )
            es_ms = int((time.perf_counter() - t_es) * 1000)
            if results:
                cache_data = [(str(chunk_id), score, metadata) for chunk_id, score, metadata in results]
                t_redis_set = time.perf_counter()
                await set_to_cache(cache_key, cache_data, ttl=1800)  # 30 минут для текстового поиска
                redis_set_ms = int((time.perf_counter() - t_redis_set) * 1000)
        except (DatabaseError, OSError, ConnectionError, TimeoutError, RuntimeError):
            logger.exception("Ошибка при текстовом поиске")
            wall = _wall_ms()
            cpu = _cpu_ms()
            accounted = es_ms + redis_get_ms + redis_set_ms
            return [], {
                **zero_timings,
                "text_es_ms": es_ms,
                "text_cache_redis_get_ms": redis_get_ms,
                "text_cache_redis_set_ms": redis_set_ms,
                "text_search_wall_ms": wall,
                "text_search_residual_ms": max(0, wall - accounted),
                "text_search_cpu_ms": cpu,
                "text_search_descheduled_ms": max(0, wall - cpu),
            }
        else:
            wall = _wall_ms()
            cpu = _cpu_ms()
            accounted = es_ms + redis_get_ms + redis_set_ms
            return results, {
                "text_es_ms": es_ms,
                "text_cached": 0,
                "text_cache_redis_get_ms": redis_get_ms,
                "text_cache_redis_set_ms": redis_set_ms,
                "text_search_wall_ms": wall,
                "text_search_residual_ms": max(0, wall - accounted),
                "text_search_cpu_ms": cpu,
                "text_search_descheduled_ms": max(0, wall - cpu),
            }

    @staticmethod
    def _merge_rrf_ranked_lists(
        ranked_lists: list[list[tuple[UUID, float, dict[str, Any]]]],
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """RRF по произвольному числу ранжированных списков (1-based rank в каждом)."""
        non_empty = [lst for lst in ranked_lists if lst]
        if not non_empty:
            return []
        rank_maps: list[dict[UUID, int]] = []
        meta_maps: list[dict[UUID, dict[str, Any]]] = []
        for lst in non_empty:
            rm: dict[UUID, int] = {}
            mm: dict[UUID, dict[str, Any]] = {}
            for i, (chunk_id, _score, metadata) in enumerate(lst):
                if chunk_id not in rm:
                    rm[chunk_id] = i + 1
                    mm[chunk_id] = metadata or {}
            rank_maps.append(rm)
            meta_maps.append(mm)

        all_ids: set[UUID] = set()
        for rm in rank_maps:
            all_ids |= set(rm.keys())

        scored: list[tuple[UUID, float, dict[str, Any]]] = []
        for chunk_id in all_ids:
            rrf = sum(1.0 / (RRF_K + rm[chunk_id]) for rm in rank_maps if chunk_id in rm)
            merged_meta: dict[str, Any] = {}
            for mm in meta_maps:
                merged_meta.update(mm.get(chunk_id, {}))
            scored.append((chunk_id, rrf, merged_meta))

        scored.sort(key=operator.itemgetter(1), reverse=True)
        return scored

    def _merge_candidates(
        self,
        vector_results: list[tuple[UUID, float, dict[str, Any]]],
        text_results: list[tuple[UUID, float, dict[str, Any]]],
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """Объединяет vector + text через RRF."""
        return HybridRetriever._merge_rrf_ranked_lists([vector_results, text_results])

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,  # noqa: ARG002 (LangChain interface)
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[Document]:
        """Синхронная версия для LangChain интерфейса (требуется в LangChain
        1.x).

        Использует asyncio для вызова асинхронных методов.
        """
        try:
            loop = asyncio.get_running_loop()
            # Если есть запущенный loop, включаем nested run_until_complete.
            nest_asyncio.apply()
            docs = loop.run_until_complete(
                self.aget_relevant_documents(
                    query,
                    filter_metadata=filter_metadata,
                    top_k=top_k,
                ),
            )
            return cast("list[Document]", docs)
        except RuntimeError:
            # Нет запущенного loop, создаем новый
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                return loop.run_until_complete(
                    self.aget_relevant_documents(
                        query,
                        filter_metadata=filter_metadata,
                        top_k=top_k,
                    ),
                )
            finally:
                loop.close()
        except ImportError:
            # nest_asyncio не установлен, используем простой подход
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            return loop.run_until_complete(
                self.aget_relevant_documents(
                    query,
                    filter_metadata=filter_metadata,
                    top_k=top_k,
                ),
            )

    def get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[Document]:
        """Публичный метод для обратной совместимости."""
        return self._get_relevant_documents(
            query,
            run_manager=run_manager,
            filter_metadata=filter_metadata,
            top_k=top_k,
        )

    async def aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,  # noqa: ARG002 (LangChain interface)
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
        graph_expand: bool = False,
    ) -> list[Document]:
        """Асинхронная версия получения релевантных документов.

        filter_metadata ограничивает поиск по документам (например
        source_id). top_k ограничивает количество возвращаемых
        документов (None — использовать настройки retriever).
        """
        t0 = time.perf_counter()
        timings_ms: dict[str, int] = {}

        # Выполняем оба поиска параллельно
        t_vector_text_start = time.perf_counter()
        (vector_results, v_sub), (text_results, t_sub) = await asyncio.gather(
            self._vector_search(query, filter_metadata=filter_metadata),
            self._text_search(query, filter_metadata=filter_metadata),
        )
        timings_ms["vector_text_parallel"] = int((time.perf_counter() - t_vector_text_start) * 1000)
        timings_ms["vector_embed_ms"] = int(v_sub.get("vector_embed_ms", 0))
        timings_ms["vector_qdrant_ms"] = int(v_sub.get("vector_qdrant_ms", 0))
        timings_ms["vector_cached"] = int(v_sub.get("vector_cached", 0))
        timings_ms["vector_cache_redis_get_ms"] = int(v_sub.get("vector_cache_redis_get_ms", 0))
        timings_ms["vector_cache_redis_set_ms"] = int(v_sub.get("vector_cache_redis_set_ms", 0))
        timings_ms["vector_search_wall_ms"] = int(v_sub.get("vector_search_wall_ms", 0))
        timings_ms["vector_search_residual_ms"] = int(v_sub.get("vector_search_residual_ms", 0))
        timings_ms["vector_search_cpu_ms"] = int(v_sub.get("vector_search_cpu_ms", 0))
        timings_ms["vector_search_descheduled_ms"] = int(v_sub.get("vector_search_descheduled_ms", 0))
        timings_ms["text_es_ms"] = int(t_sub.get("text_es_ms", 0))
        timings_ms["text_cached"] = int(t_sub.get("text_cached", 0))
        timings_ms["text_cache_redis_get_ms"] = int(t_sub.get("text_cache_redis_get_ms", 0))
        timings_ms["text_cache_redis_set_ms"] = int(t_sub.get("text_cache_redis_set_ms", 0))
        timings_ms["text_search_wall_ms"] = int(t_sub.get("text_search_wall_ms", 0))
        timings_ms["text_search_residual_ms"] = int(t_sub.get("text_search_residual_ms", 0))
        timings_ms["text_search_cpu_ms"] = int(t_sub.get("text_search_cpu_ms", 0))
        timings_ms["text_search_descheduled_ms"] = int(t_sub.get("text_search_descheduled_ms", 0))

        t_merge_start = time.perf_counter()
        graph_results: list[tuple[UUID, float, dict[str, Any]]] = []
        graph_relation_summaries: list[str] = []
        if graph_expand and self._graph_context_searcher and self._graph_session_factory:
            try:
                async with self._graph_session_factory() as session:
                    processed_doc_id = await _resolve_processed_doc_id_from_filter(
                        session,
                        filter_metadata,
                    )
                    if processed_doc_id is not None:
                        graph_search_out = await self._graph_context_searcher.search(
                            session,
                            query=query,
                            processed_doc_id=processed_doc_id,
                            filter_metadata=filter_metadata,
                            top_k=max(self._top_k_vector, self._top_k_text),
                        )
                        graph_results = list(graph_search_out.chunks)
                        graph_relation_summaries = list(graph_search_out.relation_triplets)
            except Exception:
                logger.exception(
                    "graph_context search failed for filter_metadata=%s",
                    filter_metadata,
                )
        graph_results = self._dedupe_graph_chunks_by_relation(graph_results)
        ranked_lists = [vector_results, text_results]
        if graph_results:
            ranked_lists.append(graph_results)
        candidates = HybridRetriever._merge_rrf_ranked_lists(ranked_lists)
        if graph_results:
            candidates = self._promote_graph_slots_in_candidates(
                candidates,
                graph_results,
                min_slots=self._graph_min_guaranteed_slots,
            )
        if graph_relation_summaries:
            for _i, (_cid, _score, meta) in enumerate(candidates):
                meta["graph_relation_summaries"] = graph_relation_summaries
        timings_ms["rrf_merge"] = int((time.perf_counter() - t_merge_start) * 1000)

        if not candidates:
            logger.info(
                "Гибридный поиск вернул 0 документов для запроса: '%s...'",
                query[:50],
            )
            return []

        effective_top_k = top_k if top_k is not None else max(self._top_k_vector, self._top_k_text)
        top_candidates = candidates[: self._top_k_candidates]

        # Получаем тексты чанков одним bulk-запросом в ES (не в цикле)
        t_fetch_texts_start = time.perf_counter()
        chunk_ids_ordered = [chunk_id for chunk_id, _score, _meta in top_candidates]
        id_to_text = await fetch_chunk_texts_bulk(
            self._es_client,
            chunk_ids=chunk_ids_ordered,
        )
        timings_ms["fetch_chunk_texts_bulk"] = int((time.perf_counter() - t_fetch_texts_start) * 1000)

        candidate_texts: list[str] = []
        candidate_ids: list[UUID] = []
        candidate_scores: list[float] = []
        candidate_metas: list[dict[str, Any]] = []
        rrf_rank_by_id = {chunk_id: i + 1 for i, (chunk_id, _score, _meta) in enumerate(candidates)}
        for chunk_id, score, meta in top_candidates:
            text = _resolve_chunk_text_for_candidate(chunk_id, id_to_text, meta)
            if text:
                candidate_texts.append(_compact_text_for_reranker(text) if self._reranker is not None else text)
                candidate_ids.append(chunk_id)
                candidate_scores.append(score)
                candidate_metas.append(meta)

        if not candidate_texts:
            logger.info(
                "Гибридный поиск: не удалось получить тексты чанков для запроса: '%s...'",
                query[:50],
            )
            return []

        if self._reranker is not None:
            # Выполняем reranking
            t_rerank_start = time.perf_counter()
            ranked_indices = await self._reranker.rank(query, candidate_texts)
            timings_ms["rerank"] = int((time.perf_counter() - t_rerank_start) * 1000)
            timings_ms["total"] = int((time.perf_counter() - t0) * 1000)
            documents = []
            for reranker_rank, (idx, rerank_score) in enumerate(ranked_indices[:effective_top_k], start=1):
                chunk_id = candidate_ids[idx]
                original_metadata = candidate_metas[idx] if idx < len(candidate_metas) else {}
                doc = Document(
                    page_content=candidate_texts[idx],
                    metadata={
                        "chunk_id": str(chunk_id),
                        "score": rerank_score,
                        "rrf_score": candidate_scores[idx],
                        "rrf_rank": rrf_rank_by_id.get(chunk_id),
                        "reranker_score": rerank_score,
                        "reranker_rank": reranker_rank,
                        "reranked": True,
                        "_retriever_timings_ms": timings_ms,
                    }
                    | original_metadata,
                )
                documents.append(doc)
            logger.info(
                "Гибридный поиск с reranking вернул %d документов для запроса: '%s...'",
                len(documents),
                query[:50],
            )
            return documents

        # Без reranker: возвращаем документы в порядке исходных скоров
        documents = []
        timings_ms["total"] = int((time.perf_counter() - t0) * 1000)
        for i in range(min(len(candidate_texts), effective_top_k)):
            chunk_id = candidate_ids[i]
            doc = Document(
                page_content=candidate_texts[i],
                metadata={
                    "chunk_id": str(chunk_id),
                    "score": candidate_scores[i],
                    "rrf_score": candidate_scores[i],
                    "rrf_rank": rrf_rank_by_id.get(chunk_id),
                    "reranked": False,
                    "_retriever_timings_ms": timings_ms,
                }
                | (candidate_metas[i] if i < len(candidate_metas) else {}),
            )
            documents.append(doc)
        logger.info(
            "Гибридный поиск (без reranker) вернул %d документов для запроса: '%s...'",
            len(documents),
            query[:50],
        )
        return documents

    async def aget_relevant_documents_fanout(
        self,
        projections: list[str],
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,  # noqa: ARG002
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
        pool_max_candidates: int | None = None,
        rerank_query: str | None = None,
    ) -> list[Document]:
        """Multi-query retrieval (fan-out) с глобальным RRF и единым rerank.

        - Делает vector/text поиск для каждой проекции параллельно
        - Сливает все выдачи глобальным RRF
        - Обрезает пул кандидатов до pool_max_candidates
        - Делает единый rerank по rerank_query (или базовой проекции)
        """
        t0 = time.perf_counter()
        timings_ms: dict[str, Any] = {}
        clean_projections = [p.strip() for p in (projections or []) if p and str(p).strip()]
        if not clean_projections:
            return []

        # Выполняем поиск по всем проекциям параллельно (2P запросов, но каждый с кэшем)
        t_vector_text_start = time.perf_counter()
        vector_tasks = [
            self._vector_search(p, filter_metadata=filter_metadata) for p in clean_projections
        ]
        text_tasks = [self._text_search(p, filter_metadata=filter_metadata) for p in clean_projections]
        vector_pairs, text_pairs = await asyncio.gather(
            asyncio.gather(*vector_tasks),
            asyncio.gather(*text_tasks),
        )
        vector_results_list = [vp[0] for vp in vector_pairs]
        text_results_list = [tp[0] for tp in text_pairs]
        v_embeds = [int(vp[1].get("vector_embed_ms", 0)) for vp in vector_pairs]
        v_qdrants = [int(vp[1].get("vector_qdrant_ms", 0)) for vp in vector_pairs]
        v_redis_gets = [int(vp[1].get("vector_cache_redis_get_ms", 0)) for vp in vector_pairs]
        v_redis_sets = [int(vp[1].get("vector_cache_redis_set_ms", 0)) for vp in vector_pairs]
        v_walls = [int(vp[1].get("vector_search_wall_ms", 0)) for vp in vector_pairs]
        v_residuals = [int(vp[1].get("vector_search_residual_ms", 0)) for vp in vector_pairs]
        t_ess = [int(tp[1].get("text_es_ms", 0)) for tp in text_pairs]
        t_redis_gets = [int(tp[1].get("text_cache_redis_get_ms", 0)) for tp in text_pairs]
        t_redis_sets = [int(tp[1].get("text_cache_redis_set_ms", 0)) for tp in text_pairs]
        t_walls = [int(tp[1].get("text_search_wall_ms", 0)) for tp in text_pairs]
        t_residuals = [int(tp[1].get("text_search_residual_ms", 0)) for tp in text_pairs]
        timings_ms["fanout_vector_embed_max_ms"] = max(v_embeds) if v_embeds else 0
        timings_ms["fanout_vector_embed_sum_ms"] = sum(v_embeds)
        timings_ms["fanout_vector_qdrant_max_ms"] = max(v_qdrants) if v_qdrants else 0
        timings_ms["fanout_vector_qdrant_sum_ms"] = sum(v_qdrants)
        timings_ms["fanout_vector_redis_get_max_ms"] = max(v_redis_gets) if v_redis_gets else 0
        timings_ms["fanout_vector_redis_get_sum_ms"] = sum(v_redis_gets)
        timings_ms["fanout_vector_redis_set_max_ms"] = max(v_redis_sets) if v_redis_sets else 0
        timings_ms["fanout_vector_redis_set_sum_ms"] = sum(v_redis_sets)
        timings_ms["fanout_vector_search_wall_max_ms"] = max(v_walls) if v_walls else 0
        timings_ms["fanout_vector_search_wall_sum_ms"] = sum(v_walls)
        timings_ms["fanout_vector_search_residual_max_ms"] = max(v_residuals) if v_residuals else 0
        timings_ms["fanout_vector_search_residual_sum_ms"] = sum(v_residuals)
        # max(embed), max(qdrant), max(wall) берутся по разным индексам проекций — на живых
        # прогонах «wall огромный при маленьких max(embed)/max(qdrant)» часто артефакт сравнения.
        if v_walls:
            i_wall = max(range(len(v_walls)), key=lambda i: v_walls[i])
            w_i = v_walls[i_wall]
            emb_i = v_embeds[i_wall]
            q_i = v_qdrants[i_wall]
            rg_i = v_redis_gets[i_wall]
            rs_i = v_redis_sets[i_wall]
            accounted = emb_i + q_i + rg_i + rs_i
            timings_ms["fanout_vector_at_max_wall_embed_ms"] = emb_i
            timings_ms["fanout_vector_at_max_wall_qdrant_ms"] = q_i
            timings_ms["fanout_vector_at_max_wall_redis_get_ms"] = rg_i
            timings_ms["fanout_vector_at_max_wall_redis_set_ms"] = rs_i
            timings_ms["fanout_vector_at_max_wall_accounted_ms"] = accounted
            timings_ms["fanout_vector_at_max_wall_residual_ms"] = w_i - accounted
        else:
            timings_ms["fanout_vector_at_max_wall_embed_ms"] = 0
            timings_ms["fanout_vector_at_max_wall_qdrant_ms"] = 0
            timings_ms["fanout_vector_at_max_wall_redis_get_ms"] = 0
            timings_ms["fanout_vector_at_max_wall_redis_set_ms"] = 0
            timings_ms["fanout_vector_at_max_wall_accounted_ms"] = 0
            timings_ms["fanout_vector_at_max_wall_residual_ms"] = 0
        timings_ms["fanout_text_es_max_ms"] = max(t_ess) if t_ess else 0
        timings_ms["fanout_text_es_sum_ms"] = sum(t_ess)
        timings_ms["fanout_text_redis_get_max_ms"] = max(t_redis_gets) if t_redis_gets else 0
        timings_ms["fanout_text_redis_get_sum_ms"] = sum(t_redis_gets)
        timings_ms["fanout_text_redis_set_max_ms"] = max(t_redis_sets) if t_redis_sets else 0
        timings_ms["fanout_text_redis_set_sum_ms"] = sum(t_redis_sets)
        timings_ms["fanout_text_search_wall_max_ms"] = max(t_walls) if t_walls else 0
        timings_ms["fanout_text_search_wall_sum_ms"] = sum(t_walls)
        timings_ms["fanout_text_search_residual_max_ms"] = max(t_residuals) if t_residuals else 0
        timings_ms["fanout_text_search_residual_sum_ms"] = sum(t_residuals)
        timings_ms["fanout_vector_cache_hits"] = sum(int(vp[1].get("vector_cached", 0)) for vp in vector_pairs)
        timings_ms["fanout_text_cache_hits"] = sum(int(tp[1].get("text_cached", 0)) for tp in text_pairs)
        timings_ms["vector_text_parallel_all_projections"] = int(
            (time.perf_counter() - t_vector_text_start) * 1000,
        )

        _q_prev_cap = 400
        fanout_projection_breakdown: list[dict[str, Any]] = []
        for i, (qtxt, vpair, tpair) in enumerate(
            zip(clean_projections, vector_pairs, text_pairs, strict=True),
        ):
            vsub, tsub = vpair[1], tpair[1]
            n = len(qtxt)
            preview = qtxt if n <= _q_prev_cap else f"{qtxt[:_q_prev_cap]}…"
            fanout_projection_breakdown.append(
                {
                    "index": i,
                    "query_preview": preview,
                    "query_char_len": n,
                    "vector_embed_ms": int(vsub.get("vector_embed_ms", 0)),
                    "vector_qdrant_ms": int(vsub.get("vector_qdrant_ms", 0)),
                    "vector_cached": int(vsub.get("vector_cached", 0)),
                    "vector_cache_redis_get_ms": int(vsub.get("vector_cache_redis_get_ms", 0)),
                    "vector_cache_redis_set_ms": int(vsub.get("vector_cache_redis_set_ms", 0)),
                    "vector_search_wall_ms": int(vsub.get("vector_search_wall_ms", 0)),
                    "vector_search_residual_ms": int(vsub.get("vector_search_residual_ms", 0)),
                    "text_es_ms": int(tsub.get("text_es_ms", 0)),
                    "text_cached": int(tsub.get("text_cached", 0)),
                    "text_cache_redis_get_ms": int(tsub.get("text_cache_redis_get_ms", 0)),
                    "text_cache_redis_set_ms": int(tsub.get("text_cache_redis_set_ms", 0)),
                    "text_search_wall_ms": int(tsub.get("text_search_wall_ms", 0)),
                    "text_search_residual_ms": int(tsub.get("text_search_residual_ms", 0)),
                },
            )
        timings_ms["fanout_projection_breakdown"] = fanout_projection_breakdown

        t_merge_start = time.perf_counter()
        ranked_lists: list[list[tuple[UUID, float, dict[str, Any]]]] = []
        # Важно: RRF считает rank в списке; поэтому используем порядок выдачи как ранжирование.
        ranked_lists.extend(vector_results_list)
        ranked_lists.extend(text_results_list)

        fused = _rrf_merge_many(ranked_lists)
        timings_ms["rrf_merge"] = int((time.perf_counter() - t_merge_start) * 1000)
        if not fused:
            logger.info("Fan-out retrieval вернул 0 кандидатов для базового запроса: '%s...'", clean_projections[0][:50])
            return []

        max_pool = int(pool_max_candidates) if pool_max_candidates is not None else self._top_k_candidates
        max_pool = max(1, max_pool)
        fused = fused[:max_pool]

        # Получаем тексты одним bulk-запросом в ES (mget)
        t_fetch_texts_start = time.perf_counter()
        chunk_ids_ordered = [chunk_id for chunk_id, _score, _meta in fused]
        id_to_text = await fetch_chunk_texts_bulk(self._es_client, chunk_ids=chunk_ids_ordered)
        timings_ms["fetch_chunk_texts_bulk"] = int((time.perf_counter() - t_fetch_texts_start) * 1000)

        candidate_texts: list[str] = []
        candidate_ids: list[UUID] = []
        candidate_scores: list[float] = []
        candidate_metas: list[dict[str, Any]] = []
        rrf_rank_by_id = {chunk_id: i + 1 for i, (chunk_id, _score, _meta) in enumerate(fused)}
        for chunk_id, fused_score, meta in fused:
            text = _resolve_chunk_text_for_candidate(chunk_id, id_to_text, meta)
            if not text:
                continue
            candidate_texts.append(text)
            candidate_ids.append(chunk_id)
            candidate_scores.append(fused_score)
            candidate_metas.append(meta)

        if not candidate_texts:
            logger.info("Fan-out retrieval: не удалось получить тексты чанков для запроса: '%s...'", clean_projections[0][:50])
            return []

        effective_top_k = top_k if top_k is not None else max(self._top_k_vector, self._top_k_text)
        rerank_anchor = (rerank_query or clean_projections[0]).strip()

        if self._reranker is not None and rerank_anchor:
            t_rerank_start = time.perf_counter()
            ranked_indices = await self._reranker.rank(rerank_anchor, candidate_texts)
            timings_ms["rerank"] = int((time.perf_counter() - t_rerank_start) * 1000)
            timings_ms["total"] = int((time.perf_counter() - t0) * 1000)
            documents_out: list[Document] = []
            for reranker_rank, (idx, rerank_score) in enumerate(ranked_indices[:effective_top_k], start=1):
                chunk_id = candidate_ids[idx]
                original_metadata = candidate_metas[idx] if idx < len(candidate_metas) else {}
                doc = Document(
                    page_content=candidate_texts[idx],
                    metadata={
                        "chunk_id": str(chunk_id),
                        "score": rerank_score,
                        "rrf_score": candidate_scores[idx],
                        "rrf_rank": rrf_rank_by_id.get(chunk_id),
                        "reranker_score": rerank_score,
                        "reranker_rank": reranker_rank,
                        "reranked": True,
                        "fanout": True,
                        "fanout_projections": len(clean_projections),
                        "_retriever_timings_ms": timings_ms,
                    }
                    | original_metadata,
                )
                documents_out.append(doc)
            logger.info(
                "Fan-out retrieval с reranking вернул %d документов (pool=%d, projections=%d) для запроса: '%s...'",
                len(documents_out),
                len(candidate_texts),
                len(clean_projections),
                rerank_anchor[:50],
            )
            return documents_out

        # Без reranker: используем fused RRF score как score
        documents_out: list[Document] = []
        timings_ms["total"] = int((time.perf_counter() - t0) * 1000)
        for i in range(min(len(candidate_texts), effective_top_k)):
            chunk_id = candidate_ids[i]
            doc = Document(
                page_content=candidate_texts[i],
                metadata={
                    "chunk_id": str(chunk_id),
                    "score": candidate_scores[i],
                    "rrf_score": candidate_scores[i],
                    "rrf_rank": rrf_rank_by_id.get(chunk_id),
                    "reranked": False,
                    "fanout": True,
                    "fanout_projections": len(clean_projections),
                    "_retriever_timings_ms": timings_ms,
                }
                | (candidate_metas[i] if i < len(candidate_metas) else {}),
            )
            documents_out.append(doc)
        logger.info(
            "Fan-out retrieval (без reranker) вернул %d документов (pool=%d, projections=%d) для запроса: '%s...'",
            len(documents_out),
            len(candidate_texts),
            len(clean_projections),
            clean_projections[0][:50],
        )
        return documents_out
