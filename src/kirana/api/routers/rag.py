# src/kirana/api/routers/rag.py

from typing import Annotated, Any
from uuid import UUID

import httpx
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from kirana.api.dependencies import (
    get_chunk_repo,
    get_entity_repo,
    get_es_client,
    get_lightrag_client,
    get_processed_doc_repo,
    get_rag_chain,
    get_structural_unit_repo,
)
from kirana.api.schemas import (
    ChunkUsed,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGRetrieveResponse,
    RAGSource,
)
from kirana.assistant.deep_research.orchestrator import DeepResearchOrchestrator
from kirana.assistant.deep_research.schemas import DeepResearchModeOptions
from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    ProcessedDocumentRepository,
    StructuralUnitRepository,
)
from kirana.integrations.lightrag.client import LightRAGClient
from kirana.integrations.lightrag.schemas import LightRAGSource
from kirana.rag.query_entity_linking import pick_entity_ids_from_query
from kirana.rag.user_request_cleaning import run_request_cleaning

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/rag", tags=["rag"])

_RAG_AUTO_ENTITY_LINKING_MIN_QUERY_LEN = 8
_RETRIEVAL_QUERY_MAX_USER_MESSAGES = 2


def _lightrag_filters(request: RAGQueryRequest, filter_metadata: dict[str, Any]) -> dict[str, Any] | None:
    filters: dict[str, Any] = {}
    if request.source_ids:
        filters["source_ids"] = [str(u) for u in request.source_ids]
    if request.entity_ids_any:
        filters["entity_ids_any"] = [str(u) for u in request.entity_ids_any]
    if filter_metadata.get("source_id") and "source_ids" not in filters:
        filters["source_ids"] = [str(filter_metadata["source_id"])]
    return filters or None


def _raise_for_lightrag_error(e: Exception) -> None:
    if isinstance(e, httpx.TimeoutException):
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail="LightRAG timeout") from e
    if isinstance(e, httpx.HTTPStatusError):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LightRAG error: {e.response.status_code}",
        ) from e
    if isinstance(e, httpx.RequestError):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="LightRAG request failed") from e
    raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"LightRAG failed: {e!s}") from e


def _lightrag_sources_to_rag_sources(resp: Any) -> list[RAGSource]:
    sources: list[RAGSource] = []
    for s in getattr(resp, "sources", None) or []:
        src = LightRAGSource.model_validate(s).model_dump()
        meta = src.get("metadata") or {}
        chunk_id_raw = meta.get("chunk_id") if isinstance(meta, dict) else None
        try:
            chunk_id = UUID(str(chunk_id_raw)) if chunk_id_raw else UUID(int=0)
        except ValueError:
            chunk_id = UUID(int=0)
        sources.append(
            RAGSource(
                chunk_id=chunk_id,
                content=str(src.get("text") or ""),
                score=float(src.get("score") or 0.0),
                metadata=meta if isinstance(meta, dict) else {},
            ),
        )
    return sources


def _single_processed_doc_id_from_filter(filter_metadata: dict[str, Any]) -> UUID | None:
    """Один processed_doc_id из source_id или ровно одного source_ids; иначе None."""
    raw: Any | None = None
    sid = filter_metadata.get("source_id")
    if sid is not None:
        raw = sid
    else:
        sids = filter_metadata.get("source_ids")
        if isinstance(sids, list) and len(sids) == 1:
            raw = sids[0]
    if raw is None:
        return None
    try:
        return UUID(str(raw))
    except ValueError:
        return None


def _retrieval_query_text_for_entity_linking(request: RAGQueryRequest) -> str:
    """Текст запроса для эвристики сущностей (как для retrieval: последние user-реплики)."""
    if request.query:
        return str(request.query).strip()
    msgs = request.messages or []
    user_parts = [str(m.content).strip() for m in msgs if m.role == "user" and str(m.content).strip()]
    last_n = user_parts[-_RETRIEVAL_QUERY_MAX_USER_MESSAGES:]
    return "\n".join(last_n) if len(last_n) >= _RETRIEVAL_QUERY_MAX_USER_MESSAGES else (last_n[-1] if last_n else "")


async def _enrich_filter_metadata_with_entity_linking(
    request: RAGQueryRequest,
    filter_metadata: dict[str, Any],
    entity_repo: EntityRepository,
) -> dict[str, Any]:
    """Добавляет entity_ids_any из запроса, если клиент не передал фильтр по персонажам."""
    if request.entity_ids_any is not None or request.entity_ids_all is not None:
        return filter_metadata
    if not settings.rag_auto_entity_linking:
        return filter_metadata

    doc_id = _single_processed_doc_id_from_filter(filter_metadata)
    if doc_id is None:
        return filter_metadata

    q = _retrieval_query_text_for_entity_linking(request)
    if len(q) < _RAG_AUTO_ENTITY_LINKING_MIN_QUERY_LEN:
        return filter_metadata

    try:
        entities = await entity_repo.list_by_document(processed_doc_id=doc_id)
    except DatabaseError:
        logger.exception("rag_auto_entity_linking: ошибка загрузки entities")
        return filter_metadata

    linked = pick_entity_ids_from_query(
        q,
        entities,
        max_entities=settings.rag_auto_entity_linking_max_entities,
    )
    if not linked:
        return filter_metadata

    logger.info(
        "rag_auto_entity_linking: подобраны сущности по запросу",
        entity_ids=[str(e) for e in linked],
        count=len(linked),
    )
    out = dict(filter_metadata)
    out["entity_ids_any"] = [str(e) for e in linked]
    return out


def _validate_rag_request(request: RAGQueryRequest) -> None:
    """Валидация длины query и лимитов messages."""
    if request.query is not None and len(request.query) > settings.rag_max_query_length:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Длина запроса превышает лимит ({settings.rag_max_query_length} символов).",
        )
    if request.messages is None:
        return
    if len(request.messages) > settings.rag_max_messages:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Число сообщений в диалоге превышает лимит ({settings.rag_max_messages}).",
        )
    if settings.rag_max_messages_total_length is not None:
        total_len = sum(len(m.content) for m in request.messages)
        if total_len > settings.rag_max_messages_total_length:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Суммарная длина сообщений превышает лимит ({settings.rag_max_messages_total_length} символов).",
            )


def _retrieval_query_text(request: RAGQueryRequest) -> str:
    """Строит текст запроса для retrieval-only эндпоинта.

    По смыслу совпадает с тем, как RAG формирует retrieval query из messages:
    берём последнюю или две последние user-реплики.
    """
    if request.query is not None:
        return str(request.query).strip()
    msgs = request.messages or []
    user_parts = [str(m.content).strip() for m in msgs if m.role == "user" and str(m.content).strip()]
    last_n = user_parts[-_RETRIEVAL_QUERY_MAX_USER_MESSAGES:]
    return "\n".join(last_n) if len(last_n) >= _RETRIEVAL_QUERY_MAX_USER_MESSAGES else (last_n[-1] if last_n else "")


def _build_filter_metadata(request: RAGQueryRequest) -> dict[str, Any]:
    """Объединяет filter_metadata с source_ids и фильтрами по сущностям."""
    filter_metadata = dict(request.filter_metadata) if request.filter_metadata else {}
    if request.source_ids:
        filter_metadata["source_ids"] = [str(u) for u in request.source_ids]
    if request.entity_ids_any:
        filter_metadata["entity_ids_any"] = [str(u) for u in request.entity_ids_any]
    if request.entity_ids_all:
        filter_metadata["entity_ids_all"] = [str(u) for u in request.entity_ids_all]
    return filter_metadata


def _chunk_id_for_source(doc: Any) -> UUID:
    """Извлекает chunk_id из документа для RAGSource."""
    meta = getattr(doc, "metadata", {}) or {}
    base = meta.get("base_chunk_ids") or meta.get("chunk_ids")
    if base and len(base) > 0:
        return UUID(str(base[0]))
    return UUID(str(meta.get("chunk_id", "")))


async def _invoke_deep_research(
    *,
    request: RAGQueryRequest,
    rag: Any,
    es_client: ElasticsearchClient,
    filter_metadata: dict[str, Any],
    expander_deps: dict[str, Any] | None,
    hierarchical_context_deps: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    options = DeepResearchModeOptions.model_validate(request.deep_research_options or {})
    dr_llms = getattr(rag, "_deep_research_llms", None)
    planner_llm = dr_llms.get("planner") if isinstance(dr_llms, dict) else None
    reader_llm = dr_llms.get("reader") if isinstance(dr_llms, dict) else None
    synthesis_llm = dr_llms.get("synthesis") if isinstance(dr_llms, dict) else None
    orch = DeepResearchOrchestrator(
        rag_chain=rag,
        es_client=es_client,
        options=options,
        planner_llm=planner_llm,
        reader_llm=reader_llm,
        synthesis_llm=synthesis_llm,
        expander_deps=expander_deps,
        hierarchical_context_deps=hierarchical_context_deps,
    )

    cleaned_query: str | None = None
    if request.messages:
        msg_list = [{"role": m.role, "content": m.content} for m in request.messages]
        cleaned = await run_request_cleaning(
            query="",
            messages=msg_list,
            llm=rag.llm,
            config=getattr(rag, "_postprocess_config", None),
        )
        standalone = (cleaned.standalone_raw_text or "").strip()
        cleaned_query = standalone or None
        user_query = cleaned.standalone_raw_text or next(
            (m["content"] for m in reversed(msg_list) if m.get("role") == "user"),
            "",
        )
        response_query = user_query
    else:
        response_query = request.query or ""
        user_query = response_query

    trace_level = request.deep_research_trace_level
    if trace_level is None:
        trace_level = "full" if bool(request.deep_research_debug) else "none"
    include_full_trace = trace_level == "full"
    debug = trace_level in {"light", "full"}

    result = await orch.run(
        user_query=user_query,
        cleaned_query=cleaned_query,
        filter_metadata=filter_metadata or None,
        top_k=request.top_k,
        debug=debug,
        include_full_trace=include_full_trace,
    )
    return result, response_query


async def _invoke_linear_rag(
    *,
    request: RAGQueryRequest,
    rag: Any,
    filter_metadata: dict[str, Any],
    expander_deps: dict[str, Any] | None,
    hierarchical_context_deps: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    if request.messages:
        msg_list = [{"role": m.role, "content": m.content} for m in request.messages]
        if len(msg_list) > settings.rag_max_messages:
            msg_list = msg_list[-settings.rag_max_messages :]
        result = await rag.ainvoke(
            messages=msg_list,
            filter_metadata=filter_metadata or None,
            top_k=request.top_k,
            expander_deps=expander_deps,
        )
        last_user = next(
            (m["content"] for m in reversed(msg_list) if m.get("role") == "user"),
            "",
        )
        return result, last_user

    result = await rag.ainvoke(
        request.query,
        filter_metadata=filter_metadata or None,
        top_k=request.top_k,
        expander_deps=expander_deps,
        hierarchical_context_deps=hierarchical_context_deps,
    )
    return result, request.query or ""


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="RAG запрос",
    description="""
    Выполняет RAG (Retrieval-Augmented Generation) запрос с использованием гибридного поиска и генерации ответа.

    **Процесс:**
    1. Поиск релевантных чанков по запросу (гибридный поиск)
    2. Ранжирование с reranker (Qwen3-Reranker)
    3. Формирование контекста и генерация ответа LLM

    **Rate Limit:** 30 запросов в минуту
    """,
    responses={
        200: {"description": "RAG запрос выполнен успешно"},
        400: {"description": "Ошибка валидации"},
        500: {"description": "Ошибка RAG запроса"},
    },
)
async def rag_query(  # — responses заданы в @router.post выше
    request: RAGQueryRequest,
    _http_request: Request,
    rag: Annotated[Any, Depends(get_rag_chain)],
    chunk_repo: Annotated[ChunkRepository, Depends(get_chunk_repo)],
    es_client: Annotated[ElasticsearchClient, Depends(get_es_client)],
    unit_repo: Annotated[StructuralUnitRepository, Depends(get_structural_unit_repo)],
    processed_doc_repo: Annotated[ProcessedDocumentRepository, Depends(get_processed_doc_repo)],
    entity_repo: Annotated[EntityRepository, Depends(get_entity_repo)],
) -> RAGQueryResponse:
    """Выполняет RAG запрос.

    Использует гибридный поиск и LLM для генерации ответа на основе
    контекста.
    """
    _validate_rag_request(request)
    filter_metadata = _build_filter_metadata(request)
    filter_metadata = await _enrich_filter_metadata_with_entity_linking(
        request,
        filter_metadata,
        entity_repo,
    )

    expander_deps = None
    if getattr(settings, "rag_add_neighbor_chunks", False):
        expander_deps = {"chunk_repo": chunk_repo, "es_client": es_client}

    hierarchical_context_deps = None
    if getattr(settings, "rag_use_hierarchical_context", False):
        hierarchical_context_deps = {
            "unit_repo": unit_repo,
            "processed_doc_repo": processed_doc_repo,
            "es_client": es_client,
        }

    try:
        if request.mode == "deep_research":
            result, response_query = await _invoke_deep_research(
                request=request,
                rag=rag,
                es_client=es_client,
                filter_metadata=filter_metadata,
                expander_deps=expander_deps,
                hierarchical_context_deps=hierarchical_context_deps,
            )
        else:
            result, response_query = await _invoke_linear_rag(
                request=request,
                rag=rag,
                filter_metadata=filter_metadata,
                expander_deps=expander_deps,
                hierarchical_context_deps=hierarchical_context_deps,
            )

        sources = [
            RAGSource(
                chunk_id=_chunk_id_for_source(doc),
                content=doc.page_content,
                score=doc.metadata.get("score", 0.0),
                metadata=doc.metadata,
            )
            for doc in result.get("source_documents", [])
        ]

        validation_report = (
            result.get("validation_report") if settings.rag_validation_report_in_response else None
        )
        validation_warning = result.get("validation_warning")
        chunks_used_raw = result.get("chunks_used")
        chunks_used = [ChunkUsed(**c) for c in chunks_used_raw] if chunks_used_raw else None

        deep_research_trace = None
        deep_research_trace_light = None
        deep_research_pattern_hits = None
        deep_research_corpus_clusters = None
        deep_research_notebook = None
        deep_research_decisions = None
        if request.mode == "deep_research":
            deep_research_trace = result.get("deep_research_trace")
            deep_research_trace_light = result.get("deep_research_trace_light")
            deep_research_pattern_hits = result.get("deep_research_pattern_hits")
            deep_research_corpus_clusters = result.get("deep_research_corpus_clusters")
            deep_research_notebook = result.get("deep_research_notebook")
            deep_research_decisions = result.get("deep_research_decisions")

        return RAGQueryResponse(
            answer=result.get("result", ""),
            sources=sources,
            query=response_query,
            status=result.get("status", "ok"),
            quality_gate_status=result.get("quality_gate_status"),
            refine_attempts=result.get("refine_attempts"),
            refine_used=result.get("refine_used"),
            validation_report=validation_report,
            validation_warning=validation_warning,
            chunks_used=chunks_used,
            deep_research_trace=deep_research_trace,
            deep_research_trace_light=deep_research_trace_light,
            deep_research_pattern_hits=deep_research_pattern_hits,
            deep_research_corpus_clusters=deep_research_corpus_clusters,
            deep_research_notebook=deep_research_notebook,
            deep_research_decisions=deep_research_decisions,
            mechanics_fundamentals=result.get("mechanics_fundamentals"),
            geography_fundamentals=result.get("geography_fundamentals"),
            timings_ms=result.get("timings_ms"),
        )

    except HTTPException:
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка RAG → 500.
        logger.exception("Ошибка при RAG запросе")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка RAG запроса: {e!s}",
        ) from e


@router.post(
    "/retrieve",
    response_model=RAGRetrieveResponse,
    summary="RAG retrieval (без генерации)",
    description="""
    Возвращает результаты retrieval (гибридный поиск + опциональный reranker), но НЕ вызывает LLM.

    Используется для A/B экспериментов (reranker ON/OFF), диагностики качества и latency retrieval.
    """,
)
async def rag_retrieve(
    request: RAGQueryRequest,
    _http_request: Request,
    rag: Annotated[Any, Depends(get_rag_chain)],
    entity_repo: Annotated[EntityRepository, Depends(get_entity_repo)],
) -> RAGRetrieveResponse:
    _validate_rag_request(request)
    if request.mode != "rag":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="retrieve доступен только для mode=rag",
        )
    filter_metadata = _build_filter_metadata(request)
    filter_metadata = await _enrich_filter_metadata_with_entity_linking(
        request,
        filter_metadata,
        entity_repo,
    )

    q = _retrieval_query_text(request)
    try:
        docs = await rag.retriever.aget_relevant_documents(
            q,
            filter_metadata=filter_metadata or None,
            top_k=request.top_k,
        )
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Ошибка retrieval-only")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка retrieval: {e!s}",
        ) from e

    sources = [
        RAGSource(
            chunk_id=_chunk_id_for_source(doc),
            content=doc.page_content,
            score=doc.metadata.get("score", 0.0),
            metadata=doc.metadata,
        )
        for doc in docs or []
    ]
    timings_ms = None
    if docs:
        raw = docs[0].metadata.get("_retriever_timings_ms")
        if isinstance(raw, dict):
            timings_ms = {str(k): float(v) for k, v in raw.items() if isinstance(v, int | float)}
    return RAGRetrieveResponse(sources=sources, total=len(sources), timings_ms=timings_ms)


@router.post(
    "/query_lightrag",
    response_model=RAGQueryResponse,
    summary="RAG запрос через LightRAG sidecar",
    description="""
    Выполняет запрос через внешний сервис LightRAG (sidecar).

    Эндпоинт предназначен для A/B сравнения с основным `/rag/query` и не меняет поведение основного RAG.
    """,
    responses={
        200: {"description": "Запрос выполнен успешно"},
        503: {"description": "LightRAG выключен или не инициализирован"},
        502: {"description": "LightRAG вернул ошибку/неожиданный ответ"},
        504: {"description": "Таймаут запроса к LightRAG"},
    },
)
async def rag_query_lightrag(
    request: RAGQueryRequest,
    _http_request: Request,
    lightrag: Annotated[LightRAGClient, Depends(get_lightrag_client)],
) -> RAGQueryResponse:
    _validate_rag_request(request)
    if request.mode != "rag":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="query_lightrag доступен только для mode=rag",
        )

    filter_metadata = _build_filter_metadata(request)
    q = _retrieval_query_text(request)
    if not q:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Пустой запрос",
        )

    try:
        resp = await lightrag.query(
            query=q,
            top_k=int(request.top_k) if request.top_k else None,
            filters=_lightrag_filters(request, filter_metadata),
            metadata={"kirana": {"endpoint": "rag/query_lightrag"}},
        )
    except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError) as e:
        _raise_for_lightrag_error(e)
    except (OSError, ValueError, TypeError) as e:
        _raise_for_lightrag_error(e)

    return RAGQueryResponse(
        answer=resp.answer or "",
        sources=_lightrag_sources_to_rag_sources(resp),
        query=q,
        status="ok",
        timings_ms=None,
    )
