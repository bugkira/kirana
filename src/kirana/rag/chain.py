# src/kirana/rag/chain.py
# pylint: disable=import-outside-toplevel  # только user_request_cleaning — циклический импорт с RAG

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

if TYPE_CHECKING:
    from langchain_core.documents import Document

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from kirana.rag.constants import RAG_NO_ANSWER_EMPTY_CONTEXT, RAG_NO_ANSWER_IN_CONTEXT
from kirana.rag.context_expander import expand_and_merge_chunks
from kirana.rag.hierarchical_context import (
    build_hierarchical_context,
    fetch_hierarchy_and_summaries,
)
from kirana.rag.postprocess import (
    build_refine_prompt,
    build_validation_warning,
    validate_answer,
)
from kirana.rag.prompts import (
    RAG_HIERARCHICAL_CONTEXT_NOTE,
    RAG_SYSTEM_PROMPT,
    RAG_USER_MESSAGE_TEMPLATE,
)
from kirana.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# RAG: минимум пользовательских сообщений для объединения в retrieval query; длина запроса в логах
_MIN_USER_MESSAGES_FOR_RETRIEVAL_QUERY = 2
_RAG_LOG_QUERY_TRUNCATE_LEN = 50

# Тип LLM с параметром для совместимости с generic BaseLanguageModel
LLM = BaseLanguageModel[Any]

# Системный промпт + пользовательский блок с {context}, {question}.
DEFAULT_PROMPT_TEMPLATE = RAG_SYSTEM_PROMPT + "\n\n" + RAG_USER_MESSAGE_TEMPLATE


class RAGRetrieverProtocol(Protocol):
    """Протокол retriever'а для RAG: совпадает с HybridRetriever
    (BaseRetriever)."""

    def get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[Document]: ...

    async def aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[Document]: ...


GRAPH_RELATIONS_CONTEXT_HEADER = (
    "Связи персонажей (граф документа). "
    "Если вопрос о связях между персонажами, используй этот блок и назови несколько узлов, не сводя ответ к одной героине:"
)


def extract_graph_relation_summaries(docs: list[Any]) -> list[str]:
    """Собирает уникальные triplet-строки из metadata документов retriever."""
    summaries: list[str] = []
    seen: set[str] = set()
    for doc in docs:
        meta = getattr(doc, "metadata", None) or {}
        raw = meta.get("graph_relation_summaries")
        if not isinstance(raw, list):
            continue
        for item in raw:
            text = str(item).strip()
            if text and text not in seen:
                seen.add(text)
                summaries.append(text)
    return summaries


def build_numbered_context(
    docs: list[Any],
    *,
    graph_relation_summaries: list[str] | None = None,
) -> str:
    """Сборка контекста с нумерацией «Фрагмент 1», «Фрагмент 2» для проверки
    ссылок [1]..[N]."""
    triplets = (
        graph_relation_summaries
        if graph_relation_summaries is not None
        else extract_graph_relation_summaries(docs)
    )
    parts: list[str] = []
    if triplets:
        graph_lines = [GRAPH_RELATIONS_CONTEXT_HEADER]
        for i, triplet in enumerate(triplets[:10], start=1):
            graph_lines.append(f"{i}. {triplet}")
        parts.append("\n".join(graph_lines))
    parts.append(
        "\n\n".join(f"Фрагмент {i}:\n{doc.page_content}" for i, doc in enumerate(docs, start=1)),
    )
    return "\n\n".join(parts)


def build_chunks_used(source_documents: list[Any]) -> list[dict[str, Any]]:
    """Формирует список чанков для API/UI (id соответствует [1],[2] в ответе,
    content, source, metadata)."""
    return [
        {
            "id": str(i),
            "content": doc.page_content,
            "source": str(doc.metadata.get("source", doc.metadata.get("title", ""))),
            "metadata": dict(doc.metadata),
        }
        for i, doc in enumerate(source_documents, start=1)
    ]


@dataclass
class CleaningResult:
    """Результат шага очистки запроса: либо chit-chat ответ, либо обновлённый
    query и структурированный вопрос."""

    is_chitchat: bool
    chitchat_response: str | None
    query: str
    structured_question: str | None


def _build_retrieval_query(
    query: str | None,
    messages: list[dict[str, str]] | None,
) -> str:
    """Строит строку запроса для retriever из query или messages."""
    if query is not None:
        return query
    if messages is None:
        msg = "Нужен query или messages"
        raise ValueError(msg)
    user_contents = [m["content"] for m in messages if m.get("role") == "user" and m.get("content")]
    if not user_contents:
        msg = "В messages нет сообщений пользователя"
        raise ValueError(msg)
    if len(user_contents) >= _MIN_USER_MESSAGES_FOR_RETRIEVAL_QUERY:
        return "\n".join(user_contents[-_MIN_USER_MESSAGES_FOR_RETRIEVAL_QUERY:])
    return user_contents[-1]


async def _maybe_clean_and_detect_chitchat(
    query: str,
    messages: list[dict[str, str]] | None,
    llm: Any,
    postprocess_config: Any,
) -> CleaningResult:
    """Очистка запроса и определение chit-chat.

    При chit-chat возвращает готовый ответ в result.
    """
    use_cleaning = getattr(postprocess_config, "rag_use_request_cleaning", False)
    if not use_cleaning or postprocess_config is None:
        return CleaningResult(
            is_chitchat=False,
            chitchat_response=None,
            query=query,
            structured_question=None,
        )
    from kirana.rag.user_request_cleaning import run_request_cleaning  # циклический импорт с chain

    cleaned = await run_request_cleaning(
        query=query,
        messages=messages,
        llm=llm,
        config=postprocess_config,
    )
    if cleaned.is_chitchat:
        chitchat_system = (
            "Пользователь написал короткую вежливую реплику (благодарность, прощание и т.п.). "
            "Ответь кратко и вежливо одним предложением."
        )
        last_user = next(
            (m.get("content") or "" for m in reversed(messages or []) if m.get("role") == "user"),
            query,
        )
        chitchat_out = await llm.ainvoke(
            [
                SystemMessage(content=chitchat_system),
                HumanMessage(content=last_user),
            ],
        )
        chitchat_text = getattr(chitchat_out, "content", None) or str(chitchat_out)
        return CleaningResult(
            is_chitchat=True,
            chitchat_response=chitchat_text,
            query=query,
            structured_question=None,
        )
    new_query = cleaned.standalone_raw_text or query
    facts_part = (cleaned.user_facts or "—").strip()
    if cleaned.questions:
        questions_part = "\n".join(f"{i + 1}) {q}" for i, q in enumerate(cleaned.questions))
    else:
        questions_part = cleaned.standalone_raw_text or query
    structured_question = (
        f"Факты/контекст от пользователя: {facts_part}\n\nВопрос(ы):\n{questions_part}"
    )
    return CleaningResult(
        is_chitchat=False,
        chitchat_response=None,
        query=new_query,
        structured_question=structured_question,
    )


async def _retrieve_documents(
    query: str,
    retriever: RAGRetrieverProtocol,
    filter_metadata: dict[str, Any] | None,
    top_k: int | None,
    *,
    projections: list[str] | None = None,
    postprocess_config: Any | None = None,
    rerank_query: str | None = None,
) -> list[Any]:
    """Возвращает список документов по запросу."""
    graph_expand = bool(getattr(postprocess_config, "rag_use_graph_expansion", False))
    retrieve_kwargs: dict[str, Any] = {}
    if graph_expand:
        retrieve_kwargs["graph_expand"] = True
    enable_fanout = bool(getattr(postprocess_config, "rag_enable_query_fanout", False))
    pool_max = getattr(postprocess_config, "rag_fanout_pool_max_candidates", None)
    if enable_fanout and projections and len(projections) > 1 and hasattr(retriever, "aget_relevant_documents_fanout"):
        fanout = cast("Any", getattr(retriever, "aget_relevant_documents_fanout"))
        return await fanout(
            projections,
            filter_metadata=filter_metadata,
            top_k=top_k,
            pool_max_candidates=pool_max,
            rerank_query=rerank_query,
        )
    return await retriever.aget_relevant_documents(
        query,
        filter_metadata=filter_metadata,
        top_k=top_k,
        **retrieve_kwargs,
    )


def _llm_response_text(out: Any) -> str:
    """Текст из ответа ``llm.ainvoke`` (AIMessage и совместимые объекты).

    Важно: у ``AIMessage`` поле ``content`` может быть пустой строкой; выражение
    ``getattr(..., 'content') or str(out)`` ошибочно подставляет ``repr`` всего сообщения
    и засоряет retrieval-проекции.
    """
    if out is None:
        return ""
    raw = getattr(out, "content", None)
    if raw is None:
        return str(out).strip()
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        parts: list[str] = []
        for block in raw:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and block.get("text") is not None:
                    parts.append(str(block["text"]))
                elif block.get("text") is not None:
                    parts.append(str(block["text"]))
        return "".join(parts).strip()
    return str(raw).strip()


def _normalize_projection_lines(text: str) -> list[str]:
    """Нормализует вывод LLM к списку строк-запросов (один запрос на строку)."""
    raw = (text or "").strip()
    if not raw:
        return []
    lines = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        # убираем простые маркеры списков
        s = s.removeprefix("-").removeprefix("•").strip()
        # "1) ..." / "1. ..."
        if len(s) >= 3 and (s[0].isdigit() and s[1] in (")", ".")):
            s = s[2:].strip()
        if s:
            lines.append(s)
    return lines


async def _build_query_projections(
    base_query: str,
    *,
    llm: Any,
    config: Any | None,
) -> tuple[list[str], dict[str, int]]:
    """Строит список query-проекций для retrieval: базовая + N парафраз + HyDE (флаг).

    Если генерация не удалась — возвращает только базовый запрос.
    Второй элемент — тайминги (мс) по этапам LLM для fan-out.
    """
    timings_ms: dict[str, int] = {}
    projections: list[str] = [(base_query or "").strip()]
    if not projections[0]:
        return [], timings_ms
    if not config or not getattr(config, "rag_enable_query_fanout", False):
        return projections, timings_ms

    if getattr(config, "rag_fanout_timing_repro", False):
        base = projections[0]
        stub = [
            base,
            f"{base[:160]} [fanout_repro p1]",
            f"{base[:160]} [fanout_repro p2]",
            "Короткий нейтральный абзац для семантического поиска: сцена, мотивация, исход. [fanout_repro hyde]",
        ]
        timings_ms["query_projections_paraphrases_ms"] = 0
        timings_ms["query_projections_hyde_ms"] = 0
        return stub, timings_ms

    n = int(getattr(config, "rag_num_paraphrases", 0) or 0)
    enable_hyde = bool(getattr(config, "rag_enable_hyde", False))

    # 1) Парафразы
    if n > 0:
        system = (
            "Ты — инструмент переформулировки запроса для поиска по тексту книги. "
            "Сгенерируй несколько кратких, самостоятельных вариантов запроса без лишних слов."
        )
        human = (
            f"Исходный запрос:\n{base_query}\n\n"
            f"Сгенерируй {n} вариантов. Выведи строго по одному варианту на строку."
        )
        t_para = time.perf_counter()
        try:
            out = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=human)])
            text = _llm_response_text(out)
            candidates = _normalize_projection_lines(text)
            for c in candidates:
                if len(projections) >= 1 + n:
                    break
                if c and c not in projections:
                    projections.append(c)
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug("Fan-out paraphrases generation failed", exc_info=True)
        timings_ms["query_projections_paraphrases_ms"] = int((time.perf_counter() - t_para) * 1000)

    # 2) HyDE (короткий нейтральный абзац)
    if enable_hyde:
        max_sent = int(getattr(config, "rag_hyde_max_sentences", 6) or 6)
        system = (
            "Ты — инструмент для HyDE (hypothetical passage) в RAG. "
            "Напиши короткий нейтральный абзац, который мог бы встретиться в книге и "
            "помог бы найти релевантные фрагменты по смыслу. Не описывай процесс и не добавляй мета-заметки."
        )
        human = (
            f"Вопрос пользователя:\n{base_query}\n\n"
            f"Напиши один абзац на русском, {max_sent} предложений или меньше."
        )
        t_hyde = time.perf_counter()
        try:
            out = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=human)])
            hyde = _llm_response_text(out)
            if hyde and hyde not in projections:
                projections.append(hyde)
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug("HyDE generation failed", exc_info=True)
        timings_ms["query_projections_hyde_ms"] = int((time.perf_counter() - t_hyde) * 1000)

    return projections, timings_ms


async def _maybe_expand_chunks(
    source_docs: list[Any],
    postprocess_config: Any,
    expander_deps: dict[str, Any] | None,
) -> list[Any]:
    """При включённом expander расширяет список документов соседними
    чанками."""
    if not getattr(postprocess_config, "rag_add_neighbor_chunks", False) or not expander_deps:
        return source_docs
    return await expand_and_merge_chunks(source_docs, postprocess_config, **(expander_deps or {}))


async def _build_context(
    source_docs: list[Any],
    postprocess_config: Any,
    hierarchical_context_deps: dict[str, Any] | None,
) -> tuple[str, list[Any], bool]:
    """Строит контекст (плоский или иерархический).

    Возвращает (context_str, final_docs, use_hierarchical).
    """
    use_hierarchical = bool(
        getattr(postprocess_config, "rag_use_hierarchical_context", False)
        and hierarchical_context_deps,
    )
    if use_hierarchical and hierarchical_context_deps:
        enrichment_data = await fetch_hierarchy_and_summaries(
            source_docs,
            **hierarchical_context_deps,
        )
        context, final_docs = build_hierarchical_context(
            source_docs,
            enrichment_data,
            postprocess_config,
        )
        return context, final_docs, True
    context = build_numbered_context(source_docs)
    return context, source_docs, False


async def retrieve_enriched_documents(  # noqa: PLR0913
    *,
    base_query: str,
    retriever: RAGRetrieverProtocol,
    llm: Any,
    postprocess_config: Any | None,
    filter_metadata: dict[str, Any] | None,
    top_k: int | None,
    expander_deps: dict[str, Any] | None = None,
    hierarchical_context_deps: dict[str, Any] | None = None,
    use_hierarchical: bool = False,
    max_query_variants: int | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Единая enriched retrieval-ветка для RAG и deep research.

    Возвращает (docs, debug), где debug содержит `projections_used` и флаги.
    """
    q = (base_query or "").strip()
    if not q:
        return ([], {"projections_used": [], "use_hierarchical": False, "used_expander": False})

    projections, projection_timings_ms = await _build_query_projections(q, llm=llm, config=postprocess_config)
    if max_query_variants is not None and max_query_variants > 0:
        projections = projections[:max_query_variants]
    if not projections:
        projections = [q]

    docs = await _retrieve_documents(
        q,
        retriever,
        filter_metadata,
        top_k,
        projections=projections,
        postprocess_config=postprocess_config,
        rerank_query=q,
    )

    used_expander = False
    if postprocess_config is not None and getattr(postprocess_config, "rag_add_neighbor_chunks", False):
        if expander_deps:
            docs = await _maybe_expand_chunks(docs, postprocess_config, expander_deps)
            used_expander = True

    used_hierarchical = False
    if use_hierarchical and postprocess_config is not None:
        _ctx, docs, used_hierarchical = await _build_context(docs, postprocess_config, hierarchical_context_deps)

    debug = {
        "projections_used": projections,
        "use_hierarchical": used_hierarchical,
        "used_expander": used_expander,
        "projection_timings_ms": projection_timings_ms,
    }
    return docs, debug


def _message_for_dialog_role(
    role: str,
    content: str,
    *,
    is_last_user: bool,
    replace_last_user_with: str | None,
) -> Any:
    """Одно сообщение для диалога по роли; для user при is_last_user и replace
    — подмена контента."""
    if role == "user":
        text = replace_last_user_with if (is_last_user and replace_last_user_with) else content
        return HumanMessage(content=text)
    if role == "assistant":
        return AIMessage(content=content)
    if role == "system":
        return SystemMessage(content=content)
    return None


def _build_llm_messages(
    context: str,
    question_for_prompt: str,
    messages: list[dict[str, str]] | None,
    *,
    use_hierarchical: bool,
    system_prompt_base: str,
    replace_last_user_with: str | None = None,
) -> list[Any]:
    """Собирает список сообщений для LLM (system + контекст, затем диалог или
    один human).

    replace_last_user_with: если задан, последнее user-сообщение в диалоге подменяется этим текстом (после cleaning).
    """
    system_prompt = (
        system_prompt_base + RAG_HIERARCHICAL_CONTEXT_NOTE
        if use_hierarchical
        else system_prompt_base
    )
    if messages is not None:
        llm_messages: list[Any] = [
            SystemMessage(content=f"{system_prompt}\n\nКонтекст из документов:\n{context}"),
        ]
        last_user_idx = next(
            (i for i, m in enumerate(messages) if m.get("role") == "user"),
            None,
        )
        for i, m in enumerate(messages):
            content = (m.get("content") or "").strip()
            if not content:
                continue
            role = m.get("role", "user")
            msg = _message_for_dialog_role(
                role,
                content,
                is_last_user=(i == last_user_idx),
                replace_last_user_with=replace_last_user_with,
            )
            if msg is not None:
                llm_messages.append(msg)
        return llm_messages
    user_content = RAG_USER_MESSAGE_TEMPLATE.format(context=context, question=question_for_prompt)
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ]


async def _invoke_llm_once(llm: Any, messages: list[Any]) -> str:
    """Один вызов LLM и извлечение текста ответа."""
    out = await llm.ainvoke(messages)
    return getattr(out, "content", None) or str(out)


async def _validate_and_refine(
    raw_answer: str,
    source_docs: list[Any],
    postprocess_config: Any,
    llm: Any,
    context: str,
    question_for_refine: str,
) -> tuple[str, bool, Any, dict[str, Any] | None, str, int, str]:
    """Валидация ответа и при необходимости self-refine.

    Возвращает (final_text, refine_used, validation_report,
    validation_warning, status, refine_attempts, quality_gate_status).
    """
    if not postprocess_config:
        status = "context_insufficient" if raw_answer.strip() == RAG_NO_ANSWER_IN_CONTEXT else "ok"
        quality_gate_status = "ok" if status == "ok" else "failed"
        return raw_answer, False, None, None, status, 0, quality_gate_status
    cfg = postprocess_config
    validation = validate_answer(raw_answer, source_docs, cfg)
    refine_used = False
    max_attempts = getattr(cfg, "rag_max_refine_attempts", 1)

    _MAX_SIG_ITEMS = 10
    _MAX_SIG_STR_LEN = 60

    def _truncate_for_signature(s: str) -> str:
        s = (s or "").strip()
        return s[:_MAX_SIG_STR_LEN]

    def _format_error_signature(report: Any) -> tuple[Any, ...]:
        items: list[Any] = []
        if report.citation_check == "invalid_refs":
            invalids = tuple(sorted(set(report.invalid_ref_numbers)))[:_MAX_SIG_ITEMS]
            items.append(("INVALID_REF", invalids))
        elif report.citation_check == "no_refs":
            items.append(("NO_REFS",))
        if report.quote_check == "quote_not_found":
            quotes = tuple(sorted(set(_truncate_for_signature(q) for q in report.quote_violations)))
            items.append(("QUOTATION_MISMATCH", quotes[:_MAX_SIG_ITEMS]))
        return tuple(items)

    def _format_error_score(report: Any) -> int:
        return (len(report.invalid_ref_numbers) if report.citation_check == "invalid_refs" else 0) + (
            len(report.quote_violations) if report.quote_check == "quote_not_found" else 0
        )

    initial_report = validation.validation_report
    initial_format_signature = _format_error_signature(initial_report)
    initial_format_score = _format_error_score(initial_report)
    format_trace: list[dict[str, Any]] = []
    refine_attempts = 0

    for _ in range(max_attempts):
        if validation.validation_passed:
            break
        if not getattr(cfg, "rag_enable_self_refine", False):
            break
        refine_used = True
        refine_attempts += 1
        refine_prompt = build_refine_prompt(
            question_for_refine,
            context,
            validation.final_answer,
            validation.validation_report,
            len(source_docs),
        )
        refine_out = await llm.ainvoke([HumanMessage(content=refine_prompt)])
        new_text = getattr(refine_out, "content", None) or str(refine_out)
        validation = validate_answer(new_text, source_docs, cfg)
        format_trace.append(
            {
                "refine_attempt": refine_attempts,
                "citation_check": validation.validation_report.citation_check,
                "invalid_ref_numbers": validation.validation_report.invalid_ref_numbers,
                "quote_check": validation.validation_report.quote_check,
                "quote_violations": validation.validation_report.quote_violations,
                "consistency_check": validation.validation_report.consistency_check,
                "nli_violations_count": len(validation.validation_report.nli_violations)
                if validation.validation_report.consistency_check == "fail"
                else 0,
                "format_error_score": _format_error_score(validation.validation_report),
            },
        )
    final_text = validation.final_answer
    # Приоритет статуса: явный канонический ответ "нет ответа в контексте"
    # должен быть `context_insufficient` даже если валидация формата
    # тоже ругается на отсутствие ссылок.
    if final_text.strip() == RAG_NO_ANSWER_IN_CONTEXT:
        status = "context_insufficient"
    elif validation.validation_report.consistency_check == "fail":
        status = "logic_error"
    elif (
        validation.validation_report.citation_check in {"invalid_refs", "no_refs"}
        or validation.validation_report.quote_check == "quote_not_found"
    ):
        status = "format_error"
    else:
        status = "ok"
    report = (
        asdict(validation.validation_report)
        if getattr(cfg, "rag_validation_report_in_response", False)
        else None
    )
    final_format_signature = _format_error_signature(validation.validation_report)
    final_format_score = _format_error_score(validation.validation_report)

    if validation.validation_passed:
        quality_gate_status = "ok"
    elif refine_attempts >= 2 and final_format_signature == initial_format_signature:
        # Стагнация: тот же "типовой набор" форматных поломок не улучшился по счёту.
        quality_gate_status = "stagnation" if final_format_score >= initial_format_score else "failed"
    else:
        quality_gate_status = "failed"

    if report is not None:
        report["quality_gate_status"] = quality_gate_status
        report["refine_attempts"] = refine_attempts
        report["quality_gate_trace"] = format_trace
    warning = (
        build_validation_warning(validation.validation_report)
        if not validation.validation_passed
        else None
    )
    return final_text, refine_used, report, warning, status, refine_attempts, quality_gate_status


class RAGChain:
    """RAG цепочка для генерации ответов на основе извлеченных документов.

    Использует LangChain RetrievalQA chain под капотом.
    """

    def __init__(
        self,
        *,
        retriever: RAGRetrieverProtocol,
        llm: LLM,
        query_fanout_llm: Any | None = None,
        prompt_template: str | None = None,
        return_source_documents: bool = True,
        chain_type: str = "stuff",  # "stuff", "map_reduce", "refine", "map_rerank"
        postprocess_config: Any | None = None,
    ):
        """Инициализация RAG цепочки.

        Args:
        -----
            retriever: Retriever для поиска релевантных документов
            llm: Языковая модель для генерации ответов
            prompt_template: Шаблон промпта (опционально)
            return_source_documents: Возвращать ли исходные документы в результате
            chain_type: Тип цепочки LangChain
            postprocess_config: Опционально объект с rag_validate_citations, rag_validate_quotes и др.
        """
        self._retriever = retriever
        self._llm = llm
        self._query_fanout_llm = query_fanout_llm
        self._prompt_template = prompt_template or DEFAULT_PROMPT_TEMPLATE
        self._return_source_documents = return_source_documents
        self._chain_type = chain_type
        self._postprocess_config = postprocess_config
        self._chain: Any = None

        # LangChain 1.x: цепочка вручную с RunnablePassthrough
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_SYSTEM_PROMPT),
                ("human", RAG_USER_MESSAGE_TEMPLATE),
            ],
        )

        def format_docs(docs: list[Any]) -> str:
            return build_numbered_context(docs)

        async def async_retriever(query: str) -> list[Any]:
            return await self._retriever.aget_relevant_documents(query)

        runnable_retriever: Any = RunnableLambda(async_retriever)
        self._chain = (
            {
                "context": runnable_retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | prompt
            | self._llm
            | StrOutputParser()
        )

        logger.info(
            "RAG цепочка инициализирована (chain_type=%s, return_source_documents=%s)",
            chain_type,
            return_source_documents,
        )

    async def ainvoke(
        self,
        query: str | None = None,
        messages: list[dict[str, str]] | None = None,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
        expander_deps: dict[str, Any] | None = None,
        hierarchical_context_deps: dict[str, Any] | None = None,
        **_kwargs: Any,  # совместимость с дополнительными аргументами вызова
    ) -> dict[str, Any]:
        """Асинхронный вызов RAG цепочки.

        Либо query (один запрос), либо messages (диалог в формате OpenAI).
        При messages бэкенд сам формирует запрос для поиска и передаёт диалог в LLM.
        filter_metadata ограничивает поиск по документам (например source_id).
        top_k ограничивает количество документов в контексте.
        hierarchical_context_deps: unit_repo, processed_doc_repo, es_client для иерархического контекста.
        """
        t0 = time.perf_counter()
        timings_ms: dict[str, int] = {}

        query_str = _build_retrieval_query(query, messages)

        t_clean_start = time.perf_counter()
        cleaning_result = await _maybe_clean_and_detect_chitchat(
            query_str,
            messages,
            self._llm,
            self._postprocess_config,
        )
        timings_ms["cleaning"] = int((time.perf_counter() - t_clean_start) * 1000)
        if cleaning_result.is_chitchat and cleaning_result.chitchat_response is not None:
            return {
                "result": cleaning_result.chitchat_response,
                "source_documents": [],
                "status": "ok",
                "timings_ms": {
                    **timings_ms,
                    "total": int((time.perf_counter() - t0) * 1000),
                },
            }
        query_str = cleaning_result.query
        structured_question = cleaning_result.structured_question or query_str

        fanout_llm = self._query_fanout_llm or self._llm
        t_projections_start = time.perf_counter()
        projections, projection_timings_ms = await _build_query_projections(
            query_str,
            llm=fanout_llm,
            config=self._postprocess_config,
        )
        timings_ms["query_projections"] = int((time.perf_counter() - t_projections_start) * 1000)
        for pk, pv in projection_timings_ms.items():
            if isinstance(pv, int):
                timings_ms[pk] = pv
        t_retrieve_start = time.perf_counter()
        source_docs = await _retrieve_documents(
            query_str,
            self._retriever,
            filter_metadata,
            top_k,
            projections=projections,
            postprocess_config=self._postprocess_config,
            rerank_query=structured_question,
        )
        timings_ms["retrieve"] = int((time.perf_counter() - t_retrieve_start) * 1000)
        retriever_timings_raw = (
            source_docs[0].metadata.get("_retriever_timings_ms")
            if source_docs and isinstance(getattr(source_docs[0], "metadata", None), dict)
            else None
        )
        if isinstance(retriever_timings_raw, dict):
            for k, v in retriever_timings_raw.items():
                if isinstance(v, int):
                    timings_ms[f"retriever_{k}"] = v
                elif k == "fanout_projection_breakdown" and isinstance(v, list):
                    timings_ms[f"retriever_{k}"] = v
        if not source_docs:
            logger.info(
                "RAG: запрос обработан с 0 документов (LLM не вызывался): '%s...'",
                query_str[:_RAG_LOG_QUERY_TRUNCATE_LEN]
                if len(query_str) > _RAG_LOG_QUERY_TRUNCATE_LEN
                else query_str,
            )
            return {
                "result": RAG_NO_ANSWER_EMPTY_CONTEXT,
                "source_documents": [],
                "status": "context_insufficient",
                "timings_ms": {
                    **timings_ms,
                    "total": int((time.perf_counter() - t0) * 1000),
                },
            }

        t_expand_start = time.perf_counter()
        source_docs = await _maybe_expand_chunks(
            source_docs,
            self._postprocess_config,
            expander_deps,
        )
        timings_ms["expand_chunks"] = int((time.perf_counter() - t_expand_start) * 1000)
        t_context_start = time.perf_counter()
        context, source_docs, use_hierarchical = await _build_context(
            source_docs,
            self._postprocess_config,
            hierarchical_context_deps,
        )
        timings_ms["build_context"] = int((time.perf_counter() - t_context_start) * 1000)

        t_prompt_start = time.perf_counter()
        llm_messages = _build_llm_messages(
            context,
            structured_question,
            messages,
            use_hierarchical=use_hierarchical,
            system_prompt_base=RAG_SYSTEM_PROMPT,
            replace_last_user_with=cleaning_result.structured_question,
        )
        timings_ms["build_prompt_messages"] = int((time.perf_counter() - t_prompt_start) * 1000)
        t_llm_start = time.perf_counter()
        raw_text = await _invoke_llm_once(self._llm, llm_messages)
        timings_ms["llm_answer"] = int((time.perf_counter() - t_llm_start) * 1000)
        t_validate_start = time.perf_counter()
        (
            final_text,
            refine_used,
            validation_report,
            validation_warning,
            status,
            refine_attempts,
            quality_gate_status,
        ) = await _validate_and_refine(
            raw_answer=raw_text,
            source_docs=source_docs,
            postprocess_config=self._postprocess_config,
            llm=self._llm,
            context=context,
            question_for_refine=structured_question,
        )
        timings_ms["validate_and_refine"] = int((time.perf_counter() - t_validate_start) * 1000)
        timings_ms["total"] = int((time.perf_counter() - t0) * 1000)

        result: dict[str, Any] = {
            "result": final_text,
            "source_documents": source_docs if self._return_source_documents else [],
            "status": status,
            "refine_attempts": refine_attempts,
            "quality_gate_status": quality_gate_status,
            "timings_ms": timings_ms,
        }
        if source_docs and self._return_source_documents:
            result["chunks_used"] = build_chunks_used(source_docs)
        if refine_used:
            result["refine_used"] = True
        if validation_report is not None:
            result["validation_report"] = validation_report
        if validation_warning is not None:
            result["validation_warning"] = validation_warning

        scope_info = ""
        if filter_metadata:
            scope_info = f", scope filter_metadata={filter_metadata}"
        logger.info(
            "RAG цепочка обработала запрос: '%s...' (найдено документов: %s%s)",
            query_str[:_RAG_LOG_QUERY_TRUNCATE_LEN]
            if len(query_str) > _RAG_LOG_QUERY_TRUNCATE_LEN
            else query_str,
            len(result.get("source_documents", [])),
            scope_info,
        )
        return result

    def invoke(
        self,
        query: str,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int | None = None,
        expander_deps: dict[str, Any] | None = None,
        hierarchical_context_deps: dict[str, Any] | None = None,
        **_kwargs: Any,  # совместимость с дополнительными аргументами вызова
    ) -> dict[str, Any]:
        """Синхронный вызов RAG цепочки. Делегирует в ainvoke через
        asyncio.run.

        Args:
        -----
            query: Вопрос пользователя
            filter_metadata: Фильтр по метаданным (например source_id)
            top_k: Максимум документов в контексте
            \\*\\*_kwargs: Дополнительные параметры для chain

        Returns:
        --------
            Словарь с ключами: result (ответ модели), source_documents (если return_source_documents=True).
        """
        return asyncio.run(
            self.ainvoke(
                query=query,
                filter_metadata=filter_metadata,
                top_k=top_k,
                expander_deps=expander_deps,
                hierarchical_context_deps=hierarchical_context_deps,
                **_kwargs,
            ),
        )

    @property
    def retriever(self) -> BaseRetriever:
        """Возвращает retriever (HybridRetriever наследует BaseRetriever)."""
        return cast("BaseRetriever", self._retriever)

    @property
    def llm(self) -> LLM:
        """Возвращает LLM."""
        return self._llm


def create_rag_chain(  # noqa: PLR0913
    *,
    vector_db_client: Any,  # VectorDBClient
    es_client: Any,  # ElasticsearchClient
    embedding_vectorizer: Any,  # BaseVectorizer
    llm: LLM,
    qdrant_collection_name: str,
    top_k_vector: int = 5,
    top_k_text: int = 5,
    reranker: Any = None,  # AsyncReranker (локальный или HTTP); без него — ранжирование по скору поиска
    top_k_candidates: int = 20,
    prompt_template: str | None = None,
    return_source_documents: bool = True,
    chain_type: str = "stuff",
    postprocess_config: Any | None = None,
    query_fanout_llm: Any | None = None,
) -> RAGChain:
    """Фабричная функция для создания RAG цепочки.

    Args:
        vector_db_client: Клиент для векторной БД (Qdrant)
        es_client: Клиент для Elasticsearch
        embedding_vectorizer: Векторизатор для преобразования запросов в векторы
        llm: Языковая модель для генерации ответов
        qdrant_collection_name: Имя коллекции в Qdrant
        top_k_vector: Количество результатов из векторного поиска
        top_k_text: Количество результатов из текстового поиска
        reranker: Опциональный reranker для улучшения ранжирования
        top_k_candidates: Количество кандидатов для reranker
        prompt_template: Шаблон промпта (опционально)
        return_source_documents: Возвращать ли исходные документы в результате
        chain_type: Тип цепочки LangChain

    Returns:
        RAGChain экземпляр
    """
    # Создаем гибридный retriever
    retriever = HybridRetriever(
        vector_db_client=vector_db_client,
        es_client=es_client,
        embedding_vectorizer=embedding_vectorizer,
        qdrant_collection_name=qdrant_collection_name,
        top_k_vector=top_k_vector,
        top_k_text=top_k_text,
        reranker=reranker,
        top_k_candidates=top_k_candidates,
    )

    # Создаем RAG цепочку
    return RAGChain(
        retriever=retriever,
        llm=llm,
        query_fanout_llm=query_fanout_llm,
        prompt_template=prompt_template,
        return_source_documents=return_source_documents,
        chain_type=chain_type,
        postprocess_config=postprocess_config,
    )
