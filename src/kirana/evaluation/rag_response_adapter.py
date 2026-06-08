"""Маппинг ответа Kirana ``POST /api/v1/rag/query`` в структуру, удобную для DeepEval."""

from __future__ import annotations

from typing import Any


def kirana_source_to_retrieval_doc(src: dict[str, Any]) -> dict[str, Any]:
    """Один элемент ``sources`` → dict с ``page_content`` и ``metadata`` (как в assist3)."""
    meta = dict(src.get("metadata") or {})
    cid = src.get("chunk_id")
    if cid is not None and "chunk_id" not in meta:
        meta["chunk_id"] = str(cid)
    return {
        "page_content": str(src.get("content") or ""),
        "metadata": meta,
    }


def rag_query_response_to_parts(resp: dict[str, Any]) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Из JSON-ответа RAG: ``answer``, ``retrieval_context`` (строки), ``full_retrieval_context`` (dict)."""
    answer = str(resp.get("answer") or "")
    sources = resp.get("sources") or []
    if not isinstance(sources, list):
        sources = []
    full_docs: list[dict[str, Any]] = []
    texts: list[str] = []
    for s in sources:
        if not isinstance(s, dict):
            continue
        doc = kirana_source_to_retrieval_doc(s)
        full_docs.append(doc)
        texts.append(str(doc.get("page_content") or ""))
    return answer, texts, full_docs


def build_test_case_metadata(
    *,
    full_retrieval_context: list[dict[str, Any]],
    source_id: str,
    gold_chunk_id: str | None,
    formatted_question: str,
    original_question: str,
) -> dict[str, Any]:
    """Поле ``additional_metadata`` для ``LLMTestCase``."""
    meta: dict[str, Any] = {
        "full_retrieval_context": full_retrieval_context,
        "formatted_question": formatted_question,
        "original_question": original_question,
        "source_id": str(source_id),
    }
    if gold_chunk_id:
        meta["ground_truth_chunk_id"] = str(gold_chunk_id).strip()
    return meta
