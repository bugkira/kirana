# src/kirana/rag/hierarchical_context.py
# Иерархический контекст RAG: Enrichment → Grouping → Rendering (см. rag_global_context_summaries.md)

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any
from uuid import UUID

from kirana.database.exceptions import DatabaseError
from kirana.rag.text_enrichment import fetch_unit_summaries_batch, fetch_unit_summary_text

if TYPE_CHECKING:
    from langchain_core.documents import Document

    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.postgres.repositories import (
        ProcessedDocumentRepository,
        StructuralUnitRepository,
    )

logger = logging.getLogger(__name__)


@dataclass
class UnitEnrichment:
    """Данные по структурной единице для рендеринга."""

    unit_id: UUID
    processed_doc_id: UUID
    title: str | None
    sequence_order: int
    summary_text: str = ""


@dataclass
class DocEnrichment:
    """Данные по документу для рендеринга."""

    processed_doc_id: UUID
    doc_title: str
    doc_summary: str = ""


@dataclass
class EnrichmentData:
    """Результат fetch_hierarchy_and_summaries: по unit_id и по
    processed_doc_id."""

    by_unit: dict[UUID, UnitEnrichment] = field(default_factory=dict)
    by_doc: dict[UUID, DocEnrichment] = field(default_factory=dict)


def _norm_uuid(v: object) -> UUID | None:
    """Приводит значение к UUID или возвращает None."""
    if v is None:
        return None
    if isinstance(v, UUID):
        return v
    try:
        return UUID(str(v))
    except (TypeError, ValueError):
        return None


def _collect_unit_and_doc_ids(
    merged_docs: list[Document],
) -> tuple[list[UUID], set[UUID]]:
    """Собирает уникальные unit_id и processed_doc_id из метаданных
    документов."""
    unit_ids: list[UUID] = []
    seen_units: set[UUID] = set()
    doc_ids: set[UUID] = set()
    for doc in merged_docs:
        meta = getattr(doc, "metadata", {}) or {}
        uid = _norm_uuid(meta.get("unit_id"))
        pid = _norm_uuid(meta.get("processed_doc_id"))
        if uid and uid not in seen_units:
            seen_units.add(uid)
            unit_ids.append(uid)
        if pid:
            doc_ids.add(pid)
    if not unit_ids:
        for doc in merged_docs:
            meta = getattr(doc, "metadata", {}) or {}
            pid = _norm_uuid(meta.get("processed_doc_id"))
            if pid:
                doc_ids.add(pid)
    return unit_ids, doc_ids


async def _fetch_units(unit_repo: StructuralUnitRepository, unit_ids: list[UUID]) -> list[Any]:
    """Загружает юниты из PG по списку unit_id."""
    if not unit_ids:
        return []
    try:
        return await unit_repo.get_many_by_unit_ids(unit_ids=unit_ids)
    except DatabaseError as e:
        logger.warning("get_many_by_unit_ids failed: %s", e)
        return []


def _fill_unit_enrichments(
    data: EnrichmentData,
    units: list[Any],
    unit_summaries: dict[tuple[UUID, str], list[Any]],
) -> None:
    """Заполняет data.by_unit по данным из PG и ES."""
    for u in units:
        key = (u.unit_id, "unit")
        summaries = unit_summaries.get(key, [])
        summary_text = summaries[0].summary_text if summaries else ""
        data.by_unit[u.unit_id] = UnitEnrichment(
            unit_id=u.unit_id,
            processed_doc_id=u.processed_doc_id,
            title=getattr(u, "title", None) or "",
            sequence_order=getattr(u, "sequence_order", 0) or 0,
            summary_text=summary_text,
        )


async def _fetch_doc_enrichment(
    pid: UUID,
    processed_doc_repo: ProcessedDocumentRepository,
    unit_repo: StructuralUnitRepository,
    es_client: ElasticsearchClient | None,
) -> DocEnrichment:
    """Один документ: заголовок и резюме документа."""
    try:
        pdoc = await processed_doc_repo.get(processed_doc_id=pid)
    except DatabaseError as e:
        logger.warning("processed_doc_repo.get(%s) failed: %s", pid, e)
        pdoc = None
    doc_title = (pdoc.title if pdoc else "") or str(pid)
    doc_summary = ""
    if unit_repo and es_client:
        try:
            units_in_doc = await unit_repo.list_by_document(processed_doc_id=pid)
            root_units = [u for u in units_in_doc if getattr(u, "parent_unit_id", None) is None]
            for ru in root_units:
                st = await fetch_unit_summary_text(
                    es_client,
                    unit_id=ru.unit_id,
                    summarized_object_type="unit",
                )
                if st:
                    doc_summary += (doc_summary and " ") + st
        except DatabaseError as e:
            logger.debug("Doc summary for %s: %s", pid, e)
    return DocEnrichment(processed_doc_id=pid, doc_title=doc_title, doc_summary=doc_summary)


async def fetch_hierarchy_and_summaries(
    merged_docs: list[Document],
    *,
    unit_repo: StructuralUnitRepository,
    processed_doc_repo: ProcessedDocumentRepository,
    es_client: ElasticsearchClient | None,
) -> EnrichmentData:
    """Собирает по merged_docs иерархию (PG), названия документов и резюме
    (ES).

    Возвращает EnrichmentData для build_hierarchical_context.
    """
    data = EnrichmentData()
    if not merged_docs:
        return data
    unit_ids, doc_ids = _collect_unit_and_doc_ids(merged_docs)
    if not unit_ids:
        logger.debug("Нет unit_id в merged_docs, иерархический контекст без обогащения юнитов")

    units = await _fetch_units(unit_repo, unit_ids)
    unit_summaries = await fetch_unit_summaries_batch(
        es_client,
        unit_ids=unit_ids,
    )
    _fill_unit_enrichments(data, units, unit_summaries)
    doc_ids.update(u.processed_doc_id for u in units)

    for pid in doc_ids:
        if pid not in data.by_doc:
            data.by_doc[pid] = await _fetch_doc_enrichment(
                pid,
                processed_doc_repo,
                unit_repo,
                es_client,
            )
    return data


def _group_docs_by_doc_unit(
    merged_docs: list[Document],
) -> tuple[dict[UUID, dict[UUID, list[Document]]], list[Document]]:
    """Группирует документы по (processed_doc_id, unit_id); возвращает
    (by_doc_unit, ungrouped)."""
    by_doc_unit: dict[UUID, dict[UUID, list[Document]]] = defaultdict(lambda: defaultdict(list))
    ungrouped: list[Document] = []
    for doc in merged_docs:
        meta = getattr(doc, "metadata", {}) or {}
        pid = _norm_uuid(meta.get("processed_doc_id"))
        uid = _norm_uuid(meta.get("unit_id"))
        if pid is uid is None:
            ungrouped.append(doc)
            continue
        if pid is None:
            pid = uid
            if uid is None:
                ungrouped.append(doc)
                continue
        if uid is None:
            uid = pid
        if pid is not None and uid is not None:
            by_doc_unit[pid][uid].append(doc)
    return by_doc_unit, ungrouped


def _max_score(docs: list[Document]) -> float:
    return max((float(d.metadata.get("score", 0)) for d in docs), default=0.0)


def _render_markdown_with_docs(
    by_doc_unit: dict[UUID, dict[UUID, list[Document]]],
    ungrouped: list[Document],
    enrichment_data: EnrichmentData,
) -> tuple[str, list[Document]]:
    """Рендерит Markdown из сгруппированных документов и возвращает (markdown,
    ordered_docs)."""
    from langchain_core.documents import Document as LangchainDocument

    by_unit = enrichment_data.by_unit
    by_doc = enrichment_data.by_doc
    doc_ids_ordered = sorted(
        by_doc_unit.keys(),
        key=lambda d: _max_score(list(chain.from_iterable(by_doc_unit[d].values()))),
        reverse=True,
    )
    chunks: list[str] = []
    ordered_docs: list[Document] = []
    fragment_num = 0
    for pid in doc_ids_ordered:
        doc_enrich = by_doc.get(pid)
        doc_title = doc_enrich.doc_title if doc_enrich else str(pid)
        doc_summary = doc_enrich.doc_summary if doc_enrich else ""
        chunks.append(f'# Документ: "{doc_title}"')
        if doc_summary:
            fragment_num += 1
            summary_doc = LangchainDocument(
                page_content=doc_summary,
                metadata={
                    "context_tier": "B",
                    "context_tier_detail": "B_summaries",
                    "summary_level": "document",
                    "processed_doc_id": str(pid),
                    "title": doc_title,
                },
            )
            chunks.extend(
                (
                    f"> **Фрагмент {fragment_num}**",
                    f"> *Резюме документа:* {doc_summary}",
                ),
            )
            ordered_docs.append(summary_doc)
        unit_to_docs = by_doc_unit[pid]
        unit_ids_sorted = sorted(
            unit_to_docs.keys(),
            key=lambda u: (by_unit.get(u) and by_unit[u].sequence_order) or 0,
        )
        for uid in unit_ids_sorted:
            unit_enrich = by_unit.get(uid)
            unit_title = (unit_enrich.title if unit_enrich else "") or str(uid)
            unit_summary = (unit_enrich.summary_text if unit_enrich else "") or ""
            chunks.append(f'## Раздел: "{unit_title}"')
            if unit_summary:
                fragment_num += 1
                summary_doc = LangchainDocument(
                    page_content=unit_summary,
                    metadata={
                        "context_tier": "B",
                        "context_tier_detail": "B_summaries",
                        "summary_level": "unit",
                        "processed_doc_id": str(pid),
                        "unit_id": str(uid),
                        "title": unit_title,
                    },
                )
                chunks.extend(
                    (
                        f"> **Фрагмент {fragment_num}**",
                        f"> *Резюме раздела:* {unit_summary}",
                    ),
                )
                ordered_docs.append(summary_doc)
            frags = sorted(
                unit_to_docs[uid],
                key=lambda d: int(d.metadata.get("sequence_order_in_unit", 0)),
            )
            for doc in frags:
                fragment_num += 1
                chunks.extend((f"> **Фрагмент {fragment_num}**", f"> {doc.page_content}"))
                ordered_docs.append(doc)
        chunks.append("---")
    if ungrouped:
        chunks.append('# Документ: "Фрагменты без структуры"')
        for doc in ungrouped:
            fragment_num += 1
            chunks.extend((f"> **Фрагмент {fragment_num}**", f"> {doc.page_content}"))
            ordered_docs.append(doc)
    markdown = "\n\n".join(chunks).rstrip("\n-")
    if markdown.endswith("\n\n---"):
        markdown = markdown[:-4].rstrip()
    return markdown, ordered_docs


def build_hierarchical_context(
    merged_docs: list[Document],
    enrichment_data: EnrichmentData,
    config: object | None = None,
) -> tuple[str, list[Document]]:
    """Группирует merged_docs по документу и юниту, сортирует (документы по
    макс.

    скору, внутри по sequence_order), рендерит Markdown и возвращает
    (markdown, ordered_docs).
    """
    if not merged_docs:
        return "", []
    by_doc_unit, ungrouped = _group_docs_by_doc_unit(merged_docs)
    markdown, ordered_docs = _render_markdown_with_docs(by_doc_unit, ungrouped, enrichment_data)
    max_chars = getattr(config, "rag_hierarchical_context_max_chars", None) if config else None
    if max_chars and len(markdown) > max_chars:
        markdown, ordered_docs = _trim_tail_to_chars(markdown, ordered_docs, max_chars)
    return markdown, ordered_docs


def _find_last_fragment_end(markdown: str, max_chars: int, frag_marker: str) -> int:
    """Индекс конца последнего фрагмента, умещающегося в max_chars; 0 если ни
    один не подошёл."""
    pos = 0
    last_end = 0
    while True:
        i = markdown.find(frag_marker, pos)
        if i < 0:
            break
        end = markdown.find(frag_marker, i + 1)
        if end < 0:
            end = markdown.find("\n\n---", i + 1)
        if end < 0:
            end = len(markdown)
        if end <= max_chars:
            last_end = end
        else:
            break
        pos = i + 1
    return last_end


def _trim_tail_to_chars(
    markdown: str,
    ordered_docs: list[Document],
    max_chars: int,
) -> tuple[str, list[Document]]:
    """Обрезает хвост контекста по границам фрагментов (целыми блоками
    «Фрагмент N»)."""
    if len(markdown) <= max_chars:
        return markdown, ordered_docs
    frag_marker = "\n\n> **Фрагмент "
    last_end = _find_last_fragment_end(markdown, max_chars, frag_marker)
    if last_end == 0:
        new_md = markdown[:max_chars].rstrip()
    else:
        new_md = markdown[:last_end].rstrip()
        if new_md.endswith("---"):
            new_md = new_md.rstrip("\n-").rstrip()
    n = new_md.count("> **Фрагмент ")
    return new_md, ordered_docs[:n]
