# tests/rag/test_hierarchical_context.py

from uuid import uuid4

import pytest
from langchain_core.documents import Document

from kirana.rag.hierarchical_context import (
    DocEnrichment,
    EnrichmentData,
    UnitEnrichment,
    build_hierarchical_context,
    fetch_hierarchy_and_summaries,
)


def test_build_hierarchical_context_groups_by_doc_and_unit() -> None:
    """Группировка: по processed_doc_id и unit_id, оба документа и разделы попадают в вывод."""
    doc_id_1 = uuid4()
    doc_id_2 = uuid4()
    unit_a = uuid4()
    unit_b = uuid4()
    unit_c = uuid4()
    docs = [
        Document("text1", metadata={"processed_doc_id": doc_id_1, "unit_id": unit_a, "score": 0.5}),
        Document("text2", metadata={"processed_doc_id": doc_id_1, "unit_id": unit_b, "score": 0.3}),
        Document("text3", metadata={"processed_doc_id": doc_id_2, "unit_id": unit_c, "score": 0.9}),
    ]
    data = EnrichmentData(
        by_unit={
            unit_a: UnitEnrichment(unit_a, doc_id_1, "Section A", 0, ""),
            unit_b: UnitEnrichment(unit_b, doc_id_1, "Section B", 1, ""),
            unit_c: UnitEnrichment(unit_c, doc_id_2, "Section C", 0, ""),
        },
        by_doc={
            doc_id_1: DocEnrichment(doc_id_1, "Doc One", "Summary 1"),
            doc_id_2: DocEnrichment(doc_id_2, "Doc Two", "Summary 2"),
        },
    )
    markdown, ordered = build_hierarchical_context(docs, data, None)
    assert "Doc One" in markdown
    assert "Doc Two" in markdown
    assert "text1" in markdown
    assert "text2" in markdown
    assert "text3" in markdown
    # В ordered теперь также попадают резюме документов как источники (B_summaries)
    assert len(ordered) == 5


def test_build_hierarchical_context_docs_ordered_by_max_score() -> None:
    """Документы в Markdown идут по убыванию макс. скора их чанков."""
    doc_lo = uuid4()
    doc_hi = uuid4()
    unit_lo = uuid4()
    unit_hi = uuid4()
    docs = [
        Document("low", metadata={"processed_doc_id": doc_lo, "unit_id": unit_lo, "score": 0.2}),
        Document("high", metadata={"processed_doc_id": doc_hi, "unit_id": unit_hi, "score": 0.95}),
    ]
    data = EnrichmentData(
        by_unit={
            unit_lo: UnitEnrichment(unit_lo, doc_lo, "Lo", 0, ""),
            unit_hi: UnitEnrichment(unit_hi, doc_hi, "Hi", 0, ""),
        },
        by_doc={
            doc_lo: DocEnrichment(doc_lo, "LowDoc", ""),
            doc_hi: DocEnrichment(doc_hi, "HighDoc", ""),
        },
    )
    markdown, ordered = build_hierarchical_context(docs, data, None)
    # HighDoc (max score 0.95) должен идти перед LowDoc (0.2)
    pos_high = markdown.find("HighDoc")
    pos_low = markdown.find("LowDoc")
    assert pos_high >= 0
    assert pos_low >= 0
    assert pos_high < pos_low
    assert ordered[0].page_content == "high"
    assert ordered[1].page_content == "low"


def test_build_hierarchical_context_sections_ordered_by_sequence_order() -> None:
    """Внутри документа разделы и фрагменты по sequence_order."""
    doc_id = uuid4()
    unit_first = uuid4()
    unit_second = uuid4()
    docs = [
        Document(
            "second",
            metadata={
                "processed_doc_id": doc_id,
                "unit_id": unit_second,
                "score": 0.5,
                "sequence_order_in_unit": 0,
            },
        ),
        Document(
            "first",
            metadata={
                "processed_doc_id": doc_id,
                "unit_id": unit_first,
                "score": 0.5,
                "sequence_order_in_unit": 0,
            },
        ),
    ]
    data = EnrichmentData(
        by_unit={
            unit_first: UnitEnrichment(unit_first, doc_id, "FirstSection", 0, ""),
            unit_second: UnitEnrichment(unit_second, doc_id, "SecondSection", 1, ""),
        },
        by_doc={doc_id: DocEnrichment(doc_id, "Doc", "")},
    )
    markdown, ordered = build_hierarchical_context(docs, data, None)
    pos_first = markdown.find("FirstSection")
    pos_second = markdown.find("SecondSection")
    assert pos_first < pos_second
    # Порядок фрагментов в выводе: сначала first (unit 0), потом second (unit 1)
    assert ordered[0].page_content == "first"
    assert ordered[1].page_content == "second"


def test_build_hierarchical_context_markdown_format() -> None:
    """В выводе есть # Документ, ## Раздел, > **Фрагмент N**, и резюме как источники."""
    doc_id = uuid4()
    unit_id = uuid4()
    docs = [
        Document(
            "content", metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5}
        ),
    ]
    data = EnrichmentData(
        by_unit={unit_id: UnitEnrichment(unit_id, doc_id, "MySection", 0, "unit summary")},
        by_doc={doc_id: DocEnrichment(doc_id, "MyDoc", "doc summary")},
    )
    markdown, _ = build_hierarchical_context(docs, data, None)
    assert "# Документ:" in markdown
    assert "MyDoc" in markdown
    assert "Резюме документа" in markdown
    assert "doc summary" in markdown
    assert "## Раздел:" in markdown
    assert "MySection" in markdown
    assert "Резюме раздела" in markdown
    assert "unit summary" in markdown
    assert "> **Фрагмент 1**" in markdown
    assert "> content" in markdown


def test_build_hierarchical_context_returns_ordered_docs_in_render_order() -> None:
    """Второй возвращаемый аргумент — список Document в порядке рендеринга (контракт [1]..[N])."""
    doc_id = uuid4()
    unit_id = uuid4()
    docs = [
        Document("A", metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5}),
        Document("B", metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5}),
    ]
    data = EnrichmentData(
        by_unit={unit_id: UnitEnrichment(unit_id, doc_id, "S", 0, "")},
        by_doc={doc_id: DocEnrichment(doc_id, "D", "")},
    )
    markdown, ordered = build_hierarchical_context(docs, data, None)
    assert len(ordered) == 2
    assert ordered[0].page_content == "A"
    assert ordered[1].page_content == "B"
    assert "Фрагмент 1" in markdown
    assert "Фрагмент 2" in markdown


def test_build_hierarchical_context_ordered_docs_includes_doc_summary_first() -> None:
    """При doc_summary резюме документа идёт первым фрагментом и помечено как B_summaries."""
    doc_id = uuid4()
    unit_id = uuid4()
    docs = [Document("A", metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5})]
    data = EnrichmentData(
        by_unit={unit_id: UnitEnrichment(unit_id, doc_id, "S", 0, "")},
        by_doc={doc_id: DocEnrichment(doc_id, "D", "doc summary")},
    )
    markdown, ordered = build_hierarchical_context(docs, data, None)
    assert "Резюме документа" in markdown
    assert len(ordered) == 2
    assert ordered[0].page_content == "doc summary"
    assert ordered[0].metadata.get("context_tier") == "B"
    assert ordered[0].metadata.get("context_tier_detail") == "B_summaries"
    assert ordered[1].page_content == "A"


def test_build_hierarchical_context_empty_docs() -> None:
    """Пустой список документов — пустая строка и пустой список."""
    markdown, ordered = build_hierarchical_context([], EnrichmentData(), None)
    assert markdown == ""
    assert ordered == []


def test_build_hierarchical_context_trim_max_chars() -> None:
    """При rag_hierarchical_context_max_chars обрезка по границам фрагментов."""
    doc_id = uuid4()
    unit_id = uuid4()
    docs = [
        Document("short", metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5}),
        Document(
            "long " + "x" * 2000,
            metadata={"processed_doc_id": doc_id, "unit_id": unit_id, "score": 0.5},
        ),
    ]
    data = EnrichmentData(
        by_unit={unit_id: UnitEnrichment(unit_id, doc_id, "S", 0, "")},
        by_doc={doc_id: DocEnrichment(doc_id, "D", "")},
    )
    config = type("C", (), {"rag_hierarchical_context_max_chars": 600})()
    markdown, ordered = build_hierarchical_context(docs, data, config)
    assert len(markdown) <= 650  # небольшой запас
    assert len(ordered) <= 2
    assert "short" in markdown


@pytest.mark.asyncio()
async def test_fetch_hierarchy_and_summaries_empty_docs() -> None:
    """При пустом merged_docs возвращается пустой EnrichmentData."""
    unit_repo = None
    processed_doc_repo = None
    es_client = None
    result = await fetch_hierarchy_and_summaries(
        [], unit_repo=unit_repo, processed_doc_repo=processed_doc_repo, es_client=es_client
    )
    assert result.by_unit == {}
    assert result.by_doc == {}
