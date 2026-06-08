# tests/rag/test_graph_context_prompt.py

from types import SimpleNamespace

from kirana.rag.chain import build_numbered_context, extract_graph_relation_summaries


def test_build_numbered_context_includes_graph_block() -> None:
    docs = [
        SimpleNamespace(
            page_content="Текст фрагмента.",
            metadata={"graph_relation_summaries": ["Дрейк — поручение — граф"]},
        ),
    ]
    ctx = build_numbered_context(docs)
    assert "Связи персонажей (граф документа)" in ctx
    assert "1. Дрейк — поручение — граф" in ctx
    assert "Фрагмент 1:" in ctx


def test_extract_graph_relation_summaries_dedupes() -> None:
    docs = [
        SimpleNamespace(metadata={"graph_relation_summaries": ["A — B", "A — B"]}),
        SimpleNamespace(metadata={"graph_relation_summaries": ["C — D"]}),
    ]
    assert extract_graph_relation_summaries(docs) == ["A — B", "C — D"]
