"""Тесты экспорта golden и адаптера ответа RAG."""

from __future__ import annotations

from types import SimpleNamespace

from kirana.evaluation.golden_export import golden_case_dict_from_qa, validate_quotes_in_chunk
from kirana.evaluation.models import ChunkSuitability, QAPair, QAQualityVerdict
from kirana.evaluation.rag_response_adapter import rag_query_response_to_parts
from kirana.evaluation.synthetic_dataset import SyntheticGoldenGenerator


def test_validate_quotes_in_chunk_ok() -> None:
    chunk = "Василиски убивают взглядом и обращают в камень."
    ok, bad = validate_quotes_in_chunk(["Василиски убивают взглядом"], chunk)
    assert ok and bad == []


def test_validate_quotes_in_chunk_fail() -> None:
    chunk = "Другой текст."
    ok, bad = validate_quotes_in_chunk(["не существует"], chunk)
    assert not ok


def test_golden_case_dict_from_qa() -> None:
    qa = QAPair(
        question="Кто?",
        answer="Герой.",
        difficulty="простой",
        question_type="точечный_факт",
        ground_truth_contexts=["Строка из книги"],
        retrieval_anchors=["Строка", "книги", "из книги", "Строка из"],
    )
    row = golden_case_dict_from_qa(
        qa=qa,
        source_id="550e8400-e29b-41d4-a716-446655440000",
        chunk_id="660e8400-e29b-41d4-a716-446655440001",
        model_name="test-model",
        case_index=0,
        suitability=ChunkSuitability(
            is_suitable=True,
            reason="Есть самостоятельный факт",
            user_intent="Понять, кто герой",
            expected_question_family="персонаж",
            semantic_facts=["герой из книги"],
            entities=["Герой"],
            quality_score=0.91,
        ),
        quality=QAQualityVerdict(
            is_acceptable=True,
            score=0.93,
            reject_reason="",
            has_realistic_user_intent=True,
            avoids_narrator_pov=True,
            not_trivia_wording=True,
            not_context_order_dependent=True,
            single_focus=True,
        ),
    )
    assert row["source_id"] == "550e8400-e29b-41d4-a716-446655440000"
    assert row["gold_chunk_id"] == "660e8400-e29b-41d4-a716-446655440001"
    assert row["must_have_quotes"] == []
    assert row["must_have_keywords"] == []
    assert row["question"] == "Кто?"
    assert "synthetic-from-qdrant" in row["notes"]
    assert "user_intent=Понять, кто герой" in row["notes"]


def test_qapair_normalizes_english_difficulty() -> None:
    qa = QAPair(
        question="Кто?",
        answer="Герой.",
        difficulty="medium",
        question_type="точечный_факт",
        ground_truth_contexts=["Строка из книги"],
        retrieval_anchors=["Строка", "книги", "из книги", "Строка из"],
    )
    assert qa.difficulty == "средний"


def test_generate_rows_rejects_unsuitable_chunk(monkeypatch) -> None:
    generator = object.__new__(SyntheticGoldenGenerator)
    generator.settings = SimpleNamespace(
        questions_count=1,
        context_window_chunks=0,
        scroll_oversampling_factor=1,
        max_generation_attempts=None,
        min_chunk_suitability_score=0.72,
        min_qa_quality_score=0.8,
        llm_model_name="test-model",
        source_id="550e8400-e29b-41d4-a716-446655440000",
    )
    generator.stats = {
        "scrolled": 0,
        "suitable": 0,
        "qa_generated": 0,
        "quality_accepted": 0,
        "rejected_by_suitability": 0,
        "rejected_by_quality": 0,
        "llm_failures": 0,
    }
    generator.rng = SimpleNamespace(shuffle=lambda _: None)
    point = SimpleNamespace(
        id="660e8400-e29b-41d4-a716-446655440001",
        payload={"text": "Герой просто шёл по коридору.", "chunk_id": "chunk-1"},
    )
    monkeypatch.setattr(generator, "_scroll_chunks", lambda **_: [point])
    monkeypatch.setattr(
        generator,
        "_assess_chunk",
        lambda **_: ChunkSuitability(
            is_suitable=False,
            reason="Проходное описание без самостоятельного знания",
            user_intent="не делать вопрос",
            expected_question_family="reject",
            semantic_facts=[],
            entities=[],
            quality_score=0.2,
        ),
    )
    monkeypatch.setattr(
        generator,
        "_generate_qa",
        lambda **_: (_ for _ in ()).throw(AssertionError("QA must not be generated")),
    )

    assert generator.generate_rows() == []
    assert generator.stats["rejected_by_suitability"] == 1
    assert generator.stats["qa_generated"] == 0


def test_rag_query_response_to_parts() -> None:
    resp = {
        "answer": "Ответ",
        "sources": [
            {
                "chunk_id": "11111111-1111-1111-1111-111111111111",
                "content": "Текст чанка",
                "score": 0.9,
                "metadata": {"foo": "bar"},
            },
        ],
    }
    answer, texts, full = rag_query_response_to_parts(resp)
    assert answer == "Ответ"
    assert texts == ["Текст чанка"]
    assert len(full) == 1
    assert full[0]["page_content"] == "Текст чанка"
    assert full[0]["metadata"]["chunk_id"] == "11111111-1111-1111-1111-111111111111"
