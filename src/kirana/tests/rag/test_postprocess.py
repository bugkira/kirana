# tests/rag/test_postprocess.py

from unittest.mock import MagicMock, patch

import pytest

from kirana.rag.postprocess import (
    ValidationReport,
    ValidationResult,
    assemble_premise,
    build_refine_prompt,
    build_validation_warning,
    extract_citation_numbers,
    extract_quotes_from_answer,
    normalize_for_quote_compare,
    validate_answer,
    validate_citations,
    validate_quotes,
)


def test_extract_citation_numbers_basic() -> None:
    """[1] и [2] извлекаются как [1, 2]."""
    assert extract_citation_numbers("Текст [1] и [2].") == [1, 2]


def test_extract_citation_numbers_no_refs() -> None:
    """Нет ссылок — пустой список."""
    assert extract_citation_numbers("Нет ссылок здесь.") == []
    assert extract_citation_numbers("") == []


def test_extract_citation_numbers_dedupe() -> None:
    """Повторяющиеся номера — уникальные."""
    assert extract_citation_numbers("[1] снова [1] и [2] [2]") == [1, 2]


def test_extract_citation_numbers_multidigit() -> None:
    """[10], [12] извлекаются."""
    assert extract_citation_numbers("См. [10] и [12].") == [10, 12]


def test_validate_citations_ok() -> None:
    """Все номера в диапазоне 1..N → ok."""
    doc1 = type("Doc", (), {"page_content": "a", "metadata": {}})()
    doc2 = type("Doc", (), {"page_content": "b", "metadata": {}})()
    docs = [doc1, doc2]
    check, invalid = validate_citations("Ответ [1] и [2].", docs)
    assert check == "ok"
    assert invalid == []


def test_validate_citations_invalid_refs() -> None:
    """Номер вне диапазона → invalid_refs."""
    doc1 = type("Doc", (), {"page_content": "a", "metadata": {}})()
    docs = [doc1]  # N=1, только [1] валиден
    check, invalid = validate_citations("Ссылка [1] и [10].", docs)
    assert check == "invalid_refs"
    assert invalid == [10]


def test_validate_citations_no_refs() -> None:
    """Нет ссылок в ответе → no_refs."""
    doc1 = type("Doc", (), {"page_content": "a", "metadata": {}})()
    check, invalid = validate_citations("Просто текст.", [doc1])
    assert check == "no_refs"
    assert invalid == []


def test_validate_citations_zero_invalid() -> None:
    """[0] при N>=1 не входит в 1..N."""
    doc1 = type("Doc", (), {"page_content": "a", "metadata": {}})()
    check, invalid = validate_citations("См. [0].", [doc1])
    assert check == "invalid_refs"
    assert invalid == [0]


# --- Quotes ---


def _doc(content: str):
    return type("Doc", (), {"page_content": content, "metadata": {}})()


def test_extract_quotes_from_answer() -> None:
    """Извлекаются только тексты внутри « и »."""
    text = "Он сказал «привет» и «пока»."
    assert extract_quotes_from_answer(text) == ["привет", "пока"]


def test_extract_quotes_empty() -> None:
    """Нет ёлочек — пустой список."""
    assert extract_quotes_from_answer("Нет кавычек.") == []
    assert extract_quotes_from_answer("") == []


def test_normalize_for_quote_compare() -> None:
    """lower, collapse whitespace, ё→е (кириллическая)."""
    assert normalize_for_quote_compare("  Привет  мир  ") == "привет мир"
    assert normalize_for_quote_compare("ёлка") == "елка"


try:
    from rapidfuzz import fuzz as _rf

    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False


@pytest.mark.skipif(not HAS_RAPIDFUZZ, reason="rapidfuzz not installed")
def test_validate_quotes_ok() -> None:
    """Цитата совпадает с чанком (fuzzy) — ok."""
    doc = _doc("Полная точная цитата из источника.")
    check, violations = validate_quotes(
        ["Полная точная цитата из источника."],
        [doc],
        threshold=0.95,
    )
    assert check == "ok"
    assert violations == []


@pytest.mark.skipif(not HAS_RAPIDFUZZ, reason="rapidfuzz not installed")
def test_validate_quotes_not_found() -> None:
    """Цитата не похожа ни на один чанк — quote_not_found."""
    doc = _doc("Совсем другой текст в чанке.")
    check, violations = validate_quotes(
        ["Выдуманная цитата которой нет."],
        [doc],
        threshold=0.95,
    )
    assert check == "quote_not_found"
    assert len(violations) == 1


def test_validate_answer_citations_only() -> None:
    """Валидация только ссылок: invalid_refs → not passed."""
    config = type(
        "C",
        (),
        {
            "rag_validate_citations": True,
            "rag_validate_quotes": False,
            "rag_quote_similarity_threshold": 0.95,
        },
    )()
    doc = _doc("a")
    res = validate_answer("См. [5].", [doc], config)
    assert isinstance(res, ValidationResult)
    assert res.final_answer == "См. [5]."
    assert res.validation_passed is False
    assert res.validation_report.citation_check == "invalid_refs"
    assert res.refine_used is False


def test_validate_answer_no_refs_citations_only() -> None:
    """Валидация только ссылок: no_refs → not passed."""
    config = type(
        "C",
        (),
        {
            "rag_validate_citations": True,
            "rag_validate_quotes": False,
            "rag_quote_similarity_threshold": 0.95,
        },
    )()
    doc = _doc("a")
    res = validate_answer("Просто текст.", [doc], config)
    assert isinstance(res, ValidationResult)
    assert res.final_answer == "Просто текст."
    assert res.validation_passed is False
    assert res.validation_report.citation_check == "no_refs"
    assert res.refine_used is False


@pytest.mark.skipif(not HAS_RAPIDFUZZ, reason="rapidfuzz not installed")
def test_validate_answer_quotes_ignore_b_summaries() -> None:
    """Резюме (B_summaries) не должно подтверждать дословные цитаты."""

    class Config:
        rag_validate_citations = False
        rag_validate_quotes = True
        rag_quote_similarity_threshold = 0.95

    primary = type(
        "Doc",
        (),
        {"page_content": "Первичный текст без нужной цитаты.", "metadata": {"context_tier": "A"}},
    )()
    summary = type(
        "Doc",
        (),
        {
            "page_content": "Резюме: здесь есть цитата слово в слово.",
            "metadata": {"context_tier": "B", "context_tier_detail": "B_summaries"},
        },
    )()
    res = validate_answer("Он процитировал «цитата слово в слово» [1].", [primary, summary], Config())
    assert res.validation_report.quote_check == "quote_not_found"


def test_build_validation_warning() -> None:
    """Плашка и список проблемных мест из отчёта."""
    report = ValidationReport(
        citation_check="invalid_refs",
        invalid_ref_numbers=[5, 7],
        quote_check="quote_not_found",
        quote_violations=["фальшивая цитата"],
    )
    out = build_validation_warning(report)
    assert "message" in out
    assert "problematic_places" in out
    assert "Ссылка [5]" in out["problematic_places"][0]
    assert "Ссылка [7]" in out["problematic_places"][1]
    assert "Цитата" in out["problematic_places"][2]


def test_assemble_premise() -> None:
    """Сборка premise из чанков по номерам."""
    doc1 = _doc("первый")
    doc2 = _doc("второй")
    assert assemble_premise([1], [doc1, doc2]) == "первый"
    assert assemble_premise([1, 2], [doc1, doc2]) == "первый второй"
    assert assemble_premise([2, 1], [doc1, doc2]) == "второй первый"


def test_validate_answer_consistency_fail_with_mock_extractor_and_nli() -> None:
    """При rag_validate_consistency и моках экстрактора/NLI: один claim not_entailment → consistency_check fail."""
    from kirana.rag.schemas import NLIClaim

    doc = _doc("В документе сказано про X.")
    config = MagicMock()
    config.rag_validate_citations = False
    config.rag_validate_quotes = False
    config.rag_quote_similarity_threshold = 0.95
    config.rag_validate_consistency = True
    config.rag_nli_model_name = "dummy"
    config.rag_nli_entailment_threshold = 0.6

    with patch("kirana.rag.postprocess.extract_verifiable_claims_via_llm") as mock_extract:
        mock_extract.return_value = [
            NLIClaim(statement="Утверждение не из контекста.", source_refs=[1])
        ]
        with patch("kirana.rag.postprocess.load_nli_model") as mock_load:
            mock_nli = MagicMock()
            mock_load.return_value = mock_nli
            with patch("kirana.rag.postprocess.nli_check") as mock_nli_check:
                mock_nli_check.return_value = ("not_entailment", 0.3)
                res = validate_answer("Текст [1].", [doc], config)
    assert res.validation_report.consistency_check == "fail"
    assert len(res.validation_report.nli_violations) == 1
    assert res.validation_report.nli_violations[0]["fragment"] == "Утверждение не из контекста."
    assert res.validation_passed is False
    out = build_validation_warning(res.validation_report)
    assert any("Утверждение" in p for p in out["problematic_places"])


def test_build_refine_prompt_includes_consistency_error() -> None:
    """При consistency_check == fail в refine-промпте есть формулировка про противоречие контексту."""
    report = ValidationReport(
        citation_check="ok",
        quote_check="ok",
        consistency_check="fail",
        nli_violations=[{"fragment": "Неверное утверждение.", "source_refs": [1]}],
    )
    prompt = build_refine_prompt(
        question="Вопрос?",
        context="Фрагмент 1:\nТекст.",
        current_answer="Ответ [1] с ошибкой.",
        validation_report=report,
        n_fragments=1,
    )
    assert "противоречащее контексту" in prompt or "противоречит" in prompt
    assert "Исправь ответ" in prompt


def test_validate_answer_passed_with_valid_citations_and_no_quotes() -> None:
    """Валидация: корректные ссылки [1],[2], цитаты не проверяем — passed."""
    doc1 = _doc("а")
    doc2 = _doc("б")
    config = MagicMock()
    config.rag_validate_citations = True
    config.rag_validate_quotes = False
    config.rag_quote_similarity_threshold = 0.95
    config.rag_validate_consistency = False
    res = validate_answer("Текст [1] и [2].", [doc1, doc2], config)
    assert res.validation_passed is True
    assert res.validation_report.citation_check == "ok"


@pytest.mark.slow
@pytest.mark.integration
def test_validate_answer_consistency_with_real_extractor_and_nli() -> None:
    """
    Интеграционный тест: реальный вызов экстрактора (LLM) и NLI-модели.
    Пропускается, если нет LLM в settings (openai_base_url / ollama_base_url) или transformers/torch.
    Запуск вручную: pytest -m slow src/kirana/tests/rag/test_postprocess.py -v
    """
    from kirana.config import settings

    provider = (settings.llm_provider or "").strip().lower()
    if provider == "ollama":
        base_url = (settings.ollama_base_url or "").strip() or None
    else:
        base_url = (settings.openai_base_url or "").strip() or None
    if not base_url:
        pytest.skip("В settings не задан base URL для LLM (openai_base_url / ollama_base_url)")

    pytest.importorskip("transformers")
    pytest.importorskip("torch")

    from kirana.rag.postprocess import make_postprocess_config

    llm_model = (
        settings.ollama_model if provider == "ollama" else settings.llm_model_name
    )

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        pytest.skip("langchain_openai недоступен")

    url = base_url.rstrip("/")
    if "1234" in url and not url.endswith("/v1"):
        url = url + "/v1"

    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if (parsed.scheme or "http") == "https" else 80)
    try:
        socket.create_connection((host, port), timeout=2).close()
    except OSError:
        pytest.skip(f"LLM endpoint недоступен ({host}:{port})")

    api_key = settings.openai_api_key or settings.openai_api_key_placeholder_for_local
    llm = ChatOpenAI(
        model=llm_model,
        base_url=url or None,
        api_key=api_key,
        temperature=0,
    )
    config = make_postprocess_config(settings, llm)
    config.rag_validate_citations = True
    config.rag_validate_quotes = False
    config.rag_validate_consistency = True
    config.rag_nli_model_name = getattr(
        settings, "rag_nli_model_name", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    )
    config.rag_nli_entailment_threshold = getattr(settings, "rag_nli_entailment_threshold", 0.6)
    config.rag_nli_device = "cpu"

    chunk_text = "Сервер приложения поднимается за 3 минуты. Документация рекомендует не менее 2 ГБ RAM."
    source_docs = [_doc(chunk_text)]
    answer = "По документации [1] сервер поднимается за 3 минуты."

    res = validate_answer(answer, source_docs, config)

    assert res.validation_report.citation_check == "ok"
    assert res.validation_report.consistency_check in ("ok", "fail", "skipped")
    if res.validation_report.consistency_check == "fail":
        assert isinstance(res.validation_report.nli_violations, list)
