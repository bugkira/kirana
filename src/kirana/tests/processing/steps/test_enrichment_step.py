# tests/processing/steps/test_enrichment_step.py

import logging
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseLanguageModel as LLM
from langchain_core.messages import AIMessage

from kirana.processing.common.models import TextFragment
from kirana.processing.exceptions import EnrichmentError
from kirana.processing.steps.enrichment_step import generate_chunk_summaries

logger = logging.getLogger(__name__)


# --- Фикстуры ---


@pytest.fixture()
def sample_fragments() -> list[TextFragment]:
    """Создает тестовые фрагменты для генерации резюме."""
    return [
        TextFragment(
            parent_unit_db_id=str(uuid4()),
            processed_doc_id=uuid4(),
            text="Это первый чанк текста. Он содержит информацию о главном герое и начале истории.",
            sequence_order_in_unit=0,
        ),
        TextFragment(
            parent_unit_db_id=str(uuid4()),
            processed_doc_id=uuid4(),
            text="Второй чанк описывает развитие сюжета и взаимодействие персонажей.",
            sequence_order_in_unit=1,
        ),
        TextFragment(
            parent_unit_db_id=str(uuid4()),
            processed_doc_id=uuid4(),
            text="",  # Пустой текст
            sequence_order_in_unit=2,
        ),
    ]


@pytest.fixture()
def mock_llm() -> MagicMock:
    """Создает мок LLM для тестов (возвращает AIMessage с content, как ChatOpenAI)."""
    llm = MagicMock(spec=LLM)
    llm.model_name = "test-model"
    llm.model = "test-model"

    async def mock_ainvoke(messages):
        if isinstance(messages, list):
            return AIMessage(content="Краткое резюме текста.")
        return "Краткое резюме текста."

    llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
    return llm


# --- Тесты ---


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_success(
    sample_fragments: list[TextFragment], mock_llm: MagicMock
) -> None:
    """Тест успешной генерации резюме для чанков."""

    await generate_chunk_summaries(fragments=sample_fragments, llm=mock_llm, max_length=100)

    # Проверяем, что резюме были сгенерированы для непустых чанков
    assert sample_fragments[0].summary == "Краткое резюме текста."
    assert sample_fragments[1].summary == "Краткое резюме текста."
    # Пустой чанк не должен иметь резюме
    assert sample_fragments[2].summary is None

    # Проверяем, что LLM был вызван для непустых чанков
    assert mock_llm.ainvoke.call_count == 2


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_empty_list(mock_llm: MagicMock) -> None:
    """Тест генерации резюме для пустого списка."""

    await generate_chunk_summaries(fragments=[], llm=mock_llm, max_length=100)

    # LLM не должен быть вызван
    mock_llm.ainvoke.assert_not_called()


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_no_llm(sample_fragments: list[TextFragment]) -> None:
    """Тест что без LLM резюме не генерируются."""

    await generate_chunk_summaries(fragments=sample_fragments, llm=None, max_length=100)

    # Резюме не должны быть установлены
    assert all(fragment.summary is None for fragment in sample_fragments)


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_llm_error(
    sample_fragments: list[TextFragment],
) -> None:
    """Тест обработки ошибок LLM."""

    # Создаем LLM, который выбрасывает исключение только для некоторых чанков
    # Чтобы хотя бы один успешно обработался
    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            msg = "LLM error"
            raise Exception(msg)
        return "Success summary"

    mock_llm = MagicMock(spec=LLM)
    mock_llm.ainvoke = AsyncMock(side_effect=side_effect)

    # Функция должна обработать ошибку и продолжить
    await generate_chunk_summaries(fragments=sample_fragments, llm=mock_llm, max_length=100)

    # Резюме не должны быть установлены для первого из-за ошибки
    # Но функция не должна упасть, если хотя бы один успешен
    assert sample_fragments[1].summary == "Success summary"


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_all_fail() -> None:
    """Тест что если все резюме не удалось сгенерировать, выбрасывается EnrichmentError."""

    fragments = [
        TextFragment(
            parent_unit_db_id=str(uuid4()),
            processed_doc_id=uuid4(),
            text="Test text",
            sequence_order_in_unit=0,
        )
    ]

    # Создаем LLM, который всегда выбрасывает исключение
    mock_llm = MagicMock(spec=LLM)
    mock_llm.ainvoke = AsyncMock(side_effect=Exception("LLM error"))

    # Функция должна выбросить EnrichmentError, если все резюме не удалось сгенерировать
    with pytest.raises(EnrichmentError):
        await generate_chunk_summaries(fragments=fragments, llm=mock_llm, max_length=100)


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_sync_llm(
    sample_fragments: list[TextFragment],
) -> None:
    """Тест работы с синхронным LLM (без ainvoke)."""

    # Создаем LLM только с синхронным invoke
    # Используем простой MagicMock без spec, чтобы можно было контролировать атрибуты
    mock_llm = MagicMock()
    # Удаляем async методы если они есть (MagicMock создает их автоматически)
    if hasattr(mock_llm, "ainvoke"):
        del mock_llm.ainvoke
    if hasattr(mock_llm, "apredict"):
        del mock_llm.apredict
    # Устанавливаем invoke с возвратом объекта с content
    mock_response = MagicMock()
    mock_response.content = "Sync summary"
    mock_llm.invoke = MagicMock(return_value=mock_response)

    await generate_chunk_summaries(fragments=sample_fragments, llm=mock_llm, max_length=100)

    # Проверяем, что использовался синхронный invoke
    assert mock_llm.invoke.call_count == 2
    assert sample_fragments[0].summary == "Sync summary"


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_with_content_attribute(
    sample_fragments: list[TextFragment],
) -> None:
    """Тест обработки ответа LLM с атрибутом content."""

    # Создаем объект с атрибутом content
    class MockResponse:
        def __init__(self):
            self.content = "Summary from content attribute"

        def __str__(self):
            return str(self.content)

    mock_llm = MagicMock(spec=LLM)
    mock_llm.ainvoke = AsyncMock(return_value=MockResponse())

    await generate_chunk_summaries(fragments=sample_fragments[:1], llm=mock_llm, max_length=100)

    # Проверяем, что резюме извлечено из content
    assert sample_fragments[0].summary == "Summary from content attribute"


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_max_length(
    sample_fragments: list[TextFragment], mock_llm: MagicMock
) -> None:
    """Тест что max_length передается в промпт."""

    await generate_chunk_summaries(fragments=sample_fragments[:1], llm=mock_llm, max_length=50)

    # Проверяем, что max_length был передан в промпт
    call_args = mock_llm.ainvoke.call_args[0][0]
    # call_args может быть HumanMessage объектом или строкой
    call_content = call_args.content if hasattr(call_args, "content") else str(call_args)
    assert "50" in call_content or "до 50" in call_content


@pytest.mark.asyncio()
async def test_generate_chunk_summaries_includes_canonical_names(
    mock_llm: MagicMock,
) -> None:
    """Тест что канонические имена сущностей попадают в промпт суммаризации."""
    fragment = TextFragment(
        parent_unit_db_id=str(uuid4()),
        processed_doc_id=uuid4(),
        text="Дрейк встретил графиню у замка.",
        sequence_order_in_unit=0,
        entities=[
            {
                "entity_text": "Дрейка",
                "entity_type": "персонаж",
                "canonical_name": "Дрейк",
            },
        ],
    )

    await generate_chunk_summaries(
        fragments=[fragment],
        llm=mock_llm,
        max_length=100,
        use_entity_canonical_names=True,
    )

    call_args = mock_llm.ainvoke.call_args[0][0]
    call_content = call_args.content if hasattr(call_args, "content") else str(call_args)
    assert "Известные сущности фрагмента" in call_content
    assert "Дрейк" in call_content
    assert fragment.summary == "Краткое резюме текста."
