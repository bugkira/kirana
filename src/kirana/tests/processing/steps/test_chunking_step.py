# tests/processing/steps/test_chunking_step.py

from unittest.mock import patch  # Используем MagicMock для обычного класса
from uuid import uuid4

import pytest
import tiktoken  # Для создания экземпляра токенизатора

from kirana.processing.chunkers.base import BaseChunker
from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import ProcessingError

# Импортируем тестируемую функцию и ее зависимости
from kirana.processing.steps.chunking_step import chunk_document_units

# --- Фикстуры ---


@pytest.fixture(scope="session")
def test_tokenizer() -> tiktoken.Encoding:
    """Предоставляет тестовый экземпляр токенизатора."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as e:
        pytest.skip(f"Не удалось загрузить tiktoken 'cl100k_base' для тестов chunking_step: {e}")


@pytest.fixture()
def base_doc_context(test_tokenizer: tiktoken.Encoding) -> ProcessedDocContext:
    """Базовый контекст для тестов чанкинга."""
    return ProcessedDocContext(
        source_id=str(uuid4()),
        processed_doc_id=str(uuid4()),  # processed_doc_id должен быть здесь
        filepath="/path/to/some.file",
        detected_format="fb2",
        language="ru",
        # tokenizer_instance=test_tokenizer # Передаем через параметры функции chunk_document_units
    )


@pytest.fixture()
def sample_units_flat() -> list[StructuredUnitInternal]:
    """Плоский список юнитов, все являются листовыми."""
    return [
        StructuredUnitInternal(
            internal_id=str(uuid4()),
            unit_type="section",
            sequence_order=0,
            title="Unit 1",
            text_content="Text for unit 1.",
            level=1,
            parsing_method="test",
            db_id=uuid4(),  # Добавляем db_id для прохождения проверки
        ),
        StructuredUnitInternal(
            internal_id=str(uuid4()),
            unit_type="section",
            sequence_order=1,
            title="Unit 2",
            text_content="Text for unit 2. More text.",
            level=1,
            parsing_method="test",
            db_id=uuid4(),  # Добавляем db_id для прохождения проверки
        ),
        StructuredUnitInternal(
            internal_id=str(uuid4()),
            unit_type="section",
            sequence_order=2,
            title="Unit 3",
            text_content="",
            level=1,
            parsing_method="test",
        ),  # Пустой текст
    ]


@pytest.fixture()
def sample_units_hierarchical() -> list[StructuredUnitInternal]:
    """Иерархический список юнитов."""
    parent1_id = str(uuid4())
    parent2_id = str(uuid4())
    child1_1_id = str(uuid4())
    child1_2_id = str(uuid4())
    grandchild1_1_1_id = str(uuid4())

    return [
        # Уровень 1
        StructuredUnitInternal(
            internal_id=parent1_id,
            unit_type="part",
            sequence_order=0,
            title="Part 1",
            text_content="Part 1 full text. Child 1.1 text. Grandchild 1.1.1 text. Child 1.2 text.",
            level=0,
            parsing_method="test",
            parent_internal_id=None,
        ),
        StructuredUnitInternal(
            internal_id=parent2_id,
            unit_type="part",
            sequence_order=1,
            title="Part 2",
            text_content="Part 2 text only (leaf).",
            level=0,
            parsing_method="test",
            parent_internal_id=None,
            db_id=uuid4(),  # Добавляем db_id для прохождения проверки
        ),
        # Уровень 2 (дети Part 1)
        StructuredUnitInternal(
            internal_id=child1_1_id,
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1.1",
            text_content="Child 1.1 text. Grandchild 1.1.1 text.",
            level=1,
            parsing_method="test",
            parent_internal_id=parent1_id,
        ),
        StructuredUnitInternal(
            internal_id=child1_2_id,
            unit_type="chapter",
            sequence_order=1,
            title="Chapter 1.2",
            text_content="Child 1.2 text only (leaf).",
            level=1,
            parsing_method="test",
            parent_internal_id=parent1_id,
            db_id=uuid4(),  # Добавляем db_id для прохождения проверки
        ),
        # Уровень 3 (ребенок Chapter 1.1)
        StructuredUnitInternal(
            internal_id=grandchild1_1_1_id,
            unit_type="section",
            sequence_order=0,
            title="Section 1.1.1",
            text_content="Grandchild 1.1.1 text only (leaf).",
            level=2,
            parsing_method="test",
            parent_internal_id=child1_1_id,
            db_id=uuid4(),  # Добавляем db_id для прохождения проверки
        ),
    ]


# --- Мок Чанкера ---
class MockChunker(BaseChunker):
    def __init__(self, chunks_to_return: list[str] | None = None):
        self.chunks_to_return = (
            chunks_to_return if chunks_to_return is not None else ["mocked_chunk1", "mocked_chunk2"]
        )
        self.call_count = 0
        self.last_called_with_unit: StructuredUnitInternal | None = None

    def chunk(self, *, unit: StructuredUnitInternal, language: str | None = None) -> list[str]:
        self.call_count += 1
        self.last_called_with_unit = unit
        # Имитируем, что некоторые юниты не чанкаются (например, пустые)
        if not unit.text_content or not unit.text_content.strip():
            return []
        return self.chunks_to_return


# --- Тесты ---


@pytest.mark.asyncio()
async def test_chunk_flat_units(
    base_doc_context: ProcessedDocContext,
    sample_units_flat: list[StructuredUnitInternal],
    test_tokenizer: tiktoken.Encoding,
) -> None:
    """Тест: все юниты в плоском списке обрабатываются чанкером."""
    mock_chunk_texts = ["chunk_a", "chunk_b"]
    mock_chunker_instance = MockChunker(chunks_to_return=mock_chunk_texts)

    with patch(
        "kirana.processing.steps.chunking_step.get_chunker_instance",
        return_value=mock_chunker_instance,
    ) as mock_get_chunker:
        fragments = await chunk_document_units(
            context=base_doc_context,
            all_units=sample_units_flat,
            tokenizer_instance=test_tokenizer,  # Передаем реальный токенизатор
        )

    mock_get_chunker.assert_called_once()
    # Ожидаем, что чанкер вызовется для 2х непустых юнитов
    assert mock_chunker_instance.call_count == 2
    # Проверяем, что были созданы фрагменты (2 юнита * 2 чанка на юнит = 4)
    assert len(fragments) == 4

    idx = 0
    for unit in sample_units_flat:
        if not unit.text_content or not unit.text_content.strip():
            continue
        for i, chunk_text in enumerate(mock_chunk_texts):
            frag = fragments[idx]
            assert frag.text == chunk_text
            assert str(frag.parent_unit_db_id) == str(unit.db_id)
            assert frag.processed_doc_id == base_doc_context.processed_doc_id
            assert frag.sequence_order_in_unit == i
            # chunking_method устанавливается из имени класса чанкера
            assert frag.chunking_method is not None
            assert (
                "mock" in frag.chunking_method.lower() or "chunker" in frag.chunking_method.lower()
            )
            idx += 1


@pytest.mark.asyncio()
async def test_chunk_hierarchical_units_only_leaves(
    base_doc_context: ProcessedDocContext,
    sample_units_hierarchical: list[StructuredUnitInternal],
    test_tokenizer: tiktoken.Encoding,
) -> None:
    """Тест: только листовые узлы передаются в чанкер."""
    mock_chunker_instance = MockChunker(chunks_to_return=["one_chunk"])
    {
        next(u.internal_id for u in sample_units_hierarchical if u.title == "Part 2"),
        next(u.internal_id for u in sample_units_hierarchical if u.title == "Chapter 1.2"),
        next(u.internal_id for u in sample_units_hierarchical if u.title == "Section 1.1.1"),
    }

    with patch(
        "kirana.processing.steps.chunking_step.get_chunker_instance",
        return_value=mock_chunker_instance,
    ):
        fragments = await chunk_document_units(
            context=base_doc_context,
            all_units=sample_units_hierarchical,
            tokenizer_instance=test_tokenizer,
        )

    # Чанкер должен быть вызван только для 3х листовых узлов
    assert mock_chunker_instance.call_count == 3
    assert len(fragments) == 3  # По одному чанку на каждый листовой узел

    processed_leaf_ids_in_fragments = {str(frag.parent_unit_db_id) for frag in fragments}
    expected_leaf_db_ids = {
        str(u.db_id)
        for u in sample_units_hierarchical
        if u.title in ["Part 2", "Chapter 1.2", "Section 1.1.1"]
    }
    assert processed_leaf_ids_in_fragments == expected_leaf_db_ids


@pytest.mark.asyncio()
async def test_chunk_no_units(
    base_doc_context: ProcessedDocContext, test_tokenizer: tiktoken.Encoding
) -> None:
    """Тест: если список юнитов пуст, возвращается пустой список фрагментов."""
    fragments = await chunk_document_units(
        context=base_doc_context, all_units=[], tokenizer_instance=test_tokenizer
    )
    assert fragments == []


@pytest.mark.asyncio()
async def test_chunk_units_all_empty_text(
    base_doc_context: ProcessedDocContext, test_tokenizer: tiktoken.Encoding
) -> None:
    """Тест: если все юниты имеют пустой текст, фрагментов нет."""
    empty_units = [
        StructuredUnitInternal(
            internal_id=str(uuid4()),
            unit_type="section",
            sequence_order=0,
            title="Empty 1",
            text_content=" ",
            level=0,
            parsing_method="t",
        ),
        StructuredUnitInternal(
            internal_id=str(uuid4()),
            unit_type="section",
            sequence_order=1,
            title="Empty 2",
            text_content="",
            level=0,
            parsing_method="t",
        ),  # type: ignore
    ]
    mock_chunker_instance = MockChunker()
    with patch(
        "kirana.processing.steps.chunking_step.get_chunker_instance",
        return_value=mock_chunker_instance,
    ):
        fragments = await chunk_document_units(
            context=base_doc_context,
            all_units=empty_units,
            tokenizer_instance=test_tokenizer,
        )
    assert fragments == []
    assert mock_chunker_instance.call_count == 0  # Чанкер не должен вызываться


@pytest.mark.asyncio()
async def test_chunk_no_processed_doc_id_in_context(test_tokenizer: tiktoken.Encoding) -> None:
    """Тест: ошибка, если в контексте нет processed_doc_id."""
    context = ProcessedDocContext(
        source_id=str(uuid4()), filepath="test.txt", processed_doc_id=None
    )  # Нет processed_doc_id
    with pytest.raises(ProcessingError, match="processed_doc_id отсутствует в контексте"):
        await chunk_document_units(context=context, all_units=[], tokenizer_instance=test_tokenizer)


@pytest.mark.asyncio()
async def test_chunk_no_tokenizer_provided(
    base_doc_context: ProcessedDocContext,
    sample_units_flat: list[StructuredUnitInternal],
) -> None:
    """Тест: token_overlap стратегия использует дефолтный токенизатор если не указан."""
    # Для token_overlap стратегии используется дефолтный токенизатор "cl100k_base" если не указан
    # Тест проверяет, что функция работает без явного указания токенизатора
    fragments = await chunk_document_units(
        context=base_doc_context,
        all_units=sample_units_flat,
        chunker_strategy_name="token_overlap",  # Используем стратегию, требующую токенизатор
        tokenizer_instance=None,  # type: ignore
        tokenizer_name_or_path=None,  # Не передаем имя токенизатора - должен использоваться дефолт
    )
    # Функция должна работать, используя дефолтный токенизатор
    assert isinstance(fragments, list)


# TODO: Тесты на различные конфигурации get_chunker_instance (разные стратегии, параметры)
# TODO: Тест на случай, когда определение листовых узлов дает fallback на все юниты
