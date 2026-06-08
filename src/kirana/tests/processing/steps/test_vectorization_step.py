# tests/processing/steps/test_vectorization_step.py

from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch
from uuid import uuid4

import pytest

from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
    TextFragment,
)
from kirana.processing.exceptions import VectorizationError
from kirana.processing.steps.vectorization_step import (
    vectorize_data,
)
from kirana.processing.vectorizers.base import BaseVectorizer, VectorizableItem

# --- Фикстуры ---


@pytest.fixture()
def base_doc_context_vec() -> ProcessedDocContext:
    return ProcessedDocContext(
        source_id=uuid4(), processed_doc_id=uuid4(), filepath="test.doc", language="ru"
    )


@pytest.fixture()
def sample_fragments() -> list[TextFragment]:
    return [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Текст чанка 1",
            sequence_order_in_unit=0,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Это текст второго чанка",
            sequence_order_in_unit=1,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="  ",
            sequence_order_in_unit=2,
        ),  # Пустой текст
    ]


@pytest.fixture()
def sample_units() -> list[StructuredUnitInternal]:
    return [
        StructuredUnitInternal(
            unit_type="s",
            sequence_order=0,
            title="SU1",
            text_content="Текст юнита один",
            level=0,
            internal_id=uuid4(),
            parsing_method="test",
        ),
        StructuredUnitInternal(
            unit_type="s",
            sequence_order=1,
            title="SU2",
            text_content="Текст юнита два для теста",
            level=0,
            internal_id=uuid4(),
            parsing_method="test",
        ),
    ]


@pytest.fixture()
def mock_vectorizer() -> MagicMock:
    """Мокает BaseVectorizer и его методы."""
    vectorizer_instance_mock = MagicMock(spec=BaseVectorizer)
    # Настраиваем property mocks
    type(vectorizer_instance_mock).model_name = PropertyMock(return_value="mock_vector_model/v1")
    type(vectorizer_instance_mock).vector_size = PropertyMock(return_value=128)  # Пример

    # Мок для метода vectorize
    async def fake_vectorize(
        *, items_to_vectorize: list[tuple[VectorizableItem, str]], **kwargs
    ) -> dict[VectorizableItem, list[float]]:
        results = {}
        for item_id, _text_content in items_to_vectorize:
            # Генерируем фейковый вектор, длина которого соответствует vector_size
            results[item_id] = [0.1] * vectorizer_instance_mock.vector_size
        return results

    vectorizer_instance_mock.vectorize = AsyncMock(side_effect=fake_vectorize)
    return vectorizer_instance_mock


# --- Тесты ---


@pytest.mark.asyncio()
@patch("kirana.processing.steps.vectorization_step.get_vectorizer_instance")
async def test_vectorize_data_only_chunks_success(
    mock_get_vectorizer: MagicMock,
    mock_vectorizer: MagicMock,
    base_doc_context_vec: ProcessedDocContext,
    sample_fragments: list[TextFragment],
) -> None:
    """Тест: успешная векторизация только чанков."""
    mock_get_vectorizer.return_value = mock_vectorizer

    await vectorize_data(
        context=base_doc_context_vec,
        fragments=sample_fragments,
        process_only_chunks=True,
    )

    mock_get_vectorizer.assert_called_once()
    mock_vectorizer.vectorize.assert_called_once()

    # Проверяем, что vectorize был вызван с правильным количеством непустых текстов
    # (sample_fragments имеет 2 непустых текста)
    call_args_list = mock_vectorizer.vectorize.call_args_list
    assert len(call_args_list) == 1
    passed_items_to_vectorize = call_args_list[0].kwargs.get("items_to_vectorize", [])
    assert len(passed_items_to_vectorize) == 2

    # Проверяем, что векторы записаны в непустые фрагменты
    vectorized_frags = 0
    for frag in sample_fragments:
        if frag.text and frag.text.strip():
            assert frag.vector is not None
            assert len(frag.vector) == mock_vectorizer.vector_size
            assert frag.vector_model_name == mock_vectorizer.model_name
            vectorized_frags += 1
        else:
            assert frag.vector is None  # Пустые фрагменты не должны иметь вектор
    assert vectorized_frags == 2


@pytest.mark.asyncio()
@patch("kirana.processing.steps.vectorization_step.get_vectorizer_instance")
async def test_vectorize_data_no_fragments_or_units(
    mock_get_vectorizer: MagicMock,
    base_doc_context_vec: ProcessedDocContext,
) -> None:
    """Тест: если нет данных для векторизации, vectorize не вызывается."""
    await vectorize_data(
        context=base_doc_context_vec,
        fragments=None,
        units_to_vectorize=None,
        process_only_chunks=True,
    )
    mock_get_vectorizer.assert_not_called()  # Векторизатор не должен даже инициализироваться

    await vectorize_data(
        context=base_doc_context_vec,
        fragments=[],
        units_to_vectorize=[],
        process_only_chunks=False,
    )
    mock_get_vectorizer.assert_not_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.vectorization_step.get_vectorizer_instance")
async def test_vectorize_data_vectorizer_fails(
    mock_get_vectorizer: MagicMock,
    mock_vectorizer: MagicMock,
    base_doc_context_vec: ProcessedDocContext,
    sample_fragments: list[TextFragment],
) -> None:
    """Тест: ошибка ProcessingError, если векторизатор падает."""
    mock_get_vectorizer.return_value = mock_vectorizer
    mock_vectorizer.vectorize.side_effect = VectorizationError("Mocked vectorization failure")

    with pytest.raises(VectorizationError, match="Mocked vectorization failure"):
        await vectorize_data(
            context=base_doc_context_vec,
            fragments=sample_fragments,
            process_only_chunks=True,
        )


@pytest.mark.asyncio()
@patch("kirana.processing.steps.vectorization_step.get_vectorizer_instance")
async def test_vectorize_data_incomplete_vectorizer_response_raises(
    mock_get_vectorizer: MagicMock,
    mock_vectorizer: MagicMock,
    base_doc_context_vec: ProcessedDocContext,
    sample_fragments: list[TextFragment],
) -> None:
    """Неполный dict от векторизатора — VectorizationError (согласованность)."""
    mock_get_vectorizer.return_value = mock_vectorizer

    async def incomplete_vectorize(
        *, items_to_vectorize: list[tuple[VectorizableItem, str]], **kwargs
    ) -> dict[VectorizableItem, list[float]]:
        # Два непустых чанка в sample_fragments, возвращаем один ключ
        only_id = items_to_vectorize[0][0]
        return {only_id: [0.1] * mock_vectorizer.vector_size}

    mock_vectorizer.vectorize = AsyncMock(side_effect=incomplete_vectorize)

    with pytest.raises(VectorizationError, match="не совпадающий"):
        await vectorize_data(
            context=base_doc_context_vec,
            fragments=sample_fragments,
            process_only_chunks=True,
        )


@pytest.mark.asyncio()
@patch("kirana.processing.steps.vectorization_step.get_vectorizer_instance")
async def test_vectorize_data_chunks_and_units(
    mock_get_vectorizer: MagicMock,
    mock_vectorizer: MagicMock,
    base_doc_context_vec: ProcessedDocContext,
    sample_fragments: list[TextFragment],
    sample_units: list[StructuredUnitInternal],
) -> None:
    """Тест: векторизация чанков и юнитов, когда process_only_chunks=False."""
    mock_get_vectorizer.return_value = mock_vectorizer

    await vectorize_data(
        context=base_doc_context_vec,
        fragments=sample_fragments,
        units_to_vectorize=sample_units,
        process_only_chunks=False,  # <--- ВАЖНО
    )

    mock_get_vectorizer.assert_called_once()
    mock_vectorizer.vectorize.assert_called_once()

    # Ожидаем, что items_to_vectorize содержит тексты из 2х чанков + 2х юнитов = 4 элемента
    call_args_list = mock_vectorizer.vectorize.call_args_list
    passed_items_to_vectorize = call_args_list[0].kwargs.get("items_to_vectorize", [])
    assert len(passed_items_to_vectorize) == 4  # 2 непустых чанка + 2 юнита

    # Проверяем чанки
    vectorized_frags = 0
    for frag in sample_fragments:
        if frag.text and frag.text.strip():
            assert frag.vector is not None
            vectorized_frags += 1
    assert vectorized_frags == 2

    for unit in sample_units:
        assert unit.vector is not None
        assert unit.vector_model_name == mock_vectorizer.model_name


# TODO: Тест для get_vectorizer_instance - инициализация, ошибка загрузки модели
