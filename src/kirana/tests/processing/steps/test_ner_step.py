# tests/processing/steps/test_ner_step.py

import logging
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from kirana.processing.common.models import TextFragment
from kirana.processing.exceptions import EnrichmentError
from kirana.processing.steps.ner_step import (
    _convert_entities_to_schema,
    _determine_device,
    _load_ner_model,
    _resolve_ner_entity_types,
    extract_entities_from_chunks,
)

logger = logging.getLogger(__name__)


# --- Фикстуры ---


@pytest.fixture()
def sample_fragments() -> list[TextFragment]:
    """Создает тестовые фрагменты для извлечения сущностей."""
    return [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Воланд появился в Москве. Это был дьявол.",
            sequence_order_in_unit=0,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Иван Бездомный встретил Берлиоза на Патриарших прудах.",
            sequence_order_in_unit=1,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="",  # Пустой текст
            sequence_order_in_unit=2,
        ),
    ]


@pytest.fixture()
def mock_gliner_model():
    """Создает мок GLiNER модели."""
    model = MagicMock()

    # Мок для batch_predict_entities
    def mock_batch_predict_entities(texts, entity_types, flat_ner, threshold):
        # Возвращаем список списков, как в реальном GLiNER
        results = []
        for text in texts:
            entities = []
            if "Воланд" in text:
                entities.append(
                    {
                        "text": "Воланд",
                        "label": "персонаж",
                        "score": 0.95,
                        "start": 0,
                        "end": 6,
                    }
                )
            if "дьявол" in text:
                entities.append(
                    {
                        "text": "дьявол",
                        "label": "сверхъестественное существо",
                        "score": 0.88,
                        "start": 30,
                        "end": 36,
                    }
                )
            if "Иван Бездомный" in text:
                entities.append(
                    {
                        "text": "Иван Бездомный",
                        "label": "персонаж",
                        "score": 0.92,
                        "start": 0,
                        "end": 15,
                    }
                )
            if "Берлиоза" in text:
                entities.append(
                    {
                        "text": "Берлиоза",
                        "label": "персонаж",
                        "score": 0.90,
                        "start": 25,
                        "end": 33,
                    }
                )
            results.append(entities)
        return results

    model.batch_predict_entities = MagicMock(side_effect=mock_batch_predict_entities)
    model.to = MagicMock(return_value=model)  # Для model.to(device)
    return model


@pytest.fixture()
def mock_settings():
    """Мок настроек для NER."""
    with patch("kirana.processing.steps.ner_step.settings") as mock_settings:
        mock_settings.ner_model_name = "urchade/gliner_large-v2.1"
        mock_settings.ner_batch_size = 12
        mock_settings.ner_threshold = 0.3
        mock_settings.ner_entity_types = []
        mock_settings.ner_use_db_categories = False
        mock_settings.ner_fixed_entity_types = [
            "персонаж",
            "локация",
            "организация",
            "произведение",
            "событие",
        ]
        mock_settings.ner_device = None
        yield mock_settings


# --- Тесты для вспомогательных функций ---


def test_determine_device_cuda() -> None:
    """Тест определения устройства CUDA."""
    with patch("torch.cuda.is_available", return_value=True):
        device = _determine_device()
        assert device == "cuda"


def test_determine_device_cpu() -> None:
    """Тест определения устройства CPU."""
    with patch("torch.cuda.is_available", return_value=False):
        device = _determine_device()
        assert device == "cpu"


def test_determine_device_from_settings() -> None:
    """Тест использования устройства из настроек."""
    with patch("kirana.processing.steps.ner_step.settings") as mock_settings:
        mock_settings.ner_device = "mps"
        device = _determine_device()
        assert device == "mps"


def test_convert_entities_to_schema() -> None:
    """Тест преобразования сущностей GLiNER в схему."""
    gliner_entities = [
        {
            "text": "Воланд",
            "label": "персонаж",
            "score": 0.95,
            "start": 10,
            "end": 16,
        },
        {
            "text": "дьявол",
            "label": "сверхъестественное существо",
            "score": 0.88,
            "start": 30,
            "end": 36,
        },
    ]

    model_name = "urchade/gliner_large-v2.1"
    result = _convert_entities_to_schema(gliner_entities, model_name)

    assert len(result) == 2
    assert result[0]["entity_text"] == "Воланд"
    assert result[0]["entity_type"] == "персонаж"
    assert result[0]["start_offset_in_chunk"] == 10
    assert result[0]["end_offset_in_chunk"] == 16
    assert result[0]["confidence_score"] == 0.95
    assert result[0]["ner_model_used"] == model_name

    assert result[1]["entity_text"] == "дьявол"
    assert result[1]["entity_type"] == "сверхъестественное существо"
    assert result[1]["confidence_score"] == 0.88


def test_convert_entities_to_schema_missing_fields() -> None:
    """Тест преобразования с отсутствующими полями."""
    gliner_entities = [
        {
            "text": "Воланд",
            "label": "персонаж",
            # Отсутствуют score, start, end
        },
    ]

    result = _convert_entities_to_schema(gliner_entities, "test_model")

    assert len(result) == 1
    assert result[0]["entity_text"] == "Воланд"
    assert result[0]["entity_type"] == "персонаж"
    assert result[0]["start_offset_in_chunk"] is None
    assert result[0]["end_offset_in_chunk"] is None
    assert result[0]["confidence_score"] is None


@pytest.mark.asyncio()
async def test_resolve_ner_entity_types_fixed_list_ignores_db_repo() -> None:
    """При ner_use_db_categories=False репозиторий категорий не вызывается."""
    repo = AsyncMock()
    repo.get_category_names = AsyncMock(return_value=["из_бд"])

    with patch("kirana.processing.steps.ner_step.settings") as mock_s:
        mock_s.ner_use_db_categories = False
        mock_s.ner_entity_types = []
        mock_s.ner_fixed_entity_types = ["персонаж", "локация"]
        out = await _resolve_ner_entity_types(None, repo)
        assert out == ["персонаж", "локация"]
        repo.get_category_names.assert_not_called()


@pytest.mark.asyncio()
async def test_resolve_ner_entity_types_db_branch_calls_repo() -> None:
    """При ner_use_db_categories=True список берётся из репозитория (если env пуст)."""
    repo = AsyncMock()
    repo.get_category_names = AsyncMock(return_value=["custom_from_db"])

    with patch("kirana.processing.steps.ner_step.settings") as mock_s:
        mock_s.ner_use_db_categories = True
        mock_s.ner_entity_types = []
        mock_s.ner_fixed_entity_types = ["ignored_when_db"]
        out = await _resolve_ner_entity_types(None, repo)
        assert out == ["custom_from_db"]
        repo.get_category_names.assert_called_once_with(active_only=True)


@pytest.mark.asyncio()
async def test_resolve_ner_entity_types_env_override_before_fixed() -> None:
    """Непустой ner_entity_types подменяет фиксированный MVP-список."""
    repo = AsyncMock()

    with patch("kirana.processing.steps.ner_step.settings") as mock_s:
        mock_s.ner_use_db_categories = False
        mock_s.ner_entity_types = ["только_это"]
        mock_s.ner_fixed_entity_types = ["персонаж", "локация"]
        out = await _resolve_ner_entity_types(None, repo)
        assert out == ["только_это"]
        repo.get_category_names.assert_not_called()


@pytest.mark.asyncio()
async def test_resolve_ner_explicit_empty_means_all_types() -> None:
    """Явный [] снимает ограничение типов (GLiNER получит None)."""
    repo = AsyncMock()
    with patch("kirana.processing.steps.ner_step.settings") as mock_s:
        mock_s.ner_use_db_categories = False
        mock_s.ner_entity_types = []
        mock_s.ner_fixed_entity_types = ["персонаж"]
        out = await _resolve_ner_entity_types([], repo)
        assert out == []
        repo.get_category_names.assert_not_called()


@pytest.mark.asyncio()
async def test_resolve_ner_env_override_skips_db_when_db_flag_true() -> None:
    """Непустой ner_entity_types имеет приоритет над веткой БД."""
    repo = AsyncMock()
    repo.get_category_names = AsyncMock()

    with patch("kirana.processing.steps.ner_step.settings") as mock_s:
        mock_s.ner_use_db_categories = True
        mock_s.ner_entity_types = ["из_env"]
        mock_s.ner_fixed_entity_types = ["персонаж"]
        out = await _resolve_ner_entity_types(None, repo)
        assert out == ["из_env"]
        repo.get_category_names.assert_not_called()


@patch("kirana.processing.steps.ner_step.GLiNER")
def test_load_ner_model_success(mock_gliner_class, mock_settings) -> None:
    """Тест успешной загрузки модели GLiNER."""
    mock_model = MagicMock()
    mock_gliner_class.from_pretrained.return_value = mock_model
    mock_model.to.return_value = mock_model

    model = _load_ner_model("test_model", "cpu")

    mock_gliner_class.from_pretrained.assert_called_once_with("test_model")
    mock_model.to.assert_called_once_with("cpu")
    assert model == mock_model


@patch("kirana.processing.steps.ner_step.GLiNER")
def test_load_ner_model_import_error(mock_gliner_class, mock_settings) -> None:
    """Тест обработки ImportError при загрузке весов (ветка как при отсутствии gliner)."""
    mock_gliner_class.from_pretrained.side_effect = ImportError("No module named 'gliner'")

    with pytest.raises(EnrichmentError, match="GLiNER library is not installed"):
        _load_ner_model("test_model", "cpu")


@patch("kirana.processing.steps.ner_step.GLiNER")
def test_load_ner_model_load_error(mock_gliner_class, mock_settings) -> None:
    """Тест обработки ошибки загрузки модели."""
    mock_gliner_class.from_pretrained.side_effect = ValueError("Model not found")

    with pytest.raises(EnrichmentError, match="Failed to load GLiNER model"):
        _load_ner_model("test_model", "cpu")


# --- Тесты для основной функции extract_entities_from_chunks ---


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
@patch("torch.cuda.is_available", return_value=False)
async def test_extract_entities_from_chunks_success(
    mock_cuda_available,
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест успешного извлечения сущностей из чанков."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = mock_gliner_model

    await extract_entities_from_chunks(fragments=sample_fragments)

    # Проверяем, что модель была загружена
    mock_load_model.assert_called_once()

    # Проверяем, что batch_predict_entities был вызван
    assert mock_gliner_model.batch_predict_entities.called

    # Проверяем, что сущности были добавлены в фрагменты
    assert len(sample_fragments[0].entities) == 2  # Воланд и дьявол
    assert len(sample_fragments[1].entities) == 2  # Иван Бездомный и Берлиоза
    assert len(sample_fragments[2].entities) == 0  # Пустой чанк

    # Проверяем содержимое первой сущности
    assert sample_fragments[0].entities[0]["entity_text"] == "Воланд"
    assert sample_fragments[0].entities[0]["entity_type"] == "персонаж"
    assert sample_fragments[0].entities[0]["confidence_score"] == 0.95

    call_args = mock_gliner_model.batch_predict_entities.call_args
    assert call_args[0][1] == [
        "персонаж",
        "локация",
        "организация",
        "произведение",
        "событие",
    ]


@pytest.mark.asyncio()
async def test_extract_entities_from_chunks_empty_list(mock_settings) -> None:
    """Тест извлечения сущностей для пустого списка."""
    await extract_entities_from_chunks(fragments=[])

    # Функция должна завершиться без ошибок


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_custom_params(
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест извлечения сущностей с кастомными параметрами."""
    mock_determine_device.return_value = "cuda"
    mock_load_model.return_value = mock_gliner_model

    await extract_entities_from_chunks(
        fragments=sample_fragments,
        model_name="custom_model",
        batch_size=5,
        threshold=0.5,
        entity_types=["персонаж"],
        device="cuda",
    )

    # Проверяем, что модель была загружена с кастомным именем
    mock_load_model.assert_called_once_with("custom_model", "cuda")

    # Проверяем, что batch_predict_entities был вызван с правильными параметрами
    call_args = mock_gliner_model.batch_predict_entities.call_args
    assert call_args[1]["threshold"] == 0.5
    assert call_args[1]["flat_ner"] is True


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_batch_processing(
    mock_determine_device,
    mock_load_model,
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест обработки больших батчей."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = mock_gliner_model

    # Создаем много фрагментов для тестирования батчинга
    fragments = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text=f"Text chunk {i}",
            sequence_order_in_unit=i,
        )
        for i in range(25)  # Больше чем batch_size (12)
    ]

    await extract_entities_from_chunks(fragments=fragments, batch_size=10)

    # Проверяем, что batch_predict_entities был вызван несколько раз (3 раза для 25 фрагментов с batch_size=10)
    assert mock_gliner_model.batch_predict_entities.call_count == 3


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_batch_error(
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест обработки ошибок в батче (graceful degradation)."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = mock_gliner_model

    # Модель выбрасывает ошибку для первого батча, но работает для второго
    # У нас 2 непустых фрагмента, они попадут в один батч при batch_size=12
    # Поэтому нужно сделать так, чтобы хотя бы один батч успешно обработался
    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            msg = "Batch processing error"
            raise Exception(msg)
        # Для второго вызова возвращаем успешные результаты
        return [
            [{"text": "Воланд", "label": "персонаж", "score": 0.95, "start": 0, "end": 6}],
            [{"text": "Иван", "label": "персонаж", "score": 0.92, "start": 0, "end": 4}],
        ]

    mock_gliner_model.batch_predict_entities.side_effect = side_effect

    # Создаем больше фрагментов, чтобы было несколько батчей
    more_fragments = [
        *sample_fragments,
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Третий фрагмент текста.",
            sequence_order_in_unit=3,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Четвертый фрагмент текста.",
            sequence_order_in_unit=4,
        ),
    ]

    # Функция должна обработать ошибку и продолжить
    await extract_entities_from_chunks(fragments=more_fragments, batch_size=2)

    # Проверяем, что функция не упала
    # Первые два фрагмента должны остаться с пустыми entities из-за ошибки
    assert len(more_fragments[0].entities) == 0
    assert len(more_fragments[1].entities) == 0
    # Но последующие должны быть обработаны успешно
    assert len(more_fragments[2].entities) > 0 or len(more_fragments[3].entities) > 0


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_all_fail(
    mock_determine_device,
    mock_load_model,
    mock_settings,
) -> None:
    """Тест что если все батчи падают, выбрасывается EnrichmentError."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = MagicMock()

    fragments = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=uuid4(),
            text="Test text",
            sequence_order_in_unit=0,
        )
    ]

    # Модель всегда выбрасывает исключение
    mock_model = mock_load_model.return_value
    mock_model.batch_predict_entities.side_effect = Exception("Always fails")

    # Функция должна выбросить EnrichmentError, если все батчи не удалось обработать
    with pytest.raises(EnrichmentError, match="Не удалось извлечь сущности"):
        await extract_entities_from_chunks(fragments=fragments)


@pytest.mark.asyncio()
@patch(
    "kirana.processing.steps.ner_step._load_ner_model",
    side_effect=EnrichmentError("Model load failed"),
)
async def test_extract_entities_from_chunks_model_load_error(
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_settings,
) -> None:
    """Тест обработки ошибки загрузки модели."""
    with pytest.raises(EnrichmentError, match="Model load failed"):
        await extract_entities_from_chunks(fragments=sample_fragments)


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
@patch("gc.collect")
@patch("torch.cuda.empty_cache")
async def test_extract_entities_from_chunks_memory_cleanup(
    mock_cuda_cache,
    mock_gc_collect,
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест очистки памяти после обработки."""
    mock_determine_device.return_value = "cuda"
    mock_load_model.return_value = mock_gliner_model

    await extract_entities_from_chunks(fragments=sample_fragments)

    # Проверяем, что была вызвана очистка памяти
    mock_gc_collect.assert_called()
    mock_cuda_cache.assert_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_empty_entity_types(
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест что пустой список entity_types передается как None в GLiNER."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = mock_gliner_model

    await extract_entities_from_chunks(fragments=sample_fragments, entity_types=[])

    # Проверяем, что batch_predict_entities был вызван с None для entity_types
    call_args = mock_gliner_model.batch_predict_entities.call_args
    assert call_args[0][1] is None  # entity_types должен быть None


@pytest.mark.asyncio()
@patch("kirana.processing.steps.ner_step._load_ner_model")
@patch("kirana.processing.steps.ner_step._determine_device")
async def test_extract_entities_from_chunks_with_entity_types(
    mock_determine_device,
    mock_load_model,
    sample_fragments: list[TextFragment],
    mock_gliner_model,
    mock_settings,
) -> None:
    """Тест извлечения сущностей с указанными типами."""
    mock_determine_device.return_value = "cpu"
    mock_load_model.return_value = mock_gliner_model

    entity_types = ["персонаж", "место"]

    await extract_entities_from_chunks(fragments=sample_fragments, entity_types=entity_types)

    # Проверяем, что batch_predict_entities был вызван с правильными типами
    call_args = mock_gliner_model.batch_predict_entities.call_args
    assert call_args[0][1] == entity_types
