# src/kirana/processing/steps/vectorization_step.py

import contextlib
import gc
import logging

import torch

from kirana.config.settings import settings
from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
    TextFragment,
)
from kirana.processing.exceptions import ProcessingError, VectorizationError
from kirana.processing.vectorizers.base import BaseVectorizer, VectorizableItem
from kirana.processing.vectorizers.embedding_model import DEFAULT_EMBEDDING_MODEL
from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer

logger = logging.getLogger(__name__)


def _has_vectors_work(
    fragments: list[TextFragment] | None,
    units_to_vectorize: list[StructuredUnitInternal] | None,
    *,
    process_only_chunks: bool,
) -> bool:
    """Проверяет, есть ли непустые тексты для векторизации (чанки и/или
    юниты)."""
    if fragments and any(f.text and f.text.strip() for f in fragments):
        return True
    if (
        units_to_vectorize
        and not process_only_chunks
        and any(u.text_content and u.text_content.strip() for u in units_to_vectorize)
    ):
        return True
    return False


def _build_vectorize_items(
    fragments: list[TextFragment] | None,
    units_to_vectorize: list[StructuredUnitInternal] | None,
    *,
    process_only_chunks: bool,
) -> tuple[
    list[tuple[VectorizableItem, str]],
    dict[VectorizableItem, TextFragment],
    dict[VectorizableItem, StructuredUnitInternal],
]:
    """Собирает список (id, text) и маппинги id -> fragment/unit для
    последующего обновления."""
    items: list[tuple[VectorizableItem, str]] = []
    fragment_map: dict[VectorizableItem, TextFragment] = {}
    unit_map: dict[VectorizableItem, StructuredUnitInternal] = {}
    temp_id: int = 0
    if fragments:
        for frag in fragments:
            if frag.text and frag.text.strip():
                items.append((temp_id, frag.text))
                fragment_map[temp_id] = frag
                temp_id += 1
    if units_to_vectorize and not process_only_chunks:
        for unit in units_to_vectorize:
            if unit.text_content and unit.text_content.strip():
                items.append((temp_id, unit.text_content))
                unit_map[temp_id] = unit
                temp_id += 1
    return (items, fragment_map, unit_map)


def _apply_vectors_to_objects(
    vector_results: dict[VectorizableItem, list[float]],
    fragment_map: dict[VectorizableItem, TextFragment],
    unit_map: dict[VectorizableItem, StructuredUnitInternal],
    model_name_used: str,
) -> int:
    """Записывает векторы и model_name в fragment/unit по temp_id.

    Возвращает число обновлённых.
    """
    count = 0
    for temp_id, vector in vector_results.items():
        if temp_id in fragment_map:
            fragment_map[temp_id].vector = vector
            fragment_map[temp_id].vector_model_name = model_name_used
            count += 1
        elif temp_id in unit_map:
            unit_map[temp_id].vector = vector
            unit_map[temp_id].vector_model_name = model_name_used
            count += 1
        else:
            logger.warning(
                "Не найден исходный объект для временного ID %s из результатов векторизации.",
                temp_id,
            )
    return count


def _require_vector_results_match_items(
    *,
    items_for_model: list[tuple[VectorizableItem, str]],
    vector_results: dict[VectorizableItem, list[float]],
    source_id: str | None,
) -> None:
    expected_ids = {item_id for item_id, _ in items_for_model}
    actual_ids = set(vector_results.keys())
    if expected_ids != actual_ids:
        missing = sorted(expected_ids - actual_ids, key=repr)
        extra = sorted(actual_ids - expected_ids, key=repr)
        msg = (
            "Векторизатор вернул набор id, не совпадающий с запросом: "
            f"ожидалось {len(expected_ids)} ключей, получено {len(actual_ids)}; "
            f"отсутствуют {missing}, лишние {extra}."
        )
        raise VectorizationError(msg, source_id=source_id)


def _require_all_vectors_applied(
    *,
    items_count: int,
    processed_vectors_count: int,
    source_id: str | None,
) -> None:
    if processed_vectors_count != items_count:
        msg = (
            f"После применения векторов обновлено {processed_vectors_count} из "
            f"{items_count} объектов — внутренняя ошибка сопоставления id."
        )
        raise VectorizationError(msg, source_id=source_id)


def get_vectorizer_instance(
    model_name_or_path: str | None = None,
    device: str | None = None,
) -> BaseVectorizer:
    selected_model_name = model_name_or_path or DEFAULT_EMBEDDING_MODEL
    logger.info("Инициализация векторизатора с моделью: %s", selected_model_name)
    logger.info("⚠ ВНИМАНИЕ: Если модель не в кеше, загрузка может занять несколько минут!")
    try:
        return build_embedding_vectorizer(
            model_name_or_path=selected_model_name,
            device=device,
            provider=settings.embedding_provider,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=settings.embedding_normalize,
            openai_base_url=settings.openai_base_url,
            openai_api_key=settings.openai_api_key,
            vector_size_hint=settings.embedding_vector_size_hint,
        )
    except VectorizationError as e:
        msg = f"Не удалось инициализировать векторизатор '{selected_model_name}': {e.message}"
        raise ProcessingError(msg) from e
    except Exception as e:
        msg = f"Непредвиденная ошибка при инициализации векторизатора '{selected_model_name}': {e}"
        raise ProcessingError(msg) from e


async def vectorize_data(
    *,
    context: ProcessedDocContext,
    fragments: list[TextFragment] | None = None,
    units_to_vectorize: list[StructuredUnitInternal] | None = None,
    process_only_chunks: bool = True,
    vectorizer_model_name: str | None = None,
) -> None:
    """Векторизует тексты и записывает векторы в объекты.

    Использует хелперы для сбора элементов и применения результатов.
    """
    if not _has_vectors_work(
        fragments,
        units_to_vectorize,
        process_only_chunks=process_only_chunks,
    ):
        logger.info("Нет непустых текстов для векторизации.")
        return

    vectorizer = get_vectorizer_instance(
        model_name_or_path=vectorizer_model_name,
        device=settings.embedding_device,
    )
    model_name_used = vectorizer.model_name
    logger.info(
        "Начало векторизации данных для документа %s с моделью '%s'.",
        context.processed_doc_id,
        model_name_used,
    )

    items_for_model, fragment_map, unit_map = _build_vectorize_items(
        fragments,
        units_to_vectorize,
        process_only_chunks=process_only_chunks,
    )
    if not items_for_model:
        logger.info("Нет непустых текстовых элементов для векторизации после фильтрации.")
        del vectorizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return

    try:
        logger.info("Передача %s элементов векторизатору...", len(items_for_model))
        vector_results = await vectorizer.vectorize(
            items_to_vectorize=items_for_model,
            text_type="passage",
        )
        logger.info("Получено %s векторов.", len(vector_results))
        sid = str(context.source_id) if context.source_id else None
        _require_vector_results_match_items(
            items_for_model=items_for_model,
            vector_results=vector_results,
            source_id=sid,
        )
        processed_vectors_count = _apply_vectors_to_objects(
            vector_results,
            fragment_map,
            unit_map,
            model_name_used,
        )
        logger.info("Успешно обновлено %s объектов векторами.", processed_vectors_count)
        _require_all_vectors_applied(
            items_count=len(items_for_model),
            processed_vectors_count=processed_vectors_count,
            source_id=sid,
        )
    except VectorizationError as e:
        logger.exception("Ошибка векторизации: %s", e.message)
        raise
    except Exception as e:
        logger.exception("Неожиданная ошибка на шаге векторизации.")
        msg = f"Неожиданная ошибка векторизации: {e!s}"
        raise ProcessingError(msg) from e
    finally:
        # Освобождаем VRAM до NER (GLiNER): иначе часто OOM на той же GPU.
        with contextlib.suppress(NameError):
            del vectorizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Шаг векторизации для документа %s завершен.", context.processed_doc_id)
