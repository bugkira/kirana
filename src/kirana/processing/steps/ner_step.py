# src/kirana/processing/steps/ner_step.py

import gc
import logging
import time
from typing import Any

import torch
from gliner import GLiNER

from kirana.config.settings import settings
from kirana.database.exceptions import DatabaseError
from kirana.processing.common.models import TextFragment
from kirana.processing.exceptions import EnrichmentError

logger = logging.getLogger(__name__)


def _determine_device() -> str:
    """Определяет устройство для выполнения NER (GPU/CPU)."""
    if settings.ner_device:
        return settings.ner_device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_ner_model(model_name: str, device: str) -> Any:
    """Загружает модель GLiNER на указанное устройство."""
    try:
        logger.info("Загрузка модели GLiNER: %s на устройство %s", model_name, device)
        model = GLiNER.from_pretrained(model_name)
        model.to(device)
        logger.info("Модель GLiNER успешно загружена")
    except ImportError:
        logger.exception("Библиотека 'gliner' не установлена")
        msg = "GLiNER library is not installed. Install it with: pip install gliner"
        raise EnrichmentError(msg) from None
    except (OSError, RuntimeError, ValueError) as e:
        logger.exception("Ошибка загрузки модели GLiNER")
        msg = f"Failed to load GLiNER model: {e}"
        raise EnrichmentError(msg) from e
    return model


def _run_ner_batches(
    model: Any,
    fragments: list[TextFragment],
    texts_to_process: list[str],
    fragment_indices: list[int],
    *,
    batch_size: int,
    threshold: float,
    entity_types: list[str] | None,
    model_name: str,
) -> None:
    """Обрабатывает тексты батчами, записывает сущности в fragments.

    Вызывает EnrichmentError, если ни один чанк не обработан.
    """
    successful_count = 0
    failed_count = 0
    total_batches = (len(texts_to_process) + batch_size - 1) // batch_size
    logger.info("Обработка %s батчей (размер батча: %s)", total_batches, batch_size)
    t0 = time.perf_counter()

    for batch_idx in range(0, len(texts_to_process), batch_size):
        batch_texts = texts_to_process[batch_idx : batch_idx + batch_size]
        batch_fragment_indices = fragment_indices[batch_idx : batch_idx + batch_size]
        batch_num = batch_idx // batch_size + 1
        if batch_num == 1:
            logger.info(
                "GLiNER: старт батча 1/%s (%s чанков в батче, всего текстов %s)…",
                total_batches,
                len(batch_texts),
                len(texts_to_process),
            )
        try:
            batch_results = model.batch_predict_entities(
                batch_texts,
                entity_types or None,
                flat_ner=True,
                threshold=threshold,
            )
            for text_idx, entities_list in enumerate(batch_results):
                fragment_idx = batch_fragment_indices[text_idx]
                fragment = fragments[fragment_idx]
                converted_entities = _convert_entities_to_schema(entities_list, model_name)
                fragment.entities = converted_entities
                successful_count += 1
                if converted_entities:
                    logger.debug(
                        "Найдено %s сущностей в чанке (индекс %s)",
                        len(converted_entities),
                        fragment_idx,
                    )
            elapsed = time.perf_counter() - t0
            if batch_num in (1, total_batches) or batch_num % 10 == 0:
                per_batch = elapsed / batch_num
                eta_s = max(0.0, (total_batches - batch_num) * per_batch)
                logger.info(
                    "GLiNER: батчи %s/%s (%.0f с прошло, ~%.0f с осталось по текущему темпу)",
                    batch_num,
                    total_batches,
                    elapsed,
                    eta_s,
                )
        except Exception:
            failed_count += len(batch_texts)
            logger.exception(
                "Ошибка обработки батча (индексы %s-%s)",
                batch_idx,
                batch_idx + len(batch_texts) - 1,
            )

    logger.info(
        "Извлечение сущностей завершено: успешно %s, ошибок %s из %s чанков.",
        successful_count,
        failed_count,
        len(fragments),
    )
    if failed_count > 0 and successful_count == 0:
        msg = f"Не удалось извлечь сущности ни для одного из {len(fragments)} чанков."
        raise EnrichmentError(msg)


def _convert_entities_to_schema(
    gliner_entities: list[dict[str, Any]],
    model_name: str,
) -> list[dict[str, Any]]:
    """Преобразует результаты GLiNER в формат для TextFragment.entities.

    GLiNER возвращает: {     "text": "Воланд",     "label": "персонаж",
    "score": 0.95,     "start": 10,     "end": 16 }

    Преобразует в формат для NamedEntityMentionCreate (без chunk_id): {
    "entity_text": "Воланд",     "entity_type": "персонаж",
    "start_offset_in_chunk": 10,     "end_offset_in_chunk": 16,
    "ner_model_used": "urchade/gliner_large-v2.1", "confidence_score":
    0.95 }
    """
    return [
        {
            "entity_text": entity.get("text", ""),
            "entity_type": entity.get("label", ""),
            "start_offset_in_chunk": entity.get("start"),
            "end_offset_in_chunk": entity.get("end"),
            "ner_model_used": model_name,
            "confidence_score": entity.get("score"),
        }
        for entity in gliner_entities
    ]


def _prepare_ner_texts_and_indices(
    fragments: list[TextFragment],
) -> tuple[list[str], list[int]]:
    """Собирает списки текстов и их индексов во фрагментах.

    Чанкинг не создаёт фрагменты с пустым text, поэтому все фрагменты идут в обработку.
    """
    texts: list[str] = []
    indices: list[int] = []
    for idx, fragment in enumerate(fragments):
        texts.append(fragment.text)
        indices.append(idx)
    return (texts, indices)


async def _resolve_ner_entity_types(
    entity_types: list[str] | None,
    ner_category_repo: Any | None,
) -> list[str]:
    """Определяет ярлыки сущностей для GLiNER.

    Приоритет:
    1. Явный аргумент ``entity_types is not None``: непустой список — как есть;
       пустой список — «все типы» (в ``batch_predict_entities`` уйдёт ``None``).
    2. Непустой ``settings.ner_entity_types`` — оверрайд из окружения.
    3. Если ``not settings.ner_use_db_categories`` — ``settings.ner_fixed_entity_types`` (MVP).
    4. Иначе активные категории из БД (``NerEntityCategory``); ветка для будущей кастомизации
       через API, при ``ner_use_db_categories=False`` репозиторий не вызывается.
    """
    resolved: list[str]
    if entity_types is not None and not entity_types:
        resolved = []
    elif entity_types:
        resolved = list(entity_types)
    elif settings.ner_entity_types:
        resolved = list(settings.ner_entity_types)
    elif not settings.ner_use_db_categories:
        resolved = list(settings.ner_fixed_entity_types)
    elif not ner_category_repo:
        resolved = []
    else:
        try:
            resolved = await ner_category_repo.get_category_names(active_only=True)
            if resolved:
                logger.info(
                    "Используются активные категории NER из БД: %s",
                    ", ".join(resolved),
                )
        except DatabaseError as e:
            logger.warning(
                "Не удалось получить категории NER из БД: %s. Пустой список (все типы в GLiNER).",
                e,
            )
            resolved = []
    return resolved or []


async def extract_entities_from_chunks(
    *,
    fragments: list[TextFragment],
    model_name: str | None = None,
    batch_size: int | None = None,
    threshold: float | None = None,
    entity_types: list[str] | None = None,
    device: str | None = None,
    ner_category_repo: Any
    | None = None,  # NerEntityCategoryRepository, но избегаем циклических импортов
) -> None:
    """Извлекает именованные сущности из чанков с использованием GLiNER.

    Модифицирует объекты TextFragment, записывая найденные сущности в поле entities.

    Args:
        fragments: Список TextFragment для обработки
        model_name: Имя модели GLiNER (по умолчанию из settings)
        batch_size: Размер батча (по умолчанию из settings)
        threshold: Порог уверенности (по умолчанию из settings)
        entity_types: Явные типы; ``[]`` = все типы в GLiNER; ``None`` = см. ``_resolve_ner_entity_types``
        device: Устройство для выполнения (по умолчанию автоопределение)
        ner_category_repo: Репозиторий категорий NER для получения активных категорий из БД

    Raises:
        EnrichmentError: При критических ошибках загрузки модели
    """
    model_name = model_name or settings.ner_model_name
    batch_size = batch_size or settings.ner_batch_size
    threshold = threshold if threshold is not None else settings.ner_threshold
    device = device or _determine_device()
    entity_types = await _resolve_ner_entity_types(entity_types, ner_category_repo)

    logger.info(
        "Начало извлечения сущностей для %s чанков (модель: %s, batch_size: %s, threshold: %s, device: %s)",
        len(fragments),
        model_name,
        batch_size,
        threshold,
        device,
    )

    texts_to_process, fragment_indices = _prepare_ner_texts_and_indices(fragments)
    if not texts_to_process:
        logger.warning("Нет текстов для обработки NER (все чанки пустые).")
        return

    model = None
    try:
        model = _load_ner_model(model_name, device)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        _run_ner_batches(
            model,
            fragments,
            texts_to_process,
            fragment_indices,
            batch_size=batch_size,
            threshold=threshold,
            entity_types=entity_types,
            model_name=model_name,
        )
    except EnrichmentError:
        raise
    except (RuntimeError, ValueError, OSError) as e:
        logger.exception("Критическая ошибка при извлечении сущностей")
        msg = f"Critical error during NER extraction: {e}"
        raise EnrichmentError(msg) from e
    finally:
        if model is not None:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            logger.debug("Модель GLiNER выгружена из памяти")
