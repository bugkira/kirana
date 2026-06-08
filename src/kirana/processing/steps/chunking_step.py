# src/kirana/processing/steps/chunking_step.py

import logging

# Импортируем tiktoken для передачи токенизатора в чанкер (для обратной совместимости)
import tiktoken

# Базовый чанкер и LangChain версии
from kirana.processing.chunkers.base import BaseChunker
from kirana.processing.chunkers.langchain_recursive_chunker import (
    RecursiveCharacterTextSplitter,
)
from kirana.processing.chunkers.langchain_token_chunker import (
    TokenOverlapChunker,
)

# Модели и исключения из common и exceptions
from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
    TextFragment,
)
from kirana.processing.exceptions import ChunkingError, ProcessingError

logger = logging.getLogger(__name__)


# --- Фабрика или Механизм Получения Чанкера ---
# В реальном приложении это может зависеть от конфигурации,
# передаваемой в context или загружаемой из глобального конфига.


def get_chunker_instance(
    strategy_name: str | None = None,
    chunk_size: int = 1000,  # Дефолты, можно брать из конфига
    chunk_overlap: int = 200,
    *,
    keep_separator: bool = False,  # Для RecursiveCharacterTextSplitter
    separators: list[str] | None = None,
    tokenizer: tiktoken.Encoding
    | None = None,  # Для обратной совместимости, но LangChain версия не использует
    tokenizer_name_or_path: str | None = None,  # Для TokenOverlapChunker
) -> BaseChunker:
    """Создает и возвращает экземпляр чанкера на основе стратегии.

    Теперь использует LangChain версии splitters под капотом.
    """
    effective_strategy = strategy_name or "recursive_character"  # По умолчанию
    logger.debug("Выбор стратегии чанкинга: %s", effective_strategy)

    if effective_strategy == "recursive_character":
        # LangChain RecursiveCharacterTextSplitter работает с символами, не токенами
        # Параметр tokenizer игнорируется, но оставляем для обратной совместимости
        if tokenizer is not None:
            logger.debug(
                "Параметр tokenizer передан, но LangChain RecursiveCharacterTextSplitter "
                "работает с символами, а не токенами. Параметр будет проигнорирован.",
            )

        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            keep_separator=keep_separator,
            separators=separators,  # Если None, используются дефолтные сепараторы
            tokenizer=tokenizer,  # Игнорируется, но оставляем для совместимости
        )
    if effective_strategy == "token_overlap":
        # Используем LangChain TokenTextSplitter
        if not tokenizer_name_or_path:
            # Используем дефолтный tiktoken encoding
            tokenizer_name_or_path = "cl100k_base"
            logger.debug(
                "tokenizer_name_or_path не указан, используется дефолтный: %s",
                tokenizer_name_or_path,
            )

        return TokenOverlapChunker(
            tokenizer_name_or_path=tokenizer_name_or_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    msg = f"Неизвестная или неподдерживаемая стратегия чанкинга: {effective_strategy}"
    logger.error(msg)
    raise ProcessingError(msg)


def _build_unit_children_map(all_units: list[StructuredUnitInternal]) -> dict[str, list[str]]:
    """Строит отображение parent_internal_id -> список internal_id дочерних
    юнитов."""
    unit_children_map: dict[str, list[str]] = {}
    for unit in all_units:
        if unit.internal_id and unit.parent_internal_id:
            unit_children_map.setdefault(unit.parent_internal_id, []).append(unit.internal_id)
    return unit_children_map


def _get_leaf_units(
    all_units: list[StructuredUnitInternal],
    unit_children_map: dict[str, list[str]],
) -> list[StructuredUnitInternal]:
    """Возвращает листовые юниты (без дочерних в данном дереве)."""
    return [
        unit for unit in all_units if unit.internal_id and unit.internal_id not in unit_children_map
    ]


def _resolve_leaf_units_for_chunking(
    leaf_units: list[StructuredUnitInternal],
    all_units: list[StructuredUnitInternal],
    context: ProcessedDocContext,
) -> list[StructuredUnitInternal]:
    """Применяет fallback при пустых листьях или возвращает [] при отсутствии
    юнитов."""
    if not all_units:
        logger.info("Нет структурных единиц для чанкинга в документе %s.", context.processed_doc_id)
        return []
    if not leaf_units:
        logger.warning(
            "Не удалось однозначно определить листовые узлы для документа %s "
            "(всего юнитов: %s). Будут обработаны все юниты как листовые.",
            context.processed_doc_id,
            len(all_units),
        )
        return all_units
    return leaf_units


def _chunk_single_unit(  # noqa: PLR0912
    unit_to_chunk: StructuredUnitInternal,
    chunker: BaseChunker,
    chunking_method_name: str,
    context: ProcessedDocContext,
) -> list[TextFragment]:
    """Чанкит один листовой юнит и возвращает список TextFragment.

    При ошибке возвращает [].
    """
    skip_reason: str | None = None
    if unit_to_chunk.internal_id is None:
        skip_reason = "нет internal_id"
    elif not unit_to_chunk.text_content or not unit_to_chunk.text_content.strip():
        skip_reason = "нет текста"
    if skip_reason:
        if skip_reason == "нет internal_id":
            logger.warning("Пропуск юнита без internal_id для чанкинга.")
        else:
            logger.debug(
                "Пропуск юнита '%s' - нет текста.",
                unit_to_chunk.title or unit_to_chunk.internal_id,
            )
        return []
    logger.debug(
        "Чанкинг юнита: '%s' (internal_id: %s)",
        unit_to_chunk.title or unit_to_chunk.internal_id,
        unit_to_chunk.internal_id,
    )
    try:
        text_chunks_str_list = chunker.chunk(unit=unit_to_chunk, language=context.language)
    except ChunkingError as e:
        logger.exception(
            "Ошибка при чанкинге юнита %s: %s",
            unit_to_chunk.internal_id,
            e.message,
        )
        return []
    except (ValueError, RuntimeError, OSError):
        logger.exception("Неожиданная ошибка при чанкинге юнита %s", unit_to_chunk.internal_id)
        return []

    if context.processed_doc_id is None:
        return []
    doc_id = context.processed_doc_id
    fragments: list[TextFragment] = []
    for chunk_seq, text_content in enumerate(text_chunks_str_list):
        if not text_content or not text_content.strip():
            continue
        if not unit_to_chunk.db_id:
            logger.warning("Юнит %s не имеет db_id, пропускаем чанк", unit_to_chunk.internal_id)
            continue
        fragments.append(
            TextFragment(
                parent_unit_db_id=unit_to_chunk.db_id,
                processed_doc_id=doc_id,
                text=text_content,
                sequence_order_in_unit=chunk_seq,
                chunking_method=chunking_method_name,
            ),
        )
    return fragments


async def chunk_document_units(  # noqa: PLR0913
    *,
    context: ProcessedDocContext,
    all_units: list[StructuredUnitInternal],
    # Параметры чанкинга (могут приходить из конфига или Pipeline)
    chunker_strategy_name: str | None = None,
    chunk_size: int = 1000,  # Значения по умолчанию, если не переопределены
    chunk_overlap: int = 200,
    keep_separator: bool = False,
    chunker_separators: list[str] | None = None,
    # Токенизатор для обратной совместимости (LangChain версия не требует его для recursive_character)
    tokenizer_instance: tiktoken.Encoding | None = None,  # Опциональный для LangChain версии
    tokenizer_name_or_path: str | None = None,  # Для token_overlap стратегии
) -> list[TextFragment]:
    """Разбивает текст ЛИСТОВЫХ структурных единиц документа на чанки.

    Args:
    ------
        context: Контекст обработки (содержит processed_doc_id, language).
        all_units: Список ВСЕХ юнитов документа (у них должны быть internal_id и parent_internal_id).
        chunker_strategy_name: Имя используемой стратегии чанкинга.
        chunk_size: Целевой размер чанка (в символах для recursive_character, в токенах для token_overlap).
        chunk_overlap: Размер перекрытия (в символах для recursive_character, в токенах для token_overlap).
        keep_separator: Сохранять ли разделители.
        chunker_separators: Список разделителей для рекурсивного чанкера.
        tokenizer_instance: Экземпляр токенизатора (опциональный, для обратной совместимости).
        tokenizer_name_or_path: Имя или путь к токенизатору (для token_overlap стратегии).

    Returns:
    --------
        Список объектов TextFragment.
    """
    if not context.processed_doc_id:
        msg = "processed_doc_id отсутствует в контексте, невозможно выполнить чанкинг."
        logger.error(msg)
        raise ProcessingError(msg, source_id=str(context.source_id) if context.source_id else None)
    # Проверка токенизатора теперь опциональна для LangChain версий
    # (recursive_character работает с символами, token_overlap требует tokenizer_name_or_path)

    logger.info(
        "Начало чанкинга для документа %s. Стратегия: %s, Размер: %s, Перекрытие: %s.",
        context.processed_doc_id,
        chunker_strategy_name or "recursive_character",
        chunk_size,
        chunk_overlap,
    )

    unit_children_map = _build_unit_children_map(all_units)
    leaf_units = _get_leaf_units(all_units, unit_children_map)
    leaf_units = _resolve_leaf_units_for_chunking(leaf_units, all_units, context)
    if not leaf_units:
        return []

    logger.info("Найдено %s листовых структурных единиц для чанкинга.", len(leaf_units))

    chunker = get_chunker_instance(
        strategy_name=chunker_strategy_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=keep_separator,
        separators=chunker_separators,
        tokenizer=tokenizer_instance,
        tokenizer_name_or_path=tokenizer_name_or_path,
    )
    chunking_method_name = chunker.__class__.__name__

    all_text_fragments: list[TextFragment] = []
    for unit_to_chunk in leaf_units:
        all_text_fragments.extend(
            _chunk_single_unit(unit_to_chunk, chunker, chunking_method_name, context),
        )

    logger.info(
        "Чанкинг для документа %s завершен. Создано %s фрагментов из %s обработанных листовых юнитов.",
        context.processed_doc_id,
        len(all_text_fragments),
        len(leaf_units),
    )
    return all_text_fragments
