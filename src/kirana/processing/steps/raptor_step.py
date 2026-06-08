# src/kirana/processing/steps/raptor_step.py

import logging
from collections import defaultdict
from uuid import UUID, uuid4

from langchain_core.prompts import PromptTemplate

from kirana.database import schemas as db_schemas
from kirana.database.abstract import SearchBackendProtocol
from kirana.database.elastic_search.models import SummaryDocES
from kirana.database.postgres.repositories import ChunkRepository, StructuralUnitRepository
from kirana.processing.common.llm_utils import LLM, invoke_llm
from kirana.processing.common.models import UnitSummaryRecord
from kirana.processing.exceptions import EnrichmentError

logger = logging.getLogger(__name__)

# Промпт для генерации резюме юнита на основе резюме дочерних элементов
UNIT_SUMMARY_PROMPT_TEMPLATE = """Создай краткое резюме для "{unit_title}" на основе следующих резюме дочерних разделов:

{child_summaries}

Резюме должно быть кратким (до {max_length} слов) и отражать основное содержание всех дочерних разделов.

Резюме:"""


def _build_hierarchy_tree(
    units: list[db_schemas.StructuralUnitRead],
) -> tuple[dict[UUID, list[UUID]], dict[UUID, db_schemas.StructuralUnitRead], list[UUID]]:
    """Строит дерево структурных единиц и находит листовые узлы.

    Args:
        units: Список структурных единиц (schemas.StructuralUnitRead)

    Returns:
        Кортеж:
        - Словарь parent_id -> список child_id
        - Словарь unit_id -> unit объект
        - Список ID листовых узлов (без дочерних)
    """
    # Словарь для хранения дерева: parent_id -> список child_id
    tree: dict[UUID, list[UUID]] = defaultdict(list)
    # Словарь для быстрого доступа к юнитам по ID
    units_dict: dict[UUID, db_schemas.StructuralUnitRead] = {}
    # Множество всех unit_id, которые являются детьми
    children_ids = set()

    # Первый проход: заполняем словари
    for unit in units:
        unit_id = unit.unit_id
        units_dict[unit_id] = unit
        if unit.parent_unit_id:
            tree[unit.parent_unit_id].append(unit_id)
            children_ids.add(unit_id)

    # Листовые узлы - это те, которые не являются родителями
    parent_ids = set(tree.keys())
    leaf_ids = [unit_id for unit_id in units_dict if unit_id not in parent_ids]

    return tree, units_dict, leaf_ids


async def _get_chunk_summaries_for_unit(
    unit_id: UUID,
    chunk_repo: ChunkRepository,
    es_client: SearchBackendProtocol,
) -> list[str]:
    """Получает резюме всех чанков для указанной структурной единицы.

    Args:
        unit_id: ID структурной единицы
        chunk_repo: Репозиторий чанков
        es_client: Elasticsearch клиент

    Returns:
        Список текстов резюме чанков
    """
    # Получаем все чанки для юнита
    chunks = await chunk_repo.list_by_unit(unit_id=unit_id)

    if not chunks:
        logger.debug("Нет чанков для юнита %s", unit_id)
        return []

    # Получаем резюме для каждого чанка из ES
    summaries = []
    logger.debug("Поиск резюме для %s чанков юнита %s", len(chunks), unit_id)
    for chunk in chunks:
        chunk_summaries = await es_client.search_summaries(
            summarized_object_id=chunk.chunk_id,
            summarized_object_type="chunk",
        )
        if chunk_summaries:
            # Берем первое резюме (обычно одно)
            summaries.append(chunk_summaries[0].summary_text)
            logger.debug("Найдено резюме для чанка %s", chunk.chunk_id)
        else:
            logger.warning("Резюме для чанка %s не найдено в ES", chunk.chunk_id)

    logger.info("Для юнита %s найдено %s резюме из %s чанков", unit_id, len(summaries), len(chunks))

    return summaries


async def _generate_unit_summary(
    unit_id: UUID,
    unit_title: str | None,
    child_summaries: list[str],
    llm: LLM,
    max_length: int = 200,
) -> str:
    """Генерирует резюме для структурной единицы на основе резюме дочерних
    элементов.

    Args:
        unit_id: ID структурной единицы
        unit_title: Заголовок единицы
        child_summaries: Список резюме дочерних элементов
        llm: Языковая модель
        max_length: Максимальная длина резюме в словах

    Returns:
        Текст резюме
    """
    if not child_summaries:
        logger.warning("Нет резюме дочерних элементов для юнита %s", unit_id)
        return ""

    # Объединяем резюме дочерних элементов
    child_summaries_text = "\n\n".join(
        f"- {summary}" for i, summary in enumerate(child_summaries, 1)
    )

    # Создаем промпт
    prompt = PromptTemplate(
        template=UNIT_SUMMARY_PROMPT_TEMPLATE,
        input_variables=["unit_title", "child_summaries", "max_length"],
    )

    try:
        # Генерируем резюме через LLM
        return await invoke_llm(
            llm,
            prompt.format(
                unit_title=unit_title or f"Раздел {unit_id}",
                child_summaries=child_summaries_text,
                max_length=max_length,
            ),
            stage="processing.raptor_unit_summary",
        )

    except Exception as e:
        logger.exception("Ошибка генерации резюме для юнита %s", unit_id)
        msg = f"Failed to generate summary for unit {unit_id}: {e!s}"
        raise EnrichmentError(msg) from e


async def generate_raptor_summaries(  # noqa: C901, PLR0912, PLR0915
    *,
    processed_doc_id: UUID,
    structural_unit_repo: StructuralUnitRepository,
    chunk_repo: ChunkRepository,
    es_client: SearchBackendProtocol,
    llm: LLM,
    max_length: int = 200,
) -> list[UnitSummaryRecord]:
    """Генерирует иерархические резюме для всех структурных единиц документа
    (RAPTOR).

    Алгоритм:
    1. Получает все структурные единицы документа
    2. Строит дерево иерархии
    3. Находит листовые узлы
    4. Для листовых узлов: собирает резюме их чанков → генерирует резюме узла
    5. Рекурсивно вверх: для каждого родителя собирает резюме дочерних → генерирует резюме родителя
    6. Сохраняет все резюме в Elasticsearch

    Args:
        processed_doc_id: ID обработанного документа
        structural_unit_repo: Репозиторий структурных единиц
        chunk_repo: Репозиторий чанков
        es_client: Elasticsearch клиент
        llm: Языковая модель для генерации резюме
        max_length: Максимальная длина резюме в словах

    Returns:
        Список записей UnitSummaryRecord (unit_id, text, hierarchy_level, child_chunk_ids) для шага 8.5.

    Raises:
        EnrichmentError: При ошибках генерации резюме
    """
    logger.info("Начинаем RAPTOR суммаризацию для документа %s...", processed_doc_id)

    # 1. Получаем все структурные единицы документа
    all_units = await structural_unit_repo.list_by_document(processed_doc_id=processed_doc_id)

    if not all_units:
        logger.warning("Нет структурных единиц для документа %s", processed_doc_id)
        empty: list[UnitSummaryRecord] = []
        return empty

    logger.info("Найдено %s структурных единиц", len(all_units))

    # 2. Строим дерево иерархии
    tree, units_dict, leaf_ids = _build_hierarchy_tree(all_units)

    logger.info("Найдено %s листовых узлов", len(leaf_ids))

    # 2.1 Глубина каждого юнита (0 = корень) для hierarchy_level в ES
    unit_depth: dict[UUID, int] = {}

    def get_depth(uid: UUID) -> int:
        if uid in unit_depth:
            return unit_depth[uid]
        unit = units_dict.get(uid)
        if not unit or not unit.parent_unit_id:
            unit_depth[uid] = 0
            return 0
        d = 1 + get_depth(unit.parent_unit_id)
        unit_depth[uid] = d
        return d

    for uid in units_dict:
        get_depth(uid)

    # 3. Словарь для хранения сгенерированных резюме и список записей для шага 8.5
    unit_summaries: dict[UUID, str] = {}
    unit_summary_records: list[UnitSummaryRecord] = []

    # 4. Обрабатываем листовые узлы (снизу вверх)
    # Используем BFS для обхода снизу вверх
    processed = set()
    queue = leaf_ids.copy()  # Начинаем с листовых узлов

    while queue:
        current_unit_id = queue.pop(0)

        if current_unit_id in processed:
            continue

        # Проверяем, все ли дочерние узлы обработаны
        children = tree.get(current_unit_id, [])
        if children:
            unprocessed_children = [child_id for child_id in children if child_id not in processed]
            if unprocessed_children:
                # Есть необработанные дети, откладываем обработку
                queue.append(current_unit_id)
                continue

        # Обрабатываем текущий узел
        unit = units_dict[current_unit_id]
        child_summaries = []
        child_chunk_ids_for_doc: list[UUID] | None = None

        if children:
            # Родительский узел: собираем резюме дочерних
            for child_id in children:
                if child_id in unit_summaries:
                    child_summaries.append(unit_summaries[child_id])
                else:
                    # Пытаемся получить из ES (если было сгенерировано ранее)
                    existing_summaries = await es_client.search_summaries(
                        summarized_object_id=child_id,
                        summarized_object_type="unit",
                    )
                    if existing_summaries:
                        child_summaries.append(existing_summaries[0].summary_text)
        else:
            # Листовой узел: собираем резюме чанков из Elasticsearch
            chunk_summaries = await _get_chunk_summaries_for_unit(
                unit_id=current_unit_id,
                chunk_repo=chunk_repo,
                es_client=es_client,
            )
            child_summaries = chunk_summaries
            chunks_for_unit = await chunk_repo.list_by_unit(unit_id=current_unit_id)
            if chunks_for_unit:
                child_chunk_ids_for_doc = [c.chunk_id for c in chunks_for_unit]
            if not child_summaries:
                logger.warning("Для листового узла %s не найдено резюме чанков", current_unit_id)

        # Генерируем резюме для текущего узла
        if child_summaries:
            logger.debug(
                "Генерация резюме для юнита %s на основе %s дочерних резюме",
                current_unit_id,
                len(child_summaries),
            )
            try:
                summary_text = await _generate_unit_summary(
                    unit_id=current_unit_id,
                    unit_title=unit.title,
                    child_summaries=child_summaries,
                    llm=llm,
                    max_length=max_length,
                )
                if summary_text and summary_text.strip():
                    unit_summaries[current_unit_id] = summary_text
                    logger.info(
                        "Резюме для юнита %s успешно сгенерировано (%s символов)",
                        current_unit_id,
                        len(summary_text),
                    )
                else:
                    logger.warning(
                        "Резюме для юнита %s пустое или не было сгенерировано",
                        current_unit_id,
                    )

                # Сохраняем резюме в Elasticsearch
                summary_doc = SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=current_unit_id,
                    summarized_object_type="unit",
                    summary_text=summary_text,
                    summary_model_name=getattr(llm, "model_name", None) or "llm",
                    document_id=processed_doc_id,
                    hierarchy_level=unit_depth.get(current_unit_id),
                    child_chunk_ids=child_chunk_ids_for_doc,
                )

                success = await es_client.index_summary(summary_doc=summary_doc)
                if success:
                    logger.debug("Резюме для юнита %s сохранено в ES", current_unit_id)
                    unit_summary_records.append(
                        UnitSummaryRecord(
                            unit_id=current_unit_id,
                            text=summary_text,
                            hierarchy_level=unit_depth.get(current_unit_id, 0),
                            child_chunk_ids=child_chunk_ids_for_doc,
                        ),
                    )
                else:
                    logger.warning("Не удалось сохранить резюме для юнита %s в ES", current_unit_id)

            except EnrichmentError:
                raise
            except (ValueError, RuntimeError, OSError):
                logger.exception(
                    "Ошибка при генерации/сохранении резюме для юнита %s",
                    current_unit_id,
                )

        processed.add(current_unit_id)

        # Добавляем родителя в очередь, если он есть
        unit = units_dict[current_unit_id]
        if (
            unit.parent_unit_id
            and unit.parent_unit_id not in processed
            and unit.parent_unit_id not in queue
        ):
            queue.append(unit.parent_unit_id)

    logger.info("RAPTOR суммаризация завершена: сгенерировано %s резюме", len(unit_summaries))

    return unit_summary_records
