# src/kirana/processing/steps/unit_vectorization_and_storage_step.py
"""Шаг 8.5: векторизация резюме юнитов (RAPTOR) и сохранение векторов юнитов в
Qdrant."""

import hashlib
import logging
from typing import cast
from uuid import UUID

from qdrant_client.http import models as rest_models

from kirana.database.abstract import VectorStoreProtocol
from kirana.database.qdrant.models import UnitPayload, VectorPoint
from kirana.processing.common.models import UnitSummaryRecord
from kirana.processing.exceptions import StorageError
from kirana.processing.steps.vectorization_step import get_vectorizer_instance

logger = logging.getLogger(__name__)

# Текст резюме не кладём в Qdrant (канон — ES ``summaries``). Значение для
# поля payload передаём явно, без дефолта в модели.
UNIT_SUMMARY_TEXT_NOT_STORED_IN_QDRANT_PAYLOAD = ""


def _unit_point_id(document_id: UUID, unit_id: UUID) -> UUID:
    """Детерминированный UUID точки Qdrant для юнита (upsert без delete-before-
    insert)."""
    raw = f"{document_id}_{unit_id}".encode()
    hex_digest = hashlib.md5(raw).hexdigest()  # noqa: S324
    return UUID(hex=hex_digest)


async def save_unit_vectors_to_qdrant(
    *,
    unit_summaries: list[UnitSummaryRecord],
    document_id: UUID,
    source_id: UUID,
    collection_name: str,
    vector_db_client: VectorStoreProtocol,
    vectorizer_model_name: str | None = None,
) -> None:
    """Векторизует резюме юнитов и сохраняет векторы в Qdrant (та же коллекция,
    что для чанков).

    Вызывается из пайплайна после RAPTOR (шаг 8). Не выполняет delete
    перед insert: точки идентифицируются детерминированным id, при
    переобработке Qdrant перезаписывает.
    """
    if not unit_summaries:
        logger.debug("Нет резюме юнитов для записи в Qdrant.")
        return

    sid = str(source_id)
    invalid = [rec for rec in unit_summaries if not rec.text or not rec.text.strip()]
    if invalid:
        first = invalid[0]
        msg = (
            "Резюме юнита имеет пустой/пробельный текст и не может быть "
            "векторизовано. "
            f"unit_id={first.unit_id}"
        )
        raise StorageError(msg, source_id=sid)

    vectorizer = get_vectorizer_instance(model_name_or_path=vectorizer_model_name)
    model_name_used = vectorizer.model_name

    items_to_vectorize = [(rec.unit_id, rec.text) for rec in unit_summaries]
    try:
        vectors_map = await vectorizer.vectorize(
            items_to_vectorize=cast(
                "list[tuple[UUID | int | str, str]]",
                items_to_vectorize,
            ),
        )
    except Exception:
        logger.exception("Ошибка векторизации резюме юнитов для документа %s", document_id)
        raise

    expected_ids = {rec.unit_id for rec in unit_summaries}
    actual_ids = set(vectors_map.keys())
    if expected_ids != actual_ids:
        msg = (
            "Векторизатор резюме юнитов вернул набор id, не совпадающий с запросом: "
            f"ожидалось {len(expected_ids)} ключей, получено {len(actual_ids)}."
        )
        raise StorageError(msg, source_id=sid)

    points: list[VectorPoint] = []
    for rec in unit_summaries:
        vector = vectors_map.get(rec.unit_id)
        if vector is None:
            msg = f"Векторизатор не вернул вектор для unit_id={rec.unit_id}."
            raise StorageError(msg, source_id=sid)
        point_id = _unit_point_id(document_id, rec.unit_id)
        payload = UnitPayload(
            object_type="unit",
            model_name=model_name_used,
            text=UNIT_SUMMARY_TEXT_NOT_STORED_IN_QDRANT_PAYLOAD,
            document_id=document_id,
            source_id=source_id,
            structural_unit_id=rec.unit_id,
            hierarchy_level=rec.hierarchy_level,
            child_chunk_ids=rec.child_chunk_ids,
        )
        points.append(VectorPoint(id=point_id, vector=vector, payload=payload))

    collection_exists = await vector_db_client.collection_exists(collection_name=collection_name)
    if not collection_exists:
        vector_size = vectorizer.vector_size
        logger.info(
            "Создание коллекции '%s' для векторов юнитов (размерность %s).",
            collection_name,
            vector_size,
        )
        await vector_db_client.create_collection(
            collection_name=collection_name,
            vector_size=vector_size,
        )
    await vector_db_client.create_payload_indexes(
        collection_name=collection_name,
        payload_schema={
            "object_type": rest_models.PayloadSchemaType.KEYWORD,
            "document_id": rest_models.PayloadSchemaType.KEYWORD,
            "source_id": rest_models.PayloadSchemaType.KEYWORD,
            "structural_unit_id": rest_models.PayloadSchemaType.KEYWORD,
        },
    )

    success = await vector_db_client.upsert_points(
        collection_name=collection_name,
        points=points,
    )
    if not success:
        msg = "Upsert векторов юнитов в Qdrant завершился неуспешно."
        raise StorageError(msg, source_id=sid)
    logger.info(
        "Сохранено %s векторов юнитов в Qdrant (коллекция: %s).",
        len(points),
        collection_name,
    )
