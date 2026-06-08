# tests/processing/steps/test_unit_vectorization_and_storage_step.py

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from kirana.database.qdrant.models import UnitPayload, VectorPoint
from kirana.processing.common.models import UnitSummaryRecord
from kirana.processing.exceptions import StorageError
from kirana.processing.steps.unit_vectorization_and_storage_step import (
    UNIT_SUMMARY_TEXT_NOT_STORED_IN_QDRANT_PAYLOAD,
    _unit_point_id,
    save_unit_vectors_to_qdrant,
)


def test_unit_point_id_deterministic() -> None:
    """ID точки детерминирован от document_id и unit_id."""
    doc_id = uuid4()
    unit_id = uuid4()
    id1 = _unit_point_id(doc_id, unit_id)
    id2 = _unit_point_id(doc_id, unit_id)
    assert id1 == id2
    assert id1 != doc_id
    assert id1 != unit_id


def test_unit_point_id_different_units_different_ids() -> None:
    """Разные юниты дают разные id."""
    doc_id = uuid4()
    id_a = _unit_point_id(doc_id, uuid4())
    id_b = _unit_point_id(doc_id, uuid4())
    assert id_a != id_b


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_to_qdrant_empty_list(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Пустой список — upsert не вызывается."""
    mock_client = MagicMock()
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_payload_indexes = AsyncMock(return_value=True)
    mock_client.upsert_points = AsyncMock(return_value=True)

    await save_unit_vectors_to_qdrant(
        unit_summaries=[],
        document_id=uuid4(),
        source_id=uuid4(),
        collection_name="test_coll",
        vector_db_client=mock_client,
    )

    mock_get_vectorizer.assert_not_called()
    mock_client.upsert_points.assert_not_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_to_qdrant_success_one_unit(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Один юнит: векторизация и upsert с корректным payload и детерминированным id."""
    document_id = uuid4()
    source_id = uuid4()
    unit_id = uuid4()
    records = [
        UnitSummaryRecord(
            unit_id=unit_id,
            text="Summary text",
            hierarchy_level=1,
            child_chunk_ids=[uuid4()],
        ),
    ]

    mock_vectorizer = MagicMock()
    mock_vectorizer.model_name = "test-model"
    mock_vectorizer.vector_size = 384
    mock_vectorizer.vectorize = AsyncMock(
        return_value={unit_id: [0.1] * 384},
    )
    mock_get_vectorizer.return_value = mock_vectorizer

    mock_client = MagicMock()
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_payload_indexes = AsyncMock(return_value=True)
    mock_client.upsert_points = AsyncMock(return_value=True)

    await save_unit_vectors_to_qdrant(
        unit_summaries=records,
        document_id=document_id,
        source_id=source_id,
        collection_name="test_coll",
        vector_db_client=mock_client,
    )

    mock_vectorizer.vectorize.assert_called_once()
    call_kw = mock_vectorizer.vectorize.call_args[1]
    assert len(call_kw["items_to_vectorize"]) == 1
    assert call_kw["items_to_vectorize"][0][0] == unit_id
    assert call_kw["items_to_vectorize"][0][1] == "Summary text"

    mock_client.upsert_points.assert_called_once()
    points = mock_client.upsert_points.call_args[1]["points"]
    assert len(points) == 1
    point = points[0]
    assert isinstance(point, VectorPoint)
    assert point.id == _unit_point_id(document_id, unit_id)
    assert len(point.vector) == 384
    assert isinstance(point.payload, UnitPayload)
    assert point.payload.object_type == "unit"
    assert point.payload.text == UNIT_SUMMARY_TEXT_NOT_STORED_IN_QDRANT_PAYLOAD
    assert point.payload.document_id == document_id
    assert point.payload.source_id == source_id
    assert point.payload.structural_unit_id == unit_id
    assert point.payload.hierarchy_level == 1
    assert point.payload.child_chunk_ids is not None
    assert len(point.payload.child_chunk_ids) == 1


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_to_qdrant_no_delete_called(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Delete не вызывается (только upsert)."""
    document_id = uuid4()
    source_id = uuid4()
    unit_id = uuid4()
    records = [
        UnitSummaryRecord(unit_id=unit_id, text="S", hierarchy_level=0, child_chunk_ids=None),
    ]
    mock_vectorizer = MagicMock()
    mock_vectorizer.model_name = "m"
    mock_vectorizer.vector_size = 4
    mock_vectorizer.vectorize = AsyncMock(return_value={unit_id: [0.0, 0.0, 0.0, 0.0]})
    mock_get_vectorizer.return_value = mock_vectorizer

    mock_client = MagicMock()
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_payload_indexes = AsyncMock(return_value=True)
    mock_client.upsert_points = AsyncMock(return_value=True)
    mock_client.delete = AsyncMock()

    await save_unit_vectors_to_qdrant(
        unit_summaries=records,
        document_id=document_id,
        source_id=source_id,
        collection_name="test_coll",
        vector_db_client=mock_client,
    )

    mock_client.delete.assert_not_called()
    mock_client.upsert_points.assert_called_once()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_whitespace_only_no_vectorizer(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Пробельное резюме — это аномалия: шаг должен упасть, а векторизатор не вызываться."""
    mock_client = MagicMock()
    mock_client.upsert_points = AsyncMock(return_value=True)

    with pytest.raises(StorageError, match="пустой/пробельный текст"):
        await save_unit_vectors_to_qdrant(
            unit_summaries=[
                UnitSummaryRecord(
                    unit_id=uuid4(),
                    text="  \n",
                    hierarchy_level=0,
                    child_chunk_ids=None,
                ),
            ],
            document_id=uuid4(),
            source_id=uuid4(),
            collection_name="c",
            vector_db_client=mock_client,
        )

    mock_get_vectorizer.assert_not_called()
    mock_client.upsert_points.assert_not_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_incomplete_map_raises(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Неполный ответ векторизатора — StorageError."""
    unit_id = uuid4()
    mock_vectorizer = MagicMock()
    mock_vectorizer.model_name = "m"
    mock_vectorizer.vector_size = 2
    mock_vectorizer.vectorize = AsyncMock(return_value={})
    mock_get_vectorizer.return_value = mock_vectorizer

    mock_client = MagicMock()
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_payload_indexes = AsyncMock(return_value=True)

    with pytest.raises(StorageError, match="не совпадающий"):
        await save_unit_vectors_to_qdrant(
            unit_summaries=[
                UnitSummaryRecord(unit_id=unit_id, text="Hello", hierarchy_level=0, child_chunk_ids=None),
            ],
            document_id=uuid4(),
            source_id=uuid4(),
            collection_name="c",
            vector_db_client=mock_client,
        )

    mock_client.upsert_points.assert_not_called()


@pytest.mark.asyncio()
@patch("kirana.processing.steps.unit_vectorization_and_storage_step.get_vectorizer_instance")
async def test_save_unit_vectors_upsert_false_raises(
    mock_get_vectorizer: MagicMock,
) -> None:
    """Неуспешный upsert — StorageError."""
    unit_id = uuid4()
    mock_vectorizer = MagicMock()
    mock_vectorizer.model_name = "m"
    mock_vectorizer.vector_size = 2
    mock_vectorizer.vectorize = AsyncMock(return_value={unit_id: [0.0, 0.0]})
    mock_get_vectorizer.return_value = mock_vectorizer

    mock_client = MagicMock()
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_payload_indexes = AsyncMock(return_value=True)
    mock_client.upsert_points = AsyncMock(return_value=False)

    with pytest.raises(StorageError, match="неуспешно"):
        await save_unit_vectors_to_qdrant(
            unit_summaries=[
                UnitSummaryRecord(unit_id=unit_id, text="Hello", hierarchy_level=0, child_chunk_ids=None),
            ],
            document_id=uuid4(),
            source_id=uuid4(),
            collection_name="c",
            vector_db_client=mock_client,
        )
