# tests/database/postgresql/test_ner_aggregation.py

"""Модульные тесты для агрегации NER сущностей."""

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from kirana.database.postgres import models
from kirana.database.postgres.repositories import NamedEntityMentionRepository


@pytest.mark.asyncio()
async def test_get_aggregated_entities_for_unit_single_unit(
    db_session: AsyncSession,
) -> None:
    """Тест агрегации сущностей для единицы без дочерних."""
    # Создаем тестовые данные
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    # Создаем единицу
    unit = models.StructuralUnit(
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="chapter",
        sequence_order=0,
        title="Test Chapter",
    )
    db_session.add(unit)

    # Создаем чанк
    chunk = models.Chunk(
        chunk_id=chunk_id,
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    db_session.add(chunk)

    # Создаем сущности
    mention1 = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Воланд",
        entity_type="персонаж",
        confidence_score=0.95,
        ner_model_used="gliner",
    )
    mention2 = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Москва",
        entity_type="локация",
        confidence_score=0.88,
        ner_model_used="gliner",
    )
    db_session.add(mention1)
    db_session.add(mention2)

    await db_session.commit()

    # Тестируем агрегацию
    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_aggregated_entities_for_unit(unit_id=unit_id)

    assert len(result) == 2
    entity_texts = {e.entity_text for e in result}
    assert "Воланд" in entity_texts
    assert "Москва" in entity_texts

    # Проверяем агрегацию
    voland = next(e for e in result if e.entity_text == "Воланд")
    assert voland.entity_type == "персонаж"
    assert voland.mention_count == 1
    assert voland.chunk_ids == [chunk_id]
    assert voland.avg_confidence_score == pytest.approx(0.95, abs=0.01)


@pytest.mark.asyncio()
async def test_get_aggregated_entities_for_unit_with_children(
    db_session: AsyncSession,
) -> None:
    """Тест агрегации сущностей для единицы с дочерними единицами."""
    processed_doc_id = uuid4()
    parent_unit_id = uuid4()
    child_unit_id = uuid4()
    chunk1_id = uuid4()
    chunk2_id = uuid4()

    # Создаем родительскую единицу
    parent_unit = models.StructuralUnit(
        unit_id=parent_unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="part",
        sequence_order=0,
        title="Part 1",
    )
    db_session.add(parent_unit)

    # Создаем дочернюю единицу
    child_unit = models.StructuralUnit(
        unit_id=child_unit_id,
        processed_doc_id=processed_doc_id,
        parent_unit_id=parent_unit_id,
        unit_type="chapter",
        sequence_order=0,
        title="Chapter 1",
    )
    db_session.add(child_unit)

    # Создаем чанки
    chunk1 = models.Chunk(
        chunk_id=chunk1_id,
        unit_id=parent_unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    chunk2 = models.Chunk(
        chunk_id=chunk2_id,
        unit_id=child_unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    db_session.add(chunk1)
    db_session.add(chunk2)

    # Создаем сущности в разных чанках
    mention1 = models.NamedEntityMention(
        chunk_id=chunk1_id,
        entity_text="Воланд",
        entity_type="персонаж",
        confidence_score=0.95,
    )
    mention2 = models.NamedEntityMention(
        chunk_id=chunk2_id,
        entity_text="Воланд",
        entity_type="персонаж",
        confidence_score=0.92,
    )
    db_session.add(mention1)
    db_session.add(mention2)

    await db_session.commit()

    # Тестируем агрегацию
    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_aggregated_entities_for_unit(unit_id=parent_unit_id)

    # Должна быть одна агрегированная сущность "Воланд" с двумя упоминаниями
    assert len(result) == 1
    voland = result[0]
    assert voland.entity_text == "Воланд"
    assert voland.entity_type == "персонаж"
    assert voland.mention_count == 2
    assert len(voland.chunk_ids) == 2
    assert chunk1_id in voland.chunk_ids
    assert chunk2_id in voland.chunk_ids
    assert voland.avg_confidence_score == pytest.approx(0.935, abs=0.01)


@pytest.mark.asyncio()
async def test_get_aggregated_entities_deduplication_overlapping_chunks(
    db_session: AsyncSession,
) -> None:
    """Тест дедупликации сущностей из перекрывающихся чанков."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk1_id = uuid4()
    chunk2_id = uuid4()

    unit = models.StructuralUnit(
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="chapter",
        sequence_order=0,
    )
    db_session.add(unit)

    chunk1 = models.Chunk(
        chunk_id=chunk1_id,
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    chunk2 = models.Chunk(
        chunk_id=chunk2_id,
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=1,
    )
    db_session.add(chunk1)
    db_session.add(chunk2)

    # Одна и та же сущность в разных чанках (перекрытие)
    mention1 = models.NamedEntityMention(
        chunk_id=chunk1_id,
        entity_text="Москва",
        entity_type="локация",
        confidence_score=0.90,
    )
    mention2 = models.NamedEntityMention(
        chunk_id=chunk2_id,
        entity_text="Москва",
        entity_type="локация",
        confidence_score=0.88,
    )
    db_session.add(mention1)
    db_session.add(mention2)

    await db_session.commit()

    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_aggregated_entities_for_unit(unit_id=unit_id)

    # Должна быть одна агрегированная сущность с двумя упоминаниями
    assert len(result) == 1
    moscow = result[0]
    assert moscow.entity_text == "Москва"
    assert moscow.mention_count == 2
    assert len(moscow.chunk_ids) == 2


@pytest.mark.asyncio()
async def test_get_aggregated_entities_no_loss(
    db_session: AsyncSession,
) -> None:
    """Тест отсутствия потерь сущностей при агрегации."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    unit = models.StructuralUnit(
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="chapter",
        sequence_order=0,
    )
    db_session.add(unit)

    chunk = models.Chunk(
        chunk_id=chunk_id,
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    db_session.add(chunk)

    # Создаем несколько разных сущностей
    entities_data = [
        ("Воланд", "персонаж", 0.95),
        ("Москва", "локация", 0.88),
        ("Мастер", "персонаж", 0.92),
        ("Маргарита", "персонаж", 0.90),
    ]

    for entity_text, entity_type, confidence in entities_data:
        mention = models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text=entity_text,
            entity_type=entity_type,
            confidence_score=confidence,
        )
        db_session.add(mention)

    await db_session.commit()

    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_aggregated_entities_for_unit(unit_id=unit_id)

    # Все сущности должны быть найдены
    assert len(result) == 4
    result_texts = {e.entity_text for e in result}
    expected_texts = {text for text, _, _ in entities_data}
    assert result_texts == expected_texts


@pytest.mark.asyncio()
async def test_get_aggregated_entities_empty_unit(
    db_session: AsyncSession,
) -> None:
    """Тест агрегации для единицы без сущностей."""
    processed_doc_id = uuid4()
    unit_id = uuid4()

    unit = models.StructuralUnit(
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="chapter",
        sequence_order=0,
    )
    db_session.add(unit)
    await db_session.commit()

    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_aggregated_entities_for_unit(unit_id=unit_id)

    assert result == []


@pytest.mark.asyncio()
async def test_get_distinct_entity_types(
    db_session: AsyncSession,
) -> None:
    """Тест получения уникальных типов сущностей."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    unit = models.StructuralUnit(
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        unit_type="chapter",
        sequence_order=0,
    )
    db_session.add(unit)

    chunk = models.Chunk(
        chunk_id=chunk_id,
        unit_id=unit_id,
        processed_doc_id=processed_doc_id,
        sequence_order_in_unit=0,
    )
    db_session.add(chunk)

    # Создаем сущности разных типов
    entity_types = ["персонаж", "локация", "организация", "персонаж"]  # Дубликат
    for entity_type in entity_types:
        mention = models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text=f"Entity_{entity_type}",
            entity_type=entity_type,
        )
        db_session.add(mention)

    await db_session.commit()

    repo = NamedEntityMentionRepository(session=db_session)
    result = await repo.get_distinct_entity_types()

    # Должны быть только уникальные типы, отсортированные
    assert len(result) == 3
    assert "локация" in result
    assert "организация" in result
    assert "персонаж" in result
    assert result == sorted(result)  # Проверяем сортировку
