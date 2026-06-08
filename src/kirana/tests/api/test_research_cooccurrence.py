# tests/api/test_research_cooccurrence.py

"""Интеграционные тесты research: co-occurrence и chunk-texts."""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from kirana.api.dependencies import get_db_session, get_es_client
from kirana.api.main import app
from kirana.database.postgres import models
from sqlalchemy.ext.asyncio import AsyncSession


async def _seed_source_processed_unit_chunk(
    session: AsyncSession,
    *,
    processed_doc_id,
    unit_id,
    chunk_id,
) -> None:
    source_id = uuid4()
    session.add(
        models.SourceDocument(
            source_id=source_id,
            filepath="/tmp/research_cooc.fb2",
            original_filename="research_cooc.fb2",
            original_format="fb2",
        ),
    )
    session.add(
        models.ProcessedDocument(
            processed_doc_id=processed_doc_id,
            source_id=source_id,
            title="research cooc",
        ),
    )
    session.add(
        models.StructuralUnit(
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        ),
    )
    session.add(
        models.Chunk(
            chunk_id=chunk_id,
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            sequence_order_in_unit=0,
        ),
    )


@pytest.fixture()
async def research_async_client() -> AsyncClient:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture()
def override_db_session(async_session: AsyncSession):
    async def _gen():
        yield async_session

    app.dependency_overrides[get_db_session] = _gen
    yield
    app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunks_by_entities_positive(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()
    e1 = uuid4()
    e2 = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )
    async_session.add(
        models.Entity(
            entity_id=e1,
            processed_doc_id=processed_doc_id,
            canonical_name="Алиса",
            entity_type="персонаж",
            first_mention_text="Алиса",
            first_mention_chunk_id=chunk_id,
        ),
    )
    async_session.add(
        models.Entity(
            entity_id=e2,
            processed_doc_id=processed_doc_id,
            canonical_name="Боб",
            entity_type="персонаж",
            first_mention_text="Боб",
            first_mention_chunk_id=chunk_id,
        ),
    )
    async_session.add(
        models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text="Алиса",
            entity_type="персонаж",
            entity_id=e1,
        ),
    )
    async_session.add(
        models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text="Боб",
            entity_type="персонаж",
            entity_id=e2,
        ),
    )
    await async_session.commit()

    response = await research_async_client.post(
        "/api/v1/research/chunks-by-entities",
        json={
            "processed_doc_id": str(processed_doc_id),
            "entity_ids": [str(e1), str(e2)],
            "max_chunks": 50,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["truncated"] is False
    assert data["chunk_ids"] == [str(chunk_id)]
    assert data["resolved_entity_ids"] == [str(e1), str(e2)]


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunks_by_entities_no_overlap(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_a = uuid4()
    chunk_b = uuid4()
    e1 = uuid4()
    e2 = uuid4()

    source_id = uuid4()
    async_session.add(
        models.SourceDocument(
            source_id=source_id,
            filepath="/tmp/research_cooc2.fb2",
            original_filename="research_cooc2.fb2",
            original_format="fb2",
        ),
    )
    async_session.add(
        models.ProcessedDocument(
            processed_doc_id=processed_doc_id,
            source_id=source_id,
            title="research cooc 2",
        ),
    )
    async_session.add(
        models.StructuralUnit(
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        ),
    )
    async_session.add(
        models.Chunk(
            chunk_id=chunk_a,
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            sequence_order_in_unit=0,
        ),
    )
    async_session.add(
        models.Chunk(
            chunk_id=chunk_b,
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            sequence_order_in_unit=1,
        ),
    )
    async_session.add(
        models.Entity(
            entity_id=e1,
            processed_doc_id=processed_doc_id,
            canonical_name="Алиса",
            entity_type="персонаж",
            first_mention_text="Алиса",
            first_mention_chunk_id=chunk_a,
        ),
    )
    async_session.add(
        models.Entity(
            entity_id=e2,
            processed_doc_id=processed_doc_id,
            canonical_name="Боб",
            entity_type="персонаж",
            first_mention_text="Боб",
            first_mention_chunk_id=chunk_b,
        ),
    )
    async_session.add(
        models.NamedEntityMention(
            chunk_id=chunk_a,
            entity_text="Алиса",
            entity_type="персонаж",
            entity_id=e1,
        ),
    )
    async_session.add(
        models.NamedEntityMention(
            chunk_id=chunk_b,
            entity_text="Боб",
            entity_type="персонаж",
            entity_id=e2,
        ),
    )
    await async_session.commit()

    response = await research_async_client.post(
        "/api/v1/research/chunks-by-entities",
        json={
            "processed_doc_id": str(processed_doc_id),
            "entity_ids": [str(e1), str(e2)],
        },
    )
    assert response.status_code == 200
    assert response.json()["chunk_ids"] == []


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunks_by_entities_canonical_and_truncated(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    c0, c1, c2 = uuid4(), uuid4(), uuid4()
    e1, e2 = uuid4(), uuid4()

    source_id = uuid4()
    async_session.add(
        models.SourceDocument(
            source_id=source_id,
            filepath="/tmp/research_cooc3.fb2",
            original_filename="research_cooc3.fb2",
            original_format="fb2",
        ),
    )
    async_session.add(
        models.ProcessedDocument(
            processed_doc_id=processed_doc_id,
            source_id=source_id,
            title="research cooc 3",
        ),
    )
    async_session.add(
        models.StructuralUnit(
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        ),
    )
    for seq, cid in enumerate([c0, c1, c2]):
        async_session.add(
            models.Chunk(
                chunk_id=cid,
                unit_id=unit_id,
                processed_doc_id=processed_doc_id,
                sequence_order_in_unit=seq,
            ),
        )
    async_session.add(
        models.Entity(
            entity_id=e1,
            processed_doc_id=processed_doc_id,
            canonical_name="Гермман",
            entity_type="персонаж",
            first_mention_text="Гермман",
            first_mention_chunk_id=c0,
        ),
    )
    async_session.add(
        models.Entity(
            entity_id=e2,
            processed_doc_id=processed_doc_id,
            canonical_name="Лизавета",
            entity_type="персонаж",
            first_mention_text="Лизавета",
            first_mention_chunk_id=c0,
        ),
    )
    for cid in (c0, c1, c2):
        async_session.add(
            models.NamedEntityMention(
                chunk_id=cid,
                entity_text="Гермман",
                entity_type="персонаж",
                entity_id=e1,
            ),
        )
        async_session.add(
            models.NamedEntityMention(
                chunk_id=cid,
                entity_text="Лизавета",
                entity_type="персонаж",
                entity_id=e2,
            ),
        )
    await async_session.commit()

    response = await research_async_client.post(
        "/api/v1/research/chunks-by-entities",
        json={
            "processed_doc_id": str(processed_doc_id),
            "canonical_names": ["Гермман", "Лизавета"],
            "max_chunks": 2,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["truncated"] is True
    assert len(data["chunk_ids"]) == 2
    assert data["chunk_ids"][0] == str(c0)
    assert data["chunk_ids"][1] == str(c1)


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunks_by_entities_missing_canonical(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()
    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )
    await async_session.commit()

    response = await research_async_client.post(
        "/api/v1/research/chunks-by-entities",
        json={
            "processed_doc_id": str(processed_doc_id),
            "canonical_names": ["НетТакого", "ТожеНет"],
        },
    )
    assert response.status_code == 404
    body = response.json()["detail"]
    assert isinstance(body, dict)
    assert "missing_canonical_names" in body


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunk_texts_ok_with_es_mock(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()
    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )
    await async_session.commit()

    full_text = "полный текст сцены" + ("x" * 300)
    mock_es = MagicMock()
    mock_es.get_chunk_texts_bulk = AsyncMock(return_value={chunk_id: full_text})

    async def _fake_es():
        return mock_es

    app.dependency_overrides[get_es_client] = _fake_es
    try:
        response = await research_async_client.post(
            "/api/v1/research/chunk-texts",
            json={
                "processed_doc_id": str(processed_doc_id),
                "chunk_ids": [str(chunk_id)],
                "max_chars_per_chunk": 256,
            },
        )
    finally:
        app.dependency_overrides.pop(get_es_client, None)

    assert response.status_code == 200
    data = response.json()
    assert len(data["chunks"]) == 1
    assert data["chunks"][0]["text"] == full_text[:256]


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_research_chunk_texts_chunk_not_in_document(
    async_session: AsyncSession,
    research_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )
    await async_session.commit()

    alien = uuid4()

    mock_es = MagicMock()
    mock_es.get_chunk_texts_bulk = AsyncMock(return_value={})

    async def _fake_es():
        return mock_es

    app.dependency_overrides[get_es_client] = _fake_es
    try:
        response = await research_async_client.post(
            "/api/v1/research/chunk-texts",
            json={
                "processed_doc_id": str(processed_doc_id),
                "chunk_ids": [str(chunk_id), str(alien)],
            },
        )
    finally:
        app.dependency_overrides.pop(get_es_client, None)

    assert response.status_code == 400
