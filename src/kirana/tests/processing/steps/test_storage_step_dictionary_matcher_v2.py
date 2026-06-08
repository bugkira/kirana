from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from kirana.config.settings import settings
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.coreference_step import DocumentEntityRegistry
from kirana.processing.steps.storage_step import save_processed_data


@pytest.mark.asyncio()
async def test_storage_uses_dictionary_matcher_and_deletes_old_mentions(monkeypatch: pytest.MonkeyPatch) -> None:
    # включаем v2 + matcher
    old_v2 = settings.character_extraction_v2_enabled
    old_matcher = settings.character_v2_matcher_enabled
    try:
        settings.character_extraction_v2_enabled = True
        settings.character_v2_matcher_enabled = True

        # ---- патчим тяжёлые части storage_step, оставляем только PG mentions ветку
        async def fake_save_chunks_metadata_to_pg(*, context: object, fragments: list[TextFragment], chunk_pg_repo: object) -> None:  # noqa: ARG001
            for f in fragments:
                f.chunk_db_id = uuid4()

        async def fake_save_canonical_entities_to_pg(**_: object) -> dict[str, object]:
            return {"Боря": uuid4()}

        async def fake_aggregate_entity_ids_by_chunk(**_: object) -> dict[object, list[object]]:
            return {}

        async def fake_async_noop(*_: object, **__: object) -> None:
            return None

        def fake_assert_chunks_ready_for_indexing(**_: object) -> None:
            return None

        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._save_chunks_metadata_to_pg",
            fake_save_chunks_metadata_to_pg,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._save_canonical_entities_to_pg",
            fake_save_canonical_entities_to_pg,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._aggregate_entity_ids_by_chunk",
            fake_aggregate_entity_ids_by_chunk,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._index_chunks_and_entities_to_es",
            fake_async_noop,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._save_chunk_vectors_to_qdrant",
            fake_async_noop,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._update_pipeline_stage_safe",
            fake_async_noop,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._update_indexing_status",
            fake_async_noop,
        )
        monkeypatch.setattr(
            "kirana.processing.steps.storage_step._assert_chunks_ready_for_indexing",
            fake_assert_chunks_ready_for_indexing,
        )

        # ---- контекст + входные данные
        context = ProcessedDocContext(
            source_id=uuid4(),
            filepath="x.txt",
            processed_doc_id=uuid4(),
        )
        assert context.processed_doc_id is not None
        fragments = [
            TextFragment(
                parent_unit_db_id=None,
                processed_doc_id=context.processed_doc_id,
                text="— Эй, очкарик! — Боре пришлось отозваться.",
                sequence_order_in_unit=0,
            ),
        ]

        reg = DocumentEntityRegistry()
        reg.register_entity(
            canonical_name="Боря",
            entity_type="PERSON",
            first_mention_text="Боря",
            aliases=["Боря"],
            titles=["очкарик"],
            first_mention_chunk_idx=0,
        )

        ner_repo = MagicMock()
        ner_repo.delete_by_document = AsyncMock()
        ner_repo.bulk_create = AsyncMock(return_value=[])

        await save_processed_data(
            context=context,
            processed_fragments=fragments,
            chunk_pg_repo=MagicMock(),
            es_client=MagicMock(),
            vector_db_client=MagicMock(),
            qdrant_chunk_collection_name="chunks",
            source_doc_repo=MagicMock(),
            ner_repo=ner_repo,
            entity_repo=MagicMock(),
            entity_registry=reg,
            source_id=None,
        )

        ner_repo.delete_by_document.assert_awaited_once()
        ner_repo.bulk_create.assert_awaited()
        args = ner_repo.bulk_create.call_args.kwargs["mentions_in"]
        assert any(m.entity_text == "Боре" for m in args)
    finally:
        settings.character_extraction_v2_enabled = old_v2
        settings.character_v2_matcher_enabled = old_matcher

