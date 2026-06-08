from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.character_extraction_v2.step import (
    CharacterDictionary,
    apply_actions,
    build_character_dictionary_v2,
)
from kirana.processing.steps.character_extraction_v2.models import (
    AliasAddition,
    CharacterActionResponse,
    CharacterCleanupDecision,
    EditorCleanupResponse,
    NewCharacter,
    TitleAddition,
)


def test_apply_actions_idempotent_alias_and_title() -> None:
    d = CharacterDictionary()
    actions = CharacterActionResponse(
        new_characters=[
            NewCharacter(
                character_id="C1",
                name="Боря",
                titles=["ученик"],
                reason_quote="Боря вошёл.",
                confidence="high",
            ),
        ],
        alias_additions=[
            AliasAddition(
                character_id="C1",
                alias="очкарик",
                reason_quote="— Эй, очкарик!",
                confidence="high",
            ),
            # дубль
            AliasAddition(
                character_id="C1",
                alias="очкарик",
                reason_quote="— Эй, очкарик!",
                confidence="high",
            ),
        ],
        title_additions=[
            TitleAddition(
                character_id="C1",
                title="ученик",
                reason_quote="ученик Боря",
                confidence="medium",
            ),
        ],
        observed_character_ids=["C1", "C1"],
    )
    apply_actions(dictionary=d, actions=actions)
    rec = d.characters["C1"]
    assert rec.aliases.count("очкарик") == 1
    assert rec.titles.count("ученик") == 1
    assert rec.observed_count == 2


@pytest.mark.asyncio()
async def test_build_character_dictionary_v2_calls_llm_and_cleanup() -> None:
    llm = MagicMock()
    structured_actions = MagicMock()
    structured_cleanup = MagicMock()

    async def mock_actions_ainvoke(messages: object) -> CharacterActionResponse:  # noqa: ARG001
        # Один window: создаём персонажа и алиас
        return CharacterActionResponse(
            new_characters=[
                NewCharacter(
                    character_id="C1",
                    name="Боря",
                    titles=["ученик"],
                    reason_quote="Боря вошёл.",
                    confidence="high",
                ),
            ],
            alias_additions=[
                AliasAddition(
                    character_id="C1",
                    alias="очкарик",
                    reason_quote="— Эй, очкарик!",
                    confidence="high",
                ),
            ],
            observed_character_ids=["C1"],
        )

    async def mock_cleanup_ainvoke(messages: object) -> EditorCleanupResponse:  # noqa: ARG001
        return EditorCleanupResponse(
            decisions=[
                CharacterCleanupDecision(
                    character_id="C1",
                    is_background=False,
                    is_active=True,
                    is_mentioned_only=False,
                    note="ok",
                ),
            ],
        )

    structured_actions.ainvoke = AsyncMock(side_effect=mock_actions_ainvoke)
    structured_cleanup.ainvoke = AsyncMock(side_effect=mock_cleanup_ainvoke)

    def with_structured_output(schema: type[object]) -> MagicMock:
        if schema.__name__ == "CharacterActionResponse":
            return structured_actions
        if schema.__name__ == "EditorCleanupResponse":
            return structured_cleanup
        raise AssertionError(f"Unexpected schema: {schema}")

    llm.with_structured_output = MagicMock(side_effect=with_structured_output)

    processed_doc_id = uuid4()
    unit_id = uuid4()
    fragments = [
        TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=processed_doc_id,
            text="— Эй, очкарик! — Боре пришлось отозваться.",
            sequence_order_in_unit=0,
            entities=[],
            chunk_db_id=uuid4(),
        ),
    ]
    ctx = ProcessedDocContext(
        source_id=uuid4(),
        filepath="/tmp/book.fb2",
        processed_doc_id=processed_doc_id,
        detected_format="fb2",
        language="ru",
    )

    out = await build_character_dictionary_v2(
        fragments=fragments,
        context=ctx,
        llm=llm,
        fragments_per_window=1,
        overlap=0,
    )
    assert out is not None
    assert "C1" in out.characters
    rec = out.characters["C1"]
    assert "Боря" in rec.aliases
    assert "очкарик" in rec.aliases
    assert "ученик" in rec.titles
    assert rec.is_active is True

