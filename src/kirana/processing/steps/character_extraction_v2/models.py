# ruff: noqa: INP001, I001
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Confidence = Literal["high", "medium", "low"]


class CharacterDigestEntry(BaseModel):
    """Короткая запись о персонаже для active-memory state."""

    character_id: str = Field(description="Стабильный ID персонажа внутри книги (не UUID).")
    top_aliases: list[str] = Field(default_factory=list, description="Top-K алиасов/имён.")
    top_titles: list[str] = Field(default_factory=list, description="Top-K титулов/ролей.")
    hint: str | None = Field(default=None, description="Короткая подсказка 1 строкой (роль/контекст).")


class CharacterStateDigest(BaseModel):
    """State, который передаётся LLM на каждый window."""

    characters: list[CharacterDigestEntry] = Field(default_factory=list)


class NewCharacter(BaseModel):
    character_id: str = Field(description="Новый character_id (генерируется LLM или системой).")
    name: str = Field(description="Имя/алиас для создания (может стать canonical позже).")
    titles: list[str] = Field(default_factory=list, description="Титулы/роли, если прямо указаны.")
    reason_quote: str = Field(description="Короткая цитата из окна, почему это новый персонаж.")
    confidence: Confidence = Field(description="Уверенность.")


class AliasAddition(BaseModel):
    character_id: str
    alias: str
    reason_quote: str
    confidence: Confidence = Field(description="Уверенность.")


class TitleAddition(BaseModel):
    character_id: str
    title: str
    reason_quote: str
    confidence: Confidence = Field(description="Уверенность.")


class MergeEvent(BaseModel):
    from_character_id: str = Field(description="Слить из этого ID…")
    to_character_id: str = Field(description="…в этот ID (целевой).")
    reason_quote: str = Field(description="Короткая цитата-обоснование.")
    confidence: Confidence = Field(description="Уверенность.")


class CharacterActionResponse(BaseModel):
    """Diff actions от LLM для одного окна чтения."""

    new_characters: list[NewCharacter] = Field(default_factory=list)
    alias_additions: list[AliasAddition] = Field(default_factory=list)
    title_additions: list[TitleAddition] = Field(default_factory=list)
    merge_events: list[MergeEvent] = Field(default_factory=list)
    observed_character_ids: list[str] = Field(
        default_factory=list,
        description="Какие персонажи из текущего state явно присутствуют в окне.",
    )


class CharacterCleanupDecision(BaseModel):
    character_id: str
    is_background: bool = False
    is_active: bool = True
    is_mentioned_only: bool = False
    note: str | None = Field(default=None, description="Короткая причина/пояснение.")


class EditorCleanupResponse(BaseModel):
    decisions: list[CharacterCleanupDecision] = Field(default_factory=list)

