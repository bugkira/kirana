# src/kirana/fandom_wiki/document_snapshot_models.py
"""Модели снапшота документа для входа пайплайна (чанки, упоминания, сущности)."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field


class SnapshotMentionView(BaseModel):
    mention_id: UUID
    entity_text: str
    entity_type: str
    entity_id: UUID | None = None


class SnapshotEntityBrief(BaseModel):
    entity_id: UUID
    canonical_name: str
    entity_type: str
    aliases: list[str] | None = None


class SnapshotChunkWithMentions(BaseModel):
    chunk_id: UUID
    unit_id: UUID
    sequence_order_in_unit: int
    unit_reading_index: int
    text: str
    mentions: list[SnapshotMentionView] = Field(default_factory=list)


class DocumentWikiSnapshot(BaseModel):
    """Упорядоченные чанки с текстом из ES, упоминаниями и справочником сущностей."""

    processed_doc_id: UUID
    chunks: list[SnapshotChunkWithMentions] = Field(default_factory=list)
    entities: list[SnapshotEntityBrief] = Field(default_factory=list)

    def entity_map(self) -> dict[UUID, SnapshotEntityBrief]:
        return {e.entity_id: e for e in self.entities}
