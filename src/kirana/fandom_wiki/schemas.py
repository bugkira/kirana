# src/kirana/fandom_wiki/schemas.py
"""Формальные Pydantic-схемы черновика фандом-статьи о персонаже и утверждений с прованансом."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

FANDOM_WIKI_SCHEMA_VERSION = "1"

SectionIntent = Literal[
    "lead",
    "biography",
    "personality",
    "appearance",
    "relationships",
    "abilities",
    "canon_in_books",
    "etymology",
    "meta",
    "trivia",
    "gallery",
    "references",
    "custom",
]

InfoboxGroupKind = Literal[
    "identity_bio",
    "physical",
    "family",
    "social",
    "affiliation",
    "special",
    "canon_placement",
    "ungrouped",
]


class InfoboxRow(BaseModel):
    """Одна ячейка инфобокса: машинный слот и текст значения."""

    slot_id: str
    value_text: str = Field(
        ...,
        description=(
            "v0.1: скалярная строка (wikitext/Markdown), человекочитаемо; "
            "не структура для Cargo/SQL (v1+)."
        ),
    )


class InfoboxGroup(BaseModel):
    """Логический блок полей инфобокса."""

    kind: InfoboxGroupKind
    header_display: str | None = None
    rows: list[InfoboxRow] = Field(default_factory=list)


class CharacterInfoboxDraft(BaseModel):
    """Инфобокс персонажа в виде данных (без HTML)."""

    title: str
    groups: list[InfoboxGroup] = Field(default_factory=list)
    extra_rows: list[InfoboxRow] = Field(
        default_factory=list,
        description="Слоты вне стандартных групп (расширения мира)",
    )
    image_primary_url: str | None = None


class ArticleSectionNode(BaseModel):
    """Узел дерева разделов тела статьи; лид задаётся отдельно на уровне черновика."""

    intent: SectionIntent
    heading_display: str | None = None
    body_md: str = ""
    children: list[ArticleSectionNode] = Field(default_factory=list)


class FandomCharacterArticleDraft(BaseModel):
    """Черновик статьи о персонаже для хранения и обмена (см. specs/fandom_wiki_build_character_model)."""

    schema_version: str = FANDOM_WIKI_SCHEMA_VERSION
    locale: str = "ru"
    character_title: str
    lead: str = ""
    sections: list[ArticleSectionNode] = Field(default_factory=list)
    infobox: CharacterInfoboxDraft | None = None
    entity_id: UUID | None = None
    processed_doc_id: UUID | None = None


class SourcedClaim(BaseModel):
    """Утверждение из книги с привязкой к чанкам (замена жёстких «атомов» wiki_generation)."""

    text: str
    evidence_chunk_ids: list[UUID] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(
        default_factory=list,
        description=(
            "Дословные цитаты из чанка, подтверждающие text (подстроки оригинала); "
            "Phase B переносит из evidence_quote фактов, Phase C опирается на них при формулировках"
        ),
    )
    section_intent: SectionIntent | None = Field(
        None,
        description="Куда отнести смысл при сборке статьи",
    )
    infobox_slot_id: str | None = Field(
        None,
        description="Если факт кладётся в конкретный слот инфобокса",
    )
    note: str | None = Field(None, description="Противоречие, неуверенность")
