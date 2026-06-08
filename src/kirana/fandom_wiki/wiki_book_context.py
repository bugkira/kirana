# ruff: noqa: TCH001, TCH003
# src/kirana/fandom_wiki/wiki_book_context.py
"""Контекст книги для внутренних ссылок и navbox: сущности, wiki-заголовки, алиасы, конфликты имён."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from kirana.config import settings
from kirana.database.postgres.repositories import (
    EntityRepository,
    FandomWikiRepository,
    NamedEntityMentionRepository,
)

# Минимальная длина алиаса для ключа омонимии (короче — игнорируем, см. NER-поверхности).
_MIN_ALIAS_LEN_CONFLICT = 4


def _first_sentence(text: str, *, max_len: int = 280) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    for sep in ".!?\n":
        if sep in t:
            idx = t.find(sep)
            frag = t[: idx + 1].strip()
            if frag:
                t = frag
                break
    if len(t) > max_len:
        return t[: max_len - 1].rstrip() + "…"
    return t


def _parse_draft_lead(payload: dict[str, Any] | None) -> tuple[str, str]:
    """Возвращает (character_title, lead) из payload fandom_wiki_entity_drafts."""
    if not payload or not isinstance(payload, dict):
        return "", ""
    raw = payload.get("draft")
    if not isinstance(raw, dict):
        return "", ""
    title = str(raw.get("character_title") or "").strip()
    lead = str(raw.get("lead") or "").strip()
    return title, lead


@dataclass
class BookCharacterLinkTarget:
    """Один персонаж (или сущность wiki-страницы) в контексте книги."""

    entity_id: UUID
    canonical_name: str
    entity_type: str
    wiki_title: str
    aliases: list[str] = field(default_factory=list)
    disambig_hint: str = ""
    mention_count: int = 0


@dataclass
class BookLinkContext:
    """Все цели ссылок для документа + группы омонимии (для LLM)."""

    processed_doc_id: UUID
    title_prefix: str
    characters: list[BookCharacterLinkTarget] = field(default_factory=list)
    """Группы entity_id, для которых один и тот же алиас (после lower) относится к нескольким лицам."""
    alias_conflict_groups: list[list[UUID]] = field(default_factory=list)

    def by_entity_id(self) -> dict[UUID, BookCharacterLinkTarget]:
        return {c.entity_id: c for c in self.characters}

    def wiki_titles(self) -> list[str]:
        return [c.wiki_title for c in self.characters]


def _collect_alias_keys(alias: str) -> list[str]:
    """Короткие формы не участвуют в группах омонимии (избегаем шума от NER-поверхностей)."""
    a = alias.strip()
    if len(a) < _MIN_ALIAS_LEN_CONFLICT:
        return []
    return [a.lower()]


def _build_conflict_groups(targets: list[BookCharacterLinkTarget]) -> list[list[UUID]]:
    key_to_entities: dict[str, list[UUID]] = {}
    for t in targets:
        seen_keys: set[str] = set()
        for al in t.aliases:
            for key in _collect_alias_keys(al):
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                key_to_entities.setdefault(key, []).append(t.entity_id)
    groups: list[list[UUID]] = []
    for eids in key_to_entities.values():
        uniq = list(dict.fromkeys(eids))
        if len(uniq) > 1:
            groups.append(uniq)
    return groups


async def load_book_link_context(
    *,
    processed_doc_id: UUID,
    entity_repo: EntityRepository,
    ner_repo: NamedEntityMentionRepository,
    wiki_repo: FandomWikiRepository,
    title_prefix: str = "",
    entity_types: list[str] | None = None,
) -> BookLinkContext:
    """Загружает сущности документа, черновики (лид для disambig), считает упоминания NER."""
    from kirana.mediawiki.wikitext import sanitize_mediawiki_title

    types_filter = entity_types if entity_types is not None else list(settings.fandom_wiki_entity_types)
    types_set = set(types_filter)

    entities = await entity_repo.list_by_document(processed_doc_id=processed_doc_id)

    rows = await wiki_repo.list_entity_drafts_for_document(processed_doc_id=processed_doc_id)
    draft_entity_ids = {row.entity_id for row in rows}
    draft_by_entity: dict[UUID, dict[str, Any]] = {}
    for row in rows:
        if row.payload and isinstance(row.payload, dict):
            draft_by_entity[row.entity_id] = row.payload

    mentions = await ner_repo.list_by_document(processed_doc_id=processed_doc_id)
    mention_counts: dict[UUID, int] = {}
    surfaces_by_entity: dict[UUID, list[str]] = {}
    for m in mentions:
        if m.entity_id is None:
            continue
        mention_counts[m.entity_id] = mention_counts.get(m.entity_id, 0) + 1
        surf = (m.entity_text or "").strip()
        if surf:
            bucket = surfaces_by_entity.setdefault(m.entity_id, [])
            if surf not in bucket:
                bucket.append(surf)

    # Тип в PG может быть PERSON и т.д., а fandom_wiki_entity_types — «персонаж»: не отфильтровывать
    # до merge с черновиками, иначе список целей ссылок/navbox остаётся пустым.
    entities = [
        e
        for e in entities
        if e.entity_type in types_set or e.entity_id in draft_entity_ids
    ]

    prefix = (title_prefix or "").strip()
    characters: list[BookCharacterLinkTarget] = []

    for ent in entities:
        payload = draft_by_entity.get(ent.entity_id)
        ch_title, lead = _parse_draft_lead(payload)
        display = ch_title or ent.canonical_name
        base = sanitize_mediawiki_title(display)
        wiki_title = f"{prefix}{base}" if prefix else base

        aliases_set: list[str] = []
        for a in [
            ent.canonical_name,
            *list(ent.aliases or []),
            *surfaces_by_entity.get(ent.entity_id, []),
        ]:
            s = (a or "").strip()
            if s and s not in aliases_set:
                aliases_set.append(s)

        hint = _first_sentence(lead) if lead else ""
        if not hint:
            hint = f"«{ent.canonical_name}», тип: {ent.entity_type}"

        characters.append(
            BookCharacterLinkTarget(
                entity_id=ent.entity_id,
                canonical_name=ent.canonical_name,
                entity_type=ent.entity_type,
                wiki_title=wiki_title,
                aliases=aliases_set,
                disambig_hint=hint,
                mention_count=mention_counts.get(ent.entity_id, 0),
            ),
        )

    characters.sort(key=lambda c: c.wiki_title.lower())
    conflicts = _build_conflict_groups(characters)

    return BookLinkContext(
        processed_doc_id=processed_doc_id,
        title_prefix=prefix,
        characters=characters,
        alias_conflict_groups=conflicts,
    )
