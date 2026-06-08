from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import ahocorasick  # type: ignore[import-not-found]
import pymorphy3  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from uuid import UUID

    from kirana.processing.common.models import TextFragment
    from kirana.processing.steps.coreference_step import DocumentEntityRegistry

_WORD_CHARS_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё_]")


def _is_word_char(ch: str) -> bool:
    return bool(_WORD_CHARS_RE.match(ch))


def _valid_word_boundary(text: str, start: int, end: int) -> bool:
    """Проверяет, что совпадение стоит на границе слова (грубая эвристика)."""
    if start > 0 and _is_word_char(text[start - 1]):
        return False
    if end < len(text) and _is_word_char(text[end]):
        return False
    return True


@dataclass(frozen=True)
class SurfaceTarget:
    canonical_name: str
    entity_type: str
    kind: str  # alias | title | canonical


@dataclass(frozen=True)
class MentionHit:
    start: int
    end: int
    surface: str
    target: SurfaceTarget


def _max_munch_non_overlapping(hits: list[MentionHit]) -> list[MentionHit]:
    hits_sorted = sorted(hits, key=lambda h: (h.start, -(h.end - h.start)))
    out: list[MentionHit] = []
    last_end = -1
    for h in hits_sorted:
        if h.start < last_end:
            continue
        out.append(h)
        last_end = h.end
    return out


def _generate_forms_single_word(
    *,
    morph: pymorphy3.MorphAnalyzer,
    term: str,
    cap: int,
) -> set[str]:
    t = term.strip()
    if not t or " " in t or "-" in t:
        return set()
    parses = morph.parse(t)
    if not parses:
        return set()
    # Берём самый вероятный разбор
    p = parses[0]
    forms: set[str] = set()
    # нормальная форма + все формы лексемы
    forms.add(p.normal_form)
    for wf in p.lexeme:
        forms.add(wf.word)
        if len(forms) >= cap:
            break
    # исходная поверхность тоже полезна
    forms.add(t)
    return {f for f in forms if f and f.strip()}


def build_surface_map(  # noqa: C901
    *,
    entity_registry: DocumentEntityRegistry,
    morph_forms_cap: int = 30,
) -> dict[str, SurfaceTarget]:
    """Строит surface->target по канонам/алиасам/титулам."""
    morph = pymorphy3.MorphAnalyzer()
    surface_map: dict[str, SurfaceTarget] = {}

    def add_surface(
        *,
        canonical_name: str,
        entity_type: str,
        surface: str,
        kind: str,
    ) -> None:
        s = surface.strip()
        if not s:
            return
        key = s.casefold()
        # Если коллизия, оставляем первый (в будущем: disambiguation)
        surface_map.setdefault(
            key,
            SurfaceTarget(canonical_name=canonical_name, entity_type=entity_type, kind=kind),
        )

    for cn in entity_registry.list_all_canonical_names():
        meta = entity_registry.get_entity_metadata(cn)
        if meta is None:
            continue
        entity_type = meta.entity_type or "PERSON"

        add_surface(canonical_name=cn, entity_type=entity_type, surface=cn, kind="canonical")
        for a in getattr(meta, "aliases", []) or []:
            if isinstance(a, str):
                add_surface(canonical_name=cn, entity_type=entity_type, surface=a, kind="alias")
                for f in _generate_forms_single_word(morph=morph, term=a, cap=morph_forms_cap):
                    add_surface(canonical_name=cn, entity_type=entity_type, surface=f, kind="alias")

        for t in meta.titles or []:
            if isinstance(t, str):
                add_surface(canonical_name=cn, entity_type=entity_type, surface=t, kind="title")
                for f in _generate_forms_single_word(morph=morph, term=t, cap=morph_forms_cap):
                    add_surface(canonical_name=cn, entity_type=entity_type, surface=f, kind="title")

    return surface_map


def find_mentions_in_text(
    *,
    text: str,
    surface_map: dict[str, SurfaceTarget],
) -> list[MentionHit]:
    """Ищет вхождения всех surface форм в тексте через Aho-Corasick."""
    if not text or not surface_map:
        return []

    automaton = ahocorasick.Automaton()
    for surface_cf, target in surface_map.items():
        automaton.add_word(surface_cf, (surface_cf, target))
    automaton.make_automaton()

    hits: list[MentionHit] = []
    text_cf = text.casefold()
    for end_idx, (surface_cf, target) in automaton.iter(text_cf):
        start_idx = end_idx - len(surface_cf) + 1
        end = end_idx + 1
        if not _valid_word_boundary(text, start_idx, end):
            continue
        surface = text[start_idx:end]
        hits.append(MentionHit(start=start_idx, end=end, surface=surface, target=target))
    return _max_munch_non_overlapping(hits)


@dataclass(frozen=True)
class MatcherMention:
    chunk_id: UUID
    entity_text: str
    entity_type: str
    start_offset_in_chunk: int
    end_offset_in_chunk: int
    entity_id: UUID | None
    ner_model_used: str
    confidence_score: float


def match_dictionary_to_fragments(
    *,
    fragments: list[TextFragment],
    entity_registry: DocumentEntityRegistry,
    canonical_to_entity_id: dict[str, UUID],
    morph_forms_cap: int = 30,
    ner_model_used: str = "dictionary_matcher_v2",
    confidence_score: float = 0.99,
) -> list[MatcherMention]:
    surface_map = build_surface_map(entity_registry=entity_registry, morph_forms_cap=morph_forms_cap)
    out: list[MatcherMention] = []
    for frag in fragments:
        if not frag.chunk_db_id or not frag.text:
            continue
        hits = find_mentions_in_text(text=frag.text, surface_map=surface_map)
        for h in hits:
            eid = canonical_to_entity_id.get(h.target.canonical_name)
            out.append(
                MatcherMention(
                    chunk_id=frag.chunk_db_id,
                    entity_text=h.surface,
                    entity_type=h.target.entity_type,
                    start_offset_in_chunk=h.start,
                    end_offset_in_chunk=h.end,
                    entity_id=eid,
                    ner_model_used=ner_model_used,
                    confidence_score=confidence_score,
                ),
            )
    return out

