from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage

from kirana.processing.common.llm_utils import invoke_llm
from kirana.processing.steps.character_extraction_v2.models import (
    CharacterActionResponse,
    CharacterStateDigest,
    EditorCleanupResponse,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel

    from kirana.processing.common.models import TextFragment

logger = logging.getLogger(__name__)


WINDOW_READER_PROMPT_TEMPLATE = """Ты читаешь художественный текст (окно книги) и ведёшь словарь персонажей.

Текущий словарь (active memory):
{state_digest}

Текст окна:
{window_text}

Правила:
1) Верни ТОЛЬКО изменения (diff): новые персонажи, новые алиасы, новые титулы, merge-озарения.
2) Не возвращай offsets/индексы. Вместо этого дай короткую `reason_quote` (1–2 предложения из окна).
3) Если сомневаешься — ставь confidence=low и избегай merge.
4) Не добавляй местоимения как алиасы.

Верни структурированный ответ согласно заданной схеме Pydantic.
"""


EDITOR_CLEANUP_PROMPT_TEMPLATE = """Ты редактор. Тебе дали словарь персонажей книги.

Задача: пометить фоновых/упоминаемых/активных персонажей.

Словарь (компактно):
{dictionary_compact}

Верни решения для каждого character_id.
"""


@dataclass
class CharacterRecord:
    character_id: str
    aliases: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    evidence_quotes: list[str] = field(default_factory=list)
    is_background: bool = False
    is_active: bool = True
    is_mentioned_only: bool = False
    observed_count: int = 0


@dataclass
class CharacterDictionary:
    characters: dict[str, CharacterRecord] = field(default_factory=dict)


def _dedup_append(lst: list[str], value: str) -> bool:
    v = value.strip()
    if not v:
        return False
    existing = {x.casefold().strip() for x in lst if x.strip()}
    if v.casefold() in existing:
        return False
    lst.append(v)
    return True


def make_state_digest(
    *,
    dictionary: CharacterDictionary,
    top_k: int,
    recency_ids: set[str],
) -> CharacterStateDigest:
    # Top-K по observed_count
    by_count = sorted(
        dictionary.characters.values(),
        key=lambda r: r.observed_count,
        reverse=True,
    )
    selected_ids = [r.character_id for r in by_count[:top_k]]
    for cid in sorted(recency_ids):
        if cid not in selected_ids:
            selected_ids.append(cid)

    entries: list[dict[str, Any]] = []
    for cid in selected_ids:
        r = dictionary.characters.get(cid)
        if r is None:
            continue
        entries.append(
            {
                "character_id": r.character_id,
                "top_aliases": r.aliases[:5],
                "top_titles": r.titles[:3],
                "hint": None,
            },
        )
    return CharacterStateDigest.model_validate({"characters": entries})


def apply_actions(  # noqa: C901, PLR0912
    *,
    dictionary: CharacterDictionary,
    actions: CharacterActionResponse,
) -> None:
    # New characters
    for nc in actions.new_characters:
        if nc.character_id not in dictionary.characters:
            dictionary.characters[nc.character_id] = CharacterRecord(character_id=nc.character_id)
        rec = dictionary.characters[nc.character_id]
        _dedup_append(rec.aliases, nc.name)
        for t in nc.titles:
            _dedup_append(rec.titles, t)
        _dedup_append(rec.evidence_quotes, nc.reason_quote)

    # Alias additions (idempotent)
    for aa in actions.alias_additions:
        rec = dictionary.characters.get(aa.character_id)
        if rec is None:
            # Допускаем: LLM сослалась на ID которого нет; пропускаем
            continue
        _dedup_append(rec.aliases, aa.alias)
        _dedup_append(rec.evidence_quotes, aa.reason_quote)

    # Title additions (idempotent)
    for ta in actions.title_additions:
        rec = dictionary.characters.get(ta.character_id)
        if rec is None:
            continue
        _dedup_append(rec.titles, ta.title)
        _dedup_append(rec.evidence_quotes, ta.reason_quote)

    # Merge events (итерация 1: применяем простым переносом алиасов/титулов)
    for me in actions.merge_events:
        if me.from_character_id == me.to_character_id:
            continue
        src = dictionary.characters.get(me.from_character_id)
        dst = dictionary.characters.get(me.to_character_id)
        if src is None or dst is None:
            continue
        for a in src.aliases:
            _dedup_append(dst.aliases, a)
        for t in src.titles:
            _dedup_append(dst.titles, t)
        _dedup_append(dst.evidence_quotes, me.reason_quote)
        # Удаляем src (можно оставить tombstone, но пока так)
        dictionary.characters.pop(me.from_character_id, None)

    # Observed counts
    for cid in actions.observed_character_ids:
        rec = dictionary.characters.get(cid)
        if rec is not None:
            rec.observed_count += 1


def iter_reading_windows(
    *,
    fragments: list[TextFragment],
    fragments_per_window: int,
    overlap: int,
) -> list[tuple[int, int, str]]:
    """Возвращает список окон (start_idx, end_idx, window_text) по fragments.

    Итерация 1: режем по количеству фрагментов, не по токенам.
    """
    if not fragments:
        return []
    step = max(1, fragments_per_window - overlap)
    windows: list[tuple[int, int, str]] = []
    i = 0
    while i < len(fragments):
        j = min(len(fragments), i + fragments_per_window)
        text = "\n\n".join(f.text for f in fragments[i:j] if f.text)
        windows.append((i, j, text))
        if j == len(fragments):
            break
        i += step
    return windows


async def _call_structured(
    llm: BaseLanguageModel[Any],
    schema: type[Any],
    prompt: str,
) -> Any:
    if hasattr(llm, "with_structured_output"):
        structured = llm.with_structured_output(schema)
        return await structured.ainvoke([HumanMessage(content=prompt)])
    # fallback: plain JSON
    raw = await invoke_llm(llm, prompt)
    return schema.model_validate_json(raw)


def _dictionary_compact_text(dictionary: CharacterDictionary) -> str:
    lines: list[str] = []
    for cid in sorted(dictionary.characters.keys()):
        r = dictionary.characters[cid]
        aliases = ", ".join(r.aliases[:6]) if r.aliases else "—"
        titles = ", ".join(r.titles[:4]) if r.titles else "—"
        lines.append(f"- {cid}: aliases=[{aliases}]; titles=[{titles}]")
    return "\n".join(lines) if lines else "(empty)"


async def build_character_dictionary_v2(  # noqa: C901, PLR0912
    *,
    fragments: list[TextFragment],
    context: Any,
    llm: BaseLanguageModel[Any] | None,
    fragments_per_window: int = 4,
    overlap: int = 1,
    state_top_k: int = 20,
    state_recency_windows: int = 3,
) -> CharacterDictionary | None:
    if not fragments or llm is None:
        return None
    if getattr(context, "processed_doc_id", None) is None:
        return None

    windows = iter_reading_windows(
        fragments=fragments,
        fragments_per_window=fragments_per_window,
        overlap=overlap,
    )
    if not windows:
        return None

    dictionary = CharacterDictionary()
    recent_window_character_ids: list[set[str]] = []

    for (start_idx, end_idx, window_text) in windows:
        if not window_text.strip():
            continue
        recency_ids: set[str] = set()
        for s in recent_window_character_ids[-state_recency_windows:]:
            recency_ids.update(s)

        state_digest = make_state_digest(
            dictionary=dictionary,
            top_k=state_top_k,
            recency_ids=recency_ids,
        )
        prompt = WINDOW_READER_PROMPT_TEMPLATE.format(
            state_digest=state_digest.model_dump_json(ensure_ascii=False),
            window_text=window_text,
        )

        try:
            actions = await _call_structured(llm, CharacterActionResponse, prompt)
            actions = CharacterActionResponse.model_validate(actions)
        except Exception:
            logger.exception("Character v2: failed window %s:%s", start_idx, end_idx)
            continue

        apply_actions(dictionary=dictionary, actions=actions)

        observed_set = set(actions.observed_character_ids)
        for nc in actions.new_characters:
            observed_set.add(nc.character_id)
        recent_window_character_ids.append(observed_set)

    # Phase 2: cleanup editor
    try:
        editor_prompt = EDITOR_CLEANUP_PROMPT_TEMPLATE.format(
            dictionary_compact=_dictionary_compact_text(dictionary),
        )
        cleanup = await _call_structured(llm, EditorCleanupResponse, editor_prompt)
        cleanup = EditorCleanupResponse.model_validate(cleanup)
        for d in cleanup.decisions:
            r = dictionary.characters.get(d.character_id)
            if r is None:
                continue
            r.is_background = d.is_background
            r.is_active = d.is_active
            r.is_mentioned_only = d.is_mentioned_only
            if d.note:
                _dedup_append(r.evidence_quotes, d.note)
    except Exception:
        logger.exception("Character v2: editor cleanup failed")

    return dictionary

