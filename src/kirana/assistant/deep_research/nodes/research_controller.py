from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from kirana.assistant.deep_research.schemas import ResearchControllerDecision, ResearchState
from kirana.assistant.deep_research.tools.pattern_search import extract_search_patterns

logger = logging.getLogger(__name__)

_MAX_NOTEBOOK_ENTRIES = 8
_MAX_EXCERPT_CHARS = 900
_MAX_NEXT_PATTERNS = 8
_COMMON_RU_SUFFIXES = (
    "ами",
    "ями",
    "ого",
    "ему",
    "ыми",
    "ими",
    "ов",
    "ев",
    "ам",
    "ям",
    "ом",
    "ем",
    "ой",
    "ей",
    "ах",
    "ях",
    "а",
    "я",
    "у",
    "ю",
    "ы",
    "и",
    "е",
)
_BLOCKED_PATTERN_KEYS = {
    "каки",
    "каков",
    "каково",
    "кто",
    "что",
    "где",
    "когда",
    "термин",
    "персонаж",
    "персонажи",
    "нет",
    "роль",
    "роли",
}

_SYSTEM = (
    "Ты внутренний контроллер исследовательского поиска по художественному тексту. "
    "Не составляй длинный DAG и не рассуждай вслух. По текущему блокноту реши: уже достаточно "
    "для хорошего ответа или нужно сделать следующий grep/read. Верни только JSON."
)


def _json_from_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    data = json.loads(cleaned)
    return data if isinstance(data, dict) else {}


def _pattern_key(pattern: str) -> str:
    key = pattern.casefold().replace("ё", "е").strip(" ?!.,;:«»\"'")
    for suffix in _COMMON_RU_SUFFIXES:
        if len(key) > len(suffix) + 4 and key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def _render_state(state: ResearchState) -> str:
    entries = [
        {
            "entry_id": entry.entry_id,
            "title": entry.title,
            "patterns": entry.patterns,
            "notes": entry.notes,
            "excerpt": (entry.text_excerpt or "")[:_MAX_EXCERPT_CHARS],
        }
        for entry in state.research_notebook[:_MAX_NOTEBOOK_ENTRIES]
    ]
    return json.dumps(
        {
            "question": state.cleaned_query or state.user_query,
            "tried_patterns": sorted({hit.pattern for hit in state.pattern_hits}),
            "clusters_count": len(state.corpus_clusters),
            "notebook": entries,
            "previous_decisions": [d.model_dump(mode="json") for d in state.research_decisions[-3:]],
        },
        ensure_ascii=False,
    )


def _fallback_decision(state: ResearchState, *, round_index: int) -> ResearchControllerDecision:
    tried = {_pattern_key(hit.pattern) for hit in state.pattern_hits}
    text = "\n".join(entry.text_excerpt or "" for entry in state.research_notebook[:_MAX_NOTEBOOK_ENTRIES])
    candidates = extract_search_patterns(text)
    next_patterns = [
        pattern
        for pattern in candidates
        if _pattern_key(pattern) not in tried
    ][:_MAX_NEXT_PATTERNS]
    return ResearchControllerDecision(
        round_index=round_index,
        understanding="Автоматический fallback: первичные кластеры прочитаны, новые паттерны извлечены из текста.",
        open_questions=[] if not next_patterns else ["Проверить новые сущности и роли, найденные в прочитанных сценах."],
        next_patterns=next_patterns,
        is_sufficient=not next_patterns and bool(state.research_notebook),
        stop_reason="no_new_patterns" if not next_patterns else None,
    )


async def decide_next_research_step(
    *,
    state: ResearchState,
    llm: Any | None,
    round_index: int,
) -> ResearchControllerDecision:
    if llm is None:
        return _fallback_decision(state, round_index=round_index)

    prompt = (
        "Текущее состояние исследования:\n"
        f"{_render_state(state)}\n\n"
        "Верни JSON объекта ResearchControllerDecision с полями:\n"
        "- round_index: целое\n"
        "- understanding: кратко что уже понятно\n"
        "- known_facts: список кратких фактов\n"
        "- open_questions: что ещё неясно\n"
        "- next_patterns: 0-8 новых grep-паттернов/aliases для следующего поиска, не повторяй tried_patterns\n"
        "- read_cluster_ids: id уже найденных кластеров, которые важно перечитать/оставить в контексте\n"
        "- is_sufficient: true, если уже можно отвечать хорошо\n"
        "- stop_reason: строка или null\n"
        "Не добавляй markdown."
    )
    try:
        out = await llm.ainvoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        content = getattr(out, "content", None)
        if not isinstance(content, str):
            content = str(out)
        data = _json_from_text(content)
        data["round_index"] = round_index
        decision = ResearchControllerDecision.model_validate(data)
    except (AttributeError, json.JSONDecodeError, ValidationError, TypeError, RuntimeError, OSError) as e:
        logger.warning("Research controller failed, using fallback: %s", e)
        decision = _fallback_decision(state, round_index=round_index)

    tried = {_pattern_key(hit.pattern) for hit in state.pattern_hits}
    next_patterns = []
    controller_text = " ".join([decision.understanding, *decision.known_facts, *decision.open_questions])
    candidates = [*decision.next_patterns, *extract_search_patterns(controller_text)]
    seen_next: set[str] = set()
    for pattern in candidates:
        key = _pattern_key(pattern)
        if not key or key in tried or key in _BLOCKED_PATTERN_KEYS:
            continue
        if key in seen_next:
            continue
        seen_next.add(key)
        next_patterns.append(pattern.strip())
        if len(next_patterns) >= _MAX_NEXT_PATTERNS:
            break
    return decision.model_copy(update={"next_patterns": next_patterns})
