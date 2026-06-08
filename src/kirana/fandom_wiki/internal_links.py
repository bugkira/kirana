# ruff: noqa: TCH001, TCH002 — LLM и схемы Kirana используются в рантайме
# src/kirana/fandom_wiki/internal_links.py
"""Внутренние [[ссылки]] в теле черновика при публикации: только ответ LLM (structured spans)."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.language_models import BaseLanguageModel

from kirana.config import settings
from kirana.fandom_wiki.llm.calls import _invoke_structured
from kirana.fandom_wiki.llm.linking_prompts import WIKI_INTERNAL_LINKING_SYSTEM
from kirana.fandom_wiki.llm_schemas import WikiInternalLinkingLLMResponse, WikiInternalLinkSpan
from kirana.fandom_wiki.schemas import ArticleSectionNode, FandomCharacterArticleDraft
from kirana.fandom_wiki.wiki_book_context import BookLinkContext

logger = logging.getLogger(__name__)


def _norm_wiki_title_for_compare(title: str) -> str:
    """Сравнение заголовков страницы: пробелы/подчёркивания, регистр."""
    return " ".join((title or "").replace("_", " ").split()).casefold()


def _wikilink_depth_at(text: str, idx: int) -> int:
    """Глубина вложенности [[ относительно позиции (0 = вне ссылок)."""
    before = text[:idx]
    depth = 0
    pos = 0
    while True:
        o = before.find("[[", pos)
        c = before.find("]]", pos)
        if o == -1 and c == -1:
            break
        if c == -1 or (o != -1 and o < c):
            depth += 1
            pos = o + 2
        else:
            depth = max(0, depth - 1)
            pos = c + 2
    return depth


def _span_under_wikilink(text: str, start: int, end: int) -> bool:
    return any(_wikilink_depth_at(text, i) > 0 for i in range(start, min(end, len(text))))


def _find_surface_outside_wikilinks(text: str, surface: str, start_at: int = 0) -> int:
    """Первое вхождение surface, начиная с start_at, целиком вне существующих [[...]]."""
    if not surface:
        return -1
    pos = max(0, start_at)
    lim = len(text) - len(surface)
    while pos <= lim:
        idx = text.find(surface, pos)
        if idx == -1:
            return -1
        end_idx = idx + len(surface)
        if not _span_under_wikilink(text, idx, end_idx):
            return idx
        pos = idx + 1
    return -1


def _apply_link_spans_one(  # noqa: PLR0912
    text: str,
    spans: list[WikiInternalLinkSpan],
    *,
    min_confidence: float,
    skip_target_norm: str | None = None,
) -> str:
    """Вставляет [[...]] по полю surface: первое подходящее вхождение после предыдущей вставки."""
    out = text
    cursor = 0
    for s in spans:
        if s.confidence < min_confidence:
            continue
        surface = s.surface if isinstance(s.surface, str) else ""
        if not surface:
            continue
        target = (s.target_wiki_title or "").strip()
        if not target:
            continue
        if skip_target_norm and _norm_wiki_title_for_compare(target) == skip_target_norm:
            continue
        idx = _find_surface_outside_wikilinks(out, surface, cursor)
        if idx == -1:
            continue
        slice_at = out[idx : idx + len(surface)]
        if slice_at != surface:
            continue
        s_norm = surface.replace("_", " ")
        t_norm = target.replace("_", " ")
        if surface == target or s_norm == t_norm:
            repl = f"[[{target}]]"
        else:
            repl = f"[[{target}|{surface}]]"
        out = out[:idx] + repl + out[idx + len(surface) :]
        cursor = idx + len(repl)
    return out


def _collect_segment_list(draft: FandomCharacterArticleDraft) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [("lead", draft.lead or "")]

    def walk(nodes: list[ArticleSectionNode]) -> None:
        for node in nodes:
            _sec_counter[0] += 1
            sid = f"sec_{_sec_counter[0]}"
            out.append((sid, node.body_md or ""))
            walk(node.children)

    _sec_counter = [0]
    walk(draft.sections)
    return out


def _apply_segments_to_draft(
    draft: FandomCharacterArticleDraft,
    updated: dict[str, str],
) -> FandomCharacterArticleDraft:
    d = draft.model_copy(deep=True)
    if "lead" in updated:
        d.lead = updated["lead"]
    counter = [0]

    def walk(nodes: list[ArticleSectionNode]) -> None:
        for node in nodes:
            counter[0] += 1
            sid = f"sec_{counter[0]}"
            if sid in updated:
                node.body_md = updated[sid]
            walk(node.children)

    walk(d.sections)
    return d


def build_linking_human_payload(
    book: BookLinkContext,
    segments: list[tuple[str, str]],
    *,
    current_wiki_title: str,
) -> str:
    targets = [
        {
            "wiki_title": c.wiki_title,
            "canonical_name": c.canonical_name,
            "disambig_hint": c.disambig_hint,
            "entity_id": str(c.entity_id),
        }
        for c in book.characters
    ]
    lines = [
        f"Текущая статья (заголовок вики, как при сохранении): «{current_wiki_title.strip()}».",
        "Не создавай ссылок на эту страницу: имя героя этой статьи в тексте не оборачивай в [[...]].",
        "",
        "Допустимые цели (JSON):\n" + json.dumps(targets, ensure_ascii=False, indent=2),
        "",
        "Сегменты (segment_id в ответе должен ТОЧНО совпадать с меткой вида lead или sec_N):",
    ]
    for sid, body in segments:
        lines.append(f"--- {sid} ---")
        lines.append(body)
    return "\n".join(lines)


async def link_draft_with_llm(
    draft: FandomCharacterArticleDraft,
    *,
    book: BookLinkContext,
    llm: BaseLanguageModel[Any],
    current_wiki_title: str,
    min_confidence: float | None = None,
) -> FandomCharacterArticleDraft:
    """Проставляет ссылки в лиде и body_md секций только по spans из LLM."""
    min_c = settings.mediawiki_linking_min_confidence if min_confidence is None else min_confidence
    skip_norm = _norm_wiki_title_for_compare(current_wiki_title)
    segments = _collect_segment_list(draft)
    human = build_linking_human_payload(
        book,
        segments,
        current_wiki_title=current_wiki_title,
    )
    out = await _invoke_structured(
        llm,
        WikiInternalLinkingLLMResponse,
        system=WIKI_INTERNAL_LINKING_SYSTEM,
        human=human,
        context="wiki_internal_linking",
    )
    by_seg: dict[str, list[WikiInternalLinkSpan]] = {}
    for link in out.links:
        by_seg.setdefault(link.segment_id, []).append(link)

    updated: dict[str, str] = {}
    for sid, body in segments:
        spans = by_seg.get(sid, [])
        updated[sid] = _apply_link_spans_one(
            body,
            spans,
            min_confidence=min_c,
            skip_target_norm=skip_norm,
        )

    return _apply_segments_to_draft(draft, updated)


def log_linking_telemetry(
    draft: FandomCharacterArticleDraft,
    *,
    book: BookLinkContext,
    resolved_titles: dict[str, str],
) -> None:
    """Структлог: сколько целей упомянуто и сколько получили маркер [[resolved_title."""
    parts: list[str] = []
    blob = "\n".join([draft.lead or "", *[s.body_md for s in draft.sections]])
    for c in book.characters:
        raw = c.wiki_title
        resolved = resolved_titles.get(raw, raw)
        if f"[[{resolved}" in blob or f"[[{resolved.replace(' ', '_')}" in blob:
            parts.append(resolved)
    logger.info(
        "wiki_link_telemetry processed_doc_id=%s targets_with_link_mark=%s book_characters=%s",
        book.processed_doc_id,
        len(parts),
        len(book.characters),
    )
