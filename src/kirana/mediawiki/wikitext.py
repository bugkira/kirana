# src/kirana/mediawiki/wikitext.py
"""Рендер FandomCharacterArticleDraft → wikitext (v0.1): инфобокс сверху справа, секции из словаря."""

from __future__ import annotations

import html
import re
from typing import Literal
from uuid import UUID  # noqa: TCH003

from kirana.fandom_wiki.citation_markers import (
    expand_cite_markers_in_draft,
    sources_section_wikitext,
)
from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    SourcedClaim,
)
from kirana.fandom_wiki.section_titles import root_section_sort_key, section_title_for_intent

# Символы, недопустимые в заголовках страниц MediaWiki
_TITLE_FORBIDDEN = frozenset("#<>[]|{}")

# Подчёркивание в начале/конце — зарезервировано в части пространств имён
_LEADING_TRAILING_UNDERSCORE = re.compile("^_+|_+$")

INFOBOX_TEMPLATE_NAME = "Kirana character infobox"

# Обёртка вокруг инфобокса: снижает риск «<table> внутри <p>» при склейке с лидом (см. expert_opinion_4.md).
INFOBOX_WRAPPER_CLASS = "kirana-infobox-wrap"


def _wrap_infobox_wikitext(inner: str) -> str:
    """Без переводов строк у границ div: иначе MediaWiki даёт цепочку пустых <p><br />."""
    return f'<div class="{INFOBOX_WRAPPER_CLASS}">{inner.strip()}</div>'

# slot_id (lower) → имя параметра шаблона (латиница)
_SLOT_TO_TEMPLATE_PARAM: dict[str, str] = {
    "age": "age",
    "gender": "gender",
    "alias": "alias",
    "height": "height",
    "hair": "hair",
    "eyes": "eyes",
    "skin": "skin",
    "species": "species",
    "born": "born",
    "occupation": "occupation",
    "job": "occupation",
    "role": "role",
    "appearance": "appearance",
    "residence": "residence",
    "home": "home",
    "relatives": "relatives",
    "family": "family",
    "weapon": "weapon",
    "fate": "fate",
    "loyalty": "loyalty",
    "abilities": "abilities",
    "creator": "creator",
    "turned": "turned",
    "first_appearance": "first_appearance",
    "появление": "first_appearance",
    "allies": "allies",
    "enemies": "enemies",
    "mentor": "mentor",
    "apprentice": "apprentice",
}


def sanitize_mediawiki_title(title: str, *, max_len: int = 240) -> str:
    """Упрощённая санитизация заголовка страницы (основное пространство)."""
    t = title.strip().replace("\n", " ").replace("\t", " ")
    t = "".join(c for c in t if c not in _TITLE_FORBIDDEN)
    t = _LEADING_TRAILING_UNDERSCORE.sub("", t)
    t = " ".join(t.split())
    if not t:
        return "Untitled"
    if len(t) > max_len:
        t = t[: max_len - 1].rstrip() + "…"
    return t


def _body_plain(md: str) -> str:
    """Текст раздела: защита строк от wiki-префиксов (списки и т.д.). Ссылки [[...]] не трогаем — публикация вставляет их осознанно."""
    s = (md or "").strip()
    if not s:
        return ""
    lines = s.splitlines()
    out: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("#", "*", ";", ":", "----")):
            out.append(" " + line)
        else:
            out.append(line)
    return "\n".join(out).strip()


def _sanitize_template_value(s: str) -> str:
    """Значение параметра шаблона: без переводов строк и символов, ломающих {{...}}."""
    v = (s or "").replace("\r", " ").replace("\n", " ")
    v = " ".join(v.split())
    v = v.replace("|", " · ").replace("}}", "⟩⟩")
    return v.strip()


def _collect_infobox_flat(ib: CharacterInfoboxDraft) -> dict[str, list[str]]:
    """Слияние строк инфобокса: один параметр шаблона — несколько значений через '; '."""
    acc: dict[str, list[str]] = {}
    for group in ib.groups:
        for row in group.rows:
            key = (row.slot_id or "").strip().lower()
            if not key:
                continue
            param = _SLOT_TO_TEMPLATE_PARAM.get(key, "")
            if not param:
                continue
            val = _sanitize_template_value(row.value_text)
            if not val:
                continue
            acc.setdefault(param, []).append(val)
    for row in ib.extra_rows:
        key = (row.slot_id or "").strip().lower()
        param = _SLOT_TO_TEMPLATE_PARAM.get(key, "")
        val = _sanitize_template_value(row.value_text)
        if not val:
            continue
        if param:
            acc.setdefault(param, []).append(val)
    return acc


def _extra_infobox_wikitext(ib: CharacterInfoboxDraft) -> str:
    """Слоты без маппинга в шаблон — одна ячейка colspan; без ``* `` (иначе MW ломает сетку таблицы)."""
    parts: list[str] = []
    for group in ib.groups:
        for row in group.rows:
            key = (row.slot_id or "").strip().lower()
            if not key or _SLOT_TO_TEMPLATE_PARAM.get(key):
                continue
            val = _body_plain(row.value_text)
            if val:
                parts.append(f"'''{key}''': {val}")
    for row in ib.extra_rows:
        key = (row.slot_id or "").strip().lower()
        if not key or _SLOT_TO_TEMPLATE_PARAM.get(key):
            continue
        val = _body_plain(row.value_text)
        if val:
            parts.append(f"'''{key}''': {val}")
    return "<br />".join(parts).strip()


def draft_infobox_to_template_invocation(
    ib: CharacterInfoboxDraft,
    *,
    float_right: bool = True,
) -> str:
    """{{Kirana character infobox|...}} без заголовка секции (не в TOC).

    Вызов **одной строкой** без ``\\n`` между параметрами: многострочный wikitext
    внутри ``<div class="kirana-infobox-wrap">`` на Vector 2022 давал десятки пустых
    ``<p><br />`` до таблицы (см. сравнение ревизий 23 vs 239).

    ``float_right=False`` добавляет ``|float=no`` — шаблон на вики должен поддерживать
    (см. Kirana_character_infobox.wikitext).
    """
    parts: list[str] = ["{{" + INFOBOX_TEMPLATE_NAME]
    if not float_right:
        parts.append("|float=no")
    title = _sanitize_template_value(ib.title)
    if title:
        parts.append(f"|title={title}")
    merged = _collect_infobox_flat(ib)
    for param in sorted(merged.keys()):
        joined = _sanitize_template_value("; ".join(merged[param]))
        if joined:
            parts.append(f"|{param}={joined}")
    if ib.image_primary_url:
        parts.append(f"|image_primary_url={_sanitize_template_value(ib.image_primary_url)}")
    extra = _extra_infobox_wikitext(ib)
    if extra:
        safe = _sanitize_template_value(extra)
        parts.append(f"|extra_lines={safe}")
    parts.append("}}")
    return "".join(parts)


def _wikitable_escape_cell(s: str) -> str:
    return (s or "").replace("|", "&#124;").replace("\n", "<br />")


def _infobox_embedded_cell_body(s: str) -> str:
    """Текст в HTML-ячейке инфобокса: переносы → br, HTML-метасимволы экранируются; [[вики]] остаются для парсера."""
    t = _body_plain(s or "")
    t = html.escape(t, quote=False)
    return t.replace("\n", "<br />")


def _render_infobox_embedded(ib: CharacterInfoboxDraft, *, float_right: bool = True) -> str:
    """HTML-инфобокс в стиле ранних ревизий: caption, clear:right, «Личные данные», простые th (как rev 23)."""
    if float_right:
        table_style = "float:right;clear:right;width:22em;font-size:88%;margin:0 0 1em 1em;"
    else:
        table_style = "float:none;clear:none;width:22em;font-size:88%;margin:0 0 1em 0;"
    parts: list[str] = [f'<table class="wikitable" style="{table_style}">']
    cap_title = html.escape(ib.title, quote=False) if (ib.title or "").strip() else "Персонаж"
    parts.append(f"<caption><b>{cap_title}</b></caption>")
    parts.append('<tr><th colspan="2" style="text-align:center;">Личные данные</th></tr>')
    for group in ib.groups:
        gh = (group.header_display or "").strip() or group.kind.replace("_", " ")
        if gh != "Личные данные":
            parts.append(
                f'<tr><th colspan="2" style="text-align:center;">{html.escape(gh, quote=False)}</th></tr>',
            )
        for row in group.rows:
            slot = html.escape(row.slot_id or "", quote=False)
            parts.append(
                f"<tr><th>{slot}</th><td>{_infobox_embedded_cell_body(row.value_text)}</td></tr>",
            )
    if ib.extra_rows:
        parts.append('<tr><th colspan="2" style="text-align:center;">Дополнительно</th></tr>')
        for row in ib.extra_rows:
            slot = html.escape(row.slot_id or "", quote=False)
            parts.append(f"<tr><th>{slot}</th><td>{_infobox_embedded_cell_body(row.value_text)}</td></tr>")
    if ib.image_primary_url:
        u = html.escape(ib.image_primary_url, quote=False)
        parts.append(f"<tr><th>image_primary_url</th><td>{u}</td></tr>")
    parts.append("</table>")
    return "".join(parts)


def _section_heading(node: ArticleSectionNode, depth: int, locale: str) -> str | None:
    if node.intent == "lead":
        return None
    title: str
    if depth == 0:
        if node.intent == "custom":
            h = (node.heading_display or "").strip()
            title = h or section_title_for_intent("custom", locale)
        else:
            title = section_title_for_intent(node.intent, locale)
    else:
        h = (node.heading_display or "").strip()
        title = h or section_title_for_intent(node.intent, locale)
    return title


def _render_section(node: ArticleSectionNode, depth: int, locale: str) -> str:
    if node.intent == "lead":
        body = _body_plain(node.body_md)
        child_chunks: list[str] = []
        for child in node.children:
            ct = _render_section(child, depth + 1, locale)
            if ct:
                child_chunks.append(ct)
        return "\n".join(x for x in [body, *child_chunks] if x).strip()
    level = min(2 + depth, 5)
    eq = "=" * level
    parts: list[str] = []
    heading = _section_heading(node, depth, locale)
    if heading:
        parts.append(f"{eq} {heading} {eq}")
    body = _body_plain(node.body_md)
    if body:
        parts.append(body)
    for child in node.children:
        child_text = _render_section(child, depth + 1, locale)
        if child_text:
            parts.append(child_text)
    return "\n".join(parts).strip()


InfoboxFormat = Literal["template", "embedded"]


def draft_to_wikitext(  # noqa: PLR0912
    draft: FandomCharacterArticleDraft,
    *,
    infobox_format: InfoboxFormat = "embedded",
    infobox_float_right: bool = True,
    sort_root_sections: bool = True,
    citation_claims: list[SourcedClaim] | None = None,
    chunk_reading_index: dict[UUID, int] | None = None,
    chunk_text_by_id: dict[UUID, str] | None = None,
) -> str:
    """Собирает wikitext: инфобокс первым (по умолчанию float:right вверху справа), затем лид и секции.

    Если заданы ``citation_claims`` и маркеры ``<!--CITE:...-->`` в лиде/секциях, они заменяются на
    теги ``<ref>``; при наличии хотя бы одной сноски в конец добавляется ``== Источники ==`` и
    ``<references />`` (расширение Cite в MediaWiki). Карта ``chunk_reading_index``: chunk_id →
    порядковый номер фрагмента (0-based); ``chunk_text_by_id`` — для пометки «цитата сверена».
    """
    work = draft
    append_sources = False
    if citation_claims:
        work, had_refs = expand_cite_markers_in_draft(
            draft,
            citation_claims,
            reading_index_by_chunk=chunk_reading_index or {},
            chunk_text_by_id=chunk_text_by_id,
        )
        append_sources = had_refs

    locale = work.locale or "ru"
    sections = list(work.sections)
    if sort_root_sections:
        sections = sorted(sections, key=lambda n: root_section_sort_key(n.intent))

    blocks: list[str] = []

    if work.infobox is not None:
        if infobox_format == "embedded":
            blocks.append(
                _wrap_infobox_wikitext(
                    _render_infobox_embedded(work.infobox, float_right=infobox_float_right),
                ),
            )
        else:
            blocks.append(
                _wrap_infobox_wikitext(
                    draft_infobox_to_template_invocation(
                        work.infobox,
                        float_right=infobox_float_right,
                    ),
                ),
            )

    lead = _body_plain(work.lead)
    if lead:
        blocks.append(lead)

    for sec in sections:
        s = _render_section(sec, 0, locale)
        if s:
            blocks.append(s)

    if append_sources:
        blocks.append(sources_section_wikitext())

    # Двойные переводы строк между блоками дают лишние пустые <p> у Vector рядом с HTML-инфобоксом.
    body = "\n".join(b for b in blocks if b).strip()
    if not body:
        body = "''(пустой черновик)''"
    return body
