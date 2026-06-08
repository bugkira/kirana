# src/kirana/mediawiki/hub_wikitext.py
"""Рендер главной страницы-хаба (fandom_wiki) в wikitext без логики БД."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HubMainPagePayload:
    """Содержимое хаба: тексты приветствия/анонсов — plain; в рендере оборачиваются в nowiki."""

    welcome_plain: str
    spotlight_wiki_title: str | None = None
    spotlight_blurb_plain: str | None = None
    dyk_lines_wikitext: list[str] = field(default_factory=list)
    """Готовые строки списка (уже с ''[[ссылками]]'' и текстом)."""
    navigation_category_items: list[tuple[str, str]] = field(
        default_factory=lambda: [("Персонажи", "Персонажи")],
    )
    """Пары (подпись ссылки, имя категории без префикса Category:)."""
    include_recent_changes_link: bool = True
    include_spoiler_notice: bool = True


def _nowiki_block(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    return f"<nowiki>{t}</nowiki>"


def hub_main_page_wikitext(payload: HubMainPagePayload) -> str:  # noqa: C901, PLR0912
    """Собирает полный wikitext главной страницы (русские заголовки)."""
    parts: list[str] = []

    if payload.include_spoiler_notice:
        parts.append(
            '{| class="wikitable kirana-hub-notice" style="width:100%; background:#fff8e6;"\n'
            "|-\n"
            "| '''Внимание.''' "
            "Статьи этой вики могут раскрывать сюжетные повороты и исходы событий. "
            "Читайте на свой страх и риск.\n"
            "|}\n",
        )

    welcome = _nowiki_block(payload.welcome_plain)
    if welcome:
        parts.append("== Добро пожаловать ==\n")
        parts.append(f"{welcome}\n\n")

    if payload.spotlight_wiki_title:
        parts.append("== В центре внимания ==\n")
        title = payload.spotlight_wiki_title.strip()
        parts.append(f"[[{title}]]\n\n")
        blurb = _nowiki_block(payload.spotlight_blurb_plain or "")
        if blurb:
            parts.append(f"{blurb}\n\n")

    if payload.dyk_lines_wikitext:
        parts.append("== Знаете ли… ==\n")
        for line in payload.dyk_lines_wikitext:
            ln = line.strip()
            if ln:
                parts.append(f"{ln}\n")
        parts.append("\n")

    parts.append(
        "[[:Special:Random|Случайная статья]]\n\n",
    )

    parts.append("== Навигация ==\n")
    for label, cat_name in payload.navigation_category_items:
        c = cat_name.replace("_", " ").strip()
        if not c:
            continue
        parts.append(f"* [[Category:{c}|{label}]]\n")
    parts.append("\n")

    if payload.include_recent_changes_link:
        parts.append(
            "'''Свежие правки:''' [[Special:RecentChanges|список последних изменений]].\n",
        )

    return "".join(parts).strip() + "\n"
