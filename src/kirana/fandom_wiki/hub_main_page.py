# src/kirana/fandom_wiki/hub_main_page.py
"""Сборка и публикация главной страницы-хаба (Main Page) в MediaWiki."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession

    from kirana.database.schemas import ProcessedDocumentRead

from kirana.config import settings
from kirana.database.postgres.repositories import (
    EntityRepository,
    FandomWikiRepository,
    NamedEntityMentionRepository,
    ProcessedDocumentRepository,
)
from kirana.fandom_wiki.draft_payload import parse_draft_from_payload
from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm
from kirana.fandom_wiki.wiki_book_context import (
    BookCharacterLinkTarget,
    _first_sentence,
    load_book_link_context,
)
from kirana.mediawiki.client import MediaWikiApiClient, MediaWikiApiError
from kirana.mediawiki.hub_wikitext import HubMainPagePayload, hub_main_page_wikitext

logger = logging.getLogger(__name__)

_WELCOME_SYSTEM = (
    "Ты помощник для автоматической фандом-вики по ОДНОЙ книге. "
    "Пиши только по-русски. 2–4 коротких предложения: приветствие, "
    "о чём вики (название произведения), при желании настроение текста. "
    "Не используй разметку вики, скобки [[ ]], HTML и списки. "
    "Не обещай объективность вселенной — это вики по одному произведению."
)


def _fallback_welcome(doc: ProcessedDocumentRead) -> str:
    title = (doc.title or "").strip() or "этому произведению"
    authors = [a.strip() for a in (doc.authors or []) if (a or "").strip()]
    auth = f" ({', '.join(authors)})" if authors else ""
    return (
        f"Добро пожаловать в вики, посвящённую «{title}»{auth}. "
        "Материалы собраны автоматически по тексту книги."
    )


async def _welcome_llm(doc: ProcessedDocumentRead) -> str | None:
    llm = create_fandom_wiki_llm(phase="c")
    if llm is None:
        return None
    title = (doc.title or "").strip() or "неизвестное произведение"
    authors = ", ".join(a.strip() for a in (doc.authors or []) if (a or "").strip())
    series = (doc.series_title or "").strip()
    meta_lines = [f"Название: {title}"]
    if authors:
        meta_lines.append(f"Авторы: {authors}")
    if series:
        meta_lines.append(f"Серия: {series}")
    user = "\n".join(meta_lines) + "\n\nНапиши вводный текст для главной страницы вики."
    try:
        msg = await llm.ainvoke(
            [
                SystemMessage(content=_WELCOME_SYSTEM),
                HumanMessage(content=user),
            ],
        )
    except Exception:
        logger.exception("hub_main_page: LLM welcome failed, using fallback")
        return None
    raw = getattr(msg, "content", None)
    text = raw.strip() if isinstance(raw, str) else str(raw).strip()
    text = re.sub(r"\[\[.*?\]\]", "", text)
    min_welcome_chars = 40
    if len(text) < min_welcome_chars:
        return None
    return text


async def build_hub_main_page_payload(  # noqa: C901, PLR0912
    *,
    session: AsyncSession,
    processed_doc_id: UUID,
    title_prefix: str | None = None,
) -> HubMainPagePayload | None:
    """Собирает payload хаба по документу и черновикам fandom_wiki. ``None`` — нет ProcessedDocument."""
    doc_repo = ProcessedDocumentRepository(session=session)
    doc = await doc_repo.get(processed_doc_id=processed_doc_id)
    if doc is None:
        return None

    prefix = (title_prefix if title_prefix is not None else settings.mediawiki_title_prefix) or ""

    wiki_repo = FandomWikiRepository(session=session)
    entity_repo = EntityRepository(session=session)
    ner_repo = NamedEntityMentionRepository(session=session)

    book_ctx = await load_book_link_context(
        processed_doc_id=processed_doc_id,
        entity_repo=entity_repo,
        ner_repo=ner_repo,
        wiki_repo=wiki_repo,
        title_prefix=prefix,
    )
    rows = await wiki_repo.list_entity_drafts_for_document(processed_doc_id=processed_doc_id)
    draft_entity_ids = {row.entity_id for row in rows}
    lead_by_entity: dict[UUID, str] = {}
    for row in rows:
        d = parse_draft_from_payload(row.payload)
        if d is not None and (d.lead or "").strip():
            lead_by_entity[row.entity_id] = d.lead.strip()

    welcome = await _welcome_llm(doc) or _fallback_welcome(doc)

    candidates = [
        c
        for c in book_ctx.characters
        if c.entity_id in draft_entity_ids and c.wiki_title.strip()
    ]
    if not candidates:
        candidates = [c for c in book_ctx.characters if c.wiki_title.strip()]

    spotlight: BookCharacterLinkTarget | None = None
    if candidates:
        spotlight = max(candidates, key=lambda c: (c.mention_count, c.wiki_title))

    spotlight_title = spotlight.wiki_title if spotlight else None
    spotlight_blurb = None
    if spotlight:
        lead = lead_by_entity.get(spotlight.entity_id, "")
        spotlight_blurb = _first_sentence(lead) if lead else (spotlight.disambig_hint or "")

    dyk_lines: list[str] = []
    if spotlight and candidates:
        others = [c for c in candidates if c.entity_id != spotlight.entity_id]
        others.sort(key=lambda c: (-c.mention_count, c.wiki_title.lower()))
        for c in others[:3]:
            lead = lead_by_entity.get(c.entity_id, "")
            frag = _first_sentence(lead) if lead else (c.disambig_hint or "")
            if not frag:
                continue
            wt = c.wiki_title.replace("|", "")
            dyk_lines.append(f"* [[{wt}]] — {frag}")

    nav = list(settings.mediawiki_hub_navigation_categories)
    if not nav:
        nav = [("Персонажи", "Персонажи")]

    return HubMainPagePayload(
        welcome_plain=welcome,
        spotlight_wiki_title=spotlight_title,
        spotlight_blurb_plain=spotlight_blurb or None,
        dyk_lines_wikitext=dyk_lines,
        navigation_category_items=nav,
        include_recent_changes_link=settings.mediawiki_hub_include_recent_changes_link,
        include_spoiler_notice=True,
    )


async def publish_hub_main_page(  # noqa: PLR0911
    *,
    session: AsyncSession,
    processed_doc_id: UUID,
    dry_run: bool = False,
    title_prefix: str | None = None,
) -> dict[str, Any]:
    """Публикует wikitext хаба в MediaWiki (страница из ``mediawiki_hub_page_title``)."""
    payload = await build_hub_main_page_payload(
        session=session,
        processed_doc_id=processed_doc_id,
        title_prefix=title_prefix,
    )
    if payload is None:
        return {"ok": False, "fatal": "processed_document_not_found"}

    text = hub_main_page_wikitext(payload)
    page_title = settings.mediawiki_hub_page_title.strip() or "Main Page"

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "page_title": page_title,
            "wikitext_len": len(text),
            "preview": text[:2000],
        }

    client = MediaWikiApiClient(
        api_url=settings.mediawiki_api_url,
        username=settings.mediawiki_bot_user,
        password=settings.mediawiki_bot_password,
    )
    try:
        async with httpx.AsyncClient(timeout=client.timeout_sec) as http:
            await client.login(http)
            await client.edit_page(
                http,
                title=page_title,
                text=text,
                summary="Kirana: hub main page (auto)",
                bot=True,
            )
            try:
                await client.purge_pages(http, titles=[page_title])
            except MediaWikiApiError as pe:
                logger.warning("hub purge failed (%s): %s", page_title, pe)
    except MediaWikiApiError as e:
        logger.exception("hub_main_page publish failed")
        return {"ok": False, "fatal": str(e), "page_title": page_title}
    except Exception as e:
        logger.exception("hub_main_page unexpected error")
        return {"ok": False, "fatal": str(e), "page_title": page_title}

    return {"ok": True, "page_title": page_title, "wikitext_len": len(text)}
