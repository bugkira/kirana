# src/kirana/fandom_wiki/mediawiki_publish.py
"""Публикация черновиков fandom_wiki в MediaWiki (общая логика для CLI и пайплайна)."""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from typing import TYPE_CHECKING, Any
from uuid import UUID  # noqa: TCH003

import httpx
from pydantic import ValidationError

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    FandomWikiRepository,
    NamedEntityMentionRepository,
    StructuralUnitRepository,
)
from kirana.fandom_wiki.chunk_reading_order import build_chunk_reading_index_by_chunk_id
from kirana.fandom_wiki.citation_markers import collect_chunk_ids_from_claims
from kirana.fandom_wiki.draft_payload import parse_draft_from_payload
from kirana.fandom_wiki.internal_links import link_draft_with_llm, log_linking_telemetry
from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm
from kirana.fandom_wiki.llm_schemas import MergedClaimsPackage
from kirana.fandom_wiki.wiki_book_context import load_book_link_context
from kirana.mediawiki.book_navbox import render_book_characters_nav_wikitext
from kirana.mediawiki.client import MediaWikiApiClient, MediaWikiApiError
from kirana.mediawiki.wikitext import draft_to_wikitext, sanitize_mediawiki_title

logger = logging.getLogger(__name__)


async def publish_fandom_wiki_drafts_to_mediawiki(  # noqa: C901, PLR0911, PLR0912, PLR0915
    *,
    session: AsyncSession,
    processed_doc_id: UUID | None = None,
    all_drafts: bool = False,
    entity_id: UUID | None = None,
    dry_run: bool = False,
    title_prefix: str | None = None,
) -> dict[str, Any]:
    """Публикует черновики из БД в MediaWiki.

    Ровно один из режимов: ``all_drafts=True`` (все документы) или ``processed_doc_id`` задан.

    Возвращает словарь со счётчиками и опционально ``fatal`` / ``linking_skipped`` при ошибке входа или LLM.
    """
    if not all_drafts and processed_doc_id is None:
        return {
            "published": 0,
            "skipped": 0,
            "fatal": "need_processed_doc_id_or_all_drafts",
        }

    wiki_repo = FandomWikiRepository(session=session)
    entity_repo = EntityRepository(session=session)
    ner_repo = NamedEntityMentionRepository(session=session)

    if all_drafts:
        rows = await wiki_repo.list_all_entity_drafts()
    else:
        rows = await wiki_repo.list_entity_drafts_for_document(
            processed_doc_id=processed_doc_id,  # type: ignore[arg-type]
        )

    if not rows:
        return {"published": 0, "skipped": 0, "fatal": "no_drafts"}

    rows_to_process = [r for r in rows if entity_id is None or r.entity_id == entity_id]
    if not rows_to_process:
        return {"published": 0, "skipped": 0, "fatal": "no_matching_entity"}

    prefix = (title_prefix if title_prefix is not None else settings.mediawiki_title_prefix) or ""

    by_doc: dict[UUID, list[Any]] = defaultdict(list)
    for row in rows_to_process:
        by_doc[row.processed_doc_id].append(row)

    linking_llm = None
    if settings.mediawiki_internal_links_on_publish:
        linking_llm = create_fandom_wiki_llm(phase="c")
        if linking_llm is None:
            return {
                "published": 0,
                "skipped": 0,
                "fatal": "linking_llm_unavailable",
            }

    client = MediaWikiApiClient(
        api_url=settings.mediawiki_api_url,
        username=settings.mediawiki_bot_user,
        password=settings.mediawiki_bot_password,
    )

    published = 0
    skipped = 0
    page_errors: list[str] = []

    es_client = ElasticsearchClient(
        hosts=settings.elasticsearch_hosts,
        api_key=settings.elasticsearch_api_key,
        username=settings.elasticsearch_username,
        password=settings.elasticsearch_password,
        verify_certs=settings.elasticsearch_verify_certs,
        ca_certs=settings.elasticsearch_ca_certs,
        timeout=settings.elasticsearch_timeout,
        max_retries=settings.elasticsearch_max_retries,
    )
    try:
        async with httpx.AsyncClient(timeout=client.timeout_sec) as http:
            if not dry_run:
                await client.login(http)

            for doc_id, doc_rows in sorted(by_doc.items(), key=lambda x: str(x[0])):
                book_ctx = await load_book_link_context(
                    processed_doc_id=doc_id,
                    entity_repo=entity_repo,
                    ner_repo=ner_repo,
                    wiki_repo=wiki_repo,
                    title_prefix=prefix,
                )
                chunk_repo = ChunkRepository(session=session)
                structural_repo = StructuralUnitRepository(session=session)
                chunk_reading_index_doc = await build_chunk_reading_index_by_chunk_id(
                    structural_unit_repo=structural_repo,
                    chunk_repo=chunk_repo,
                    processed_doc_id=doc_id,
                )
                titles = book_ctx.wiki_titles()
                resolved_map: dict[str, str] = {t: t for t in titles}
                if titles and not dry_run and settings.mediawiki_resolve_redirects_on_publish:
                    try:
                        batch = await client.resolve_titles(http, titles)
                        resolved_map = {k: v.canonical_title for k, v in batch.items()}
                    except MediaWikiApiError as e:
                        logger.warning("resolve_titles failed, using local titles: %s", e)

                for row in doc_rows:
                    draft = parse_draft_from_payload(row.payload)
                    if draft is None:
                        logger.warning(
                            "skip entity_id=%s: invalid draft in payload",
                            row.entity_id,
                        )
                        skipped += 1
                        continue

                    work = draft.model_copy(deep=True)
                    base = sanitize_mediawiki_title(work.character_title)
                    page_title = f"{prefix}{base}" if prefix else base
                    if settings.mediawiki_internal_links_on_publish:
                        work = await link_draft_with_llm(
                            work,
                            book=book_ctx,
                            llm=linking_llm,
                            current_wiki_title=page_title,
                        )
                        log_linking_telemetry(work, book=book_ctx, resolved_titles=resolved_map)

                    title = page_title

                    merged_row = await wiki_repo.get_entity_merged(
                        processed_doc_id=doc_id,
                        entity_id=row.entity_id,
                    )
                    citation_claims = None
                    chunk_text_by_id: dict[UUID, str] | None = None
                    if merged_row and merged_row.payload:
                        try:
                            pkg = MergedClaimsPackage.model_validate(merged_row.payload)
                            if pkg.claims:
                                citation_claims = pkg.claims
                        except ValidationError:
                            logger.warning(
                                "entity_merged payload invalid entity_id=%s, skip citations",
                                row.entity_id,
                                exc_info=True,
                            )
                    if citation_claims:
                        cid_list = collect_chunk_ids_from_claims(citation_claims)
                        if cid_list:
                            try:
                                chunk_text_by_id = await es_client.get_chunk_texts_bulk(
                                    chunk_ids=cid_list,
                                )
                            except DatabaseError:
                                logger.warning(
                                    "ES get_chunk_texts_bulk failed for publish entity_id=%s",
                                    row.entity_id,
                                    exc_info=True,
                                )
                                chunk_text_by_id = None

                    wikitext = draft_to_wikitext(
                        work,
                        infobox_format=settings.mediawiki_infobox_format,
                        infobox_float_right=settings.mediawiki_infobox_float_right,
                        citation_claims=citation_claims,
                        chunk_reading_index=chunk_reading_index_doc,
                        chunk_text_by_id=chunk_text_by_id,
                    )
                    if settings.mediawiki_notoc_on_publish:
                        wikitext = f"__NOTOC__{wikitext}"
                    if settings.mediawiki_navbox_on_publish:
                        nav = render_book_characters_nav_wikitext(
                            context=book_ctx,
                            current_entity_id=row.entity_id,
                            resolved_titles=resolved_map,
                        )
                        if nav:
                            wikitext = f"{wikitext}\n{nav}"

                    if dry_run:
                        print(  # noqa: T201
                            f"[dry-run] {title!r} ({len(wikitext)} символов wikitext)",
                            file=sys.stdout,
                        )
                        published += 1
                        continue
                    try:
                        await client.edit_page(
                            http,
                            title=title,
                            text=wikitext,
                            summary=(
                                "Kirana: fandom_wiki (инфобокс, ссылки/navbox, entity_id="
                                f"{row.entity_id})"
                            ),
                            bot=True,
                        )
                        try:
                            await client.purge_pages(http, titles=[title])
                        except MediaWikiApiError as pe:
                            logger.warning("purge после edit не удался (%s): %s", title, pe)
                        logger.info("MediaWiki OK %s", title)
                        published += 1
                    except MediaWikiApiError as e:
                        msg = f"{title}: {e}"
                        page_errors.append(msg)
                        logger.warning("MediaWiki FAIL %s", msg)
                        skipped += 1
    except MediaWikiApiError as e:
        logger.exception("MediaWiki publish aborted")
        return {
            "published": published,
            "skipped": skipped,
            "fatal": str(e),
            "page_errors": page_errors,
        }
    except Exception as e:
        logger.exception("MediaWiki publish unexpected error")
        return {
            "published": published,
            "skipped": skipped,
            "fatal": str(e),
            "page_errors": page_errors,
        }
    finally:
        await es_client.close()

    out: dict[str, Any] = {
        "published": published,
        "skipped": skipped,
        "page_errors": page_errors,
    }
    return out
