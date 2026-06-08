#!/usr/bin/env python3
"""Публикация черновиков fandom_wiki (персонажи) в локальную MediaWiki через Action API.

Пример::

    poetry run python scripts/publish_fandom_wiki_to_mediawiki.py --processed-doc-id <UUID>
    poetry run python scripts/publish_fandom_wiki_to_mediawiki.py --all-drafts
    poetry run python scripts/publish_fandom_wiki_to_mediawiki.py --processed-doc-id <UUID> --dry-run

После прогона ``run_fandom_wiki.py`` публикация по умолчанию выполняется **автоматически** из пайплайна
(``MEDIAWIKI_PUBLISH_AFTER_FANDOM_WIKI``); этот скрипт нужен для ручной повторной выгрузки без Phase A/B/C.
Для «залить всё разом» (черновики + stand + опционально шаблоны) см. ``scripts/wiki_sync.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from uuid import UUID

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kirana.config import settings
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.mediawiki_publish import publish_fandom_wiki_drafts_to_mediawiki

logger = logging.getLogger(__name__)


async def main() -> int:  # noqa: PLR0911
    p = argparse.ArgumentParser(description="Публикация fandom_wiki черновиков в MediaWiki")
    p.add_argument(
        "--processed-doc-id",
        default=None,
        help="UUID processed_documents.processed_doc_id (если не задан --all-drafts)",
    )
    p.add_argument(
        "--all-drafts",
        action="store_true",
        help="Опубликовать все черновики из БД (все документы), с новым рендером wikitext",
    )
    p.add_argument(
        "--entity-id",
        default=None,
        help="Опционально только одна сущность (UUID)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Не вызывать API, только печать заголовков и размеров текста",
    )
    p.add_argument(
        "--prefix",
        default=None,
        help="Префикс заголовка (иначе из MEDIAWIKI_TITLE_PREFIX / settings)",
    )
    args = p.parse_args()
    has_doc_id = args.processed_doc_id is not None
    if args.all_drafts and has_doc_id:
        p.error("Нельзя указывать одновременно --all-drafts и --processed-doc-id")
    if not args.all_drafts and not has_doc_id:
        p.error("Нужен --processed-doc-id <UUID> или флаг --all-drafts")
    entity_filter: UUID | None = UUID(args.entity_id) if args.entity_id else None

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )

    async with db_session_manager.get_session() as session:
        out = await publish_fandom_wiki_drafts_to_mediawiki(
            session=session,
            processed_doc_id=UUID(args.processed_doc_id) if args.processed_doc_id else None,
            all_drafts=args.all_drafts,
            entity_id=entity_filter,
            dry_run=args.dry_run,
            title_prefix=args.prefix,
        )
        await session.commit()

    fatal = out.get("fatal")
    if fatal == "no_drafts":
        print("Нет черновиков fandom_wiki в БД.", file=sys.stderr)
        return 1
    if fatal == "no_matching_entity":
        print("Ни одна строка не подходит под --entity-id.", file=sys.stderr)
        return 1
    if fatal == "linking_llm_unavailable":
        print(
            "Ошибка: mediawiki_internal_links_on_publish=true, но LLM для phase=c не создан. "
            "Выключите MEDIAWIKI_INTERNAL_LINKS_ON_PUBLISH=false или почините LLM.",
            file=sys.stderr,
        )
        return 1
    if fatal and fatal not in ("no_drafts", "no_matching_entity"):
        print(f"Ошибка публикации: {fatal}", file=sys.stderr)
        return 1

    published = int(out.get("published") or 0)
    skipped = int(out.get("skipped") or 0)
    print(f"Готово: опубликовано/просмотрено {published}, пропущено {skipped}")
    return 0 if skipped == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
