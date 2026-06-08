#!/usr/bin/env python3
"""Публикация главной страницы-хаба (Main Page) в локальную MediaWiki.

Вызывается автоматически после успешной публикации статей, если включено
``MEDIAWIKI_PUBLISH_HUB_AFTER_FANDOM_WIKI``. Для ручного обновления::

    poetry run python scripts/publish_hub_main_page.py --processed-doc-id <UUID>
    poetry run python scripts/publish_hub_main_page.py --processed-doc-id <UUID> --dry-run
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

from kirana.config import settings  # noqa: E402
from kirana.database.postgres.session import db_session_manager  # noqa: E402
from kirana.fandom_wiki.hub_main_page import publish_hub_main_page  # noqa: E402

logger = logging.getLogger(__name__)


async def main() -> int:
    p = argparse.ArgumentParser(description="Публикация главной страницы-хаба в MediaWiki")
    p.add_argument(
        "--processed-doc-id",
        required=True,
        help="UUID processed_documents.processed_doc_id",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Не вызывать API, только собрать wikitext",
    )
    args = p.parse_args()

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )

    async with db_session_manager.get_session() as session:
        out = await publish_hub_main_page(
            session=session,
            processed_doc_id=UUID(args.processed_doc_id),
            dry_run=args.dry_run,
        )
        await session.commit()

    if out.get("fatal") == "processed_document_not_found":
        print("ProcessedDocument не найден.", file=sys.stderr)
        return 1
    if not out.get("ok"):
        print(f"Ошибка: {out.get('fatal')}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(out.get("preview", ""))
    else:
        print(f"Готово: {out.get('page_title')} ({out.get('wikitext_len')} символов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
