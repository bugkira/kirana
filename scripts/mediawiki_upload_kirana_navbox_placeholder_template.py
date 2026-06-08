#!/usr/bin/env python3
"""Загружает заглушку Template:Kirana book characters nav (документация в вики).

Список персонажей в статьях вставляет Kirana в виде wikitable; шаблон опционален.

    poetry run python scripts/mediawiki_upload_kirana_navbox_placeholder_template.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import httpx  # noqa: E402
from kirana.config import settings  # noqa: E402
from kirana.mediawiki import MediaWikiApiClient, MediaWikiApiError  # noqa: E402

_TEMPLATE_TITLE = "Template:Kirana book characters nav"
_DEFAULT_SOURCE = (
    _REPO_ROOT
    / "scripts/mediawiki_templates"
    / "Kirana_book_characters_nav.wikitext"
)


async def main() -> int:
    p = argparse.ArgumentParser(description="Загрузка заглушки navbox Kirana в MediaWiki")
    p.add_argument("--source", type=Path, default=_DEFAULT_SOURCE, help="Путь к .wikitext")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    path: Path = args.source
    if not path.is_file():
        print(f"Нет файла: {path}", file=sys.stderr)
        return 1
    wikitext = path.read_text(encoding="utf-8")
    if args.dry_run:
        print(f"[dry-run] {_TEMPLATE_TITLE!r}, {len(wikitext)} символов")
        return 0
    client = MediaWikiApiClient(
        api_url=settings.mediawiki_api_url,
        username=settings.mediawiki_bot_user,
        password=settings.mediawiki_bot_password,
    )
    async with httpx.AsyncClient(timeout=client.timeout_sec) as http:
        await client.login(http)
        try:
            await client.edit_page(
                http,
                title=_TEMPLATE_TITLE,
                text=wikitext,
                summary="Kirana: заглушка navbox (документация)",
                bot=True,
            )
        except MediaWikiApiError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return 1
    print(f"OK {_TEMPLATE_TITLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
