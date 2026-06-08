#!/usr/bin/env python3
"""Создаёт или обновляет Template:Kirana character infobox в MediaWiki из файла в репозитории.

Требуются те же переменные, что для публикации страниц (MEDIAWIKI_API_URL, бот).

Пример::

    poetry run python scripts/mediawiki_upload_kirana_infobox_template.py
    poetry run python scripts/mediawiki_upload_kirana_infobox_template.py --dry-run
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

import httpx

from kirana.config import settings
from kirana.mediawiki import MediaWikiApiClient, MediaWikiApiError

_TEMPLATE_TITLE = "Template:Kirana character infobox"
_DEFAULT_SOURCE = (
    _REPO_ROOT
    / "scripts/mediawiki_templates"
    / "Kirana_character_infobox.wikitext"
)


async def main() -> int:
    p = argparse.ArgumentParser(description="Загрузка шаблона Kirana character infobox в MediaWiki")
    p.add_argument(
        "--source",
        type=Path,
        default=_DEFAULT_SOURCE,
        help="Путь к .wikitext (по умолчанию из репозитория)",
    )
    p.add_argument("--dry-run", action="store_true", help="Только показать размер текста")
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
                summary="Kirana: синхронизация шаблона инфобокса из репозитория",
                bot=True,
            )
        except MediaWikiApiError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return 1
    print(f"OK {_TEMPLATE_TITLE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
