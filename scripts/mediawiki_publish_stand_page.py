#!/usr/bin/env python3
"""Создаёт или обновляет произвольную страницу MediaWiki из .wikitext в репозитории.

Использует те же переменные окружения, что публикация fandom_wiki
(``MEDIAWIKI_API_URL``, ``MEDIAWIKI_BOT_USER``, ``MEDIAWIKI_BOT_PASSWORD``).

Пример::

    poetry run python scripts/mediawiki_publish_stand_page.py --dry-run
    poetry run python scripts/mediawiki_publish_stand_page.py \\
        --title "Kirana: Deep Research — проверка на «Пиковой даме»"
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

_DEFAULT_SOURCE = (
    _REPO_ROOT / "scripts/mediawiki_pages/kirana_deep_research_smoke_pikovaya_dama.wikitext"
)
_DEFAULT_TITLE = "Kirana: Deep Research — проверка на «Пиковой даме»"


async def main() -> int:  # noqa: PLR0911
    p = argparse.ArgumentParser(
        description="Публикация stand-документации (wikitext) в локальную MediaWiki",
    )
    p.add_argument(
        "--title",
        type=str,
        default=_DEFAULT_TITLE,
        help="Заголовок страницы в основном пространстве имён",
    )
    p.add_argument(
        "--source",
        type=Path,
        default=_DEFAULT_SOURCE,
        help="Путь к файлу wikitext",
    )
    p.add_argument(
        "--summary",
        type=str,
        default="Kirana: обновление stand-страницы из репозитория",
        help="Комментарий правки (виден в истории)",
    )
    p.add_argument("--dry-run", action="store_true", help="Только показать заголовок и размер текста")
    args = p.parse_args()

    path: Path = args.source
    if not path.is_file():
        print(f"Нет файла: {path}", file=sys.stderr)
        return 1
    wikitext = path.read_text(encoding="utf-8")
    title = args.title.strip()
    if not title:
        print("Пустой --title", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"[dry-run] title={title!r}, bytes={len(wikitext.encode('utf-8'))}")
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
                title=title,
                text=wikitext,
                summary=args.summary,
                bot=True,
            )
        except MediaWikiApiError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return 1
    print(f"OK {title!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
