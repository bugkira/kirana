#!/usr/bin/env python3
"""Публикует несколько страниц MediaWiki из JSON-манифеста (title + path к .wikitext).

Пример::

    poetry run python scripts/mediawiki_publish_manifest.py
    poetry run python scripts/mediawiki_publish_manifest.py --manifest scripts/mediawiki_pages/publish_manifest.json --dry-run

Пути в манифесте относительно корня репозитория.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import httpx  # noqa: E402
from kirana.config import settings  # noqa: E402
from kirana.mediawiki import MediaWikiApiClient, MediaWikiApiError  # noqa: E402


def _read_manifest_entries(
    repo_root: Path,
    manifest_path: Path,
) -> tuple[list[tuple[str, Path]] | None, str]:
    """Возвращает (список пар title/path или None, сообщение об ошибке). Пустая строка — успех."""
    if not manifest_path.is_file():
        return None, f"Нет манифеста: {manifest_path}"

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return None, "Манифест должен быть JSON-массивом"

    entries: list[tuple[str, Path]] = []
    err: str | None = None
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            err = f"Элемент {i}: ожидается объект"
            break
        title = str(item.get("title", "")).strip()
        rel = str(item.get("path", "")).strip()
        if not title or not rel:
            err = f"Элемент {i}: нужны title и path"
            break
        path = repo_root / rel
        if not path.is_file():
            err = f"Нет файла для элемента {i}: {path}"
            break
        entries.append((title, path))

    if err:
        return None, err
    return entries, ""


async def _publish_one(
    http: httpx.AsyncClient,
    client: MediaWikiApiClient,
    *,
    title: str,
    body: str,
    summary: str,
) -> None:
    await client.edit_page(
        http,
        title=title,
        text=body,
        summary=summary,
        bot=True,
    )


async def main() -> int:
    p = argparse.ArgumentParser(description="Публикация нескольких wikitext-страниц по манифесту")
    p.add_argument(
        "--manifest",
        type=Path,
        default=_REPO_ROOT / "scripts/mediawiki_pages/publish_manifest.json",
        help="JSON: список объектов {title, path}",
    )
    p.add_argument(
        "--summary",
        type=str,
        default="Kirana: публикация страниц из publish_manifest.json",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    entries, err_msg = _read_manifest_entries(_REPO_ROOT, args.manifest)
    if entries is None:
        print(err_msg, file=sys.stderr)
        return 1

    if args.dry_run:
        for title, path in entries:
            text = path.read_text(encoding="utf-8")
            print(f"[dry-run] {title!r} <- {path} ({len(text)} chars)")
        return 0

    client = MediaWikiApiClient(
        api_url=settings.mediawiki_api_url,
        username=settings.mediawiki_bot_user,
        password=settings.mediawiki_bot_password,
    )
    async with httpx.AsyncClient(timeout=client.timeout_sec) as http:
        await client.login(http)
        for title, path in entries:
            body = path.read_text(encoding="utf-8")
            try:
                await _publish_one(
                    http,
                    client,
                    title=title,
                    body=body,
                    summary=args.summary,
                )
            except MediaWikiApiError as e:
                print(f"FAIL {title!r}: {e}", file=sys.stderr)
                return 1
            print(f"OK {title!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
