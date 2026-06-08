#!/usr/bin/env python3
"""Единая точка входа: синхронизация локальной MediaWiki из репозитория и БД.

По умолчанию (без флагов отключения):
1. Публикация **всех** черновиков fandom_wiki в вики (как ``publish_fandom_wiki_to_mediawiki.py --all-drafts``).
2. Обновление stand-страницы из ``scripts/mediawiki_pages/`` (как ``mediawiki_publish_stand_page.py``).

Шаблоны инфобокса/navbox — только с ``--with-templates`` (меняются реже статей).

Примеры::

    poetry run python scripts/wiki_sync.py
    poetry run python scripts/wiki_sync.py --dry-run
    poetry run python scripts/wiki_sync.py --with-templates
    poetry run python scripts/wiki_sync.py --processed-doc-id <UUID> --skip-stand
    poetry run python scripts/wiki_sync.py --skip-fandom --with-templates

Требуются переменные ``MEDIAWIKI_*`` и для fandom-части — доступ к PostgreSQL (как у остальных скриптов).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_step(
    *,
    label: str,
    argv: list[str],
    dry_run: bool,
) -> int:
    cmd = [sys.executable, *argv]
    if dry_run and "--dry-run" not in argv:
        cmd.append("--dry-run")
    print(f"\n=== {label} ===\n{' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    result = subprocess.run(cmd, cwd=_REPO_ROOT, env=env, check=False)
    if result.returncode != 0:
        print(f"FAIL ({label}): exit {result.returncode}", file=sys.stderr, flush=True)
    return int(result.returncode)


def _sync_templates(*, dry_run: bool) -> int:
    rc = 0
    infobox = _REPO_ROOT / "scripts" / "mediawiki_upload_kirana_infobox_template.py"
    nav = _REPO_ROOT / "scripts" / "mediawiki_upload_kirana_navbox_placeholder_template.py"
    for script, label in (
        (infobox, "Шаблон: Kirana character infobox"),
        (nav, "Шаблон: Kirana book characters nav"),
    ):
        if not script.is_file():
            print(f"Пропуск (нет файла): {script}", file=sys.stderr)
            continue
        step_rc = _run_step(label=label, argv=[str(script)], dry_run=dry_run)
        if step_rc != 0:
            rc = step_rc
    return rc


def _sync_fandom(*, dry_run: bool, processed_doc_id: str | None) -> int:
    pub = _REPO_ROOT / "scripts" / "publish_fandom_wiki_to_mediawiki.py"
    pub_argv = [str(pub)]
    if processed_doc_id:
        pub_argv.extend(["--processed-doc-id", processed_doc_id])
    else:
        pub_argv.append("--all-drafts")
    return _run_step(label="Fandom wiki → MediaWiki", argv=pub_argv, dry_run=dry_run)


def _sync_stand(*, dry_run: bool) -> int:
    stand = _REPO_ROOT / "scripts" / "mediawiki_publish_stand_page.py"
    return _run_step(label="Stand-страница (wikitext из репозитория)", argv=[str(stand)], dry_run=dry_run)


def main() -> int:
    p = argparse.ArgumentParser(description="Синхронизация MediaWiki: fandom_wiki + stand + опционально шаблоны")
    p.add_argument("--dry-run", action="store_true", help="Пробный прогон всех шагов")
    p.add_argument("--skip-fandom", action="store_true", help="Не публиковать черновики из БД")
    p.add_argument("--skip-stand", action="store_true", help="Не обновлять stand-страницу из репозитория")
    p.add_argument(
        "--with-templates",
        action="store_true",
        help="Обновить Template:Kirana character infobox и Template:Kirana book characters nav",
    )
    p.add_argument(
        "--processed-doc-id",
        default=None,
        help="Вместо --all-drafts опубликовать только один processed_doc_id",
    )
    args = p.parse_args()
    dry = bool(args.dry_run)

    if args.processed_doc_id and args.skip_fandom:
        print(
            "Предупреждение: --processed-doc-id задан вместе с --skip-fandom (документ не будет опубликован).",
            file=sys.stderr,
        )

    rc = 0
    if args.with_templates:
        rc = _sync_templates(dry_run=dry) or rc
    if not args.skip_fandom:
        rc = _sync_fandom(dry_run=dry, processed_doc_id=args.processed_doc_id) or rc
    if not args.skip_stand:
        rc = _sync_stand(dry_run=dry) or rc

    if rc == 0:
        print("\n=== wiki_sync: готово ===", flush=True)
    else:
        print("\n=== wiki_sync: завершено с ошибками (см. выше) ===", file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
