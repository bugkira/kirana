#!/usr/bin/env python3
"""Deep Research с синтезом ``geography_fundamentals`` → wikitext → MediaWiki.

Нужны: работающий Kirana API (ES, Qdrant, LLM), документ книги в индексе, ``source_id``
из UI «Документы» или API. Учётные данные бота вики — ``MEDIAWIKI_*`` в окружении.

Пример::

    poetry run python scripts/deep_research_geography_publish_mediawiki.py \\
        --source-id <UUID_source_documents> \\
        --wiki-title "Многорукий бог далайна: география (Kirana)" \\
        --dry-run

Либо по ``processed_documents.processed_doc_id`` (как в CLI reprocess)::

    poetry run python scripts/deep_research_geography_publish_mediawiki.py \\
        --processed-doc-id <UUID> --dry-run

Без ``--dry-run`` выполняется ``action=edit`` в MediaWiki.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kirana.config import settings  # noqa: E402
from kirana.database.postgres.repositories import ProcessedDocumentRepository  # noqa: E402
from kirana.database.postgres.session import db_session_manager  # noqa: E402
from kirana.mediawiki import MediaWikiApiClient, MediaWikiApiError  # noqa: E402
from kirana.mediawiki.geography_fundamentals_wikitext import (  # noqa: E402
    geography_fundamentals_v0_to_wikitext,
)
from kirana.world_model.geography_fundamentals import GeographyFundamentalsV0  # noqa: E402

_DEFAULT_QUERY = (
    "Как в этом произведении устроено пространство и местность: крупные суши и воды, "
    "острова и «моря», слои (верх/низ/подземелье), далёкие земли, названия и границы. "
    "Собери макро-картину по тексту книги."
)


def _api_base() -> str:
    return (getattr(settings, "kirana_api_url", None) or f"http://127.0.0.1:{settings.api_port}").rstrip("/")


async def _resolve_source_id_from_processed_doc(processed_doc_id: UUID) -> UUID:
    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )
    try:
        async with db_session_manager.get_session() as session:
            repo = ProcessedDocumentRepository(session=session)
            doc = await repo.get(processed_doc_id=processed_doc_id)
            if doc is None:
                msg = f"processed_doc_id не найден в БД: {processed_doc_id}"
                raise SystemExit(msg)
            return doc.source_id
    finally:
        await db_session_manager.close()


def _build_preamble(*, source_id: UUID) -> str:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return (
        f"'''Страница географии''' (корпус ``source_id={source_id}``). "
        f"Сгенерировано Kirana Deep Research (`geography_fundamentals`) {ts}. "
        "Проверяйте по книге; при расхождении приоритет у первоисточника.\n\n"
        "----\n\n"
    )


def _call_rag_deep_research_geography(
    *,
    api_base: str,
    source_id: UUID,
    query: str,
    top_k: int,
    max_iterations: int,
    deadline_sec: int,
    timeout_sec: float,
) -> dict[str, Any]:
    url = f"{api_base}/api/v1/rag/query"
    payload: dict[str, Any] = {
        "query": query,
        "top_k": top_k,
        "mode": "deep_research",
        "deep_research_trace_level": "none",
        "filter_metadata": {"source_id": str(source_id)},
        "deep_research_options": {
            "synthesis": "geography_fundamentals",
            "max_iterations": max_iterations,
            "deadline_sec": deadline_sec,
        },
    }
    r = requests.post(url, json=payload, timeout=timeout_sec)
    try:
        data = r.json()
    except ValueError:
        print(r.text[:2000], file=sys.stderr)
        msg = f"Ответ API не JSON, HTTP {r.status_code}"
        raise SystemExit(msg) from None
    if r.status_code >= HTTPStatus.BAD_REQUEST:
        detail = data.get("detail", data)
        print(f"HTTP {r.status_code}: {detail}", file=sys.stderr)
        raise SystemExit(1)
    return data


async def _publish_mediawiki(*, title: str, text: str, summary: str) -> None:
    client = MediaWikiApiClient(
        api_url=settings.mediawiki_api_url,
        username=settings.mediawiki_bot_user,
        password=settings.mediawiki_bot_password,
    )
    async with httpx.AsyncClient(timeout=client.timeout_sec) as http:
        await client.login(http)
        await client.edit_page(
            http,
            title=title,
            text=text,
            summary=summary,
            bot=True,
        )


def main() -> int:  # noqa: PLR0911
    p = argparse.ArgumentParser(description=__doc__)
    id_grp = p.add_mutually_exclusive_group(required=True)
    id_grp.add_argument(
        "--source-id",
        type=UUID,
        help="UUID исходного документа (source_documents.source_id) — как в фильтре чата",
    )
    id_grp.add_argument(
        "--processed-doc-id",
        type=UUID,
        help="UUID processed_documents.processed_doc_id — source_id подтянется из Postgres",
    )
    p.add_argument(
        "--api-url",
        type=str,
        default="",
        help=f"База Kirana API (по умолчанию из settings: {_api_base()})",
    )
    p.add_argument("--query", type=str, default=_DEFAULT_QUERY, help="Вопрос для Deep Research")
    p.add_argument("--top-k", type=int, default=8, help="top_k для ретривера")
    p.add_argument("--max-iterations", type=int, default=4, help="1..20")
    p.add_argument("--deadline-sec", type=int, default=120, help="секунды, лимит итераций DR")
    p.add_argument("--timeout-sec", type=float, default=900.0, help="HTTP-таймаут к RAG API")
    p.add_argument(
        "--wiki-title",
        type=str,
        default="Многорукий бог далайна: география (Kirana)",
        help="Заголовок страницы в MediaWiki",
    )
    p.add_argument(
        "--wiki-summary",
        type=str,
        default="Kirana: Deep Research geography_fundamentals (auto)",
        help="Комментарий правки в истории MediaWiki",
    )
    p.add_argument("--dry-run", action="store_true", help="Не публиковать; вывести размер wikitext")
    p.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Сохранить geography_fundamentals.json и page.wikitext в каталог",
    )
    args = p.parse_args()

    if args.processed_doc_id is not None:
        source_id: UUID = asyncio.run(_resolve_source_id_from_processed_doc(args.processed_doc_id))
        print(f"resolved source_id={source_id} from processed_doc_id={args.processed_doc_id}", file=sys.stderr)
    else:
        assert args.source_id is not None
        source_id = args.source_id

    api_base = (args.api_url or "").strip().rstrip("/") or _api_base()

    print(f"POST {api_base}/api/v1/rag/query  (deep_research + geography_fundamentals)…", file=sys.stderr)
    data = _call_rag_deep_research_geography(
        api_base=api_base,
        source_id=source_id,
        query=args.query,
        top_k=args.top_k,
        max_iterations=args.max_iterations,
        deadline_sec=args.deadline_sec,
        timeout_sec=args.timeout_sec,
    )

    status = data.get("status", "")
    gf_raw = data.get("geography_fundamentals")
    if not gf_raw:
        print(
            f"Нет geography_fundamentals (status={status!r}). "
            "Проверьте индекс, source_id и лимиты Deep Research.",
            file=sys.stderr,
        )
        if data.get("answer"):
            print("answer:", (data.get("answer") or "")[:500], file=sys.stderr)
        return 1

    gf = GeographyFundamentalsV0.model_validate(gf_raw)
    body_core = geography_fundamentals_v0_to_wikitext(gf)
    preamble = _build_preamble(source_id=source_id)
    wikitext = preamble + body_core

    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "geography_fundamentals.json").write_text(
            json.dumps(gf_raw, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (args.save_dir / "page.wikitext").write_text(wikitext, encoding="utf-8")
        print(f"Артефакты: {args.save_dir}", file=sys.stderr)

    title = args.wiki_title.strip()
    if not title:
        print("Пустой --wiki-title", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"[dry-run] wiki_title={title!r} wikitext_chars={len(wikitext)}")
        return 0

    try:
        asyncio.run(
            _publish_mediawiki(title=title, text=wikitext, summary=args.wiki_summary.strip() or "Kirana auto"),
        )
    except MediaWikiApiError as e:
        print(f"MediaWiki: {e}", file=sys.stderr)
        return 1
    print(f"OK {title!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
