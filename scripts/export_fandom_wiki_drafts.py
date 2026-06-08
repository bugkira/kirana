#!/usr/bin/env python3
# ruff: noqa: E402 — sys.path до импортов kirana
"""Выгрузка черновиков фандом-вики из БД в Markdown (по одному файлу на сущность).

Пример::

    PYTHONPATH=src poetry run python scripts/export_fandom_wiki_drafts.py \\
        --processed-doc-id <UUID> --out-dir wiki_out_export
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path
from uuid import UUID

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from kirana.config import settings
from kirana.database.postgres.repositories import EntityRepository, FandomWikiRepository
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.schemas import ArticleSectionNode, FandomCharacterArticleDraft


def _slug(s: str) -> str:
    x = re.sub(r"[^\w\s\-]", "", s, flags=re.UNICODE)
    x = re.sub(r"\s+", "_", x.strip())
    return x[:120] or "page"


def _section_md(node: ArticleSectionNode, depth: int) -> str:
    level = min(2 + depth, 6)
    parts: list[str] = []
    if node.heading_display:
        parts.append(f"{'#' * level} {node.heading_display}")
    if node.body_md.strip():
        parts.append(node.body_md.strip())
    for ch in node.children:
        sub = _section_md(ch, depth + 1)
        if sub:
            parts.append(sub)
    return "\n\n".join(parts)


def draft_to_markdown(draft: FandomCharacterArticleDraft) -> str:
    lines: list[str] = [f"# {draft.character_title}", ""]
    if draft.lead.strip():
        lines.extend([draft.lead.strip(), ""])
    if draft.infobox:
        ib = draft.infobox
        lines.append("## Инфобокс")
        lines.append("")
        lines.append(f"**{ib.title}**")
        lines.append("")
        for g in ib.groups:
            if g.header_display:
                lines.append(f"### {g.header_display}")
            for row in g.rows:
                lines.append(f"- **{row.slot_id}**: {row.value_text}")
            lines.append("")
        for row in ib.extra_rows:
            lines.append(f"- **{row.slot_id}**: {row.value_text}")
        lines.append("")
    for sec in draft.sections:
        body = _section_md(sec, 0)
        if body:
            lines.append(body)
            lines.append("")
    return "\n".join(lines).strip() + "\n"


async def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-doc-id", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    doc_id = UUID(args.processed_doc_id)
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=False,
    )
    async with db_session_manager.get_session() as session:
        wiki = FandomWikiRepository(session=session)
        ent_repo = EntityRepository(session=session)
        rows = await wiki.list_entity_drafts_for_document(processed_doc_id=doc_id)
        entities = {e.entity_id: e for e in await ent_repo.list_by_document(processed_doc_id=doc_id)}
        for row in rows:
            payload = row.payload or {}
            raw = payload.get("draft") if isinstance(payload, dict) else None
            if not isinstance(raw, dict):
                continue
            draft = FandomCharacterArticleDraft.model_validate(raw)
            ent = entities.get(row.entity_id)
            name = (draft.character_title or "").strip() or (
                ent.canonical_name if ent is not None else str(row.entity_id)
            )
            fn = f"{_slug(name)}_{row.entity_id}.md"
            (out_dir / fn).write_text(draft_to_markdown(draft), encoding="utf-8")
            print(out_dir / fn)
    await db_session_manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
