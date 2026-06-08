#!/usr/bin/env python3
"""Пробный LLM-merge дублей каталога персонажей по уже сохранённому документу.

Не меняет БД — только показывает предложенные группы склейки.
Для применения нужен повторный coref/storage с COREF_LLM_ENTITY_MERGE_ENABLED=true.

Примеры::

    # топ-20 (как в пайплайне по умолчанию)
    PYTHONPATH=src poetry run python scripts/run_entity_catalog_llm_merge.py \\
        --processed-doc-id ffb310f2-a0da-4c92-b10d-53c1c820313c --apply-preview

    # все персонажи (PERSON / персонаж)
    PYTHONPATH=src poetry run python scripts/run_entity_catalog_llm_merge.py \\
        --processed-doc-id ffb310f2-a0da-4c92-b10d-53c1c820313c --all-names --apply-preview

    # сравнение top_n vs all
    PYTHONPATH=src poetry run python scripts/run_entity_catalog_llm_merge.py \\
        --processed-doc-id ffb310f2-a0da-4c92-b10d-53c1c820313c --compare
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID

from kirana.config import settings
from kirana.database.postgres.repositories import EntityRepository, NamedEntityMentionRepository
from kirana.database.postgres.session import db_session_manager
from kirana.processing.entity_catalog_llm_merge import (
    EntityCatalogMergeLLMResponse,
    apply_llm_merge_groups_to_registry,
    llm_suggest_entity_catalog_merges,
    registry_from_serializable,
)
from kirana.tasks.document_processing import _create_llm

DOC_BAT = "ffb310f2-a0da-4c92-b10d-53c1c820313c"


async def _load_registry(processed_doc_id: UUID) -> tuple[list, dict[str, int], Any]:
    async with db_session_manager.get_session() as session:
        ent_repo = EntityRepository(session=session)
        ner_repo = NamedEntityMentionRepository(session=session)
        entities = await ent_repo.list_by_document(processed_doc_id=processed_doc_id)
        mentions = await ner_repo.list_by_document(processed_doc_id=processed_doc_id)

    mention_counts: dict[str, int] = defaultdict(int)
    id_to_name = {e.entity_id: e.canonical_name for e in entities}
    for m in mentions:
        if m.entity_id and m.entity_id in id_to_name:
            mention_counts[id_to_name[m.entity_id]] += 1

    entries = [
        {
            "canonical_name": e.canonical_name,
            "entity_type": e.entity_type,
            "first_mention_text": e.first_mention_text,
            "aliases": list(e.aliases or []),
            "titles": list(e.titles or []),
            "first_mention_chunk_id": str(e.first_mention_chunk_id) if e.first_mention_chunk_id else None,
        }
        for e in entities
    ]
    return entities, dict(mention_counts), registry_from_serializable(entries)


def _response_to_dict(suggestion: EntityCatalogMergeLLMResponse) -> dict[str, Any]:
    return {
        "merge_groups": [g.model_dump(mode="json") for g in suggestion.merge_groups],
        "notes": suggestion.notes,
    }


def _preview_merge(registry: Any, suggestion: EntityCatalogMergeLLMResponse) -> dict[str, Any]:
    if not suggestion.merge_groups:
        return {"before": len(registry.list_all_canonical_names()), "after": len(registry.list_all_canonical_names()), "remap": {}}
    merged, remap = apply_llm_merge_groups_to_registry(registry, suggestion.merge_groups)
    return {
        "before": len(registry.list_all_canonical_names()),
        "after": len(merged.list_all_canonical_names()),
        "remap": remap,
        "groups_applied": len(suggestion.merge_groups),
    }


async def _run_scope(
    llm: Any,
    registry: Any,
    mention_counts: dict[str, int],
    *,
    scope: str,
    top_n: int | None,
) -> tuple[EntityCatalogMergeLLMResponse, dict[str, Any]]:
    suggestion = await llm_suggest_entity_catalog_merges(
        llm,
        registry=registry,
        mention_counts=mention_counts,
        top_n=top_n,
        scope=scope,  # type: ignore[arg-type]
    )
    preview = _preview_merge(registry, suggestion)
    return suggestion, preview


async def main() -> int:
    p = argparse.ArgumentParser(description="LLM-merge дублей каталога (dry-run)")
    p.add_argument("--processed-doc-id", default=DOC_BAT)
    p.add_argument("--top-n", type=int, default=None)
    p.add_argument("--all-names", action="store_true", help="scope=all: все персонажи по типу")
    p.add_argument("--compare", action="store_true", help="Сравнить top_n (20) и all")
    p.add_argument("--apply-preview", action="store_true", help="Показать remap после слияния")
    p.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Сохранить JSON (для --compare — оба режима)",
    )
    args = p.parse_args()
    processed_doc_id = UUID(args.processed_doc_id)

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )
    llm = _create_llm()
    if llm is None:
        print("LLM не настроен", file=sys.stderr)
        return 1

    entities, mention_counts, registry = await _load_registry(processed_doc_id)
    person_types = set(settings.coref_llm_entity_merge_entity_types)
    person_count = sum(
        1
        for n in registry.list_all_canonical_names()
        if (m := registry.get_entity_metadata(n)) and m.entity_type.strip() in person_types
    )

    print(f"Документ: {processed_doc_id}")
    print(f"Сущностей в PG: {len(entities)}, mentions с entity_id: {sum(mention_counts.values())}")
    print(f"Персонажей ({', '.join(sorted(person_types))}): {person_count}")

    if args.compare:
        top_n = args.top_n or settings.coref_llm_entity_merge_top_n
        report: dict[str, Any] = {
            "processed_doc_id": str(processed_doc_id),
            "person_count": person_count,
            "top_n": {},
            "all": {},
        }
        for label, scope in (("top_n", "top_n"), ("all", "all")):
            print(f"\n=== scope={scope} ===")
            suggestion, preview = await _run_scope(
                llm, registry, mention_counts, scope=scope, top_n=top_n if scope == "top_n" else None
            )
            payload = _response_to_dict(suggestion)
            payload["preview"] = preview
            report[label] = payload
            print(json.dumps(payload, ensure_ascii=False, indent=2))

        only_top = {g["survivor_canonical_name"]: g["member_canonical_names"] for g in report["top_n"]["merge_groups"]}
        only_all = {g["survivor_canonical_name"]: g["member_canonical_names"] for g in report["all"]["merge_groups"]}
        print("\n=== Сравнение ===")
        print(f"Групп top_n={len(only_top)}, all={len(only_all)}")
        print(f"Только в all: {set(only_all) - set(only_top)}")

        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Сохранено: {args.save}")
        return 0

    scope = "all" if args.all_names else "top_n"
    suggestion, preview = await _run_scope(
        llm, registry, mention_counts, scope=scope, top_n=args.top_n
    )
    out = _response_to_dict(suggestion)
    print(json.dumps(out, ensure_ascii=False, indent=2))

    if args.apply_preview:
        print("\n--- После слияния ---")
        print(json.dumps(preview, ensure_ascii=False, indent=2))

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(
            json.dumps({**out, "preview": preview, "scope": scope}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Сохранено: {args.save}")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
