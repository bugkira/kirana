"""Evaluate GLiNER on saved LLM-assisted NER gold contexts."""
# ruff: noqa: E402,I001
# pylint: disable=import-error,wrong-import-position

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from kirana.config import settings  # type: ignore[import-not-found]
from kirana.processing.common.models import TextFragment  # type: ignore[import-not-found]
from kirana.processing.steps.ner_step import extract_entities_from_chunks  # type: ignore[import-not-found]

ENTITY_TYPES = {"PERSON", "LOCATION", "ORGANIZATION", "ARTIFACT", "EVENT", "OTHER"}
PROMPT_GOLD_SCHEMA = "ner_llm_eval_v1"
GLINER_EVAL_SCHEMA = "ner_gliner_eval_v1"
DEFAULT_GOLD_PATH = Path("autonomous_eval/ner_llm_eval_v1/ner_llm_eval_results.json")
DEFAULT_OUT_DIR = Path("autonomous_eval/ner_gliner_eval_v1")
DEFAULT_MODEL = "urchade/gliner_large-v2.1"
DEFAULT_THRESHOLD = 0.3
DEFAULT_BATCH_SIZE = 8
RU_ENTITY_TYPES = ["персонаж", "локация", "организация", "произведение", "событие"]
TYPE_MAP = {
    "персонаж": "PERSON",
    "person": "PERSON",
    "локация": "LOCATION",
    "location": "LOCATION",
    "организация": "ORGANIZATION",
    "organization": "ORGANIZATION",
    "произведение": "ARTIFACT",
    "artifact": "ARTIFACT",
    "событие": "EVENT",
    "event": "EVENT",
}
RELAXED_SUFFIXES = (
    "иями",
    "ями",
    "ами",
    "ого",
    "ему",
    "ыми",
    "ими",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "ой",
    "ей",
    "ую",
    "юю",
    "ов",
    "ев",
    "ам",
    "ям",
    "ом",
    "ем",
    "ах",
    "ях",
    "а",
    "я",
    "у",
    "ю",
    "ы",
    "и",
    "е",
)


def _load_json(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _norm(text: str) -> str:
    value = text.casefold().replace("ё", "е")
    value = re.sub(r"[^\wа-яА-Я-]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _relaxed_key(text: str) -> str:
    value = _norm(text)
    for suffix in RELAXED_SUFFIXES:
        if len(value) > len(suffix) + 3 and value.endswith(suffix):
            return value[: -len(suffix)]
    return value


def _canonical_type(value: object) -> str:
    raw = str(value or "OTHER").strip()
    mapped = TYPE_MAP.get(raw.casefold().replace("ё", "е"), raw.upper())
    return mapped if mapped in ENTITY_TYPES else "OTHER"


def _normalise_gold(raw: object) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        entity_type = _canonical_type(item.get("type"))
        key = (_norm(text), entity_type)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "text": text,
                "type": entity_type,
                "normalized": _norm(text),
                "relaxed": _relaxed_key(text),
            },
        )
    return out


def _normalise_gliner(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("entity_text") or item.get("text") or "").strip()
        if not text:
            continue
        entity_type = _canonical_type(item.get("entity_type") or item.get("label"))
        key = (_norm(text), entity_type)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "text": text,
                "type": entity_type,
                "normalized": _norm(text),
                "relaxed": _relaxed_key(text),
                "score": item.get("confidence_score") or item.get("score"),
                "start": item.get("start_offset_in_chunk") or item.get("start"),
                "end": item.get("end_offset_in_chunk") or item.get("end"),
                "raw_type": item.get("entity_type") or item.get("label"),
            },
        )
    return out


def _load_cases(path: Path, limit: int | None) -> list[dict[str, Any]]:
    payload = _load_json(path)
    results = payload.get("results")
    if not isinstance(results, list):
        msg = f"{path} does not contain results[]"
        raise TypeError(msg)
    cases = []
    for idx, row in enumerate(results):
        if not isinstance(row, dict):
            continue
        context = str(row.get("context") or "").strip()
        if not context:
            continue
        cases.append(
            {
                "case_idx": idx,
                "chunk_id": str(row.get("chunk_id") or f"case_{idx}"),
                "context": context,
                "gold_entities": _normalise_gold(row.get("gold_entities")),
            },
        )
    return cases[:limit] if limit is not None else cases


def _build_fragments(cases: list[dict[str, Any]]) -> list[TextFragment]:
    processed_doc_id = uuid4()
    fragments = []
    for idx, case in enumerate(cases):
        try:
            chunk_id = UUID(str(case["chunk_id"]))
        except ValueError:
            chunk_id = uuid4()
        fragments.append(
            TextFragment(
                parent_unit_db_id=None,
                processed_doc_id=processed_doc_id,
                text=str(case["context"]),
                sequence_order_in_unit=idx,
                chunk_db_id=chunk_id,
                entities=[],
            ),
        )
    return fragments


def _match_entities(
    system_entities: list[dict[str, Any]],
    gold_entities: list[dict[str, str]],
    *,
    mode: str,
) -> dict[str, Any]:
    key_name = "relaxed" if mode == "relaxed" else "normalized"
    unmatched_gold = gold_entities.copy()
    matches: list[dict[str, Any]] = []
    false_positive: list[dict[str, Any]] = []
    for entity in system_entities:
        sys_key = str(entity[key_name])
        match_idx = next(
            (
                idx
                for idx, gold in enumerate(unmatched_gold)
                if sys_key == gold[key_name] or sys_key in gold[key_name] or gold[key_name] in sys_key
            ),
            None,
        )
        if match_idx is None:
            false_positive.append(entity)
            continue
        gold = unmatched_gold.pop(match_idx)
        matches.append(
            {
                "system": entity,
                "gold": gold,
                "type_match": entity["type"] == gold["type"],
            },
        )
    return {
        "matches": matches,
        "false_positive": false_positive,
        "false_negative": unmatched_gold,
    }


def _aggregate(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    tp = sum(len(row[mode]["matches"]) for row in rows)
    fp = sum(len(row[mode]["false_positive"]) for row in rows)
    fn = sum(len(row[mode]["false_negative"]) for row in rows)
    type_matches = sum(1 for row in rows for match in row[mode]["matches"] if match["type_match"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "cases": len(rows),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "type_accuracy_on_matched": type_matches / tp if tp else 0.0,
    }


def _per_type(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for row in rows:
        for match in row[mode]["matches"]:
            counts[match["gold"]["type"]]["tp"] += 1
        for entity in row[mode]["false_positive"]:
            counts[entity["type"]]["fp"] += 1
        for entity in row[mode]["false_negative"]:
            counts[entity["type"]]["fn"] += 1
    out = {}
    for entity_type, item in sorted(counts.items()):
        tp = item["tp"]
        fp = item["fp"]
        fn = item["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        out[entity_type] = {
            **item,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    return out


def _write_case_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "chunk_id",
                "gold_count",
                "gliner_count",
                "strict_tp",
                "strict_fp",
                "strict_fn",
                "relaxed_tp",
                "relaxed_fp",
                "relaxed_fn",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "chunk_id": row["chunk_id"],
                    "gold_count": len(row["gold_entities"]),
                    "gliner_count": len(row["gliner_entities"]),
                    "strict_tp": len(row["strict"]["matches"]),
                    "strict_fp": len(row["strict"]["false_positive"]),
                    "strict_fn": len(row["strict"]["false_negative"]),
                    "relaxed_tp": len(row["relaxed"]["matches"]),
                    "relaxed_fp": len(row["relaxed"]["false_positive"]),
                    "relaxed_fn": len(row["relaxed"]["false_negative"]),
                },
            )


def _write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "mode",
                "cases",
                "true_positive",
                "false_positive",
                "false_negative",
                "precision",
                "recall",
                "f1",
                "type_accuracy_on_matched",
            ],
        )
        writer.writeheader()
        for mode in ("strict", "relaxed"):
            row = summary[mode]
            writer.writerow({"mode": mode, **row})


async def run(args: argparse.Namespace) -> None:
    load_dotenv(_ROOT / ".env")
    cases = _load_cases(args.gold, args.limit)
    fragments = _build_fragments(cases)
    await extract_entities_from_chunks(
        fragments=fragments,
        model_name=args.model,
        batch_size=args.batch_size,
        threshold=args.threshold,
        entity_types=RU_ENTITY_TYPES,
        device=args.device,
        ner_category_repo=None,
    )
    rows = []
    for case, fragment in zip(cases, fragments, strict=True):
        gliner_entities = _normalise_gliner(fragment.entities)
        gold_entities = list(case["gold_entities"])
        rows.append(
            {
                "case_idx": case["case_idx"],
                "chunk_id": case["chunk_id"],
                "context": case["context"],
                "gold_entities": gold_entities,
                "gliner_entities": gliner_entities,
                "strict": _match_entities(gliner_entities, gold_entities, mode="strict"),
                "relaxed": _match_entities(gliner_entities, gold_entities, mode="relaxed"),
            },
        )

    summary = {
        "strict": _aggregate(rows, "strict"),
        "relaxed": _aggregate(rows, "relaxed"),
    }
    payload = {
        "schema": GLINER_EVAL_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "gold_schema": PROMPT_GOLD_SCHEMA,
        "gold_path": str(args.gold),
        "model": args.model,
        "threshold": args.threshold,
        "batch_size": args.batch_size,
        "device": args.device or settings.ner_device or "auto",
        "entity_types": RU_ENTITY_TYPES,
        "type_mapping": TYPE_MAP,
        "summary": summary,
        "per_type": {
            "strict": _per_type(rows, "strict"),
            "relaxed": _per_type(rows, "relaxed"),
        },
        "results": rows,
    }
    _save_json(args.out_dir / "ner_gliner_eval_results.json", payload)
    _write_summary_csv(args.out_dir / "ner_gliner_eval_summary.csv", summary)
    _write_case_csv(args.out_dir / "ner_gliner_eval_cases.csv", rows)
    print(json.dumps({"summary": summary, "per_type": payload["per_type"]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
