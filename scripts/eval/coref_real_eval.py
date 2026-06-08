from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import asyncio
import csv
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

_ROOT = Path(__file__).resolve().parents[1]
_EVAL = Path(__file__).resolve().parent
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_llm import DEFAULT_COREF_MODEL, make_coref_llm  # noqa: E402
from kirana.processing.common.models import ProcessedDocContext, TextFragment
from kirana.processing.steps.coreference_step import resolve_coreferences_global_catalog_first


@dataclass(frozen=True)
class Mention:
    text: str
    typ: str = "PERSON"


def _strip_fb2_markup(s: str) -> str:
    # Minimal cleaning for case snippets: remove tags and normalize whitespace.
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s).replace("\u00a0", " ")).strip()


def _ent(m: Mention, text: str) -> dict:
    start = text.find(m.text)
    end = start + len(m.text) if start >= 0 else 0
    return {
        "entity_text": m.text,
        "entity_type": m.typ,
        "start_offset_in_chunk": max(0, start),
        "end_offset_in_chunk": max(0, end),
        "confidence_score": 0.9,
        "ner_model_used": "seed",
    }


def _infer_canonical_name_for_surface(snapshot: dict | None, surface: str) -> str | None:
    """Given GlobalEntityCatalogSnapshot dict, map a surface form to canonical_name."""
    if not snapshot:
        return None
    resp = snapshot.get("llm_catalog_response") or {}
    entities = resp.get("entities") or []
    for e in entities:
        canon = e.get("canonical_name")
        aliases = e.get("aliases") or []
        if isinstance(surface, str) and isinstance(canon, str) and canon.casefold() == surface.casefold():
            return canon
        for a in aliases:
            if isinstance(a, str) and a.casefold() == surface.casefold():
                return canon if isinstance(canon, str) else None
    return None


def _collect_alias_mentions(output: dict) -> list[dict]:
    return [
        e
        for frag in output.get("fragments") or []
        for e in frag.get("entities") or []
        if e.get("ner_model_used") == "alias_mining_llm"
    ]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("ё", "е")).strip()


def _find_observed_key(observed: dict[str, str | None], surface: str) -> str | None:
    wanted = _norm(surface)
    for key in observed:
        if _norm(key) == wanted:
            return key
    return None


def _canonical_from_snapshot(snapshot: dict | None, surface: str) -> str:
    return _infer_canonical_name_for_surface(snapshot, surface) or _norm(surface)


def _build_gold_labels(case: dict, snapshot: dict | None) -> dict[str, str]:
    """Build small gold alias clusters from human expected links plus seed mentions."""
    _ = snapshot
    labels: dict[str, str] = {}
    expected_links = case.get("expected_links") or {}
    for alias_text, canon_surface in expected_links.items():
        canon = str(canon_surface)
        labels[str(alias_text)] = canon
        labels.setdefault(canon, canon)
    for seed in case.get("seed_person_mentions") or []:
        surface = str(seed)
        canon = labels.get(surface) or _norm(surface)
        labels.setdefault(surface, canon)
    return labels


def _build_predicted_labels(*, output: dict, gold_surfaces: list[str]) -> dict[str, str]:
    snapshot = output.get("snapshot")
    observed_aliases = _collect_alias_mentions(output)
    observed_map: dict[str, str | None] = {}
    for mention in observed_aliases:
        alias = mention.get("entity_text")
        if isinstance(alias, str) and alias.strip():
            observed_map[alias] = mention.get("canonical_name")
    labels: dict[str, str] = {}
    for surface in gold_surfaces:
        observed_key = _find_observed_key(observed_map, surface)
        if observed_key is not None and observed_map[observed_key]:
            labels[surface] = str(observed_map[observed_key])
            continue
        labels[surface] = _canonical_from_snapshot(snapshot, surface)
    return labels


def _cluster_members(labels: dict[str, str]) -> dict[str, set[str]]:
    clusters: dict[str, set[str]] = {}
    for mention, label in labels.items():
        clusters.setdefault(label, set()).add(mention)
    return clusters


def _b3_metrics(gold_labels: dict[str, str], pred_labels: dict[str, str]) -> dict[str, float]:
    mentions = sorted(gold_labels)
    if not mentions:
        return {"b3_precision": 0.0, "b3_recall": 0.0, "b3_f1": 0.0}
    gold_clusters = _cluster_members(gold_labels)
    pred_clusters = _cluster_members(pred_labels)
    precision_sum = 0.0
    recall_sum = 0.0
    for mention in mentions:
        pred_cluster = pred_clusters[pred_labels[mention]]
        gold_cluster = gold_clusters[gold_labels[mention]]
        overlap = len(pred_cluster & gold_cluster)
        precision_sum += overlap / len(pred_cluster)
        recall_sum += overlap / len(gold_cluster)
    precision = precision_sum / len(mentions)
    recall = recall_sum / len(mentions)
    return {
        "b3_precision": precision,
        "b3_recall": recall,
        "b3_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def _pairwise_metrics(gold_labels: dict[str, str], pred_labels: dict[str, str]) -> dict[str, float | int]:
    mentions = sorted(gold_labels)
    tp = fp = fn = 0
    for i, left in enumerate(mentions):
        for right in mentions[i + 1 :]:
            gold_same = gold_labels[left] == gold_labels[right]
            pred_same = pred_labels[left] == pred_labels[right]
            if gold_same and pred_same:
                tp += 1
            elif pred_same and not gold_same:
                fp += 1
            elif gold_same and not pred_same:
                fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pairwise_tp": tp,
        "pairwise_fp": fp,
        "pairwise_fn": fn,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def _cluster_purity(gold_labels: dict[str, str], pred_labels: dict[str, str]) -> float:
    pred_clusters = _cluster_members(pred_labels)
    if not pred_clusters:
        return 0.0
    total = 0
    correct = 0
    for members in pred_clusters.values():
        total += len(members)
        by_gold: dict[str, int] = {}
        for mention in members:
            by_gold[gold_labels[mention]] = by_gold.get(gold_labels[mention], 0) + 1
        correct += max(by_gold.values()) if by_gold else 0
    return correct / total if total else 0.0


def _metric_for_case(*, case: dict, output: dict) -> dict:
    # expected_links: alias_text -> canonical_surface (human label)
    expected_links = case.get("expected_links") or {}
    snapshot = output.get("snapshot")

    # Build expected canonical_name strings via snapshot mapping from surface.
    expected: dict[str, str | None] = {}
    for alias_text, canon_surface in expected_links.items():
        cn = _infer_canonical_name_for_surface(snapshot, str(canon_surface))
        expected[str(alias_text)] = cn

    observed_mentions = _collect_alias_mentions(output)
    observed_map: dict[str, str | None] = {}
    for m in observed_mentions:
        alias = m.get("entity_text")
        if isinstance(alias, str) and alias.strip():
            observed_map[alias] = m.get("canonical_name")

    total = len(expected)
    detected = 0
    correct = 0
    for alias_text, expected_canon in expected.items():
        # match by casefold
        key = None
        for k in observed_map:
            if k.casefold() == alias_text.casefold():
                key = k
                break
        if key is None:
            continue
        detected += 1
        if expected_canon is not None and observed_map.get(key) == expected_canon:
            correct += 1

    gold_labels = _build_gold_labels(case, snapshot)
    pred_labels = _build_predicted_labels(output=output, gold_surfaces=list(gold_labels))
    b3 = _b3_metrics(gold_labels, pred_labels)
    pairwise = _pairwise_metrics(gold_labels, pred_labels)
    return {
        "case_id": case.get("case_id"),
        "canonical_names_n": len(output.get("canonical_names") or []),
        "expected_total": total,
        "expected_detect_rate": (detected / total) if total else 0.0,
        "link_accuracy": (correct / total) if total else 0.0,
        **b3,
        **pairwise,
        "cluster_purity": _cluster_purity(gold_labels, pred_labels),
        "gold_labels": gold_labels,
        "predicted_labels": pred_labels,
        "notes": case.get("notes"),
    }


def _aggregate_metrics(metrics: list[dict]) -> dict[str, float | int]:
    if not metrics:
        return {}
    keys = [
        "expected_detect_rate",
        "link_accuracy",
        "b3_precision",
        "b3_recall",
        "b3_f1",
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "cluster_purity",
    ]
    return {
        "cases": len(metrics),
        **{key: sum(float(row[key]) for row in metrics) / len(metrics) for key in keys},
    }


def _write_metrics_csv(path: Path, metrics: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        fieldnames = [
            "case_id",
            "expected_total",
            "expected_detect_rate",
            "link_accuracy",
            "b3_precision",
            "b3_recall",
            "b3_f1",
            "pairwise_precision",
            "pairwise_recall",
            "pairwise_f1",
            "cluster_purity",
            "canonical_names_n",
            "notes",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_metrics_report(*, metrics: list[dict], source: str, model_name: str | None = None) -> None:
    metrics_path = Path(__file__).resolve().parent / "coref_real_metrics.json"
    summary = _aggregate_metrics(metrics)
    payload = {
        "schema": "coref_character_alias_eval_v1",
        "source": source,
        "model": model_name,
        "scope": "character alias coreference over expected links",
        "summary": summary,
        "cases": metrics,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_metrics_csv(Path(__file__).resolve().parent / "coref_real_metrics.csv", metrics)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _select_cases(cases: list[dict], *, case_ids: list[str] | None, max_cases: int) -> list[dict]:
    selected = cases
    if case_ids:
        wanted = {cid.strip() for cid in case_ids if cid.strip()}
        selected = [case for case in selected if str(case.get("case_id")) in wanted]
        missing = sorted(wanted - {str(case.get("case_id")) for case in selected})
        if missing:
            msg = f"Unknown case_id(s): {', '.join(missing)}"
            raise ValueError(msg)
    if max_cases > 0:
        selected = selected[:max_cases]
    return selected


def _expected_llm_calls(*, n_fragments: int, skip_linking: bool) -> int:
    """1 global catalog + F alias mining + (0 or F) per-chunk linking."""
    per_chunk = 0 if skip_linking else n_fragments
    return 1 + n_fragments + per_chunk


def _build_case_fragments(case: dict) -> tuple[ProcessedDocContext, list[TextFragment]]:
    processed_doc_id = uuid4()
    unit_id = uuid4()

    fragments_text = [_strip_fb2_markup(x) for x in (case.get("fragments") or [])]
    if not fragments_text and case.get("fragments"):
        fragments_text = [
            _strip_fb2_markup(str(item.get("text") if isinstance(item, dict) else item))
            for item in case.get("fragments") or []
        ]

    frags: list[TextFragment] = []
    for i, text in enumerate(fragments_text):
        ents = _seed_entities_for_fragment(case, text=text, fragment_index=i)
        frags.append(
            TextFragment(
                parent_unit_db_id=unit_id,
                processed_doc_id=processed_doc_id,
                text=text,
                sequence_order_in_unit=i,
                entities=ents,
                chunk_db_id=uuid4(),
            ),
        )

    ctx = ProcessedDocContext(
        source_id=uuid4(),
        filepath=str(case.get("source_path") or "/unknown"),
        processed_doc_id=processed_doc_id,
        detected_format="fb2",
        language="ru",
    )
    return ctx, frags


async def _run_one_case(
    *,
    case: dict,
    llm,
    model_name: str,
    out_dir: Path,
    skip_linking: bool,
) -> dict:
    case_id = str(case.get("case_id"))
    ctx, frags = _build_case_fragments(case)
    n_fragments = len(frags)
    expected_calls = _expected_llm_calls(n_fragments=n_fragments, skip_linking=skip_linking)
    stats: dict[str, int] = {"llm_calls": 0}
    t0 = time.monotonic()

    reg, snap = await resolve_coreferences_global_catalog_first(
        fragments=frags,
        context=ctx,
        llm=llm,
        model_id=model_name,
        skip_linking=skip_linking,
        stats=stats,
    )
    wall_s = time.monotonic() - t0
    llm_calls = stats.get("llm_calls", expected_calls)

    output = {
        "case_id": case_id,
        "canonical_names": sorted(reg.list_all_canonical_names()) if reg is not None else [],
        "snapshot": snap.model_dump() if snap is not None else None,
        "fragments": [
            {
                "text": f.text,
                "entities": [
                    {
                        "entity_text": e.get("entity_text"),
                        "entity_type": e.get("entity_type"),
                        "canonical_name": e.get("canonical_name"),
                        "ner_model_used": e.get("ner_model_used"),
                    }
                    for e in (f.entities or [])
                ],
            }
            for f in frags
        ],
        "eval_timing": {
            "wall_s": round(wall_s, 2),
            "n_fragments": n_fragments,
            "llm_calls": llm_calls,
            "expected_llm_calls": expected_calls,
            "skip_linking": skip_linking,
        },
    }

    (out_dir / f"{case_id}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metric = _metric_for_case(case=case, output=output)
    metric["wall_s"] = round(wall_s, 2)
    metric["llm_calls"] = llm_calls
    metric["n_fragments"] = n_fragments
    metric["skip_linking"] = skip_linking
    print(
        f"[coref-eval] {case_id}: F={n_fragments} calls={llm_calls} "
        f"wall={wall_s:.1f}s link_acc={metric.get('link_accuracy', 0):.2f}",
        flush=True,
    )
    return metric


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run/evaluate character alias coreference cases.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="Cases JSON (v1 array). Default: coref_real_cases.json next to this script.",
    )
    parser.add_argument(
        "--from-existing-output-dir",
        type=Path,
        help="Recompute metrics from previously saved case output JSON files.",
    )
    parser.add_argument("--model", default=None, help=f"LLM for coref pipeline (default: {DEFAULT_COREF_MODEL})")
    parser.add_argument(
        "--skip-linking",
        action="store_true",
        help="Skip per-chunk catalog linking (alias mining metrics only; ~F fewer LLM calls).",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Run at most N cases after filtering (0 = all).",
    )
    parser.add_argument(
        "--case-id",
        dest="case_ids",
        action="append",
        default=[],
        help="Run only these case_id values (repeatable).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Concurrent cases (semaphore; respects LLM_RPM via httpx client). Default: 1.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected cases and expected LLM call counts; no API calls.",
    )
    return parser.parse_args()


def _load_cases(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        msg = f"Expected JSON array in {path}"
        raise TypeError(msg)
    return payload


def _seed_entities_for_fragment(case: dict, *, text: str, fragment_index: int) -> list[dict]:
    ner_input = case.get("ner_input") or {}
    mentions_by_fragment = ner_input.get("mentions_by_fragment") or []
    if fragment_index < len(mentions_by_fragment):
        entities: list[dict] = []
        for mention in mentions_by_fragment[fragment_index]:
            if mention.get("is_pronoun"):
                continue
            surface = mention.get("text")
            if not isinstance(surface, str) or not surface.strip():
                continue
            start = mention.get("start")
            end = mention.get("end")
            if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
                if text[start:end] != surface and surface not in text:
                    continue
            elif surface not in text:
                continue
            entities.append(_ent(Mention(surface.strip()), text))
        if entities:
            return entities
    seed_mentions = [str(x) for x in (case.get("seed_person_mentions") or [])]
    return [_ent(Mention(sm), text) for sm in seed_mentions if sm and sm in text]


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = _parse_args()
    cases_path = args.cases or (Path(__file__).resolve().parent / "coref_real_cases.json")
    cases = _select_cases(
        _load_cases(cases_path),
        case_ids=args.case_ids or None,
        max_cases=args.max_cases,
    )
    if not cases:
        print("No cases selected.", file=sys.stderr)
        return

    if args.from_existing_output_dir is not None:
        metrics = [
            _metric_for_case(
                case=case,
                output=json.loads(
                    (args.from_existing_output_dir / f"{case.get('case_id')}.json").read_text(encoding="utf-8"),
                ),
            )
            for case in cases
        ]
        _write_metrics_report(metrics=metrics, source=str(args.from_existing_output_dir), model_name=args.model)
        return

    if args.dry_run:
        print(f"cases file: {cases_path}")
        print(f"selected: {len(cases)} case(s), skip_linking={args.skip_linking}, parallel={args.parallel}")
        total_calls = 0
        for case in cases:
            _, frags = _build_case_fragments(case)
            n_frag = len(frags)
            expected = _expected_llm_calls(n_fragments=n_frag, skip_linking=args.skip_linking)
            total_calls += expected
            print(
                f"  - {case.get('case_id')}: F={n_frag} expected_calls={expected} "
                f"(baseline F=12 full linking ≈ {1 + 2 * 12} calls)",
            )
        print(f"total expected LLM calls: {total_calls}")
        return

    llm, model_name = make_coref_llm(model_name=args.model)
    print(f"coref eval model: {model_name}")
    out_dir = Path(__file__).resolve().parent / "coref_real_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    parallel = max(1, args.parallel)
    semaphore = asyncio.Semaphore(parallel)
    t_all = time.monotonic()

    async def _guarded(case: dict) -> dict:
        async with semaphore:
            return await _run_one_case(
                case=case,
                llm=llm,
                model_name=model_name,
                out_dir=out_dir,
                skip_linking=args.skip_linking,
            )

    if parallel > 1:
        print(f"running {len(cases)} case(s) with parallel={parallel}", flush=True)
    metrics = list(await asyncio.gather(*[_guarded(case) for case in cases]))
    total_wall = time.monotonic() - t_all
    total_calls = sum(int(m.get("llm_calls") or 0) for m in metrics)
    print(
        f"[coref-eval] done: cases={len(metrics)} total_calls={total_calls} wall={total_wall:.1f}s "
        f"skip_linking={args.skip_linking}",
        flush=True,
    )

    _write_metrics_report(metrics=metrics, source=str(cases_path), model_name=model_name)


if __name__ == "__main__":
    asyncio.run(main())

