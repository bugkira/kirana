from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

Label = Literal[0, 1]


@dataclass(frozen=True)
class LabeledWord:
    word: str
    is_author: Label


def _load_labeled_csv(path: Path) -> dict[str, LabeledWord]:
    """Index by lowercase word."""
    out: dict[str, LabeledWord] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            w = (row.get("word") or "").strip()
            if not w:
                continue
            y_raw = (row.get("is_author") or "").strip()
            if y_raw not in {"0", "1"}:
                continue
            out[w.casefold()] = LabeledWord(word=w, is_author=int(y_raw))  # type: ignore[arg-type]
    return out


def _iter_llm_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key in ("author_lexicon", "common_russian", "uncertain", "judgments"):
        arr = payload.get(key)
        if isinstance(arr, list):
            items.extend([x for x in arr if isinstance(x, dict)])
    return items


def _llm_item_to_pred(item: dict[str, Any], *, uncertain_policy: str) -> Label | None:
    c = (item.get("classification") or "").strip()
    if c == "author_lexicon":
        return 1
    if c == "common_russian":
        return 0
    if c == "uncertain":
        return (
            None
            if uncertain_policy == "skip"
            else 0
            if uncertain_policy == "as_common"
            else 1
            if uncertain_policy == "as_author"
            else None
        )
    return None


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def _metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    pairs = list(zip(y_true, y_pred, strict=True))
    tp = sum(1 for t, p in pairs if t == 1 and p == 1)
    tn = sum(1 for t, p in pairs if t == 0 and p == 0)
    fp = sum(1 for t, p in pairs if t == 0 and p == 1)
    fn = sum(1 for t, p in pairs if t == 1 and p == 0)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    return {
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-csv", type=Path, required=True)
    ap.add_argument("--llm-json", type=Path, action="append", required=True)
    ap.add_argument(
        "--logreg-results-json",
        type=Path,
        default=None,
        help="Путь к logreg_experiment_results.json (добавит строку baseline из oof_metrics выбранной стратегии порога).",
    )
    ap.add_argument(
        "--logreg-threshold-strategy",
        default="inner_eval_f1",
        help=(
            "Ключ в results[0].threshold_strategies для метрик логрега OOF "
            "(inner_eval_f1 — порог по внутреннему F1; fixed_0_5 — порог 0.5, "
            "на редком классе часто даёт F1=0)."
        ),
    )
    ap.add_argument("--uncertain-policy", choices=["skip", "as_common", "as_author"], default="skip")
    ap.add_argument("--out-csv", type=Path, default=Path("autonomous_eval/author_lexicon_llm_eval.csv"))
    args = ap.parse_args()

    labels = _load_labeled_csv(args.labels_csv.expanduser().resolve())
    rows: list[dict[str, Any]] = []

    for p in args.llm_json:
        payload = json.loads(p.expanduser().resolve().read_text(encoding="utf-8"))
        items = _iter_llm_items(payload)

        y_true: list[int] = []
        y_pred: list[int] = []
        matched = 0
        skipped_uncertain = 0
        skipped_unlabeled = 0

        for it in items:
            norm = (it.get("norm") or "").strip()
            if not norm:
                continue
            lab = labels.get(norm.casefold())
            if lab is None:
                skipped_unlabeled += 1
                continue
            pred = _llm_item_to_pred(it, uncertain_policy=args.uncertain_policy)
            if pred is None:
                if (it.get("classification") or "").strip() == "uncertain":
                    skipped_uncertain += 1
                continue
            matched += 1
            y_true.append(int(lab.is_author))
            y_pred.append(int(cast(int, pred)))

        m = _metrics(y_true, y_pred) if y_true else {k: 0.0 for k in ["tp", "tn", "fp", "fn", "precision", "recall", "f1", "accuracy"]}
        total_labeled = len(labels)
        rows.append(
            {
                "run_path": str(p),
                "model": (payload.get("params") or {}).get("model", ""),
                "uncertain_policy": args.uncertain_policy,
                "labeled_total": total_labeled,
                "matched_used": matched,
                "coverage_used": round(_safe_div(matched, total_labeled), 6),
                "skipped_uncertain": skipped_uncertain,
                "skipped_unlabeled": skipped_unlabeled,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()},
            },
        )

    if args.logreg_results_json is not None:
        payload = json.loads(args.logreg_results_json.expanduser().resolve().read_text(encoding="utf-8"))
        cfg0 = (payload.get("results") or [{}])[0]
        strat = (cfg0.get("threshold_strategies") or {}).get(args.logreg_threshold_strategy) or {}
        fixed = (strat.get("oof_metrics") or {})
        # In this experiment file, oof_metrics are scalars for the positive class (is_author=1).
        rows.append(
            {
                "run_path": str(args.logreg_results_json),
                "model": "logreg(char_tfidf)",
                "uncertain_policy": "n/a",
                "labeled_total": (payload.get("dataset") or {}).get("rows", 0),
                "matched_used": (payload.get("dataset") or {}).get("rows", 0),
                "coverage_used": 1.0,
                "skipped_uncertain": 0,
                "skipped_unlabeled": 0,
                "tp": 0.0,
                "tn": 0.0,
                "fp": 0.0,
                "fn": 0.0,
                "precision": float(fixed.get("precision", 0.0) or 0.0),
                "recall": float(fixed.get("recall", 0.0) or 0.0),
                "f1": float(fixed.get("f1", 0.0) or 0.0),
                "accuracy": float(fixed.get("accuracy", 0.0) or 0.0),
            },
        )

    out_path = args.out_csv
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_path",
        "model",
        "uncertain_policy",
        "labeled_total",
        "matched_used",
        "coverage_used",
        "skipped_uncertain",
        "skipped_unlabeled",
        "tp",
        "tn",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

