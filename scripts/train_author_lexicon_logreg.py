#!/usr/bin/env python3
"""Train logistic regression for author-word binary classification."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

RANDOM_STATE = 42
RUS_VOWELS = set("аеёиоуыэюя")


@dataclass(frozen=True)
class FeatureConfig:
    name: str
    use_char_tfidf: bool
    use_word_tfidf: bool
    use_stats: bool


FEATURE_CONFIGS: tuple[FeatureConfig, ...] = (
    FeatureConfig(name="char_tfidf", use_char_tfidf=True, use_word_tfidf=False, use_stats=False),
    FeatureConfig(name="char_plus_word_tfidf", use_char_tfidf=True, use_word_tfidf=True, use_stats=False),
    FeatureConfig(name="char_word_plus_stats", use_char_tfidf=True, use_word_tfidf=True, use_stats=True),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LogReg on author lexicon labels")
    parser.add_argument("--dataset-csv", type=Path, required=True, help="CSV with columns word,is_author")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for reports")
    parser.add_argument("--max-features-char", type=int, default=5000)
    parser.add_argument("--max-features-word", type=int, default=2000)
    parser.add_argument("--outer-folds", type=int, default=5, help="Outer StratifiedKFold splits")
    parser.add_argument("--inner-folds", type=int, default=5, help="Inner CV splits for C/class_weight")
    parser.add_argument(
        "--threshold-eval-size",
        type=float,
        default=0.2,
        help="Eval share inside train fold for inner-eval threshold",
    )
    parser.add_argument("--bootstrap-iters", type=int, default=1000, help="Bootstrap iterations")
    return parser.parse_args()


def load_dataset(path: Path) -> tuple[list[str], np.ndarray]:
    words: list[str] = []
    labels: list[int] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = str(row.get("word", "")).strip()
            if not word:
                continue
            label = int(row.get("is_author", "0"))
            words.append(word)
            labels.append(label)
    if not words:
        raise ValueError(f"No rows loaded from {path}")
    return words, np.array(labels, dtype=np.int32)


def max_repeat_run(word: str) -> int:
    if not word:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(word)):
        if word[i] == word[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def word_stats(word: str) -> dict[str, float]:
    lower = word.lower()
    letters = [c for c in lower if c.isalpha()]
    n_letters = len(letters)
    n_vowels = sum(1 for c in letters if c in RUS_VOWELS)
    n_consonants = n_letters - n_vowels
    n_hyphen = lower.count("-")
    parts = [p for p in lower.split("-") if p]
    return {
        "len_chars": float(len(lower)),
        "len_letters": float(n_letters),
        "hyphen_count": float(n_hyphen),
        "part_count": float(len(parts)),
        "max_repeat_run": float(max_repeat_run(lower)),
        "has_yo": float("ё" in lower),
        "has_non_cyrillic": float(any(not ("а" <= c <= "я" or c in {"ё", "-"}) for c in lower)),
        "vowel_ratio": float(n_vowels / n_letters) if n_letters > 0 else 0.0,
        "consonant_ratio": float(n_consonants / n_letters) if n_letters > 0 else 0.0,
        "ends_with_soft_sign": float(lower.endswith("ь")),
        "starts_with_pol_prefix": float(lower.startswith(("пол", "полу"))),
    }


def build_features(
    words: list[str],
    cfg: FeatureConfig,
    *,
    fit: bool,
    char_vec: TfidfVectorizer | None,
    word_vec: TfidfVectorizer | None,
    stat_vec: DictVectorizer | None,
    max_features_char: int,
    max_features_word: int,
) -> tuple[csr_matrix, TfidfVectorizer | None, TfidfVectorizer | None, DictVectorizer | None, list[str]]:
    matrices: list[csr_matrix] = []
    feature_names: list[str] = []

    if cfg.use_char_tfidf:
        if fit:
            char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                lowercase=True,
                max_features=max_features_char,
            )
            x_char = char_vec.fit_transform(words)
        else:
            if char_vec is None:
                raise ValueError("char_vec is required for transform")
            x_char = char_vec.transform(words)
        matrices.append(x_char.tocsr())
        feature_names.extend([f"char::{n}" for n in char_vec.get_feature_names_out()])

    if cfg.use_word_tfidf:
        if fit:
            word_vec = TfidfVectorizer(
                analyzer="word",
                token_pattern=r"(?u)\b\w+\b",
                ngram_range=(1, 2),
                lowercase=True,
                max_features=max_features_word,
            )
            x_word = word_vec.fit_transform(words)
        else:
            if word_vec is None:
                raise ValueError("word_vec is required for transform")
            x_word = word_vec.transform(words)
        matrices.append(x_word.tocsr())
        feature_names.extend([f"word::{n}" for n in word_vec.get_feature_names_out()])

    if cfg.use_stats:
        stats_dicts = [word_stats(w) for w in words]
        if fit:
            stat_vec = DictVectorizer(sparse=True)
            x_stats = stat_vec.fit_transform(stats_dicts)
        else:
            if stat_vec is None:
                raise ValueError("stat_vec is required for transform")
            x_stats = stat_vec.transform(stats_dicts)
        matrices.append(x_stats.tocsr())
        feature_names.extend([f"stat::{n}" for n in stat_vec.get_feature_names_out()])

    if not matrices:
        raise ValueError("No features enabled")
    x = hstack(matrices).tocsr()
    return x, char_vec, word_vec, stat_vec, feature_names


def evaluate_config(
    words: list[str],
    labels: np.ndarray,
    cfg: FeatureConfig,
    *,
    max_features_char: int,
    max_features_word: int,
    outer_folds: int,
    inner_folds: int,
    threshold_eval_size: float,
    bootstrap_iters: int,
) -> dict[str, object]:
    def safe_splits(y: np.ndarray, requested: int) -> int:
        class_counts = np.bincount(y)
        if len(class_counts) < 2:
            raise ValueError("Need at least two classes")
        min_class = int(np.min(class_counts[class_counts > 0]))
        return max(2, min(requested, min_class))

    def metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(accuracy_score(y_true, y_pred)),
        }

    def best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
        thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], y_prob)))
        best_thr = 0.5
        best_f1 = -1.0
        for thr in thresholds:
            pred = (y_prob >= thr).astype(np.int32)
            score = f1_score(y_true, pred, zero_division=0)
            if float(score) > best_f1:
                best_f1 = float(score)
                best_thr = float(thr)
        return best_thr, best_f1

    def bootstrap_ci(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        iters: int,
        rng_seed: int,
    ) -> dict[str, dict[str, float]]:
        rng = np.random.default_rng(rng_seed)
        n = len(y_true)
        samples = {"precision": [], "recall": [], "f1": [], "accuracy": []}
        for _ in range(iters):
            idx = rng.integers(0, n, size=n)
            m = metrics_from_pred(y_true[idx], y_pred[idx])
            for k in samples:
                samples[k].append(m[k])
        out: dict[str, dict[str, float]] = {}
        for k, vals in samples.items():
            arr = np.array(vals, dtype=np.float64)
            out[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "ci95_low": float(np.quantile(arr, 0.025)),
                "ci95_high": float(np.quantile(arr, 0.975)),
            }
        return out

    outer_n_splits = safe_splits(labels, outer_folds)
    outer_cv = StratifiedKFold(n_splits=outer_n_splits, shuffle=True, random_state=RANDOM_STATE)

    strategy_names = ("fixed_0_5", "train_opt_f1", "inner_eval_f1")
    fold_metrics: dict[str, list[dict[str, float]]] = {k: [] for k in strategy_names}
    fold_thresholds: dict[str, list[float]] = {k: [] for k in strategy_names}
    oof_true: dict[str, list[int]] = {k: [] for k in strategy_names}
    oof_pred: dict[str, list[int]] = {k: [] for k in strategy_names}
    oof_prob: list[float] = []
    selected_params: list[dict[str, object]] = []
    features_total_by_fold: list[int] = []

    c_grid = (0.25, 1.0, 4.0, 8.0)
    cw_grid = (None, "balanced")
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(words, labels), start=1):
        train_words = [words[i] for i in train_idx]
        test_words = [words[i] for i in test_idx]
        y_train = labels[train_idx]
        y_test = labels[test_idx]

        x_train, char_vec, word_vec, stat_vec, feature_names = build_features(
            train_words,
            cfg,
            fit=True,
            char_vec=None,
            word_vec=None,
            stat_vec=None,
            max_features_char=max_features_char,
            max_features_word=max_features_word,
        )
        x_test, _, _, _, _ = build_features(
            test_words,
            cfg,
            fit=False,
            char_vec=char_vec,
            word_vec=word_vec,
            stat_vec=stat_vec,
            max_features_char=max_features_char,
            max_features_word=max_features_word,
        )

        inner_n_splits = safe_splits(y_train, inner_folds)
        inner_cv = StratifiedKFold(
            n_splits=inner_n_splits,
            shuffle=True,
            random_state=RANDOM_STATE + fold_idx,
        )
        best_score = -1.0
        best_params: tuple[float, str | None] = (1.0, None)
        for c_val in c_grid:
            for class_weight in cw_grid:
                inner_scores: list[float] = []
                for tr, va in inner_cv.split(x_train, y_train):
                    model = LogisticRegression(
                        solver="liblinear",
                        max_iter=2000,
                        C=c_val,
                        class_weight=class_weight,
                        random_state=RANDOM_STATE,
                    )
                    model.fit(x_train[tr], y_train[tr])
                    pred = model.predict(x_train[va])
                    inner_scores.append(float(f1_score(y_train[va], pred, zero_division=0)))
                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = (c_val, class_weight)

        best_c, best_cw = best_params
        final_model = LogisticRegression(
            solver="liblinear",
            max_iter=2000,
            C=best_c,
            class_weight=best_cw,
            random_state=RANDOM_STATE,
        )
        final_model.fit(x_train, y_train)
        y_prob_test = final_model.predict_proba(x_test)[:, 1]
        y_prob_train = final_model.predict_proba(x_train)[:, 1]
        oof_prob.extend([float(v) for v in y_prob_test])

        thr_fixed = 0.5
        thr_train_opt, train_opt_f1 = best_threshold(y_train, y_prob_train)

        thr_eval = 0.5
        eval_opt_f1 = 0.0
        eval_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=threshold_eval_size,
            random_state=RANDOM_STATE + 1000 + fold_idx,
        )
        try:
            tr2_idx, ev_idx = next(eval_splitter.split(x_train, y_train))
            model_eval = LogisticRegression(
                solver="liblinear",
                max_iter=2000,
                C=best_c,
                class_weight=best_cw,
                random_state=RANDOM_STATE,
            )
            model_eval.fit(x_train[tr2_idx], y_train[tr2_idx])
            y_prob_eval = model_eval.predict_proba(x_train[ev_idx])[:, 1]
            thr_eval, eval_opt_f1 = best_threshold(y_train[ev_idx], y_prob_eval)
        except ValueError:
            thr_eval = thr_train_opt
            eval_opt_f1 = train_opt_f1

        thresholds = {
            "fixed_0_5": thr_fixed,
            "train_opt_f1": thr_train_opt,
            "inner_eval_f1": thr_eval,
        }
        for strategy, thr in thresholds.items():
            y_pred_fold = (y_prob_test >= thr).astype(np.int32)
            m = metrics_from_pred(y_test, y_pred_fold)
            fold_metrics[strategy].append(m)
            fold_thresholds[strategy].append(float(thr))
            oof_true[strategy].extend([int(v) for v in y_test])
            oof_pred[strategy].extend([int(v) for v in y_pred_fold])

        features_total_by_fold.append(int(x_train.shape[1]))
        selected_params.append(
            {
                "fold": fold_idx,
                "best_cv_f1": best_score,
                "best_params": {"C": best_c, "class_weight": best_cw},
                "threshold_train_opt_f1": float(thr_train_opt),
                "threshold_inner_eval_f1": float(thr_eval),
                "train_opt_f1": float(train_opt_f1),
                "inner_eval_opt_f1": float(eval_opt_f1),
            },
        )

    strategy_summary: dict[str, object] = {}
    for strategy in strategy_names:
        fold_arr = fold_metrics[strategy]
        mean_metrics = {
            metric: float(np.mean([fm[metric] for fm in fold_arr]))
            for metric in ("precision", "recall", "f1", "accuracy")
        }
        std_metrics = {
            metric: float(np.std([fm[metric] for fm in fold_arr]))
            for metric in ("precision", "recall", "f1", "accuracy")
        }
        y_true_np = np.array(oof_true[strategy], dtype=np.int32)
        y_pred_np = np.array(oof_pred[strategy], dtype=np.int32)
        seed_offset = sum(ord(ch) for ch in f"{cfg.name}:{strategy}")
        strategy_summary[strategy] = {
            "threshold_mean": float(np.mean(fold_thresholds[strategy])),
            "threshold_std": float(np.std(fold_thresholds[strategy])),
            "fold_metrics": fold_arr,
            "fold_mean": mean_metrics,
            "fold_std": std_metrics,
            "oof_metrics": metrics_from_pred(y_true_np, y_pred_np),
            "bootstrap": bootstrap_ci(
                y_true_np,
                y_pred_np,
                iters=bootstrap_iters,
                rng_seed=RANDOM_STATE + seed_offset,
            ),
        }

    best_param_counts: dict[tuple[float, str | None], int] = {}
    for row in selected_params:
        params = row["best_params"]
        key = (float(params["C"]), params["class_weight"])
        best_param_counts[key] = best_param_counts.get(key, 0) + 1
    most_common_params = max(best_param_counts.items(), key=lambda kv: kv[1])[0]
    full_x, _, _, _, full_feature_names = build_features(
        words,
        cfg,
        fit=True,
        char_vec=None,
        word_vec=None,
        stat_vec=None,
        max_features_char=max_features_char,
        max_features_word=max_features_word,
    )
    full_model = LogisticRegression(
        solver="liblinear",
        max_iter=2000,
        C=most_common_params[0],
        class_weight=most_common_params[1],
        random_state=RANDOM_STATE,
    )
    full_model.fit(full_x, labels)
    full_coefs = full_model.coef_[0]
    top_pos_idx = np.argsort(full_coefs)[-20:][::-1]
    top_neg_idx = np.argsort(full_coefs)[:20]
    top_positive = [{"feature": full_feature_names[i], "weight": float(full_coefs[i])} for i in top_pos_idx]
    top_negative = [{"feature": full_feature_names[i], "weight": float(full_coefs[i])} for i in top_neg_idx]

    uncertain_predictions = []
    for word, y_true, prob in zip(words, labels, oof_prob, strict=True):
        uncertain_predictions.append(
            {
                "word": word,
                "y_true": int(y_true),
                "p_author": float(prob),
            },
        )
    uncertain_predictions.sort(key=lambda x: abs(x["p_author"] - 0.5))

    return {
        "config": cfg.name,
        "n_samples": int(len(words)),
        "outer_folds": int(outer_n_splits),
        "features_total_mean": float(np.mean(features_total_by_fold)),
        "features_total_std": float(np.std(features_total_by_fold)),
        "selected_params_by_fold": selected_params,
        "threshold_strategies": strategy_summary,
        "top_positive_features": top_positive,
        "top_negative_features": top_negative,
        "uncertain_predictions_near_0_5": uncertain_predictions[:30],
    }


def main() -> int:
    args = parse_args()
    dataset_csv = args.dataset_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    words, labels = load_dataset(dataset_csv)
    overall_stats = {
        "dataset_csv": str(dataset_csv),
        "rows": int(len(words)),
        "positive_count": int(labels.sum()),
        "negative_count": int((labels == 0).sum()),
    }

    results = [
        evaluate_config(
            words,
            labels,
            cfg,
            max_features_char=args.max_features_char,
            max_features_word=args.max_features_word,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
            threshold_eval_size=args.threshold_eval_size,
            bootstrap_iters=args.bootstrap_iters,
        )
        for cfg in FEATURE_CONFIGS
    ]

    def _sort_key(item: dict[str, object]) -> float:
        return float(item["threshold_strategies"]["inner_eval_f1"]["fold_mean"]["f1"])

    results_sorted = sorted(results, key=_sort_key, reverse=True)
    best = results_sorted[0]

    out_json = output_dir / "logreg_experiment_results.json"
    out_json.write_text(
        json.dumps(
            {"dataset": overall_stats, "results": results_sorted, "best_config": best["config"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_path = output_dir / "logreg_experiment_summary.txt"
    lines = [
        f"Dataset: {dataset_csv}",
        f"Rows: {overall_stats['rows']} (pos={overall_stats['positive_count']}, neg={overall_stats['negative_count']})",
        "",
    ]
    for r in results_sorted:
        lines.append(f"{r['config']}:")
        for strategy in ("fixed_0_5", "train_opt_f1", "inner_eval_f1"):
            m = r["threshold_strategies"][strategy]["fold_mean"]
            m_std = r["threshold_strategies"][strategy]["fold_std"]
            thr_mean = r["threshold_strategies"][strategy]["threshold_mean"]
            lines.append(
                f"  {strategy}: f1={m['f1']:.4f}±{m_std['f1']:.4f}, "
                f"precision={m['precision']:.4f}, recall={m['recall']:.4f}, "
                f"accuracy={m['accuracy']:.4f}, threshold_mean={thr_mean:.4f}",
            )
        lines.append("")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote: {out_json}")
    print(f"Wrote: {summary_path}")
    best_f1 = best["threshold_strategies"]["inner_eval_f1"]["fold_mean"]["f1"]
    print(f"Best config: {best['config']} (inner_eval_f1={best_f1:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

