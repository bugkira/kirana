#!/usr/bin/env python3
"""Train on Loginov manual labels, evaluate on Bat manual labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42
RUS_VOWELS = set("аеёиоуыэюя")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-book logreg eval: train Loginov, test Bat")
    p.add_argument("--train-labels", type=Path, required=True)
    p.add_argument("--test-labels", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def load_labels(path: Path) -> tuple[list[str], np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = payload.get("labels", [])
    words: list[str] = []
    y: list[int] = []
    for row in labels:
        if not isinstance(row, dict):
            continue
        w = str(row.get("word", "")).strip()
        if not w:
            continue
        words.append(w)
        y.append(1 if bool(row.get("is_author")) else 0)
    return words, np.array(y, dtype=np.int32)


def max_repeat_run(word: str) -> int:
    if not word:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(word)):
        if word[i] == word[i - 1]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def word_stats(word: str) -> dict[str, float]:
    lower = word.lower()
    letters = [c for c in lower if c.isalpha()]
    n_letters = len(letters)
    n_vowels = sum(1 for c in letters if c in RUS_VOWELS)
    return {
        "len_chars": float(len(lower)),
        "hyphen_count": float(lower.count("-")),
        "max_repeat_run": float(max_repeat_run(lower)),
        "has_yo": float("ё" in lower),
        "vowel_ratio": float(n_vowels / n_letters) if n_letters else 0.0,
        "starts_with_pol_prefix": float(lower.startswith("пол") or lower.startswith("полу")),
    }


def build_matrix(
    words: list[str],
    *,
    fit: bool,
    char_vec: TfidfVectorizer | None,
    word_vec: TfidfVectorizer | None,
    stat_vec: DictVectorizer | None,
) -> tuple[csr_matrix, TfidfVectorizer, TfidfVectorizer, DictVectorizer, list[str]]:
    if fit:
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, max_features=5000)
        word_vec = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), max_features=2000)
        stat_vec = DictVectorizer(sparse=True)
        x_char = char_vec.fit_transform(words).tocsr()
        x_word = word_vec.fit_transform(words).tocsr()
        x_stat = stat_vec.fit_transform([word_stats(w) for w in words]).tocsr()
    else:
        if char_vec is None or word_vec is None or stat_vec is None:
            raise ValueError("Vectorizers must be provided when fit=False")
        x_char = char_vec.transform(words).tocsr()
        x_word = word_vec.transform(words).tocsr()
        x_stat = stat_vec.transform([word_stats(w) for w in words]).tocsr()

    x = hstack([x_char, x_word, x_stat]).tocsr()
    names = (
        [f"char::{n}" for n in char_vec.get_feature_names_out()]
        + [f"word::{n}" for n in word_vec.get_feature_names_out()]
        + [f"stat::{n}" for n in stat_vec.get_feature_names_out()]
    )
    return x, char_vec, word_vec, stat_vec, names


def train_with_cv(x_train: csr_matrix, y_train: np.ndarray) -> LogisticRegression:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    c_grid = (0.25, 1.0, 4.0, 8.0)
    cw_grid = (None, "balanced")
    best_score = -1.0
    best_params = (1.0, None)

    for c_val in c_grid:
        for cw in cw_grid:
            fold = []
            for tr, va in cv.split(x_train, y_train):
                model = LogisticRegression(
                    solver="liblinear",
                    max_iter=2000,
                    C=c_val,
                    class_weight=cw,
                    random_state=RANDOM_STATE,
                )
                model.fit(x_train[tr], y_train[tr])
                pred = model.predict(x_train[va])
                fold.append(f1_score(y_train[va], pred, zero_division=0))
            score = float(np.mean(fold))
            if score > best_score:
                best_score = score
                best_params = (c_val, cw)

    c_best, cw_best = best_params
    final = LogisticRegression(
        solver="liblinear",
        max_iter=2000,
        C=c_best,
        class_weight=cw_best,
        random_state=RANDOM_STATE,
    )
    final.fit(x_train, y_train)
    return final


def main() -> int:
    args = parse_args()
    train_words, y_train = load_labels(args.train_labels.expanduser().resolve())
    test_words, y_test = load_labels(args.test_labels.expanduser().resolve())

    x_train, char_vec, word_vec, stat_vec, feat_names = build_matrix(
        train_words, fit=True, char_vec=None, word_vec=None, stat_vec=None
    )
    x_test, _, _, _, _ = build_matrix(
        test_words, fit=False, char_vec=char_vec, word_vec=word_vec, stat_vec=stat_vec
    )

    model = train_with_cv(x_train, y_train)
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    coef = model.coef_[0]
    top_pos = np.argsort(coef)[-20:][::-1]
    top_neg = np.argsort(coef)[:20]

    pred_rows = []
    for w, yt, yp, prob in zip(test_words, y_test, y_pred, y_prob, strict=True):
        pred_rows.append(
            {
                "word": w,
                "y_true": int(yt),
                "y_pred": int(yp),
                "p_author": float(prob),
            },
        )
    pred_rows.sort(key=lambda x: x["p_author"], reverse=True)

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "loginov_train_bat_test_results.json"
    out_json.write_text(
        json.dumps(
            {
                "train_labels": str(args.train_labels),
                "test_labels": str(args.test_labels),
                "train_size": len(train_words),
                "test_size": len(test_words),
                "train_positive": int(y_train.sum()),
                "test_positive": int(y_test.sum()),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "report": report,
                "top_positive_features": [
                    {"feature": feat_names[i], "weight": float(coef[i])} for i in top_pos
                ],
                "top_negative_features": [
                    {"feature": feat_names[i], "weight": float(coef[i])} for i in top_neg
                ],
                "predictions_sorted_by_p_author": pred_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote: {out_json}")
    print(f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

