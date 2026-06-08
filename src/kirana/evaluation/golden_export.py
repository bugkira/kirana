"""Нормализация и экспорт записей в формат ``golden_cases.json``."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from kirana.evaluation.models import ChunkSuitability, QAPair, QAQualityVerdict


def normalize_for_substring(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def validate_quotes_in_chunk(quotes: list[str], chunk_text: str) -> tuple[bool, list[str]]:
    ct = normalize_for_substring(chunk_text)
    bad: list[str] = []
    for q in quotes:
        qn = normalize_for_substring(q)
        if not qn or qn not in ct:
            bad.append(q)
    return (len(bad) == 0, bad)


def slugify(text: str, max_len: int = 40) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^\w\s\-]", "", s, flags=re.UNICODE)
    s = re.sub(r"[\s_]+", "-", s).strip("-")
    return (s[:max_len] or "case").strip("-") or "case"


def golden_case_dict_from_qa(
    *,
    qa: QAPair,
    source_id: str,
    chunk_id: str,
    model_name: str,
    case_index: int,
    suitability: ChunkSuitability | None = None,
    quality: QAQualityVerdict | None = None,
) -> dict[str, Any]:
    """Одна запись для массива ``golden_cases.json``."""
    base = slugify(qa.question)
    digest = hashlib.sha256(f"{chunk_id}:{qa.question}".encode("utf-8")).hexdigest()[:10]
    case_id = f"synth-{base}-{digest}"
    note_parts = [
        "synthetic-from-qdrant-v2",
        f"model={model_name}",
        f"difficulty={qa.difficulty}",
        f"type={qa.question_type}",
        f"idx={case_index}",
    ]
    if suitability is not None:
        note_parts.extend(
            [
                f"user_intent={suitability.user_intent}",
                f"suitability_score={suitability.quality_score:.2f}",
                f"suitability_reason={suitability.reason}",
            ],
        )
    if quality is not None:
        note_parts.extend(
            [
                f"quality_score={quality.score:.2f}",
                f"quality_reason={quality.reject_reason or 'accepted'}",
            ],
        )
    notes = " | ".join(note_parts)

    return {
        "case_id": case_id,
        "source_id": str(source_id),
        "question": qa.question.strip(),
        # Semantic retrieval is evaluated by gold_chunk_id rank. Quotes from the generator
        # are explanatory evidence only; exporting them as hard checks would turn the eval
        # back into exact-match/extractive QA.
        "must_have_quotes": [],
        # Semantic retrieval is evaluated by gold_chunk_id rank. Keywords are legacy/report-only
        # and should not turn this dataset into lexical matching.
        "must_have_keywords": [],
        "notes": notes,
        "gold_chunk_id": str(chunk_id),
    }
