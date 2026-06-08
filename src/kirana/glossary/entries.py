"""Маппинг cold / LLM → строки для ``GlossaryRepository``."""

from __future__ import annotations

from typing import Any


def glossary_entries_payload(
    raw: list[dict[str, Any]],
    classified: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Список dict для ``GlossaryRepository.replace_document_glossary``."""
    if classified:
        raw_by_norm = {str(r["norm"]): r for r in raw if r.get("norm")}
        out: list[dict[str, Any]] = []
        for j in classified:
            norm = str(j.get("norm") or "")
            if not norm:
                continue
            r = raw_by_norm.get(norm, {})
            cls_ = str(j.get("classification") or "uncertain")
            morph = j.get("morphology_guess")
            if cls_ != "author_lexicon" or not isinstance(morph, dict):
                morph = None
            out.append(
                {
                    "norm_key": norm,
                    "classification": cls_,
                    "headword_display": str(j.get("nominative_singular") or norm),
                    "definition": str(j.get("meaning_notes") or ""),
                    "morphology": morph,
                    "examples": list(r.get("examples") or []),
                    "surface_forms": r.get("surface_forms"),
                    "provenance": {
                        "pymorphy_normal_form_hint": j.get("pymorphy_normal_form_hint"),
                        "batch_index": j.get("batch_index"),
                        "classified_at": j.get("classified_at"),
                        "reasons": r.get("reasons"),
                    },
                },
            )
        return out

    return [
        {
            "norm_key": str(r["norm"]),
            "classification": "unclassified",
            "headword_display": str(r["norm"]),
            "definition": "",
            "morphology": None,
            "examples": list(r.get("examples") or []),
            "surface_forms": r.get("surface_forms"),
            "provenance": {"reasons": r.get("reasons"), "cold_only": True},
        }
        for r in raw
        if r.get("norm")
    ]
