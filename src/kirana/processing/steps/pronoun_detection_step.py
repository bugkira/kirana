# src/kirana/processing/steps/pronoun_detection_step.py

"""Детерминированный детектор личных местоимений 3-го лица.

Добавляет местоимения в fragment.entities перед этапом кореференции,
чтобы LLM-coref мог связать «он», «она», «они» с каноническими
персонажами из реестра.
"""

import logging
import re

from kirana.processing.common.models import TextFragment

logger = logging.getLogger(__name__)

PRONOUN_DETECTOR_MODEL = "pronoun_detector"

_PRONOUNS_3RD_PERSON: set[str] = {
    "он", "она", "оно", "они",
    "его", "её", "ее", "их",
    "ему", "ей", "им",
    "него", "неё", "нее", "них",
    "нему", "ней", "ним",
    "нём", "нем",
    "ими", "ними",
}

_PRONOUN_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(_PRONOUNS_3RD_PERSON, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _overlaps_existing(
    start: int,
    end: int,
    existing: list[dict],
) -> bool:
    """True if [start, end) overlaps any entity span already in the list."""
    for ent in existing:
        es = ent.get("start_offset_in_chunk")
        ee = ent.get("end_offset_in_chunk")
        if es is None or ee is None:
            continue
        if start < ee and end > es:
            return True
    return False


def detect_pronouns(fragments: list[TextFragment]) -> int:
    """Add 3rd-person pronoun mentions to fragment.entities in-place.

    Returns total number of pronouns added across all fragments.
    """
    total_added = 0
    for fragment in fragments:
        text = fragment.text
        if not text:
            continue
        added = 0
        for match in _PRONOUN_PATTERN.finditer(text):
            start = match.start()
            end = match.end()
            if _overlaps_existing(start, end, fragment.entities):
                continue
            fragment.entities.append(
                {
                    "entity_text": match.group(),
                    "entity_type": "PERSON",
                    "start_offset_in_chunk": start,
                    "end_offset_in_chunk": end,
                    "ner_model_used": PRONOUN_DETECTOR_MODEL,
                    "confidence_score": 1.0,
                }
            )
            added += 1
        total_added += added
    if total_added:
        logger.info(
            "Pronoun detection: добавлено %d местоимений в %d фрагментах",
            total_added,
            len(fragments),
        )
    return total_added
