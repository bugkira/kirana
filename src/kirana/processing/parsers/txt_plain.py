# src/kirana/processing/parsers/txt_plain.py
"""Плоский TXT: разделители сцен «* * *» на отдельной строке и лёгкие метаданные по шапке."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from kirana.processing.common.models import (
    ExtractedMetadata,
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import FileAccessError
from kirana.processing.parsers.base import BaseParser

logger = logging.getLogger(__name__)

# --- Константы эвристик ---
_HEAD_CHARS = 12_000
_LANG_SAMPLE = 8_000
_MIN_LETTERS_FOR_LANG = 40
_CY_RATIO_RU = 0.35
_CY_RATIO_EN_MAX = 0.05
_HEAD_LINE_CAP = 400
_AUTHOR_SCAN_LINES = 40
_TITLE_FALLBACK_SCAN = 80
_TITLE_MIN_LEN = 5
_TITLE_MAX_LEN = 200
_UNIT_TITLE_SHORT_MAX = 100
_UNIT_BODY_PREFIX = 120
_UNIT_TITLE_TRUNC = 77
_UNIT_TITLE_ELLIPSIS_LEN = 80
_AUTHOR_NAME_PARTS = 2

# Строка-разделитель: только звёздочки (допускаются пробелы вокруг звёзд).
_STAR_SEPARATOR_LINE = re.compile(r"^\s*\*\s*\*\s*\*\s*$")
# Оглавление «Глава 1» … в начале файла (как у Логинова).
_CHAPTER_TOC_LINE = re.compile(r"^Глава\s+\d+\s*$", re.IGNORECASE)
# Имя автора вроде «Святослав Логинов» (кириллица / латиница, 2–5 слов).
_AUTHOR_LINE = re.compile(
    r"^[А-ЯЁA-Z][а-яёa-z\-']*(?:\s+[А-ЯЁA-Z][а-яёa-z\-']*){1,4}$",
)


def _nominative_two_word_author(ln: str) -> bool:
    """После оглавления «Глава N» автор обычно в именительном («Имя Фамилия»), не посвящение в дательном."""
    if not _AUTHOR_LINE.match(ln):
        return False
    parts = ln.split()
    if len(parts) != _AUTHOR_NAME_PARTS:
        return False
    w1 = parts[0].lower()
    if w1.endswith(("ому", "ему", "ой", "ей", "ую", "юю", "ым", "им")):
        return False
    return True


def read_plaintext_file(filepath: Path) -> str:
    """Читает текст: utf-8-sig / utf-8 / cp1251, иначе utf-8 с заменой."""
    data = filepath.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            decoded = data.decode(enc)
        except UnicodeDecodeError:
            continue
        # utf-8 без -sig иногда оставляет U+FEFF первым символом
        return decoded.lstrip("\ufeff")
    return data.decode("utf-8", errors="replace").lstrip("\ufeff")


def split_txt_by_star_lines(raw: str) -> list[str]:
    """Делит файл по строкам, состоящим только из «* * *» (типичный разделитель сцен)."""
    lines = raw.splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if _STAR_SEPARATOR_LINE.match(line):
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)
    return ["\n".join(part).strip() for part in blocks if "\n".join(part).strip()]


def _guess_language_from_sample(sample: str) -> str | None:
    letters = [c for c in sample if c.isalpha()]
    if len(letters) < _MIN_LETTERS_FOR_LANG:
        return None
    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04ff" or c in "Ёё")
    ratio = cyrillic / len(letters)
    if ratio > _CY_RATIO_RU:
        return "ru"
    if ratio < _CY_RATIO_EN_MAX:
        return "en"
    return None


def _title_line_candidate(line: str) -> bool:
    if not (_TITLE_MIN_LEN <= len(line) <= _TITLE_MAX_LEN):
        return False
    low = line.lower()
    bad_prefix = low == "annotation" or low.startswith(("аннотация", "эта ", "this ", "the "))
    if bad_prefix or _CHAPTER_TOC_LINE.match(line) or _AUTHOR_LINE.match(line):
        return False
    return any(ch.isalpha() for ch in line)


def _last_chapter_toc_index(head_lines: list[str]) -> int:
    last = -1
    for i, ln in enumerate(head_lines[:_HEAD_LINE_CAP]):
        if _CHAPTER_TOC_LINE.match(ln):
            last = i
    return last


def _author_title_from_toc_tail(head_lines: list[str], last_chapter_idx: int) -> tuple[list[str], str | None]:
    tail = head_lines[last_chapter_idx + 1 : last_chapter_idx + 25]
    for i, ln in enumerate(tail):
        if not _nominative_two_word_author(ln):
            continue
        authors = [ln]
        title: str | None = None
        for nxt in tail[i + 1 : i + 6]:
            if _title_line_candidate(nxt) and nxt != ln:
                title = nxt
                break
        return (authors, title)
    return ([], None)


def _scan_author_prefix(head_lines: list[str]) -> list[str]:
    for ln in head_lines[:_AUTHOR_SCAN_LINES]:
        if _nominative_two_word_author(ln):
            return [ln]
    return []


def _scan_title_fallback(head_lines: list[str], authors: list[str]) -> str | None:
    for ln in head_lines[:_TITLE_FALLBACK_SCAN]:
        if _title_line_candidate(ln) and ln not in authors:
            return ln
    return None


def extract_txt_metadata(text: str, *, filename_stem: str) -> ExtractedMetadata:
    """Эвристики по началу файла: автор/название после блока «Глава N», иначе — из имени файла."""
    head = text[:_HEAD_CHARS]
    head_lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    head_lines = [ln for ln in head_lines if not _STAR_SEPARATOR_LINE.match(ln)]

    last_chapter_idx = _last_chapter_toc_index(head_lines)
    title: str | None = None
    authors: list[str] = []

    if last_chapter_idx >= 0:
        authors, title = _author_title_from_toc_tail(head_lines, last_chapter_idx)

    if not authors:
        authors = _scan_author_prefix(head_lines)

    if not title:
        title = _scan_title_fallback(head_lines, authors)

    if not title:
        title = filename_stem.replace("_", " ").strip() or None

    language = _guess_language_from_sample(text[:_LANG_SAMPLE])
    raw: dict = {
        "section_split": "asterisk_triplet_line",
        "filename_stem": filename_stem,
    }
    if last_chapter_idx >= 0:
        raw["detected_chapter_toc"] = True

    return ExtractedMetadata(
        title=title,
        authors=authors,
        language=language,
        raw=raw,
    )


def _section_display_title(order: int, body: str) -> str:
    first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
    if first_line and len(first_line) <= _UNIT_TITLE_SHORT_MAX and "\n" not in body[:_UNIT_BODY_PREFIX]:
        return first_line
    if first_line:
        if len(first_line) > _UNIT_TITLE_ELLIPSIS_LEN:
            return first_line[:_UNIT_TITLE_TRUNC] + "…"
        return first_line
    return f"Часть {order + 1}"


class TxtPlainParser(BaseParser):
    """TXT без разметки: чтение файла, сцены по «* * *», заголовок секции — первая строка (усечённо)."""

    @classmethod
    def get_supported_formats(cls) -> list[str]:
        return ["txt"]

    async def parse(
        self,
        *,
        filepath: str,
        context: ProcessedDocContext,
    ) -> list[StructuredUnitInternal]:
        path = Path(filepath)
        logger.info("TxtPlainParser: %s", filepath)
        try:
            raw = read_plaintext_file(path)
        except OSError as e:
            msg = f"Не удалось прочитать txt файл: {filepath}"
            raise FileAccessError(
                msg,
                source_id=str(context.source_id) if context.source_id else None,
            ) from e

        sections = split_txt_by_star_lines(raw)
        if not sections:
            sections = [raw.strip()] if raw.strip() else []

        units: list[StructuredUnitInternal] = []
        for order, body in enumerate(sections):
            unit_title = _section_display_title(order, body)
            units.append(
                StructuredUnitInternal(
                    unit_type="txt_section",
                    sequence_order=order,
                    title=unit_title,
                    text_content=body,
                    level=0,
                    parsing_method="txt_plain",
                    source_id=context.source_id,
                ),
            )
        return units
