"""Эвристики как указки + Natasha NER как основной слой (без дубля одного спана в двух ролях).

1. **Эвристики** находят кандидатов по заглавным / титулам; пересечение с NER попадает в
   ``ProperNameCandidate.heuristic_guides`` у строк из ``ner_candidates``.
2. **Natasha** даёт офсеты и тип (PER/LOC/ORG) — это ``ner_candidates``.
3. Эвристика **без** пересечения с Natasha — ``heuristic_hints_only`` (следующий проход GLiNER).
4. **Morph**: pymorphy3 + ``span.normal`` Natasha; в NER-строки подмешиваются поверхности пересекшихся эвристик.

Функция :func:`gliner_disambiguation_payload` готовит контексты для классификатора (поле ``tier``).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import pymorphy3  # type: ignore[import-untyped]
from natasha import (  # type: ignore[import-untyped]
    PER,
    Doc,
    MorphVocab,
    NamesExtractor,
    NewsEmbedding,
    NewsMorphTagger,
    NewsNERTagger,
    NewsSyntaxParser,
    Segmenter,
)

# Слово с заглавной (в т.ч. через дефис: Санкт-Петербург, как две части — отдельно в тексте).
_CAP: str = r"[А-ЯЁ][а-яё]*(?:-[А-ЯЁ][а-яё]*)*"
_MIN_SURFACE_CHARS = 2
_MIN_HYPHEN_PARTS = 2
_MIN_WORDS_TO_TRIM_SENTENCE_START = 2
# До двух строчных «титулов» перед именем: княгиня Дарья Петровна
_RE_TITLE_THEN_NAME = re.compile(
    rf"(?P<whole>\b(?:[а-яё]{{2,25}}\s+){{0,2}}(?P<core>{_CAP}(?:\s+{_CAP}){{0,3}})\b)",
)
_RE_CAP_SEQUENCE = re.compile(rf"\b(?P<core>{_CAP}(?:\s+{_CAP}){{0,3}})\b")
_RE_INITIALS_SURNAME = re.compile(
    r"\b[А-ЯЁ]\.\s*[А-ЯЁ]\.\s*(?P<core>[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+)?)\b",
)

_CY_LETTER = re.compile(r"[А-Яа-яЁё]")

# Эвристика по заглавным: первое слово предложения отбрасываем (заглавная там неинформативна).
# Если после него остаётся цепочка «Слово Слово», она остаётся; одно слово в начале предложения не берём.
# Инициалы «И. И. Иванов» — отдельное правило, без отсечения по началу предложения.

_natasha_holder: list[dict[str, Any] | None] = [None]


def _get_natasha_bundle() -> dict[str, Any]:
    if _natasha_holder[0] is None:
        segmenter = Segmenter()
        morph_vocab = MorphVocab()
        emb = NewsEmbedding()
        morph_tagger = NewsMorphTagger(emb)
        syntax_parser = NewsSyntaxParser(emb)
        ner_tagger = NewsNERTagger(emb)
        names_extractor = NamesExtractor(morph_vocab)
        _natasha_holder[0] = {
            "segmenter": segmenter,
            "morph_vocab": morph_vocab,
            "morph_tagger": morph_tagger,
            "syntax_parser": syntax_parser,
            "ner_tagger": ner_tagger,
            "names_extractor": names_extractor,
            "PER": PER,
        }
    return _natasha_holder[0]


def _sentence_start_indices(text: str) -> set[int]:
    starts = {0}
    for m in re.finditer(r"(?<=[.!?…])\s+", text):
        starts.add(m.end())
    for m in re.finditer(r"\n+", text):
        starts.add(m.end())
    return starts


def _is_sentence_initial(text: str, start: int, sent_starts: set[int]) -> bool:
    if start in sent_starts:
        return True
    # «После закрывающей кавычки/скобки и пробела»
    i = start
    while i > 0 and text[i - 1] in " \t":
        i -= 1
    if i == 0:
        return True
    if i > 0 and text[i - 1] in "»”)":
        j = i - 1
        while j > 0 and text[j - 1] in " \t":
            j -= 1
        if j == 0 or text[j - 1] in ".!?…":
            return True
    return False


_HEURISTIC_TRIM_FIRST_WORD_IF_SENTENCE_START: frozenset[str] = frozenset(
    {"heuristic_cap_sequence", "heuristic_title_then_name"},
)


def _hyphenated_cyrillic_name_token(word: str) -> bool:
    """Составные имена (Ероол-Гуем): pymorphy даёт мусор вроде «ероол-гуесть» — не разбираем."""
    if "-" not in word:
        return False
    parts = [p for p in word.split("-") if p]
    return len(parts) >= _MIN_HYPHEN_PARTS and all(_CY_LETTER.search(p) for p in parts)


def _starts_with_ru_upper(word: str) -> bool:
    return bool(word) and word[0] in "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"


def _unique_strings_casefold_ordered(values: list[str]) -> list[str]:
    """Убирает дубли, совпадающие по casefold (Творец / творец), порядок — первый выигрывает."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        s = raw.strip()
        if not s:
            continue
        key = s.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _pymorphy_forms_and_genders(surface: str, morph: pymorphy3.MorphAnalyzer) -> tuple[list[str], list[str]]:
    """Морфология по токенам: в многословных цепочках — только с заглавной (имя), без дефисных КИ."""
    forms: set[str] = set()
    genders: set[str] = set()
    chunks = surface.replace("\u00a0", " ").split()
    multiword = len(chunks) > 1
    for raw in chunks:
        word = raw.strip("-.,:;\"'«»")
        if not word or not _CY_LETTER.search(word):
            continue
        if _hyphenated_cyrillic_name_token(word):
            continue
        if multiword and not _starts_with_ru_upper(word):
            continue
        parses = morph.parse(word)
        if not parses:
            continue
        p = parses[0]
        forms.add(p.normal_form)
        forms.add(word)
        if p.tag.gender is not None:
            genders.add(str(p.tag.gender))
    return sorted(forms), sorted(genders)


def _heuristic_match_span(m: re.Match[str], source: str) -> tuple[int, int]:
    if source == "heuristic_initials_surname":
        return m.span(0)
    if "whole" in m.groupdict():
        return m.start("whole"), m.end("whole")
    return m.start("core"), m.end("core")


def _trim_first_word_if_sentence_start_cap_chain(  # noqa: PLR0911
    text: str,
    start: int,
    end: int,
    surface: str,
    sent_starts: set[int],
    rule_source: str,
) -> tuple[int, int, str, str] | None:
    """В начале предложения первое слово не считаем; если дальше остаётся цепочка С Заглавной — берём её."""
    unchanged = (start, end, surface, rule_source)
    if rule_source not in _HEURISTIC_TRIM_FIRST_WORD_IF_SENTENCE_START:
        return unchanged
    if not _is_sentence_initial(text, start, sent_starts):
        return unchanged
    parts = surface.split()
    if len(parts) < _MIN_WORDS_TO_TRIM_SENTENCE_START:
        return None
    new_start = start + len(parts[0])
    while new_start < len(text) and text[new_start] in " \t":
        new_start += 1
    if new_start >= end:
        return None
    m2 = _RE_CAP_SEQUENCE.match(text, new_start)
    if m2 is None or m2.end() > end:
        return None
    return (new_start, m2.end(), m2.group(), "heuristic_cap_sequence")


def _skip_heuristic_match(surface: str) -> bool:
    return len(surface.strip()) < _MIN_SURFACE_CHARS


def _merge_non_overlapping(
    raw: list[tuple[int, int, str, str]],
) -> list[tuple[int, int, str, str]]:
    """Длиннее и левее — приоритет; отбрасываем перекрытия."""
    ordered = sorted(raw, key=lambda t: (t[0], -(t[1] - t[0])))
    out: list[tuple[int, int, str, str]] = []
    last_end = -1
    for start, end, surface, source in ordered:
        if start < last_end:
            continue
        out.append((start, end, surface, source))
        last_end = end
    return sorted(out, key=lambda t: t[0])


def _heuristic_raw_spans(text: str) -> list[tuple[int, int, str, str]]:
    found: list[tuple[int, int, str, str]] = []
    sent_starts = _sentence_start_indices(text)

    for rx, rule_source in (
        (_RE_TITLE_THEN_NAME, "heuristic_title_then_name"),
        (_RE_CAP_SEQUENCE, "heuristic_cap_sequence"),
        (_RE_INITIALS_SURNAME, "heuristic_initials_surname"),
    ):
        for m in rx.finditer(text):
            start, end = _heuristic_match_span(m, rule_source)
            surface = text[start:end]
            trimmed = _trim_first_word_if_sentence_start_cap_chain(
                text,
                start,
                end,
                surface,
                sent_starts,
                rule_source,
            )
            if trimmed is None:
                continue
            start, end, surface, out_source = trimmed
            if _skip_heuristic_match(surface):
                continue
            found.append((start, end, surface, out_source))

    return _merge_non_overlapping(found)


def _genders_from_natasha_span(span: Any) -> list[str]:
    g: set[str] = set()
    for token in getattr(span, "tokens", []) or []:
        feats = getattr(token, "feats", None)
        if feats is None:
            continue
        s = str(feats)
        for part in ("Masc", "Fem", "Neut"):
            if part in s:
                g.add(part.lower())
    return sorted(g)


def _natasha_span_rows(text: str, bundle: dict[str, Any]) -> list[tuple[int, int, str, str, list[str], list[str]]]:
    """Один проход Doc: NER + normalize + факты для PER."""
    doc = Doc(text)
    doc.segment(bundle["segmenter"])
    doc.tag_morph(bundle["morph_tagger"])
    doc.parse_syntax(bundle["syntax_parser"])
    doc.tag_ner(bundle["ner_tagger"])
    morph_vocab = bundle["morph_vocab"]
    names = bundle["names_extractor"]
    per = bundle["PER"]

    rows: list[tuple[int, int, str, str, list[str], list[str]]] = []
    for span in doc.spans:
        span.normalize(morph_vocab)
        surface = text[span.start : span.stop]
        ner_type = str(span.type)
        extra_forms: list[str] = []
        normal = getattr(span, "normal", None)
        if isinstance(normal, str) and normal.strip():
            extra_forms.append(normal.strip())
        if span.type == per:
            try:
                span.extract_fact(names)
                fact = getattr(span, "fact", None)
                if fact is not None and hasattr(fact, "as_dict"):
                    extra_forms.extend(
                        v.strip()
                        for v in fact.as_dict.values()
                        if isinstance(v, str) and v.strip()
                    )
            except (AttributeError, ValueError, TypeError):
                pass
        genders = _genders_from_natasha_span(span)
        rows.append((span.start, span.stop, surface, ner_type, extra_forms, genders))
    return rows


def _spans_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 < b1 and b0 < a1


def _build_proper_name_candidate(  # noqa: PLR0913
    text: str,
    sent_starts: set[int],
    morph: pymorphy3.MorphAnalyzer,
    start: int,
    end: int,
    surface: str,
    *,
    source: str,
    natasha_type: str | None,
    natasha_extra_forms: list[str],
    natasha_genders: list[str],
    auxiliary_surfaces: list[str],
    heuristic_guides: tuple[str, ...],
) -> ProperNameCandidate:
    """auxiliary_surfaces — пересекающиеся эвристические поверхности (только строки в lexical_hints)."""
    py_forms, py_g = _pymorphy_forms_and_genders(surface, morph)
    form_chain: list[str] = [surface.strip(), *natasha_extra_forms, *sorted(py_forms)]
    surf_cf = surface.strip().casefold()
    for aux in auxiliary_surfaces:
        a = aux.strip()
        if a and a.casefold() != surf_cf:
            form_chain.append(a)
    nominative_forms = tuple(_unique_strings_casefold_ordered(form_chain))

    genders: set[str] = {g.lower() for g in natasha_genders}
    genders.update(x.lower() for x in py_g)

    return ProperNameCandidate(
        start=start,
        end=end,
        surface=surface,
        source=source,
        sentence_initial=_is_sentence_initial(text, start, sent_starts),
        natasha_ner_type=natasha_type,
        nominative_forms=nominative_forms,
        gender_hints=tuple(sorted(genders)),
        heuristic_guides=heuristic_guides,
    )


@dataclass(frozen=True)
class ProperNameCandidate:
    start: int
    end: int
    surface: str
    source: str
    sentence_initial: bool
    """Грубый признак: начало совпало с эвристикой старта предложения (выше шум)."""
    natasha_ner_type: str | None
    """PER / LOC / ORG из Natasha; для чистых эвристических подсказок — None."""
    nominative_forms: tuple[str, ...]
    gender_hints: tuple[str, ...]
    """Смешанные теги pymorphy (masc/femn/neut) и эвристики Natasha (masc/fem/neut)."""
    heuristic_guides: tuple[str, ...]
    """Какие эвристики пересеклись с этим спаном (только для строк из ``ner_candidates``)."""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProperNameExtraction:
    """Эвристика даёт подсказки; итоговые якоря — Natasha. Без дублирования одного спана в двух ролях."""

    ner_candidates: tuple[ProperNameCandidate, ...]
    """Спаны Natasha NER; в ``heuristic_guides`` — какие эвристики пересеклись (указки)."""
    heuristic_hints_only: tuple[ProperNameCandidate, ...]
    """Эвристика без пересечения с Natasha — на следующий проход (GLiNER и т.д.)."""

    def as_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "ner_candidates": [c.as_dict() for c in self.ner_candidates],
            "heuristic_hints_only": [c.as_dict() for c in self.heuristic_hints_only],
        }


def extract_proper_name_candidates(text: str) -> ProperNameExtraction:
    """Сначала эвристики как указки, Natasha — фильтр/основа; подсказки без NER — отдельным списком."""
    morph = pymorphy3.MorphAnalyzer()
    sent_starts = _sentence_start_indices(text)
    bundle = _get_natasha_bundle()
    heuristics = _heuristic_raw_spans(text)
    ner_rows = _natasha_span_rows(text, bundle)

    ner_candidates: list[ProperNameCandidate] = []
    for start, end, surface, ner_type, extra_forms, ng in ner_rows:
        overlapping = [h for h in heuristics if _spans_overlap(start, end, h[0], h[1])]
        guides = tuple(sorted({h[3] for h in overlapping}))
        aux_surfaces = [h[2] for h in overlapping]
        ner_candidates.append(
            _build_proper_name_candidate(
                text,
                sent_starts,
                morph,
                start,
                end,
                surface,
                source="natasha_ner",
                natasha_type=ner_type,
                natasha_extra_forms=extra_forms,
                natasha_genders=ng,
                auxiliary_surfaces=aux_surfaces,
                heuristic_guides=guides,
            ),
        )
    ner_candidates.sort(key=lambda c: (c.start, c.end))

    hints_only: list[ProperNameCandidate] = []
    for hs, he, hsf, hrule in heuristics:
        if any(_spans_overlap(hs, he, ns, ne) for ns, ne, *_ in ner_rows):
            continue
        hints_only.append(
            _build_proper_name_candidate(
                text,
                sent_starts,
                morph,
                hs,
                he,
                hsf,
                source=hrule,
                natasha_type=None,
                natasha_extra_forms=[],
                natasha_genders=[],
                auxiliary_surfaces=[],
                heuristic_guides=(),
            ),
        )
    hints_only.sort(key=lambda c: (c.start, c.end))

    return ProperNameExtraction(
        ner_candidates=tuple(ner_candidates),
        heuristic_hints_only=tuple(hints_only),
    )


def gliner_disambiguation_payload(
    text: str,
    candidates: list[ProperNameCandidate],
    *,
    window: int = 120,
    tier: str | None = None,
) -> list[dict[str, Any]]:
    """Фрагменты для второго прохода GLiNER (или другого классификатора) по контексту.

    В каждой записи: ``context`` — окно вокруг кандидата; ``lexical_hints`` — формы из pymorphy
    и Natasha для подстановки в промпт или фильтра постобработки.
    """
    n = len(text)
    out: list[dict[str, Any]] = []
    for c in candidates:
        lo = max(0, c.start - window)
        hi = min(n, c.end + window)
        ctx = text[lo:hi]
        row: dict[str, Any] = {
            "start_in_doc": c.start,
            "end_in_doc": c.end,
            "surface": c.surface,
            "context": ctx,
            "context_span": [lo, hi],
            "lexical_hints": list(c.nominative_forms),
            "gender_hints": list(c.gender_hints),
            "source": c.source,
            "natasha_ner_type": c.natasha_ner_type,
            "sentence_initial": c.sentence_initial,
            "heuristic_guides": list(c.heuristic_guides),
        }
        if tier is not None:
            row["tier"] = tier
        out.append(row)
    return out
