"""Cold selection of glossary / author-lexicon candidates (OOV + optional capitalized).

Логика совместима с прежним ``author_lexicon_cold_select``; для CLI см. ``kirana.tools.glossary_cold_select``.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone as _timezone

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    UTC = _timezone.utc  # type: ignore[assignment]
from pathlib import Path
from typing import Any

import numpy as np
from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]
from rapidfuzz.distance import JaroWinkler, Levenshtein
from razdel import tokenize as razdel_tokenize
from sklearn.cluster import AgglomerativeClustering
from spylls.hunspell import Dictionary

logger = logging.getLogger(__name__)

# Кириллические слова; дефисы внутри токена (по-ни-че-му, тукка-ррр) — одна поверхность.
CYRILLIC_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
SENTENCE_END_RE = re.compile(r"[.!?…]+")
RUSSIAN_CLITIC_POSTFIXES: tuple[str, ...] = ("-то",)
MIN_HYPHEN_PARTS = 2
_KNOWN_LOWER_CACHE: frozenset[str] | None = None
_EXTRA_KNOWN_LOWER_CACHE: dict[tuple[bool, str | None, str | None, bool, str | None], frozenset[str]] = {}
_HUNSPELL_DICT_CACHE: dict[tuple[bool, str | None, str | None], Dictionary | None] = {}

# Буквы для порождения вариантов Левенштейна-1 (нижний регистр).
_CYR_SUBST_CHARS: tuple[str, ...] = tuple(sorted(set("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")))

# Грубое отсечение типичных флексий (нарицательные / лорные склонения в духе -ов, -ами).
# Порядок: длинные суффиксы первыми. Не претендует на полноту — см. PoC.
_STEM_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        (
            "иями",
            "ями",
            "ами",
            "ими",
            "ах",
            "ях",
            "ов",
            "ев",
            "ам",
            "ям",
            "ом",
            "ем",
            "ой",
            "ей",
            "ую",
            "юю",
            "им",
            "ым",
            "ый",
            "ий",
            "ая",
            "яя",
            "ое",
            "ее",
            "ые",
            "ие",
            "а",
            "я",
            "у",
            "ю",
            "е",
            "ы",
            "и",
            "о",
            "ь",
        ),
        key=len,
        reverse=True,
    ),
)


@dataclass(frozen=True)
class GlossaryColdConfig:
    """Параметры ``extract_candidates`` для пайплайна и тестов."""

    oov_mode: str = "known"
    oov_threshold: float = 0.2
    min_len: int = 3
    examples_per_candidate: int = 5
    drop_all_caps: bool = False
    yo_to_e: bool = False
    use_capitalized: bool = False
    min_lower_start_ratio: float = 0.15
    merge_oov_mode: str = "stem"
    stem_min_len: int = 4
    merge_oov_jw_distance_threshold: float = 0.12
    merge_oov_jw_prefix_len: int = 3
    merge_oov_lexeme_max_parses: int = 5
    filter_oov_near_known: bool = True
    oov_near_known_max_edits: int = 2
    oov_near_known_check_all_surfaces: bool = False
    filter_oov_hyphen_known_parts: bool = True
    filter_oov_pol_prefix_known_base: bool = True
    enable_hunspell_ru: bool = True
    hunspell_aff_path: str | None = None
    hunspell_dic_path: str | None = None
    enable_aot_morph_dict: bool = True
    aot_word_data_path: str | None = None
    filter_oov_likely_typo: bool = False
    oov_likely_typo_max_edits: int = 2
    oov_likely_typo_max_suggestions: int = 5
    min_occurrences: int = 2
    min_occurrences_scope: str = "oov"


@dataclass
class Candidate:
    """norm — ключ группировки: для OOV — нормализованная поверхность (не лемма парсера); иначе лемма pymorphy."""

    norm: str
    count: int
    lower_first_count: int
    reasons: set[str]
    surface_counts: Counter[str]
    examples: list[str]


def _is_cyrillic_word(token: str) -> bool:
    return bool(CYRILLIC_WORD_RE.fullmatch(token))


def _strip_russian_clitic_postfix(token: str) -> str:
    """Снимает дефисный клитик-постфикс (напр. ``-то``), если базовая форма кириллическая."""
    low = token.lower()
    for postfix in RUSSIAN_CLITIC_POSTFIXES:
        if not low.endswith(postfix):
            continue
        base = token[: -len(postfix)]
        if _is_cyrillic_word(base):
            return base
    return token


def _snippet(line: str, start: int, end: int, *, radius: int = 70) -> str:
    left = max(0, start - radius)
    right = min(len(line), end + radius)
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(line) else ""
    return f"{prefix}{line[left:right].strip()}{suffix}"


def extract_candidates_with_config(
    text: str,
    morph: MorphAnalyzer,
    config: GlossaryColdConfig,
) -> tuple[dict[str, Candidate], dict[str, Any]]:
    """Обёртка над ``extract_candidates`` с frozen-конфигом."""
    return extract_candidates(
        text=text,
        morph=morph,
        oov_mode=config.oov_mode,
        oov_threshold=config.oov_threshold,
        min_len=config.min_len,
        examples_per_candidate=config.examples_per_candidate,
        drop_all_caps=config.drop_all_caps,
        yo_to_e=config.yo_to_e,
        use_capitalized=config.use_capitalized,
        min_lower_start_ratio=config.min_lower_start_ratio,
        merge_oov_mode=config.merge_oov_mode,
        stem_min_len=config.stem_min_len,
        merge_oov_jw_distance_threshold=config.merge_oov_jw_distance_threshold,
        merge_oov_jw_prefix_len=config.merge_oov_jw_prefix_len,
        merge_oov_lexeme_max_parses=config.merge_oov_lexeme_max_parses,
        filter_oov_near_known=config.filter_oov_near_known,
        oov_near_known_max_edits=config.oov_near_known_max_edits,
        oov_near_known_check_all_surfaces=config.oov_near_known_check_all_surfaces,
        filter_oov_hyphen_known_parts=config.filter_oov_hyphen_known_parts,
        filter_oov_pol_prefix_known_base=config.filter_oov_pol_prefix_known_base,
        enable_hunspell_ru=config.enable_hunspell_ru,
        hunspell_aff_path=config.hunspell_aff_path,
        hunspell_dic_path=config.hunspell_dic_path,
        enable_aot_morph_dict=config.enable_aot_morph_dict,
        aot_word_data_path=config.aot_word_data_path,
        filter_oov_likely_typo=config.filter_oov_likely_typo,
        oov_likely_typo_max_edits=config.oov_likely_typo_max_edits,
        oov_likely_typo_max_suggestions=config.oov_likely_typo_max_suggestions,
        min_occurrences=config.min_occurrences,
        min_occurrences_scope=config.min_occurrences_scope,
    )


def candidates_to_raw_list(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
) -> list[dict[str, Any]]:
    """Список словарей в формате ``*_candidates.json`` для LLM и хранения."""
    payload: list[dict[str, Any]] = []
    for c in sorted(candidates.values(), key=lambda x: (-x.count, x.norm)):
        surface = _display_surface_for_candidate(c)
        surfaces = [{"form": f, "count": n} for f, n in c.surface_counts.most_common()]
        p0 = morph.parse(surface)
        morph_guess = str(p0[0].normal_form) if p0 else None
        payload.append(
            {
                "token": surface,
                "norm": c.norm,
                "lemma": c.norm,
                "morph_normal_form_guess": morph_guess,
                "surface_forms": surfaces,
                "reason": "both" if len(c.reasons) > 1 else next(iter(c.reasons)),
                "reasons": sorted(c.reasons),
                "count": c.count,
                "examples": c.examples,
            },
        )
    return payload


def _normalize(token: str, *, yo_to_e: bool) -> str:
    norm = token.lower()
    return norm.replace("ё", "е") if yo_to_e else norm


def _lemma_norm_key_from_parses(parses: list[Any], token: str, *, yo_to_e: bool) -> str:
    """Ключ склейки: лемма первого разбора, иначе нижний регистр поверхности."""
    if not parses:
        return _normalize(token, yo_to_e=yo_to_e)
    return _normalize(str(parses[0].normal_form), yo_to_e=yo_to_e)


def _default_hunspell_aff_path() -> str | None:
    candidates = (
        "/usr/share/hunspell/ru_RU.aff",
        "/usr/share/myspell/ru_RU.aff",
        str(Path.cwd() / "_external/lexicons/hunspell-ru/index.aff"),
    )
    return next((p for p in candidates if Path(p).is_file()), None)


def _default_hunspell_dic_path() -> str | None:
    candidates = (
        "/usr/share/hunspell/ru_RU.dic",
        "/usr/share/myspell/ru_RU.dic",
        str(Path.cwd() / "_external/lexicons/hunspell-ru/index.dic"),
    )
    return next((p for p in candidates if Path(p).is_file()), None)


def _default_aot_word_data_path() -> str | None:
    candidates = (str(Path.cwd() / "_external/lexicons/morph_dict/WordData.txt"),)
    return next((p for p in candidates if Path(p).is_file()), None)


def _read_hunspell_lower_forms(dic_path: str) -> set[str]:
    words: set[str] = set()
    with Path(dic_path).open(encoding="utf-8", errors="replace") as handle:
        first_line = True
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if first_line:
                first_line = False
                if line.isdigit():
                    continue
            surface = line.split("/", 1)[0].strip().lower()
            if surface:
                words.add(surface)
    return words


def _read_aot_word_data_lower_forms(word_data_path: str) -> set[str]:
    words: set[str] = set()
    with Path(word_data_path).open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            lemma = line.split(";", 1)[0].strip().lower()
            if lemma:
                words.add(lemma)
    return words


def _load_extra_known_lower(
    *,
    enable_hunspell_ru: bool,
    hunspell_aff_path: str | None,
    hunspell_dic_path: str | None,
    enable_aot_morph_dict: bool,
    aot_word_data_path: str | None,
) -> frozenset[str]:
    key = (
        bool(enable_hunspell_ru),
        hunspell_aff_path,
        hunspell_dic_path,
        bool(enable_aot_morph_dict),
        aot_word_data_path,
    )
    cached = _EXTRA_KNOWN_LOWER_CACHE.get(key)
    if cached is not None:
        return cached

    words: set[str] = set()
    if enable_hunspell_ru:
        resolved_aff = hunspell_aff_path or _default_hunspell_aff_path()
        resolved_dic = hunspell_dic_path or _default_hunspell_dic_path()
        if resolved_aff and resolved_dic and Path(resolved_aff).is_file() and Path(resolved_dic).is_file():
            loaded = _read_hunspell_lower_forms(resolved_dic)
            words.update(loaded)
            logger.info("glossary cold: loaded hunspell-ru forms=%s from %s", len(loaded), resolved_dic)
        else:
            logger.info("glossary cold: hunspell-ru dictionary not found, skipping")

    if enable_aot_morph_dict:
        resolved_word_data = aot_word_data_path or _default_aot_word_data_path()
        if resolved_word_data and Path(resolved_word_data).is_file():
            loaded = _read_aot_word_data_lower_forms(resolved_word_data)
            words.update(loaded)
            logger.info("glossary cold: loaded morph_dict forms=%s from %s", len(loaded), resolved_word_data)
        else:
            logger.info("glossary cold: morph_dict WordData.txt not found, skipping")

    out = frozenset(words)
    _EXTRA_KNOWN_LOWER_CACHE[key] = out
    return out


def _load_hunspell_dictionary(
    *,
    enable_hunspell_ru: bool,
    hunspell_aff_path: str | None,
    hunspell_dic_path: str | None,
) -> Dictionary | None:
    key = (bool(enable_hunspell_ru), hunspell_aff_path, hunspell_dic_path)
    cached = _HUNSPELL_DICT_CACHE.get(key)
    if key in _HUNSPELL_DICT_CACHE:
        return cached
    if not enable_hunspell_ru:
        _HUNSPELL_DICT_CACHE[key] = None
        return None

    resolved_aff = hunspell_aff_path or _default_hunspell_aff_path()
    resolved_dic = hunspell_dic_path or _default_hunspell_dic_path()
    if not resolved_aff or not resolved_dic:
        _HUNSPELL_DICT_CACHE[key] = None
        return None

    aff_path = Path(resolved_aff)
    dic_path = Path(resolved_dic)
    if not aff_path.is_file() or not dic_path.is_file():
        _HUNSPELL_DICT_CACHE[key] = None
        return None

    stem_aff = aff_path.with_suffix("")
    stem_dic = dic_path.with_suffix("")
    if stem_aff != stem_dic:
        logger.info("glossary cold: hunspell aff/dic stems differ, typo suggestions disabled")
        _HUNSPELL_DICT_CACHE[key] = None
        return None

    try:
        dictionary = Dictionary.from_files(str(stem_aff))
    except Exception:  # noqa: BLE001
        logger.exception("glossary cold: failed to load hunspell dictionary for typo suggestions")
        _HUNSPELL_DICT_CACHE[key] = None
        return None

    _HUNSPELL_DICT_CACHE[key] = dictionary
    return dictionary


def _candidate_is_likely_typo(
    *,
    form: str,
    morph: MorphAnalyzer,
    extra_known_lower: frozenset[str],
    hunspell_dict: Dictionary,
    max_edits: int,
    max_suggestions: int,
) -> bool:
    if max_edits < 1:
        return False
    if hunspell_dict.lookup(form):
        return False
    checked = 0
    for suggestion in hunspell_dict.suggester.suggestions(form):
        replacement = suggestion.text.strip()
        if not replacement or " " in replacement:
            continue
        checked += 1
        if checked > max_suggestions:
            break
        if replacement.lower() == form.lower():
            continue
        if Levenshtein.distance(form.lower(), replacement.lower()) > max_edits:
            continue
        if _word_is_known_with_yo_variants(morph, replacement, extra_known_lower=extra_known_lower):
            return True
    return False


def _filter_oov_likely_typos(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
    *,
    extra_known_lower: frozenset[str],
    hunspell_dict: Dictionary | None,
    max_edits: int,
    max_suggestions: int,
) -> tuple[int, dict[str, Candidate]]:
    if hunspell_dict is None or max_edits < 1 or max_suggestions < 1:
        return 0, {}
    removed = 0
    borderline: dict[str, Candidate] = {}
    for norm, candidate in list(candidates.items()):
        if "oov" not in candidate.reasons or not candidate.surface_counts:
            continue
        form = _shortest_surface_form(candidate.surface_counts)
        if _candidate_is_likely_typo(
            form=form,
            morph=morph,
            extra_known_lower=extra_known_lower,
            hunspell_dict=hunspell_dict,
            max_edits=max_edits,
            max_suggestions=max_suggestions,
        ):
            borderline[norm] = candidate
            del candidates[norm]
            removed += 1
    return removed, borderline


def _word_is_known_with_yo_variants(
    morph: MorphAnalyzer,
    word: str,
    *,
    extra_known_lower: frozenset[str],
) -> bool:
    """Проверяет известность слова с вариантами ё/е (на письме часто взаимозаменяемы)."""
    variants = {word}
    if "ё" in word:
        variants.add(word.replace("ё", "е"))
    if "е" in word:
        variants.add(word.replace("е", "ё"))
    return any(morph.word_is_known(v) or v.lower() in extra_known_lower for v in variants)


def _oov_surface_norm_key(token: str, *, yo_to_e: bool) -> str:
    """Ключ для OOV: нормализованная поверхность (не лемма парсера); позже norm фиксируется по самой короткой форме."""
    return _normalize(token.lower(), yo_to_e=yo_to_e)


def _shortest_surface_form(surface_counts: Counter[str]) -> str:
    """Для OOV: каноническая форма — самая короткая из встреченных; при равенстве — выше частота, затем лексикографически."""
    if not surface_counts:
        return ""
    return min(
        surface_counts.items(),
        key=lambda it: (len(it[0]), -it[1], it[0].lower()),
    )[0]


def _norm_from_surfaces(surf: Counter[str], *, reasons: set[str], yo_to_e: bool) -> str:
    if not surf:
        return ""
    form = _shortest_surface_form(surf) if "oov" in reasons else surf.most_common(1)[0][0]
    return _normalize(form.lower(), yo_to_e=yo_to_e)


def _display_surface_for_candidate(c: Candidate) -> str:
    if not c.surface_counts:
        return c.norm
    return _shortest_surface_form(c.surface_counts) if "oov" in c.reasons else c.surface_counts.most_common(1)[0][0]


def _opencorpora_known_lower(morph: MorphAnalyzer) -> frozenset[str]:
    """Все словоформы словаря OpenCorpora (нижний регистр) — один раз на процесс, для фильтра опечаток."""
    global _KNOWN_LOWER_CACHE  # noqa: PLW0603
    if _KNOWN_LOWER_CACHE is not None:
        return _KNOWN_LOWER_CACHE
    logger.info("glossary cold: loading OpenCorpora surface forms for typo filter (one-time)...")
    s: set[str] = set()
    for t in morph.dictionary.iter_known_words():
        s.add(t[0].lower())
    _KNOWN_LOWER_CACHE = frozenset(s)
    logger.info("glossary cold: %s unique lower forms", len(_KNOWN_LOWER_CACHE))
    return _KNOWN_LOWER_CACHE


def _neighbors_edit_dist1(word: str) -> set[str]:
    """Все строки на расстоянии редактирования 1 (вставка / удаление / замена одной буквы)."""
    w = word.lower()
    letters = _CYR_SUBST_CHARS
    out: set[str] = set()
    n = len(w)
    for i in range(n):
        out.add(w[:i] + w[i + 1 :])
        wi = w[i]
        for ch in letters:
            if ch != wi:
                out.add(w[:i] + ch + w[i + 1 :])
    for i in range(n + 1):
        for ch in letters:
            out.add(w[:i] + ch + w[i:])
    return out


def _oov_form_near_known_lexicon(  # noqa: PLR0911
    form: str,
    known_lower: frozenset[str],
    *,
    max_edits: int,
) -> bool:
    """True, если form совпадает с словарной формой или достижима за 1–2 правки (Левенштейн)."""
    wl = form.lower()
    if wl in known_lower:
        return True
    if max_edits < 1:
        return False
    n1 = _neighbors_edit_dist1(wl)
    if any(x in known_lower for x in n1):
        return True
    if max_edits == 1:
        return False
    return any(
        any(y in known_lower for y in _neighbors_edit_dist1(x))
        for x in n1
    )


def _filter_oov_near_known_lexicon(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
    extra_known_lower: frozenset[str],
    *,
    max_edits: int,
    check_all_surfaces: bool,
) -> tuple[int, dict[str, Candidate]]:
    """Удаляет near-known OOV и возвращает (число удалений, пограничные кандидаты)."""
    if max_edits < 1:
        return 0, {}
    known = _opencorpora_known_lower(morph) | extra_known_lower
    removed = 0
    borderline: dict[str, Candidate] = {}
    for norm, c in list(candidates.items()):
        if "oov" not in c.reasons or not c.surface_counts:
            continue
        if check_all_surfaces:
            forms = list(c.surface_counts.keys())
        else:
            forms = [_shortest_surface_form(c.surface_counts)]
        if any(_oov_form_near_known_lexicon(f, known, max_edits=max_edits) for f in forms):
            borderline[norm] = c
            del candidates[norm]
            removed += 1
    return removed, borderline


def _word_is_known(
    morph: MorphAnalyzer,
    word: str,
    *,
    extra_known_lower: frozenset[str],
) -> bool:
    return morph.word_is_known(word) or word.lower() in extra_known_lower


def _oov_form_resolved_via_hyphen(
    form: str,
    morph: MorphAnalyzer,
    *,
    extra_known_lower: frozenset[str],
) -> bool:
    """True, если OOV-форма с дефисом становится «обычной» после снятия/разбиения дефиса."""
    parts = [p for p in form.split("-") if p]
    if "-" not in form or len(parts) < MIN_HYPHEN_PARTS:
        return False
    if not all(_is_cyrillic_word(p) for p in parts):
        return False
    collapsed = "".join(parts)
    collapsed_known = bool(collapsed) and _word_is_known(morph, collapsed, extra_known_lower=extra_known_lower)
    parts_known = all(_word_is_known(morph, p, extra_known_lower=extra_known_lower) for p in parts)
    return collapsed_known or parts_known


def _filter_oov_hyphen_known_parts(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
    extra_known_lower: frozenset[str],
) -> int:
    """Удаляет OOV с дефисом, если это разборимые «обычные» слова (по частям или без дефиса)."""
    removed = 0
    for norm, c in list(candidates.items()):
        if "oov" not in c.reasons or not c.surface_counts:
            continue
        forms = list(c.surface_counts.keys())
        if forms and all(
            _oov_form_resolved_via_hyphen(f, morph, extra_known_lower=extra_known_lower) for f in forms
        ):
            del candidates[norm]
            removed += 1
    return removed


def _oov_form_resolved_via_pol_prefix(
    form: str,
    morph: MorphAnalyzer,
    *,
    extra_known_lower: frozenset[str],
) -> bool:
    """True, если форма с пол-/полу- сводится к словарной базе после снятия приставки."""
    low = form.lower()
    bases: list[str] = []
    if low.startswith("пол-") and len(form) > 4:
        bases.append(form[4:])
    if low.startswith("полу") and len(form) > 4:
        bases.append(form[4:])
    if low.startswith("пол") and len(form) > 3:
        bases.append(form[3:])
    for base in bases:
        if _is_cyrillic_word(base) and _word_is_known(morph, base, extra_known_lower=extra_known_lower):
            return True
    return False


def _filter_oov_pol_prefix_known_base(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
    extra_known_lower: frozenset[str],
) -> int:
    """Удаляет OOV-формы с пол-/полу-, если после снятия приставки остаётся словарная основа."""
    removed = 0
    for norm, c in list(candidates.items()):
        if "oov" not in c.reasons or not c.surface_counts:
            continue
        forms = list(c.surface_counts.keys())
        if forms and all(
            _oov_form_resolved_via_pol_prefix(f, morph, extra_known_lower=extra_known_lower) for f in forms
        ):
            del candidates[norm]
            removed += 1
    return removed


def _rough_russian_stem(word: str, *, min_stem_len: int = 4) -> str:
    """Очень грубый стем для склейки форм вроде цэрэги / цэрэгов."""
    w = word.lower()
    if len(w) < min_stem_len:
        return w
    for suf in _STEM_SUFFIXES:
        if w.endswith(suf):
            cut = w[: -len(suf)]
            if len(cut) >= min_stem_len:
                return cut
            break
    return w


def _merge_two_candidates(a: Candidate, b: Candidate, *, yo_to_e: bool, examples_cap: int) -> Candidate:
    surf = Counter(a.surface_counts)
    surf.update(b.surface_counts)
    examples: list[str] = []
    seen: set[str] = set()
    for ex in (*a.examples, *b.examples):
        if ex not in seen:
            seen.add(ex)
            examples.append(ex)
        if len(examples) >= examples_cap:
            break
    reasons = set(a.reasons) | set(b.reasons)
    norm = _norm_from_surfaces(surf, reasons=reasons, yo_to_e=yo_to_e)
    return Candidate(
        norm=norm,
        count=a.count + b.count,
        lower_first_count=a.lower_first_count + b.lower_first_count,
        reasons=reasons,
        surface_counts=surf,
        examples=examples,
    )


def _finalize_oov_norm_from_surfaces(c: Candidate, *, yo_to_e: bool) -> None:
    if not c.surface_counts:
        return
    c.norm = _norm_from_surfaces(c.surface_counts, reasons=c.reasons, yo_to_e=yo_to_e)


def _merge_oov_by_rough_stem(
    candidates: dict[str, Candidate],
    *,
    yo_to_e: bool,
    stem_min_stem_len: int,
    examples_cap: int,
) -> tuple[dict[str, Candidate], int]:
    """Склеивает только кандидатов с тегом oov, у которых совпал грубый стем поверхностного ключа."""
    oov_norms = [n for n, c in candidates.items() if "oov" in c.reasons]
    non_oov = {n: c for n, c in candidates.items() if "oov" not in c.reasons}
    by_stem: dict[str, list[str]] = {}
    for n in oov_norms:
        stem = _rough_russian_stem(n, min_stem_len=stem_min_stem_len)
        by_stem.setdefault(stem, []).append(n)

    merged_groups = 0
    new_oov: dict[str, Candidate] = {}

    for norms in by_stem.values():
        group_c = [candidates[n] for n in norms]
        if len(group_c) > 1:
            merged_groups += len(group_c) - 1
            acc = group_c[0]
            for other in group_c[1:]:
                acc = _merge_two_candidates(acc, other, yo_to_e=yo_to_e, examples_cap=examples_cap)
            k = acc.norm
            if k in new_oov:
                new_oov[k] = _merge_two_candidates(new_oov[k], acc, yo_to_e=yo_to_e, examples_cap=examples_cap)
            else:
                new_oov[k] = acc
        else:
            c = group_c[0]
            _finalize_oov_norm_from_surfaces(c, yo_to_e=yo_to_e)
            k = c.norm
            if k in new_oov:
                new_oov[k] = _merge_two_candidates(new_oov[k], c, yo_to_e=yo_to_e, examples_cap=examples_cap)
            else:
                new_oov[k] = c

    out = dict(non_oov)
    for k, c in new_oov.items():
        if k in out:
            out[k] = _merge_two_candidates(out[k], c, yo_to_e=yo_to_e, examples_cap=examples_cap)
        else:
            out[k] = c
    return out, merged_groups


def _jw_prefix_gate_blocks(prefix_len: int, a: str, b: str) -> bool:
    """True — пары не склеиваем (искусственное расстояние 1.0), см. expert_opinion_2.md."""
    if prefix_len <= 0:
        return False
    al = a.lower()
    bl = b.lower()
    p = min(prefix_len, len(al), len(bl))
    return p > 0 and al[:p] != bl[:p]


def _jw_pair_distance(a: str, b: str, *, prefix_len: int) -> float:
    if _jw_prefix_gate_blocks(prefix_len, a, b):
        return 1.0
    sim = JaroWinkler.similarity(a.lower(), b.lower())
    return 1.0 - float(sim)


def _merge_oov_by_jw_clustering(
    candidates: dict[str, Candidate],
    *,
    yo_to_e: bool,
    examples_cap: int,
    distance_threshold: float,
    prefix_len: int,
) -> tuple[dict[str, Candidate], int]:
    """Склейка OOV по матрице (1 - Jaro-Winkler) + AgglomerativeClustering (average linkage)."""
    oov_norms = [n for n, c in candidates.items() if "oov" in c.reasons]
    non_oov = {n: c for n, c in candidates.items() if "oov" not in c.reasons}
    oov_list = [candidates[n] for n in oov_norms]
    n_oov = len(oov_list)
    if n_oov == 0:
        return dict(candidates), 0

    merged_groups = 0
    new_oov: dict[str, Candidate] = {}

    if n_oov == 1:
        c = oov_list[0]
        _finalize_oov_norm_from_surfaces(c, yo_to_e=yo_to_e)
        new_oov[c.norm] = c
    else:
        words = [c.norm for c in oov_list]
        dist_m = np.zeros((n_oov, n_oov), dtype=np.float64)
        for i in range(n_oov):
            for j in range(i + 1, n_oov):
                d = _jw_pair_distance(words[i], words[j], prefix_len=prefix_len)
                dist_m[i, j] = dist_m[j, i] = d
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="precomputed",
            linkage="average",
        )
        labels = clustering.fit_predict(dist_m)
        by_label: dict[int, list[Candidate]] = {}
        for idx, lab in enumerate(labels):
            by_label.setdefault(int(lab), []).append(oov_list[idx])
        for group_c in by_label.values():
            if len(group_c) > 1:
                merged_groups += len(group_c) - 1
                acc = group_c[0]
                for other in group_c[1:]:
                    acc = _merge_two_candidates(acc, other, yo_to_e=yo_to_e, examples_cap=examples_cap)
            else:
                c = group_c[0]
                _finalize_oov_norm_from_surfaces(c, yo_to_e=yo_to_e)
                acc = c
            k = acc.norm
            if k in new_oov:
                new_oov[k] = _merge_two_candidates(new_oov[k], acc, yo_to_e=yo_to_e, examples_cap=examples_cap)
            else:
                new_oov[k] = acc

    out = dict(non_oov)
    for k, c in new_oov.items():
        if k in out:
            out[k] = _merge_two_candidates(out[k], c, yo_to_e=yo_to_e, examples_cap=examples_cap)
        else:
            out[k] = c
    return out, merged_groups


class _DisjointStrUnion:
    """DSU по строкам (нормализованные поверхности OOV)."""

    __slots__ = ("parent",)

    def __init__(self, items: set[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        root = self.parent[x]
        if root != x:
            self.parent[x] = self.find(root)
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _merge_oov_by_lexeme_paradigm(
    candidates: dict[str, Candidate],
    morph: MorphAnalyzer,
    *,
    yo_to_e: bool,
    examples_cap: int,
    max_parses_per_word: int,
) -> tuple[dict[str, Candidate], int]:
    """Склеивает OOV, если словоформы попадают в одну парадигму pymorphy (лексемы разборов пересекают список поверхностей)."""
    oov_norms = [n for n, c in candidates.items() if "oov" in c.reasons]
    non_oov = {n: c for n, c in candidates.items() if "oov" not in c.reasons}
    oov_list = [candidates[n] for n in oov_norms]
    surf_norm_to_rep: dict[str, str] = {}
    for c in oov_list:
        for surf in c.surface_counts:
            key = _normalize(surf.lower(), yo_to_e=yo_to_e)
            surf_norm_to_rep.setdefault(key, surf)
    u_set = set(surf_norm_to_rep)
    if not u_set:
        return dict(candidates), 0

    dsu = _DisjointStrUnion(u_set)
    cap = max(1, max_parses_per_word)
    for key in u_set:
        rep = surf_norm_to_rep[key]
        for p in morph.parse(rep)[:cap]:
            for lp in p.lexeme:
                wn = _normalize(lp.word.lower(), yo_to_e=yo_to_e)
                if wn in u_set:
                    dsu.union(key, wn)

    groups: dict[str, list[Candidate]] = defaultdict(list)
    for c in oov_list:
        roots = {dsu.find(_normalize(s.lower(), yo_to_e=yo_to_e)) for s in c.surface_counts}
        rid = min(roots)
        groups[rid].append(c)

    merged_groups = 0
    new_oov: dict[str, Candidate] = {}
    for group_c in groups.values():
        if len(group_c) > 1:
            merged_groups += len(group_c) - 1
            acc = group_c[0]
            for other in group_c[1:]:
                acc = _merge_two_candidates(acc, other, yo_to_e=yo_to_e, examples_cap=examples_cap)
            k = acc.norm
        else:
            c = group_c[0]
            _finalize_oov_norm_from_surfaces(c, yo_to_e=yo_to_e)
            acc = c
            k = acc.norm
        if k in new_oov:
            new_oov[k] = _merge_two_candidates(new_oov[k], acc, yo_to_e=yo_to_e, examples_cap=examples_cap)
        else:
            new_oov[k] = acc

    out = dict(non_oov)
    for k, c in new_oov.items():
        if k in out:
            out[k] = _merge_two_candidates(out[k], c, yo_to_e=yo_to_e, examples_cap=examples_cap)
        else:
            out[k] = c
    return out, merged_groups


def _rekey_candidates_by_norm(
    candidates: dict[str, Candidate],
    *,
    yo_to_e: bool,
    examples_cap: int,
) -> dict[str, Candidate]:
    """Перестраивает словарь по c.norm (после смены norm у OOV на самую короткую поверхность)."""
    out: dict[str, Candidate] = {}
    for c in candidates.values():
        k = c.norm
        if k in out:
            out[k] = _merge_two_candidates(out[k], c, yo_to_e=yo_to_e, examples_cap=examples_cap)
        else:
            out[k] = c
    return out


def _filter_oov_mostly_uppercase(
    candidates: dict[str, Candidate],
    *,
    min_lower_start_ratio: float,
) -> int:
    """Удаляет кандидатов с oov, если почти все вхождения с заглавной первой буквы. Возвращает число удалённых."""
    if min_lower_start_ratio <= 0.0:
        return 0
    removed = 0
    for norm, c in list(candidates.items()):
        if "oov" not in c.reasons or c.count < 1:
            continue
        if (c.lower_first_count / c.count) < min_lower_start_ratio:
            del candidates[norm]
            removed += 1
    return removed


def _filter_candidates_by_min_occurrences(
    candidates: dict[str, Candidate],
    *,
    min_occurrences: int,
    scope: str,
) -> int:
    """Удаляет кандидатов с суммарным count < min_occurrences (после склейки). scope=oov — только с тегом oov."""
    if min_occurrences <= 1:
        return 0
    removed = 0
    for norm, c in list(candidates.items()):
        if c.count >= min_occurrences:
            continue
        if scope == "oov" and "oov" not in c.reasons:
            continue
        del candidates[norm]
        removed += 1
    return removed


def _oov_score(morph: MorphAnalyzer, token: str) -> float:
    parses = morph.parse(token)
    if not parses:
        return 0.0
    return float(parses[0].score or 0.0)


def extract_candidates(  # noqa: PLR0913, PLR0915
    *,
    text: str,
    morph: MorphAnalyzer,
    oov_mode: str,
    oov_threshold: float,
    min_len: int,
    examples_per_candidate: int,
    drop_all_caps: bool,
    yo_to_e: bool,
    use_capitalized: bool,
    min_lower_start_ratio: float,
    merge_oov_mode: str,
    stem_min_len: int,
    merge_oov_jw_distance_threshold: float,
    merge_oov_jw_prefix_len: int,
    merge_oov_lexeme_max_parses: int,
    filter_oov_near_known: bool,
    oov_near_known_max_edits: int,
    oov_near_known_check_all_surfaces: bool,
    filter_oov_hyphen_known_parts: bool,
    filter_oov_pol_prefix_known_base: bool,
    enable_hunspell_ru: bool,
    hunspell_aff_path: str | None,
    hunspell_dic_path: str | None,
    enable_aot_morph_dict: bool,
    aot_word_data_path: str | None,
    filter_oov_likely_typo: bool,
    oov_likely_typo_max_edits: int,
    oov_likely_typo_max_suggestions: int,
    min_occurrences: int,
    min_occurrences_scope: str,
) -> tuple[dict[str, Candidate], dict[str, Any]]:
    candidates: dict[str, Candidate] = {}
    total_tokens = 0
    start_of_sentence = True
    extra_known_lower = _load_extra_known_lower(
        enable_hunspell_ru=enable_hunspell_ru,
        hunspell_aff_path=hunspell_aff_path,
        hunspell_dic_path=hunspell_dic_path,
        enable_aot_morph_dict=enable_aot_morph_dict,
        aot_word_data_path=aot_word_data_path,
    )
    hunspell_dict = _load_hunspell_dictionary(
        enable_hunspell_ru=enable_hunspell_ru,
        hunspell_aff_path=hunspell_aff_path,
        hunspell_dic_path=hunspell_dic_path,
    )

    for line in text.splitlines():
        if not line.strip():
            continue
        last_pos = 0
        for rt in razdel_tokenize(line):
            between = line[last_pos : rt.start]
            token = rt.text
            last_pos = rt.stop

            if use_capitalized and SENTENCE_END_RE.search(between):
                start_of_sentence = True

            if not _is_cyrillic_word(token):
                continue
            if len(token) < min_len:
                continue
            if drop_all_caps and token.isupper():
                if use_capitalized:
                    start_of_sentence = False
                continue

            total_tokens += 1
            token_for_morph = _strip_russian_clitic_postfix(token)
            parses = morph.parse(token_for_morph)
            lemma_raw = str(parses[0].normal_form) if parses else token_for_morph.lower()

            reasons: set[str] = set()
            if oov_mode == "known":
                # Редкая словоформа (не в словаре), но лемма «обычная» — не лор (напр. безобиднейшая → безобидный).
                surf_unk = not _word_is_known_with_yo_variants(
                    morph,
                    token_for_morph,
                    extra_known_lower=extra_known_lower,
                )
                lem_unk = not _word_is_known_with_yo_variants(
                    morph,
                    lemma_raw,
                    extra_known_lower=extra_known_lower,
                )
                if surf_unk and lem_unk:
                    reasons.add("oov")
            else:
                score = _oov_score(morph, token)
                if score < oov_threshold:
                    reasons.add("oov")
            if use_capitalized and token[:1].isupper() and not start_of_sentence:
                reasons.add("capitalized")

            if use_capitalized:
                start_of_sentence = False
            if not reasons:
                continue

            if "oov" in reasons:
                norm = _oov_surface_norm_key(token_for_morph, yo_to_e=yo_to_e)
            else:
                norm = _lemma_norm_key_from_parses(parses, token_for_morph, yo_to_e=yo_to_e)

            cand = candidates.get(norm)
            if cand is None:
                cand = Candidate(
                    norm=norm,
                    count=0,
                    lower_first_count=0,
                    reasons=set(),
                    surface_counts=Counter(),
                    examples=[],
                )
                candidates[norm] = cand

            cand.count += 1
            if token[:1].islower():
                cand.lower_first_count += 1
            cand.reasons |= reasons
            cand.surface_counts[token_for_morph] += 1
            if len(cand.examples) < examples_per_candidate:
                cand.examples.append(_snippet(line, rt.start, rt.stop))

    oov_merged_sibling_count = 0
    if merge_oov_mode == "stem":
        candidates, oov_merged_sibling_count = _merge_oov_by_rough_stem(
            candidates,
            yo_to_e=yo_to_e,
            stem_min_stem_len=stem_min_len,
            examples_cap=examples_per_candidate,
        )
    elif merge_oov_mode == "jw":
        candidates, oov_merged_sibling_count = _merge_oov_by_jw_clustering(
            candidates,
            yo_to_e=yo_to_e,
            examples_cap=examples_per_candidate,
            distance_threshold=merge_oov_jw_distance_threshold,
            prefix_len=merge_oov_jw_prefix_len,
        )
    elif merge_oov_mode == "lexeme":
        candidates, oov_merged_sibling_count = _merge_oov_by_lexeme_paradigm(
            candidates,
            morph,
            yo_to_e=yo_to_e,
            examples_cap=examples_per_candidate,
            max_parses_per_word=merge_oov_lexeme_max_parses,
        )
    else:
        for c in candidates.values():
            if "oov" in c.reasons:
                _finalize_oov_norm_from_surfaces(c, yo_to_e=yo_to_e)
        candidates = _rekey_candidates_by_norm(
            candidates,
            yo_to_e=yo_to_e,
            examples_cap=examples_per_candidate,
        )

    oov_near_dropped = 0
    borderline_near_known: dict[str, Candidate] = {}
    if filter_oov_near_known:
        oov_near_dropped, borderline_near_known = _filter_oov_near_known_lexicon(
            candidates,
            morph,
            extra_known_lower,
            max_edits=oov_near_known_max_edits,
            check_all_surfaces=oov_near_known_check_all_surfaces,
        )

    oov_hyphen_dropped = 0
    if filter_oov_hyphen_known_parts:
        oov_hyphen_dropped = _filter_oov_hyphen_known_parts(candidates, morph, extra_known_lower)

    oov_pol_prefix_dropped = 0
    if filter_oov_pol_prefix_known_base:
        oov_pol_prefix_dropped = _filter_oov_pol_prefix_known_base(candidates, morph, extra_known_lower)

    oov_typo_dropped = 0
    borderline_typo: dict[str, Candidate] = {}
    if filter_oov_likely_typo:
        oov_typo_dropped, borderline_typo = _filter_oov_likely_typos(
            candidates,
            morph,
            extra_known_lower=extra_known_lower,
            hunspell_dict=hunspell_dict,
            max_edits=oov_likely_typo_max_edits,
            max_suggestions=oov_likely_typo_max_suggestions,
        )

    oov_cap_dropped = _filter_oov_mostly_uppercase(
        candidates,
        min_lower_start_ratio=min_lower_start_ratio,
    )

    dropped_below_min_occurrences = _filter_candidates_by_min_occurrences(
        candidates,
        min_occurrences=min_occurrences,
        scope=min_occurrences_scope,
    )

    candidate_words_alpha = sorted(c.norm for c in candidates.values())
    metrics: dict[str, Any] = {
        "oov_mode": oov_mode,
        "total_tokens": total_tokens,
        "unique_lemmas_in_candidates": len(candidates),
        "oov_candidates_count": sum(1 for c in candidates.values() if "oov" in c.reasons),
        "capitalized_candidates_count": sum(1 for c in candidates.values() if "capitalized" in c.reasons),
        "candidate_words": candidate_words_alpha,
        "min_lower_start_ratio": min_lower_start_ratio,
        "oov_dropped_mostly_upper_first": oov_cap_dropped,
        "merge_oov_mode": merge_oov_mode,
        "stem_min_len": stem_min_len,
        "merge_oov_jw_distance_threshold": merge_oov_jw_distance_threshold,
        "merge_oov_jw_prefix_len": merge_oov_jw_prefix_len,
        "merge_oov_lexeme_max_parses": merge_oov_lexeme_max_parses,
        "oov_merged_sibling_count": oov_merged_sibling_count,
        "filter_oov_near_known": filter_oov_near_known,
        "oov_near_known_max_edits": oov_near_known_max_edits,
        "oov_near_known_check_all_surfaces": oov_near_known_check_all_surfaces,
        "oov_dropped_near_known_lexicon": oov_near_dropped,
        "borderline_near_known_count": len(borderline_near_known),
        "candidate_words_borderline_near_known": sorted(borderline_near_known),
        "filter_oov_hyphen_known_parts": filter_oov_hyphen_known_parts,
        "oov_dropped_hyphen_known_parts": oov_hyphen_dropped,
        "filter_oov_pol_prefix_known_base": filter_oov_pol_prefix_known_base,
        "oov_dropped_pol_prefix_known_base": oov_pol_prefix_dropped,
        "filter_oov_likely_typo": filter_oov_likely_typo,
        "oov_likely_typo_max_edits": oov_likely_typo_max_edits,
        "oov_likely_typo_max_suggestions": oov_likely_typo_max_suggestions,
        "oov_dropped_likely_typo": oov_typo_dropped,
        "borderline_typo_count": len(borderline_typo),
        "candidate_words_borderline_typo": sorted(borderline_typo),
        "enable_hunspell_ru": enable_hunspell_ru,
        "enable_aot_morph_dict": enable_aot_morph_dict,
        "extra_known_lexicon_forms_count": len(extra_known_lower),
        "min_occurrences": min_occurrences,
        "min_occurrences_scope": min_occurrences_scope,
        "dropped_below_min_occurrences": dropped_below_min_occurrences,
    }
    if oov_mode == "score":
        metrics["oov_threshold"] = oov_threshold
    return candidates, metrics


def _metrics_for_report_md(metrics: dict[str, Any]) -> dict[str, Any]:
    """В .md не дублируем длинные списки слов — они остаются в json-артефактах."""
    long_lists = {
        "candidate_words",
        "candidate_words_borderline_near_known",
        "candidate_words_borderline_typo",
    }
    slim = {k: v for k, v in metrics.items() if k not in long_lists}
    words = metrics.get("candidate_words")
    if isinstance(words, list):
        slim["candidate_words_count"] = len(words)
    borderline = metrics.get("candidate_words_borderline_near_known")
    if isinstance(borderline, list):
        slim["candidate_words_borderline_near_known_count"] = len(borderline)
    borderline_typo = metrics.get("candidate_words_borderline_typo")
    if isinstance(borderline_typo, list):
        slim["candidate_words_borderline_typo_count"] = len(borderline_typo)
    return slim


def _render_report_md(
    *,
    file_path: Path,
    candidates: dict[str, Candidate],
    metrics: dict[str, Any],
    top_k: int,
) -> str:
    items = sorted(candidates.values(), key=lambda c: (-c.count, c.norm))
    head = items[:top_k]
    oov = [c for c in head if "oov" in c.reasons]
    cap = [c for c in head if "capitalized" in c.reasons]

    def fmt_block(title: str, rows: list[Candidate]) -> str:
        lines = [f"## {title}", "", "| # | token | lemma | reasons | count | examples |", "|---:|---|---|---|---:|---|"]
        for i, c in enumerate(rows, start=1):
            token = _display_surface_for_candidate(c)
            reasons = ",".join(sorted(c.reasons))
            examples = "<br/>".join(c.examples[:3])
            lines.append(f"| {i} | `{token}` | `{c.norm}` | `{reasons}` | {c.count} | {examples} |")
        lines.append("")
        return "\n".join(lines)

    out = [
        "# Cold author lexicon report",
        "",
        f"- **file**: `{file_path}`",
        f"- **generated_at**: `{datetime.now(UTC).isoformat()}`",
        "",
        "## Metrics",
        "",
        "```json",
        json.dumps(_metrics_for_report_md(metrics), ensure_ascii=False, indent=2),
        "```",
        "",
        fmt_block("Top candidates (mixed)", head),
        fmt_block("Top candidates with OOV", oov),
        fmt_block("Top candidates with Capitalized", cap),
    ]
    return "\n".join(out)


def write_cold_artifacts(
    *,
    out_dir: Path,
    input_path: Path,
    candidates: dict[str, Candidate],
    metrics: dict[str, Any],
    top_k: int,
    morph: MorphAnalyzer,
) -> tuple[Path, Path, Path]:
    stem = input_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates_payload = candidates_to_raw_list(candidates, morph)

    cand_path = out_dir / f"{stem}_candidates.json"
    cand_path.write_text(json.dumps(candidates_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_path = out_dir / f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    borderline_words = metrics.get("candidate_words_borderline_near_known")
    if isinstance(borderline_words, list):
        borderline_path = out_dir / f"{stem}_candidate_words_borderline_near_known.json"
        borderline_path.write_text(
            json.dumps(borderline_words, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    borderline_typo_words = metrics.get("candidate_words_borderline_typo")
    if isinstance(borderline_typo_words, list):
        borderline_typo_path = out_dir / f"{stem}_candidate_words_borderline_typo.json"
        borderline_typo_path.write_text(
            json.dumps(borderline_typo_words, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report_path = out_dir / f"{stem}_report.md"
    report_path.write_text(
        _render_report_md(
            file_path=input_path,
            candidates=candidates,
            metrics=metrics,
            top_k=top_k,
        ),
        encoding="utf-8",
    )

    return cand_path, metrics_path, report_path
