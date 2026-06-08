"""Shared helpers for coref evaluation case generation (v2 schema)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

FB_NAMESPACE = {"fb": "http://www.gribuser.ru/xml/fictionbook/2.0"}

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?…»"])\s+|\n+')
CYRILLIC_WORD_RE = re.compile(r"[А-ЯЁ][а-яё]{1,}(?:-[А-ЯЁ][а-яё]+)?")
LOWERCASE_ROLE_WORDS = frozenset(
    {
        "граф",
        "графиня",
        "князь",
        "княгиня",
        "принц",
        "принцесса",
        "король",
        "королева",
        "маг",
        "рыцарь",
        "батюшка",
        "господин",
        "госпожа",
        "мышь",
        "пушистик",
        "очкарик",
        "рыжий",
        "рыжая",
        "собеседник",
        "чудовище",
        "василиск",
        "рассказчик",
        "рассказчица",
    },
)
PRONOUNS = frozenset({"он", "она", "они", "его", "её", "ему", "ей", "им", "него", "неё", "нему", "ней"})
STOP_SURFACES = frozenset({"глава", "часть", "книга", "том", "год", "день", "ночь", "утро", "вечер"})

# Частые ложные «имена» из шапок FB2, оглавлений и начала предложений.
NOISE_SURFACES = frozenset(
    {
        "annotation",
        "royallib",
        "спасибо",
        "все",
        "всё",
        "эта",
        "этот",
        "это",
        "эти",
        "так",
        "но",
        "если",
        "что",
        "кто",
        "где",
        "когда",
        "зачем",
        "почему",
        "приятного",
        "новейшая",
        "однажды",
        "долгая",
        "надобно",
        "твердость",
        "только",
        "может",
        "даже",
        "кivaю",
        "киваю",
        "кажется",
        "выбирай",
        "замолкаю",
        "обменял",
        "кошку",
        "дом",
        "лошадь",
        "хоть",
        "пламя",
        "черви",
        "пикой",
        "лишь",
        "посидеть",
        "да",
        "не",
        "ну",
        "те",
        "но",
        "пара",
        "туз",
        "злой",
        "джокер",
        "дамa",
        "оглавление",
        "прочие",
        "шампанское",
        "проиграл",
        "прежде",
        "тогда",
        "это",
        "ты",
        "многорукий",
        "многорукого",
        "многorukому",
        "многорукому",
        "никому",
        "божьему",
        "творец",
        "мужчина",
        "волна",
        "румянец",
        "раскрой",
        "охрана",
        "слуга",
        "благодарить",
        "вели",
        "брось",
        "погоди",
        "простите",
        "почему",
    },
)

# Имена из художественного корпуса Kirana, которые pymorphy часто не распознаёт как Name.
CORPUS_NAME_HINTS = frozenset(
    {
        "пых",
        "кэт",
        "дрейк",
        "василиск",
        "василиска",
        "василиском",
        "граф",
        "графа",
        "мышь",
        "шооран",
        "тэнгэр",
        "тэнгара",
        "ероол",
        "гуем",
        "нарумов",
        "сурин",
        "германн",
        "лиза",
        "лиzа",
        "лиzанька",
        "лиzавeta",
        "tomsky",
        "чaplitsky",
        "антониус",
        "лизавета",
        "лиzанька",
        "лиzaveta",
        "ивановна",
        "нарumov",
        "нарумова",
        "tomский",
        "тomский",
        "германн",
        "чapлицкий",
        "pavel",
        "pavela",
    },
)

REJECT_POS = frozenset({"CONJ", "PRCL", "ADJS", "ADVB", "VERB", "INFN", "PREP", "NUMR", "PRED", "COMP", "GRND", "INTJ"})

FRONT_MATTER_PATTERNS = (
    re.compile(r"royallib", re.IGNORECASE),
    re.compile(r"скачали книгу", re.IGNORECASE),
    re.compile(r"электронной библиотек", re.IGNORECASE),
    re.compile(r"приятного чтения", re.IGNORECASE),
    re.compile(r"^annotation\b", re.IGNORECASE),
    re.compile(r"ozначает тайную", re.IGNORECASE),
    re.compile(r"новейшая гадательная книга", re.IGNORECASE),
    re.compile(r"^оглавление\b", re.IGNORECASE),
)

TOC_HEAVY_RE = re.compile(r"(?:Глава\s+\d+\s*){4,}", re.IGNORECASE)

_MORPH: Any | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def eval_dir() -> Path:
    return Path(__file__).resolve().parent


def strip_markup(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", "", text).replace("\u00a0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def norm_surface(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().replace("ё", "е")).strip()


def get_morph_analyzer() -> Any | None:
    global _MORPH  # noqa: PLW0603
    if _MORPH is not None:
        return _MORPH
    try:
        from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]
    except ImportError:
        return None
    _MORPH = MorphAnalyzer()
    return _MORPH


def lemma_hint(surface: str) -> str:
    morph = get_morph_analyzer()
    token = surface.strip()
    if not token:
        return token
    if morph is None:
        return norm_surface(token)
    parsed = morph.parse(token)
    if not parsed:
        return norm_surface(token)
    return norm_surface(parsed[0].normal_form)


def is_pronoun(surface: str) -> bool:
    return norm_surface(surface) in PRONOUNS


def is_noise_sentence(sentence: str) -> bool:
    if TOC_HEAVY_RE.search(sentence):
        return True
    for pattern in FRONT_MATTER_PATTERNS:
        if pattern.search(sentence):
            return True
    return False


def _load_corpus_name_hints() -> frozenset[str]:
    hints = set(CORPUS_NAME_HINTS)
    cases_path = eval_dir() / "coref_real_cases.json"
    if cases_path.exists():
        try:
            payload = json.loads(cases_path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for case in payload:
                    for surface in case.get("seed_person_mentions") or []:
                        hints.add(norm_surface(str(surface)))
                    for alias, canon in (case.get("expected_links") or {}).items():
                        hints.add(norm_surface(str(alias)))
                        hints.add(norm_surface(str(canon)))
        except (json.JSONDecodeError, OSError):
            pass
    return frozenset(hints)


def is_likely_person_surface(surface: str) -> bool:
    token = surface.strip()
    if not token:
        return False
    norm = norm_surface(token)
    hints = _load_corpus_name_hints()
    if norm in STOP_SURFACES or norm in NOISE_SURFACES:
        return False
    if norm in LOWERCASE_ROLE_WORDS or norm in hints:
        return True
    if token[0].islower() and norm in LOWERCASE_ROLE_WORDS:
        return True

    morph = get_morph_analyzer()
    if morph is None:
        return token[0].isupper() and len(token) >= 3

    parsed = morph.parse(token)
    if not parsed:
        return token[0].isupper() and len(token) >= 3

    best = parsed[0]
    tag_str = str(best.tag)
    pos = best.tag.POS

    if "Name" in tag_str or "Surn" in tag_str or "Patr" in tag_str:
        return True
    if pos in REJECT_POS:
        return False
    if pos == "ADJF" and "Apro" in tag_str:
        return False
    if pos == "NOUN" and "anim" in tag_str and token[0].isupper() and ("Name" in tag_str or "Surn" in tag_str):
        return True
    return False


def filter_sentences(sentences: list[str]) -> list[str]:
    return [sentence for sentence in sentences if not is_noise_sentence(sentence)]


def _fb2_element_text(element: Any) -> str:
    parts: list[str] = []
    if element.text:
        parts.append(element.text)
    for child in element:
        if child.tag.endswith("empty-line"):
            parts.append("\n\n")
        else:
            parts.append(_fb2_element_text(child))
        if child.tag.endswith("p") or child.tag.endswith("title"):
            parts.append("\n")
        if child.tail:
            parts.append(child.tail)
    full_text = "".join(filter(None, parts))
    while "  " in full_text:
        full_text = full_text.replace("  ", " ")
    while "\n\n\n" in full_text:
        full_text = full_text.replace("\n\n\n", "\n\n")
    return full_text.strip()


def load_plaintext(path: Path) -> str:
    from kirana.processing.parsers.txt_plain import read_plaintext_file

    return strip_markup(read_plaintext_file(path))


def load_fb2_text(path: Path) -> str:
    tree = ElementTree.parse(path)
    root = tree.getroot()
    bodies = root.findall(".//fb:body", FB_NAMESPACE) or root.findall(".//body")
    if not bodies:
        msg = f"No <body> in FB2: {path}"
        raise ValueError(msg)
    chunks = [_fb2_element_text(body) for body in bodies]
    return strip_markup("\n\n".join(chunks))


def load_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".fb2":
        return load_fb2_text(path)
    if suffix in {".txt", ".md"}:
        return load_plaintext(path)
    msg = f"Unsupported document format: {path}"
    raise ValueError(msg)


def split_sentences(text: str) -> list[str]:
    raw_parts = SENTENCE_SPLIT_RE.split(text)
    sentences: list[str] = []
    for part in raw_parts:
        sentence = strip_markup(part)
        if len(sentence) >= 20 and not is_noise_sentence(sentence):
            sentences.append(sentence)
    return sentences


@dataclass(frozen=True)
class SurfaceHit:
    text: str
    start: int
    end: int
    kind: str  # named | role | pronoun


def find_surface_hits(text: str) -> list[SurfaceHit]:
    hits: list[SurfaceHit] = []
    seen_spans: set[tuple[int, int]] = set()

    for match in CYRILLIC_WORD_RE.finditer(text):
        surface = match.group(0)
        key = (match.start(), match.end())
        if key in seen_spans:
            continue
        seen_spans.add(key)
        lower = surface.casefold()
        if lower in STOP_SURFACES:
            continue
        if lower in PRONOUNS:
            hits.append(SurfaceHit(surface, match.start(), match.end(), "pronoun"))
            continue
        if surface[0].islower() and lower in LOWERCASE_ROLE_WORDS:
            hits.append(SurfaceHit(surface, match.start(), match.end(), "role"))
            continue
        if surface[0].isupper() and is_likely_person_surface(surface):
            hits.append(SurfaceHit(surface, match.start(), match.end(), "named"))
            continue
        if lower in LOWERCASE_ROLE_WORDS:
            hits.append(SurfaceHit(surface, match.start(), match.end(), "role"))

    for role in LOWERCASE_ROLE_WORDS:
        pattern = re.compile(rf"\b{re.escape(role)}\b", flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            key = (match.start(), match.end())
            if key in seen_spans:
                continue
            seen_spans.add(key)
            hits.append(SurfaceHit(match.group(0), match.start(), match.end(), "role"))

    hits.sort(key=lambda item: (item.start, item.end))
    return hits


def person_surfaces(hits: list[SurfaceHit]) -> list[str]:
    return unique_surfaces([hit for hit in hits if hit.kind in {"named", "role"}])


def unique_surfaces(hits: list[SurfaceHit], *, include_pronouns: bool = False) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.kind == "pronoun" and not include_pronouns:
            continue
        key = norm_surface(hit.text)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(hit.text)
    return ordered


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


@dataclass
class CandidateWindow:
    candidate_id: str
    source_path: str
    sentence_start: int
    sentence_end: int
    sentences: list[str]
    surfaces: list[str]
    phenomena: list[str]
    score: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_path": self.source_path,
            "sentence_start": self.sentence_start,
            "sentence_end": self.sentence_end,
            "fragments": self.sentences,
            "surfaces": self.surfaces,
            "phenomena": self.phenomena,
            "score": round(self.score, 4),
            "notes": self.notes,
        }


def score_window(*, named_count: int, role_count: int, unique_named: int, has_dialogue: bool) -> float:
    score = 0.0
    score += min(named_count, 6) * 1.0
    score += role_count * 2.5
    score += max(0, unique_named - 1) * 1.5
    if has_dialogue:
        score += 2.0
    if unique_named >= 2 and role_count >= 1:
        score += 3.0
    return score


def infer_phenomena(*, hits: list[SurfaceHit], unique_named: int, has_dialogue: bool) -> list[str]:
    phenomena: list[str] = []
    kinds = {hit.kind for hit in hits}
    if "role" in kinds:
        phenomena.append("title_or_descriptor")
    if unique_named >= 2 and has_dialogue:
        phenomena.append("dialogue_multi_speaker")
    if unique_named >= 2 and "role" in kinds:
        phenomena.append("proximity_trap")
    if len({lemma_hint(hit.text) for hit in hits if hit.kind == "named"}) >= 2:
        phenomena.append("name_variants")
    return phenomena or ["multi_entity"]


def mentions_from_fragment(text: str, surfaces: list[str], *, include_pronouns: bool = False) -> list[dict[str, Any]]:
    hits = find_surface_hits(text)
    allowed = {norm_surface(s) for s in surfaces}
    mentions: list[dict[str, Any]] = []
    for hit in hits:
        if hit.kind == "pronoun" and not include_pronouns:
            continue
        if norm_surface(hit.text) not in allowed and allowed:
            continue
        mentions.append(
            {
                "text": hit.text,
                "lemma": lemma_hint(hit.text),
                "type": "PERSON",
                "start": hit.start,
                "end": hit.end,
                "is_pronoun": hit.kind == "pronoun",
            },
        )
    return mentions


def clusters_from_links(links: dict[str, str]) -> list[dict[str, Any]]:
    buckets: dict[str, set[str]] = {}
    for alias, canon in links.items():
        canon_norm = canon.strip()
        buckets.setdefault(canon_norm, set()).add(alias.strip())
        buckets[canon_norm].add(canon_norm)
    return [{"canonical": canon, "members": sorted(members)} for canon, members in sorted(buckets.items())]


def case_v2_from_candidate(
    candidate: dict[str, Any],
    *,
    case_id: str | None = None,
    gold_coref: dict[str, Any] | None = None,
    status: str = "draft",
) -> dict[str, Any]:
    fragments = candidate.get("fragments") or []
    surfaces = candidate.get("surfaces") or []
    mentions_by_fragment = [mentions_from_fragment(text, surfaces) for text in fragments]
    links = (gold_coref or {}).get("links_to_score") or {}
    clusters = (gold_coref or {}).get("clusters") or clusters_from_links(links)
    return {
        "schema": "coref_case_v2",
        "case_id": case_id or candidate.get("candidate_id"),
        "status": status,
        "source": {
            "kind": "corpus_fragment",
            "path": candidate.get("source_path"),
            "processed_doc_id": candidate.get("processed_doc_id"),
            "chunk_ids": candidate.get("chunk_ids") or [],
            "sequence_order_range": [
                candidate.get("sentence_start"),
                candidate.get("sentence_end"),
            ],
        },
        "fragments": [{"text": text, "sequence_order": idx} for idx, text in enumerate(fragments)],
        "ner_input": {"mode": "gold_spans", "mentions_by_fragment": mentions_by_fragment},
        "gold_coref": {
            "clusters": clusters,
            "links_to_score": links,
        },
        "taxonomy": {
            "scene_type": (candidate.get("phenomena") or ["multi_entity"])[0],
            "phenomena": candidate.get("phenomena") or [],
            "difficulty": candidate.get("difficulty") or "medium",
            "n_characters": len(clusters) if clusters else len({lemma_hint(s) for s in surfaces}),
        },
        "review": {
            "author": candidate.get("review_author"),
            "expert": candidate.get("review_expert"),
            "notes": candidate.get("notes") or candidate.get("review_notes") or "",
        },
    }


def case_v2_to_v1(case: dict[str, Any]) -> dict[str, Any]:
    fragments = [frag.get("text") if isinstance(frag, dict) else str(frag) for frag in case.get("fragments") or []]
    mentions_by_fragment = (case.get("ner_input") or {}).get("mentions_by_fragment") or []
    seed: set[str] = set()
    for fragment_mentions in mentions_by_fragment:
        for mention in fragment_mentions:
            text = mention.get("text")
            if isinstance(text, str) and text.strip() and not mention.get("is_pronoun"):
                seed.add(text.strip())
    gold = case.get("gold_coref") or {}
    links = gold.get("links_to_score") or {}
    for cluster in gold.get("clusters") or []:
        for member in cluster.get("members") or []:
            if isinstance(member, str) and member.strip():
                seed.add(member.strip())
    return {
        "case_id": case.get("case_id"),
        "source_path": (case.get("source") or {}).get("path"),
        "notes": (case.get("review") or {}).get("notes") or "",
        "fragments": fragments,
        "seed_person_mentions": sorted(seed),
        "expected_links": links,
        "taxonomy": case.get("taxonomy"),
        "status": case.get("status"),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
