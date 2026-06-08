# src/kirana/rag/postprocess.py
# Валидация ответа RAG: ссылки [1]..[N], цитаты «...», опционально consistency (экстрактор + NLI).
# По дизайну architecture/data_processing/DONE_rag_postprocessing/rag_postprocessing_design.md

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from rapidfuzz import fuzz

from kirana.rag.nli_checker import load_nli_model, nli_check
from kirana.rag.prompts import EXTRACTOR_SYSTEM_PROMPT, RAG_REFINE_PROMPT_TEMPLATE
from kirana.rag.schemas import ExtractionResult

logger = logging.getLogger(__name__)

# Длины сниппетов в сообщениях об ошибках и плашках (PLR2004)
_MAX_SNIPPET_LEN = 80
_MAX_PLACE_SNIPPET_LEN = 60


class HasPageContent(Protocol):
    """Протокол для документа с page_content (LangChain Document)."""

    page_content: str
    metadata: dict[str, Any]


class PostprocessConfig(Protocol):
    """Минимальный конфиг для валидации (атрибуты из Settings)."""

    rag_validate_citations: bool
    rag_validate_quotes: bool
    rag_quote_similarity_threshold: float


def _is_summary_source(doc: HasPageContent) -> bool:
    """True если документ является резюме (summaries) и не должен участвовать
    в проверке дословных цитат.

    Резюме (B_summaries) — производный слой; дословные цитаты «...» должны
    подтверждаться первичным текстом, а не пересказом.
    """
    meta = getattr(doc, "metadata", {}) or {}
    return meta.get("context_tier_detail") == "B_summaries" or meta.get("summary_level") in {
        "unit",
        "document",
    }


def _filter_sources_for_quote_validation(
    source_documents: Sequence[HasPageContent],
) -> list[HasPageContent]:
    """Исключает резюме из источников для quote validation."""
    return [d for d in source_documents if not _is_summary_source(d)]


def make_postprocess_config(settings: Any, extractor_llm: Any = None) -> Any:
    """Обёртка над settings для передачи rag_extractor_llm в постобработку.

    Когда rag_validate_consistency=True, в lifespan создают экстрактор
    LLM и передают сюда.
    """

    class _Wrapper:
        def __init__(self, s: Any, llm: Any = None) -> None:
            self._s = s
            self.rag_extractor_llm = llm

        def __getattr__(self, name: str) -> Any:
            return getattr(self._s, name)

    return _Wrapper(settings, extractor_llm)


@dataclass
class ValidationReport:
    """Отчёт валидации ответа (п.

    4 дизайна).
    """

    citation_check: str  # "ok" | "invalid_refs" | "no_refs"
    invalid_ref_numbers: list[int] = field(default_factory=list)
    quote_check: str = "skipped"  # "ok" | "quote_not_found" | "skipped"
    quote_violations: list[str] = field(default_factory=list)
    consistency_check: str = "skipped"  # "ok" | "fail" | "skipped"
    nli_violations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ValidationResult:
    """Результат validate_answer: ответ, прошла ли валидация, отчёт."""

    final_answer: str
    validation_passed: bool
    validation_report: ValidationReport
    refine_used: bool = False


def extract_citation_numbers(answer: str) -> list[int]:
    """Извлекает уникальные номера ссылок из ответа.

    Только формат [число] (regex \\[(\\d+)\\]).
    """
    if not answer:
        return []
    matches = re.findall(r"\[(\d+)\]", answer)
    seen: set[int] = set()
    result: list[int] = []
    for m in matches:
        n = int(m)
        if n not in seen:
            seen.add(n)
            result.append(n)
    return result


def validate_citations(
    answer: str,
    source_documents: Sequence[HasPageContent],
) -> tuple[str, list[int]]:
    """Проверка ссылок: все номера из ответа должны быть в диапазоне 1..N.

    Возвращает (citation_check, invalid_ref_numbers).
    """
    extracted = extract_citation_numbers(answer)
    if not extracted:
        return ("no_refs", [])
    num_sources = len(source_documents)
    invalid = [n for n in extracted if n < 1 or n > num_sources]
    if invalid:
        return ("invalid_refs", invalid)
    return ("ok", [])


# Кавычки-ёлочки (один формат по контракту)
QUOTE_OPEN = "\u00ab"  # «
QUOTE_CLOSE = "\u00bb"  # »


def extract_quotes_from_answer(answer: str) -> list[str]:
    """Извлекает текст внутри « и » (только ёлочки по контракту)."""
    if not answer:
        return []
    # Жадный поиск между « и »
    pattern = re.compile(re.escape(QUOTE_OPEN) + r"(.*?)" + re.escape(QUOTE_CLOSE), re.DOTALL)
    return [m.group(1).strip() for m in pattern.finditer(answer) if m.group(1).strip()]


def normalize_for_quote_compare(s: str) -> str:
    """Нормализация для сравнения: lower(), collapse whitespace, ё→е, тире к
    одному символу."""
    if not s:
        return ""
    s = s.lower().strip()
    # collapse whitespace; ё -> е (кириллица) для сопоставления цитат
    s = re.sub(r"\s+", " ", s).replace("\u0451", "\u0435")
    # тире/дефисы к одному (минус), кавычки к одному варианту
    return (
        re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212\-]", "-", s)
        .replace(QUOTE_OPEN, '"')
        .replace(QUOTE_CLOSE, '"')
    )


def _best_ratio_for_quote(quote: str, chunk_texts: list[str]) -> float:
    """Максимальный ratio (0..1) для цитаты по всем чанкам (ratio и
    partial_ratio)."""
    nq = normalize_for_quote_compare(quote)
    if not nq:
        return 0.0
    best = 0.0
    for chunk in chunk_texts:
        nc = normalize_for_quote_compare(chunk)
        r = fuzz.ratio(nq, nc) / 100.0
        best = max(best, r)
        pr = fuzz.partial_ratio(nq, nc) / 100.0
        best = max(best, pr)
    return best


def quote_fuzzy_score_against_chunk(quote: str, chunk_text: str) -> float:
    """Та же метрика, что `validate_quotes` / RAG postprocess: 0..1 по одному чанку.

    Используется в deep research quote gate и других узлах без дублирования логики.
    """
    return _best_ratio_for_quote(quote, [chunk_text])


def validate_quotes(
    quotes: list[str],
    source_documents: Sequence[HasPageContent],
    threshold: float,
) -> tuple[str, list[str]]:
    """Проверка цитат через fuzzy matching.

    Цитата валидна, если для какого-то чанка
    ratio >= threshold (0..1). Иначе quote_not_found и violations.
    """
    if not quotes:
        return ("ok", [])
    chunk_texts = [doc.page_content for doc in source_documents]
    violations = [q for q in quotes if _best_ratio_for_quote(q, chunk_texts) < threshold]
    if violations:
        return ("quote_not_found", violations)
    return ("ok", [])


def assemble_premise(
    source_refs: list[int],
    source_documents: Sequence[HasPageContent],
) -> str:
    """Собирает premise для NLI: конкатенация page_content чанков по номерам
    source_refs.

    Без обрезки по токенам на первых этапах (см. phase3 doc).
    """
    parts = [
        source_documents[i - 1].page_content for i in source_refs if 1 <= i <= len(source_documents)
    ]
    return " ".join(parts)


def extract_verifiable_claims_via_llm(
    answer_text: str,
    config: PostprocessConfig,
) -> list[Any]:
    """Вызывает модель-экстрактор по тексту ответа; возвращает список NLIClaim.

    Если экстрактор не настроен (rag_extractor_llm отсутствует) или
    парсинг провалился — возвращает [].
    """
    claims: list[Any] = []
    llm = getattr(config, "rag_extractor_llm", None)
    if llm is None:
        return claims

    try:
        structured_llm = llm.with_structured_output(ExtractionResult)
    except (ValueError, AttributeError, TypeError) as e:
        logger.warning("Экстрактор: with_structured_output недоступен: %s", e)
        return claims

    try:
        messages = [
            SystemMessage(content=EXTRACTOR_SYSTEM_PROMPT),
            HumanMessage(content="Текст для анализа:\n" + answer_text),
        ]
        result = structured_llm.invoke(messages)
        if result and getattr(result, "claims", None):
            claims = list(result.claims)
    except (ValueError, TypeError, RuntimeError, OSError) as e:
        logger.warning("Экстрактор: ошибка вызова или парсинга: %s", e)
    return claims


def _get_claim_refs(claim: Any) -> list[int]:
    """Извлекает source_refs из claim (объект с атрибутом или dict)."""
    if hasattr(claim, "source_refs"):
        return list(claim.source_refs) if claim.source_refs else []
    if isinstance(claim, dict):
        return claim.get("source_refs", []) or []
    return []


def _get_claim_statement(claim: Any) -> str:
    """Извлекает statement из claim (объект с атрибутом или dict)."""
    if hasattr(claim, "statement"):
        return claim.statement or ""
    if isinstance(claim, dict):
        return claim.get("statement", "") or ""
    return ""


def _run_nli_on_claims(
    valid_claims: list[Any],
    source_documents: Sequence[HasPageContent],
    config: PostprocessConfig,
) -> tuple[list[dict[str, Any]], bool]:
    """Запускает NLI по valid_claims.

    Возвращает (nli_violations, skipped).     skipped=True при ошибке
    загрузки/вызова.
    """
    try:
        model_name = getattr(
            config,
            "rag_nli_model_name",
            "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        )
        threshold = getattr(config, "rag_nli_entailment_threshold", 0.6)
        nli_device = getattr(config, "rag_nli_device", None)
        nli_model = load_nli_model(model_name, device=nli_device)
        violations: list[dict[str, Any]] = []
        for c in valid_claims:
            statement = _get_claim_statement(c)
            refs = _get_claim_refs(c)
            premise = assemble_premise(refs, source_documents)
            label, _ = nli_check(premise, statement, nli_model, threshold)
            if label != "entailment":
                violations.append(
                    {
                        "fragment": statement,
                        "source_refs": refs,
                        "check_type": "logic",
                        "result": label,
                    },
                )
    except (RuntimeError, ValueError, OSError) as e:
        logger.warning("NLI проверка не выполнена: %s", e)
        return ([], True)
    else:
        return (violations, False)


def _split_claims_by_ref_validity(
    claims: list[Any],
    num_sources: int,
) -> tuple[list[Any], list[int]]:
    """Разделяет claims на valid_claims (все refs в [1, num_sources]) и список
    невалидных номеров refs."""
    invalid_refs_from_claims: list[int] = []
    valid_claims: list[Any] = []
    for c in claims:
        refs = _get_claim_refs(c)
        if not refs:
            continue
        if all(1 <= r <= num_sources for r in refs):
            valid_claims.append(c)
        else:
            invalid_refs_from_claims.extend(r for r in refs if r < 1 or r > num_sources)
    return (valid_claims, invalid_refs_from_claims)


def _run_consistency_check(
    report: ValidationReport,
    answer: str,
    source_documents: Sequence[HasPageContent],
    config: PostprocessConfig,
) -> None:
    """Заполняет consistency_check и nli_violations в report (NLI по claims от
    экстрактора)."""
    claims = extract_verifiable_claims_via_llm(answer, config)
    num_sources = len(source_documents)
    valid_claims, invalid_refs_from_claims = _split_claims_by_ref_validity(claims, num_sources)
    if invalid_refs_from_claims:
        report.invalid_ref_numbers = list(
            set(report.invalid_ref_numbers) | set(invalid_refs_from_claims),
        )
        if report.citation_check == "ok":
            report.citation_check = "invalid_refs"
    if not valid_claims:
        report.consistency_check = "ok"
        return
    nli_violations, nli_skipped = _run_nli_on_claims(valid_claims, source_documents, config)
    report.nli_violations = nli_violations
    if nli_skipped:
        report.consistency_check = "skipped"
    else:
        report.consistency_check = "fail" if report.nli_violations else "ok"


def validate_answer(
    answer: str,
    source_documents: Sequence[HasPageContent],
    config: PostprocessConfig,
) -> ValidationResult:
    """Полная валидация: ссылки и при включённом флаге — цитаты.

    Без refine и без consistency. Возвращает ValidationResult.
    """
    report = ValidationReport(citation_check="ok", invalid_ref_numbers=[])
    # Ссылки
    if config.rag_validate_citations:
        report.citation_check, report.invalid_ref_numbers = validate_citations(
            answer,
            source_documents,
        )
    # Цитаты
    if config.rag_validate_quotes and source_documents:
        quote_sources = _filter_sources_for_quote_validation(source_documents)
        quotes = extract_quotes_from_answer(answer)
        report.quote_check, report.quote_violations = validate_quotes(
            quotes,
            quote_sources,
            config.rag_quote_similarity_threshold,
        )
    elif config.rag_validate_quotes and not source_documents:
        report.quote_check = "skipped"

    if getattr(config, "rag_validate_consistency", False) and source_documents:
        _run_consistency_check(report, answer, source_documents, config)

    passed = (
        report.citation_check not in {"invalid_refs", "no_refs"}
        and report.quote_check != "quote_not_found"
        and report.consistency_check != "fail"
    )
    return ValidationResult(
        final_answer=answer,
        validation_passed=passed,
        validation_report=report,
        refine_used=False,
    )


def build_refine_prompt(
    question: str,
    context: str,
    current_answer: str,
    validation_report: ValidationReport,
    n_fragments: int,
) -> str:
    """Собирает промпт для self-refine: вопрос, контекст, текущий ответ и
    конкретизированный список ошибок из validation_report (п.

    6 дизайна). Анти-ленивая формулировка: «найди правильную
    формулировку или номер; удаляй только если факта нет ни в одном
    фрагменте».
    """
    errors: list[str] = []

    if validation_report.citation_check == "invalid_refs" and validation_report.invalid_ref_numbers:
        invalids = sorted(set(validation_report.invalid_ref_numbers))
        errors.extend(
            f"- Ошибка-типы: INVALID_REF. Ты сослался на [{k}], но в контексте есть только фрагменты 1..{n_fragments}. "
            "Найди правильную формулировку или точный номер документа из 1..N для этого утверждения. "
            "Удаляй эту информацию только если такого факта нет ни в одном из фрагментов контекста."
            for k in invalids
        )
    if validation_report.citation_check == "no_refs":
        errors.append(
            f"- Ошибка-типы: NO_REFS. Ты не привёл ни одной ссылки вида [k]. Контракт требует ссылки на фрагменты 1..{n_fragments}. "
            "Добавь в ответ ссылки [1], [2], … там, где утверждения опираются на конкретные фрагменты контекста. "
            "Не добавляй новых фактов без опоры на фрагменты.",
        )
    if validation_report.quote_check == "quote_not_found" and validation_report.quote_violations:
        errors.extend(
            (
                f"- Ошибка-типы: QUOTATION_MISMATCH. Ты процитировал «{q[:_MAX_SNIPPET_LEN]}{'…' if len(q) > _MAX_SNIPPET_LEN else ''}» как из контекста, "
                f"но этого текста нет ни в одном фрагменте. Найди в фрагментах 1..{n_fragments} "
                "точную или максимально близкую формулировку и замени цитату на неё. "
                "Удаляй утверждение только если соответствующего факта нет ни в одном документе контекста."
            )
            for q in validation_report.quote_violations
        )
    if validation_report.consistency_check == "fail":
        errors.append(
            "- Ошибка-типы: CONTRADICTION. В ответе есть утверждение, противоречащее контексту. "
            "Исправь или удали его, оставив только то, что следует из фрагментов 1..N.",
        )

    errors_text = "\n".join(errors) if errors else "Нет списка ошибок."
    return RAG_REFINE_PROMPT_TEMPLATE.format(
        question=question,
        context=context,
        current_answer=current_answer,
        errors_text=errors_text,
        n_fragments=n_fragments,
    )


def build_validation_warning(validation_report: ValidationReport) -> dict[str, Any]:
    """Формирует данные для плашки-предупреждения и списка проблемных мест (п.

    6, 7 дизайна). Возвращает {"message": str, "problematic_places":
    list[str]} для UI.
    """
    message = (
        "Ответ модели в некоторых местах может не соответствовать источникам "
        "или содержать неточные ссылки/цитаты."
    )
    places: list[str] = []
    if validation_report.citation_check == "invalid_refs":
        places.extend(
            f"Ссылка [{k}] отсутствует в контексте." for k in validation_report.invalid_ref_numbers
        )
    if validation_report.citation_check == "no_refs":
        places.append(
            f"В ответе нет ссылок вида [k] (контракт требует ссылки на фрагменты 1..{len(validation_report.invalid_ref_numbers) or 'N'}).",
        )
    if validation_report.quote_check == "quote_not_found":
        places.extend(
            f"Цитата «{(q[:_MAX_PLACE_SNIPPET_LEN] + '…') if len(q) > _MAX_PLACE_SNIPPET_LEN else q}» не найдена в источниках."
            for q in validation_report.quote_violations
        )
    if validation_report.consistency_check == "fail":
        places.extend(
            (
                f"Утверждение не следует из контекста: «{(f[:_MAX_SNIPPET_LEN] + '…') if len(f) > _MAX_SNIPPET_LEN else f}»"
                if (f := v.get("fragment", ""))
                else "Утверждение противоречит контексту."
            )
            for v in validation_report.nli_violations
        )
    return {"message": message, "problematic_places": places}
