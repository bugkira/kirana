"""LLM-классификация кандидатов глоссария (structured output).

CLI: ``kirana.tools.glossary_llm_classify``. Пайплайн вызывает ``classify_raw_candidates``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone as _timezone

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    UTC = _timezone.utc  # type: ignore[assignment]
from pathlib import Path
from typing import Any, Literal

from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]

from kirana.core.metrics import inc_llm_request

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

logger = logging.getLogger(__name__)


def _repo_root() -> Path:
    """Корень репо: .../linter_polygon (``src/kirana/glossary/`` → parents[3])."""
    return Path(__file__).resolve().parents[3]


def _load_dotenv() -> None:
    """Подмешивает переменные из .env: сначала из корня репозитория, затем из cwd."""
    if load_dotenv is None:
        logger.warning(
            "Пакет python-dotenv не установлен — креды только из окружения ОС.",
        )
        return
    root_env = _repo_root() / ".env"
    cwd_env = Path.cwd() / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=False)
    if cwd_env.is_file() and cwd_env.resolve() != root_env.resolve():
        load_dotenv(cwd_env, override=False)


AuthorLexiconLabel = Literal["author_lexicon", "common_russian", "uncertain"]

GLOSSARY_LLM_SCHEMA_VERSION = "author_lexicon_llm_classify_v7"


def _pydantic_batch_model():
    """Late import so --help works without pydantic in broken env."""
    from pydantic import BaseModel, ConfigDict, Field

    class MorphologyGuess(BaseModel):
        """Грамматические гипотезы по контексту; для не-author_lexicon оставь все поля пустыми строками."""

        model_config = ConfigDict(extra="forbid")

        gender: str = Field(
            "",
            description="Род (м.р./ж.р./ср.р.) или «не применимо»/«неизвестно», если по контексту нельзя.",
        )
        declension_or_pattern: str = Field(
            "",
            description="Склонение (1/2/3) или краткое описание основы, если угадывается по примерам; иначе пусто/неизвестно.",
        )
        plural_notes: str = Field(
            "",
            description="Есть ли в тексте форма мн.ч.; ожидается ли мн.ч. для этого слова; иначе «не наблюдается»/пусто.",
        )

    class LexiconItemJudgment(BaseModel):
        model_config = ConfigDict(extra="forbid")

        norm: str = Field(description="Точная копия поля norm из входа (для сопоставления).")
        classification: AuthorLexiconLabel = Field(
            description="author_lexicon — новый термин/лор книги, не сводимый к обычному слову; "
            "common_russian — обычное русское слово, в т.ч. намеренно искажённое написание при том же смысле "
            "(«патаму шта»→потому что), обломок слова, разбивка через дефис для интонации реплики, "
            "прозрачная орфографическая/диалектная подмена букв (обшина≈община), шепелявость/акцент («мяшо»≈мясо); "
            "uncertain — нельзя надёжно решить по контексту.",
        )
        meaning_notes: str = Field(
            description="Для author_lexicon: только то, что следует из примеров (цитаты, факты). "
            "Если мало данных — явно написать, чего в тексте нет (не придумывать). "
            "Для common_russian — коротко: нормальная словарная форма/смысл; при искажении **назови явно** стандартное русское слово. "
            "Не маскируй очевидное соответствие (община, мясо и т.п.) под «вымышленное определение». "
            "Для uncertain — причина неуверенности.",
        )
        nominative_singular: str = Field(
            description="Истинная форма им.п. ед.ч. (или канон записи термина), полученная **морфологическим разбором**, "
            "а не копированием norm/token. Обязательно сверься с полем surface_forms в строке батча и с examples. "
            "Для обычных слов — словарная номинативная форма (прозрачные искажения → норма: община, мясо). "
            "Для лор-слов pymorphy в morph_hint часто ошибается — исправь по surface_forms и контексту. "
            "Если без доп. данных нельзя — максимально близкая осторожная гипотеза; не повторяй бездумно то, что в строке входа.",
        )
        morphology_guess: MorphologyGuess = Field(
            default_factory=MorphologyGuess,
            description="Только для classification=author_lexicon: по контексту и словоформам в examples укажи род, склонение (если угадывается), "
            "есть/нет/неясно множественное число. Для common_russian и uncertain — оставь все три подполя пустыми строками.",
        )

    class LexiconBatchJudgment(BaseModel):
        model_config = ConfigDict(extra="forbid")

        items: list[LexiconItemJudgment] = Field(
            description="Ровно по одному элементу на каждую строку входа батча, порядок не обязателен.",
        )

    return LexiconBatchJudgment, LexiconItemJudgment


_EMPTY_MORPHOLOGY: dict[str, str] = {
    "gender": "",
    "declension_or_pattern": "",
    "plural_notes": "",
}


def _ensure_morphology_guess(j: dict[str, Any]) -> None:
    mg = j.get("morphology_guess")
    if not isinstance(mg, dict):
        j["morphology_guess"] = dict(_EMPTY_MORPHOLOGY)
        return
    for k in _EMPTY_MORPHOLOGY:
        mg.setdefault(k, "")


def _load_previous_judgments(prev: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Собирает записи по norm из старого файла (три списка или legacy judgments)."""
    by_norm: dict[str, dict[str, Any]] = {}
    for key in ("author_lexicon", "uncertain", "common_russian", "judgments"):
        arr = prev.get(key)
        if not isinstance(arr, list):
            continue
        for x in arr:
            if isinstance(x, dict) and x.get("norm"):
                by_norm[str(x["norm"])] = x
    return by_norm, set(by_norm.keys())


def _norm_sort_key(j: dict[str, Any]) -> str:
    return str(j.get("norm") or "")


def _split_judgments_by_class(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    auth: list[dict[str, Any]] = []
    unc: list[dict[str, Any]] = []
    com: list[dict[str, Any]] = []
    for j in items:
        c = j.get("classification")
        if c == "author_lexicon":
            auth.append(j)
        elif c == "uncertain":
            unc.append(j)
        else:
            com.append(j)
    return (
        sorted(auth, key=_norm_sort_key),
        sorted(unc, key=_norm_sort_key),
        sorted(com, key=_norm_sort_key),
    )


def _normalize_base_url(raw: str) -> str:
    base = raw.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _build_llm(*, model: str | None, temperature: float) -> Any:
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    base = _normalize_base_url(os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1"))
    m = model or os.environ.get("LLM_MODEL_NAME") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
    key = os.environ.get("OPENAI_API_KEY") or "not-needed"
    return ChatOpenAI(
        model=m,
        base_url=base,
        api_key=SecretStr(key),
        temperature=temperature,
        timeout=120,
    )


SYSTEM_PROMPT = """Ты помощник по разметке текстов на русском для извлечения авторской лексики.

Правила:
0) Чеклист перед классификацией (пройди все пункты; решение должно с ними согласовываться):
   а) **Жанр и тематика** (магия, эльфы, «межмировой» и т.п.) сами по себе НЕ доказательство author_lexicon.
   б) **Продуктивное русское словообразование** (приставки, суффиксы, привычные морфемы вроде «маг-», «меж-», прилагательные на -ский/-ический и т.д.): если смысл **разложим** по известным русским частям и контексту без отдельного вымышленного объекта — чаще **common_russian**, а не «неологизм мира».
   в) **Искажение / игра с написанием / речь персонажа** → см. п.1 про консервативный критерий; при споре между «редкое имя/термин» и «искажённое обычное слово» без однозначности — **uncertain**, не подбирай «русскую норму» ради класса common_russian.
   г) **Мало контекста** (только упоминание, нет определения): не ставь author_lexicon только из-за редкости OOV; по умолчанию **uncertain**, если нельзя опереться на п.1 (i)-(ii).
   д) **author_lexicon** — только если текст вводит **содержательно новую** единицу лексикона (термин, имя мира, неологизм со своим смыслом), а не стилистическую подачу известного русского.

1) Классифицируй каждую единицу:
   - author_lexicon — только если это действительно новая лексика мира автора (термин, имя, неологизм со своим смыслом), а не переиначивание известного русского.
   - common_russian — обычные слова и устойчивые выражения, в том числе:
     • **Искажённое написание / обломок / дефисная «ломка» / шепелявость** → common_russian **только если одновременно**: (i) по контексту **однозначен тот же референт**, что у общеупотребительного слова или устойчивого выражения; (ii) замена букв, усечение, дефисы **прозрачно** указывают на эту единицу **без правдоподобной альтернативы** «отдельное имя/термин». Если для «исправления до русской нормы» нужны натяжка, несколько равносильных кандидатов-лемм или субъективная этимология — **не** объявляй common_russian с выдуманной «нормой»; ставь **uncertain** (или author_lexicon, если контекст явно задаёт отдельный объект мира, а не игру с известным словом).
     • обломок или усечённая форма общеупотребительного слова в речи персонажа при том же условии однозначности;
     • общеупотребительное слово или фраза, разбитая дефисами/переносами для передачи интонации, паузы, эмоции реплики — по смыслу то же слово/выражение → common_russian при однозначности по контексту;
     • **прозрачная подмена букв** при том же смысле: common_russian только при **очевидном** чтении как то же слово; иначе uncertain.
     • **шепелявость, акцент, дефект речи**: common_russian, если по контексту ясно тот же предмет, что и у обычного слова; при сомнении — **uncertain**, не author_lexicon, пока текст явно не вводит **отдельный** вымышленный объект с другим значением.
   - Разговорный, жаргонный, грубый слой (в т.ч. оценочные обращения): по умолчанию **common_russian**, если это узнаваемая русская единица; редкая жаргонность ≠ авторский термин.
   - uncertain — нельзя надёжно отличить лор от искажения/игры с обычным словом **или** не выполнен консервативный критерий для common_russian по пункту выше.
   - **Самосогласованность**: если в meaning_notes допускаешь формулировки уровня «только упоминание», «неясно», «возможно искажение, но не уверен», «несколько толкований» — **нельзя** ставить author_lexicon; чаще **uncertain** (или common_russian, только если пункт про искажение выполнен однозначно).

2) Значение и описание (поле meaning_notes):
   - Сначала **одна короткая строка**: по какому шагу из п.0 принято решение (без пересказа всего текста).
   - Опирайся ТОЛЬКО на переданные фрагменты контекста. Не добавляй эпитеты, материал (шерсть, чешуя), цвет, размер,
     если этого нет в тексте.
   - Если в тексте только имя существа/термина без пояснения — так и напиши (например: «в фрагментах только упоминание, внешний вид не описан»).
   - Для common_russian кратко объясни (синоним, тип словарной единицы), без фантазии про сюжет.
   - Если для common_russian ты **уверен** в конкретной русской норме — назови её. Если уверенности нет — **не выдумывай** «норму» ради красивого объяснения; лучше **uncertain** и честно опиши неоднозначность.

3) Не дублируй длинные цитаты; достаточно точных формулировок из смысла контекста.

4) Поле nominative_singular — это **результат размышления о словоизменении и каноне слова**, а не поле «повтори то, что дали».
   - Во входе есть **surface_forms** (все словоформы кандидата с частотами) — **обязательно** сверься с ними и с examples: выбери **одну** согласованную номинативную основу для всей парадигмы. Не подставляй лемму pymorphy, если она **ломает** цепочку форм из текста (напр. зверя зовут «Авхай», есть «авхаем» — номинатив скорее **авхай**, а не женская лемма «авхая», если мужской род и обращения это поддерживают).
   - morph_hint: первая лемма pymorphy для token. Для общеупотребительного русского часто верна; для **имён, зверей, OOV** часто **неверна** — поправь по surface_forms и смыслу.
   - **Запрещено** автоматически ставить в nominative_singular то же, что norm или token, если по суффиксам/контексту видно типичное **не-номинативное** окончание или лемма очевидно другая (напр. «илбэча» → «илбэч», «шаварчике» → «шаварчик»).
   - Если norm в cold_select — «самая короткая поверхность», она может совпасть с им.п., а может быть **другой падеж**; не предполагай «уже номинатив» без проверки.
   - Для common_russian с игривым написанием — словарный номинатив **только если** класс уже обоснован как common_russian по п.1 без спора; не копируй намеренные ошибки вместо нормы. Если класс **uncertain** из‑за неоднозначности «искажение vs имя» — **не** подставляй уверенную «исправленную» русскую лемму; лучше форма, согласованная с surface_forms/examples, или явная пометка неуверенности.
   - Для настоящего author_lexicon (тукка, чавга и т.д.) номинатив должен **согласовываться** с набором словоформ; не выдумывай окончание, противоречащее тому, что уже есть в surface_forms.

5) Поле morphology_guess (вложенный объект gender, declension_or_pattern, plural_notes):
   - Заполняй **только** если classification = author_lexicon и по контексту/словоформам в примерах можно что-то разумно сказать.
   - Род: м.р./ж.р./ср.р. или «неизвестно»/«не применимо» (не существительное).
   - Склонение: 1/2/3 или кратко «похоже на … склонение», если видно по окончаниям в тексте; иначе «неизвестно» или пусто.
   - Множественное число: отметь, встречается ли мн.ч. в фрагментах; ожидается ли для обозначаемого объекта; если в тексте только ед.ч. — так и укажи.
   - Для common_russian и uncertain — все три строки оставь пустыми.

Итог: author_lexicon — только там, где появляется что-то содержательно новое для лексикона книги, а не стилистическая подача известного русского."""

USER_BATCH_TEMPLATE = """Ниже батч кандидатов из одного художественного текста. Для каждой строки верни ровно один объект items с тем же norm.

Помни: обломки, дефисная «ломка», прозрачные замены букв и передача речи персонажа часто дают **common_russian**, но только если **однозначно** тот же референт, что у обычного слова; при любой натяжке «подогнать под русскую норму» — **uncertain**, не выдавай common_russian ради выдуманного «исправления». OOV и редкость формы ≠ авторская лексика без содержательного лора в тексте.

Формат входа (каждая строка — один кандидат):
- norm: каноническая форма (из пайплайна; не обязана быть им.п.)
- token: основная словоформа в тексте
- surface_forms: все учтённые словоформы с частотами (для парадигмы и номинатива)
- morph_hint: лемма pymorphy для token (подсказка; на OOV/именах часто неверна)
- count: число вхождений
- examples: до {max_ex} коротких фрагментов с этим словом

{payload}

Верни structured output: список items с полями norm, classification, meaning_notes, nominative_singular, morphology_guess для ВСЕХ norm из списка выше.
Для morphology_guess при author_lexicon заполни gender / declension_or_pattern / plural_notes по правилам system; иначе три пустые строки."""


@dataclass
class CandidateRow:
    norm: str
    token: str
    surface_forms_summary: str
    pymorphy_normal_form: str
    count: int
    examples: list[str]


def _load_candidates(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        msg = "Ожидается JSON-массив кандидатов"
        raise TypeError(msg)
    return data


def _pymorphy_lemma_hint(morph: MorphAnalyzer, token: str) -> str:
    parses = morph.parse(token)
    if not parses:
        return ""
    return str(parses[0].normal_form).lower()


def _compact_surface_forms(item: dict[str, Any], *, max_forms: int = 35) -> str:
    """Строка для батча: формы по убыванию частоты."""
    sf = item.get("surface_forms")
    if not isinstance(sf, list) or not sf:
        return "—"
    pairs: list[tuple[str, int]] = []
    for entry in sf:
        if not isinstance(entry, dict):
            continue
        form = str(entry.get("form", "")).strip()
        if not form:
            continue
        cnt = int(entry.get("count", 0))
        pairs.append((form, cnt))
    if not pairs:
        return "—"
    pairs.sort(key=lambda x: (-x[1], x[0].casefold()))
    pairs = pairs[:max_forms]
    return ", ".join(f"{f}×{c}" for f, c in pairs)


def _rows_from_raw(
    morph: MorphAnalyzer,
    raw: list[dict[str, Any]],
    *,
    only_oov: bool,
    max_examples: int,
    limit: int | None,
) -> list[CandidateRow]:
    rows: list[CandidateRow] = []
    for item in raw:
        reasons = item.get("reasons") or []
        if only_oov and "oov" not in reasons:
            continue
        norm = str(item.get("norm", ""))
        token = str(item.get("token", norm))
        count = int(item.get("count", 0))
        ex = item.get("examples") or []
        if not norm:
            continue
        examples = [str(e) for e in ex[:max_examples]]
        morph_nf = _pymorphy_lemma_hint(morph, token)
        sf_line = _compact_surface_forms(item)
        rows.append(
            CandidateRow(
                norm=norm,
                token=token,
                surface_forms_summary=sf_line,
                pymorphy_normal_form=morph_nf,
                count=count,
                examples=examples,
            ),
        )
    if limit is not None:
        rows = rows[:limit]
    return rows


def _format_payload(batch: list[CandidateRow], *, max_ex: int) -> str:
    lines: list[str] = []
    for i, r in enumerate(batch, start=1):
        ex_block = "\n".join(f"    - {e}" for e in r.examples[:max_ex]) if r.examples else "    - (нет примеров)"
        hint = r.pymorphy_normal_form or "—"
        lines.append(
            f"{i}. norm=`{r.norm}` token=`{r.token}` morph_hint=`{hint}` count={r.count}\n"
            f"   surface_forms: {r.surface_forms_summary}\n"
            f"   examples:\n{ex_block}",
        )
    return "\n\n".join(lines)


def _norms_match_expected(
    by_norm: dict[str, Any],
    expected: set[str],
) -> None:
    missing = expected - set(by_norm)
    extra = set(by_norm) - expected
    if missing or extra:
        msg = f"Несовпадение norm: missing={missing!s} extra={extra!s}"
        raise ValueError(msg)


async def _invoke_batch(
    llm: Any,
    batch: list[CandidateRow],
    *,
    max_examples: int,
    max_retries: int,
) -> list[dict[str, Any]]:
    batch_model, _ = _pydantic_batch_model()
    structured = llm.with_structured_output(batch_model)
    from langchain_core.messages import HumanMessage, SystemMessage

    payload = _format_payload(batch, max_ex=max_examples)
    human = USER_BATCH_TEMPLATE.format(max_ex=max_examples, payload=payload)
    expected_norms = {r.norm for r in batch}

    last_err: BaseException | None = None
    for attempt in range(max_retries):
        try:
            inc_llm_request(stage="glossary.llm_batch", kind="structured", status="attempt", llm=llm)
            out = await structured.ainvoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)],
            )
            inc_llm_request(stage="glossary.llm_batch", kind="structured", status="ok", llm=llm)
            parsed = batch_model.model_validate(out) if isinstance(out, dict) else out
            by_norm = {j.norm: j for j in parsed.items}
            _norms_match_expected(by_norm, expected_norms)
            return [j.model_dump() for j in parsed.items]
        except (TypeError, ValueError) as e:
            inc_llm_request(stage="glossary.llm_batch", kind="structured", status="error", llm=llm)
            last_err = e
            await asyncio.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


async def _run_batches(
    *,
    llm: Any,
    rows: list[CandidateRow],
    done_norms: set[str],
    batch_size: int,
    max_examples: int,
    max_retries: int,
) -> list[dict[str, Any]]:
    pending = [r for r in rows if r.norm not in done_norms]
    results: list[dict[str, Any]] = []
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        logger.info("glossary LLM batch %s: %s items", i // batch_size + 1, len(batch))
        items = await _invoke_batch(llm, batch, max_examples=max_examples, max_retries=max_retries)
        for it in items:
            it["batch_index"] = i // batch_size
            it["classified_at"] = datetime.now(UTC).isoformat()
        results.extend(items)
    return results


async def classify_raw_candidates(
    *,
    raw: list[dict[str, Any]],
    morph: MorphAnalyzer,
    llm: Any,
    batch_size: int = 20,
    only_oov: bool = True,
    max_examples: int = 5,
    limit: int | None = None,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Классификация списка кандидатов (как из ``candidates_to_raw_list``)."""
    rows = _rows_from_raw(
        morph,
        raw,
        only_oov=only_oov,
        max_examples=max_examples,
        limit=limit,
    )
    if not rows:
        return []
    items = await _run_batches(
        llm=llm,
        rows=rows,
        done_norms=set(),
        batch_size=max(1, batch_size),
        max_examples=max(1, max_examples),
        max_retries=max(1, max_retries),
    )
    row_by_norm = {r.norm: r for r in rows}
    for j in items:
        _ensure_morphology_guess(j)
        r = row_by_norm.get(str(j.get("norm", "")))
        if r is not None:
            j["pymorphy_normal_form_hint"] = r.pymorphy_normal_form
    return items


def merge_classified_with_existing(
    *,
    new_items: list[dict[str, Any]],
    by_existing: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Объединяет новые разметки с уже имеющимися по ``norm`` (для возобновления CLI)."""
    by_norm: dict[str, dict[str, Any]] = dict(by_existing)
    for it in new_items:
        by_norm[str(it["norm"])] = it
    return sorted(by_norm.values(), key=lambda x: (x.get("norm") or ""))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM: авторская лексика vs общеупотребительное (structured output)")
    p.add_argument("--candidates-json", type=Path, required=True, help="Путь к *_candidates.json из cold_select")
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Куда писать результат (по умолчанию рядом: <stem>_llm_lexicon.json)",
    )
    p.add_argument("--batch-size", type=int, default=20, help="Размер батча для одного вызова LLM")
    p.add_argument("--max-examples", type=int, default=5, help="Сколько примеров контекста передавать на кандидата")
    p.add_argument("--only-oov", action=argparse.BooleanOptionalAction, default=True, help="Только строки с тегом oov")
    p.add_argument("--limit", type=int, default=None, help="Обработать только первые N строк (отладка)")
    p.add_argument("--model", type=str, default=None, help="Переопределить LLM_MODEL_NAME")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-retries", type=int, default=3)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()  # до чтения os.environ в _build_llm
    args = _parse_args(argv)
    path = args.candidates_json.expanduser().resolve()
    if not path.is_file():
        logger.error("Файл не найден: %s", path)
        return 2

    out_path = args.out_json
    if out_path is None:
        out_path = path.with_name(f"{path.stem}_llm_lexicon.json")
    else:
        out_path = out_path.expanduser().resolve()

    raw = _load_candidates(path)
    morph = MorphAnalyzer()
    rows = _rows_from_raw(
        morph,
        raw,
        only_oov=args.only_oov,
        max_examples=args.max_examples,
        limit=args.limit,
    )
    if not rows:
        logger.error("Нет строк для обработки (проверьте --only-oov / входной JSON).")
        return 1

    by_existing: dict[str, dict[str, Any]] = {}
    done_norms: set[str] = set()
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            by_existing, done_norms = _load_previous_judgments(prev)
        except (OSError, json.JSONDecodeError, TypeError):
            by_existing = {}
            done_norms = set()

    llm = _build_llm(model=args.model, temperature=args.temperature)
    new_items = asyncio.run(
        _run_batches(
            llm=llm,
            rows=rows,
            done_norms=done_norms,
            batch_size=max(1, args.batch_size),
            max_examples=max(1, args.max_examples),
            max_retries=max(1, args.max_retries),
        ),
    )

    merged = merge_classified_with_existing(new_items=new_items, by_existing=by_existing)

    row_by_norm = {r.norm: r for r in rows}
    for j in merged:
        _ensure_morphology_guess(j)
        r = row_by_norm.get(str(j.get("norm", "")))
        if r is not None:
            j["pymorphy_normal_form_hint"] = r.pymorphy_normal_form

    author_lexicon, uncertain, common_russian = _split_judgments_by_class(merged)

    payload = {
        "schema": GLOSSARY_LLM_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_candidates": str(path),
        "params": {
            "batch_size": args.batch_size,
            "only_oov": args.only_oov,
            "max_examples": args.max_examples,
            "model": args.model or os.environ.get("LLM_MODEL_NAME"),
            "temperature": args.temperature,
        },
        "author_lexicon": author_lexicon,
        "uncertain": uncertain,
        "common_russian": common_russian,
        "counts": {
            "author_lexicon": len(author_lexicon),
            "uncertain": len(uncertain),
            "common_russian": len(common_russian),
            "total": len(merged),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "OK: %s новых, всего %s (author=%s, uncertain=%s, common=%s) -> %s",
        len(new_items),
        len(merged),
        len(author_lexicon),
        len(uncertain),
        len(common_russian),
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
