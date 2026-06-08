"""Кастомные метрики DeepEval для Kirana (retrieval rank, NDCG по художественному тексту)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from pathlib import Path

from deepeval.metrics.base_metric import BaseMetric
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel, Field

from kirana.evaluation.deepeval_llm import KiranaJudgeLLM

_CACHE_VERSION = 5
_ndcg_cache_lock: asyncio.Lock | None = None


def _ndcg_lock() -> asyncio.Lock:
    global _ndcg_cache_lock
    if _ndcg_cache_lock is None:
        _ndcg_cache_lock = asyncio.Lock()
    return _ndcg_cache_lock


def _cache_key(question: str, chunk: str) -> str:
    normalized = (question.strip() + "\n---\n" + chunk.strip()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def _load_cache(path: str) -> dict[str, dict]:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("version") == _CACHE_VERSION:
            entries = data.get("entries", {})
            if isinstance(entries, dict):
                return {str(k): v for k, v in entries.items() if isinstance(v, dict) and "score" in v}
        return {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def _save_cache(path: str, entries: dict[str, dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps({"version": _CACHE_VERSION, "entries": entries}, ensure_ascii=False),
        encoding="utf-8",
    )


class DocRelevanceScoresVPro(BaseModel):
    """Сырые оценки LLM-судьи по анкете v_pro (0..2 по каждому критерию)."""

    entity_match: int = Field(..., ge=0, le=2)
    intent_match: int = Field(..., ge=0, le=2)
    informational_value: int = Field(..., ge=0, le=2)


class DocRelevanceJudgementVPro(BaseModel):
    """Структурированный результат LLM-разметки релевантности."""

    reasoning: str = Field(..., description="Краткий пошаговый анализ")
    scores: DocRelevanceScoresVPro


_RELEVANCE_SCHEMA = DocRelevanceJudgementVPro.model_json_schema()


def calculate_final_relevance(scores: DocRelevanceScoresVPro) -> int:
    """Преобразует entity/intent/value в финальную релевантность 0..3."""
    entity = scores.entity_match
    intent = scores.intent_match
    value = scores.informational_value
    if entity == 0 or value == 0:
        return 0
    if entity == 2 and intent == 2 and value == 2:
        return 3
    if entity == 2 and intent >= 1 and value >= 1:
        return 2
    return 1


def _fiction_relevance_prompt_v_pro(question: str, chunk: str) -> str:
    return f"""Ты — строгий эксперт по RAG-оценке для художественного текста.
Твоя задача — оценить, насколько фрагмент книги пригоден для ответа на конкретный вопрос читателя.

Не проверяй "истину мира" вне фрагмента. Не награждай чанк за простое совпадение имён.
Оценивай, содержит ли он фактуру, которая реально помогает ответить на вопрос.

---
Вопрос читателя:
{question}

---
Оцениваемый фрагмент:
{chunk}

---
### КРИТЕРИИ ОЦЕНКИ

1. entity_match — совпадает ли предмет вопроса.
0: только общая область/случайное имя, но вопрос о другом.
1: тема рядом, но фокус или эпизод не тот.
2: фрагмент точно про нужного персонажа/предмет/событие/механизм.

2. intent_match — совпадает ли тип нужной информации.
0: вопрос требует причины/механизма/последствий, а фрагмент даёт другой тип сведений.
1: частичное совпадение, есть полезная деталь, но не полный ракурс.
2: фрагмент даёт именно тот тип ответа, который ожидает читатель.

3. informational_value — насколько фрагмент полезен для финального ответа.
0: бесполезен или слишком общий.
1: полезный кусочек ответа, но нужен ещё контекст.
2: почти самодостаточный ответ или главный опорный факт.

Верни JSON строго по схеме:
{{
  "reasoning": "краткий анализ: предмет вопроса, тип нужной информации, полезность фрагмента",
  "scores": {{
    "entity_match": 0,
    "intent_match": 0,
    "informational_value": 0
  }}
}}
"""


class KiranaRetrievalRankMetric(BaseMetric):
    """Ранг первого чанка с ``chunk_id``, совпадающим с эталоном ``ground_truth_chunk_id``."""

    def __init__(self, threshold: float = 0.0) -> None:
        super().__init__()
        self.threshold = threshold
        self.name = "Retrieval Rank"
        self.rank: int | None = None
        self.success = False
        self.score = 0.0

    def measure(self, test_case: LLMTestCase) -> float:
        try:
            extra = test_case.additional_metadata or {}
            docs = extra.get("full_retrieval_context") or []
            gt = str(extra.get("ground_truth_chunk_id") or "").strip().lower()
            if not gt:
                self.rank = None
                self.score = 0.0
                self.reason = "Missing ground_truth_chunk_id in additional_metadata"
                self.success = False
                return self.score

            self.rank = None
            for r, doc in enumerate(docs, start=1):
                if not isinstance(doc, dict):
                    continue
                meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                cid = str(meta.get("chunk_id") or "").strip().lower()
                if cid and cid == gt:
                    self.rank = r
                    self.score = float(r)
                    self.reason = f"Found gold chunk at rank {r}"
                    self.success = self.threshold <= 0 or self.score <= self.threshold
                    return self.score

            self.rank = None
            self.score = 0.0
            self.reason = "Gold chunk_id not found in retrieved list"
            self.success = False
            return self.score
        except Exception as e:
            self.rank = None
            self.score = 0.0
            self.reason = f"KiranaRetrievalRankMetric error: {e!s}"
            self.success = False
            return self.score

    def is_successful(self) -> bool:
        return self.success

    async def a_measure(self, test_case: LLMTestCase) -> float:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.measure, test_case)


class KiranaNDCGMetric(BaseMetric):
    """NDCG по списку релевантностей (LLM-судья + опциональный JSON-кэш)."""

    def __init__(
        self,
        eval_llm: KiranaJudgeLLM,
        threshold: float = 0.0,
        cache_path: str | None = None,
    ) -> None:
        super().__init__()
        self.eval_llm = eval_llm
        self.threshold = threshold
        self.cache_path = cache_path and cache_path.strip() or None
        self.name = "NDCG Scores"
        self.relevance_scores: list[int] = []
        self.success = False
        self.score = 0.0
        self._last_raw_scores: DocRelevanceScoresVPro | None = None

    def measure(self, test_case: LLMTestCase) -> float:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.a_measure(test_case))
        msg = "KiranaNDCGMetric.measure from running loop — use a_measure"
        raise RuntimeError(msg)

    async def _score_chunk(self, question: str, chunk: str) -> int:
        prompt = _fiction_relevance_prompt_v_pro(question, chunk)
        response = await self.eval_llm.async_client.chat.completions.create(
            model=self.eval_llm.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "doc_relevance_judgement_v_pro",
                    "strict": True,
                    "schema": _RELEVANCE_SCHEMA,
                },
            },
        )
        content = response.choices[0].message.content
        if content is None:
            self._last_raw_scores = None
            return 0
        parsed = DocRelevanceJudgementVPro.model_validate_json(content)
        self._last_raw_scores = parsed.scores
        return int(calculate_final_relevance(parsed.scores))

    async def a_measure(self, test_case: LLMTestCase) -> float:
        try:
            retrieved = test_case.retrieval_context or []
            if not retrieved:
                self.relevance_scores = []
                self.score = 0.0
                self.reason = "No retrieved documents"
                self.success = False
                return self.score

            question = test_case.input
            cache: dict[str, dict] = {}
            if self.cache_path:
                async with _ndcg_lock():
                    cache = await asyncio.to_thread(_load_cache, self.cache_path)

            my_updates: dict[str, dict] = {}
            scores: list[int] = []
            eiv: list[tuple[int | None, int | None, int | None]] = []
            for chunk in retrieved:
                key = _cache_key(question, chunk)
                if key in cache:
                    entry = cache[key]
                    scores.append(int(entry.get("score", 0)))
                    eiv.append(
                        (
                            entry.get("entity_match"),
                            entry.get("intent_match"),
                            entry.get("informational_value"),
                        ),
                    )
                else:
                    s = await self._score_chunk(question, chunk)
                    scores.append(s)
                    raw = getattr(self, "_last_raw_scores", None)
                    if isinstance(raw, DocRelevanceScoresVPro):
                        my_updates[key] = {
                            "score": int(s),
                            "entity_match": int(raw.entity_match),
                            "intent_match": int(raw.intent_match),
                            "informational_value": int(raw.informational_value),
                        }
                        eiv.append((raw.entity_match, raw.intent_match, raw.informational_value))
                    else:
                        my_updates[key] = {
                            "score": int(s),
                            "entity_match": None,
                            "intent_match": None,
                            "informational_value": None,
                        }
                        eiv.append((None, None, None))

            if self.cache_path and my_updates:
                async with _ndcg_lock():
                    current = await asyncio.to_thread(_load_cache, self.cache_path)
                    current.update(my_updates)
                    await asyncio.to_thread(_save_cache, self.cache_path, current)

            self.relevance_scores = scores

            def _dcg(rels: list[int]) -> float:
                out = 0.0
                for i, rel in enumerate(rels):
                    out += (2 ** float(rel) - 1.0) / math.log2(i + 2)
                return out

            if not self.relevance_scores:
                self.score = 0.0
            else:
                dcg = _dcg(self.relevance_scores)
                idcg = _dcg(sorted(self.relevance_scores, reverse=True))
                self.score = float(dcg / idcg) if idcg > 0 else 0.0
            self.reason = f"Scored {len(self.relevance_scores)} chunks: {self.relevance_scores}. EIV: {eiv}"
            self.success = self.score >= self.threshold
            return self.score
        except Exception as e:
            self.relevance_scores = []
            self.score = 0.0
            self.reason = f"KiranaNDCGMetric error: {e!s}"
            self.success = False
            return self.score

    def is_successful(self) -> bool:
        return self.success
