"""Синтетические golden-кейсы: Qdrant + staged LLM отбора/генерации/judge."""

from __future__ import annotations

import json
import random
from typing import Any
from uuid import UUID

from loguru import logger
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from kirana.evaluation.golden_export import golden_case_dict_from_qa
from kirana.evaluation.llm_json import chat_completions_json_schema
from kirana.evaluation.models import ChunkSuitability, QAPair, QAQualityVerdict
from kirana.evaluation.prompts.synthetic_qa import (
    get_chunk_suitability_prompt,
    get_qa_generation_prompt,
    get_quality_judge_prompt,
)
from kirana.evaluation.settings import KiranaDatasetGenSettings


class SyntheticGoldenGenerator:
    """Генерация списка кейсов в формате ``golden_cases.json`` из чанков Qdrant."""

    def __init__(
        self,
        settings: KiranaDatasetGenSettings,
        *,
        book_label: str | None = None,
        question_configs: list[tuple[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.book_label = (book_label if book_label is not None else settings.book_label).strip()
        if question_configs is None:
            self.difficulty_names = ["простой", "средний", "сложный"]
            self._question_weights: tuple[float, ...] | None = (0.55, 0.30, 0.15)
        else:
            self.difficulty_names = [name for name, _ in question_configs]
            self._question_weights = None
        self.rng = random.Random(settings.random_seed)
        url = f"{'https' if settings.qdrant_https else 'http'}://{settings.qdrant_host}:{settings.qdrant_port}"
        self._client = QdrantClient(
            url=url,
            api_key=settings.qdrant_api_key,
            https=settings.qdrant_https,
        )
        self._qa_schema = QAPair.model_json_schema()
        self._suitability_schema = ChunkSuitability.model_json_schema()
        self._quality_schema = QAQualityVerdict.model_json_schema()
        self._total = 0
        self.stats: dict[str, int] = {
            "scrolled": 0,
            "suitable": 0,
            "qa_generated": 0,
            "quality_accepted": 0,
            "rejected_by_suitability": 0,
            "rejected_by_quality": 0,
            "llm_failures": 0,
        }

    def _pick_difficulty(self) -> str:
        if self._question_weights is not None:
            idx = self.rng.choices(
                range(len(self.difficulty_names)),
                weights=list(self._question_weights),
                k=1,
            )[0]
            return self.difficulty_names[idx]
        return self.rng.choice(self.difficulty_names)

    def _scroll_chunks(self, *, limit: int) -> list[Any]:
        sid = str(self.settings.source_id).strip()
        try:
            UUID(sid)
        except ValueError as e:
            msg = f"Invalid SOURCE_ID (expected UUID): {sid!r}"
            raise ValueError(msg) from e

        fetch_limit = min(
            max(
                limit * self.settings.generation_candidate_multiplier,
                limit * self.settings.scroll_oversampling_factor,
                limit + 8,
            ),
            500,
        )
        flt = Filter(
            must=[
                FieldCondition(key="object_type", match=MatchValue(value="chunk")),
                FieldCondition(key="source_id", match=MatchValue(value=sid)),
            ],
        )
        scrolled, _ = self._client.scroll(
            collection_name=self.settings.qdrant_collection_name,
            limit=fetch_limit,
            with_payload=True,
            with_vectors=False,
            scroll_filter=flt,
        )
        if not scrolled:
            logger.warning(
                "Qdrant scroll returned no points for collection={} source_id={}",
                self.settings.qdrant_collection_name,
                sid,
            )
            return []
        return scrolled

    @staticmethod
    def _payload(doc: Any) -> dict[str, Any]:
        payload = doc.payload or {}
        if not isinstance(payload, dict):
            return {}
        return payload

    @staticmethod
    def _text(doc: Any) -> str:
        return str(SyntheticGoldenGenerator._payload(doc).get("text") or "").strip()

    def _context_for(self, points: list[Any], index: int) -> tuple[str, str]:
        window = self.settings.context_window_chunks
        if window <= 0:
            return "", ""
        prev_text = self._text(points[index - 1]) if index > 0 else ""
        next_text = self._text(points[index + 1]) if index + 1 < len(points) else ""
        if window == 1:
            return prev_text, next_text

        prev_parts = [prev_text]
        next_parts = [next_text]
        if index > 1:
            prev_parts.insert(0, self._text(points[index - 2]))
        if index + 2 < len(points):
            next_parts.append(self._text(points[index + 2]))
        return "\n\n".join(p for p in prev_parts if p), "\n\n".join(p for p in next_parts if p)

    def _call_llm_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        schema_name: str,
        model_cls: type[BaseModel],
        temperature: float,
    ) -> BaseModel:
        raw = chat_completions_json_schema(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            model=self.settings.llm_model_name,
            user_prompt=prompt,
            json_schema=schema,
            json_schema_name=schema_name,
            temperature=temperature,
            max_tokens=self.settings.max_tokens,
            timeout_sec=self.settings.llm_timeout_sec,
            max_retries=self.settings.llm_max_retries,
            retry_base_delay=self.settings.llm_retry_base_delay,
            retry_max_delay=self.settings.llm_retry_max_delay,
        )
        return model_cls.model_validate_json(raw)

    def _assess_chunk(self, *, chunk_text: str, previous: str, next_text: str) -> ChunkSuitability:
        prompt = get_chunk_suitability_prompt(
            self.book_label,
            chunk_text,
            previous=previous,
            next_text=next_text,
        )
        return self._call_llm_json(
            prompt=prompt,
            schema=self._suitability_schema,
            schema_name="chunk_suitability",
            model_cls=ChunkSuitability,
            temperature=0.0,
        )

    def _judge_qa(
        self,
        *,
        chunk_text: str,
        previous: str,
        next_text: str,
        qa: QAPair,
        suitability: ChunkSuitability,
    ) -> QAQualityVerdict:
        prompt = get_quality_judge_prompt(
            fragment=chunk_text,
            qa=qa.model_dump(),
            suitability=suitability.model_dump(),
            previous=previous,
            next_text=next_text,
        )
        return self._call_llm_json(
            prompt=prompt,
            schema=self._quality_schema,
            schema_name="qa_quality_verdict",
            model_cls=QAQualityVerdict,
            temperature=0.0,
        )

    def _is_suitability_acceptable(self, suitability: ChunkSuitability) -> bool:
        facts_count = len([f for f in suitability.semantic_facts if f.strip()])
        return (
            suitability.is_suitable
            and suitability.quality_score >= self.settings.min_chunk_suitability_score
            and bool(suitability.user_intent.strip())
            and facts_count >= 2
        )

    def _generate_qa(
        self,
        *,
        chunk_text: str,
        difficulty_name: str,
        suitability: ChunkSuitability,
        previous: str,
        next_text: str,
    ) -> QAPair:
        prompt = get_qa_generation_prompt(
            self.book_label,
            chunk_text,
            suitability=suitability.model_dump(),
            difficulty_name=difficulty_name,
            previous=previous,
            next_text=next_text,
        )
        qa = self._call_llm_json(
            prompt=prompt,
            schema=self._qa_schema,
            schema_name="qa_pair",
            model_cls=QAPair,
            temperature=self.settings.temperature,
        )
        if not isinstance(qa, QAPair):
            msg = "LLM returned non-QAPair payload"
            raise TypeError(msg)
        return qa

    def generate_rows(self) -> list[dict[str, Any]]:
        """Возвращает список dict для JSON (без записи на диск)."""
        need = self.settings.questions_count
        rows: list[dict[str, Any]] = []
        points = self._scroll_chunks(limit=need)
        self.stats["scrolled"] = len(points)
        self._total = 0
        order = list(range(len(points)))
        if self.settings.scroll_oversampling_factor > 1:
            self.rng.shuffle(order)
        max_attempts = self.settings.max_generation_attempts or len(order)
        attempts = 0

        for idx in order:
            if len(rows) >= int(need):
                break
            if attempts >= max_attempts:
                break
            attempts += 1
            doc = points[idx]
            payload = self._payload(doc)
            if not payload:
                continue
            text = self._text(doc)
            if not text:
                continue
            raw_cid = payload.get("chunk_id", doc.id)
            chunk_id = str(raw_cid).strip()
            previous, next_text = self._context_for(points, idx)

            try:
                suitability = self._assess_chunk(
                    chunk_text=text,
                    previous=previous,
                    next_text=next_text,
                )
                if not self._is_suitability_acceptable(suitability):
                    self.stats["rejected_by_suitability"] += 1
                    logger.info(
                        "Reject chunk_id={} by suitability score={} reason={}",
                        chunk_id[:8],
                        suitability.quality_score,
                        suitability.reason,
                    )
                    continue
                self.stats["suitable"] += 1
                difficulty_name = self._pick_difficulty()
                logger.info(
                    "Synthetic QA: chunk_id={} difficulty={} ({}/{})",
                    chunk_id[:8],
                    difficulty_name,
                    len(rows) + 1,
                    need,
                )
                qa = self._generate_qa(
                    chunk_text=text,
                    difficulty_name=difficulty_name,
                    suitability=suitability,
                    previous=previous,
                    next_text=next_text,
                )
                self.stats["qa_generated"] += 1
                quality = self._judge_qa(
                    chunk_text=text,
                    previous=previous,
                    next_text=next_text,
                    qa=qa,
                    suitability=suitability,
                )
                if not quality.is_acceptable or quality.score < self.settings.min_qa_quality_score:
                    self.stats["rejected_by_quality"] += 1
                    logger.info(
                        "Reject QA chunk_id={} by quality score={} reason={}",
                        chunk_id[:8],
                        quality.score,
                        quality.reject_reason,
                    )
                    continue
            except Exception:
                self.stats["llm_failures"] += 1
                logger.exception("Skip chunk after QA failure chunk_id={}", chunk_id)
                continue

            row = golden_case_dict_from_qa(
                qa=qa,
                source_id=str(self.settings.source_id),
                chunk_id=chunk_id,
                model_name=self.settings.llm_model_name,
                case_index=len(rows),
                suitability=suitability,
                quality=quality,
            )
            rows.append(row)
            self._total += 1
            self.stats["quality_accepted"] += 1

        if len(rows) < int(need):
            logger.warning(
                "Generated only {} of {} requested rows (chunks/LLM failures)",
                len(rows),
                need,
            )
        return rows

    def generate_and_write(self) -> dict[str, Any]:
        rows = self.generate_rows()
        path = self.settings.output_path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Wrote {} rows to {} stats={}", len(rows), path, self.stats)
        return {"total_generated": len(rows), "output_file": str(path), "stats": dict(self.stats)}
