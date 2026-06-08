"""Оркестрация glossary в пайплайне обработки документа."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]

from kirana.glossary.cold import (
    GlossaryColdConfig,
    candidates_to_raw_list,
    extract_candidates_with_config,
)
from kirana.glossary.entries import glossary_entries_payload
from kirana.glossary.llm_batch import GLOSSARY_LLM_SCHEMA_VERSION, classify_raw_candidates
from kirana.glossary.schemas import GlossaryBuildResult
from kirana.glossary.text_source import fragments_to_plaintext

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel

    from kirana.processing.common.models import TextFragment

logger = logging.getLogger(__name__)


def cold_config_from_settings() -> GlossaryColdConfig:
    from kirana.config.settings import settings

    return GlossaryColdConfig(
        oov_mode=settings.glossary_cold_oov_mode,
        oov_threshold=settings.glossary_cold_oov_threshold,
        min_len=settings.glossary_cold_min_len,
        examples_per_candidate=settings.glossary_cold_examples_per_candidate,
        drop_all_caps=settings.glossary_cold_drop_all_caps,
        yo_to_e=settings.glossary_cold_yo_to_e,
        use_capitalized=settings.glossary_cold_capitalized,
        min_lower_start_ratio=settings.glossary_cold_min_lower_start_ratio,
        merge_oov_mode=settings.glossary_cold_merge_oov_mode,
        stem_min_len=settings.glossary_cold_stem_min_len,
        merge_oov_jw_distance_threshold=settings.glossary_cold_merge_oov_jw_distance_threshold,
        merge_oov_jw_prefix_len=settings.glossary_cold_merge_oov_jw_prefix_len,
        merge_oov_lexeme_max_parses=settings.glossary_cold_merge_oov_lexeme_max_parses,
        filter_oov_near_known=settings.glossary_cold_filter_oov_near_known,
        oov_near_known_max_edits=settings.glossary_cold_oov_near_known_max_edits,
        oov_near_known_check_all_surfaces=settings.glossary_cold_oov_near_known_check_all_surfaces,
        filter_oov_hyphen_known_parts=settings.glossary_cold_filter_oov_hyphen_known_parts,
        filter_oov_pol_prefix_known_base=settings.glossary_cold_filter_oov_pol_prefix_known_base,
        enable_hunspell_ru=settings.glossary_cold_enable_hunspell_ru,
        hunspell_aff_path=settings.glossary_cold_hunspell_aff_path,
        hunspell_dic_path=settings.glossary_cold_hunspell_dic_path,
        enable_aot_morph_dict=settings.glossary_cold_enable_aot_morph_dict,
        aot_word_data_path=settings.glossary_cold_aot_word_data_path,
        filter_oov_likely_typo=settings.glossary_cold_filter_oov_likely_typo,
        oov_likely_typo_max_edits=settings.glossary_cold_oov_likely_typo_max_edits,
        oov_likely_typo_max_suggestions=settings.glossary_cold_oov_likely_typo_max_suggestions,
        min_occurrences=settings.glossary_cold_min_occurrences,
        min_occurrences_scope=settings.glossary_cold_min_occurrences_scope,
    )


def _run_cold_sync(
    plain_text: str,
    cold_config: GlossaryColdConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    morph = MorphAnalyzer()
    candidates, metrics = extract_candidates_with_config(plain_text, morph, cold_config)
    raw = candidates_to_raw_list(candidates, morph)
    metrics_out = dict(metrics)
    return metrics_out, raw


async def build_glossary_for_fragments(
    *,
    fragments: list[TextFragment],
    llm: BaseLanguageModel[Any] | None,
    cold_config: GlossaryColdConfig | None = None,
    llm_enabled: bool = False,
    batch_size: int = 20,
    max_examples: int = 5,
    max_retries: int = 3,
    only_oov: bool = True,
) -> GlossaryBuildResult:
    """Cold в thread pool; при ``llm_enabled`` и непустом ``llm`` — батчи LLM."""
    cfg = cold_config or cold_config_from_settings()
    plain = fragments_to_plaintext(fragments)
    if not plain.strip():
        return GlossaryBuildResult(
            cold_metrics={},
            raw_candidates=[],
            error="empty_text",
        )

    try:
        cold_metrics, raw = await asyncio.to_thread(_run_cold_sync, plain, cfg)
    except Exception:
        logger.exception("Glossary cold extraction failed")
        return GlossaryBuildResult(
            cold_metrics={},
            raw_candidates=[],
            error="cold_failed",
        )

    classified: list[dict[str, Any]] | None = None
    llm_model_id: str | None = None
    llm_schema: str | None = None

    if llm_enabled and llm is not None and raw:

        def _resolve_model_id() -> str:
            mid = getattr(llm, "model_name", None)
            if isinstance(mid, str) and mid:
                return mid
            return os.environ.get("LLM_MODEL_NAME") or os.environ.get("OPENAI_MODEL") or "unknown"

        try:
            morph = MorphAnalyzer()
            classified = await classify_raw_candidates(
                raw=raw,
                morph=morph,
                llm=llm,
                batch_size=batch_size,
                only_oov=only_oov,
                max_examples=max_examples,
                limit=None,
                max_retries=max_retries,
            )
            llm_model_id = _resolve_model_id()
            llm_schema = GLOSSARY_LLM_SCHEMA_VERSION
        except Exception:
            logger.exception("Glossary LLM classification failed")
            if _fail_fast():
                raise
            return GlossaryBuildResult(
                cold_metrics=cold_metrics,
                raw_candidates=raw,
                classified_items=None,
                llm_model_id=None,
                llm_schema=None,
                error="llm_failed",
            )

    return GlossaryBuildResult(
        cold_metrics=cold_metrics,
        raw_candidates=raw,
        classified_items=classified,
        llm_model_id=llm_model_id,
        llm_schema=llm_schema,
        error=None,
    )


def _fail_fast() -> bool:
    from kirana.config.settings import settings

    return bool(settings.glossary_pipeline_fail_fast)


def persist_params_dict(
    *,
    cold_config: GlossaryColdConfig,
    llm_enabled: bool,
    batch_size: int,
    max_examples: int,
    only_oov: bool,
) -> dict[str, Any]:
    from dataclasses import asdict

    return {
        "cold": asdict(cold_config),
        "llm_enabled": llm_enabled,
        "batch_size": batch_size,
        "max_examples": max_examples,
        "only_oov": only_oov,
    }


def persist_params_from_app_settings() -> dict[str, Any]:
    from kirana.config.settings import settings

    return persist_params_dict(
        cold_config=cold_config_from_settings(),
        llm_enabled=settings.glossary_pipeline_llm_enabled,
        batch_size=settings.glossary_llm_batch_size,
        max_examples=settings.glossary_llm_max_examples,
        only_oov=settings.glossary_llm_only_oov,
    )


def glossary_run_status(result: GlossaryBuildResult) -> tuple[str, str | None]:
    """(status, error) для ``DocumentGlossaryRun``."""
    if result.error in ("cold_failed", "empty_text"):
        return "failed", result.error
    if result.error == "llm_failed":
        return "cold_done", result.error
    if result.classified_items is not None:
        return "done", None
    return "cold_done", None


def entries_for_persistence(result: GlossaryBuildResult) -> list[dict[str, Any]]:
    return glossary_entries_payload(result.raw_candidates, result.classified_items)
