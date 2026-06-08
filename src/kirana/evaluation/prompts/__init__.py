"""Промпты для evaluation."""

from kirana.evaluation.prompts.synthetic_qa import (
    get_chunk_suitability_prompt,
    get_qa_generation_prompt,
    get_quality_judge_prompt,
)

__all__ = [
    "get_chunk_suitability_prompt",
    "get_qa_generation_prompt",
    "get_quality_judge_prompt",
]
