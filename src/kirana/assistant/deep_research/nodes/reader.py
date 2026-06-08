from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from kirana.assistant.deep_research.audit import (
    DeepResearchAuditConfig,
    audit_write_event,
    audit_write_json_artifact,
    audit_write_text_artifact,
    extract_reasoning_payload,
)
from kirana.assistant.deep_research.schemas import EvidenceItem
from kirana.config.settings import settings
from kirana.llm.openai_reasoning_client import chat_completions_with_reasoning
from kirana.rag.deep_research_source_scope import DEEP_RESEARCH_SOURCE_SCOPE

if TYPE_CHECKING:
    from langchain_core.documents import Document

    from kirana.assistant.deep_research.schemas import ResearchState, Task

logger = logging.getLogger(__name__)


class ReaderResponse(BaseModel):
    evidence_items: list[EvidenceItem]


def _parse_chunk_index(v: Any) -> int | None:
    if v is None:
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        # Common LLM outputs: "chunk_4", "Chunk 4", "4"
        for prefix in ("chunk_", "Chunk ", "chunk ", "CHUNK "):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
                break
        if s.isdigit():
            i = int(s)
            return i if i > 0 else None
    return None


def _coerce_reader_payload(*, raw: Any, task_id: str, chunk_id_by_index: dict[int, str]) -> dict[str, Any]:
    """Best-effort coercion for flaky LLM JSON outputs.

    DeepResearch should keep moving even if the model omits a few fields.
    """
    if isinstance(raw, list):
        raw = {"evidence_items": raw}
    data = raw if isinstance(raw, dict) else {}
    items = data.get("evidence_items")
    if not isinstance(items, list):
        items = []

    coerced_items: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        claim = (it.get("claim") or "").strip()
        if not claim:
            continue
        supports_in = it.get("supports")
        supports_list = supports_in if isinstance(supports_in, list) else []
        supports_out: list[dict[str, Any]] = []
        for s in supports_list:
            if not isinstance(s, dict):
                continue
            # Prefer chunk_index (1..N) and map it to real UUID.
            chunk_id = s.get("chunk_id")
            chunk_index = _parse_chunk_index(s.get("chunk_index"))
            if chunk_index is None and chunk_id is not None:
                chunk_index = _parse_chunk_index(chunk_id)
            if chunk_id is None and chunk_index is not None:
                chunk_id = chunk_id_by_index.get(chunk_index)
            if not chunk_id:
                continue
            supports_out.append(
                {
                    "chunk_id": chunk_id,
                    "exact_quote": s.get("exact_quote"),
                    "relevance_note": (s.get("relevance_note") or "Подтверждает утверждение.").strip()
                    or "Подтверждает утверждение.",
                },
            )
        if not supports_out:
            continue

        coerced_items.append(
            {
                "task_id": str(it.get("task_id") or task_id),
                "claim_id": str(it.get("claim_id") or f"{task_id}:{idx}"),
                "claim": claim,
                "confidence": float(it.get("confidence") or 0.5),
                "supports": supports_out,
                "aspect_ids": [str(x) for x in (it.get("aspect_ids") or []) if str(x).strip()],
                "source_role": str(it.get("source_role") or "semantic_followup"),
            },
        )

    return {"evidence_items": coerced_items}


_READER_SYSTEM = (
    "Ты — извлекатель доказательств из художественного текста. "
    "Тебе дают задачу и несколько фрагментов (чанков) УЖЕ из проиндексированной книги; других источников нет. "
    "Верни список атомарных утверждений (claims) и ссылок на chunk_id. "
    "Не выдумывай факты вне фрагментов; не дополняй ответ знаниями из интернета, кодексов или справочников.\n\n"
    f"{DEEP_RESEARCH_SOURCE_SCOPE}"
)


def _render_chunks(chunks: list[Document]) -> str:
    lines: list[str] = []
    for i, d in enumerate(chunks, start=1):
        meta = getattr(d, "metadata", {}) or {}
        cid = meta.get("chunk_id") or ""
        lines.append(f"Chunk {i} (chunk_id={cid}):\n{d.page_content}")
    return "\n\n".join(lines)


def _reader_prompt(*, task: Task, chunks_text: str) -> str:
    return (
        "Задача:\n"
        f"- task_id: {task.task_id}\n"
        f"- goal: {task.goal}\n"
        f"- aspect_ids: {json.dumps(task.aspect_ids, ensure_ascii=False)}\n"
        f"- expected_evidence_type: {task.expected_evidence_type}\n\n"
        "Фрагменты текста романа (единственный доступный источник; каждый помечен номером Chunk N и chunk_id):\n"
        f"{chunks_text}\n\n"
        "Требования к ответу:\n"
        '- Верни JSON строго по схеме ReaderResponse: {"evidence_items": [...]} без markdown\n'
        "- claim должен быть атомарным и проверяемым по фрагментам\n"
        "- evidence_items[].aspect_ids обязателен: используй aspect_ids из задачи для каждого claim, "
        "если claim действительно относится к этому аспекту\n"
        "- evidence_items[].source_role: semantic_followup для обычного retrieval; pattern_cluster, если задача явно читает cluster window\n"
        "- supports[].chunk_index обязателен (это номер Chunk N из списка выше; целое число 1..N)\n"
        "- Если expected_evidence_type=quote_required: supports[].exact_quote обязателен и должен быть подстрокой соответствующего чанка\n"
        "- relevance_note: 1 короткое предложение\n"
    )


async def read_evidence_for_task(
    *,
    state: ResearchState,
    task: Task,
    chunks: list[Document],
    llm: Any,
    max_retries: int = 2,
    audit_cfg: DeepResearchAuditConfig | None = None,
    run_id: str | None = None,
) -> list[EvidenceItem]:
    if not chunks:
        return []

    prompt = _reader_prompt(task=task, chunks_text=_render_chunks(chunks))
    chunk_id_by_index: dict[int, str] = {}
    for i, d in enumerate(chunks, start=1):
        meta = getattr(d, "metadata", {}) or {}
        cid = meta.get("chunk_id")
        if cid is not None and str(cid).strip():
            chunk_id_by_index[i] = str(cid).strip()

    # В этом проекте OpenAI-совместимый шлюз иногда возвращает structured output в формате,
    # который LangChain не умеет разобрать (нет `parsed`). Поэтому не используем
    # with_structured_output() и парсим JSON самостоятельно + best-effort coercion.

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            started = time.monotonic()
            prompt_art = None
            if audit_cfg is not None and run_id is not None:
                prompt_art = audit_write_text_artifact(
                    cfg=audit_cfg,
                    run_id=run_id,
                    name=f"reader.prompt.iter{state.iteration}.task{task.task_id}.attempt{attempt+1}",
                    text=prompt,
                )
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="reader_llm_attempt_begin",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task.task_id,
                        "attempt": attempt + 1,
                        "n_chunks": len(chunks),
                        "prompt_artifact": prompt_art,
                        "prompt_len": len(prompt),
                    },
                )
            try:
                enable_thinking = getattr(settings, "deep_research_reader_enable_thinking", None)
                if enable_thinking is None:
                    enable_thinking = bool(getattr(settings, "llm_enable_thinking", False))
                extra_body = (
                    {"enable_thinking": True, "chat_template_kwargs": {"enable_thinking": True}}
                    if bool(enable_thinking)
                    else None
                )
                model_override = getattr(llm, "model_name", None) or getattr(llm, "model", None) or None
                r = await chat_completions_with_reasoning(
                    messages=[
                        {"role": "system", "content": _READER_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    model=model_override,
                    temperature=0,
                    timeout_s=float(getattr(state.options, "reader_timeout_sec_per_task", 60) or 60),
                    extra_body=extra_body,
                )
                text = r.content or ""
                reasoning_payload = {"reasoning": r.reasoning, "usage": r.usage, "message_keys": sorted(r.message_dict.keys())}
            except Exception:  # noqa: BLE001
                out = await llm.ainvoke(
                    [
                        SystemMessage(content=_READER_SYSTEM),
                        HumanMessage(content=prompt),
                    ],
                )
                text = getattr(out, "content", None) or str(out)
                reasoning_payload = extract_reasoning_payload(out)
            reasoning_art = None
            reasoning_text_art = None
            if audit_cfg is not None and run_id is not None and reasoning_payload:
                # Save full reasoning text separately to avoid truncation.
                reasoning_text = (
                    reasoning_payload.get("reasoning")
                    or reasoning_payload.get("reasoning_content")
                    or reasoning_payload.get("thinking")
                    or reasoning_payload.get("thinking_content")
                )
                reasoning_text_art = (
                    audit_write_text_artifact(
                        cfg=audit_cfg,
                        run_id=run_id,
                        name=f"reader.reasoning_text.iter{state.iteration}.task{task.task_id}.attempt{attempt+1}",
                        text=str(reasoning_text),
                    )
                    if isinstance(reasoning_text, str) and reasoning_text.strip()
                    else None
                )
                reasoning_art = audit_write_json_artifact(
                    cfg=audit_cfg,
                    run_id=run_id,
                    name=f"reader.reasoning.iter{state.iteration}.task{task.task_id}.attempt{attempt+1}",
                    obj=reasoning_payload,
                )
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="reader_llm_attempt_end",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task.task_id,
                        "attempt": attempt + 1,
                        "text_len": len(text),
                        "text_preview": text[:4000],
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                        "reasoning_artifact": reasoning_art,
                        "reasoning_text_artifact": reasoning_text_art,
                    },
                )
            data = json.loads(text)
            resp = ReaderResponse.model_validate(
                _coerce_reader_payload(raw=data, task_id=task.task_id, chunk_id_by_index=chunk_id_by_index),
            )
            return [
                item if item.aspect_ids else item.model_copy(update={"aspect_ids": list(task.aspect_ids)})
                for item in resp.evidence_items
            ]
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError, RuntimeError, OSError) as e:
            last_err = e
            if audit_cfg is not None and run_id is not None:
                audit_write_event(
                    cfg=audit_cfg,
                    run_id=run_id,
                    event="reader_llm_attempt_error",
                    payload={
                        "iteration": state.iteration,
                        "task_id": task.task_id,
                        "attempt": attempt + 1,
                        "error": str(e),
                    },
                )
            logger.warning("Reader attempt %s failed: %s", attempt + 1, e)
            continue
    if last_err is not None:
        raise last_err
    return []
