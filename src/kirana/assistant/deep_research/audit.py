from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DeepResearchAuditConfig:
    enabled: bool
    directory: str


def _safe_makedirs(path: str) -> None:
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
    except OSError:
        # best-effort audit logging
        return


def _now_iso() -> str:
    # stable enough, no extra deps
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def _compact(obj: Any, *, max_items: int = 50, max_str: int = 5000) -> Any:
    """Make JSON smaller and safe to store in logs."""
    if obj is None or isinstance(obj, int | float | bool):
        out: Any = obj
    elif isinstance(obj, str):
        out = obj if len(obj) <= max_str else (obj[: max_str - 3] + "...")
    elif isinstance(obj, list):
        head = obj[:max_items]
        out = [_compact(x, max_items=max_items, max_str=max_str) for x in head] + (
            [{"_truncated": len(obj) - len(head)}] if len(obj) > len(head) else []
        )
    elif isinstance(obj, dict):
        d: dict[str, Any] = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items:
                d["_truncated_keys"] = len(obj) - max_items
                break
            d[str(k)] = _compact(v, max_items=max_items, max_str=max_str)
        out = d
    else:
        # fallback: stringify unknown types
        out = _compact(str(obj), max_items=max_items, max_str=max_str)
    return out


def audit_write_event(
    *,
    cfg: DeepResearchAuditConfig,
    run_id: str,
    event: str,
    payload: dict[str, Any] | None = None,
) -> None:
    """Append a single JSONL event for a deep research run.

    Must never raise: audit is best-effort.
    """
    if not cfg.enabled:
        return
    _safe_makedirs(cfg.directory)
    path = Path(cfg.directory) / f"deep_research_{run_id}.jsonl"
    record = {
        "ts": _now_iso(),
        "run_id": run_id,
        "event": event,
        "payload": _compact(payload or {}),
    }
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        return


def audit_write_snapshot(
    *,
    cfg: DeepResearchAuditConfig,
    run_id: str,
    snapshot: dict[str, Any],
    suffix: str,
) -> None:
    """Write a compact JSON snapshot (overwrite) for latest state."""
    if not cfg.enabled:
        return
    _safe_makedirs(cfg.directory)
    path = Path(cfg.directory) / f"deep_research_{run_id}.{suffix}.json"
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(_compact(snapshot), f, ensure_ascii=False, indent=2)
    except OSError:
        return


def _sha256_hex(text: str) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8", errors="replace"))
    return h.hexdigest()


def audit_write_text_artifact(
    *,
    cfg: DeepResearchAuditConfig,
    run_id: str,
    name: str,
    text: str,
    extension: str = "txt",
) -> dict[str, Any] | None:
    """Write a raw text artifact (no truncation/compaction).

    ``extension`` defaults to ``txt``; use ``dot`` for Graphviz, ``md`` for notes, etc.

    Returns small metadata dict to store in JSONL, or None on best-effort failure.
    """
    if not cfg.enabled:
        return None
    _safe_makedirs(cfg.directory)
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in name).strip("_") or "artifact"
    ext = extension.lstrip(".").strip() or "txt"
    path = Path(cfg.directory) / f"deep_research_{run_id}.{safe}.{ext}"
    try:
        with path.open("w", encoding="utf-8") as f:
            f.write(text)
    except OSError:
        return None
    return {"artifact": str(path.name), "bytes": len(text.encode("utf-8", errors="replace")), "sha256": _sha256_hex(text)}


def audit_write_json_artifact(
    *,
    cfg: DeepResearchAuditConfig,
    run_id: str,
    name: str,
    obj: Any,
) -> dict[str, Any] | None:
    """Write a raw JSON artifact (no compaction)."""
    if not cfg.enabled:
        return None
    _safe_makedirs(cfg.directory)
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in name).strip("_") or "artifact"
    path = Path(cfg.directory) / f"deep_research_{run_id}.{safe}.json"
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    except OSError:
        return None
    try:
        raw = json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        raw = ""
    return {"artifact": str(path.name), "bytes": len(raw.encode("utf-8", errors="replace")), "sha256": _sha256_hex(raw) if raw else None}


def extract_reasoning_payload(out: Any) -> dict[str, Any]:
    """Best-effort extraction of reasoning/thinking fields from LLM outputs.

    Different gateways/models place this in different locations. We avoid tight coupling
    and just expose what we can see in metadata.
    """
    payload: dict[str, Any] = {}

    # LangChain AIMessage-like
    for attr in ("reasoning_content", "reasoning", "thinking_content", "thinking"):
        v = getattr(out, attr, None)
        if isinstance(v, str) and v.strip():
            payload[attr] = v

    additional = getattr(out, "additional_kwargs", None)
    if isinstance(additional, dict):
        for k in ("reasoning_content", "reasoning", "thinking_content", "thinking"):
            v = additional.get(k)
            if isinstance(v, str) and v.strip():
                payload[f"additional_kwargs.{k}"] = v
        for k in ("reasoning", "thinking", "analysis"):
            v = additional.get(k)
            if v:
                payload[f"additional_kwargs.{k}"] = v
        # Some providers store tool calls or raw response here
        for k in ("tool_calls", "raw", "response"):
            v = additional.get(k)
            if v:
                payload[f"additional_kwargs.{k}"] = v

    meta = getattr(out, "response_metadata", None)
    if isinstance(meta, dict):
        # Some integrations may stash it here too
        for k in ("reasoning_content", "reasoning", "thinking_content", "thinking"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                payload[f"response_metadata.{k}"] = v
        for k in ("reasoning", "thinking", "analysis", "model", "finish_reason"):
            v = meta.get(k)
            if v:
                payload[f"response_metadata.{k}"] = v
        # Dump keys to help discover where the gateway puts it
        payload["response_metadata_keys"] = sorted(str(x) for x in meta)[:200]

    usage = getattr(out, "usage_metadata", None)
    if isinstance(usage, dict):
        payload["usage_metadata"] = usage

    return payload

