#!/usr/bin/env python3
"""Smoke test: LightRAG ENTITY_TYPES=Person+Location on a tiny fiction snippet.

Uses an isolated Docker container + empty volume (does not touch kirana-lightrag storage).

Example:
  cd linter_polygon
  set -a && source .env && set +a
  python3 scripts/smoke_lightrag_entity_types.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TEST_TEXT = """\
Дворецкий указал на дверь в кабинет графа. Алистер вошёл в кабинет и увидел за столом графа Дрейка.
Ключ лежал на столе, но Алистер его не взял. За окном кабинета виднелся сад замка Василевский.
"""

FORBIDDEN_LABELS = ("дверь", "ключ", "стол")
EXPECTED_LABELS = ("алистер", "дрейк", "дворецкий", "кабинет")


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base: str, timeout_sec: float = 120.0) -> dict:
    deadline = time.time() + timeout_sec
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            info = _http_json("GET", f"{base}/health", timeout=5.0)
            if info.get("status") in {"healthy", "ok"}:
                return info
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(2)
    raise RuntimeError(f"LightRAG not healthy at {base}: {last_err}")


def _wait_pipeline(base: str, track_id: str, timeout_sec: float = 300.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        status = _http_json("GET", f"{base}/documents/track_status/{track_id}", timeout=30.0)
        docs = status.get("documents") or []
        if docs and all(d.get("status") == "processed" for d in docs):
            return status
        if docs and any(d.get("status") == "failed" for d in docs):
            raise RuntimeError(f"Pipeline failed: {json.dumps(status, ensure_ascii=False)}")
        time.sleep(3)
    raise RuntimeError(f"Pipeline timeout for track_id={track_id}")


def _entity_types_from_graphml(graphml: str) -> dict[str, str]:
    import re

    types: dict[str, str] = {}
    for block in re.finditer(r"<node id=\"([^\"]+)\">(.*?)</node>", graphml, re.DOTALL):
        label = block.group(1)
        m = re.search(r'<data key="d1">([^<]+)</data>', block.group(2))
        if m:
            types[label] = m.group(1).lower()
    return types


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    env_file = repo / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())

    required = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "LLM_MODEL_NAME")
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        print(f"Missing env: {', '.join(missing)}", file=sys.stderr)
        return 2

    container = "lightrag-smoke-entity-types"
    volume = "lightrag_smoke_entity_types"
    host_port = os.environ.get("LIGHTRAG_SMOKE_PORT", "18081")
    base = f"http://127.0.0.1:{host_port}"
    entity_types = os.environ.get("LIGHTRAG_ENTITY_TYPES", '["Person","Location"]')

    subprocess.run(["docker", "rm", "-f", container], check=False, capture_output=True)

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container,
        "-p",
        f"{host_port}:9621",
        "-e",
        f"ENTITY_TYPES={entity_types}",
        "-e",
        "LLM_BINDING=openai",
        "-e",
        f"LLM_BINDING_HOST={os.environ['OPENAI_BASE_URL']}",
        "-e",
        f"LLM_BINDING_API_KEY={os.environ['OPENAI_API_KEY']}",
        "-e",
        f"LLM_MODEL={os.environ['LLM_MODEL_NAME']}",
        "-e",
        "EMBEDDING_BINDING=openai",
        "-e",
        f"EMBEDDING_BINDING_HOST={os.environ['OPENAI_BASE_URL']}",
        "-e",
        f"EMBEDDING_BINDING_API_KEY={os.environ['OPENAI_API_KEY']}",
        "-e",
        f"EMBEDDING_MODEL={os.environ.get('LIGHTRAG_EMBEDDING_MODEL', 'Qwen/Qwen3-Embedding-4B')}",
        "-e",
        f"EMBEDDING_DIM={os.environ.get('LIGHTRAG_EMBEDDING_DIM', '1024')}",
        "-e",
        f"SUMMARY_LANGUAGE={os.environ.get('LIGHTRAG_SUMMARY_LANGUAGE', 'Russian')}",
        "-e",
        f"OPENAI_LLM_EXTRA_BODY={os.environ.get('LIGHTRAG_OPENAI_EXTRA_BODY', '')}",
        "-v",
        f"{volume}:/app/data/rag_storage",
        "ghcr.io/hkuds/lightrag:latest",
    ]
    print("Starting isolated smoke container…")
    subprocess.run(run_cmd, check=True)

    try:
        health = _wait_health(base)
        print(f"Health OK: core_version={health.get('core_version')} api_version={health.get('api_version')}")

        inserted = _http_json(
            "POST",
            f"{base}/documents/text",
            {
                "text": TEST_TEXT,
                "file_source": "smoke_test_person_location.txt",
            },
        )
        track_id = inserted["track_id"]
        print(f"Inserted text, track_id={track_id}")
        _wait_pipeline(base, track_id)

        labels_resp = _http_json("GET", f"{base}/graph/label/list")
        labels = labels_resp if isinstance(labels_resp, list) else labels_resp.get("labels", [])
        labels_lower = [str(x).casefold() for x in labels]
        print(f"Graph labels ({len(labels)}): {labels}")

        bad = [lb for lb in labels if any(tok in lb.casefold() for tok in FORBIDDEN_LABELS)]
        missing_expected = [lb for lb in EXPECTED_LABELS if not any(lb in x for x in labels_lower)]

        cp = subprocess.run(
            [
                "docker",
                "cp",
                f"{container}:/app/data/rag_storage/graph_chunk_entity_relation.graphml",
                "/tmp/lightrag_smoke.graphml",
            ],
            capture_output=True,
            text=True,
        )
        type_hist: dict[str, int] = {}
        if cp.returncode == 0:
            graphml = Path("/tmp/lightrag_smoke.graphml").read_text(encoding="utf-8", errors="replace")
            et = _entity_types_from_graphml(graphml)
            for t in et.values():
                type_hist[t] = type_hist.get(t, 0) + 1
            print(f"Entity types in GraphML: {type_hist}")

        ok = not bad and not missing_expected
        if bad:
            print(f"FAIL: forbidden artifact-like labels: {bad}", file=sys.stderr)
        if missing_expected:
            print(f"FAIL: missing expected labels (substring): {missing_expected}", file=sys.stderr)
        if type_hist and any(t not in {"person", "location", "other", "unknown"} for t in type_hist):
            extra = {k: v for k, v in type_hist.items() if k not in {"person", "location", "other", "unknown"}}
            print(f"WARN: non person/location types present: {extra}", file=sys.stderr)
            ok = ok and not extra

        query = _http_json(
            "POST",
            f"{base}/query",
            {"query": "Кто находится в кабинете графа?", "mode": "hybrid"},
            timeout=120.0,
        )
        answer = (query.get("response") or query.get("answer") or "")[:300]
        print(f"Query answer preview: {answer}")

        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        subprocess.run(["docker", "rm", "-f", container], check=False, capture_output=True)
        # keep volume for inspection; comment out next line to auto-clean
        # subprocess.run(["docker", "volume", "rm", volume], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
