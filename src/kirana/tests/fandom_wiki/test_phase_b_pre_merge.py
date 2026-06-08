# src/kirana/tests/fandom_wiki/test_phase_b_pre_merge.py

from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.phase_b_pre_merge import (
    apply_phase_b_pre_merge,
    apply_phase_b_pre_merge_exact,
    apply_phase_b_pre_merge_fuzzy,
)


def _item(chunk_id: str, ri: int, facts: list[dict]) -> dict:
    return {"chunk_id": chunk_id, "reading_index": ri, "facts": facts}


def test_exact_dedupes_same_statement_and_quote_across_chunks() -> None:
    cid1, cid2 = str(uuid4()), str(uuid4())
    q = "Он ушёл."
    s = "Персонаж ушёл."
    items = [
        _item(cid1, 0, [{"statement": s, "evidence_quote": q}]),
        _item(cid2, 1, [{"statement": s, "evidence_quote": q}]),
    ]
    out = apply_phase_b_pre_merge_exact(items)
    assert len(out[0]["facts"]) == 1
    assert len(out[1]["facts"]) == 0


def test_exact_keeps_same_statement_different_quote() -> None:
    cid1, cid2 = str(uuid4()), str(uuid4())
    s = "Иван дома."
    items = [
        _item(cid1, 0, [{"statement": s, "evidence_quote": "Иван"}]),
        _item(cid2, 1, [{"statement": s, "evidence_quote": "дома"}]),
    ]
    out = apply_phase_b_pre_merge_exact(items)
    assert len(out[0]["facts"]) == 1
    assert len(out[1]["facts"]) == 1


def test_exact_normalizes_whitespace_for_key() -> None:
    cid = str(uuid4())
    items = [
        _item(
            cid,
            0,
            [
                {"statement": "A  b", "evidence_quote": "x"},
                {"statement": "A b", "evidence_quote": "x"},
            ],
        ),
    ]
    out = apply_phase_b_pre_merge_exact(items)
    assert len(out[0]["facts"]) == 1


def test_fuzzy_drops_near_duplicate_consecutive() -> None:
    cid1, cid2 = str(uuid4()), str(uuid4())
    items = [
        _item(
            cid1,
            1,
            [{"statement": "Персонаж стоял у двери.", "evidence_quote": "двери"}],
        ),
        _item(
            cid2,
            2,
            [{"statement": "Персонаж стоял у двери", "evidence_quote": "стоял"}],
        ),
    ]
    out = apply_phase_b_pre_merge_fuzzy(items, threshold=95)
    flat = [f for it in out for f in it["facts"]]
    assert len(flat) == 1


def test_apply_chain_exact_then_fuzzy() -> None:
    cid = str(uuid4())
    items = [
        _item(
            cid,
            0,
            [
                {"statement": "A", "evidence_quote": "q"},
                {"statement": "A", "evidence_quote": "q"},
            ],
        ),
    ]
    out = apply_phase_b_pre_merge(
        items,
        exact=True,
        fuzzy=True,
        fuzzy_threshold=95,
    )
    assert len(out[0]["facts"]) == 1
