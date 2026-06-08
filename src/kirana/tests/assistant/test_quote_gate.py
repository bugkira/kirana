from uuid import uuid4

from kirana.assistant.deep_research.nodes.quote_gate import apply_quote_gate, quote_matches_chunk
from kirana.assistant.deep_research.schemas import EvidenceItem, SupportItem, Task


def test_quote_matches_chunk_case_and_whitespace() -> None:
    chunk = "  The   Quick Brown fox\nruns.  "
    assert quote_matches_chunk(exact_quote="quick brown fox", chunk_text=chunk)


def test_quote_gate_fuzzy_keeps_quote_with_minor_punctuation_diff() -> None:
    """Как RAG postprocess: подстрока не нужна — достаточно partial_ratio / ratio."""
    cid = uuid4()
    task = Task(
        task_id="t1",
        kind="fact_search",
        goal="g",
        search_queries=["q"],
        expected_evidence_type="quote_required",
        done_when="d",
    )
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c",
        claim="claim",
        confidence=0.9,
        supports=[
            SupportItem(
                chunk_id=cid,
                exact_quote="The Quick Brown fox runs",
                relevance_note="n",
            ),
        ],
    )
    chunk_text = "Prefix The Quick Brown fox runs. Suffix"
    out = apply_quote_gate(
        evidence_items=[ev],
        task_by_id={"t1": task},
        chunk_texts={cid: chunk_text},
        similarity_threshold=0.95,
    )
    assert len(out) == 1


def test_quote_gate_keeps_valid_quote_required() -> None:
    cid = uuid4()
    task = Task(
        task_id="t1",
        kind="fact_search",
        goal="g",
        search_queries=["q"],
        expected_evidence_type="quote_required",
        done_when="d",
    )
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c",
        claim="claim",
        confidence=0.9,
        supports=[
            SupportItem(chunk_id=cid, exact_quote="Hello  world", relevance_note="n"),
        ],
    )
    text = "Prefix Hello world suffix"
    out = apply_quote_gate(
        evidence_items=[ev],
        task_by_id={"t1": task},
        chunk_texts={cid: text},
    )
    assert len(out) == 1
    assert out[0].supports[0].exact_quote == "Hello  world"


def test_quote_gate_drops_bad_quote_required() -> None:
    cid = uuid4()
    task = Task(
        task_id="t1",
        kind="fact_search",
        goal="g",
        search_queries=["q"],
        expected_evidence_type="quote_required",
        done_when="d",
    )
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c",
        claim="claim",
        confidence=0.9,
        supports=[
            SupportItem(chunk_id=cid, exact_quote="not in chunk", relevance_note="n"),
        ],
    )
    out = apply_quote_gate(
        evidence_items=[ev],
        task_by_id={"t1": task},
        chunk_texts={cid: "totally different"},
    )
    assert out == []


def test_quote_gate_summary_ok_without_quote_kept() -> None:
    cid = uuid4()
    task = Task(
        task_id="t1",
        kind="fact_search",
        goal="g",
        search_queries=["q"],
        expected_evidence_type="summary_ok",
        done_when="d",
    )
    ev = EvidenceItem(
        task_id="t1",
        claim_id="c",
        claim="claim",
        confidence=0.9,
        supports=[SupportItem(chunk_id=cid, exact_quote=None, relevance_note="n")],
    )
    out = apply_quote_gate(
        evidence_items=[ev],
        task_by_id={"t1": task},
        chunk_texts={cid: "any"},
    )
    assert len(out) == 1
