"""Тесты склейки чанков для glossary."""

from __future__ import annotations

from uuid import uuid4

from kirana.glossary.text_source import fragments_to_plaintext
from kirana.processing.common.models import TextFragment


def test_fragments_to_plaintext_sorts_by_unit_and_sequence() -> None:
    u1 = uuid4()
    doc = uuid4()
    a = TextFragment(
        parent_unit_db_id=u1,
        processed_doc_id=doc,
        text="второй",
        sequence_order_in_unit=2,
    )
    b = TextFragment(
        parent_unit_db_id=u1,
        processed_doc_id=doc,
        text="первый",
        sequence_order_in_unit=1,
    )
    out = fragments_to_plaintext([a, b], separator="|")
    assert out == "первый|второй"


def test_fragments_to_plaintext_skips_blank() -> None:
    doc = uuid4()
    fr = TextFragment(
        parent_unit_db_id=None,
        processed_doc_id=doc,
        text="   ",
        sequence_order_in_unit=0,
    )
    assert fragments_to_plaintext([fr]) == ""
