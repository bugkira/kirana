# src/kirana/tests/processing/test_txt_plain.py

from pathlib import Path

import pytest

from kirana.processing.parsers.txt_plain import (
    extract_txt_metadata,
    read_plaintext_file,
    split_txt_by_star_lines,
)


def test_split_by_star_lines_basic() -> None:
    raw = "A\n* * *\nB\n\n* * *\nC"
    parts = split_txt_by_star_lines(raw)
    assert parts == ["A", "B", "C"]


def test_split_star_with_spaces() -> None:
    raw = "x\n  *  *  *\ny"
    assert split_txt_by_star_lines(raw) == ["x", "y"]


def test_extract_metadata_after_chapter_toc() -> None:
    text = """Annotation

Some blurb.

* * *

Глава 1

Глава 2

* * *

Иван Тестов

Мой замечательный роман

Начало текста.
"""
    m = extract_txt_metadata(text, filename_stem="file")
    assert m.authors == ["Иван Тестов"]
    assert m.title == "Мой замечательный роман"
    assert m.raw.get("detected_chapter_toc") is True


def test_read_plaintext_utf8_bom(tmp_path: Path) -> None:
    f = tmp_path / "t.txt"
    f.write_bytes("\ufeffhello".encode("utf-8-sig"))
    assert read_plaintext_file(f) == "hello"


@pytest.mark.parametrize(
    ("content", "encoding"),
    [
        ("кириллица", "utf-8"),
        ("кириллица", "cp1251"),
    ],
)
def test_read_plaintext_encodings(tmp_path: Path, content: str, encoding: str) -> None:
    f = tmp_path / "enc.txt"
    f.write_bytes(content.encode(encoding))
    assert read_plaintext_file(f) == content
