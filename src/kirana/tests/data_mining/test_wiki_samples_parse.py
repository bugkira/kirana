"""Tests for architecture wiki_samples HTML parser (imported by file path)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PARSER_PATH = _REPO_ROOT / "architecture/data_processing/IN_PROGRESS_fandom_wiki/wiki_samples/parse_wiki_samples.py"


def _load_parser():
    if not _PARSER_PATH.is_file():
        pytest.skip(f"Parser not found: {_PARSER_PATH}")
    spec = importlib.util.spec_from_file_location("parse_wiki_samples", _PARSER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["parse_wiki_samples"] = mod
    spec.loader.exec_module(mod)
    return mod


MINIMAL_HTML = b"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Test Page</title></head><body>
<div class="mw-parser-output">
<aside class="portable-infobox pi-background">
<section class="pi-item pi-group pi-border-color">
<h2 class="pi-item pi-header pi-secondary-font">Group One</h2>
<div class="pi-item pi-data" data-source="field_a">
<h3 class="pi-data-label">Label A</h3>
<div class="pi-data-value pi-font">Value A</div>
</div>
</section>
</aside>
<p>Lead <a href="/wiki/X" title="X">linked</a> text.</p>
<section class="trfc161"><b>Quick noise must vanish</b></section>
<h2><span class="mw-headline" id="Sec">Section</span></h2>
<p>After <a href="/y">heading</a><sup class="reference"><a href="#n">[1]</a></sup> preserved tail.</p>
</div>
</body></html>"""


def test_parse_html_bytes_infobox_strip_sections() -> None:
    m = _load_parser()
    out = m.parse_html_bytes(MINIMAL_HTML, page_title="Test Page", include_infobox_image=False)
    assert out["title"] == "Test Page"
    assert out["infobox"] is not None
    assert out["infobox"]["groups"][0]["header"] == "Group One"
    assert out["infobox"]["groups"][0]["rows"][0]["key"] == "field_a"
    assert out["infobox"]["groups"][0]["rows"][0]["value"] == "Value A"
    prose = out["prose_plain"]
    assert "Quick noise" not in prose
    assert "linked" in prose
    assert "preserved tail" in prose
    headings = [s["heading"] for s in out["sections"] if s["level"] > 0]
    assert "Section" in headings


def test_parse_html_bytes_requires_mw_parser_output() -> None:
    m = _load_parser()
    bad = b"<!DOCTYPE html><html><body><p>no root</p></body></html>"
    with pytest.raises(ValueError, match="mw-parser-output"):
        m.parse_html_bytes(bad)


def test_merge_meta_from_sidecar(tmp_path: Path) -> None:
    m = _load_parser()
    html_path = tmp_path / "sample.html"
    html_path.write_bytes(MINIMAL_HTML)
    meta_path = tmp_path / "sample.meta.json"
    meta_path.write_text(
        '{"source_url": "https://example.com/wiki/Foo", "revid": 42, "pageid": 7}\n',
        encoding="utf-8",
    )
    m.parse_file(html_path, include_infobox_image=False)
    parsed = (tmp_path / "sample.parsed.json").read_text(encoding="utf-8")
    assert "https://example.com/wiki/Foo" in parsed
    assert '"revid": 42' in parsed
