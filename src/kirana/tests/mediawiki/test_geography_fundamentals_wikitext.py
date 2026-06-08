# src/kirana/tests/mediawiki/test_geography_fundamentals_wikitext.py
from __future__ import annotations

from kirana.mediawiki.geography_fundamentals_wikitext import geography_fundamentals_v0_to_wikitext
from kirana.world_model.geography_fundamentals import (
    GeographyFundamentalsAxes,
    GeographyFundamentalsV0,
    GeographyMacroPhysicalSketch,
)


def test_geography_fundamentals_v0_to_wikitext_contains_macro_and_axes() -> None:
    gf = GeographyFundamentalsV0(
        summary="Кратко: один континент и море.",
        macro_physical_sketch=GeographyMacroPhysicalSketch(
            narrative="Континент по центру, море на севере.",
        ),
        axes=GeographyFundamentalsAxes(),
    )
    wt = geography_fundamentals_v0_to_wikitext(gf)
    assert "Резюме" in wt
    assert "Макро-местность" in wt
    assert "Оси географии" in wt
    assert "Континент по центру" in wt
    assert "[[Category:Kirana geography fundamentals]]" in wt
