# src/kirana/tests/mediawiki/test_mechanics_fundamentals_wikitext.py

from __future__ import annotations

from kirana.mediawiki.mechanics_fundamentals_wikitext import mechanics_fundamentals_v0_to_wikitext
from kirana.world_model.mechanics_fundamentals import (
    CrossDomainHooks,
    MechanicsEvidenceItem,
    MechanicsFundamentalsAxes,
    MechanicsFundamentalsV0,
    MechanicsRuleHardnessAxis,
    MechanicsStringAxis,
)


def test_mechanics_fundamentals_v0_to_wikitext_contains_summary_and_axes() -> None:
    mf = MechanicsFundamentalsV0(
        summary="Кратко: сила идёт из ритуала; доступ у жрецов.",
        axes=MechanicsFundamentalsAxes(
            impulse_source=MechanicsStringAxis(
                value="Ритуал и кровь",
                evidence=[
                    MechanicsEvidenceItem(quote="Он произнёс слова", epistemic_note="повествование"),
                ],
            ),
            access=MechanicsStringAxis(value="Клан"),
            modality=MechanicsStringAxis(),
            costs_and_limits=MechanicsStringAxis(value="Усталость"),
            rule_hardness=MechanicsRuleHardnessAxis(value="soft", evidence=[]),
            biosphere_interface=MechanicsStringAxis(),
        ),
        unresolved=["Не ясно масштаб"],
        cross_domain_hooks=CrossDomainHooks(needs_geography=True, notes="Нужны карты степей"),
    )
    wt = mechanics_fundamentals_v0_to_wikitext(mf)
    assert "Резюме" in wt
    assert "Кратко: сила" in wt
    assert "Источник импульса" in wt
    assert "Ритуал и кровь" in wt
    assert "Он произнёс слова" in wt
    assert "Неразрешённые вопросы" in wt
    assert "Не ясно масштаб" in wt
    assert "Зацепки для следующих доменов" in wt
    assert "Kirana mechanics fundamentals" in wt
