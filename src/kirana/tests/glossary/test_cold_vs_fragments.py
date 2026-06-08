"""Cold на склеенном тексте из чанков совпадает с тем же текстом одним файлом."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]

from kirana.glossary.cold import GlossaryColdConfig, extract_candidates_with_config
from kirana.glossary.text_source import fragments_to_plaintext
from kirana.processing.common.models import TextFragment


def test_cold_same_for_plain_file_and_joined_fragments() -> None:
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3)
    plain = "оройхон большой и далайн глубокий.\nтукка быстрая."
    c_file, _ = extract_candidates_with_config(plain, morph, cfg)

    doc = uuid4()
    frs = [
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=doc,
            text="оройхон большой и далайн глубокий.",
            sequence_order_in_unit=0,
        ),
        TextFragment(
            parent_unit_db_id=uuid4(),
            processed_doc_id=doc,
            text="тукка быстрая.",
            sequence_order_in_unit=0,
        ),
    ]
    joined = fragments_to_plaintext(frs, separator="\n")
    c_frag, _ = extract_candidates_with_config(joined, morph, cfg)

    assert set(c_file.keys()) == set(c_frag.keys())


def test_hyphenated_oov_surface_not_split_on_hyphens() -> None:
    """Дефисные конструкции — один токен (razdel), не отдельные кириллические куски."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3)
    plain = "нарготиль кузтра-лупень был золот.\nкузтра-лупень снова."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    surfaces = {s for cand in c.values() for s in cand.surface_counts}
    assert "кузтра-лупень" in surfaces


def test_russian_postfix_to_not_added_as_oov_noise() -> None:
    """Клитика ``-то`` на известных словах не должна создавать OOV-кандидаты."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3)
    plain = "делать-то надо. взгляды-то вернулись."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    assert c == {}


def test_russian_postfix_to_collapses_into_base_oov_form() -> None:
    """``жанч-то`` и ``жанч`` должны схлопываться в одну OOV-форму ``жанч``."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "жанч-то пришел. жанч вернулся."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    surfaces = {s for cand in c.values() for s in cand.surface_counts}
    assert "жанч" in surfaces
    assert "жанч-то" not in surfaces


def test_hyphen_form_removed_when_parts_are_known_words() -> None:
    """`мальчишка-охранник` отфильтровывается как сцепка известных слов."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "мальчишка-охранник стоял рядом."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    assert "мальчишка-охранник" not in c


def test_hyphen_form_kept_when_has_author_oov_part() -> None:
    """`зогг-молчальник` не удаляется: первая часть не словарная."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "зогг-молчальник молчал."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    assert "зогг-молчальник" in c


def test_pol_prefix_forms_with_known_base_are_filtered() -> None:
    """Обычные формы с пол-/полу- отсекаются по словарной базе."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "полстраны видело это. полубезумный ушел."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    assert c == {}


def test_pol_prefix_keeps_author_base_if_base_unknown() -> None:
    """`пол-оройхона` не удаляется: база `оройхона` не словарная."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "пол-оройхона поднялось из далайна."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    assert "пол-оройхона" in c


def test_known_check_handles_yo_and_e_variants() -> None:
    """`поблёскивают` не считается OOV, если словарь знает вариант с `е`."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(min_occurrences=1, min_len=3, filter_oov_near_known=False)
    plain = "поблёскивают огни в далайне."
    c, _ = extract_candidates_with_config(plain, morph, cfg)
    surfaces = {s for cand in c.values() for s in cand.surface_counts}
    assert "поблёскивают" not in surfaces


def test_near_known_collects_borderline_words() -> None:
    """Near-known убирает кандидата из core, но оставляет его в borderline-списке метрик."""
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(
        min_occurrences=1,
        min_len=3,
        filter_oov_near_known=True,
        oov_near_known_max_edits=2,
    )
    plain = "дэймос пришел и дэймос ушел."
    c, metrics = extract_candidates_with_config(plain, morph, cfg)
    assert "дэймос" not in c
    assert "дэймос" in metrics["candidate_words_borderline_near_known"]


def test_hunspell_extra_lexicon_marks_word_as_known(tmp_path: Path) -> None:
    """Слово из hunspell-ru не должно попадать в OOV-кандидаты."""
    morph = MorphAnalyzer()
    aff_path = tmp_path / "index.aff"
    dic_path = tmp_path / "index.dic"
    aff_path.write_text("SET UTF-8\n", encoding="utf-8")
    dic_path.write_text("2\nпридуриваться\nдорассказывать\n", encoding="utf-8")
    cfg = GlossaryColdConfig(
        min_occurrences=1,
        min_len=3,
        filter_oov_near_known=False,
        enable_hunspell_ru=True,
        hunspell_aff_path=str(aff_path),
        hunspell_dic_path=str(dic_path),
        enable_aot_morph_dict=False,
    )
    c, _ = extract_candidates_with_config("придуриваться нельзя.", morph, cfg)
    assert "придуриваться" not in c


def test_aot_extra_lexicon_marks_word_as_known(tmp_path: Path) -> None:
    """Слово из AOT WordData не должно попадать в OOV-кандидаты."""
    morph = MorphAnalyzer()
    word_data_path = tmp_path / "WordData.txt"
    word_data_path.write_text("приставучий;A ;1\n", encoding="utf-8")
    cfg = GlossaryColdConfig(
        min_occurrences=1,
        min_len=3,
        filter_oov_near_known=False,
        enable_hunspell_ru=False,
        enable_aot_morph_dict=True,
        aot_word_data_path=str(word_data_path),
    )
    c, _ = extract_candidates_with_config("приставучий нрав.", morph, cfg)
    assert "приставучий" not in c


def test_typo_filter_collects_borderline_typo_with_hunspell_suggestions(tmp_path: Path) -> None:
    """При включенном typo-фильтре `малоко` уходит в borderline_typo."""
    morph = MorphAnalyzer()
    aff_path = tmp_path / "index.aff"
    dic_path = tmp_path / "index.dic"
    aff_path.write_text("SET UTF-8\n", encoding="utf-8")
    dic_path.write_text("2\nмолоко\nмолоток\n", encoding="utf-8")
    cfg = GlossaryColdConfig(
        min_occurrences=1,
        min_len=3,
        filter_oov_near_known=False,
        enable_hunspell_ru=True,
        hunspell_aff_path=str(aff_path),
        hunspell_dic_path=str(dic_path),
        enable_aot_morph_dict=False,
        filter_oov_likely_typo=True,
        oov_likely_typo_max_edits=2,
        oov_likely_typo_max_suggestions=5,
    )
    candidates, metrics = extract_candidates_with_config("малоко пролилось.", morph, cfg)
    assert "малоко" not in candidates
    assert "малоко" in metrics["candidate_words_borderline_typo"]


def test_typo_filter_can_be_disabled(tmp_path: Path) -> None:
    """При выключенном typo-фильтре опечатка остается в core-кандидатах."""
    morph = MorphAnalyzer()
    aff_path = tmp_path / "index.aff"
    dic_path = tmp_path / "index.dic"
    aff_path.write_text("SET UTF-8\n", encoding="utf-8")
    dic_path.write_text("1\nмолоко\n", encoding="utf-8")
    cfg = GlossaryColdConfig(
        min_occurrences=1,
        min_len=3,
        filter_oov_near_known=False,
        enable_hunspell_ru=True,
        hunspell_aff_path=str(aff_path),
        hunspell_dic_path=str(dic_path),
        enable_aot_morph_dict=False,
        filter_oov_likely_typo=False,
    )
    candidates, metrics = extract_candidates_with_config("малоко пролилось.", morph, cfg)
    assert "малоко" in candidates
    assert metrics["candidate_words_borderline_typo"] == []
