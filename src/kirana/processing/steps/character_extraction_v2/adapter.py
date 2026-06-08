from __future__ import annotations

from typing import TYPE_CHECKING

from kirana.processing.steps.coreference_step import DocumentEntityRegistry

if TYPE_CHECKING:
    from kirana.processing.steps.character_extraction_v2.step import CharacterDictionary


def to_document_entity_registry(*, dictionary: CharacterDictionary) -> DocumentEntityRegistry:
    """Адаптирует CharacterDictionary v2 к текущему формату coref registry.

    Итерация 1: таблица `entities` поддерживает aliases, но не отдельные titles.
    Поэтому titles добавляем в aliases (как допустимые поверхности).
    """
    reg = DocumentEntityRegistry()
    for cid, rec in dictionary.characters.items():
        # canonical_name на итерации 1 выбираем как самый частый alias по observed_count,
        # но пока у нас только observed_count по персонажу — берём первый alias.
        canonical = (rec.aliases[0] if rec.aliases else cid).strip()
        aliases = [a.strip() for a in rec.aliases if a and a.strip()]
        titles = [t.strip() for t in rec.titles if t and t.strip()]
        first_mention_text = canonical
        reg.register_entity(
            canonical_name=canonical,
            entity_type="PERSON",
            first_mention_text=first_mention_text,
            aliases=aliases,
            titles=titles,
            first_mention_chunk_idx=None,
        )
    return reg

