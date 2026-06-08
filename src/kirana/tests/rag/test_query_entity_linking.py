# tests for query_entity_linking

from uuid import uuid4

from kirana.rag.query_entity_linking import (
    pick_entity_ids_from_query,
    score_entities_mentioned_in_query,
)


class _E:
    def __init__(self, eid, canonical: str, aliases: list[str] | None = None, titles: list[str] | None = None):
        self.entity_id = eid
        self.canonical_name = canonical
        self.aliases = aliases or []
        self.titles = titles or []


def test_score_finds_two_long_names_in_query() -> None:
    b, c = uuid4(), uuid4()
    entities = [
        _E(b, "Старший маяк"),
        _E(c, "Другой персонаж"),
    ]
    q = "Что происходит между Старший маяк и Другой персонаж на острове?"
    scored = score_entities_mentioned_in_query(q, entities)
    ids = [eid for _ln, eid in scored]
    assert b in ids and c in ids
    assert len(scored) == 2


def test_pick_entity_ids_returns_all_matches_up_to_max() -> None:
    e1, e2, e3 = uuid4(), uuid4(), uuid4()
    entities = [
        _E(e1, "Короткое"),
        _E(e2, "Очень длинное имя персонажа"),
        _E(e3, "Среднее имя"),
    ]
    q = "Очень длинное имя персонажа встречает Среднее имя"
    picked = pick_entity_ids_from_query(q, entities, max_entities=8)
    assert picked == [e2, e3]


def test_pick_entity_ids_single_hit() -> None:
    e1, e2 = uuid4(), uuid4()
    entities = [_E(e1, "Только один"), _E(e2, "Нет в запросе")]
    picked = pick_entity_ids_from_query("Только один в тексте", entities)
    assert picked == [e1]


def test_title_can_match() -> None:
    e1, e2 = uuid4(), uuid4()
    entities = [
        _E(e1, "Иван", titles=["капитан"]),
        _E(e2, "Петрович"),
    ]
    q = "капитан и Петрович спорят"
    picked = pick_entity_ids_from_query(q, entities)
    assert e1 in picked and e2 in picked
