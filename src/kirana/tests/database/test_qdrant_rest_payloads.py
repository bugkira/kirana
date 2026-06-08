"""Unit-тесты разбора REST-ответов Qdrant (без живого сервера).

Файл вынесен из ``database/qdrant/``: там ``conftest.py`` пропускает весь пакет без
``RUN_INTEGRATION_TESTS=1``.
"""

from kirana.database.qdrant.rest_payloads import qdrant_count_points_response_total


def test_count_from_result_nested() -> None:
    assert qdrant_count_points_response_total({"result": {"count": 3}, "status": "ok"}) == 3


def test_count_fallback_root_when_no_result_count() -> None:
    assert qdrant_count_points_response_total({"count": 2}) == 2


def test_count_prefers_result_over_root() -> None:
    assert qdrant_count_points_response_total({"result": {"count": 1}, "count": 99}) == 1


def test_count_empty_body() -> None:
    assert qdrant_count_points_response_total({}) == 0


def test_count_invalid_returns_zero() -> None:
    assert qdrant_count_points_response_total({"result": {"count": "nope"}}) == 0


def test_count_result_not_dict_falls_back_to_root() -> None:
    assert qdrant_count_points_response_total({"result": None, "count": 5}) == 5
