"""Тесты сброса Elasticsearch в reset_pipeline_data (retry 429)."""

from unittest.mock import MagicMock, patch

from kirana.reset_pipeline_data import reset_elasticsearch_chunks

_EXPECTED_POST_CALLS_AFTER_RETRY = 2


def test_reset_elasticsearch_chunks_retries_on_429() -> None:
    ok = MagicMock()
    ok.status_code = 200
    ok.raise_for_status = MagicMock()
    ok.json = MagicMock(return_value={"deleted": 7})

    r429 = MagicMock()
    r429.status_code = 429
    r429.headers = {}

    mock_client_cls = MagicMock()
    inst = MagicMock()
    inst.post = MagicMock(side_effect=[r429, ok])
    inst.__enter__ = MagicMock(return_value=inst)
    inst.__exit__ = MagicMock(return_value=False)
    mock_client_cls.return_value = inst

    with (
        patch("kirana.reset_pipeline_data.time.sleep"),
        patch("kirana.reset_pipeline_data.httpx.Client", mock_client_cls),
    ):
        msg = reset_elasticsearch_chunks("http://localhost:9200")

    assert "7" in msg
    assert inst.post.call_count == _EXPECTED_POST_CALLS_AFTER_RETRY


def test_reset_elasticsearch_chunks_404_skip() -> None:
    r404 = MagicMock()
    r404.status_code = 404

    mock_client_cls = MagicMock()
    inst = MagicMock()
    inst.post = MagicMock(return_value=r404)
    inst.__enter__ = MagicMock(return_value=inst)
    inst.__exit__ = MagicMock(return_value=False)
    mock_client_cls.return_value = inst

    with patch("kirana.reset_pipeline_data.httpx.Client", mock_client_cls):
        msg = reset_elasticsearch_chunks("http://localhost:9200")

    lowered = msg.lower()
    assert "пропуск" in lowered or "отсутствует" in lowered
    inst.post.assert_called_once()
