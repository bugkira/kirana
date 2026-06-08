"""Тесты нормализации путей ingest."""

from kirana.config.ingest_path import normalize_ingest_filepath


def test_no_prefixes_returns_unchanged() -> None:
    p = "/home/user/proj/src/kirana/library/raw/x.fb2"
    assert normalize_ingest_filepath(p, host_prefix=None, container_prefix=None) == p
    assert normalize_ingest_filepath(p, host_prefix="/a", container_prefix=None) == p
    assert normalize_ingest_filepath(p, host_prefix=None, container_prefix="/b") == p


def test_rewrite_when_prefix_matches() -> None:
    host = "/home/user/proj/src/kirana"
    ctr = "/app/src/kirana"
    fp = "/home/user/proj/src/kirana/library/raw/book.fb2"
    out = normalize_ingest_filepath(fp, host_prefix=host, container_prefix=ctr)
    assert out == "/app/src/kirana/library/raw/book.fb2"


def test_no_rewrite_when_prefix_mismatch() -> None:
    fp = "/other/path/library/raw/book.fb2"
    out = normalize_ingest_filepath(
        fp,
        host_prefix="/home/user/proj/src/kirana",
        container_prefix="/app/src/kirana",
    )
    assert out == fp


def test_exact_host_prefix_maps_to_container_root() -> None:
    host = "/home/user/proj/src/kirana/library/raw"
    ctr = "/app/src/kirana/library/raw"
    assert (
        normalize_ingest_filepath(host, host_prefix=host, container_prefix=ctr) == ctr
    )
