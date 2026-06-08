"""Валидация filepath в ProcessDocumentRequest (хост vs контейнер после normalize)."""

from pathlib import Path

import pytest

import kirana.api.schemas as api_schemas
from kirana.api.schemas import ProcessDocumentRequest


def test_validate_filepath_local_file(tmp_path: Path) -> None:
    f = tmp_path / "a.fb2"
    f.write_text("<FictionBook/>", encoding="utf-8")
    m = ProcessDocumentRequest(filepath=str(f), chunk_overlap=50, chunk_size=500)
    assert Path(m.filepath) == f.resolve()


def test_validate_filepath_host_prefix_maps_to_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_root = tmp_path / "hostrepo"
    ctr_root = tmp_path / "app"
    rel = Path("src/kirana/library/raw/x.fb2")
    host_file = host_root / rel
    ctr_file = ctr_root / rel
    host_file.parent.mkdir(parents=True)
    ctr_file.parent.mkdir(parents=True)
    ctr_file.write_text("fb2", encoding="utf-8")

    patched = api_schemas.settings.model_copy(
        update={
            "ingest_filepath_host_prefix": str(host_root),
            "ingest_filepath_container_prefix": str(ctr_root),
        },
    )
    monkeypatch.setattr(api_schemas, "settings", patched)

    sent = str(host_file)
    m = ProcessDocumentRequest(filepath=sent, chunk_overlap=50, chunk_size=500)
    assert Path(m.filepath) == ctr_file.resolve()
