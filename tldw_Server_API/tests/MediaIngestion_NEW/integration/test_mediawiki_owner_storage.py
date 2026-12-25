"""Exercise the mounted MediaWiki routes with real request-owned SQLite media stores."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id, managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki as wiki
from tldw_Server_API.tests.test_mediawiki_ephemeral_smoke import _build_mediawiki_client, _mini_mediawiki_xml

pytestmark = pytest.mark.integration


def _submit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, owner: int, route: str) -> list[dict[str, Any]]:
    xml = _mini_mediawiki_xml().replace("mathematician", f"writer for library {owner}")
    with _build_mediawiki_client(monkeypatch, tmp_path, user_id=owner) as client:
        monkeypatch.setenv("AUTH_MODE", "multi_user")
        app = client.app
        assert isinstance(app, FastAPI)
        app.dependency_overrides[get_request_user] = lambda: User(id=owner, username=f"reader{owner}")
        response = client.post(
            f"/api/v1/media/mediawiki/{route}",
            files={"dump_file": ("example.xml", xml.encode(), "application/xml")},
            data={"wiki_name": "SharedName", "api_name_vector_db": "huggingface:fixture"},
        )
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines()]
        assert events[-1]["type"] == "summary"
        return events


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "effective"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(root))
    monkeypatch.setitem(wiki.settings, "USER_DB_BASE_DIR", tmp_path / "startup")
    monkeypatch.setenv("CONTENT_DB_MODE", "sqlite")
    monkeypatch.setattr(DB_Deps, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(DB_Deps, "_media_db_factories", {})
    monkeypatch.setattr(wiki, "managed_media_database", Mock(side_effect=AssertionError("unexpected default writer")))
    monkeypatch.setattr(wiki, "create_embeddings_batch_blocking", lambda texts, *a, **kw: [[0.1, 0.2] for _ in texts])
    return root


@pytest.mark.parametrize("retry", [False, True], ids=["shared-manager", "item-fallback"])
def test_same_wiki_uses_each_owners_media_and_vector_directory(
    storage: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, retry: bool
) -> None:
    writes: dict[Path, list[str]] = {}
    closed: list[Path] = []
    attempts: set[str] = set()

    class VectorStore:
        def __init__(self, user_id: str, user_embedding_config: dict[str, Any]) -> None:
            if retry and user_id not in attempts:
                attempts.add(user_id)
                # A retry must keep the destination chosen before streaming started.
                monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "later"))
                raise RuntimeError("shared manager temporarily unavailable")
            self.path = DatabasePaths.resolve_user_chroma_directory(
                user_id, base_dir_override=user_embedding_config["USER_DB_BASE_DIR"]
            )

        def store_in_chroma(self, texts: list[str], **kwargs: Any) -> None:
            writes.setdefault(self.path, []).extend(texts)

        def close(self) -> None:
            closed.append(self.path)

    monkeypatch.setattr(wiki, "ChromaDBManager", VectorStore)
    owners = (71, 72)
    media_ids = {}
    for owner in owners:
        events = _submit(monkeypatch, tmp_path, owner, "ingest-dump")
        monkeypatch.setenv("USER_DB_BASE_DIR", str(storage))
        (item,) = [event["data"] for event in events if event["type"] == "item_result"]
        assert item["status"] == "Success"
        media_ids[owner] = item["media_id"]

    assert set(storage.rglob(DatabasePaths.MEDIA_DB_NAME)) == {DatabasePaths.get_media_db_path(i) for i in owners}
    for owner in owners:
        with managed_media_database(client_id=str(owner), db_path=str(DatabasePaths.get_media_db_path(owner))) as db:
            row = get_media_by_id(db, media_ids[owner])
            assert row and f"writer for library {owner}" in row["content"]
    paths = [DatabasePaths.resolve_user_chroma_directory(i) for i in owners]
    assert closed == paths
    assert set(writes) == set(paths)
    for owner, path in zip(owners, paths, strict=True):
        (text,) = writes[path]
        assert f"writer for library {owner}" in text


def test_process_only_does_not_open_owner_storage(
    storage: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vectors = Mock()
    monkeypatch.setattr(wiki, "ChromaDBManager", vectors)
    events = _submit(monkeypatch, tmp_path, 71, "process-dump")
    assert any("writer for library 71" in event.get("content", "") for event in events)
    vectors.assert_not_called()
    assert not DB_Deps._media_db_factories
    assert not list(storage.rglob(DatabasePaths.MEDIA_DB_NAME))
