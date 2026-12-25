"""Mounted workspace note edits on the supported content backends."""

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_DELETE_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration
WORKSPACE = "note-edits"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[tuple[CharactersRAGDB, CharactersRAGDB]]:
    """Give the editor and observer independent checkouts of the same content database."""
    with ExitStack() as resources:
        backend = None
        path = str(tmp_path / "notes.db")
        if request.param == "postgres":
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
            resources.callback(backend.get_pool().close_all)
            path = ":memory:"
        editor = CharactersRAGDB(path, client_id="user-1", backend=backend)
        resources.callback(editor.close_all_connections)
        observer = CharactersRAGDB(path, client_id="user-1", backend=backend)
        resources.callback(observer.close_all_connections)
        editor.workspace_store.upsert_workspace(WORKSPACE, "Workspace Notes")
        yield editor, observer


@pytest.fixture
def client(stores) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: stores[0]
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[WORKSPACES_DELETE_RATE_LIMIT] = lambda: None
    app.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = lambda: None
    with TestClient(app, raise_server_exceptions=False) as api:
        yield api


@pytest.fixture
def note(stores) -> dict:
    return stores[0].workspace_store.add_workspace_note(
        WORKSPACE, {"title": "Original", "content": "Original content", "keywords": ["original"]},
    )


def _url(note: dict) -> str:
    return f"/api/v1/workspaces/{WORKSPACE}/notes/{note['id']}"


def test_keyword_edits_round_trip(client, stores, note):
    observer = stores[1].workspace_store
    for version, (patch, expected) in enumerate(
        [
            ({"keywords": ["one", "δύο"]}, ["one", "δύο"]),
            ({"keywords_json": '["three", "four"]'}, ["three", "four"]),
            ({"keywords": ["both"], "keywords_json": ' [ "both" ] '}, ["both"]),
            ({"content": "Edited content"}, ["both"]),
            ({"keywords": []}, []),
        ],
        start=1,
    ):
        response = client.put(_url(note), json={"version": version, **patch})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["version"] == version + 1
        assert json.loads(body["keywords_json"]) == expected
        stored = observer.get_workspace_note(WORKSPACE, note["id"])
        assert stored["keywords_json"] == body["keywords_json"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"keywords_json": "malformed"},
        {"keywords_json": '{"word": "value"}'},
        {"keywords_json": '"not a list"'},
        {"keywords_json": '["valid", 1]'},
        {"keywords_json": "null"},
        {"keywords": ["first"], "keywords_json": '["other"]'},
        {"keywords": ["first", False]},
        {"keywords": None},
        {"keywords_json": None},
        {"content": None},
        {"title": None},
    ],
)
def test_invalid_edit_preserves_original_row(client, stores, note, invalid):
    response = client.put(_url(note), json={"title": "Changed", "version": 1, **invalid})
    assert response.status_code == 422, response.text
    assert stores[1].workspace_store.get_workspace_note(WORKSPACE, note["id"]) == note


@pytest.mark.parametrize("schedule", ["delete-before-write", "legacy-delete-before-write", "delete-after-commit"])
def test_concurrent_delete_and_edit_receipt(client, stores, note, monkeypatch, schedule):
    editor, observer = stores
    delete_before_edit = schedule != "delete-after-commit"
    original_transaction = editor.transaction
    paused = Event()
    resume = Event()

    def pause_edit() -> None:
        paused.set()
        assert resume.wait(15), "competing delete did not finish"

    @contextmanager
    def edit_transaction(*args, **kwargs):
        if delete_before_edit:
            pause_edit()
        with original_transaction(*args, **kwargs) as conn:
            yield conn
        if not delete_before_edit:
            pause_edit()

    monkeypatch.setattr(editor, "transaction", edit_transaction)
    with ThreadPoolExecutor(max_workers=1) as worker:
        edit = worker.submit(client.put, _url(note), json={"version": 1, "content": "Edited"})
        try:
            assert paused.wait(15), "edit did not reach its transaction boundary"
            if schedule == "legacy-delete-before-write":
                # An older server may mark the note deleted without advancing its version.
                with observer.transaction() as conn:
                    conn.execute(
                        "UPDATE workspace_notes SET deleted = 1, last_modified = CURRENT_TIMESTAMP "
                        "WHERE workspace_id = ? AND id = ?",
                        (WORKSPACE, note["id"]),
                    )
            else:
                observer.workspace_store.delete_workspace_note(WORKSPACE, note["id"])
        finally:
            resume.set()
        response = edit.result(timeout=15)

    if delete_before_edit:
        assert response.status_code == 409, response.text
    else:
        assert response.status_code == 200, response.text
        assert response.json()["content"] == "Edited"
        assert response.json()["version"] == 2

    deleted = observer.workspace_store.get_workspace_note(WORKSPACE, note["id"], include_deleted=True)
    assert deleted["deleted"]
    assert deleted["content"] == ("Original content" if delete_before_edit else "Edited")
    assert deleted["version"] == {
        "delete-before-write": 2, "legacy-delete-before-write": 1, "delete-after-commit": 3,
    }[schedule]
    assert client.delete(_url(note)).status_code == 204
    assert observer.workspace_store.get_workspace_note(WORKSPACE, note["id"], include_deleted=True) == deleted


def test_stale_edit_keeps_conflict_response_and_original_row(client, stores, note):
    for version in (2, 2**63):
        response = client.put(_url(note), json={"version": version, "title": "Stale edit"})
        assert response.status_code == 409, response.text
        assert "version mismatch" in response.json()["detail"]
    assert stores[1].workspace_store.get_workspace_note(WORKSPACE, note["id"]) == note


@pytest.mark.postgres
def test_postgres_note_times_stay_utc_in_a_non_utc_session(pg_non_utc_database_config):
    """The projection compares a zoned Note time with a zoneless workspace time that holds UTC."""
    backend = DatabaseBackendFactory.create_backend(pg_non_utc_database_config)
    db = CharactersRAGDB(":memory:", client_id="user-1", backend=backend)
    store = db.workspace_store
    try:
        store.upsert_workspace(WORKSPACE, "Workspace Notes")
        added = store.add_workspace_note(WORKSPACE, {"title": "Plain", "content": "Body"})
        assert store.get_workspace_note(WORKSPACE, added["id"]) == added
        assert abs(datetime.now(timezone.utc) - added["last_modified"]) < timedelta(hours=1)
        edited = store.update_workspace_note(WORKSPACE, added["id"], {"title": "Changed"}, expected_version=1)
        assert store.get_workspace_note(WORKSPACE, added["id"]) == edited

        canonical = db.add_note("Canonical", "Body")
        linked = store.link_canonical_quick_note(WORKSPACE, canonical, owner_id="user-1")
        assert db.update_note(canonical, {"content": "Edited later"}, expected_version=1)
        edited_at = db.get_note_by_id(canonical)["last_modified"]
        shown = store.get_workspace_note(WORKSPACE, linked["id"])
        assert shown["content"] == "Edited later"
        assert shown["last_modified"] == edited_at
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
