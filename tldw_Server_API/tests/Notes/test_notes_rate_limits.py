"""The Notes and Notes Tasks routers have distinct limiter outage policies."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import notes, notes_tasks
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture
def limited_notes(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _user_id: None,
    )
    db = CharactersRAGDB(str(tmp_path / "notes.db"), client_id="owner-84")
    note_id = db.add_note("Original", "Original content")
    check = AsyncMock()
    app = FastAPI()
    app.include_router(notes_tasks.router, prefix="/notes")
    app.include_router(notes.router, prefix="/notes")
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: SimpleNamespace(user_id=84)
    app.dependency_overrides[notes.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[notes.get_request_user] = lambda: SimpleNamespace(id=84, is_admin=True)
    app.dependency_overrides[notes.get_rate_limiter_dep] = lambda: SimpleNamespace(check_user_rate_limit=check)
    try:
        with TestClient(app) as client:
            yield client, note_id, check
    finally:
        db.close_connection()


_NOTE = {"title": "Draft", "content": "Content"}


@pytest.mark.parametrize(
    ("action", "method", "path", "options", "success"),
    [
        ("notes.create", "POST", "/", {"json": _NOTE}, 201),
        ("notes.list", "GET", "/", {}, 200),
        ("notes.search", "GET", "/search?query=Original", {}, 200),
        (
            "notes.attachments.upload",
            "POST",
            "/{note_id}/attachments",
            {"files": {"file": ("report.txt", b"sample", "text/plain")}},
            201,
        ),
        ("notes.bulk_create", "POST", "/bulk", {"json": {"notes": [_NOTE]}}, 200),
    ],
)
@pytest.mark.parametrize("decision", ["allow", "deny", "outage"])
def test_note_rate_limit(limited_notes, action, method, path, options, success, decision):
    client, note_id, check = limited_notes
    if decision == "outage":
        check.side_effect = ConnectionError("internal limiter detail")
    else:
        check.return_value = decision == "allow", {"retry_after": 37}

    warnings = []
    sink = notes.logger.add(warnings.append, level="WARNING", filter=notes.__name__)
    try:
        response = client.request(method, "/notes" + path.format(note_id=note_id), **options)
    finally:
        notes.logger.remove(sink)

    check.assert_awaited_once_with(84, action)
    if decision == "deny":
        assert response.status_code == 429, response.text
        assert response.headers["Retry-After"] == "37"
        assert response.json()["detail"] == f"Rate limit exceeded for {action}"
    else:
        assert response.status_code == success, response.text
        if path == "/bulk":
            assert response.json()["created_count"] == 1

    records = [message.record for message in warnings if message.record["extra"].get("action") == action]
    if decision == "outage":
        (record,) = records
        assert record["level"].name == "WARNING"
        assert record["extra"]["user_id"] == 84
        assert record["extra"]["error_type"] == "ConnectionError"
        assert "internal limiter detail" not in record["message"]
    else:
        assert not records


def test_note_import_preserves_bulk_limit_and_import_detail(limited_notes):
    client, _, check = limited_notes
    check.return_value = False, {}
    item = {"file_name": "notes.json", "format": "json", "content": "[]"}
    response = client.post("/notes/import", json={"items": [item]})
    check.assert_awaited_once_with(84, "notes.bulk_create")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    assert response.json()["detail"] == "Rate limit exceeded for notes.import"


def test_note_import_allows_and_logs_sanitized_warning_on_limiter_outage(limited_notes):
    client, _, check = limited_notes
    check.side_effect = ConnectionError("internal limiter detail")
    item = {"file_name": "notes.json", "format": "json", "content": "[]"}
    warnings = []
    sink = notes.logger.add(warnings.append, level="WARNING", filter=notes.__name__)
    try:
        response = client.post("/notes/import", json={"items": [item]})
    finally:
        notes.logger.remove(sink)
    check.assert_awaited_once_with(84, "notes.bulk_create")
    assert response.status_code == 200, response.text
    records = [message.record for message in warnings if message.record["extra"].get("action") == "notes.bulk_create"]
    (record,) = records
    assert record["level"].name == "WARNING"
    assert record["extra"]["user_id"] == 84
    assert record["extra"]["error_type"] == "ConnectionError"
    assert "internal limiter detail" not in record["message"]


def test_note_tasks_still_deny_on_limiter_outage(limited_notes):
    client, _, check = limited_notes
    check.side_effect = ConnectionError("offline")
    response = client.get("/notes/tasks")
    check.assert_awaited_once_with(84, "notes.read")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
