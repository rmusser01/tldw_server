"""HTTP patch semantics and persisted activity for the two annotation surfaces."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import reading as reading_items
from tldw_Server_API.app.api.v1.endpoints import reading_highlights
from tldw_Server_API.app.api.v1.endpoints.media import document_annotations
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB

pytestmark = pytest.mark.integration
OWNER = 42


def request_user(x_test_user: int = Header(OWNER)):
    return User(id=x_test_user, username=f"reader-{x_test_user}", is_active=True)


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request, tmp_path):
    config = (
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "content.db"))
        if request.param == "sqlite"
        else request.getfixturevalue("pg_database_config")
    )
    handle = DatabaseBackendFactory.create_backend(config)
    try:
        yield handle
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(handle))
        handle.get_pool().close_all()


@pytest.fixture
def document(backend, tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "content.db"), client_id=str(OWNER), backend=backend)
    media_id, _, _ = db.add_media_with_keywords(
        url="https://example.org/paper.pdf",
        title="Paper",
        media_type="document",
        content="Original",
        owner_user_id=OWNER,
    )
    app = FastAPI()
    app.include_router(document_annotations.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = request_user
    try:
        with TestClient(app) as client:
            collection = f"/api/v1/media/{media_id}/annotations"
            response = client.post(
                collection, json={"location": "page-2", "text": "Original", "color": "yellow", "note": "Existing"}
            )
            assert response.status_code == 201, response.text  # nosec B101
            yield client, collection, response.json()
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        ({"text": "Revised"}, {"text": "Revised"}),
        ({"text": ""}, {"text": ""}),
        ({"color": "green"}, {"color": "green"}),
        ({"note": "Revised"}, {"note": "Revised"}),
        ({"note": ""}, {"note": ""}),
        ({"note": None}, {"note": None}),
        ({"color": "blue", "text": "New"}, {"color": "blue", "text": "New"}),
        ({}, {}),
        ({"text": None, "color": None}, {}),
        ({"text": None, "color": None, "note": "Mixed"}, {"note": "Mixed"}),
    ],
)
def test_document_put_preserves_omitted_fields(document, patch, expected):
    client, collection, original = document
    response = client.put(f"{collection}/{original['id']}", json=patch)
    assert response.status_code == 200, response.text  # nosec B101
    returned = response.json()
    wanted = {**original, **expected}
    if expected:
        wanted["updated_at"] = returned["updated_at"]
    assert returned == wanted  # nosec B101
    readback = client.get(collection)
    assert readback.status_code == 200 and readback.json()["annotations"] == [wanted]  # nosec B101


def test_document_mutations_respect_owner_media_and_soft_delete(document):
    client, collection, original = document
    url = f"{collection}/{original['id']}"
    assert client.put(url, headers={"x-test-user": "77"}, json={"note": None}).status_code == 404  # nosec B101
    other = f"/api/v1/media/{original['media_id'] + 1}/annotations/{original['id']}"
    assert client.put(other, json={"text": "Other"}).status_code == 404  # nosec B101
    assert client.put(f"{collection}/missing", json={}).status_code == 404  # nosec B101
    assert client.get(collection).json()["annotations"] == [original]  # nosec B101
    assert client.delete(url).status_code == 204  # nosec B101
    assert client.put(url, json={"note": None}).status_code == 404  # nosec B101
    assert client.get(collection).json()["annotations"] == []  # nosec B101


@pytest.fixture
def reading(backend, tmp_path, monkeypatch):
    directory = str(tmp_path / "users")
    monkeypatch.setenv("USER_DB_BASE_DIR", directory)
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", directory, raising=False)
    activity = PersonalizationDB.for_user(OWNER)
    activity.update_profile(str(OWNER), enabled=1)
    app = FastAPI()
    app.include_router(reading_items.router, prefix="/api/v1")
    app.include_router(reading_highlights.router, prefix="/api/v1")

    # Both the article service and highlight dependencies resolve the request's store here.
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: cls.from_backend(user_id, backend))
    )
    app.dependency_overrides[get_request_user] = request_user
    with TestClient(app) as client:
        article = client.post(
            "/api/v1/reading/save",
            json={"url": "https://example.org/article", "title": "Article", "content": "Text to annotate."},
        )
        assert article.status_code == 200, article.text  # nosec B101
        item_id = article.json()["id"]
        item = f"/api/v1/reading/items/{item_id}"
        response = client.post(
            f"{item}/highlight", json={"item_id": item_id, "quote": "Text", "color": "yellow", "note": "Saved"}
        )
        assert response.status_code == 200, response.text  # nosec B101
        yield client, item, response.json(), activity


@pytest.mark.parametrize(
    ("patch", "expected", "recorded"),
    [
        ({"note": None}, {"note": None}, {"note": None}),
        ({"note": ""}, {"note": ""}, {"note": ""}),
        ({"color": None}, {"color": None}, {"color": None}),
        ({"color": ""}, {"color": ""}, {"color": ""}),
        ({"color": "pink"}, {"color": "pink"}, {"color": "pink"}),
        ({"state": "stale"}, {"state": "stale"}, {"state": "stale"}),
        ({"state": None}, {}, None),
        ({}, {}, None),
        ({"note": "Saved"}, {}, None),
        ({"note": None, "state": None}, {"note": None}, {"note": None}),
    ],
)
def test_reading_patch_persists_only_supplied_fields_and_reports_real_edits(reading, patch, expected, recorded):
    client, item, original, activity = reading
    response = client.patch(f"/api/v1/reading/highlights/{original['id']}", json=patch)
    assert response.status_code == 200, response.text  # nosec B101
    wanted = {**original, **expected}
    assert response.json() == wanted  # nosec B101
    assert client.get(f"{item}/highlights").json() == [wanted]  # nosec B101
    events, _ = activity.list_companion_activity_events(str(OWNER), limit=10)
    assert [e["event_type"] for e in events].count("reading_highlight_created") == 1  # nosec B101
    updates = [
        (e["metadata"]["patch"], e["metadata"]["item_title"])
        for e in events
        if e["event_type"] == "reading_highlight_updated"
    ]
    assert updates == ([(recorded, "Article")] if recorded is not None else [])  # nosec B101


def test_reading_patch_missing_deleted_and_invalid_state_emit_no_update(reading):
    client, item, original, activity = reading
    url = f"/api/v1/reading/highlights/{original['id']}"
    assert client.patch(url, headers={"x-test-user": "77"}, json={"note": None}).status_code == 404  # nosec B101
    assert client.patch(url, json={"state": "wrong", "note": None}).status_code == 422  # nosec B101
    assert client.get(f"{item}/highlights").json() == [original]  # nosec B101
    assert client.delete(url).status_code == 200  # nosec B101
    assert client.patch(url, json={}).status_code == 404  # nosec B101
    events, _ = activity.list_companion_activity_events(str(OWNER), limit=10)
    assert all(e["event_type"] != "reading_highlight_updated" for e in events)  # nosec B101


def test_concurrent_requests_for_one_highlight_change_publish_once(reading):
    client, item, original, activity = reading
    ready = Barrier(2)

    def submit(patch):
        ready.wait(timeout=5)
        return client.patch(f"/api/v1/reading/highlights/{original['id']}", json=patch)

    # Distinct request shapes also have distinct activity deduplication keys.
    patches = [{"note": "Updated"}, {"note": "Updated", "color": original["color"]}]
    with ThreadPoolExecutor(max_workers=2) as workers:
        replies = list(workers.map(submit, patches))
    assert [r.status_code for r in replies] == [200, 200]  # nosec B101
    assert client.get(f"{item}/highlights").json() == [{**original, "note": "Updated"}]  # nosec B101
    events, _ = activity.list_companion_activity_events(str(OWNER), limit=10)
    updates = [event for event in events if event["event_type"] == "reading_highlight_updated"]
    assert len(updates) == 1 and updates[0]["metadata"]["patch"] in patches  # nosec B101


def test_storage_reanchor_callers_keep_null_anchor_fields_and_receive_row(reading, backend):
    _, _, original, _ = reading
    db = CollectionsDatabase.from_backend(OWNER, backend)
    changed = db.update_highlight(original["id"], {"start_offset": 3, "context_before": "start", "state": "stale"})
    current = db.update_highlight(original["id"], {"start_offset": None, "context_before": None, "state": None})
    assert current == changed and (current.start_offset, current.context_before, current.state) == (3, "start", "stale")  # nosec B101
