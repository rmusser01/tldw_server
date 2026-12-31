"""Authenticated saved-folder filing, history and pause boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, Scope
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import delivery, folder_scan
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs
from tldw_Server_API.tests.Watchlists.test_folder_api import BASE, FOLDERS, USERS
from tldw_Server_API.tests.Watchlists.test_folder_api import clients as clients
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_scope import _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed, _store

pytestmark = pytest.mark.integration
DRAFT = FolderDraft(name="Research", rule=_rule("Article"), scope=Scope(mode="all")).model_dump(mode="json")
AUTO = {**DRAFT, "file_on_match": True, "independent": True}


@pytest.fixture()
def registry(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> tuple[delivery.DeliveryService, UUID]:
    """Use a real standalone feed and the owner's verified Collections link."""
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    return delivery.DeliveryService(db, collections), UUID(_feed(db, "Science").uid)


def _finish(db: WatchlistsDatabase, collections: CollectionsDatabase | None = None) -> str:
    """Process one small operation with the production Jobs lease."""
    jobs = FolderJobs(db)
    claim = jobs.claim(_take(jobs.manager, "filing"))
    other = collections or CollectionsDatabase.from_backend(db.user_id, db.backend)
    page = claim.batch(other)
    if claim.request.mode != "preview":
        assert claim.batch(other).state == "published"
    return str(page.snapshot_uid)


def _saved_preview(http: TestClient, db: WatchlistsDatabase, path: str, revision: int = 1) -> dict:
    """Obtain a full scan of the published definition, with no client-supplied targets."""
    response = http.post(f"{path}/filing/preview?expected_revision={revision}")
    assert response.status_code == 202, response.text
    snapshot = _finish(db)
    operation = http.get(FOLDERS + "/operations/" + response.json()["operation_uid"]).json()
    assert operation["mode"] == "preview" and operation["state"] == "completed"
    assert operation["preview"]["snapshot_uid"] == snapshot
    return operation["preview"]


def test_resume_cannot_file_the_backlog(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep filing pause live. Fence queued and synchronous processing until catch-up."""
    http, other = clients
    service, feed = registry
    created = http.post(FOLDERS, json=AUTO)
    assert created.status_code == 201, created.text
    path = FOLDERS + "/" + created.json()["uid"]
    _finish(db)
    pause = path + "?expected_revision=1"
    assert other.patch(pause, json={"pause": "filing"}).status_code == 404
    paused = http.patch(pause, json={"pause": "filing"}).json()
    assert paused["pause"] == "filing" and paused["revision"] == 2
    assert http.patch(pause, json={"pause": "none"}).status_code == 409
    assert service.register(feed, ARTICLE, monitor_uid=None)
    _finish(db)
    membership_count = len(http.get(path + "/items").json()["groups"])
    changed = int(db.get_item(1).is_read) + int(service.collections.get_content_item(1).is_read)
    assert membership_count == 1 and changed == 0
    assert http.post(path + "/rebuild").status_code == 202
    jobs = FolderJobs(db)
    claim = jobs.claim(_take(jobs.manager, "queued"))
    stop = http.patch(path + "?expected_revision=2", json={"pause": "processing"}).json()
    assert stop["health"]["state"] == "paused" and stop["unread"] == 1
    with monkeypatch.context() as patch:
        evaluator = Mock(wraps=folder_scan.evaluate)
        patch.setattr(folder_scan, "evaluate", evaluator)
        with pytest.raises(FolderConflict):
            claim.batch(service.collections)
        assert http.post(FOLDERS + "/preview", json={**AUTO, "uid": stop["uid"]}).status_code == 409
        assert http.post(path + "/rebuild").status_code == 409
        provider_calls = evaluator.call_count
        assert provider_calls == 0
    assert service.register(feed, dict(ARTICLE, guid="next", url="https://example.org/next"), monitor_uid=None)
    assert http.get(path + "/items").json()["unread"] == 1
    resumed = http.patch(path + "?expected_revision=3", json={"pause": "none"}).json()
    pending_historical_confirmation = resumed["pending_historical_confirmation"]
    assert pending_historical_confirmation is True
    _finish(db)
    assert http.get(path).json()["unread"] == 2
    assert not any(db.get_item(i).is_read for i in (1, 2))
    preview = _saved_preview(http, db, path, revision=4)
    assert preview["unread_sources"] == 2
    body = {"preview_uid": preview["snapshot_uid"]}
    assert http.post(path + "/filing", json=body).json()["source_count"] == 2
    assert not http.get(path).json()["pending_historical_confirmation"]


def test_only_a_complete_saved_preview_can_file_once(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple
) -> None:
    """An editor, an extra target or a second use can never grant historical authority."""
    http, other = clients
    service, feed = registry
    entry = str(service.register(feed, ARTICLE, monitor_uid=None))
    uid = http.post(FOLDERS, json=AUTO).json()["uid"]
    path = FOLDERS + "/" + uid
    filing = path + "/filing"
    assert http.post(filing + "/preview?expected_revision=1").status_code == 409
    _finish(db)
    assert not db.get_item(1).is_read
    editor = http.post(FOLDERS + "/preview?full=true", json={**AUTO, "uid": uid}).json()
    for snapshot in (editor["sample"]["snapshot_uid"], _finish(db)):
        assert http.post(filing, json={"preview_uid": snapshot}).status_code == 409
    assert http.post(filing + "/preview?expected_revision=2").status_code == 409
    approved = _saved_preview(http, db, path)
    body = {"preview_uid": approved["snapshot_uid"]}
    assert other.post(filing, json=body).status_code == 404
    assert http.post(filing, json={**body, "ids": [entry]}).status_code == 422
    result = http.post(filing, json=body)
    assert result.status_code == 200, result.text
    batch = result.json()
    assert batch["source_count"] == batch["article_count"] == 1
    assert batch["target_count"] == 2 and batch["pending_count"] == batch["skipped_count"] == 0
    assert http.post(filing, json=body).status_code == 409
    assert http.get(filing).json() == [batch]
    detail = filing + "/" + batch["uid"]
    page = http.get(detail + "?limit=1").json()
    assert page["next_offset"] == 1 and page["target_count"] == 2
    second = http.get(detail + "?offset=1").json()
    assert second["next_offset"] is None
    affected = page["affected"] + second["affected"]
    assert {row["kind"] for row in affected} == {"source", "article"}
    assert all(row["title"] == ARTICLE["title"] for row in affected)
    attribution = [{"folder_uid": uid, "folder_name": AUTO["name"], "batch_uid": batch["uid"]}]
    copy = http.get(path + "/items").json()["groups"][0]["representative"]
    assert copy["source_read"] and not copy["is_read"] and copy["automatic_filings"] == attribution
    assert http.get(BASE + "/items").json()["items"][0]["automatic_filings"] == attribution
    for resource in (filing, detail):
        assert other.get(resource).status_code == 404
    assert other.post(detail + "/undo").status_code == 404
    assert http.patch(path + "?expected_revision=1", json={"pause": "processing"}).status_code == 200
    assert len(http.post(detail + "/undo").json()["changed"]) == 2
    assert not http.post(detail + "/undo").json()["changed"]
    assert http.get(detail).json()["undone"]
    assert not http.get(BASE + "/items").json()["items"][0]["automatic_filings"]
    assert http.delete(path + "?expected_revision=2&expected_latest_batch_uid=" + batch["uid"]).status_code == 204
    assert db.get_item(1).uid == entry and not db.get_item(1).is_read


@pytest.mark.parametrize("include", [False, True])
def test_protected_targets_require_explicit_opt_in(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple, include: bool
) -> None:
    """Newer manual decisions stay protected, including a same-value unread decision."""
    http, _ = clients
    service, feed = registry
    entry = service.register(feed, ARTICLE, monitor_uid=None)
    db.update_item_flags(1, is_read=False)
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    preview = _saved_preview(http, db, path)
    assert preview["protected_sources"] == 1
    body: dict[str, Any] = {"preview_uid": preview["snapshot_uid"]}
    if include:
        body["include_protected"] = True
    batch = http.post(path + "/filing", json=body).json()
    assert bool(db.get_item(1).is_read) is include
    if not include:
        assert batch["skipped"][str(entry)] == "protected"
        assert any(r["uid"] == str(entry) for r in batch["affected"])


def test_default_read_and_allowlist(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both controls are private to ready owners and opt-in."""
    http, _ = clients
    saved = http.post(FOLDERS, json=DRAFT).json()
    assert saved["pause"] == "none" and not saved["file_on_match"] and not saved["independent"]
    path = FOLDERS + "/" + saved["uid"]
    monkeypatch.delenv(USERS)
    capabilities = http.get(FOLDERS + "/capabilities").json()
    assert not capabilities["filing"] and not capabilities["independent"]
    assert http.get(path + "/filing").status_code == 404
    assert http.patch(path + "?expected_revision=1", json={"pause": "filing"}).status_code == 404


def test_stopped_membership_revokes_confirmation(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple
) -> None:
    """A preview cannot authorize work while the saved folder is no longer current."""
    http, _ = clients
    service, feed = registry
    service.register(feed, ARTICLE, monitor_uid=None)
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    approved = _saved_preview(http, db, path)
    operation = http.post(path + "/rebuild").json()
    assert http.post(FOLDERS + "/operations/" + operation["operation_uid"] + "/cancel").status_code == 202
    assert not http.get(path).json()["health"]["complete"]
    assert http.post(path + "/filing", json={"preview_uid": approved["snapshot_uid"]}).status_code == 409
    assert not db.get_item(1).is_read


def test_new_arrival_is_reversible_in_its_own_folder(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple
) -> None:
    """Rehearse the worker, owner-bound history, undo and deletion without replaying a delivery."""
    http, _ = clients
    service, feed = registry
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    assert service.register(feed, ARTICLE, monitor_uid=None)
    _finish(db)
    assert db.get_item(1).is_read and not db.get_item(1).reviewed
    assert service.collections.get_content_item(1).is_read
    history = http.get(path + "/filing").json()
    assert len(history) == 1 and history[0]["source_count"] == 1
    batch = "/filing/" + history[0]["uid"]
    other = FOLDERS + "/" + http.post(FOLDERS, json=DRAFT).json()["uid"]
    assert http.get(other + batch).status_code == 404
    assert http.post(other + batch + "/undo").status_code == 404
    assert len(http.post(path + batch + "/undo").json()["changed"]) == 2
    assert not db.get_item(1).is_read and not service.collections.get_content_item(1).is_read
    assert http.get(path).json()["unread"] == 1
    assert http.delete(path + "?expected_revision=1&expected_latest_batch_uid=" + history[0]["uid"]).status_code == 204
    assert not db.get_item(1).is_read and not db.get_item(1).reviewed


def test_delete_requires_the_observed_history_head(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], registry: tuple
) -> None:
    """Neither an empty nor an older history dialog acknowledges a new automatic batch."""
    http, _ = clients
    service, feed = registry
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    assert not http.get(path + "/filing").json()
    request = path + "?expected_revision=1"
    for n in range(2):
        assert service.register(feed, dict(ARTICLE, guid=str(n), url=f"https://example.org/{n}"), monitor_uid=None)
        _finish(db)
        assert http.delete(request).status_code == 409
        latest = http.get(path + "/filing").json()[0]["uid"]
        request = path + "?expected_revision=1&expected_latest_batch_uid=" + latest
    assert http.delete(request).status_code == 204
    assert db.get_item(1).is_read and db.get_item(2).is_read


def test_pending_restoration_conflicts_with_api_delete(
    db: WatchlistsDatabase,
    clients: tuple[TestClient, TestClient],
    registry: tuple,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A background retry must keep its batch until the separate Collections write is acknowledged."""
    from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync

    http, _ = clients
    _, feed = registry
    collections = CollectionsDatabase.from_backend(db.user_id, _store(tmp_path / "articles.db"))
    http.app.dependency_overrides[get_collections_db_for_user] = lambda: collections
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db, collections)
    assert delivery.DeliveryService(db, collections).register(feed, ARTICLE, monitor_uid=None)
    _finish(db, collections)
    batch = http.get(path + "/filing").json()[0]["uid"]
    request = path + "?expected_revision=1&expected_latest_batch_uid=" + batch
    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_attempt", lambda *args: None)
        assert http.post(path + "/filing/" + batch + "/undo").json()["pending"]
    conflict = http.delete(request)
    assert conflict.status_code == 409 and conflict.json()["detail"] == "filing_undo_pending"
    assert http.get(path + "/filing").json()[0]["pending_count"] == 1
    assert ReadingSync(db, collections).retry_pending(10) == 1
    assert http.delete(request).status_code == 204
    assert not collections.get_content_item(1).is_read


@pytest.mark.parametrize("when", ["delivery", "publication"])
def test_disabled_filing_cannot_replay_after_reenable(
    db: WatchlistsDatabase,
    clients: tuple[TestClient, TestClient],
    registry: tuple,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
) -> None:
    """A disabled period revokes the original arrival even across a later clean rebuild."""
    http, _ = clients
    service, feed = registry
    path = FOLDERS + "/" + http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    if when == "delivery":
        monkeypatch.delenv(USERS)
    service.register(feed, ARTICLE, monitor_uid=None)
    jobs = FolderJobs(db)
    claim = jobs.claim(_take(jobs.manager, "before-rollout"))
    assert claim.batch(service.collections).state == "ready"
    if when == "publication":
        monkeypatch.delenv(USERS)
    else:
        monkeypatch.setenv(USERS, db.user_id)
    assert claim.batch(service.collections).state == "published"
    assert not db.get_item(1).is_read and not service.collections.get_content_item(1).is_read
    monkeypatch.setenv(USERS, db.user_id)
    assert http.post(path + "/rebuild").status_code == 202
    _finish(db)
    assert not db.get_item(1).is_read and not service.collections.get_content_item(1).is_read
    assert service.register(feed, dict(ARTICLE, guid="fresh", url="https://example.org/new"), monitor_uid=None)
    _finish(db)
    assert db.get_item(2).is_read and service.collections.get_content_item(2).is_read


@pytest.mark.parametrize("change", ["manual", "disconnect", "undo", "rollout"])
def test_reading_item_attribution_tracks_only_live_decisions(
    db: WatchlistsDatabase,
    clients: tuple[TestClient, TestClient],
    registry: tuple,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Collections detail and list show only this owner's live, verified automatic contributions."""
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
    from tldw_Server_API.app.api.v1.endpoints import items, reading
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    http, _ = clients
    service, feed = registry
    service.collections.upsert_content_item(
        origin="reading",
        url=ARTICLE["url"],
        canonical_url=ARTICLE["url"],
        domain=None,
        title="Saved Article",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
    )
    uid = http.post(FOLDERS, json=AUTO).json()["uid"]
    _finish(db)
    service.register(feed, ARTICLE, monitor_uid=None)
    _finish(db)
    history = FOLDERS + "/" + uid + "/filing"
    batch = http.get(history).json()[0]["uid"]
    app = FastAPI()
    app.include_router(reading.router, prefix="/api/v1")
    app.include_router(items.router, prefix="/api/v1")
    app.dependency_overrides[items.get_media_db_for_user] = lambda: None
    app.dependency_overrides[items.get_collections_db_for_user] = lambda: service.collections
    app.dependency_overrides[get_request_user] = lambda: User(id=124, username="reader", is_active=True)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda owner: service.collections))
    path = "/api/v1/reading/items"
    with TestClient(app) as reader:
        expected = [{"folder_uid": uid, "folder_name": AUTO["name"], "batch_uid": batch}]
        assert reader.get("/api/v1/items").json()["items"][0]["automatic_filings"] == expected
        assert reader.get("/api/v1/items/1").json()["automatic_filings"] == expected
        detail = reader.get(path + "/1")
        assert detail.status_code == 200, detail.text
        assert detail.json()["automatic_filings"] == expected
        assert reader.get(path).json()["items"][0]["automatic_filings"] == expected
        if change == "manual":
            service.collections.update_content_item(1, clear_read_at=True)
        elif change == "disconnect":
            db.update_item_flags(1, status="ignored")
        elif change == "undo":
            assert http.post(history + "/" + batch + "/undo").status_code == 200
        else:
            monkeypatch.delenv(USERS)
        assert reader.get(path + "/1").json()["automatic_filings"] == []
        assert reader.get("/api/v1/items/1").json()["automatic_filings"] == []
