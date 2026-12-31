"""Authenticated Smart Folder reader, scan and selection boundaries."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, Scope
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import FolderSelectionRequest, ReadCommand
from tldw_Server_API.app.core.DB_Management import smart_folder_jobs
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import folder_scan
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add, _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft, _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store
from tldw_Server_API.tests.Watchlists.test_reader_identity import _entry, _job, _source
from tldw_Server_API.tests.Watchlists.test_reader_sync import three_copies

pytestmark = pytest.mark.integration
BASE = "/api/v1/watchlists"
FOLDERS = BASE + "/smart-folders"
USERS = "WATCHLISTS_SMART_FOLDER_USERS"


@pytest.fixture()
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WatchlistsDatabase:
    """Cut over only isolated test owners, with a private Jobs queue."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv(USERS, "124, 125")
    database = WatchlistsDatabase(124, backend=_store(tmp_path / "reader.db"))
    backfill_reader(database, limit=1)
    return database


@pytest.fixture()
def clients(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, TestClient]]:
    """Authenticate two owners sharing one physical store."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    def client(owner: WatchlistsDatabase) -> TestClient:
        app = FastAPI()
        app.include_router(watchlists.router, prefix="/api/v1")
        collections = CollectionsDatabase.from_backend(owner.user_id, owner.backend)
        app.dependency_overrides[get_request_user] = lambda: User(
            id=int(owner.user_id), username="test", is_active=True
        )
        app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
        app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: owner
        app.dependency_overrides[watchlists.get_collections_db_for_user] = lambda: collections
        return TestClient(app)

    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    other = WatchlistsDatabase(125, backend=db.backend)
    backfill_reader(other, limit=1)
    with client(db) as http, client(other) as foreign:
        yield http, foreign


def _publish(db: WatchlistsDatabase, uid: UUID) -> None:
    """Complete the scan independently of the test server lifespan."""
    scanner = FolderScanner(db)
    request = _request(FolderService(db).get(uid), "rebuild")
    scanner.scan(request, None, 200)
    assert scanner.publish(request.scan_uid)


def _selection(uid: UUID, **values: Any) -> dict[str, Any]:
    """Select a server-resolved set across monitors."""
    return {
        "folder_uid": str(uid),
        "origin": "folder",
        "action": "read",
        "selection": "folder",
        "revision": 1,
        **values,
    }


def _command(uid: UUID, snapshot: dict[str, Any], action: str = "read") -> dict[str, str]:
    """Confirm without echoing a single target."""
    return {
        "folder_uid": str(uid),
        "action": action,
        "selection_id": snapshot["selection_id"],
        "operation_id": str(uuid4()),
    }


def test_cross_monitor_selection_is_owner_scoped(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]
) -> None:
    """Two separate monitors and one push can be read together without a Watchlist ID."""
    http, other = clients
    for label in ("a", "b"):
        source = _source(db, label)
        _entry(db, source, _job(db, source))
    _add(db, _source(db, "push"), "Article from push")
    draft = FolderDraft(name="Articles", scope=Scope(mode="all"), rule=_rule("article"), grouping="separate")
    folder = FolderService(db).save(draft, None)
    _publish(db, folder.uid)
    response = http.get(f"{FOLDERS}/{folder.uid}/items")
    assert response.status_code == 200, response.text
    page = response.json()
    assert len(page["groups"]) == 3
    assert page["unread"] == 3
    assert {g["representative"]["source_name"] for g in page["groups"]} == {"a", "b", "push"}
    selection = http.post(BASE + "/read-selections", json=_selection(folder.uid)).json()
    assert selection["entry_count"] == 3
    assert {feed["name"] for feed in selection["feeds"]} == {"a", "b", "push"}
    command = _command(folder.uid, selection)
    other_user_response = other.post(BASE + "/read-actions", json=command)
    assert other_user_response.status_code == 404
    result = http.post(BASE + "/read-actions", json=command).json()
    changed = len(result["changed"])
    assert changed == 3
    assert len(result["skipped"]) == 3
    assert http.post(BASE + "/read-actions", json=command).json() == result
    assert http.get(FOLDERS).json()["folders"][0]["unread"] == 0
    assert not any(db.get_item(i).reviewed for i in range(1, 4))


def _topic(db: WatchlistsDatabase) -> UUID:
    """Publish three distinct entries in newest-first order."""
    source = _source(db, "physics")
    for title in ("Physics one", "Physics two", "Physics three"):
        _add(db, source, title)
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    _publish(db, folder.uid)
    return folder.uid


def test_capabilities_and_selectors(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Readiness and allowlisting are both required. A removed selector cannot broaden scope."""
    http, other = clients
    source = _source(db, "feed")
    group = db.create_group("Group", None, None)
    watchlist = db.get_watchlist(db.list_source_watchlist_ids(source.id)[0])
    draft = _draft(Scope(source_uids=[source.uid])).model_dump(mode="json")
    capabilities = http.get(FOLDERS + "/capabilities").json()
    assert capabilities == {
        "enabled": True,
        "reader_ready": True,
        "filing": True,
        "independent": True,
        "semantic": True,
        "unavailable_fields": ["author", "categories", "language"],
    }
    selectors = http.get(FOLDERS + "/selectors").json()
    for kind, record in (("watchlists", watchlist), ("sources", source), ("groups", group)):
        assert {"id": record.id, "uid": record.uid, "name": record.name} in selectors[kind]
    assert not other.get(FOLDERS + "/selectors").json()["sources"]
    assert other.post(FOLDERS, json=draft).status_code == 404
    assert other.post(FOLDERS + "/preview", json=draft).status_code == 404
    invalid = {**draft, "scope": {"mode": "all", "source_uids": [source.uid]}}
    assert http.post(FOLDERS, json=invalid).status_code == 422
    unsupported = {**draft, "rule": {**draft["rule"], "field": "author"}}
    assert "author" in http.post(FOLDERS, json=unsupported).text
    for denied in ({"grouping": "similar"}, {"semantic": True}):
        assert http.post(FOLDERS, json={**draft, **denied}).status_code == 422
        assert http.post(FOLDERS + "/preview", json={**draft, **denied}).status_code == 422
    uid = _topic(db)
    snapshot = http.post(BASE + "/read-selections", json=_selection(uid)).json()
    monkeypatch.delenv(USERS)
    assert not http.get(FOLDERS + "/capabilities").json()["enabled"]
    assert http.post(FOLDERS, json=draft).status_code == 404
    assert http.get(FOLDERS).status_code == 404
    assert http.post(BASE + "/read-selections", json=_selection(uid)).status_code == 404
    assert http.post(BASE + "/read-actions", json=_command(uid, snapshot)).status_code == 404
    monkeypatch.setenv(USERS, "124")
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.folders.folder_reader_ready", lambda db: False)
    assert not http.get(FOLDERS + "/capabilities").json()["enabled"]
    assert http.get(FOLDERS).status_code == 409


def test_optimistic_crud_and_private_operations(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """Never delete originals, cancel work on a stale edit or expose the worker's private request."""
    http, other = clients
    entry = _add(db, _source(db, "private"))
    draft = _draft(Scope(mode="all")).model_dump(mode="json")
    created = http.post(FOLDERS, json=draft)
    assert created.status_code == 201, created.text
    folder = created.json()
    path = FOLDERS + "/" + folder["uid"]
    assert folder["grouping"] == "exact" and folder["revision"] == 1
    assert not folder["health"]["complete"]
    assert other.get(path).status_code == 404
    assert other.get(FOLDERS).json()["folders"] == []
    assert http.get(path).json() == folder
    op = FOLDERS + "/operations/" + folder["operation_uid"]
    public = http.get(op).json()
    assert public["state"] == "queued"
    assert not {"job_uid", "lease_id", "request", "payload", "draft"}.intersection(public)
    assert other.get(op).status_code == 404
    assert other.post(op + "/cancel").status_code == 404
    assert other.post(op + "/retry").status_code == 404
    assert http.post(op + "/cancel").status_code == 202
    assert http.get(path).json()["health"]["retryable"]
    retried = http.post(op + "/retry")
    assert retried.status_code == 202 and retried.json()["operation_uid"] != folder["operation_uid"]
    assert http.post(path + "/rebuild").status_code == 202
    edit = {**draft, "name": "New name", "grouping": "none"}
    saved = http.patch(path + "?expected_revision=1", json=edit).json()
    assert saved["revision"] == 2 and saved["grouping"] == "separate"
    assert http.patch(path + "?expected_revision=1", json=edit).status_code == 409
    assert http.delete(path + "?expected_revision=1").status_code == 409
    jobs = FolderJobs(db)
    job_uid = jobs.latest(UUID(folder["uid"]))["job_uid"]
    assert jobs.manager.get_job_by_uuid(job_uid)["status"] == "queued"
    assert http.delete(path + "?expected_revision=2").status_code == 204
    assert jobs.manager.get_job_by_uuid(job_uid)["status"] == "cancelled"
    assert http.get(path).status_code == 404
    assert http.get(op).status_code == 404
    assert db.get_item(entry.id).uid == entry.uid


def test_sample_specific_article_and_full_diff(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """A cheap test is independent of the full, asynchronous request."""
    http, other = clients
    source = _source(db, "test-topic")
    article = _add(db, source, "Physics here")
    _add(db, source, "Biology")
    draft = _draft(Scope(mode="all")).model_dump(mode="json")
    test = FOLDERS + f"/preview?entry_uid={article.uid}"
    assert other.post(test, json=draft).status_code == 404
    sample = http.post(test, json=draft)
    assert sample.status_code == 200, sample.text
    body = sample.json()
    assert body["operation_uid"] is None and not body["complete"]
    assert body["sample"]["estimated"] and body["sample"]["matched"] == 1
    assert body["articles"][0]["title"] == article.title
    assert body["articles"][0]["reasons"] == body["sample"]["results"][0]["reasons"]
    queue = FolderJobs(db)
    args = {"domain": "smart_folders", "queue": "default", "worker_id": "test", "lease_seconds": 90}
    assert queue.manager.acquire_next_job(**args) is None
    preview = http.post(FOLDERS + "/preview?full=true", json=draft)
    assert preview.status_code == 202, preview.text
    operation_uid = preview.json()["operation_uid"]
    job = queue.manager.acquire_next_job(**args)
    assert job["payload"]["scan_uid"] == operation_uid
    claim = queue.claim(job)
    assert claim.batch(CollectionsDatabase.from_backend(db.user_id, db.backend)).complete
    progress = http.get(FOLDERS + "/operations/" + operation_uid).json()
    assert progress["state"] == "completed"
    diff = progress["preview"]
    assert diff["complete"] and diff["added"] == 1 and diff["processed"] == 2
    assert http.get(FOLDERS).json()["folders"] == []
    assert not db.get_item(article.id).is_read


def test_stable_pages_and_checked_copies(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No evaluator or per-row lookup runs on navigation. A mutation invalidates old observations."""
    http, _ = clients
    uid = _topic(db)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("reader attempted to reevaluate or fetch an individual entry")

    monkeypatch.setattr(folder_scan, "evaluate", unexpected)
    monkeypatch.setattr(db, "get_item", unexpected)
    path = f"{FOLDERS}/{uid}"
    first = http.get(path + "/items?limit=2").json()
    cursor = first["next_cursor"]
    second = http.get(path + "/items?limit=2&cursor=" + cursor).json()
    assert not second["next_cursor"]
    groups = first["groups"] + second["groups"]
    assert [g["representative"]["title"] for g in groups] == ["Physics three", "Physics two", "Physics one"]
    assert all(g["copies"][0]["reasons"] == g["reasons"] and g["reasons"] for g in groups)
    assert http.get(path + "/items?unread_only=true&cursor=" + cursor).status_code == 409
    group = groups[0]
    copies = path + "/groups/" + group["uid"] + "/copies?version="
    assert http.get(copies + group["version"]).json() == group
    assert http.get(copies + "old").status_code == 409
    group_selection = _selection(uid, selection="group", group_uid=group["uid"], group_version=group["version"])
    snapshot = http.post(BASE + "/read-selections", json=group_selection).json()
    assert http.post(BASE + "/read-actions", json=_command(uid, snapshot)).status_code == 200
    assert http.get(copies + group["version"]).status_code == 409
    assert http.get(path + "/items?cursor=" + cursor).status_code == 409
    assert http.post(BASE + "/read-selections", json=group_selection).status_code == 409
    observed = _selection(uid, selection="page", page_token=first["page_token"])
    assert http.post(BASE + "/read-selections", json=observed).status_code == 409
    page = http.get(path + "/items?limit=1&unread_only=true").json()
    assert page["unread"] == 2
    valid = _selection(uid, selection="page", page_token=page["page_token"])
    assert http.post(BASE + "/read-selections", json=valid).json()["entry_count"] == 1
    filtered = _selection(uid, selection="filtered", unread_only=True)
    assert http.post(BASE + "/read-selections", json=filtered).json()["entry_count"] == 2


def test_explicit_review_and_replay(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """Neither shared URL nor a folder snapshot permits inferred human review."""
    http, _ = clients
    uid = _topic(db)
    item = db.get_item(1)
    for action in ("read_and_review", "review", "unreview"):
        assert http.post(BASE + "/read-selections", json=_selection(uid, action=action)).status_code == 422
    for bad in ({"ids": [item.uid]}, {"selection": "entry", "ids": []}, {"expanded_ids": [item.uid]}):
        assert http.post(BASE + "/read-selections", json=_selection(uid, **bad)).status_code == 422
    missing = _selection(uid, selection="entry", ids=[str(uuid4())])
    assert http.post(BASE + "/read-selections", json=missing).status_code == 404
    request = _selection(uid, selection="entry", ids=[item.uid], action="review")
    snapshot = http.post(BASE + "/read-selections", json=request).json()
    command = _command(uid, snapshot, "review")
    assert http.post(BASE + "/read-actions", json={**command, "action": "read_and_review"}).status_code == 409
    assert http.post(BASE + "/read-actions", json={**command, "folder_uid": None}).status_code == 409
    assert http.post(BASE + "/read-actions", json=command).json()["changed"] == [item.uid]
    assert db.get_item(item.id).reviewed and not db.get_item(item.id).is_read
    assert not db.get_item(2).reviewed
    combined = {**request, "action": "read_and_review", "ids": [db.get_item(2).uid]}
    second = http.post(BASE + "/read-selections", json=combined).json()
    applied = http.post(BASE + "/read-actions", json=_command(uid, second, "read_and_review"))
    assert applied.status_code == 200
    assert db.get_item(2).reviewed and db.get_item(2).is_read
    assert not db.get_item(3).reviewed and not db.get_item(3).is_read


def test_changed_membership_invalidates_bulk(db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]) -> None:
    """A newly published match may neither grow nor silently shift an observed selection."""
    http, _ = clients
    uid = _topic(db)
    page = http.get(f"{FOLDERS}/{uid}/items?limit=2").json()
    requests = [
        _selection(uid),
        _selection(uid, selection="filtered", unread_only=True),
        _selection(uid, selection="page", page_token=page["page_token"]),
    ]
    snapshots = [http.post(BASE + "/read-selections", json=req).json() for req in requests]
    _add(db, _source(db, "late"), "Physics four")
    _publish(db, uid)
    assert http.post(BASE + "/read-selections", json=requests[-1]).status_code == 409
    for snapshot in snapshots:
        assert http.post(BASE + "/read-actions", json=_command(uid, snapshot)).status_code == 409
    assert http.get(FOLDERS).json()["folders"][0]["unread"] == 4


@pytest.mark.parametrize("shared", [False, True])
def test_filtered_decision_cannot_echo(
    db: WatchlistsDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    """Rechecking a handoff after its own Unread filter changed never reaches unrelated C."""
    collections = CollectionsDatabase.from_backend(
        db.user_id, db.backend if shared else _store(tmp_path / "articles.db")
    )
    _, _, ids, article = three_copies(db, collections, monkeypatch)
    scope = Scope(source_uids=[db.get_item(i).source_uid for i in (1, 2)])
    folder = FolderService(db).save(FolderDraft(name="A and B", scope=scope, rule=_rule("article")), None)
    _publish(db, folder.uid)
    sync = ReadingSync(db, collections)
    request = FolderSelectionRequest.model_validate(_selection(folder.uid, selection="filtered", unread_only=True))
    frozen = sync.freeze_folder(request)
    assert set(frozen.target_uids) == set(ids[:2])
    assert not frozen.intent.explicit_ids
    command = ReadCommand(folder_uid=folder.uid, selection_id=frozen.selection_id, operation_id=uuid4(), action="read")
    if not shared:

        def unavailable(*args: Any, **kwargs: Any) -> None:
            raise OSError("temporary store outage")

        with monkeypatch.context() as patch:
            patch.setattr(collections, "apply_article_read", unavailable)
            deferred = sync.apply(command)
            assert deferred.pending == (UUID(article.uid),)
            assert set(deferred.changed) == set(ids[:2])
        assert sync.retry_pending(1) == 1
    result = sync.apply(command)
    assert not result.pending and not result.skipped
    assert [db.get_item(i).is_read for i in (1, 2, 3)] == [True, True, False]
    assert collections.get_content_item(article.id).read_version == 1


def test_health_tracks_scope_rebuild_across_incrementals(db: WatchlistsDatabase) -> None:
    """Partial delivery work cannot certify a new scope, including after rebuild failure."""
    a, b = _source(db, "original"), _source(db, "added")
    first = _add(db, a)
    _add(db, b)
    group = db.create_group("Growing", None, None)
    db.set_source_groups(a.id, [group.id])
    service = FolderService(db)
    folder = service.save(_draft(Scope(group_uids=[group.uid])), None)
    jobs = FolderJobs(db)
    initial = jobs.claim(_take(jobs.manager, "initial"))
    assert initial.batch().state == "ready"
    assert initial.batch().state == "published"
    assert service.summary(folder.uid).health.complete
    db.set_source_groups(b.id, [group.id])
    replacement = jobs.claim(_take(jobs.manager, "replacement"))
    request = _request(service.get(folder.uid), "incremental", first)
    jobs.enqueue(request)
    targeted = jobs.claim(_take(jobs.manager, "targeted"))
    assert targeted.batch().state == "ready"
    assert targeted.batch().state == "published"
    summary = service.list().folders[0]
    assert not summary.health.complete and summary.health.state == "running"
    assert summary.operation_uid == replacement.request.scan_uid
    replacement.fail("scan_failed")
    failed = service.summary(folder.uid)
    assert not failed.health.complete and failed.health.retryable
    assert failed.operation_uid == replacement.request.scan_uid
    assert service.page(folder.uid, None, False, 1).health == failed.health
    jobs.retry(replacement.request.scan_uid)
    retry = jobs.claim(_take(jobs.manager, "retry"))
    assert retry.batch().state == "ready"
    assert retry.batch().state == "published"
    recovered = service.summary(folder.uid)
    assert recovered.health.complete and recovered.unread == 1
    [grouped] = service.page(folder.uid, None, False, 1).groups
    assert {str(copy.source_uid) for copy in grouped.copies} == {a.uid, b.uid}


@pytest.mark.parametrize(
    "history",
    [
        {"mode": "future"},
        {"mode": "range", "start": "2000-01-01T00:00:00Z", "end": "2000-01-02T00:00:00Z"},
    ],
)
def test_history_excludes_sample_labels(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient], history: dict[str, str]
) -> None:
    """The article labels must describe the sample results only."""
    article = _add(db, _source(db, "past"))
    draft = _draft(Scope(mode="all")).model_dump(mode="json")
    response = clients[0].post(f"{FOLDERS}/preview?entry_uid={article.uid}", json={**draft, "history": history})
    assert response.status_code == 200
    assert response.json()["sample"]["results"] == []
    assert response.json()["articles"] == []


def test_enrichment_invalidates_visible_evidence(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]
) -> None:
    """Changing summary metadata invalidates a group's version and frozen actions before another scan."""
    http, _ = clients
    uid = _topic(db)
    path = f"{FOLDERS}/{uid}"
    group = http.get(path + "/items").json()["groups"][0]
    snapshot = http.post(BASE + "/read-selections", json=_selection(uid)).json()
    with db.transaction() as conn:
        DeliveryRepository(db, conn).enrich(group["representative"]["uid"], {"summary": "New text"})
    changed = http.get(path + "/items").json()["groups"][0]
    assert changed["representative"]["summary"] == "New text"
    assert http.post(BASE + "/read-actions", json=_command(uid, snapshot)).status_code == 409
    assert changed["representative"]["stale"] and changed["version"] != group["version"]
    assert http.get(path + "/groups/" + group["uid"] + "/copies?version=" + group["version"]).status_code == 409
    _publish(db, uid)
    assert not http.get(path + "/items").json()["groups"][0]["representative"]["stale"]


def test_review_invalidates_observed_page_cursor(
    db: WatchlistsDatabase, clients: tuple[TestClient, TestClient]
) -> None:
    """The cursor must check decisions even when review did not change the unread count."""
    http, _ = clients
    uid = _topic(db)
    path = f"{FOLDERS}/{uid}/items"
    page = http.get(path + "?limit=1").json()
    reviewed = _selection(uid, selection="entry", action="review", ids=[page["groups"][0]["representative"]["uid"]])
    frozen = http.post(BASE + "/read-selections", json=reviewed).json()
    assert http.post(BASE + "/read-actions", json=_command(uid, frozen, "review")).status_code == 200
    assert http.get(path + "?cursor=" + page["next_cursor"]).status_code == 409


@pytest.mark.parametrize("size", [1, 2])
def test_incremental_failure_retires_only_after_all_targets_are_covered(db: WatchlistsDatabase, size: int) -> None:
    """One or several new input versions can cover an old failed batch, without hiding a gap."""
    feed = _source(db, "topic")
    entries = [_add(db, feed, f"Physics {i}") for i in range(size)]
    service = FolderService(db)
    folder = service.save(_draft(Scope(mode="all")), None)
    jobs = FolderJobs(db)
    initial = jobs.claim(_take(jobs.manager, "initial"))
    assert initial.batch().state == "ready"
    assert initial.batch().state == "published"
    failed = _request(folder, "incremental", *entries)
    jobs.enqueue(failed)
    jobs.claim(_take(jobs.manager, "failed")).fail("scan_failed")
    assert service.summary(folder.uid).health.state == "failed"
    for index, entry in enumerate(entries):
        with db.transaction() as conn:
            DeliveryRepository(db, conn).enrich(entry.uid, {"summary": "enrichment"})
        request = _request(folder, "incremental", entry)
        jobs.enqueue(request)
        repair = jobs.claim(_take(jobs.manager, f"repair-{index}"))
        assert repair.batch().state == "ready"
        assert repair.batch().state == "published"
        current = service.list().folders[0]
        if index + 1 < size:
            assert not current.health.complete
            assert current.operation_uid == failed.scan_uid
    assert current.health.complete
    assert current.operation_uid == request.scan_uid
    assert not current.health.retryable and current.unread == size
    assert jobs.operation(failed.scan_uid)["state"] == "failed"


def test_upgrade_preserves_only_outstanding_incremental_targets(
    db: WatchlistsDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing partial repair must survive the upgrade without losing its residual failure."""
    upgrade = smart_folder_jobs._begin_upgrade

    def legacy(backend: Any, conn: Any, component: str) -> int | None:
        return None if component == "smart_folder_coverage" else upgrade(backend, conn, component)

    with monkeypatch.context() as patch:
        # Run a prior outbox without the new coverage projection.
        patch.setattr(smart_folder_jobs, "_begin_upgrade", legacy)
        patch.setattr(smart_folder_jobs, "_track_targets", lambda *args: None)
        patch.setattr(smart_folder_jobs, "cover_targets", lambda *args: None)
        prior = WatchlistsDatabase(db.user_id, backend=_store(tmp_path / "upgrade.db"))
        backfill_reader(prior, limit=1)
        feed = _source(prior, "upgrade")
        a, b = (_add(prior, feed, title) for title in ("Physics A", "Physics B"))
        service = FolderService(prior)
        folder = service.save(_draft(Scope(mode="all")), None)
        jobs = FolderJobs(prior)
        build = jobs.claim(_take(jobs.manager, "before"))
        assert build.batch().state == "ready"
        assert build.batch().state == "published"
        jobs.enqueue(_request(folder, "incremental", a, b))
        jobs.claim(_take(jobs.manager, "failed")).fail("scan_failed")
        jobs.enqueue(_request(folder, "incremental", a))
        partial = jobs.claim(_take(jobs.manager, "partial"))
        assert partial.batch().state == "ready"
        assert partial.batch().state == "published"
    with prior.transaction() as conn:
        smart_folder_jobs.install_folder_jobs(prior.backend, conn)
    assert service.summary(folder.uid).health.state == "failed"
    jobs.enqueue(_request(folder, "incremental", b))
    final = jobs.claim(_take(jobs.manager, "after"))
    assert final.batch().state == "ready"
    assert final.batch().state == "published"
    assert service.summary(folder.uid).health.complete
