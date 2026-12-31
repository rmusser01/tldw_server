"""Frozen, single-hop reading across owner-bound Collections and source occurrences."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import delivery
from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
from tldw_Server_API.app.core.Watchlists.reading_sync import ReaderConflict, ReadingSync
from tldw_Server_API.tests.Watchlists.test_reader_delivery import ARTICLE, _feed, _store

pytestmark = pytest.mark.unit


@pytest.fixture(params=["shared", "separate"])
def stores(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Deliver three verified occurrences sharing a single article, without provider calls."""
    db = WatchlistsDatabase(124, backend=_store(tmp_path / "watch.db"))
    backend = db.backend if request.param == "shared" else _store(tmp_path / "articles.db")
    collections = CollectionsDatabase.from_backend(db.user_id, backend)
    return three_copies(db, collections, monkeypatch)


def three_copies(db: WatchlistsDatabase, collections: CollectionsDatabase, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Use the same production deliveries for SQLite and PostgreSQL scenarios."""
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    service = delivery.DeliveryService(db, collections)
    assert service.migrate()
    ids = [service.register(UUID(_feed(db, name).uid), ARTICLE, monitor_uid=None) for name in "ABC"]
    assert all(ids)
    articles, total = collections.list_content_items()
    assert total == 1
    return db, collections, ids, articles[0]


def test_shared_collections_article_does_not_echo(stores: tuple) -> None:
    """A mirrored write to the article must never expand a two-feed decision to C."""
    db, collections, ids, article = stores

    sync = ReadingSync(db, collections)
    read = SelectionIntent(action="read", origin="source")
    sync.apply_linked(sync.freeze(read, ids[:2]), True, uuid4())
    source_reads = [db.get_item(i).is_read for i in (1, 2, 3)]
    collections_writes = collections.get_content_item(article.id).read_version
    assert source_reads == [True, True, False]
    assert collections_writes == 1

    unread = SelectionIntent(action="unread", origin="collections")
    sync.apply_linked(sync.freeze(unread, [UUID(article.uid)]), False, uuid4())
    source_reads = [db.get_item(i).is_read for i in (1, 2, 3)]
    assert source_reads == [False, False, False]
    sync.set_preference("watchlists_only", sync.preference().version)
    before = collections.get_content_item(article.id).read_version
    sync.apply_linked(sync.freeze(read, ids[:2]), True, uuid4())
    collections_writes = collections.get_content_item(article.id).read_version - before
    assert collections_writes == 0


@pytest.fixture
def client(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Use real routes with an authenticated test user and only the isolated stores."""
    from tldw_Server_API.app.api.v1.API_Deps import auth_deps
    from tldw_Server_API.app.api.v1.endpoints import items, reading, watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    db, collections, _, _ = stores
    app = FastAPI()
    for router in (items.router, reading.router, watchlists.router):
        app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=int(db.user_id), username="reader", is_active=True)
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
    app.dependency_overrides[items.get_collections_db_for_user] = lambda: collections
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    app.dependency_overrides[items.get_media_db_for_user] = lambda: None
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda user_id: db))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: collections))
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", AsyncMock())
    monkeypatch.setattr(watchlists, "record_watchlist_item_updated", Mock())
    monkeypatch.setattr(reading, "record_reading_item_updated", Mock())
    monkeypatch.setattr(reading, "record_reading_item_saved", Mock())
    monkeypatch.setattr(reading, "record_reading_item_archived", Mock())
    with TestClient(app) as http:
        yield http


@pytest.mark.integration
def test_reading_preference_requires_cutover(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unready owner may inspect the mode but cannot change propagation."""
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.reading_sync.reader_ready", lambda *a, **kw: False)
    path = "/api/v1/watchlists/reading-sync"
    assert client.get(path).json()["reader_ready"] is False
    assert client.put(path, json={"mode": "watchlists_only", "version": 0}).status_code == 409
    assert client.get(path).json()["version"] == 0


@pytest.mark.integration
@pytest.mark.parametrize("unified", [True, False])
def test_detail_archive_restore_and_same_value(stores: tuple, client: TestClient, unified: bool) -> None:
    """Archive is placement only and a same-value decision still reaches each verified copy."""
    db, collections, _, article = stores
    settings = "/api/v1/watchlists/reading-sync"
    detail = f"/api/v1/reading/items/{article.id}"
    initial = client.get(settings)
    assert initial.json() == {"mode": "unified", "version": 0, "reader_ready": True}
    if not unified:
        change = {"mode": "watchlists_only", "version": 0}
        assert client.put(settings, json=change).json()["version"] == 1
        assert client.put(settings, json=change).status_code == 409
    body = {"status": "read", "favorite": True, "tags": ["research"], "notes": "keep"}
    response = client.patch(detail, json=body)
    if unified:
        assert response.status_code == 409, response.text
        preview = response.json()["detail"]
        assert preview["entry_count"] == 3 and preview["article_count"] == 1
        assert {feed["name"] for feed in preview["feeds"]} == {"A", "B", "C"}
        assert not collections.get_content_item(article.id).is_read
        body["selection_id"] = preview["selection_id"]
        response = client.patch(detail, json=body)
    assert response.status_code == 200, response.text
    current = response.json()
    assert current["is_read"] and current["read_version"] == 1
    assert [db.get_item(i).is_read for i in (1, 2, 3)] == [unified] * 3
    assert not any(db.get_item(i).reviewed for i in (1, 2, 3))
    versions = [db.get_item(i).read_version for i in (1, 2, 3)]
    assert client.delete(detail).json()["status"] == "archived"
    restored = client.patch(detail, json={"status": "saved"}).json()
    assert restored["read_at"] == current["read_at"] and restored["read_version"] == 1
    assert [db.get_item(i).read_version for i in (1, 2, 3)] == versions
    same = client.patch(detail, json={"is_read": True})
    if unified:
        same = client.patch(detail, json={"is_read": True, "selection_id": same.json()["detail"]["selection_id"]})
    updated = same.json()
    assert updated["read_version"] == 2 and updated["status"] == "saved"
    assert updated["favorite"] and updated["tags"] == ["research"] and updated["notes"] == "keep"
    assert (db.get_item(1).read_version > versions[0]) == unified
    assert client.get(detail).json()["is_read"]
    item = client.get(f"/api/v1/items/{article.id}").json()
    assert item["uid"] == article.uid and item["is_read"] and item["read_version"] == 2


@pytest.mark.integration
def test_selections_legacy_flags_and_bulk_alias(stores: tuple, client: TestClient) -> None:
    """Exercise the frozen API and both legacy update shapes with concurrency checks."""
    db, collections, ids, article = stores
    base = "/api/v1/watchlists"
    payload = {"origin": "source", "action": "read_and_review", "ids": [str(ids[0])]}
    selection = client.post(base + "/read-selections", json=payload)
    assert selection.status_code == 200, selection.text
    assert selection.json()["entry_count"] == selection.json()["article_count"] == 1
    command = {
        "selection_id": selection.json()["selection_id"],
        "operation_id": str(uuid4()),
        "action": "read_and_review",
    }
    assert client.post(base + "/read-actions", json={**command, "ids": []}).status_code == 422
    result = client.post(base + "/read-actions", json=command)
    assert result.status_code == 200, result.text
    assert client.post(base + "/read-actions", json=command).json() == result.json()
    assert db.get_item(1).reviewed and not db.get_item(2).reviewed
    assert collections.get_content_item(article.id).read_version == 1
    read = client.patch(base + "/items/2", json={"is_read": True})
    assert read.status_code == 409
    read = client.patch(base + "/items/2", json={"is_read": True, "uid": str(ids[1]), "read_version": 0})
    assert read.status_code == 200, read.text
    assert article.uid in read.json()["read_result"]["unchanged"]
    assert collections.get_content_item(article.id).read_version == 2
    scope = db.create_watchlist(name="selection")
    db.add_source_to_watchlist(scope.id, db.get_item(3).source_id)
    batch = {"watchlist_id": scope.id, "item_ids": [3], "is_read": True}
    assert client.post(base + "/items/batch-update", json=batch).status_code == 409
    batch["versions"] = {"3": {"uid": str(ids[2]), "read_version": 0}}
    flagged = client.post(base + "/items/batch-update", json=batch)
    assert flagged.status_code == 200, flagged.text
    assert flagged.json()["changed_ids"] == [3]
    assert collections.get_content_item(article.id).read_version == 3
    bulk = {"item_ids": [article.id, article.id], "action": "unread"}
    challenge = client.post("/api/v1/reading/items/bulk", json=bulk)
    assert challenge.status_code == 409
    bulk["selection_id"] = challenge.json()["detail"]["selection_id"]
    unmarked = client.post("/api/v1/items/bulk", json=bulk)
    assert unmarked.status_code == 200, unmarked.text
    assert collections.get_content_item(article.id).read_at is None
    assert [db.get_item(i).is_read for i in (1, 2, 3)] == [False, False, False]
    assert db.get_item(1).reviewed


def test_unlinked_ambiguous_and_deleted_counterparts(stores: tuple) -> None:
    """Neither common URLs nor the latest metadata may substitute for an ingestion link."""
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    db.backend.execute("DELETE FROM reader_delivery_links WHERE entry_uid=?", (str(ids[0]),))
    db.backend.execute("UPDATE scraped_items SET url=? WHERE uid=?", ("https://other.example/", str(ids[1])))
    read = SelectionIntent(origin="source", action="read")
    selection = sync.freeze(read, ids[:2])
    assert set(selection.skipped) == set(ids[:2])
    sync.apply_linked(selection, True, uuid4())
    assert not collections.get_content_item(article.id).is_read
    direct = sync.freeze(SelectionIntent(origin="collections", action="read"), [UUID(article.uid)])
    assert direct.target_uids == (ids[2],)
    collections.backend.execute("UPDATE content_items SET url=? WHERE uid=?", ("https://other.example/", article.uid))
    assert sync.freeze(read, ids).skipped == tuple(ids)
    collections.delete_content_item(article.id)
    result = sync.apply_linked(sync.freeze(read, ids), True, uuid4())
    assert len(result.skipped) == 3 and collections.list_content_items()[1] == 0


@pytest.mark.parametrize("change", ["preference", "link", "source", "counterpart", "deleted", "another_owner"])
def test_stale_and_foreign_selections(stores: tuple, change: str) -> None:
    """Every participating version and owner must still match before either commit."""
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    read = SelectionIntent(origin="source", action="read")
    snapshot = sync.freeze(read, ids[:2])
    if change == "another_owner":
        foreign = WatchlistsDatabase(125, backend=db.backend)
        other = CollectionsDatabase.from_backend(foreign.user_id, collections.backend)
        with pytest.raises(KeyError):
            ReadingSync(db, other)
        with pytest.raises(KeyError):
            ReadingSync(foreign, other).apply_linked(snapshot, True, uuid4())
        with pytest.raises(KeyError):
            ReadingSync(foreign, other).freeze(
                SelectionIntent(origin="collections", action="read"), [UUID(article.uid)]
            )
        return
    if change == "preference":
        sync.set_preference("watchlists_only", 0)
        sync.set_preference("unified", 1)
    elif change == "link":
        db.backend.execute("UPDATE reader_delivery_links SET version=version+1 WHERE entry_uid=?", (str(ids[0]),))
    elif change == "source":
        db.update_item_flags(1, is_read=False)
    elif change == "counterpart":
        sync.update_articles(
            [article.id],
            False,
            selection_id=sync.freeze(
                SelectionIntent(origin="collections", action="unread"), [UUID(article.uid)]
            ).selection_id,
        )
    else:
        collections.delete_content_item(article.id)
    with pytest.raises(ReaderConflict):
        sync.apply_linked(snapshot, True, uuid4())
    assert not any(db.get_item(i).is_read for i in (1, 2, 3))


def test_concurrent_manual_decisions_only_one_commits(stores: tuple) -> None:
    """A newer manual read version wins even when both booleans were identical."""
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    snapshots = [sync.freeze(SelectionIntent(origin="source", action=action), ids[:2]) for action in ("read", "unread")]

    def decide(idx: int) -> bool:
        try:
            sync.apply_linked(snapshots[idx], idx == 0, uuid4())
            return True
        except ReaderConflict:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(decide, [0, 1])) == 1
    assert collections.get_content_item(article.id).read_version == 1
    assert db.get_item(1).is_read == db.get_item(2).is_read == collections.get_content_item(article.id).is_read


@pytest.mark.parametrize("stores", ["shared"], indirect=True)
def test_shared_target_failure_rolls_back_everything(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failure of either side in the same backend must not certify a partial action."""
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(action="read_and_review", origin="source"), ids)
    op = uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", Mock(side_effect=OSError("unavailable")))
        with pytest.raises(OSError):
            sync.apply_linked(snapshot, True, op)
    assert not db.get_item(1).is_read and not db.get_item(1).reviewed
    assert not collections.get_content_item(article.id).is_read
    assert sync.retry_pending(1) == 0
    assert len(sync.apply_linked(snapshot, True, op).changed) == 4


@pytest.mark.parametrize("stores", ["separate"], indirect=True)
@pytest.mark.parametrize("late", ["retry", "review_only", "preference", "new_manual", "unlinked", "deleted"])
def test_failed_second_store_and_late_recovery(stores: tuple, monkeypatch: pytest.MonkeyPatch, late: str) -> None:
    """A delayed handoff cannot beat an intervening choice or recreate a target."""
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(action="read", origin="source"), ids[:2])
    op = uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", Mock(side_effect=OSError("offline")))
        pending = sync.apply_linked(snapshot, True, op)
    assert pending.pending == (UUID(article.uid),)
    assert db.get_item(1).is_read and not collections.get_content_item(article.id).is_read
    if late == "preference":
        sync.set_preference("watchlists_only", 0)
        sync.set_preference("unified", 1)
    elif late == "review_only":
        db.update_item_flags(1, reviewed=True)
    elif late == "new_manual":
        db.update_item_flags(1, is_read=False)
    elif late == "unlinked":
        db.backend.execute("DELETE FROM reader_delivery_links WHERE entry_uid=?", (str(ids[0]),))
    elif late == "deleted":
        collections.delete_content_item(article.id)
    restarted = ReadingSync(db, collections)
    assert restarted.retry_pending(0) == 0
    assert restarted.retry_pending(1) == 1
    assert restarted.retry_pending(1) == 0
    replay = restarted.apply_linked(snapshot, True, op)
    assert not replay.pending
    if late in {"retry", "review_only"}:
        assert collections.get_content_item(article.id).read_version == 1
    else:
        assert replay.skipped == (UUID(article.uid),)
        if late == "deleted":
            assert collections.list_content_items()[1] == 0
        else:
            assert not collections.get_content_item(article.id).is_read


@pytest.mark.asyncio
@pytest.mark.parametrize("stores", ["separate"], indirect=True)
@pytest.mark.parametrize("direct", [True, False])
async def test_crash_after_origin_recovers_without_ingestion(
    stores: tuple, monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    """Only the reading poller runs. Restart handles either origin and its subsequent retry."""
    import asyncio

    from tldw_Server_API.app.services import reading_sync_recovery as worker

    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    origin = "collections" if direct else "source"
    snapshot = sync.freeze(SelectionIntent(action="read", origin=origin), [UUID(article.uid)] if direct else ids[:2])
    op = uuid4()
    monkeypatch.setattr(sync, "_dispatch", Mock(side_effect=SystemExit()))
    with pytest.raises(SystemExit):
        sync.apply_linked(snapshot, True, op)
    assert collections.get_content_item(article.id).is_read == direct
    assert db.get_item(1).is_read != direct
    # Consent was already confirmed. Restart can be later than the preview deadline.
    from datetime import datetime, timedelta, timezone

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz=timezone.utc):
            return datetime.now(tz) + timedelta(days=1)

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.reading_sync.datetime", Tomorrow)
    stop = asyncio.Event()
    rounds = []

    async def owners() -> AsyncIterator[int]:
        rounds.append(len(rounds))
        if len(rounds) == 3:
            stop.set()
        yield int(db.user_id)

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda user_id: db))
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(lambda user_id: collections))
    await asyncio.wait_for(worker.run_reading_recovery(stop, interval=0.01), timeout=5)
    assert len(rounds) == 3
    assert [db.get_item(i).is_read for i in (1, 2, 3)] == [True, True, direct]
    assert collections.get_content_item(article.id).read_version == 1
    assert db.backend.execute("SELECT COUNT(*) FROM reader_decisions WHERE operation_id=?", (str(op),)).scalar == (
        3 if direct else 2
    )
    assert not ReadingSync(db, collections).apply_linked(snapshot, True, op).pending


@pytest.mark.parametrize("stores", ["separate"], indirect=True)
def test_restart_after_counterpart_commit_uses_receipt(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash between the durable counterpart and acknowledgement does not duplicate reads."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderJournal

    db, collections, _, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(action="read", origin="collections"), [UUID(article.uid)])
    op = uuid4()
    finish = ReaderJournal.finish

    def interrupted(journal: ReaderJournal, *args: Any, **kwargs: Any) -> None:
        if type(journal) is ReaderJournal:
            raise SystemExit
        finish(journal, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ReaderJournal, "finish", interrupted)
        with pytest.raises(SystemExit):
            sync.apply_linked(snapshot, True, op)
    assert db.get_item(1).is_read
    before = db.get_item(1).read_version
    assert sync.retry_pending(1) == 1
    assert db.get_item(1).read_version == before
    assert collections.get_content_item(article.id).read_version == 1


def test_direct_action_during_watchlists_backfill(tmp_path: Path) -> None:
    """Collections remains available before the Watchlists owner is ready."""
    from tldw_Server_API.tests.Collections.test_items_bulk_api import _insert_item

    db = WatchlistsDatabase(221, backend=_store(tmp_path / "legacy.db"))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    item_id = _insert_item(collections, url=ARTICLE["url"], title="Article", status="saved", tags=[])
    sync = ReadingSync(db, collections)
    result = sync.update_articles([item_id], True)
    row = collections.get_content_item(item_id)
    assert result.changed == (UUID(row.uid),)
    assert row.status == "saved" and row.is_read


def test_recovery_uses_reading_route_without_folder_or_digest_workers() -> None:
    """Run independently of folder availability and quiesce via the content worker catalog."""
    from types import SimpleNamespace

    from tldw_Server_API.app.services.lifecycle_worker_specs import ShutdownPhase, WorkerStrategy
    from tldw_Server_API.app.services.startup_content_jobs_pollers import provide_content_jobs_worker_specs

    context = SimpleNamespace(test_mode=False, route_enabled=lambda route: route == "reading")
    spec = next(worker for worker in provide_content_jobs_worker_specs() if worker.name == "reading_sync_recovery_task")
    assert spec.enabled(context)
    assert spec.phase is ShutdownPhase.JOB_POLLER_QUIESCE
    assert spec.strategy is WorkerStrategy.STOP_EVENT_TASK
    context.test_mode = True
    assert not spec.enabled(context)


@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(min_value=1, max_value=3), min_size=1, max_size=15))
def test_input_deduplication_uses_first_explicit_order(
    tmp_path_factory: pytest.TempPathFactory, ids: list[int]
) -> None:
    """Reordering duplicate references must not broaden or duplicate the explicit selection."""
    db = WatchlistsDatabase(124, backend=_store(tmp_path_factory.mktemp("dedup") / "watch.db"))
    collections = CollectionsDatabase.from_backend(db.user_id, db.backend)
    try:
        with pytest.MonkeyPatch.context() as patch:
            _, _, entries, article = three_copies(db, collections, patch)
        sync = ReadingSync(db, collections)
        explicit = [entries[idx - 1] for idx in ids]
        snapshot = sync.freeze(SelectionIntent(action="read", origin="source"), explicit)
        assert snapshot.target_uids == tuple(dict.fromkeys(explicit))
        result = sync.apply_linked(snapshot, True, uuid4())
        assert len(result.changed) == len(set(ids)) + 1
        assert collections.get_content_item(article.id).read_version == 1
        assert [db.get_item(idx).is_read for idx in (1, 2, 3)] == [idx in ids for idx in (1, 2, 3)]
    finally:
        db.backend.get_pool().close_all()


@pytest.mark.parametrize("stores", ["separate"], indirect=True)
def test_busy_sqlite_after_origin_keeps_pending(stores: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unwrapped BEGIN IMMEDIATE error must not hide a successful origin commit."""
    import sqlite3

    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(origin="source", action="read"), ids[:1])
    with monkeypatch.context() as patch:
        patch.setattr(sync, "_dispatch", Mock(side_effect=sqlite3.OperationalError("database is locked")))
        result = sync.apply_linked(snapshot, True, uuid4())
    assert result.pending == (UUID(article.uid),)
    assert db.get_item(1).is_read
    assert sync.retry_pending(1) == 1
    assert collections.get_content_item(article.id).read_version == 1


@pytest.mark.asyncio
async def test_busy_sqlite_owner_does_not_stop_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """A busy first owner cannot suppress other owners or subsequent cycles."""
    import asyncio
    import sqlite3

    from tldw_Server_API.app.services import reading_sync_recovery as worker

    stop = asyncio.Event()
    seen = []

    async def owners() -> AsyncIterator[int]:
        if len(seen) >= 4:
            stop.set()
        yield 1
        yield 2

    def recover(owner: int) -> int:
        seen.append(owner)
        if owner == 1:
            raise sqlite3.OperationalError("database is locked")
        return 1

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    monkeypatch.setattr(worker, "recover_owner", recover)
    await asyncio.wait_for(worker.run_reading_recovery(stop, interval=0.01), timeout=5)
    assert seen == [1, 2, 1, 2]


@pytest.mark.parametrize("stores", ["shared"], indirect=True)
def test_save_alias_confirms_existing_copies(
    stores: tuple, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit saves to an existing verified article require the same consent as PATCH."""
    from tldw_Server_API.app.core.Collections import reading_service

    monkeypatch.setattr(reading_service, "enqueue_embeddings_job_for_item", AsyncMock())
    db, collections, _, article = stores
    collections.update_content_item(article.id, status="archived")
    payload = {"url": article.url, "content": "body", "status": "read"}
    route = "/api/v1/reading/save"
    response = client.post(route, json=payload)
    assert response.status_code == 409
    assert collections.get_content_item(article.id).status == "archived"
    assert not any(db.get_item(i).is_read for i in (1, 2, 3))
    payload["selection_id"] = response.json()["detail"]["selection_id"]
    result = client.post(route, json=payload)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "archived" and result.json()["is_read"]
    assert all(db.get_item(i).is_read for i in (1, 2, 3))


@pytest.mark.parametrize("stores", ["shared"], indirect=True)
def test_operation_requires_original_selection(stores: tuple, client: TestClient) -> None:
    """Refuse an unbound operation ID before the first write, then replay bound retries."""
    _, collections, _, article = stores
    sync = ReadingSync(stores[0], collections)
    sync.set_preference("watchlists_only", 0)
    endpoint = "/api/v1/items/bulk"
    request = {"action": "read", "item_ids": [article.id], "operation_id": str(uuid4())}
    assert client.post(endpoint, json=request).status_code == 409
    assert collections.get_content_item(article.id).read_version == 0
    snapshot = sync.freeze(SelectionIntent(origin="collections", action="read"), [UUID(article.uid)])
    request["selection_id"] = str(snapshot.selection_id)
    first = client.post(endpoint, json=request)
    assert first.status_code == 200
    assert client.post(endpoint, json=request).json() == first.json()
    assert collections.get_content_item(article.id).read_version == 1


def test_save_failure_rolls_back_origin_and_copies(
    stores: tuple, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conflict after the save SQL must leave no read, receipt, tag change or handoff."""
    db, collections, _, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(origin="collections", action="read"), [UUID(article.uid)])
    payload = {
        "url": article.url,
        "content": "body",
        "tags": ["changed"],
        "status": "read",
        "selection_id": str(snapshot.selection_id),
        "operation_id": str(uuid4()),
    }
    save = collections.upsert_content_item

    def fail_after_save(**fields: Any) -> None:
        save(**fields)
        raise ReaderConflict("stale_collection_article")

    with monkeypatch.context() as patch:
        patch.setattr(collections, "upsert_content_item", fail_after_save)
        response = client.post("/api/v1/reading/save", json=payload)
    assert response.status_code == 409, response.text
    row = collections.get_content_item(article.id)
    assert (row.read_version, row.read_at, row.tags) == (0, None, article.tags)
    assert sync.retry_pending(5) == 0
    assert not any(db.get_item(i).is_read for i in (1, 2, 3))
    assert sync.apply_linked(snapshot, True, UUID(payload["operation_id"])).changed
    assert collections.get_content_item(article.id).read_version == 1


def test_new_save_rolls_back_on_read_failure(
    stores: tuple, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new article and its explicit first read must be committed together."""
    _, collections, _, _ = stores
    monkeypatch.setattr(collections, "apply_article_read", Mock(side_effect=ReaderConflict("stale_collection_article")))
    payload = {"url": "https://example.org/new", "content": "new body", "status": "read", "tags": ["new"]}
    response = client.post("/api/v1/reading/save", json=payload)
    assert response.status_code == 409, response.text
    assert collections.get_content_item_by_url(payload["url"]) is None


@pytest.mark.parametrize("stores", ["separate"], indirect=True)
def test_save_dispatch_follows_origin_commit(
    stores: tuple, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second connection sees the whole save before split delivery, even when delivery fails."""
    from tldw_Server_API.app.core.Collections import reading_service

    monkeypatch.setattr(reading_service, "enqueue_embeddings_job_for_item", AsyncMock())
    db, collections, ids, article = stores
    sync = ReadingSync(db, collections)
    snapshot = sync.freeze(SelectionIntent(origin="collections", action="read"), [UUID(article.uid)])
    payload = {
        "url": article.url,
        "content": "saved body",
        "tags": ["confirmed"],
        "status": "read",
        "selection_id": str(snapshot.selection_id),
        "operation_id": str(uuid4()),
    }

    def fail_delivery(self: ReadingSync, op: UUID, direct: bool) -> None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            observed = pool.submit(collections.get_content_item, article.id).result(timeout=10)
        assert observed.tags == ["confirmed"] and observed.is_read and observed.read_version == 1
        raise OSError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(ReadingSync, "_dispatch", fail_delivery)
        response = client.post("/api/v1/reading/save", json=payload)
    assert response.status_code == 200, response.text
    assert set(response.json()["read_result"]["pending"]) == set(map(str, ids))
    assert not any(db.get_item(i).is_read for i in (1, 2, 3))
    assert sync.retry_pending(5) == 1
    assert all(db.get_item(i).is_read for i in (1, 2, 3))
    replay = client.post("/api/v1/reading/save", json=payload)
    assert replay.status_code == 200 and not replay.json()["read_result"]["pending"]
    assert collections.get_content_item(article.id).read_version == 1


@pytest.mark.parametrize("change", ["read", "retarget", "delete"])
def test_scanner_rechecks_collections_drift(stores: tuple, change: str) -> None:
    """A Collections-only decision invalidates preview and refreshes publication, even across stores."""
    from tldw_Server_API.app.api.v1.schemas.smart_folders import FolderDraft, Scope
    from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
    from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
    from tldw_Server_API.app.core.Watchlists.folders import FolderService
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _request
    from tldw_Server_API.tests.Watchlists.test_folder_scope import _rule

    db, collections, _, article = stores
    folder = FolderService(db).save(FolderDraft(name="Topic", scope=Scope(mode="all"), rule=_rule("Article")), None)
    scanner = FolderScanner(db, collections)
    preview = scanner.scan(_request(folder, "preview"), None, 3)
    request = _request(folder, "rebuild")
    build = scanner.scan(request, None, 1)
    build = scanner.scan(request, build.next_cursor, 2)
    assert preview.unread_articles == build.unread_articles == 1
    if change == "read":
        collections.update_content_item(article.id, read_at="2026-12-30T09:00:00+00:00")
    elif change == "retarget":
        collections.backend.execute(
            "UPDATE content_items SET url=? WHERE user_id=? AND uid=?",
            ("https://example.org/changed", db.user_id, article.uid),
        )
    else:
        collections.delete_content_item(article.id)
    assert not scanner.publish(build.scan_uid)
    assert scanner.progress(build.scan_uid).state == "catching_up"
    assert not scanner.publish(build.scan_uid)
    assert scanner.publish(build.scan_uid)
    published = scanner.progress(build.scan_uid)
    assert published.unread_articles == 0
    assert published.unresolved_articles == (0 if change == "read" else 3)
    assert published.matched == 3
    with pytest.raises(FolderConflict, match="stale"):
        scanner.progress(preview.scan_uid)


@pytest.mark.parametrize("stores", ["separate"], indirect=True)
@pytest.mark.parametrize("latest", [True, False])
@pytest.mark.parametrize("bulk", [True, False])
@pytest.mark.parametrize("immediate", [True, False])
def test_newer_copy_supersedes_only_shared_pending_article(
    stores: tuple, monkeypatch: pytest.MonkeyPatch, latest: bool, bulk: bool, immediate: bool
) -> None:
    """A delayed A write cannot beat a newer B choice even after process restart."""
    db, collections, ids, article = stores
    candidate = dict(ARTICLE, guid="extra", url="https://example.org/extra")
    extra = delivery.DeliveryService(db, collections).register(
        UUID(_feed(db, "extra").uid), candidate, monitor_uid=None
    )
    unrelated = collections.get_content_item_by_url(candidate["url"])
    sync = ReadingSync(db, collections)
    earlier, newer = uuid4(), uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", Mock(side_effect=OSError("offline")))
        first = sync.freeze(
            SelectionIntent(action="unread" if latest else "read", origin="source"),
            [ids[0], extra] if bulk else [ids[0]],
        )
        assert UUID(article.uid) in sync.apply_linked(first, not latest, earlier).pending
        last = sync.freeze(SelectionIntent(action="read" if latest else "unread", origin="source"), [ids[1]])
        if immediate:
            patch.undo()
        assert sync.apply_linked(last, latest, newer).pending == (() if immediate else (UUID(article.uid),))
    restarted = ReadingSync(
        WatchlistsDatabase(124, backend=db.backend), CollectionsDatabase.from_backend(124, collections.backend)
    )
    restarted.retry_pending(10)
    assert collections.get_content_item(article.id).is_read == latest
    assert collections.get_content_item(article.id).read_version == 1
    assert collections.get_content_item(unrelated.id).read_version == int(bulk)
    assert restarted.apply_linked(first, not latest, earlier).skipped == (UUID(article.uid),)
    assert not restarted.apply_linked(last, latest, newer).skipped


def test_reject_ignore_and_read_together(stores: tuple, client: TestClient) -> None:
    """An ignore cannot change eligibility in the middle of a linked transaction."""
    db, collections, ids, article = stores
    base = "/api/v1/watchlists/items"
    version = {"uid": str(ids[0]), "read_version": 0, "review_version": 0}
    patch = {"status": "ignored", "is_read": True}
    with pytest.raises(ReaderConflict, match="ignore_and_read"):
        db.update_item_flags(1, **patch)
    assert client.patch(base + "/1", json={**patch, **version}).status_code == 422
    payload = {**patch, "watchlist_id": 1, "item_ids": [1], "versions": {"1": version}}
    assert client.post(base + "/batch-update", json=payload).status_code == 422
    assert not db.get_item(1).is_read and not collections.get_content_item(article.id).is_read


def test_saved_view_booleans_are_explicit(stores: tuple) -> None:
    """Boolean strings must not reverse the intended reader filter."""
    db = stores[0]
    desk = db.create_watchlist(name="Saved")
    view = db.create_item_saved_view(
        watchlist_id=desk.id, name="Unread", filters={"is_read": "false", "reviewed": "true"}
    )
    assert json.loads(view.filters_json) == {"is_read": False, "reviewed": True}
    with pytest.raises(ValueError, match="invalid_saved_view_filter"):
        db.create_item_saved_view(watchlist_id=desk.id, name="Ambiguous", filters={"is_read": "maybe"})


@pytest.mark.parametrize("stores", ["shared"], indirect=True)
def test_today_counts_use_same_utc_instant_as_local_day_rows(stores: tuple, client: TestClient) -> None:
    """Local midnight can be seven hours after UTC midnight. Include the exact boundary."""
    db = stores[0]
    for i, hour in enumerate(("06", "07", "08"), 1):
        db.backend.execute("UPDATE scraped_items SET created_at=? WHERE id=?", (f"2020-02-01T{hour}:00:00+00:00", i))
    base = "/api/v1/watchlists/items"
    start = "2020-02-01T07:00:00.000Z"
    counts = client.get(base + "/smart-counts", params={"today_since": start}).json()
    rows = client.get(base, params={"since": start}).json()
    assert counts["today"] == counts["today_unread"] == rows["total"] == 2
    for value in ("2020-02-01T07:00:00", "2020-02-01T00:00:00-07:00"):
        assert client.get(base + "/smart-counts", params={"today_since": value}).json()["today_unread"] == 2
    assert client.get(base + "/smart-counts", params={"today_since": "bad"}).status_code == 400
