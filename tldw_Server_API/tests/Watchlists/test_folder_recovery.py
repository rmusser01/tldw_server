"""Repeatable Smart Folder scale, restart and owner isolation rehearsals."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from tldw_Server_API.app.api.v1.schemas.smart_folders import ScanRequest, Scope
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import ReadCommand
from tldw_Server_API.app.core.DB_Management.smart_folder_jobs import ScanOperations
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict, ScanStore
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig
from tldw_Server_API.app.core.Watchlists import folder_embeddings, folder_groups, folder_scan
from tldw_Server_API.app.core.Watchlists.folder_embeddings import EmbedRequest, FolderEmbeddings
from tldw_Server_API.app.core.Watchlists.folder_jobs import FolderJobs, LeaseLost, ScanCancelled, dispatch_pending
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.core.Watchlists.reader_state import ReaderService, SelectionIntent
from tldw_Server_API.app.services import smart_folder_jobs_worker as worker
from tldw_Server_API.tests.DB_Management._folder_rehearsal import lose_checkpoint, operation_ids, plans, populate
from tldw_Server_API.tests.Watchlists.test_folder_api import db as db
from tldw_Server_API.tests.Watchlists.test_folder_grants import _approval, _claim, _transport
from tldw_Server_API.tests.Watchlists.test_folder_grants import _draft as _similar
from tldw_Server_API.tests.Watchlists.test_folder_grants import registry as registry
from tldw_Server_API.tests.Watchlists.test_folder_jobs import _take
from tldw_Server_API.tests.Watchlists.test_folder_scan import _request
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

pytestmark = pytest.mark.integration


def test_cancel_restart_and_rebuild_match_incremental(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancel, resume from a committed checkpoint, then lose an acknowledgement and replay deliveries."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import indexed_copies
    from tldw_Server_API.tests.Watchlists.test_folder_scan import _add

    feeds = [_source(db, f"feed{i}") for i in range(4)]
    populate(db, feeds, 50_000)
    service = FolderService(db)
    folder = service.save(_draft(Scope(mode="all")), None)
    jobs = FolderJobs(db)
    evaluations = 0
    original_evaluate = folder_scan.evaluate

    def count(*args: Any, **kwargs: Any) -> Any:
        nonlocal evaluations
        evaluations += 1
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(folder_scan, "evaluate", count)
    original = jobs.claim(_take(jobs.manager, "interrupted"))
    with monkeypatch.context() as patch:

        def repeated_aggregate(*args: Any, **kwargs: Any) -> None:
            pytest.fail("A worker checkpoint re-aggregated its entire staged population")

        patch.setattr(ScanStore, "totals", repeated_aggregate)
        snapshot = original.batch(limit=113, progress_only=True)
    assert snapshot.next_cursor and snapshot.total == 50_000
    jobs.cancel(original.request.scan_uid)
    with pytest.raises(ScanCancelled):
        original.batch()
    assert jobs.manager.finalize_cancelled(
        original.job["id"],
        expected_uuid=original.job["uuid"],
        worker_id=original.job["worker_id"],
        lease_id=original.job["lease_id"],
    )
    jobs.retry(original.request.scan_uid)
    job = _take(jobs.manager, "first")
    claim = jobs.claim(job)
    first = claim.batch(limit=97)
    assert first.processed == 97
    assert jobs.manager.release_job(job["id"], worker_id="first", lease_id=job["lease_id"], enforce=True)
    job = jobs.manager.acquire_next_job(domain="smart_folders", queue="default", worker_id="restart", lease_seconds=900)
    resumed = FolderJobs(db).claim(job)
    assert resumed.generation == claim.generation + 1
    page = resumed.batch(progress_only=True)
    assert page.snapshot_uid == first.snapshot_uid and page.processed == 297
    visited = [item.entry_uid for item in first.results + page.results]
    while page.next_cursor:
        page = resumed.batch(progress_only=True)
        assert len(page.results) <= 200
        visited.extend(item.entry_uid for item in page.results)
    assert page.state == "ready" and len(visited) == len(set(visited)) == 50_000
    assert resumed.batch().state == "published"
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    assert worker._start(int(db.user_id), job, jobs.manager, threading.Event()) is None
    assert jobs.operation(resumed.request.scan_uid)["processed"] == 50_000
    assert evaluations == 50_113

    def acknowledge(job: dict[str, Any]) -> None:
        assert jobs.manager.complete_job(
            job["id"],
            worker_id=job["worker_id"],
            lease_id=job["lease_id"],
            completion_token=job["lease_id"],
            enforce=True,
        )

    acknowledge(job)
    preview = ScanRequest(mode="preview", draft=_draft(Scope(mode="all")))
    jobs.enqueue(preview)
    trial = jobs.claim(_take(jobs.manager, "preview"))
    for done in (200, 400):
        partial = trial.batch(progress_only=True)
        assert partial.total == 50_000 and partial.processed == done and partial.next_cursor
    jobs.cancel(preview.scan_uid)
    with pytest.raises(ScanCancelled):
        trial.batch()
    assert jobs.manager.finalize_cancelled(
        trial.job["id"],
        expected_uuid=trial.job["uuid"],
        worker_id=trial.job["worker_id"],
        lease_id=trial.job["lease_id"],
    )
    assert jobs.operation(preview.scan_uid)["processed"] == 400
    assert evaluations == 50_513 and service.summary(folder.uid).unread == 25_000

    reader = ReaderService(db)
    commands = []
    for action in ("read", "unread"):
        frozen = reader.freeze_entries([visited[0]], SelectionIntent(origin="source", action=action))
        command = ReadCommand(selection_id=frozen.selection_id, operation_id=uuid4(), action=action)
        commands.append(command)
        reader.apply(command)
    for command in reversed(commands):
        ReaderService(db).apply(command)
    applied_operation_ids = operation_ids(db)
    assert applied_operation_ids == [command.operation_id for command in commands]
    assert len(applied_operation_ids) == len(set(applied_operation_ids))

    # Retire exactly one original per feed. Queue actual arrivals and changes
    # twice, then let the later batch publish before the earlier one.
    with db.transaction() as conn:
        repo = DeliveryRepository(db, conn)
        for feed in feeds:
            repo.expire(feed.uid, maximum=12_499, days=0)
    assert service.summary(folder.uid).unread == 24_998
    batches = []
    arrivals = []
    for index, changed in enumerate((visited[0], visited[10])):
        pair = [_add(db, feed, f"Physics-new-{index}") for feed in feeds[index * 2 : index * 2 + 2]]
        arrivals.extend(pair)
        with db.transaction() as conn:
            DeliveryRepository(db, conn).enrich(str(changed), {"summary": f"Correction {index}"})
        assert dispatch_pending(db) == 1
        delayed = jobs.claim(_take(jobs.manager, f"arrivals-{index}"))
        assert set(delayed.request.entry_uids) == {changed, *(UUID(row.uid) for row in pair)}
        batches.append(delayed)
    # One read copy must leave its URL group unread.
    db.update_item_flags(arrivals[0].id, is_read=True)
    scanner = FolderScanner(db)
    start = time.perf_counter()
    for delayed in reversed(batches):
        assert delayed.batch().processed == 3
        assert delayed.publish()
        acknowledge(delayed.job)
    replay = _request(folder, "incremental", arrivals[-1])
    scanner.scan(replay, None, 1)
    assert scanner.publish(replay.scan_uid)
    print(
        f"Reordered incremental publication, 3 operations including live exact counts {(time.perf_counter() - start) * 1000:.2f} ms"
    )
    incremental = scanner.members(folder.uid)
    assert evaluations == 50_520
    read_path_provider_calls = 0

    async def unexpected(*args: Any, **kwargs: Any) -> None:
        nonlocal read_path_provider_calls
        read_path_provider_calls += 1
        pytest.fail("Reader called an embedding provider")

    monkeypatch.setattr(FolderEmbeddings, "embed", unexpected)
    print("After reordered arrivals")
    measure_reader(db, folder.uid, monkeypatch)
    visible = service.page(folder.uid, None, False, 2)
    assert {str(copy.uid) for group in visible.groups for copy in group.copies} == {item.uid for item in arrivals}
    assert all(group.unread for group in visible.groups)
    assert sum(copy.is_read for group in visible.groups for copy in group.copies) == 1
    before = indexed_copies(db, folder.uid)
    assert len(before) == 50_000 and len({row[0] for row in before}) == 25_000
    assert all(row[2] == 2 and row[3] and row[4] for row in before)
    assert evaluations == 50_520
    clean = _request(folder, "rebuild")
    jobs.enqueue(clean)
    fresh = jobs.claim(
        jobs.manager.acquire_next_job(domain="smart_folders", queue="default", worker_id="clean", lease_seconds=900)
    )
    page = fresh.batch(progress_only=True)
    while page.next_cursor:
        page = fresh.batch(progress_only=True)
    assert fresh.publish()
    rebuilt = scanner.members(folder.uid)
    assert rebuilt == incremental
    assert len(rebuilt) == 50_000
    assert indexed_copies(db, folder.uid) == before
    assert evaluations == 100_520
    print("After clean rebuild")
    measure_reader(db, folder.uid, monkeypatch)
    assert read_path_provider_calls == 0
    assert evaluations == 100_520
    newest = service.page(folder.uid, None, False, 1)
    versions = newest.groups[0].version
    sample = reader.freeze_entries(list(newest.groups[0].entry_uids), SelectionIntent(origin="source", action="read"))
    start = time.perf_counter()
    reader.apply(ReadCommand(operation_id=uuid4(), selection_id=sample.selection_id, action="read"))
    read = time.perf_counter()
    updated = service.page(folder.uid, None, False, 50)
    assert updated.groups[0].version != versions and not updated.groups[0].unread
    assert updated.unread == service.list().folders[0].unread == 24_999
    print(
        f"Read two copies {(read - start) * 1000:.2f} ms, invalidated reopen plus badges {(time.perf_counter() - read) * 1000:.2f} ms"
    )
    start = time.perf_counter()
    service.set_exception(folder.uid, UUID(feeds[0].uid), "exclude_source", 1)
    removed = time.perf_counter()
    assert service.summary(folder.uid).unread == 24_999
    invalidated = time.perf_counter()
    service.set_exception(folder.uid, UUID(feeds[0].uid), None, 2)
    print(
        f"12,500 occurrence source exclusion {(removed - start) * 1000:.2f} ms, invalidated badge {(invalidated - removed) * 1000:.2f} ms, restoration with dispatch {(time.perf_counter() - invalidated) * 1000:.2f} ms"
    )
    assert ScanOperations(db).dirty()


def measure_reader(db: WatchlistsDatabase, uid: UUID, monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure service calls with real projections, DTOs, cursor checks and database transactions."""
    service = FolderService(db)
    statements: list[tuple[str, Any]] = []
    execute = db.backend.execute

    def capture(query: str, params: Any = None, connection: Any = None) -> Any:
        if query.lstrip().upper().startswith(("SELECT", "WITH")):
            assert "si.content," not in query and "si.content " not in query
            statements.append((query, params))
        return execute(query, params, connection=connection)

    pages = []
    badges = []
    reads = []
    seen = set()
    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "execute", capture)
        before = time.perf_counter()
        warm = service.page(uid, None, False, 50)
        assert warm.unread == service.list().folders[0].unread == 25_000
        print(f"Open plus badges {(time.perf_counter() - before) * 1000:.2f} ms")
        cursor = warm.next_cursor
        for _ in range(30):
            assert cursor
            statements.clear()
            start = time.perf_counter()
            page = service.page(uid, cursor, False, 50)
            pages.append((time.perf_counter() - start) * 1000)
            reads.append(len(statements))
            assert len(page.groups) == 50 and all(len(g.copies) == 2 for g in page.groups)
            seen.update(g.uid for g in page.groups)
            cursor = page.next_cursor
            start = time.perf_counter()
            badge = service.list().folders[0]
            badges.append((time.perf_counter() - start) * 1000)
            assert badge.unread == page.unread == 25_000
            assert len(statements) - reads[-1] <= 3
    page_p95 = sorted(pages)[28]
    badge_p95 = sorted(badges)[28]
    print(f"30 x 50, p95 page {page_p95:.2f} ms, badge {badge_p95:.2f} ms, max reads {max(reads)}")
    assert len(seen) == 1500 and max(reads) <= 8
    assert page_p95 < 500 and badge_p95 < 250
    plan = plans(db, statements)
    assert "idx_head_order" in plan and any(
        idx in plan for idx in ("idx_folder_group", "ux_folder_match", "smart_folder_results_pkey")
    ), plan
    assert "ux_reader_scraped_items_uid" in plan, plan
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert [p.result().unread for p in [pool.submit(service.page, uid, None, True, n) for n in (11, 73)]] == [
            25_000
        ] * 2
    jobs = FolderJobs(db)
    start = time.perf_counter()
    for _ in range(30):
        assert jobs.latest(uid)["state"] == "completed"
    print(f"Mean latest operation lookup {(time.perf_counter() - start) * 1000 / 30:.3f} ms")


def test_lost_operation_cursor_is_detected(db: WatchlistsDatabase) -> None:
    """An inconsistent checkpoint cannot resume silently."""
    populate(db, [_source(db, "one"), _source(db, "two")], 4)
    FolderService(db).save(_draft(Scope(mode="all")), None)
    jobs = FolderJobs(db)
    claim = jobs.claim(_take(jobs.manager, "crash"))
    page = claim.batch(limit=2)
    assert page.next_cursor and page.processed == 2
    lose_checkpoint(db, page.scan_uid)
    with pytest.raises(FolderConflict, match="checkpoint"):
        claim.batch()


def test_monitor_restore_serializes_with_refresh(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """An absent monitor can be restored only after a concurrent refresh consumes the previous marker."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.smart_folders import _INDEX_HEADS
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import reader_boundary
    from tldw_Server_API.tests.Watchlists.test_folder_api import _publish
    from tldw_Server_API.tests.Watchlists.test_folder_filing import _folder
    from tldw_Server_API.tests.Watchlists.test_reader_identity import _entry, _job

    source = _source(db, "legacy")
    monitor = _job(db, source)
    item = _entry(db, source, monitor)
    service = FolderService(db)
    uid = _folder(db, automatic=False).uid
    _publish(db, uid)
    assert service.summary(uid).unread == 1
    assert db.delete_job_reversible(monitor.id, undo_window_seconds=300)[0]
    before = reader_boundary(db)
    if db.backend.backend_type == BackendType.POSTGRESQL:
        refresh = threading.Event()
        restoring = threading.Event()
        resume = threading.Event()
        execute = db.backend.execute
        connections = []

        def overlap(query: str, params: Any = None, connection: Any = None) -> Any:
            if refresh.is_set() and connection is not None and connection is not connections[0]:
                connections.append(connection)
                restoring.set()
            result = execute(query, params, connection=connection)
            if _INDEX_HEADS in query:
                connections.append(connection)
                refresh.set()
                assert resume.wait(10)
            return result

        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
            patch.setattr(db.backend, "execute", overlap)
            first = pool.submit(service.summary, uid)
            try:
                assert refresh.wait(5)
                second = pool.submit(db.restore_job, monitor.id)
                assert restoring.wait(5)
                with pytest.raises(TimeoutError):
                    second.result(timeout=0.5)
            finally:
                resume.set()
            assert first.result(timeout=5).unread == 0
            assert second.result(timeout=5).uid == monitor.uid
            assert connections[0] is not connections[1]
    else:
        assert service.summary(uid).unread == 0
        assert db.restore_job(monitor.id).uid == monitor.uid
    assert reader_boundary(db) > before
    assert service.list().folders[0].unread == 1
    page = service.page(uid, None, False, 10)
    assert page.unread == 1 and page.groups[0].entry_uids == [UUID(item.uid)]


@pytest.mark.asyncio
async def test_worker_capacity_is_atomic_and_fair(db: WatchlistsDatabase) -> None:
    """Competing workers pass a saturated owner and unconfigured domains remain unrestricted."""
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import expire_lease

    manager = JobManager(enforce_leases=True)
    for owner in ("124", "124", "124", "125"):
        manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id=owner, payload={})

    async def acquire(index: int) -> dict[str, Any] | None:
        name = f"capacity-{index}"
        sdk = worker._FolderWorker(
            JobManager(enforce_leases=True),
            WorkerConfig(domain="smart_folders", queue="default", worker_id=name, offload_db_calls=True),
        )
        return await sdk._acquire(domain="smart_folders", queue="default", worker_id=name, lease_seconds=90)

    leases = await asyncio.gather(*(acquire(i) for i in range(4)))
    assert sorted(job["owner_user_id"] for job in leases if job) == ["124", "124", "125"]
    active = next(job for job in leases if job and job["owner_user_id"] == "124")
    assert manager.release_job(active["id"], worker_id=active["worker_id"], lease_id=active["lease_id"], enforce=True)
    assert (await acquire(5))["owner_user_id"] == "124"
    held = next(job for job in leases if job and job["owner_user_id"] == "124" and job["id"] != active["id"])
    renewal = {"worker_id": held["worker_id"], "lease_id": held["lease_id"], "seconds": 90}
    assert manager.renew_job_lease(held["id"], **renewal)
    expire_lease(manager, held)
    manager.create_job(domain="smart_folders", queue="default", job_type="semantic", owner_user_id="124", payload={})
    replacement = manager.acquire_next_job(
        domain="smart_folders",
        queue="default",
        job_type="semantic",
        worker_id="replacement",
        lease_seconds=90,
        owner_limit=2,
    )
    assert replacement and replacement["id"] != held["id"]
    assert not manager.renew_job_lease(held["id"], **renewal)
    assert not manager.renew_job_lease(held["id"], **renewal, enforce=False)
    assert not manager.batch_renew_leases([{"job_id": held["id"], **renewal}], enforce=True)
    for _ in range(3):
        manager.create_job(domain="unrelated", queue="default", job_type="scan", owner_user_id="124", payload={})
        assert manager.acquire_next_job(domain="unrelated", queue="default", worker_id="other", lease_seconds=90)


@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1, 2])
async def test_worker_rotates_backlogged_owners(db: WatchlistsDatabase, workers: int) -> None:
    """An eligible owner gets a turn within one rotation even when handlers complete immediately."""
    manager = JobManager(enforce_leases=True)
    for owner in ["124"] * 12 + ["125", "126"]:
        manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id=owner, payload={})
    pool = [
        worker._FolderWorker(
            JobManager(enforce_leases=True),
            WorkerConfig(domain="smart_folders", queue="default", worker_id=f"rotate-{i}", offload_db_calls=True),
        )
        for i in range(workers)
    ]
    turns = []

    async def handle(job: dict[str, Any]) -> dict[str, Any]:
        turns.append(job["owner_user_id"])
        if len(turns) >= 3 * workers:
            for sdk in pool:
                sdk.stop()
        return {}

    await asyncio.wait_for(asyncio.gather(*(sdk.run(handler=handle) for sdk in pool)), timeout=10)
    assert set(turns[: 3 * workers]) == {"124", "125", "126"}


def test_queue_failures_are_local(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """One rejected outbox record or cancellation must not strand its peers."""
    service = FolderService(db)
    with monkeypatch.context() as patch:
        patch.setattr(db, "request_folder_dispatch", lambda: None)
        folder = service.save(_draft(Scope(mode="all")), None)
        with db.transaction() as conn:
            store = ScanOperations(db, conn)
            for _ in range(2):
                store.rebuild(folder.uid)
    original = FolderJobs.dispatch
    attempts = []

    def flaky(self: FolderJobs, row: dict[str, Any]) -> str:
        attempts.append(row["scan_uid"])
        if len(attempts) == 1:
            raise RuntimeError("queue unavailable")
        return original(self, row)

    monkeypatch.setattr(FolderJobs, "dispatch", flaky)
    assert dispatch_pending(db) == 2
    assert dispatch_pending(db) == 1
    cancelled = []

    def cancel(self: FolderJobs, row: dict[str, Any]) -> None:
        cancelled.append(row["job_uid"])
        if len(cancelled) == 1:
            raise RuntimeError("queue unavailable")

    monkeypatch.setattr(FolderJobs, "cancel_job", cancel)
    service.delete(folder.uid, 1)
    assert len(set(cancelled)) == 3


@pytest.mark.parametrize("lost", [True, False])
def test_lease_loss_or_cancel_stops_next_batch(
    db: WatchlistsDatabase, registry: Any, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """Use actual HTTP hooks and injected limits to interrupt between two provider batches."""
    populate(db, [_source(db, "batch")], 15)
    draft = _similar(Scope(mode="all"))
    FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    claim = _claim(db)
    monkeypatch.setattr(folder_embeddings, "MAX_BATCH", 3)
    sent = []

    async def send(request: httpx.Request) -> httpx.Response:
        sent.append(len(json.loads(request.content)["input"]))
        if lost:
            claim.lost.set()
        else:
            claim.jobs.cancel(claim.request.scan_uid)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1, 0]} for i in range(sent[-1])]})

    _transport(monkeypatch, send)
    with pytest.raises(LeaseLost if lost else ScanCancelled):
        claim.batch()
    assert sent == [3]


def test_one_outbound_request_per_owner(db: WatchlistsDatabase, registry: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two worker handles must serialize transport even when the first worker loses its Jobs lease."""
    populate(db, [_source(db, "batch")], 2)
    other = WatchlistsDatabase(db.user_id, backend=db.backend)
    for owner in (db, other):
        draft = _similar(Scope(mode="all"))
        FolderService(owner).save(draft, None, grant_uid=_approval(owner, draft))
    a, b = _claim(db), _claim(other)
    entered = threading.Event()
    second = threading.Event()
    released = threading.Event()

    async def send(request: httpx.Request) -> httpx.Response:
        if entered.is_set():
            second.set()
        else:
            entered.set()
            assert await asyncio.to_thread(released.wait, 5)
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1, 0]} for i in range(2)]})

    _transport(monkeypatch, send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(a.batch)
        try:
            assert entered.wait(5)
            a.lost.set()
            later = pool.submit(b.batch)
            assert not second.wait(0.5)
        finally:
            released.set()
        with pytest.raises(LeaseLost):
            first.result(timeout=5)
        assert later.result(timeout=5).state == "ready"
    assert second.is_set()


@pytest.mark.parametrize("change", ["revoke", "lease", "cancel"])
def test_permission_change_while_checking_transport(
    db: WatchlistsDatabase, registry: Any, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A stall checking the slot cannot leave a revoked or expired attempt free to send."""
    from tldw_Server_API.app.core.DB_Management.folder_grants import GrantStore

    populate(db, [_source(db, "stall")], 1)
    draft = _similar(Scope(mode="all"))
    grant = _approval(db, draft)
    FolderService(db).save(draft, None, grant_uid=grant)
    claim = _claim(db)
    owns = GrantStore.owns_transport
    checked = []
    sent = []

    def stalled(slot: GrantStore, token: UUID, deadline: int) -> bool:
        assert owns(slot, token, deadline)
        checked.append(slot.conn is not None)
        if change == "revoke":
            slot.revoke(grant)
        elif change == "lease":
            claim.lost.set()
        else:
            assert claim.jobs.manager.cancel_job(claim.job["id"])
        return True

    async def send(request: httpx.Request) -> httpx.Response:
        sent.append(True)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}]})

    monkeypatch.setattr(GrantStore, "owns_transport", stalled)
    _transport(monkeypatch, send)
    with pytest.raises({"revoke": FolderConflict, "lease": LeaseLost, "cancel": ScanCancelled}[change]):
        claim.batch()
    assert not sent
    assert checked == [True]


def test_displaced_reservation_cannot_start_transport(
    db: WatchlistsDatabase, registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled request cannot start sending after another process has recovered its slot."""
    from tldw_Server_API.app.core.DB_Management.folder_grants import GrantStore

    populate(db, [_source(db, "batch")], 2)
    draft = _similar(Scope(mode="all"))
    folder = FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    reserve = GrantStore.reserve_transport
    replacement = uuid4()

    def displaced(slot: GrantStore, token: UUID) -> bool:
        assert reserve(slot, token)
        slot.release_transport(token)
        assert reserve(slot, replacement)
        return True

    async def send(request: httpx.Request) -> httpx.Response:
        pytest.fail("A displaced provider reservation reached the HTTP transport")

    monkeypatch.setattr(GrantStore, "reserve_transport", displaced)
    _transport(monkeypatch, send)
    claim = _claim(db)
    assert claim.batch().matched == 2 and claim.publish()
    # Deterministic exact matches survive a failed similarity-only request.
    assert FolderService(db).page(folder.uid, None, False, 1).grouping_incomplete
    assert not reserve(GrantStore(db, None), uuid4())


def test_selector_and_sample_limits(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A late invalid selector remains unauthorized, and a quick sample stays cheap."""
    feeds = [_source(db, "a"), _source(db, "b")]
    populate(db, feeds, 20)
    seen = []
    execute = db.backend.execute

    def observe(query: str, params: Any = None, connection: Any = None) -> Any:
        seen.append(len(params or ()))
        return execute(query, params, connection=connection)

    monkeypatch.setattr(db.backend, "execute", observe)
    scope = Scope(source_uids=[feeds[0].uid, *[uuid4() for _ in range(1050)]])
    assert FolderService(db).resolve_scope(scope) == {UUID(feeds[0].uid)}
    with pytest.raises(KeyError):
        FolderService(db).save(_draft(scope), None)
    assert max(seen) < 999
    scanner = FolderScanner(db)
    monkeypatch.setattr(folder_scan, "MAX_SAMPLE", 4)
    page = scanner.scan(ScanRequest(mode="sample", draft=_draft(Scope(mode="all"))), None, 1000)
    assert page.processed == page.unresolved_articles == 4 and page.estimated
    monkeypatch.setattr(folder_scan, "MAX_PAGE", 7)
    page = scanner.scan(ScanRequest(mode="preview", draft=_draft(Scope(mode="all"))), None, 1000)
    assert page.processed == 7 and not page.complete


def test_similarity_publication_budget(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the measured high-dimensional search runs outside the publication lock."""
    import numpy as np

    populate(db, [_source(db, "left"), _source(db, "right")], 4096)
    folder = FolderService(db).save(_similar(Scope(mode="all")), None)
    claim = _claim(db)
    sizes = []
    generator = np.random.default_rng(15514)

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        assert request.operation == "similarity"
        sizes.append(len(request.entries))
        self.model_key = "fixture:384"
        return generator.standard_normal((len(request.entries), 384)).tolist()

    def verify(self: FolderEmbeddings, conn: Any) -> None:
        assert self.model_key == "fixture:384" and self.scan.grant_uid is None

    monkeypatch.setattr(FolderEmbeddings, "embed", embed)
    monkeypatch.setattr(FolderEmbeddings, "verify", verify)
    page = claim.batch(progress_only=True)
    while page.next_cursor:
        page = claim.batch(progress_only=True)
    original = folder_groups._search_index
    transaction = db.transaction
    locks = []
    active = False

    @contextmanager
    def observe_lock() -> Iterator[Any]:
        nonlocal active
        start = time.perf_counter()
        with transaction() as conn:
            active = True
            yield conn
        active = False
        locks.append(time.perf_counter() - start)

    monkeypatch.setattr(db, "transaction", observe_lock)
    queries = []
    builds = []

    @contextmanager
    def timed(vectors: dict[UUID, tuple[float, ...]]) -> Iterator[Any]:
        assert not active
        assert len(vectors) == 2048 and all(len(v) == 384 for v in vectors.values())
        start = time.perf_counter()
        with original(vectors) as search:
            builds.append(time.perf_counter() - start)

            def query(uid: UUID, limit: int, remaining: set[UUID], score: Any) -> Any:
                result = search(uid, limit, remaining, score)
                assert len(result) <= limit == 32
                queries.append(len(result))
                return result

            yield query

    monkeypatch.setattr(folder_groups, "_search_index", timed)
    started = time.perf_counter()
    assert claim.publish()
    elapsed = time.perf_counter() - started
    assert sizes and max(sizes) == 32 and sum(sizes) == 4096
    assert len(builds) == 1 and len(queries) == 2048
    print(
        f"2,048 x 384 directions, {len(queries)} queries, real cKDTree build {builds[0] * 1000:.2f} ms, publication {elapsed * 1000:.2f} ms, max transaction {max(locks) * 1000:.2f} ms"
    )
    assert FolderService(db).summary(folder.uid).unread == 2048
    monkeypatch.setattr(folder_groups, "MAX_CANDIDATES", 3)
    ids = [uuid4() for _ in range(12)]
    with monkeypatch.context() as patch:
        patch.setattr(folder_groups, "_search_index", original)
        clusters = folder_groups.cluster_ids(ids, dict.fromkeys(ids, (1.0, 0.0)), 0.8)
        assert all(len(c) <= 4 for c in clusters)


def exercise_upgrade(backend: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mix active readers, push, disagreeing pollers and a second-store failure across the readiness fence."""
    from unittest.mock import Mock

    from tldw_Server_API.app.api.v1.schemas.watchlist_upgrade import HistoryDecision
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import reader_ready
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict
    from tldw_Server_API.app.core.DB_Management.watchlist_upgrade import inventory, reconcile
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService, stage_push
    from tldw_Server_API.app.core.Watchlists.filing import FilingService
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import legacy_schema, migration_audit, restore_decisions
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import (
        ARTICLE,
        _feed,
        _monitor,
        _personal_item,
        _stage_page,
        _store,
    )

    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setattr(FolderEmbeddings, "embed", Mock(side_effect=AssertionError("unexpected inference")))
    monkeypatch.setattr(FilingService, "publish", Mock(side_effect=AssertionError("unexpected filing")))
    first, second = legacy_schema(backend, monkeypatch)
    db = WatchlistsDatabase(124, backend=backend)
    other = WatchlistsDatabase(125, backend=backend)
    article_backend = _store(tmp_path / "separate.db")
    collections = CollectionsDatabase.from_backend(db.user_id, article_backend)

    def reopen() -> tuple[WatchlistsDatabase, CollectionsDatabase]:
        """Replace service handles and drop each file's thread-local SQLite connection."""
        for store in (backend, article_backend):
            if store.backend_type == BackendType.SQLITE:
                store.get_pool().clear_thread_local_connection()
        return WatchlistsDatabase(124, backend=backend), CollectionsDatabase.from_backend(124, article_backend)

    db.ensure_schema()
    db.ensure_schema()
    assert all(
        col["nullable"] for col in backend.get_table_info("scraped_items") if col["name"] in {"job_id", "run_id"}
    )
    assert backfill_reader(other, limit=5) == 2
    assert backfill_reader(other, limit=5) == 0
    isolated = migration_audit(other)
    assert len(isolated["entries"]) == 2
    assert not DeliveryService(db, collections).migrate(limit=1)
    assert not reader_ready(db)
    assert db.update_item_flags(first, reviewed=True).reviewed
    source = _feed(db, "intake")
    personal = _personal_item(collections, source, historical=True)
    reject = _monitor(db, source, "A", "exclude")
    accept = _monitor(db, source, "B", "include")
    sub = db.get_websub_subscription_for_source(source.id)
    incoming = dict(ARTICLE, url="https://example.org/new", guid="new")
    with pytest.raises(ReaderConflict, match="reader-upgrade"):
        stage_push(db, sub, [incoming], require_include=False)
    assert inventory(db).unresolved_items == 2 and inventory(other).blocked
    assert not reconcile(db, HistoryDecision(decision="acknowledge_history", count=2)).blocked
    assert inventory(other).blocked and not reader_ready(db)
    # A retry can stage immediately after review, before backfill finishes.
    assert len(stage_push(db, sub, [incoming], require_include=False)) == 1
    for monitor in (reject, accept):
        assert len(_stage_page((db, collections, source), monitor, [incoming])) == 1
    assert not reader_ready(db)
    restarted = WatchlistsDatabase(124, backend=backend)
    for _ in range(6):
        if reader_ready(restarted):
            break
        assert not DeliveryService(restarted, collections).migrate(limit=1)
    assert reader_ready(restarted)
    # Restart immediately after readiness and before acknowledging the stored inputs.
    for _ in range(2):
        db = WatchlistsDatabase(124, backend=backend)
        delivery = DeliveryService(db, collections)
        assert delivery.migrate(limit=1)
        delivery.recover(limit=10)
    rows, total = db.list_items(source_id=source.id, status="ingested")
    assert len(rows) == total == 1
    entry = rows[0]
    assert db.list_items(job_id=reject.id, status="ingested")[1] == 0
    assert db.list_items(job_id=accept.id, status="ingested")[1] == 1
    linked = collections.get_content_item_by_url(incoming["url"])
    assert linked and not linked.is_read
    sync = ReadingSync(db, collections)
    frozen = sync.freeze(SelectionIntent(action="read", origin="source"), [UUID(entry.uid)])
    operation = uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(collections, "apply_article_read", Mock(side_effect=OSError("offline")))
        receipt = sync.apply_linked(frozen, True, operation)
    assert receipt.pending == (UUID(linked.uid),)
    pending_ids = operation_ids(db)
    assert operation in pending_ids
    # Lose both service handles before recovery. A newer explicit choice takes
    # precedence over the durable receipt from the first process.
    db, collections = reopen()
    assert DeliveryService(db, collections).migrate(limit=1)
    assert ReadingSync(db, collections).apply_linked(frozen, True, operation) == receipt
    assert operation_ids(db) == pending_ids
    db.update_item_flags(entry.id, is_read=False)
    decisions = operation_ids(db)
    for expected in (1, 0):
        db, collections = reopen()
        assert ReadingSync(db, collections).retry_pending(1) == expected
        assert operation_ids(db) == decisions
        assert not db.get_item(entry.id).is_read and not collections.get_content_item(linked.id).is_read
    assert not db.get_item(entry.id).is_read and not db.get_item(entry.id).reviewed
    assert not collections.get_content_item(linked.id).is_read
    retained = collections.get_content_item(personal.id)
    assert (retained.uid, retained.notes, retained.tags, retained.favorite, retained.status, retained.read_at) == (
        personal.uid,
        personal.notes,
        personal.tags,
        True,
        "archived",
        personal.read_at,
    )
    service = FolderService(db)
    folder = service.save(_draft(Scope(mode="all")), None)
    service.set_exception(folder.uid, UUID(entry.uid), "exclude_entry", 1)
    stable = migration_audit(db)
    assert len(stable["sources"]) == 2 and len({r["uid"] for r in stable["entries"]}) == 4
    assert sorted(row["ingestion_outcome"] for row in stable["entries"]) == [
        "filtered",
        "ingested",
        "unresolved",
        "unresolved",
    ]
    assert stable["links"] == [{"entry_uid": entry.uid, "article_uid": linked.uid}]
    assert stable["exceptions"] == [{"target_uid": entry.uid, "kind": "exclude_entry"}]
    assert stable["alerts"] == [{"status": "dismissed", "dismissed_at": "2019-01-05"}]
    assert stable["decisions"] == [{"name": "A", "decision": "exclude"}, {"name": "B", "decision": "include"}]
    assert stable["migration"] == [{"unresolved": 1, "complete": 1}]
    assert not stable["filing"] and not stable["vectors"]
    for row in stable["entries"]:
        if row["id"] in (first, second):
            assert row["queued_for_briefing"] and row["reviewed"] and row["is_read"]
            assert row["ingestion_outcome"] == "unresolved"
    with pytest.raises(KeyError):
        other.get_item(entry.id)
    restore_decisions(db)
    for _ in range(2):
        db.ensure_schema()
        assert DeliveryService(db, collections).migrate(limit=1)
        assert DeliveryService(db, collections).recover(limit=10) == 0
        assert migration_audit(db) == stable
        assert migration_audit(other) == isolated


def test_upgrade_interrupt_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a disposable pre-change SQLite database and a separate Collections store."""
    from tldw_Server_API.tests.Watchlists.test_reader_delivery import _store

    exercise_upgrade(_store(tmp_path / "legacy.db"), tmp_path, monkeypatch)


def test_sqlite_coordinated_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore three quiescent databases into new paths and reopen twice with fresh handles."""
    import sqlite3
    from contextlib import closing
    from unittest.mock import Mock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.core.Watchlists.filing import FilingService
    from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
    from tldw_Server_API.tests.DB_Management._folder_rehearsal import migration_audit
    from tldw_Server_API.tests.Watchlists.test_folder_filing import _act, _folder
    from tldw_Server_API.tests.Watchlists.test_reader_sync import three_copies

    @contextmanager
    def opened(root: Path) -> Iterator[tuple[WatchlistsDatabase, CollectionsDatabase, JobManager]]:
        """Own both private pools and use only the Jobs file in this copy."""
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_DB_PATH", str(root / "jobs.db"))
        watch, articles = [
            SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(root / name)))
            for name in ("watch.db", "articles.db")
        ]
        try:
            db = WatchlistsDatabase(124, backend=watch)
            with CollectionsDatabase.from_backend(db.user_id, articles) as collections:
                yield db, collections, JobManager(enforce_leases=True)
        finally:
            # All Jobs operations are synchronous and close their connections on return.
            watch.get_pool().close_all()
            articles.get_pool().close_all()

    def copy_stores(source: Path, destination: Path) -> None:
        """Back up closed stores without overwriting an existing file or creating a missing source."""
        destination.mkdir()
        for name in ("watch.db", "articles.db", "jobs.db"):
            with (
                closing(sqlite3.connect((source / name).as_uri() + "?mode=ro", uri=True)) as original,
                closing(sqlite3.connect(destination / name)) as fresh,
            ):
                original.backup(fresh)

    live, backup, restored, altered = (tmp_path / name for name in ("live", "backup", "restored", "altered"))
    live.mkdir()
    monkeypatch.setattr(FolderEmbeddings, "embed", Mock(side_effect=AssertionError("unexpected inference")))
    with opened(live) as (db, collections, manager):
        _, _, ids, article = three_copies(db, collections, monkeypatch)
        folder = _folder(db, automatic=False, independent=True)
        jobs = FolderJobs(db, manager)
        job = _take(manager, "seed")
        claim = jobs.claim(job)
        assert claim.batch(collections).matched == 3 and claim.publish(collections)
        assert manager.complete_job(
            job["id"], worker_id="seed", lease_id=job["lease_id"], completion_token=job["lease_id"], enforce=True
        )
        sync = ReadingSync(db, collections)
        sync.apply_linked(sync.freeze(SelectionIntent(origin="source", action="read"), ids[:1]), True, uuid4())
        _act(sync, folder, ids[1], "read")
        _act(sync, folder, ids[1], "review")
        current = FolderService(db).set_exception(folder.uid, ids[2], "exclude_entry", folder.revision)
        queued = jobs.enqueue(_request(current, "rebuild"))
        baseline = migration_audit(db)
        operations = operation_ids(db)
        assert len(baseline["sources"]) == len(baseline["entries"]) == 3
        assert {row["entry_uid"] for row in baseline["links"]} == set(map(str, ids))
        assert {row["article_uid"] for row in baseline["links"]} == {article.uid}
        assert baseline["exceptions"] == [{"target_uid": str(ids[2]), "kind": "exclude_entry"}]
        assert not baseline["filing"] and not baseline["vectors"]

    # No writers or consumers run between the first backup and the last.
    copy_stores(live, backup)
    copy_stores(backup, altered)
    copy_stores(backup, restored)
    monkeypatch.setattr(FilingService, "publish", Mock(side_effect=AssertionError("unexpected filing")))
    with opened(altered) as (db, _, _):
        db.update_item_flags(baseline["entries"][0]["id"], reviewed=True)
        assert migration_audit(db) != baseline
    for _ in range(2):
        with opened(restored) as (db, collections, manager):
            db.ensure_schema()
            delivery = DeliveryService(db, collections)
            assert delivery.migrate() and delivery.recover() == 0
            assert not DeliveryRepository(db, None).pending(100)
            assert ReadingSync(db, collections).retry_pending(100) == dispatch_pending(db) == 0
            assert migration_audit(db) == baseline and operation_ids(db) == operations
            rows, total = collections.list_content_items()
            assert total == 1 and rows[0].uid == article.uid and rows[0].is_read
            listed = manager.list_jobs(domain="smart_folders", owner_user_id=db.user_id)
            assert len(listed) == 2
            assert {row["uuid"]: row["status"] for row in listed} == {job["uuid"]: "completed", queued: "queued"}
            assert FolderJobs(db, manager).latest(folder.uid)["job_uid"] == queued
            folders = FolderService(db)
            assert folders.get(folder.uid) == current
            page = folders.page(folder.uid, None, False, 10)
            assert page.unread == 1
            assert {
                copy.uid: (copy.source_read, copy.shared_read, copy.local_read, copy.reviewed)
                for group in page.groups
                for copy in group.copies
            } == {ids[0]: (True, True, False, False), ids[1]: (True, False, True, True)}


def test_cancellation_during_unlocked_index_preparation(
    db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancellation between planning and live validation cannot publish any assignments."""
    populate(db, [_source(db, "a"), _source(db, "b")], 10)
    folder = FolderService(db).save(_similar(Scope(mode="all")), None)
    claim = _claim(db)

    async def embed(self: FolderEmbeddings, request: EmbedRequest) -> list[list[float]]:
        self.model_key = "fixture:2"
        return [[1.0, 0.0] for _ in request.entries]

    from tldw_Server_API.tests.Watchlists.test_folder_semantics import _fixed_vectors

    _fixed_vectors(monkeypatch, embed)
    assert claim.batch().state == "ready"
    original = folder_groups.cluster_ids

    def cancel(*args: Any, **kwargs: Any) -> list[list[UUID]]:
        claim.jobs.cancel(claim.request.scan_uid)
        return original(*args, **kwargs)

    monkeypatch.setattr(folder_groups, "cluster_ids", cancel)
    with pytest.raises(ScanCancelled):
        claim.publish()
    assert not FolderScanner(db).members(folder.uid)
    assert claim.jobs.operation(claim.request.scan_uid)["state"] == "cancelled"


def test_provider_failure_releases_owner_slot(
    db: WatchlistsDatabase, registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted provider cannot consume capacity belonging to another approved request."""
    from tldw_Server_API.tests.Watchlists.test_folder_semantics import _topic

    populate(db, [_source(db, "a")], 2)
    for _ in range(2):
        draft = _topic()
        FolderService(db).save(draft, None, grant_uid=_approval(db, draft))
    calls = []

    async def send(request: httpx.Request) -> httpx.Response:
        calls.append(len(json.loads(request.content)["input"]))
        if len(calls) == 1:
            raise httpx.ReadTimeout("offline")
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(calls[-1])]})

    _transport(monkeypatch, send)
    assert _claim(db).batch().reason_code == "folder_provider_unavailable"
    assert _claim(db).batch().state == "ready"
    assert calls == [3, 3]


def test_bounded_rule_grammar_and_comparison_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate the conservative expression subset and discard late large text comparisons."""
    from pydantic import ValidationError

    from tldw_Server_API.app.api.v1.schemas.smart_folders import Rule
    from tldw_Server_API.app.core.Watchlists import folder_rules
    from tldw_Server_API.tests.Watchlists.test_folder_rules import _predicate

    assert folder_rules.ENTRY_BUDGET_SECONDS == 0.1
    assert folder_rules.REGEX_TIMEOUT_SECONDS == 0.025
    raw = "a" * 250_000 + "x"
    rule = Rule.model_validate(_predicate("content", "regex", r"[?x]$"))
    assert folder_rules.evaluate(rule, {"content": raw}).truth
    with pytest.raises(ValidationError):
        Rule.model_validate(_predicate("content", "regex", r"[(?x]"))
    times = iter((0.0, 0.0, 0.101))
    monkeypatch.setattr(folder_rules, "monotonic", lambda: next(times))
    expired = folder_rules.evaluate(Rule.model_validate(_predicate("content", "suffix", "x")), {"content": raw})
    assert expired.truth is None and expired.reasons[-1].issue == "timeout"
