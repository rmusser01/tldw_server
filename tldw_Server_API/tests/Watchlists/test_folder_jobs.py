"""Exercise durable Smart Folder dispatch, recovery and lease fencing against real stores."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest

from tldw_Server_API.app.api.v1.schemas.smart_folders import Rule, ScanRequest, Scope
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folder_jobs import ScanOperations
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict, FolderReader, ScanStore
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Watchlists import delivery, folder_access, folder_rules, folder_scan
from tldw_Server_API.app.core.Watchlists.folder_jobs import (
    FolderJobs,
    LeaseLost,
    ScanCancelled,
    ScanClaim,
    dispatch_pending,
    enqueue_scan,
)
from tldw_Server_API.app.core.Watchlists.folder_scan import FolderScanner
from tldw_Server_API.app.core.Watchlists.folders import FolderService
from tldw_Server_API.app.services import smart_folder_jobs_worker as worker
from tldw_Server_API.tests.Watchlists.test_folder_scan import _add
from tldw_Server_API.tests.Watchlists.test_folder_scope import _draft, _edit, _rule
from tldw_Server_API.tests.Watchlists.test_reader_delivery import _feed, _store
from tldw_Server_API.tests.Watchlists.test_reader_identity import _source

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path) -> WatchlistsDatabase:
    """Install the production schema into an isolated owner store."""
    database = WatchlistsDatabase(124, backend=_store(tmp_path / "folders.db"))
    backfill_reader(database, limit=1)
    return database


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Allow actual dispatch and lease takeover without touching server jobs."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    return JobManager(enforce_leases=True)


def _take(manager: JobManager, worker: str) -> dict[str, Any]:
    """Acquire from the configured production queue."""
    job = manager.acquire_next_job(domain="smart_folders", queue="default", lease_seconds=90, worker_id=worker)
    assert job is not None, "the committed change must dispatch a recoverable Smart Folder job"
    return job


def test_rejoining_source_rejects_old_work(db: WatchlistsDatabase, manager: JobManager) -> None:
    """An interrupted scan cannot publish after a gap, even for exactly the same rule."""
    source = _source(db, "dynamic")
    group = db.create_group("Selected", None, None)
    db.set_source_groups(source.id, [group.id])
    folder = FolderService(db).save(_draft(Scope(group_uids=[group.uid])), None)
    entry = _add(db, source)
    job = _take(manager, "first")

    jobs = FolderJobs(db, manager)
    old = jobs.claim(job)
    assert old.batch().state == "ready"
    db.set_source_groups(source.id, [])
    db.set_source_groups(source.id, [group.id])
    assert FolderService(db).get(folder.uid).rule_revision == folder.rule_revision
    old_result_applied = old.publish()
    assert old_result_applied is False
    assert not FolderScanner(db).members(folder.uid)
    current = jobs.latest(folder.uid)
    assert current["scan_uid"] != str(old.request.scan_uid)
    fresh = _take(manager, "second")
    if fresh["uuid"] != current["job_uid"]:
        fresh = _take(manager, "second")
    assert fresh["uuid"] == current["job_uid"]
    new = jobs.claim(fresh)
    assert new.batch().state == "ready"
    assert new.batch().state == "published"
    (new_match,) = FolderScanner(db).members(folder.uid)
    assert new_match.is_history
    assert new_match.entry_uid == UUID(entry.uid) and new_match.period == 2
    filing_count = int(db.get_item(entry.id).is_read)
    assert filing_count == 0


def test_job_progress_fences_only_when_a_lease_is_supplied(manager: JobManager) -> None:
    """Leave unrelated queued Jobs progress unchanged and reject a replaced worker."""
    job = manager.create_job(domain="smart_folders", queue="default", job_type="scan", owner_user_id="124", payload={})
    assert manager.update_job_progress(job["id"], progress_percent=5)
    row = _take(manager, "owner")
    assert manager.update_job_progress(job["id"], lease_id=row["lease_id"], progress_percent=30)
    assert not manager.update_job_progress(job["id"], lease_id="other", progress_percent=99)
    assert manager.get_job(job["id"])["progress_percent"] == 30


@pytest.fixture
def jobs(db: WatchlistsDatabase, manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> FolderJobs:
    """Route real worker scans to the configured temporary owner's two stores."""
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda owner: db))
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", staticmethod(lambda owner: CollectionsDatabase.from_backend(owner, db.backend))
    )
    monkeypatch.setattr(folder_access, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(folder_access, "get_settings", lambda: SimpleNamespace(SINGLE_USER_FIXED_ID=124))
    return FolderJobs(db, manager)


def _stall_title(
    monkeypatch: pytest.MonkeyPatch, *, wall_seconds: float, cpu_seconds: float, stalls: tuple[int, ...] = (1,)
) -> list[str]:
    """Advance both clocks after a real comparison to separate lost scheduling time from CPU work."""
    wall, cpu = 10.0, 1.0
    visited: list[str] = []
    match = folder_rules._match

    def compare(predicate: Any, fields: dict[str, Any], remaining: float) -> bool | None:
        nonlocal wall, cpu
        result = match(predicate, fields, remaining)
        visited.append(fields["title"])
        if fields["title"] == "Physics delayed" and visited.count("Physics delayed") in stalls:
            wall += wall_seconds
            cpu += cpu_seconds
        return result

    monkeypatch.setattr(folder_rules, "monotonic", lambda: wall)
    monkeypatch.setattr(folder_scan, "monotonic", lambda: wall)
    monkeypatch.setattr(folder_scan, "thread_time", lambda: cpu)
    monkeypatch.setattr(folder_rules, "_match", compare)
    return visited


@pytest.mark.parametrize("unavailable", ["missing", "start", "finish"])
def test_worker_clock_failure_preserves_deadline(monkeypatch: pytest.MonkeyPatch, unavailable: str) -> None:
    """Losing an optional CPU sample cannot break matching or justify a replay."""
    _stall_title(monkeypatch, wall_seconds=0.150, cpu_seconds=0.001)
    samples = iter([1.0] if unavailable == "finish" else [])

    def cpu_clock() -> float:
        sample = next(samples, None)
        if sample is None:
            raise OSError("thread clock unavailable")
        return sample

    monkeypatch.setattr(folder_scan, "thread_time", None if unavailable == "missing" else cpu_clock)
    rule = _rule()
    late = folder_scan._worker_literal(rule, {"title": "Physics delayed"})
    assert late.truth is None and late.reasons[0].issue == "timeout"
    assert folder_scan._worker_literal(rule, {"title": "Physics current"}).truth


@pytest.mark.asyncio
async def test_worker_replay_limit_survives_a_successful_page(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second interrupted page on the same claim must follow normal pending handling."""
    source = _source(jobs.db, "two-pages")
    for _ in range(2):
        _add(jobs.db, source, "Physics delayed")
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    monkeypatch.setattr(ScanClaim, "batch", partialmethod(ScanClaim.batch, limit=1))
    visited = _stall_title(monkeypatch, wall_seconds=0.15, cpu_seconds=0.001, stalls=(1, 3))
    with pytest.raises(worker.ScanError, match="evaluation_pending"):
        await worker.handle_folder_job(_take(jobs.manager, "two-pages"))
    assert len(visited) == 3
    assert not FolderScanner(jobs.db).members(folder.uid)


@pytest.mark.asyncio
async def test_worker_retries_interrupted_page_from_committed_cursor(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An off-CPU stall drops the whole page. Its retry must see a new retention decision."""
    db = jobs.db
    source = _source(db, "rebuild")
    delayed = _add(db, source, "Physics delayed")
    current = _add(db, source, "Physics current")
    prior = _add(db, source, "Physics checkpoint")
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    visited = _stall_title(monkeypatch, wall_seconds=0.150, cpu_seconds=0.001)
    first = _take(jobs.manager, "first")
    claim = jobs.claim(first)
    page = claim.batch(limit=1, progress_only=True)
    assert page.processed == 1 and page.next_cursor
    assert jobs.manager.release_job(first["id"], worker_id="first", lease_id=first["lease_id"], enforce=True)

    step = worker._step
    checkpoints = []

    def observe(attempt: ScanClaim, owner: int) -> bool:
        saved = ScanStore(db, None, attempt.request.scan_uid).checkpoint()
        checkpoints.append((saved["cursor"], saved["processed"]))
        if len(checkpoints) == 2:
            db.update_item_flags(delayed.id, status="ignored")
        return step(attempt, owner)

    monkeypatch.setattr(worker, "_step", observe)
    job = _take(jobs.manager, "restart")
    result = await worker.handle_folder_job(job)
    assert result == {"state": "completed", "scan_uid": str(claim.request.scan_uid)}
    assert checkpoints[:2] == [(page.next_cursor, 1)] * 2
    assert visited == ["Physics checkpoint", "Physics current", "Physics delayed", "Physics current"]
    assert {item.entry_uid for item in FolderScanner(db).members(folder.uid)} == {UUID(prior.uid), UUID(current.uid)}
    assert await worker.handle_folder_job(job) == result
    assert FolderReader(db, None).summary(folder.uid)["publication"] == 1
    assert not any(db.get_item(item.id).is_read for item in (prior, current, delayed))


@pytest.mark.asyncio
async def test_worker_rechecks_owner_before_retrying_interrupted_page(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An account disabled after the first comparison must not see a second attempt."""
    _add(jobs.db, _source(jobs.db, "revoked"), "Physics delayed")
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    visited = _stall_title(monkeypatch, wall_seconds=0.150, cpu_seconds=0.001)

    async def active(owner: int) -> bool:
        return not visited

    monkeypatch.setattr(folder_access, "active_owner", active)
    with pytest.raises(worker.ScanError, match="owner_inactive"):
        await worker.handle_folder_job(_take(jobs.manager, "revoked"))
    assert visited == ["Physics delayed"]
    status = jobs.latest(folder.uid)
    assert status and status["reason_code"] == "owner_inactive" and status["processed"] == 0
    assert FolderService(jobs.db).get(folder.uid).active_revision is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operator", "wall_seconds", "cpu_seconds", "attempts"),
    [
        ("contains", 0.150, 0.001, 2),
        ("contains", 0.150, 0.150, 1),
        ("contains", 0.270, 0.150, 1),
        ("contains", 0.150, 0.060, 1),
        ("regex", 0.150, 0.001, 1),
    ],
    ids=["repeated-interruption", "cpu-overrun", "mixed-overrun", "short-interruption", "regex"],
)
async def test_worker_does_not_publish_unresolved_title_timeout(
    jobs: FolderJobs,
    monkeypatch: pytest.MonkeyPatch,
    operator: str,
    wall_seconds: float,
    cpu_seconds: float,
    attempts: int,
) -> None:
    """Retry an interrupted literal once, but never grant extra time to regexes or CPU overruns."""
    db = jobs.db
    item = _add(db, _source(db, "timeout"), "Physics delayed")
    rule = Rule.model_validate({"type": "predicate", "field": "title", "operator": operator, "value": "Physics"})
    folder = FolderService(db).save(_draft(Scope(mode="all")).model_copy(update={"rule": rule}), None)
    visited = _stall_title(
        monkeypatch, wall_seconds=wall_seconds, cpu_seconds=cpu_seconds, stalls=tuple(range(1, attempts + 1))
    )
    job = _take(jobs.manager, "timeout")
    with pytest.raises(worker.ScanError, match="evaluation_pending"):
        await worker.handle_folder_job(job)
    assert visited == ["Physics delayed"] * attempts
    uid = UUID(job["payload"]["scan_uid"])
    status = jobs.operation(uid)
    assert (status["state"], status["reason_code"]) == ("failed", "evaluation_pending")
    progress = FolderScanner(db).progress(uid)
    assert progress.state == "pending" and progress.pending == 1 and not progress.complete
    assert FolderService(db).get(folder.uid).active_revision is None
    assert not FolderScanner(db).members(folder.uid)
    assert not db.get_item(item.id).is_read


def test_lease_takeover_blocks_progress_publication_and_effects(jobs: FolderJobs) -> None:
    """A real Jobs expiry between pages preserves the cursor and disables the original worker."""
    source = _source(jobs.db, "lease")
    entries = [_add(jobs.db, source) for _ in range(2)]
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    first = jobs.manager.acquire_next_job(domain="smart_folders", queue="default", worker_id="one", lease_seconds=3)
    old = jobs.claim(first)
    with pytest.raises(FolderConflict):
        jobs.claim(first)
    checkpoint = old.batch(limit=1)
    old.report(checkpoint)
    assert checkpoint.next_cursor and checkpoint.processed == 1
    expiry = datetime.fromisoformat(first["leased_until"]).replace(tzinfo=timezone.utc)
    time.sleep(max(0, (expiry - datetime.now(timezone.utc)).total_seconds()) + 0.05)
    with pytest.raises(LeaseLost):
        old.batch()
    new = jobs.claim(_take(jobs.manager, "two"))
    assert new.generation == old.generation + 1
    page = new.batch(limit=1)
    new.report(page)
    assert page.processed == 2 and page.state == "ready"
    with pytest.raises(LeaseLost):
        old.report(checkpoint)
    assert jobs.manager.get_job(first["id"])["progress_percent"] == 99
    with pytest.raises(LeaseLost):
        old.publish()
    calls = []
    with jobs.db.transaction() as conn:
        for action in ("provider", "filing"):
            with pytest.raises(LeaseLost):
                old.check(conn)
                calls.append(action)
    assert not calls and not FolderScanner(jobs.db).members(folder.uid)
    assert new.batch().state == "published"
    assert {row.entry_uid for row in FolderScanner(jobs.db).members(folder.uid)} == {UUID(e.uid) for e in entries}


@pytest.mark.asyncio
async def test_renewer_exit_fences_unexpired_handler(jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopping renewal independently must invalidate a worker even with a future lease deadline."""
    FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    job = _take(jobs.manager, "one")

    async def fail_renewal(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(WorkerSDK, "_auto_renew", fail_renewal)
    sdk = worker._FolderWorker(jobs.manager, WorkerConfig(domain="smart_folders", queue="default", worker_id="one"))
    lost = job["_lease_lost"] = threading.Event()
    old = jobs.claim(job, lost=lost)
    await sdk._auto_renew(job)
    with pytest.raises(LeaseLost):
        old.batch()
    assert jobs.operation(old.request.scan_uid)["processed"] == 0


@pytest.mark.asyncio
async def test_interrupted_dispatch_recovers_without_new_feed(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate a crash after Jobs commits but before the outbox acknowledgement."""
    db = jobs.db
    _add(db, _source(db, "one"))

    def crash(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(ScanOperations, "dispatched", crash)
        folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    pending = jobs.latest(folder.uid)
    assert pending["job_uid"] is None and pending["state"] == "dispatching"
    stop = asyncio.Event()

    async def owners() -> Any:
        yield 124
        stop.set()

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    await asyncio.wait_for(worker.recover_pending(stop), timeout=5)
    assert jobs.latest(folder.uid)["state"] == "queued"
    assert len(jobs.manager.list_jobs(domain="smart_folders")) == 1
    job = _take(jobs.manager, "new")
    result = await worker.handle_folder_job(job)
    assert result == {"state": "completed", "scan_uid": pending["scan_uid"]}
    assert jobs.manager.get_job(job["id"])["progress_percent"] == 100
    assert len(FolderScanner(db).members(folder.uid)) == 1
    assert await worker.handle_folder_job(job) == result


@pytest.mark.asyncio
async def test_preview_job_contains_only_owner_bound_reference(jobs: FolderJobs) -> None:
    """A server-side draft stays private across duplicate enqueue, a worker and status."""
    request = ScanRequest(mode="preview", draft=_draft(Scope(mode="all")))
    uid = enqueue_scan("124", request)
    assert jobs.enqueue(request) == uid
    job = _take(jobs.manager, "preview")
    assert job["payload"] == {"scan_uid": str(request.scan_uid)}
    assert job["owner_user_id"] == "124" and job["uuid"] == uid
    assert "physics" not in str(job)
    with pytest.raises(FolderConflict, match="invalid_folder_job"):
        jobs.claim({**job, "owner_user_id": "125"})
    other = FolderJobs(WatchlistsDatabase(125, backend=jobs.db.backend), jobs.manager)
    with pytest.raises(KeyError):
        other.operation(request.scan_uid)
    assert (await worker.handle_folder_job(job))["state"] == "completed"
    status = jobs.operation(request.scan_uid)
    assert "request" not in status and "physics" not in str(status)
    assert FolderScanner(jobs.db).progress(request.scan_uid).complete


def test_cancel_and_retry_never_reauthorize_replaced_rules(jobs: FolderJobs) -> None:
    """Neither cancellation nor retry can activate a stale revision."""
    service = FolderService(jobs.db)
    folder = service.save(_draft(Scope(mode="all")), None)
    old = jobs.claim(_take(jobs.manager, "cancel"))
    old.batch()
    uid = old.request.scan_uid
    assert jobs.cancel(uid)["state"] == "cancelled"
    with pytest.raises(ScanCancelled):
        old.batch()
    assert service.get(folder.uid).active_revision is None
    retried = jobs.retry(uid)
    assert retried["scan_uid"] != str(uid) and retried["state"] == "queued"
    jobs.cancel_folder(folder.uid)
    service.save(_edit(folder, rule=_rule("biology")), folder.revision)
    with pytest.raises(FolderConflict):
        jobs.retry(uid)


def test_pause_resume_revokes_the_previous_claim(jobs: FolderJobs) -> None:
    """A pause and resume between pages cannot restore the old processing authority."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    old = jobs.claim(_take(jobs.manager, "one"))
    old.batch()
    with jobs.db.transaction() as conn:
        ScanOperations(jobs.db, conn).pause_processing(folder.uid, True)
    paused = FolderService(jobs.db).get(folder.uid)
    with pytest.raises(FolderConflict, match="processing_paused"):
        jobs.enqueue(ScanRequest(mode="rebuild", folder_uid=folder.uid, scope_version=paused.scope_version, revision=1))
    with jobs.db.transaction() as conn:
        ScanOperations(jobs.db, conn).pause_processing(folder.uid, False)
    assert not old.publish()
    assert jobs.latest(folder.uid)["scan_uid"] != str(old.request.scan_uid)


def test_failed_transaction_does_not_wake_dispatch(jobs: FolderJobs) -> None:
    """A nested save must not escape the caller's rolled back transaction."""
    with pytest.raises(RuntimeError, match="interrupted"):
        with jobs.db.transaction():
            FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
            raise RuntimeError("interrupted")
    assert not jobs.store.pending(1)
    assert not jobs.manager.list_jobs(domain="smart_folders")


def test_last_fence_rolls_back_publication_after_renewal_loss(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loss after the cursor update must roll back publication and that checkpoint together."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    claim = jobs.claim(_take(jobs.manager, "publisher"))
    claim.batch()
    checkpoint = claim._checkpoint

    def interrupt(conn: Any, page: Any) -> None:
        checkpoint(conn, page)
        claim.lost.set()

    monkeypatch.setattr(claim, "_checkpoint", interrupt)
    with pytest.raises(LeaseLost):
        claim.batch()
    assert FolderService(jobs.db).get(folder.uid).active_revision is None
    assert jobs.operation(claim.request.scan_uid)["state"] == "running"
    assert FolderScanner(jobs.db).progress(claim.request.scan_uid).state == "ready"


@pytest.mark.asyncio
async def test_worker_sanitizes_failure_and_rechecks_active_owner(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disable a user between a ready page and publication, keeping private text out of Jobs."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    calls = iter((True, False))

    async def active(owner: int) -> bool:
        return next(calls)

    monkeypatch.setattr(folder_access, "active_owner", active)
    with pytest.raises(worker.ScanError, match="owner_inactive"):
        await worker.handle_folder_job(_take(jobs.manager, "worker"))
    assert jobs.latest(folder.uid)["reason_code"] == "owner_inactive"
    assert FolderService(jobs.db).get(folder.uid).active_revision is None


@pytest.mark.asyncio
async def test_shutdown_releases_an_interrupted_lease_once(jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop arriving mid-scan must allow exactly one new worker to continue."""
    FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    stop = asyncio.Event()
    released = []
    release = JobManager.release_job

    def record(manager: JobManager, job_id: int, **kwargs: Any) -> bool:
        released.append(job_id)
        return release(manager, job_id, **kwargs)

    async def interrupt(job: dict[str, Any]) -> dict[str, Any]:
        stop.set()
        await asyncio.wait_for(asyncio.to_thread(job.setdefault("_lease_lost", threading.Event()).wait, 2), timeout=3)
        raise LeaseLost("interrupted")

    async def no_owners() -> Any:
        for owner in ():
            yield owner

    monkeypatch.setattr(worker, "active_reader_owners", no_owners)
    monkeypatch.setattr(JobManager, "release_job", record)
    fail = Mock()
    monkeypatch.setattr(JobManager, "fail_job", fail)
    monkeypatch.setattr(worker, "handle_folder_job", interrupt)
    await asyncio.wait_for(worker.run_smart_folder_worker(stop), timeout=6)
    fail.assert_not_called()
    assert released == [_take(jobs.manager, "replacement")["id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["cancel", "stop"])
async def test_shutdown_during_blocked_acquisition_releases_only_the_late_lease(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch, shutdown: str
) -> None:
    """Keep the acquired result while the polling task is stopped before handler dispatch."""
    FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    manager = jobs.manager
    sdk = WorkerSDK(
        manager, WorkerConfig(domain="smart_folders", queue="default", worker_id="late", offload_db_calls=True)
    )
    entered = threading.Event()
    finish = threading.Event()
    acquire = manager.acquire_next_job
    release = manager.release_job
    leases = []
    releases = []
    handled = []

    def blocked(**kwargs: Any) -> dict[str, Any]:
        result = acquire(**kwargs)
        leases.append(result)
        entered.set()
        if not finish.wait(5):
            raise TimeoutError("blocked acquisition")
        return result

    def record(job_id: int, **kwargs: Any) -> bool:
        releases.append((job_id, kwargs["worker_id"], kwargs["lease_id"], kwargs["enforce"]))
        return release(job_id, **kwargs)

    async def handle(job: dict[str, Any]) -> dict[str, Any]:
        handled.append(job["id"])
        return {}

    monkeypatch.setattr(manager, "acquire_next_job", blocked)
    monkeypatch.setattr(manager, "release_job", record)
    task = asyncio.create_task(sdk.run(handler=handle))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        if shutdown == "cancel":
            task.cancel()
        else:
            sdk.stop()
        await asyncio.sleep(0)
    finally:
        finish.set()
    if shutdown == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
    else:
        await asyncio.wait_for(task, timeout=3)
    (lease,) = leases
    assert not handled
    assert releases == [(lease["id"], "late", lease["lease_id"], True)]
    assert manager.get_job(lease["id"])["status"] == "queued"


@pytest.mark.asyncio
async def test_missing_or_inactive_owner_fails_before_store_access(jobs: FolderJobs) -> None:
    """Refuse ownerless and disabled jobs without resolving any private inputs."""
    with pytest.raises(worker.ScanError, match="missing_owner"):
        await worker.handle_folder_job({})
    with pytest.raises(worker.ScanError, match="owner_inactive"):
        await worker.handle_folder_job(
            {"domain": "smart_folders", "queue": "default", "job_type": "scan", "owner_user_id": "125"}
        )


@pytest.mark.asyncio
async def test_delivery_commit_launches_targeted_scan(jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    """An accepted WebSub delivery and its input change can recover independently of future polls."""
    db = jobs.db
    source = _feed(db, "standalone")
    monkeypatch.setattr(delivery, "_direct_default", lambda owner: False)
    folder = FolderService(db).save(_draft(Scope(mode="all")), None)
    await worker.handle_folder_job(_take(jobs.manager, "initial"))
    with CollectionsDatabase.for_user(124) as collections:
        entry = delivery.DeliveryService(db, collections).register(
            UUID(source.uid), {"guid": "guid", "title": "Physics", "url": "https://example.org/paper"}, monitor_uid=None
        )
    assert entry
    assert jobs.latest(folder.uid)["mode"] == "incremental"
    incremental = _take(jobs.manager, "incremental")
    assert "Physics" not in str(incremental)
    await worker.handle_folder_job(incremental)
    assert [m.entry_uid for m in FolderScanner(db).members(folder.uid)] == [entry]
    assert dispatch_pending(db) == 0


@pytest.mark.asyncio
async def test_start_and_stop_single_worker(monkeypatch: pytest.MonkeyPatch, jobs: FolderJobs) -> None:
    """Verify the Watchlists route starts one real SDK and quiesces its inventory and poller."""
    from tldw_Server_API.app.services.startup_content_jobs_pollers import provide_content_jobs_worker_specs

    spec = next(spec for spec in provide_content_jobs_worker_specs() if spec.name == "smart_folder_jobs_task")
    context = SimpleNamespace(test_mode=False, route_enabled=lambda route: route == "watchlists")
    assert spec.enabled(context)
    context.route_enabled = lambda route: False
    assert not spec.enabled(context)
    stop = asyncio.Event()
    calls = []

    async def owners() -> Any:
        calls.append("inventory")
        yield 124
        stop.set()

    monkeypatch.setattr(worker, "active_reader_owners", owners)
    await asyncio.wait_for(worker.run_smart_folder_worker(stop), timeout=5)
    assert calls == ["inventory"]


def test_loss_during_projection_validation_rolls_back_publication(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An independent renewal exit can happen while waiting on the projection lock."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    claim = jobs.claim(_take(jobs.manager, "one"))
    version = folder_scan.article_change_version

    def interrupt(*args: Any, **kwargs: Any) -> int:
        result = version(*args, **kwargs)
        if kwargs.get("lock"):
            claim.lost.set()
        return result

    with CollectionsDatabase.for_user(124) as collections:
        claim.batch(collections)
        monkeypatch.setattr(folder_scan, "article_change_version", interrupt)
        with pytest.raises(LeaseLost):
            claim.batch(collections)
    assert claim.lost.is_set()
    assert FolderService(jobs.db).get(folder.uid).active_revision is None
    assert jobs.operation(claim.request.scan_uid)["state"] == "running"
    assert FolderScanner(jobs.db).progress(claim.request.scan_uid).state == "ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("loss", ["renewal", "takeover"])
async def test_late_failure_cannot_block_replacement(
    jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    """Lose ownership before a safe error is written and before generation changes."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    original = _take(jobs.manager, "old")
    replacement = []

    def switch_lease() -> None:
        assert jobs.manager.release_job(original["id"], worker_id="old", lease_id=original["lease_id"])
        replacement.append(_take(jobs.manager, "new"))

    def late_failure(claim: Any, owner: int) -> bool:
        if loss == "takeover":
            switch_lease()
        else:
            claim.lost.set()
        raise worker.ScanError("owner_inactive")

    monkeypatch.setattr(worker, "_step", late_failure)
    with pytest.raises((LeaseLost, worker.ScanError)):
        await worker.handle_folder_job(original)
    assert jobs.latest(folder.uid)["state"] == "running"
    if not replacement:
        switch_lease()
    assert jobs.claim(replacement[0]).batch().state == "ready"


def test_quarantined_scan_can_be_retried(jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a safe terminal state even when Jobs quarantines a retryable exception."""
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    row = _take(jobs.manager, "one")
    claim = jobs.claim(row)
    jobs.manager.fail_job(
        row["id"], worker_id="one", lease_id=row["lease_id"], retryable=True, error="private driver details"
    )
    assert jobs.manager.get_job(row["id"])["status"] == "quarantined"
    status = jobs.operation(claim.request.scan_uid)
    assert status["state"] == "failed" and status["reason_code"] == "scan_failed"
    assert "private" not in str(status)
    assert jobs.retry(claim.request.scan_uid)["state"] == "queued"


@pytest.mark.asyncio
async def test_invalid_job_reference_does_not_requeue(jobs: FolderJobs) -> None:
    """A second Jobs row referencing an existing operation cannot claim its authorization."""
    folder = FolderService(jobs.db).save(_draft(Scope(mode="all")), None)
    reference = jobs.latest(folder.uid)
    jobs.manager.create_job(
        domain="smart_folders",
        queue="default",
        job_type="scan",
        owner_user_id="124",
        priority=1,
        payload={"scan_uid": reference["scan_uid"]},
    )
    unauthorized = _take(jobs.manager, "old")
    assert unauthorized["uuid"] != reference["job_uid"]
    with pytest.raises(worker.ScanError, match="invalid_folder_job") as failure:
        await worker.handle_folder_job(unauthorized)
    assert not failure.value.retryable
    assert jobs.claim(_take(jobs.manager, "valid")).batch().state == "ready"


@pytest.mark.asyncio
async def test_worker_renews_before_configured_cap(jobs: FolderJobs, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment can cap the requested 120-second lease below the normal SDK renewal delay."""
    monkeypatch.setenv("JOBS_LEASE_MAX_SECONDS", "45")
    sdk = worker._FolderWorker(
        jobs.manager,
        WorkerConfig(
            domain="smart_folders", queue="default", worker_id="capped", lease_seconds=120, offload_db_calls=True
        ),
    )
    delays = []

    async def observe(delay: float) -> None:
        delays.append(delay)
        sdk.stop()

    monkeypatch.setattr(sdk, "_sleep", observe)
    await sdk._auto_renew({"id": 234, "lease_id": "capped"})
    assert len(delays) == 1 and 0 < delays[0] < 45


@pytest.mark.asyncio
async def test_worker_offloads_jobs_io_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track each SDK database call independently while the async handler stays on the AuthNZ loop."""
    event_thread = threading.get_ident()
    stop = asyncio.Event()
    renewed = threading.Event()
    threads = []
    queue = iter((1, 2))

    class Manager:
        def should_enforce_leases(self) -> bool:
            return True

        def acquire_next_job(self, **kwargs: Any) -> dict[str, Any] | None:
            threads.append(("acquire", threading.get_ident()))
            index = next(queue, None)
            return {"id": index, "lease_id": str(index)} if index else None

        def renew_job_lease(self, **kwargs: Any) -> bool:
            threads.append(("renew", threading.get_ident()))
            renewed.set()
            return False

        def fail_job(self, *args: Any, **kwargs: Any) -> bool:
            threads.append(("fail", threading.get_ident()))
            return True

        def complete_job(self, *args: Any, **kwargs: Any) -> bool:
            threads.append(("complete", threading.get_ident()))
            return True

    async def no_owners() -> Any:
        for owner in ():
            yield owner

    async def handle(job: dict[str, Any]) -> dict[str, Any]:
        assert threading.get_ident() == event_thread
        if job["id"] == 1:
            assert await asyncio.to_thread(renewed.wait, 2)
            raise worker.ScanError("invalid_folder_job")
        stop.set()
        return {}

    async def immediate(self: Any, delay: float) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr(worker, "JobManager", lambda **kwargs: Manager())
    monkeypatch.setattr(worker, "active_reader_owners", no_owners)
    monkeypatch.setattr(worker, "handle_folder_job", handle)
    monkeypatch.setattr(WorkerSDK, "_sleep_chunked", immediate)
    await asyncio.wait_for(worker.run_smart_folder_worker(stop), timeout=5)
    assert {action for action, _ in threads} == {"acquire", "renew", "fail", "complete"}
    assert all(thread != event_thread for _, thread in threads)
