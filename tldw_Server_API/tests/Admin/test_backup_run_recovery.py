"""Exercise scheduled-backup handoffs across independent AuthNZ, Jobs and archive commits."""

import asyncio
import sqlite3
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Admin_Backups.backup_schedule_jobs import (
    BACKUP_SCHEDULE_DOMAIN,
    BACKUP_SCHEDULE_JOB_TYPE,
    backup_schedule_queue,
    build_backup_schedule_idempotency_key,
    build_backup_schedule_job_payload,
    build_backup_schedule_run_slot_key,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.backup_schedules_repo import AuthnzBackupSchedulesRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import admin_data_ops_service as snapshots
from tldw_Server_API.app.services.admin_backup_jobs_worker import handle_backup_schedule_job
from tldw_Server_API.app.services.admin_backup_scheduler import _AdminBackupScheduler


@pytest.fixture(params=["sqlite", "postgres"])
async def stores(request, tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_BACKUP_JOBS_QUEUE", "default")
    if request.param == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
        jobs = JobManager(backend="postgres", db_url=url)
    else:
        url = f"sqlite:///{tmp_path / 'auth.db'}"
        jobs = JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")
    settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=url)
    pools = [DatabasePool(settings), DatabasePool(settings)]
    try:
        for pool in pools:
            await pool.initialize()
        repos = [AuthnzBackupSchedulesRepo(pool) for pool in pools]
        await repos[0].ensure_schema()
        yield repos[0], repos[1], jobs
    finally:
        for pool in pools:
            await pool.close()


async def create_schedule(repo, due):
    return await repo.create_schedule(
        dataset="authnz",
        target_user_id=None,
        frequency="daily",
        time_of_day=(due + timedelta(hours=2)).strftime("%H:%M"),
        timezone="UTC",
        anchor_day_of_week=None,
        anchor_day_of_month=None,
        retention_count=2,
        created_by_user_id=None,
        updated_by_user_id=None,
        next_run_at=due.isoformat(),
    )


def acquire(jobs, worker):
    job = jobs.acquire_next_job(
        domain=BACKUP_SCHEDULE_DOMAIN,
        queue=backup_schedule_queue(),
        lease_seconds=60,
        worker_id=worker,
        job_type=BACKUP_SCHEDULE_JOB_TYPE,
    )
    assert job  # nosec B101
    return job


def release(jobs, job, worker):
    assert jobs.release_job(job["id"], worker_id=worker, lease_id=job["lease_id"], enforce=True)  # nosec B101


async def dispatched(stores):
    repo, _, jobs = stores
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    await _AdminBackupScheduler(repo=repo, jobs=jobs)._run_schedule(schedule["id"])
    dispatched_schedule = await repo.get_schedule(schedule["id"])
    assert not dispatched_schedule["last_error"], dispatched_schedule["last_error"]  # nosec B101
    return schedule, acquire(jobs, "first")


@pytest.mark.parametrize("interrupted_after", ["claim", "jobs"])
async def test_restart_recovers_claim_with_two_schedulers(stores, monkeypatch, interrupted_after):
    repo, reopened, jobs = stores
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    first = _AdminBackupScheduler(repo=repo, jobs=jobs)

    class ProcessExit(BaseException):
        pass

    def crash(*args, **kwargs):
        raise ProcessExit()

    with monkeypatch.context() as patch:
        if interrupted_after == "claim":
            claim_slot = repo.claim_run_slot

            async def exit_after_claim(**kwargs):
                await claim_slot(**kwargs)
                raise ProcessExit()

            patch.setattr(repo, "claim_run_slot", exit_after_claim)
        else:
            patch.setattr(repo, "mark_run_queued", crash)
        with pytest.raises(ProcessExit):
            await first._run_schedule(schedule["id"])
    original = await repo.db_pool.fetchone(
        "SELECT id,job_id FROM backup_schedule_runs WHERE schedule_id=?", schedule["id"]
    )
    assert original and original["job_id"] is None  # nosec B101
    before = jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN)
    assert len(before) == int(interrupted_after == "jobs")  # nosec B101
    selected_queue = ContextVar("backup_recovery_queue", default="default")
    monkeypatch.setattr("tldw_Server_API.app.services.admin_backup_scheduler.backup_schedule_queue", selected_queue.get)
    rendezvous = Barrier(2, timeout=5)
    lookup = jobs.get_job_or_archived_by_idempotency_key

    def read_before_either_dispatcher_enqueues(**scope):
        result = lookup(**scope)
        rendezvous.wait()
        return result

    monkeypatch.setattr(jobs, "get_job_or_archived_by_idempotency_key", read_before_either_dispatcher_enqueues)

    async def recover(store, queue):
        selected_queue.set(queue)
        await _AdminBackupScheduler(repo=store, jobs=jobs)._run_schedule(schedule["id"])

    await asyncio.gather(recover(repo, "high"), recover(reopened, "low"))
    saved = jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN)
    assert len(saved) == 1  # nosec B101
    assert saved[0]["queue"] in ({"default"} if before else {"high", "low"})  # nosec B101
    run = await repo.get_run(original["id"])
    assert run["job_id"] == str(saved[0]["id"])  # nosec B101
    if before:
        assert before[0]["id"] == saved[0]["id"]  # nosec B101
    rows = await repo.db_pool.fetchall("SELECT id FROM backup_schedule_runs WHERE schedule_id=?", schedule["id"])
    assert [r["id"] for r in rows] == [original["id"]]  # nosec B101
    parent = await repo.get_schedule(schedule["id"])
    expected = first._service.compute_next_run_at(schedule, from_time=due + timedelta(seconds=61))
    assert datetime.fromisoformat(parent["next_run_at"]) == datetime.fromisoformat(expected)  # nosec B101


async def test_redelivery_replays_real_archive_without_second_retention(stores, tmp_path, monkeypatch):
    repo, reopened, jobs = stores
    schedule, job = await dispatched(stores)
    source = tmp_path / "source.db"
    archive = tmp_path / "archives"
    archive.mkdir()
    for name in ("oldest.db", "previous.db"):
        (archive / name).write_bytes(b"previous restore point")
    with sqlite3.connect(source) as conn:
        conn.execute("CREATE TABLE proof(value TEXT)")
        conn.execute("INSERT INTO proof VALUES ('real snapshot')")

    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(archive))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setattr(snapshots, "_resolve_dataset_db_path", lambda *args: (str(source), None))
    monkeypatch.setattr(snapshots, "_backup_dir_for_dataset", lambda *args: str(archive))
    prunes = []
    prune = snapshots._prune_backups

    def count_retention(*args):
        prunes.append(args)
        return prune(*args)

    monkeypatch.setattr(snapshots, "_prune_backups", count_retention)
    first = await handle_backup_schedule_job(job, repo=repo)
    release(jobs, job, "first")  # Domain result committed before the missing Jobs acknowledgement.
    redelivered = acquire(jobs, "second")
    assert redelivered["lease_id"] != job["lease_id"]  # nosec B101
    assert await handle_backup_schedule_job(redelivered, repo=reopened) == first  # nosec B101
    assert len(prunes) == 1  # nosec B101
    assert first["schedule_id"] == schedule["id"]  # nosec B101
    with sqlite3.connect(archive / first["backup_id"]) as snapshot:
        assert snapshot.execute("SELECT value FROM proof").fetchone()[0] == "real snapshot"  # nosec B101


async def test_overlapping_deliveries_share_result_and_unrelated_auth_writes_continue(stores):
    repo, reopened, jobs = stores
    schedule, job = await dispatched(stores)
    entered, finish = Event(), Event()
    calls = []

    def publish(**_):
        calls.append(len(calls) + 1)
        entered.set()
        if not finish.wait(8):
            raise RuntimeError("test writer did not resume")
        return SimpleNamespace(filename=f"part-{calls[-1]}.db", dataset="authnz", user_id=None)

    first = asyncio.create_task(handle_backup_schedule_job(job, repo=repo, create_backup_snapshot_fn=publish))
    try:
        assert await asyncio.to_thread(entered.wait, 4)  # nosec B101
        release(jobs, job, "first")
        next_job = acquire(jobs, "second")
        second = asyncio.create_task(
            handle_backup_schedule_job(next_job, repo=reopened, create_backup_snapshot_fn=publish)
        )
        # This update must be able to commit while the first archive is still writing.
        await asyncio.wait_for(reopened.pause_schedule(schedule["id"], updated_by_user_id=None), 2)
    finally:
        finish.set()
    assert await second == await first  # nosec B101
    assert calls == [1]  # nosec B101


async def test_failure_retries_and_late_history_cannot_reopen_success(stores):
    repo, reopened, jobs = stores
    schedule, job = await dispatched(stores)

    def fail(**_):
        raise OSError("disk unavailable")

    with pytest.raises(OSError, match="disk unavailable"):
        await handle_backup_schedule_job(job, repo=repo, create_backup_snapshot_fn=fail)
    assert (await repo.get_run(job["payload"]["run_id"]))["status"] == "failed"  # nosec B101
    release(jobs, job, "first")
    retry = acquire(jobs, "second")
    calls = []

    def publish(**_):
        calls.append(True)
        return SimpleNamespace(filename="recovered.db", dataset="authnz", user_id=None)

    succeeded = await handle_backup_schedule_job(retry, repo=reopened, create_backup_snapshot_fn=publish)
    run_id = succeeded["run_id"]
    original = await reopened.get_run(run_id)
    await repo.mark_run_running(run_id=run_id)
    await repo.mark_run_failed(run_id=run_id, error="stale callback")
    assert await repo.get_run(run_id) == original  # nosec B101
    assert (await repo.get_schedule(schedule["id"]))["last_status"] == "succeeded"  # nosec B101
    assert calls == [True]  # nosec B101


async def test_rapid_worker_finishes_before_scheduler_binds_queued_metadata(stores, monkeypatch):
    repo, worker_repo, jobs = stores
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    original = repo.mark_run_queued
    completed = {}

    async def finish_then_bind(**kwargs):
        job = acquire(jobs, "fast")
        completed.update(
            await handle_backup_schedule_job(
                job,
                repo=worker_repo,
                create_backup_snapshot_fn=lambda **_: SimpleNamespace(
                    filename="fast.db", dataset="authnz", user_id=None
                ),
            )
        )
        return await original(**kwargs)

    monkeypatch.setattr(repo, "mark_run_queued", finish_then_bind)
    await _AdminBackupScheduler(repo=repo, jobs=jobs)._run_schedule(schedule["id"])
    run = await repo.get_run(completed["run_id"])
    parent = await repo.get_schedule(schedule["id"])
    assert (run["status"], parent["last_status"]) == ("succeeded", "succeeded")  # nosec B101
    assert run["job_id"] == parent["last_job_id"] and run["job_id"]  # nosec B101
    assert datetime.fromisoformat(parent["next_run_at"]) > due  # nosec B101


async def test_late_old_slot_updates_its_history_without_changing_latest_parent(stores):
    repo, reopened, _ = stores
    old = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(days=2)
    schedule = await create_schedule(repo, old)

    async def enqueue(slot, job_id):
        run = await repo.claim_run_slot(
            schedule_id=schedule["id"],
            scheduled_for=slot.isoformat(),
            run_slot_key=build_backup_schedule_run_slot_key(schedule_id=schedule["id"], scheduled_for=slot),
            enqueued_at=slot.isoformat(),
        )
        await repo.mark_run_queued(
            run_id=run["id"],
            job_id=job_id,
            next_run_at=(slot + timedelta(days=1)).isoformat(),
            last_run_at=slot.isoformat(),
        )
        await repo.mark_run_running(run_id=run["id"])
        return run["id"]

    early = await enqueue(old, "job-old")
    new_id = await enqueue(old + timedelta(days=1), "job-new")
    await repo.mark_run_succeeded(run_id=new_id)
    latest = await repo.get_schedule(schedule["id"])
    await reopened.mark_run_failed(run_id=early, error="older archive failed")
    await reopened.mark_run_queued(
        run_id=early, job_id="job-old", next_run_at=(old + timedelta(days=1)).isoformat(), last_run_at=old.isoformat()
    )
    assert (await repo.get_run(early))["status"] == "failed"  # nosec B101
    assert (await repo.get_run(new_id))["status"] == "succeeded"  # nosec B101
    assert await repo.get_schedule(schedule["id"]) == latest  # nosec B101


@pytest.mark.parametrize("legacy_status", ["running", "succeeded"])
async def test_legacy_run_without_receipt_reopens_only_unfinished_archive(stores, legacy_status):
    repo, reopened, jobs = stores
    schedule, job = await dispatched(stores)
    run_id = job["payload"]["run_id"]
    await repo.db_pool.execute(
        "UPDATE backup_schedule_runs SET status=?, started_at=enqueued_at WHERE id=?", legacy_status, run_id
    )
    calls = []

    def publish(**_):
        calls.append(True)
        return SimpleNamespace(filename="recovered-legacy.db", dataset="authnz", user_id=None)

    result = await handle_backup_schedule_job(job, repo=reopened, create_backup_snapshot_fn=publish)
    expected_id = "recovered-legacy.db" if legacy_status == "running" else None
    assert result == {
        "status": "succeeded",
        "schedule_id": schedule["id"],
        "run_id": run_id,
        "backup_id": expected_id,
        "dataset": "authnz",
        "user_id": None,
    }  # nosec B101
    assert len(calls) == int(legacy_status == "running")  # nosec B101
    release(jobs, job, "first")
    assert (
        await handle_backup_schedule_job(acquire(jobs, "second"), repo=repo, create_backup_snapshot_fn=publish)
        == result
    )  # nosec B101
    assert len(calls) == int(legacy_status == "running")  # nosec B101


async def test_terminal_unbound_historical_slot_advances_without_creating_a_new_job(stores):
    repo, reopened, jobs = stores
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    claim = await repo.claim_run_slot(
        schedule_id=schedule["id"],
        scheduled_for=due.isoformat(),
        run_slot_key=build_backup_schedule_run_slot_key(schedule_id=schedule["id"], scheduled_for=due),
        enqueued_at=due.isoformat(),
    )
    await repo.db_pool.execute(
        "UPDATE backup_schedule_runs SET status='succeeded', completed_at=enqueued_at WHERE id=?", claim["id"]
    )
    await _AdminBackupScheduler(repo=reopened, jobs=jobs)._run_schedule(schedule["id"])
    assert jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN) == []  # nosec B101
    parent = await repo.get_schedule(schedule["id"])
    assert parent["last_status"] == "succeeded" and parent["last_job_id"] is None  # nosec B101
    assert datetime.fromisoformat(parent["next_run_at"]) > due  # nosec B101


async def historical_job(repo, jobs, worker):
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    claim = await repo.claim_run_slot(
        schedule_id=schedule["id"],
        scheduled_for=due.isoformat(),
        run_slot_key=build_backup_schedule_run_slot_key(schedule_id=schedule["id"], scheduled_for=due),
        enqueued_at=due.isoformat(),
    )
    run_id = claim["id"]
    jobs.create_job(
        domain=BACKUP_SCHEDULE_DOMAIN,
        queue=backup_schedule_queue(),
        job_type=BACKUP_SCHEDULE_JOB_TYPE,
        owner_user_id=None,
        payload=build_backup_schedule_job_payload(
            schedule_id=schedule["id"],
            run_id=run_id,
            scheduled_for=due,
            dataset="authnz",
            target_user_id=None,
            retention_count=2,
        ),
        idempotency_key=build_backup_schedule_idempotency_key(schedule_id=schedule["id"], scheduled_for=due),
    )
    return schedule, run_id, acquire(jobs, worker), due


async def test_legacy_acknowledgement_receipt_is_preserved_on_reopen(stores, monkeypatch):
    repo, reopened, jobs = stores
    schedule, run_id, job, _ = await historical_job(repo, jobs, "first")
    await repo.db_pool.execute(
        "UPDATE backup_schedule_runs SET status='succeeded', job_id=? WHERE id=?", str(job["id"]), run_id
    )
    receipt = {
        "status": "succeeded",
        "schedule_id": schedule["id"],
        "run_id": run_id,
        "dataset": "authnz",
        "user_id": None,
        "backup_id": "historical.db",
    }
    assert jobs.complete_job(job["id"], result=receipt, worker_id="first", lease_id=job["lease_id"], enforce=True)  # nosec B101
    recorded = jobs.get_job(job["id"])
    assert recorded["result"] == receipt  # nosec B101

    async def pool():
        return reopened.db_pool

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", pool)

    def unexpected(**_):
        pytest.fail("successful historical run started a second archive")

    assert await handle_backup_schedule_job(recorded, create_backup_snapshot_fn=unexpected) == receipt  # nosec B101
    assert await handle_backup_schedule_job(job, repo=repo, create_backup_snapshot_fn=unexpected) == receipt  # nosec B101


async def test_cancellation_during_archive_finishes_publication_before_successor(stores):
    repo, reopened, jobs = stores
    _, job = await dispatched(stores)
    entered, finish = Event(), Event()
    writes = []

    def publish(**_):
        entered.set()
        if not finish.wait(6):
            raise RuntimeError("test archive did not resume")
        writes.append(True)
        return SimpleNamespace(filename="finished.db", dataset="authnz", user_id=None)

    task = asyncio.create_task(handle_backup_schedule_job(job, repo=repo, create_backup_snapshot_fn=publish))
    try:
        assert await asyncio.to_thread(entered.wait, 3)  # nosec B101
        task.cancel()
        release(jobs, job, "first")
        recovered = asyncio.create_task(
            handle_backup_schedule_job(acquire(jobs, "second"), repo=reopened, create_backup_snapshot_fn=publish)
        )
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await recovered
    assert result["backup_id"] == "finished.db" and writes == [True]  # nosec B101


async def test_backup_schedule_http_collection_does_not_create_execution_schema(stores):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from tldw_Server_API.app.api.v1.endpoints.admin import admin_data_ops
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    repo, _, _ = stores
    await create_schedule(repo, datetime.now(timezone.utc))
    app = FastAPI()
    app.include_router(admin_data_ops.router)
    app.dependency_overrides[admin_data_ops.get_db_pool] = lambda: repo.db_pool
    app.dependency_overrides[admin_data_ops.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, is_admin=True, roles=["admin"], permissions=["*"]
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(2):
            response = await client.get("/backup-schedules")
            assert response.status_code == 200, response.text  # nosec B101
            assert response.json()["total"] >= 1  # nosec B101
    query = (
        "SELECT to_regclass('backup_schedule_run_state') AS name"
        if repo.db_pool.pool
        else "SELECT name FROM sqlite_master WHERE type='table' AND name='backup_schedule_run_state'"
    )
    row = await repo.db_pool.fetchone(query)
    assert not row or row["name"] is None  # nosec B101


async def test_completed_archived_job_recovers_historical_open_run_after_queue_change(stores, monkeypatch):
    repo, reopened, jobs = stores
    monkeypatch.setenv("ADMIN_BACKUP_JOBS_QUEUE", "high")
    schedule, run_id, job, due = await historical_job(repo, jobs, "archiver")
    original = {
        "status": "succeeded",
        "schedule_id": schedule["id"],
        "run_id": run_id,
        "backup_id": "archived.db",
        "dataset": "authnz",
        "user_id": None,
    }
    assert jobs.complete_job(job["id"], result=original, worker_id="archiver", lease_id=job["lease_id"], enforce=True)  # nosec B101
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")
    monkeypatch.setattr(jobs._clock, "now_utc", lambda: due + timedelta(days=2))
    assert jobs.prune_jobs(older_than_days=0, domain=BACKUP_SCHEDULE_DOMAIN) == 1  # nosec B101
    assert jobs.get_job_or_archived(job["id"])["archived"]  # nosec B101
    monkeypatch.setenv("ADMIN_BACKUP_JOBS_QUEUE", "low")
    await _AdminBackupScheduler(repo=reopened, jobs=jobs)._run_schedule(schedule["id"])
    recovered = await repo.get_run(run_id)
    assert (recovered["job_id"], recovered["status"]) == (str(job["id"]), "succeeded")  # nosec B101
    assert (await repo.get_schedule(schedule["id"]))["last_status"] == "succeeded"  # nosec B101
    assert jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN) == []  # nosec B101

    def unexpected(**_):
        pytest.fail("an archived successful Job triggered another archive")

    assert await handle_backup_schedule_job(job, repo=repo, create_backup_snapshot_fn=unexpected) == original  # nosec B101


async def test_worker_ignores_a_late_previous_attempt_while_retry_is_running(stores):
    repo, reopened, jobs = stores
    _, job = await dispatched(stores)
    run_id = job["payload"]["run_id"]
    first = await repo.mark_run_running(run_id=run_id, job_id=str(job["id"]))
    await repo.mark_run_failed(run_id=run_id, error="first failure", expected_started_at=first["started_at"])
    second = await reopened.mark_run_running(run_id=run_id, job_id=str(job["id"]))
    await repo.mark_run_failed(run_id=run_id, error="late", expected_started_at=first["started_at"])
    assert await repo.get_run(run_id) == second  # nosec B101


async def test_cancelled_job_before_first_delivery_does_not_leave_a_queued_history(stores):
    repo, reopened, jobs = stores
    schedule, job = await dispatched(stores)
    run_id = job["payload"]["run_id"]
    due = job["payload"]["scheduled_for"]
    # Historical split writes bound the Jobs ID but left next_run_at pointing at the old slot.
    next_due = datetime.fromisoformat(due) if repo.db_pool.pool else due
    await repo.db_pool.execute("UPDATE backup_schedules SET next_run_at = ? WHERE id = ?", next_due, schedule["id"])
    assert jobs.cancel_job(job["id"], expected_uuid=job["uuid"], reason="operator cancelled the backup")  # nosec B101
    await _AdminBackupScheduler(repo=reopened, jobs=jobs)._run_schedule(schedule["id"])
    assert (await repo.get_run(run_id))["status"] == "failed"  # nosec B101
    parent = await repo.get_schedule(schedule["id"])
    assert parent["last_status"] == "failed" and datetime.fromisoformat(parent["next_run_at"]) > datetime.fromisoformat(
        due
    )  # nosec B101
    assert jobs.get_job(job["id"])["status"] == "cancelled"  # nosec B101


async def test_admission_error_after_commit_binds_the_real_job(stores, monkeypatch):
    repo, _, jobs = stores
    due = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    schedule = await create_schedule(repo, due)
    create = jobs.create_job

    def lose_reply(**kwargs):
        create(**kwargs)
        raise RuntimeError("admission response interrupted")

    monkeypatch.setattr(jobs, "create_job", lose_reply)
    await _AdminBackupScheduler(repo=repo, jobs=jobs)._run_schedule(schedule["id"])
    (stored,) = jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN)
    parent = await repo.get_schedule(schedule["id"])
    assert (parent["last_job_id"], parent["last_status"]) == (str(stored["id"]), "queued")  # nosec B101
    assert datetime.fromisoformat(parent["next_run_at"]) > due  # nosec B101


async def test_scheduler_start_recovers_an_interrupted_claim_after_long_downtime(stores, monkeypatch):
    from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_MISSED
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    repo, reopened, jobs = stores
    due = datetime.now(timezone.utc) - timedelta(days=2)
    schedule = await create_schedule(repo, due)
    run = await repo.claim_run_slot(
        schedule_id=schedule["id"],
        scheduled_for=due.isoformat(),
        run_slot_key=build_backup_schedule_run_slot_key(schedule_id=schedule["id"], scheduled_for=due),
        enqueued_at=due.isoformat(),
    )
    observed = asyncio.get_running_loop().create_future()
    aps = AsyncIOScheduler(timezone="UTC")
    aps.add_listener(
        lambda event: observed.set_result(event.code), EVENT_JOB_EXECUTED | EVENT_JOB_MISSED | EVENT_JOB_ERROR
    )
    monkeypatch.setattr("tldw_Server_API.app.services.admin_backup_scheduler.AsyncIOScheduler", lambda **_: aps)
    restarted = _AdminBackupScheduler(repo=reopened, jobs=jobs)
    try:
        await restarted.start()
        assert await asyncio.wait_for(observed, timeout=10) == EVENT_JOB_EXECUTED  # nosec B101
        (delivery,) = jobs.list_jobs(domain=BACKUP_SCHEDULE_DOMAIN)
        assert (await repo.get_run(run["id"]))["job_id"] == str(delivery["id"])  # nosec B101
        assert aps.get_job(schedule["id"]).next_run_time > datetime.now(timezone.utc)  # nosec B101
    finally:
        await restarted.stop()


async def test_mark_run_queued_propagates_job_id_mismatch_value_error(stores):
    repo, _, jobs = stores
    schedule, job = await dispatched(stores)
    run_id = job["payload"]["run_id"]
    with pytest.raises(ValueError, match="job_id_mismatch"):
        await repo.mark_run_queued(
            run_id=run_id,
            job_id="other-job-id",
            next_run_at=schedule["next_run_at"],
            last_run_at=schedule["next_run_at"],
        )
