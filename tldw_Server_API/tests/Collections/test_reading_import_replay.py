"""Exercise staging, durable import writes, and recovery through the reading worker."""

import asyncio
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import reading
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Collections import reading_import_jobs_worker as worker
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager

CSV = b"URL,Title,Tags\nhttps://example.com/a,First,red\nhttps://example.com/b,Second,blue\n"


@pytest.fixture
def reading_client(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    app = FastAPI()
    app.include_router(reading.router, prefix="/api/v1")
    for route in reading.router.routes:
        for dependency in route.dependencies:
            app.dependency_overrides[dependency.dependency] = lambda: None
    app.dependency_overrides[reading.get_request_user] = lambda: User(id=222, username="reader")
    app.dependency_overrides[reading.get_job_manager] = lambda: JobManager()
    with TestClient(app) as client:
        yield client


def enqueue(client, data=CSV, *, merge_tags=True, source="instapaper"):
    response = client.post(
        "/api/v1/reading/import", files={"file": ("books.csv", data, "text/csv")},
        data={"source": source, "merge_tags": str(merge_tags).lower()},
    )
    assert response.status_code == 202, response.text  # nosec B101
    job = JobManager().get_job(response.json()["job_id"])
    stage = DatabasePaths.get_user_reading_imports_dir(222) / job["payload"]["file_token"]
    return job["id"], stage


async def run_one(monkeypatch):
    """Use the real worker and SDK; stop polling after one acquisition (also when idle)."""
    original_run = worker.WorkerSDK.run

    async def bounded(sdk, **kwargs):
        acquire = sdk.jm.acquire_next_job

        def once(**filters):
            job = acquire(**filters)
            sdk.stop()
            return job

        sdk.jm.acquire_next_job = once
        await original_run(sdk, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(worker.WorkerSDK, "run", bounded)
        await asyncio.wait_for(worker.run_reading_import_jobs_worker(), timeout=10)


def make_ready(tmp_path, job_id):
    with sqlite3.connect(tmp_path / "jobs.db") as connection:
        connection.execute(
            "UPDATE jobs SET leased_until='2000-01-01 00:00:00', available_at='2000-01-01 00:00:00' WHERE id=?",
            (job_id,),
        )


@pytest.mark.parametrize("merge_tags", [False, True])
async def test_redelivery_after_content_commit_preserves_result_and_user_edits(
    reading_client, tmp_path, monkeypatch, merge_tags,
):
    job_id, stage = enqueue(reading_client, merge_tags=merge_tags)
    with monkeypatch.context() as interrupted:
        def stop_before_settlement(*args, **kwargs):
            raise asyncio.CancelledError
        interrupted.setattr(JobManager, "complete_job", stop_before_settlement)
        with pytest.raises(asyncio.CancelledError):
            await run_one(interrupted)

    assert stage.is_file()  # nosec B101
    db = CollectionsDatabase.for_user(222)
    first = db.get_content_item_by_url("https://example.com/a")
    db.update_content_item(first.id, title="edited after import", tags=["local"])
    make_ready(tmp_path, job_id)
    await run_one(monkeypatch)
    result = reading_client.get(f"/api/v1/reading/import/jobs/{job_id}").json()
    assert (result["status"], result["result"]["imported"], result["result"]["updated"]) == ("completed", 2, 0)  # nosec B101
    with CollectionsDatabase.for_user(222) as reopened:
        rows, total = reopened.list_content_items(origin="reading")
        by_id = {row.id: row for row in rows}
        assert total == 2  # nosec B101
        assert (by_id[first.id].title, by_id[first.id].tags) == ("edited after import", ["local"])  # nosec B101
    assert not stage.exists()  # nosec B101


@pytest.mark.parametrize("interrupt_after", [0, 1])
async def test_cancelled_during_content_writes_resumes(reading_client, tmp_path, monkeypatch, interrupt_after):
    job_id, stage = enqueue(reading_client)
    upsert = CollectionsDatabase.upsert_content_item
    writes = 0

    def interrupt(db, **kwargs):
        nonlocal writes
        if writes == interrupt_after:
            raise asyncio.CancelledError
        writes += 1
        return upsert(db, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(CollectionsDatabase, "upsert_content_item", interrupt)
        with pytest.raises(asyncio.CancelledError):
            await run_one(scoped)
    assert stage.is_file()  # nosec B101
    make_ready(tmp_path, job_id)
    await run_one(monkeypatch)
    result = JobManager().get_job(job_id)
    assert (result["status"], result["result"]["imported"]) == ("completed", 2)  # nosec B101
    assert not stage.exists()  # nosec B101


async def test_permanent_input_error(reading_client, monkeypatch):
    job_id, stage = enqueue(reading_client, b"{invalid json", source="pocket")
    await run_one(monkeypatch)
    assert JobManager().get_job(job_id)["status"] == "failed"  # nosec B101
    assert not stage.exists()  # nosec B101

@pytest.mark.parametrize("threshold, terminal", [(10, "failed"), (2, "quarantined")])
async def test_transient_errors_follow_jobs_retry_policy(reading_client, tmp_path, monkeypatch, threshold, terminal):
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", str(threshold))
    job_id, stage = enqueue(reading_client)

    def unavailable(*args, **kwargs):
        raise OSError("temporary content write failure")

    monkeypatch.setattr(CollectionsDatabase, "upsert_content_item", unavailable)
    jm = JobManager()
    for _ in range(6):
        make_ready(tmp_path, job_id)
        await run_one(monkeypatch)
        row = jm.get_job(job_id)
        if row["status"] == terminal:
            break
        assert row["status"] == "queued" and stage.exists()  # nosec B101
    assert row["status"] == terminal  # nosec B101
    if terminal == "failed":
        assert row["retry_count"] >= row["max_retries"]  # nosec B101
    assert not stage.exists()  # nosec B101


@pytest.mark.parametrize("archive", [False, True])
async def test_restart_reclaims_missed_terminal_cleanup_only(reading_client, monkeypatch, archive):
    job_id, stage = enqueue(reading_client)
    original_unlink = Path.unlink

    def hold(path, *args, **kwargs):
        if path == stage:
            raise OSError("filesystem temporarily busy")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, "unlink", hold)
        await run_one(interrupted)
    jm = JobManager()
    assert jm.get_job(job_id)["status"] == "completed" and stage.exists()  # nosec B101
    if archive:
        monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")
        assert jm.prune_jobs(statuses=["completed"], older_than_days=0, domain="reading") == 1  # nosec B101
    await run_one(monkeypatch)
    assert not stage.exists()  # nosec B101


async def test_transient_partial_write_rolls_back_and_recovers(reading_client, tmp_path, monkeypatch):
    job_id, stage = enqueue(reading_client)
    upsert = CollectionsDatabase.upsert_content_item

    def fail_second(db, **kwargs):
        if kwargs["title"] == "Second":
            raise OSError("temporary storage failure")
        return upsert(db, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(CollectionsDatabase, "upsert_content_item", fail_second)
        await run_one(scoped)
    assert JobManager().get_job(job_id)["status"] == "queued" and stage.is_file()  # nosec B101
    with CollectionsDatabase.for_user(222) as reopened:
        assert reopened.list_content_items(origin="reading")[1] == 0  # nosec B101
    make_ready(tmp_path, job_id)
    await run_one(monkeypatch)
    result = JobManager().get_job(job_id)
    assert (result["status"], result["result"]["imported"]) == ("completed", 2)  # nosec B101
    assert not stage.exists()  # nosec B101


async def test_pre_upgrade_stage_survives_replay(reading_client, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Collections.reading_import_jobs import stage_reading_import_file

    stage = stage_reading_import_file(user_id=222, filename="books.csv", raw_bytes=CSV)
    job = JobManager().create_job(
        domain="reading", queue="default", job_type="reading_import", owner_user_id="222",
        payload={"file_path": stage.name, "filename": "books.csv"},
    )
    with monkeypatch.context() as interrupted:
        def crash(*args, **kwargs):
            raise asyncio.CancelledError
        interrupted.setattr(JobManager, "complete_job", crash)
        with pytest.raises(asyncio.CancelledError):
            await run_one(interrupted)
    make_ready(tmp_path, job["id"])
    await run_one(monkeypatch)
    result = JobManager().get_job(job["id"])
    assert (result["status"], result["result"]["imported"]) == ("completed", 2)  # nosec B101
    assert not list(stage.parent.iterdir())  # nosec B101


async def test_enqueue_reply_lost_after_commit_retains_recoverable_input(reading_client, monkeypatch):
    create = JobManager.create_job

    def committed_then_disconnected(manager, **kwargs):
        create(manager, **kwargs)
        raise ConnectionError("enqueue acknowledgment interrupted")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(JobManager, "create_job", committed_then_disconnected)
        reply = reading_client.post(
            "/api/v1/reading/import", files={"file": ("books.csv", CSV, "text/csv")}
        )
    assert reply.status_code == 202  # nosec B101
    await run_one(monkeypatch)
    row = JobManager().get_job(reply.json()["job_id"])
    assert (row["status"], row["result"]["imported"]) == ("completed", 2)  # nosec B101


@pytest.mark.parametrize("merge_tags, expected", [(False, ["red"]), (True, ["local", "red"])])
async def test_fresh_upload_of_same_bytes_keeps_merge_policy(reading_client, monkeypatch, merge_tags, expected):
    enqueue(reading_client)
    await run_one(monkeypatch)
    with CollectionsDatabase.for_user(222) as db:
        first = db.get_content_item_by_url("https://example.com/a")
        db.update_content_item(first.id, tags=["local"])
    job_id, _ = enqueue(reading_client, merge_tags=merge_tags)
    await run_one(monkeypatch)
    assert JobManager().get_job(job_id)["result"]["updated"] == 2  # nosec B101
    with CollectionsDatabase.for_user(222) as db:
        assert db.get_content_item(first.id).tags == expected  # nosec B101


async def test_queued_cancellation_reclaims_only_cancelled_upload(reading_client, monkeypatch):
    cancelled_id, cancelled_stage = enqueue(reading_client)
    queued_id, queued_stage = enqueue(reading_client)
    jm = JobManager()
    assert jm.cancel_job(cancelled_id)  # nosec B101

    async def stop_before_acquire(self, **kwargs):
        return None

    monkeypatch.setattr(worker.WorkerSDK, "run", stop_before_acquire)
    await worker.run_reading_import_jobs_worker()
    assert jm.get_job(queued_id)["status"] == "queued" and queued_stage.is_file()  # nosec B101
    assert not cancelled_stage.exists()  # nosec B101


async def test_enqueue_sqlite_error_before_commit_cleans_staged_file(reading_client, monkeypatch):
    def fail_before_commit(manager, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(JobManager, "create_job", fail_before_commit)
    reply = reading_client.post(
        "/api/v1/reading/import", files={"file": ("books.csv", CSV, "text/csv")}
    )
    assert reply.status_code == 500  # nosec B101
    assert reply.json()["detail"] == "reading_import_failed"  # nosec B101
    assert list(DatabasePaths.get_user_reading_imports_dir(222).iterdir()) == []  # nosec B101


async def test_enqueue_sqlite_error_after_commit_recovers_job_and_retains_stage(reading_client, monkeypatch):
    create = JobManager.create_job

    def committed_then_db_error(manager, **kwargs):
        create(manager, **kwargs)
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(JobManager, "create_job", committed_then_db_error)
        reply = reading_client.post(
            "/api/v1/reading/import", files={"file": ("books.csv", CSV, "text/csv")}
        )
    assert reply.status_code == 202  # nosec B101
    job_id = reply.json()["job_id"]
    jm = JobManager()
    stage = DatabasePaths.get_user_reading_imports_dir(222) / jm.get_job(job_id)["payload"]["file_token"]
    assert stage.is_file()  # nosec B101
    await run_one(monkeypatch)
    row = jm.get_job(job_id)
    assert (row["status"], row["result"]["imported"]) == ("completed", 2)  # nosec B101
    assert not stage.exists()  # nosec B101


async def test_reclaim_defers_oserror_during_enumeration_and_symlink_checks(reading_client, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Collections.reading_import_jobs import reclaim_settled_reading_imports

    jm = JobManager()

    def broken_enumeration():
        raise OSError("permission denied")
        yield tmp_path  # pragma: no cover

    assert reclaim_settled_reading_imports(jm, broken_enumeration()) is False  # nosec B101

    cancelled_id, cancelled_stage = enqueue(reading_client)
    assert jm.cancel_job(cancelled_id)  # nosec B101
    unreadable_stage = tmp_path / "users" / "999" / "reading_imports" / f"reading_job_{uuid4().hex}"
    original_is_symlink = Path.is_symlink

    def fail_on_unreadable_parent(path: Path) -> bool:
        if path == unreadable_stage.parent:
            raise OSError("stale NFS file handle")
        return original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", fail_on_unreadable_parent)
    assert reclaim_settled_reading_imports(jm, iter([unreadable_stage, cancelled_stage])) is False  # nosec B101
    assert not cancelled_stage.exists()  # nosec B101


async def test_worker_reconciliation_survives_startup_and_periodic_oserror(reading_client, monkeypatch):
    cancelled_id, cancelled_stage = enqueue(reading_client)
    jm = JobManager()
    assert jm.cancel_job(cancelled_id)  # nosec B101

    original_staged = worker.staged_reading_imports
    original_reclaim = worker.reclaim_settled_reading_imports
    original_sleep = asyncio.sleep
    reclaimed = asyncio.Event()
    sleep_delays: list[float] = []
    calls = 0

    def flaky_staged():
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise OSError("staged directory temporarily unavailable")
        return original_staged()

    def tracking_reclaim(manager, staged):
        more = original_reclaim(manager, staged)
        reclaimed.set()
        return more

    async def fast_sleep(delay):
        if delay in (1, 300) and not reclaimed.is_set():
            sleep_delays.append(delay)
            await original_sleep(0)
            return
        await original_sleep(delay)

    async def wait_until_reclaimed(self, **kwargs):
        await asyncio.wait_for(reclaimed.wait(), timeout=5)

    monkeypatch.setattr(worker, "staged_reading_imports", flaky_staged)
    monkeypatch.setattr(worker, "reclaim_settled_reading_imports", tracking_reclaim)
    monkeypatch.setattr(worker.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(worker.WorkerSDK, "run", wait_until_reclaimed)

    await asyncio.wait_for(worker.run_reading_import_jobs_worker(), timeout=10)
    assert calls == 3  # nosec B101
    assert sleep_delays == [300, 300]  # nosec B101
    assert not cancelled_stage.exists()  # nosec B101
