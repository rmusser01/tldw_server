from __future__ import annotations

import aiosqlite
import pytest

from tldw_Server_API.app.core.External_Sources import connectors_service as svc


@pytest.fixture
async def sqlite_db(tmp_path):
    db = await aiosqlite.connect(tmp_path / "connectors.sqlite3")
    db.row_factory = aiosqlite.Row
    db._is_sqlite = True
    try:
        yield db
    finally:
        await db.close()


async def _create_account_and_source(db: aiosqlite.Connection) -> tuple[dict, dict]:
    account = await svc.create_account(
        db,
        user_id=7,
        provider="drive",
        display_name="Drive",
        email="user@example.com",
        tokens={"access_token": "token"},
    )
    source = await svc.create_source(
        db,
        account_id=account["id"],
        provider="drive",
        remote_id="root",
        type_="folder",
        path="/",
        options={"recursive": True},
    )
    return account, source


class _DummyTx:
    def __init__(self, db):
        self._db = db

    async def __aenter__(self):
        return self._db

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _DummyPool:
    def __init__(self, db):
        self._db = db

    def transaction(self):
        return _DummyTx(self._db)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_source_sync_fence_lifecycle_tracks_active_job_and_outcome(
    sqlite_db: aiosqlite.Connection,
) -> None:
    _, source = await _create_account_and_source(sqlite_db)

    reserved = await svc.reserve_source_sync_job(
        sqlite_db,
        source_id=source["id"],
        job_id="job-101",
    )
    started = await svc.start_source_sync_job(
        sqlite_db,
        source_id=source["id"],
        job_id="job-101",
    )
    finished = await svc.finish_source_sync_job(
        sqlite_db,
        source_id=source["id"],
        job_id="job-101",
        outcome="success",
    )

    assert reserved["active_job_id"] == "job-101"
    assert reserved["active_job_started_at"] is None
    assert started["active_job_id"] == "job-101"
    assert started["active_job_started_at"] is not None
    assert started["last_sync_started_at"] is not None
    assert finished["active_job_id"] is None
    assert finished["active_job_started_at"] is None
    assert finished["last_sync_succeeded_at"] is not None
    assert finished.get("last_error") in (None, "")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_create_import_job_returns_existing_active_job_for_source(
    sqlite_db: aiosqlite.Connection,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.AuthNZ.database as dbmod
    import tldw_Server_API.app.core.Jobs.manager as jobs_manager

    _, source = await _create_account_and_source(sqlite_db)
    jobs_db = tmp_path / "jobs.sqlite3"
    real_job_manager = jobs_manager.JobManager

    class _PatchedJobManager(real_job_manager):
        def __init__(self):
            super().__init__(jobs_db)

    async def _fake_get_db_pool():
        return _DummyPool(sqlite_db)

    monkeypatch.setattr(jobs_manager, "JobManager", _PatchedJobManager)
    monkeypatch.setattr(dbmod, "get_db_pool", _fake_get_db_pool)

    first = await svc.create_import_job(user_id=7, source_id=source["id"])
    second = await svc.create_import_job(user_id=7, source_id=source["id"])
    state = await svc.get_source_sync_state(sqlite_db, source_id=source["id"])
    jm = real_job_manager(jobs_db)
    first_job = jm.get_job(int(first["id"]))

    assert first["id"] == second["id"]
    assert state is not None
    assert state["active_job_id"] == first["id"]
    assert state["active_job_started_at"] is None
    assert first_job is not None
    assert first_job["status"] == "queued"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_worker_requeues_job_when_source_fence_is_owned_by_other_job(
    sqlite_db: aiosqlite.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.services.connectors_worker as worker

    _, source = await _create_account_and_source(sqlite_db)
    await svc.reserve_source_sync_job(
        sqlite_db,
        source_id=source["id"],
        job_id="job-other",
    )

    stop_event = __import__("asyncio").Event()
    processed: list[tuple[int, int]] = []

    class _FakeJobManager:
        def __init__(self):
            self.failures: list[dict] = []
            self._calls = 0

        def acquire_next_job(self, *, domain, queue, lease_seconds, worker_id):
            self._calls += 1
            if self._calls == 1:
                return {
                    "id": 42,
                    "lease_id": "lease-1",
                    "payload": {"source_id": source["id"], "user_id": 7},
                }
            stop_event.set()
            return None

        def fail_job(self, job_id, *, error, retryable, worker_id, lease_id, completion_token=None, backoff_seconds=None):
            self.failures.append(
                {
                    "job_id": job_id,
                    "error": error,
                    "retryable": retryable,
                    "lease_id": lease_id,
                    "backoff_seconds": backoff_seconds,
                }
            )
            return True

    fake_jm = _FakeJobManager()

    async def _fake_process_import_job(_jm, jid, lease_id, worker_id, source_id, user_id):
        processed.append((source_id, user_id))

    async def _fake_get_db_pool():
        return _DummyPool(sqlite_db)

    monkeypatch.setattr(worker, "JobManager", lambda: fake_jm)
    monkeypatch.setattr(worker, "_process_import_job", _fake_process_import_job)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", _fake_get_db_pool)
    monkeypatch.setenv("CONNECTORS_POLL_INTERVAL_SECONDS", "0")

    await worker.run_connectors_worker(stop_event)

    assert processed == []
    assert len(fake_jm.failures) == 1
    assert fake_jm.failures[0]["job_id"] == 42
    assert fake_jm.failures[0]["retryable"] is True
    assert "active sync job" in fake_jm.failures[0]["error"].lower()


@pytest.fixture
async def admission(sqlite_db, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import connectors
    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.Jobs import manager

    _, source = await _create_account_and_source(sqlite_db)
    real_manager = manager.JobManager

    class LocalJobs(real_manager):
        def __init__(self):
            super().__init__(tmp_path / "admission.sqlite3")

    async def pool():
        return _DummyPool(sqlite_db)

    monkeypatch.setattr(manager, "JobManager", LocalJobs)
    monkeypatch.setattr(database, "get_db_pool", pool)
    app = FastAPI()
    app.include_router(connectors.router)
    app.dependency_overrides[connectors.get_auth_principal] = lambda: SimpleNamespace(user_id=7, roles=[])
    app.dependency_overrides[connectors.get_org_policy_from_principal] = lambda: {}
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(
            app=app,
            jobs=LocalJobs(),
            source=source["id"],
            db=sqlite_db,
            client=client,
            url=f"/connectors/sources/{source['id']}/import",
            headers={"X-Request-ID": "stable-import"},
        )


@pytest.mark.integration
async def test_missing_source_is_not_an_admission_failure(admission):
    response = await admission.client.post("/connectors/sources/99999/import")
    assert response.status_code == 404
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 0


@pytest.mark.integration
async def test_failed_admission_is_unavailable_without_job_id(admission, monkeypatch):
    import sqlite3

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("private/path")

    monkeypatch.setattr(type(admission.jobs), "create_job", unavailable)
    response = await admission.client.post(admission.url, headers=admission.headers)
    assert response.status_code == 503
    assert "id" not in response.json() and "private/path" not in response.text
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 0


@pytest.mark.integration
async def test_reservation_failure_and_request_replay_converge(admission, monkeypatch):
    async def unavailable(*args, **kwargs):
        raise RuntimeError("source database unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "reserve_source_sync_job", unavailable)
        response = await admission.client.post(admission.url, headers=admission.headers)
    assert response.status_code == 503
    assert "id" not in response.json()
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1
    retry = await admission.client.post(admission.url, headers=admission.headers)
    assert retry.status_code == 200
    job_id = retry.json()["id"]
    state = await svc.get_source_sync_state(admission.db, source_id=admission.source)
    assert state["active_job_id"] == job_id
    job = admission.jobs.get_job(int(job_id), owner_user_id="7")
    assert job["status"] == "queued"
    assert job["payload"]["source_id"] == admission.source
    assert admission.jobs.get_job(int(job_id), owner_user_id="8") is None
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1


@pytest.mark.integration
async def test_interrupted_admission_can_replay_at_daily_limit(admission, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import connectors

    admission.app.dependency_overrides[connectors.get_org_policy_from_principal] = lambda: {
        "quotas_per_role": {"member": {"max_jobs_per_day": 1}}
    }

    async def unavailable(*args, **kwargs):
        raise RuntimeError("source database unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "reserve_source_sync_job", unavailable)
        first = await admission.client.post(admission.url, headers=admission.headers)
    assert first.status_code == 503
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1

    fresh = await admission.client.post(admission.url, headers={"X-Request-ID": "new-import"})
    assert fresh.status_code == 429
    retry = await admission.client.post(admission.url, headers=admission.headers)
    assert retry.status_code == 200
    state = await svc.get_source_sync_state(admission.db, source_id=admission.source)
    assert state["active_job_id"] == retry.json()["id"]
    assert admission.jobs.get_job(int(retry.json()["id"]), owner_user_id="7")["request_id"] == "stable-import"
    again = await admission.client.post(admission.url, headers=admission.headers)
    assert again.status_code == 200 and again.json()["id"] == retry.json()["id"]
    assert admission.jobs.cancel_job(int(retry.json()["id"]))
    terminal = await admission.client.post(admission.url, headers=admission.headers)
    assert terminal.status_code == 200 and terminal.json()["status"] == "canceled"
    fresh = await admission.client.post(admission.url, headers={"X-Request-ID": "new-import"})
    assert fresh.status_code == 429
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1


@pytest.mark.parametrize("processing", [False, True])
@pytest.mark.integration
async def test_interrupted_admission_replay_only_retires_queued_loser(admission, monkeypatch, processing):
    orphaned = []

    async def unavailable(db, *, source_id, job_id):
        orphaned.append(int(job_id))
        raise RuntimeError("source database unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(svc, "reserve_source_sync_job", unavailable)
        first = await admission.client.post(admission.url, headers=admission.headers)
    assert first.status_code == 503
    winner = await admission.client.post(admission.url, headers={"X-Request-ID": "competing-import"})
    assert winner.status_code == 200
    if processing:
        row = admission.jobs.acquire_next_job(
            domain="connectors", queue="default", lease_seconds=60, worker_id="worker"
        )
        assert row["id"] == orphaned[0]
    retry = await admission.client.post(admission.url, headers=admission.headers)
    if processing:
        assert retry.status_code == 409 and "id" not in retry.json()
        assert admission.jobs.get_job(orphaned[0], owner_user_id="7")["status"] == "processing"
    else:
        assert retry.status_code == 200
        assert retry.json()["id"] == winner.json()["id"]
        assert admission.jobs.get_job(orphaned[0], owner_user_id="7")["status"] == "cancelled"
    assert admission.jobs.get_job(int(winner.json()["id"]), owner_user_id="7")["status"] == "queued"


@pytest.mark.integration
async def test_committed_job_with_lost_insert_reply_recovers_exact_request(admission, monkeypatch):
    create = type(admission.jobs).create_job

    def lose_reply(self, **kwargs):
        create(self, **kwargs)
        raise RuntimeError("lost reply")

    monkeypatch.setattr(type(admission.jobs), "create_job", lose_reply)
    response = await admission.client.post(admission.url, headers=admission.headers)
    assert response.status_code == 200
    row = admission.jobs.get_job(int(response.json()["id"]), owner_user_id="7")
    assert row["request_id"] == "stable-import"
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1


@pytest.mark.integration
async def test_terminal_request_replays_without_taking_source_reservation(admission):
    response = await admission.client.post(admission.url, headers=admission.headers)
    job_id = response.json()["id"]
    assert admission.jobs.cancel_job(int(job_id))
    retry = await admission.client.post(admission.url, headers=admission.headers)
    assert retry.status_code == 200
    assert (retry.json()["id"], retry.json()["status"]) == (job_id, "canceled")
    state = await svc.get_source_sync_state(admission.db, source_id=admission.source)
    assert state["active_job_id"] is None
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1


@pytest.mark.integration
async def test_active_worker_remains_running_on_retry(admission):
    response = await admission.client.post(admission.url, headers=admission.headers)
    job_id = response.json()["id"]
    row = admission.jobs.acquire_next_job(domain="connectors", queue="default", lease_seconds=60, worker_id="worker")
    assert row["id"] == int(job_id)
    params = {"source_id": admission.source, "job_id": job_id}
    started = await svc.start_source_sync_job(admission.db, **params)
    reserved = await svc.reserve_source_sync_job(admission.db, **params)
    assert reserved["active_job_started_at"] == started["active_job_started_at"]
    retry = await admission.client.post(admission.url, headers=admission.headers)
    assert retry.status_code == 200
    assert (retry.json()["id"], retry.json()["status"]) == (job_id, "running")


@pytest.mark.parametrize("winner", ["unknown", "terminal", "other-owner", "other-source", "valid"])
@pytest.mark.integration
async def test_contended_admission_only_reports_a_live_matching_winner(admission, monkeypatch, winner):
    reserve = svc.reserve_source_sync_job
    owner = "8" if winner == "other-owner" else "7"
    source = admission.source + 1 if winner == "other-source" else admission.source
    other = admission.jobs.create_job(
        domain="connectors",
        queue="default",
        job_type="import",
        owner_user_id=owner,
        payload={"user_id": int(owner), "source_id": source},
    )
    if winner == "terminal":
        assert admission.jobs.cancel_job(other["id"])
    losers = []

    async def race(db, *, source_id, job_id):
        losers.append(int(job_id))
        await reserve(db, source_id=source_id, job_id="909090" if winner == "unknown" else str(other["id"]))
        return await reserve(db, source_id=source_id, job_id=job_id)

    monkeypatch.setattr(svc, "reserve_source_sync_job", race)
    response = await admission.client.post(admission.url, headers=admission.headers)
    if winner == "valid":
        assert response.status_code == 200 and response.json()["id"] == str(other["id"])
    else:
        assert response.status_code == 409 and "id" not in response.json()
    assert admission.jobs.get_job(losers[0], owner_user_id="7")["status"] == "cancelled"


@pytest.mark.integration
async def test_committed_reservation_with_lost_reply_recovers_owner_job(admission, monkeypatch):
    reserve = svc.reserve_source_sync_job

    async def lose_reply(db, **kwargs):
        await reserve(db, **kwargs)
        raise RuntimeError("response lost")

    monkeypatch.setattr(svc, "reserve_source_sync_job", lose_reply)
    response = await admission.client.post(admission.url, headers=admission.headers)
    assert response.status_code == 200
    job_id = response.json()["id"]
    read = await admission.client.get(f"/connectors/jobs/{job_id}")
    assert read.status_code == 200
    assert read.json()["id"] == int(job_id)
    assert read.json()["owner_user_id"] == "7"


@pytest.mark.integration
async def test_concurrent_same_key_admission_reuses_one_jobs_row(admission, monkeypatch):
    import asyncio

    reserve = svc.reserve_source_sync_job
    ready = asyncio.Event()
    attempts = []

    async def race(db, *, source_id, job_id):
        attempts.append(job_id)
        if len(attempts) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=10)
        return await reserve(db, source_id=source_id, job_id=job_id)

    monkeypatch.setattr(svc, "reserve_source_sync_job", race)
    first, second = await asyncio.gather(
        admission.client.post(admission.url, headers=admission.headers),
        admission.client.post(admission.url, headers=admission.headers),
    )
    assert first.status_code == second.status_code == 200
    assert attempts == [first.json()["id"], second.json()["id"]]
    assert attempts[0] == attempts[1]
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1


@pytest.mark.integration
async def test_unavailable_lookup_does_not_release_existing_reservation(admission, monkeypatch):
    first = await admission.client.post(admission.url, headers=admission.headers)

    def lookup_failed(*args, **kwargs):
        raise RuntimeError("backend down")

    monkeypatch.setattr(type(admission.jobs), "get_job", lookup_failed)
    retry = await admission.client.post(admission.url)
    assert retry.status_code == 503
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="7") == 1
    state = await svc.get_source_sync_state(admission.db, source_id=admission.source)
    assert state["active_job_id"] == first.json()["id"]


@pytest.mark.integration
async def test_job_ending_during_reservation_does_not_leave_stale_source(admission, monkeypatch):
    reserve = svc.reserve_source_sync_job

    async def race(db, *, source_id, job_id):
        assert admission.jobs.cancel_job(int(job_id))
        return await reserve(db, source_id=source_id, job_id=job_id)

    monkeypatch.setattr(svc, "reserve_source_sync_job", race)
    response = await admission.client.post(admission.url, headers=admission.headers)
    assert response.status_code == 200
    assert response.json()["status"] == "canceled"
    state = await svc.get_source_sync_state(admission.db, source_id=admission.source)
    assert state["active_job_id"] is None


@pytest.mark.integration
async def test_another_owner_cannot_admit_work_for_source(admission):
    from tldw_Server_API.app.core.exceptions import ConnectorSourceNotFound

    with pytest.raises(ConnectorSourceNotFound):
        await svc.create_import_job(user_id=8, source_id=admission.source, request_id="other")
    assert admission.jobs.count_jobs(domain="connectors", owner_user_id="8") == 0
