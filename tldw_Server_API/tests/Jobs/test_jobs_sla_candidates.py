"""Observe native Jobs rows fetched by the mounted SLA breach report."""

from __future__ import annotations

import asyncio
import threading
from contextlib import closing
from datetime import timedelta

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import jobs_admin
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.tests.Jobs.test_jobs_sla_utc import AS_OF, seed, set_times
from tldw_Server_API.tests.Jobs.test_jobs_sla_utc import manager as manager

pytestmark = [pytest.mark.jobs, pytest.mark.integration]
REPORT = "/api/v1/jobs/sla/breaches"


@pytest.fixture
def app() -> FastAPI:
    api = FastAPI()
    api.include_router(jobs_admin.router, prefix="/api/v1")
    admin = AuthPrincipal(kind="user", user_id=82, is_admin=True, roles=["admin"])
    api.dependency_overrides[jobs_admin.get_auth_principal] = lambda: admin

    @api.get("/probe")
    async def probe() -> bool:
        return True

    return api


def _record_job_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count jobs at row creation, before any application filtering."""
    ids: list[int] = []
    connect = JobManager._connect
    pg_cursor = JobManager._pg_cursor

    def record(row):
        columns = row.keys()
        if "status" in columns and "id" in columns:
            ids.append(row["id"])
        return row

    def observed_connect(self, **kwargs):
        conn = connect(self, **kwargs)
        if self.backend == "sqlite":
            factory = conn.row_factory
            conn.row_factory = lambda cursor, row: record(factory(cursor, row))
        return conn

    def observed_cursor(self, conn):
        cursor = pg_cursor(self, conn)
        factory = cursor.row_factory

        def observe(cur):
            make = factory(cur)
            return lambda row: record(make(row))

        cursor.row_factory = observe
        return cursor

    monkeypatch.setattr(JobManager, "_connect", observed_connect)
    monkeypatch.setattr(JobManager, "_pg_cursor", observed_cursor)
    return ids


def test_global_poll_only_hydrates_breaches(app: FastAPI, manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    both = seed(manager, "render")
    pending = seed(manager, "pending", processing=False)
    equal = seed(manager, "equal")
    disabled = seed(manager, "disabled", enabled=False)
    duration = seed(manager, "fallback")
    old = AS_OF - timedelta(seconds=120)
    boundary = AS_OF - timedelta(seconds=60)
    for job in (both, disabled):
        set_times(
            manager,
            job["id"],
            created=(old - timedelta(seconds=75)).isoformat(),
            acquired=old.isoformat(),
            started=(old + timedelta(seconds=5)).isoformat(),
        )
    set_times(manager, pending["id"], created=(boundary - timedelta(microseconds=1)).isoformat())
    set_times(
        manager, equal["id"], created=old.isoformat(), acquired=boundary.isoformat(), started=boundary.isoformat()
    )
    set_times(
        manager,
        duration["id"],
        created=old.isoformat(),
        acquired=old.isoformat(),
        started="bad" if manager.backend == "sqlite" else None,
    )
    with closing(manager._connect()) as conn, conn:
        conn.execute("""
            WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n < 100000)
            INSERT INTO jobs (domain, queue, job_type, status, created_at)
            SELECT 'unrelated', 'default', 'render', 'queued', '2026-01-01T00:00:00Z' FROM seq
        """)
        conn.execute("""
            INSERT INTO jobs (domain, queue, job_type, status, created_at)
            SELECT domain, queue, job_type, 'queued', acquired_at FROM jobs WHERE job_type='equal'
        """)

    ids = _record_job_reads(monkeypatch)
    with TestClient(app) as client:
        response = client.get(REPORT)
    assert response.status_code == 200, response.text  # nosec B101
    expected = [
        {
            "job_id": both["id"],
            "domain": "duration-check",
            "queue": "default",
            "job_type": "render",
            "status": "processing",
            "breach_kinds": ["queue_latency", "duration"],
            "wait_seconds": 75,
            "max_wait_seconds": 60,
            "processing_seconds": 115,
            "max_processing_seconds": 60,
        },
        {
            "job_id": duration["id"],
            "domain": "duration-check",
            "queue": "default",
            "job_type": "fallback",
            "status": "processing",
            "breach_kinds": ["duration"],
            "processing_seconds": 120,
            "max_processing_seconds": 60,
        },
        {
            "job_id": pending["id"],
            "domain": "duration-check",
            "queue": "default",
            "job_type": "pending",
            "status": "queued",
            "breach_kinds": ["queue_latency"],
            "wait_seconds": 60.0,
            "max_wait_seconds": 60,
        },
    ]
    assert response.json() == expected  # nosec B101
    assert len(ids) == 3  # nosec B101
    assert ids == [both["id"], duration["id"], pending["id"]]  # nosec B101


def test_filters_and_admin_scope_precede_reads(
    app: FastAPI, manager: JobManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = seed(manager, "slow", processing=False)
    set_times(manager, job["id"], created=(AS_OF - timedelta(seconds=90)).isoformat())
    monkeypatch.setenv("JOBS_DOMAIN_SCOPED_RBAC", "true")
    monkeypatch.setenv("JOBS_DOMAIN_ALLOWLIST_82", "duration-check")
    scopes = []
    pg_cursor = JobManager._pg_cursor

    def check_scope(self, conn):
        cursor = pg_cursor(self, conn)
        cursor.execute("""
            SELECT current_setting('app.is_admin') AS admin, current_setting('app.domain_allowlist') AS domain,
                   current_setting('app.owner_user_id') AS owner
        """)
        scopes.append(cursor.fetchone())
        return cursor

    monkeypatch.setattr(JobManager, "_pg_cursor", check_scope)
    ids = _record_job_reads(monkeypatch)
    filters = {"domain": "duration-check", "queue": "default", "job_type": "slow"}
    with TestClient(app) as client:
        assert client.get(REPORT).status_code == 403  # nosec B101
        assert client.get(REPORT, params={"domain": "denied"}).status_code == 403  # nosec B101
        for key in ("job_type", "queue"):
            assert client.get(REPORT, params={**filters, key: "different"}).json() == []  # nosec B101
        assert not ids  # nosec B101
        assert client.get(REPORT, params=filters).json()[0]["job_id"] == job["id"]  # nosec B101
        app.dependency_overrides[jobs_admin.get_auth_principal] = lambda: AuthPrincipal(
            kind="user", user_id=82, roles=["user"]
        )
        assert client.get(REPORT, params=filters).status_code == 403  # nosec B101
        assert ids == [job["id"]]  # nosec B101
    if manager.backend == "postgres":
        assert scopes == [{"admin": "true", "domain": "duration-check", "owner": "82"}] * 3  # nosec B101


@pytest.mark.asyncio
async def test_sla_database_read_does_not_block_other_requests(
    app: FastAPI, manager: JobManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    connect = JobManager._connect
    timed_out = []

    def paused(self, **kwargs):
        entered.set()
        if not release.wait(3):
            timed_out.append(True)
        return connect(self, **kwargs)

    monkeypatch.setattr(JobManager, "_connect", paused)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.get(REPORT))
        try:
            assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
            assert (await client.get("/probe")).json() is True  # nosec B101
        finally:
            release.set()
            response = await request
    assert not timed_out  # nosec B101
    assert response.status_code == 200 and response.json() == []  # nosec B101
