"""Duration and queue SLA reporting on native Jobs stores."""

from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import jobs_admin
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

pytestmark = [pytest.mark.jobs, pytest.mark.integration]
AS_OF = datetime(2026, 1, 10, 2, tzinfo=timezone.utc)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_TEST_NOW_EPOCH", str(AS_OF.timestamp()))
    if request.param == "postgres":
        dsn = request.getfixturevalue("jobs_pg_dsn")
        return JobManager(backend="postgres", db_url=dsn)
    path = tmp_path / "duration.db"
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    return JobManager(path)


def set_times(manager, job_id, *, created, acquired=None, started=None):
    with closing(manager._connect()) as conn, conn:
        if manager.backend == "postgres":
            with manager._pg_cursor(conn) as cur:
                cur.execute(
                    "UPDATE jobs SET created_at=%s, acquired_at=%s, started_at=%s WHERE id=%s",
                    (created, acquired, started, job_id),
                )
        else:
            conn.execute(
                "UPDATE jobs SET created_at=?, acquired_at=?, started_at=? WHERE id=?",
                (created, acquired, started, job_id),
            )


def seed(manager, job_type, *, processing=True, threshold=60, enabled=True):
    manager.upsert_sla_policy(
        domain="duration-check",
        queue="default",
        job_type=job_type,
        max_duration_seconds=threshold,
        max_queue_latency_seconds=60,
        enabled=enabled,
    )
    job = manager.create_job(domain="duration-check", queue="default", job_type=job_type, payload={}, owner_user_id="1")
    if processing:
        job = manager.acquire_next_job(
            domain="duration-check", queue="default", job_type=job_type, lease_seconds=120, worker_id="worker"
        )
    return job


def test_mounted_sla_report_measures_elapsed_utc_time(manager):
    app = FastAPI()
    app.include_router(jobs_admin.router, prefix="/api/v1")
    admin = AuthPrincipal(kind="user", user_id=1, is_admin=True, roles=["admin"])
    app.dependency_overrides[jobs_admin.get_auth_principal] = lambda: admin

    created = AS_OF - timedelta(seconds=780)
    started = AS_OF - timedelta(seconds=180)
    offset = timezone(timedelta(hours=-7))
    processing = seed(manager, "processing")
    queued = seed(manager, "waiting", processing=False)
    quiet = seed(manager, "quiet")
    disabled = seed(manager, "disabled", enabled=False)
    # A legacy SQLite UTC string and explicit nonzero offsets denote comparable instants.
    set_times(
        manager,
        processing["id"],
        created=created.astimezone(offset).isoformat(),
        acquired=started.isoformat().replace("+00:00", "Z"),
        started=started.astimezone(offset).isoformat(),
    )
    set_times(manager, queued["id"], created=(AS_OF - timedelta(seconds=300)).astimezone(offset).isoformat())
    for job in (quiet, disabled):
        timestamp = AS_OF - timedelta(seconds=60 if job is quiet else 600)
        stored = timestamp.replace(tzinfo=None).isoformat(" ") if manager.backend == "sqlite" else timestamp
        set_times(manager, job["id"], created=stored, acquired=stored)

    with TestClient(app) as client:
        response = client.get("/api/v1/jobs/sla/breaches", params={"domain": "duration-check"})
    assert response.status_code == 200, response.text
    rows = {row["job_id"]: row for row in response.json()}
    assert set(rows) == {processing["id"], queued["id"]}
    assert rows[processing["id"]]["breach_kinds"] == ["queue_latency", "duration"]
    assert rows[processing["id"]]["wait_seconds"] == 600 and rows[processing["id"]]["processing_seconds"] == 180
    assert rows[queued["id"]]["breach_kinds"] == ["queue_latency"] and rows[queued["id"]]["wait_seconds"] == 300


def test_completion_records_only_over_threshold_duration_once(manager):
    registry = get_metrics_registry()

    def duration_count(job_type):
        labels = {"domain": "duration-check", "queue": "default", "job_type": job_type, "kind": "duration"}
        return sum(sample.value for sample in registry.values["jobs.sla_breaches_total"] if sample.labels == labels)

    for job_type, duration, enabled in (
        ("over", 180, True),
        ("fallback", 180, True),
        ("zulu", 180, True),
        ("at", 60, True),
        ("below", 59, True),
        ("off", 180, False),
    ):
        job = seed(manager, job_type, enabled=enabled)
        started = AS_OF - timedelta(seconds=duration)
        if manager.backend == "sqlite":
            if job_type == "over":
                started = started.astimezone(timezone(timedelta(hours=3))).isoformat()
            elif job_type == "zulu":
                started = started.isoformat().replace("+00:00", "Z")
            else:
                started = started.replace(tzinfo=None).isoformat(" ")
        set_times(
            manager, job["id"], created=started, acquired=started, started=None if job_type == "fallback" else started
        )
        before = duration_count(job_type)
        ack = {"worker_id": "worker", "lease_id": job["lease_id"], "completion_token": job["lease_id"], "enforce": True}
        assert manager.complete_job(job["id"], result={"ok": True}, **ack)
        assert manager.complete_job(job["id"], result={"ok": True}, **ack)
        tags = [row["content_text"] for row in manager.list_job_attachments(job["id"]) if row["kind"] == "tag"]
        breached = enabled and duration > 60
        assert tags == (["SLA breach: duration=180.000s > 60.000s"] if breached else [])
        assert duration_count(job_type) - before == int(breached)
