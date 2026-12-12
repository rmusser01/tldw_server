import os
import sqlite3
from contextlib import closing
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
from tldw_Server_API.app.core.Jobs.manager import JobManager


def _setup_env(monkeypatch, tmp_path):


    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.delenv("SINGLE_USER_API_KEY", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", os.path.join(os.getcwd(), "Databases", "jobs.db"))
    # Disable background workers to avoid races during tests
    monkeypatch.setenv("CHATBOOKS_CORE_WORKER_ENABLED", "false")
    monkeypatch.setenv("JOBS_METRICS_GAUGES_ENABLED", "false")
    monkeypatch.setenv("JOBS_METRICS_RECONCILE_ENABLE", "false")
    monkeypatch.setenv("AUDIO_JOBS_WORKER_ENABLED", "false")
    monkeypatch.setenv("EMBEDDINGS_REEMBED_WORKER_ENABLED", "false")
    monkeypatch.setenv("JOBS_WEBHOOKS_ENABLED", "false")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_ENABLED", "false")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_ENABLED", "false")
    monkeypatch.setenv("WORKFLOWS_DB_MAINTENANCE_ENABLED", "false")
    # Skip privilege catalog validation to avoid requiring config file in these tests
    monkeypatch.setenv("PRIVILEGE_METADATA_VALIDATE_ON_STARTUP", "0")
    # Minimize startup
    monkeypatch.setenv("MINIMAL_TEST_APP", "1")


def _client(monkeypatch):


    from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
    reset_settings()
    from tldw_Server_API.app.main import app
    try:
        app.dependency_overrides.clear()
    except Exception:
        _ = None
    headers = {"X-API-KEY": get_settings().SINGLE_USER_API_KEY}
    return app, headers


def test_queue_control_and_status_sqlite(monkeypatch, tmp_path):


    _setup_env(monkeypatch, tmp_path)
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)

    with TestClient(app, headers=headers) as client:
        # Pause
        r = client.post("/api/v1/jobs/queue/control", json={"domain": "ps", "queue": "default", "action": "pause"})
        assert r.status_code == 200
        assert r.json()["paused"] is True
        # Check status
        r2 = client.get("/api/v1/jobs/queue/status", params={"domain": "ps", "queue": "default"})
        assert r2.status_code == 200
        assert r2.json()["paused"] is True
        # Resume
        r3 = client.post("/api/v1/jobs/queue/control", json={"domain": "ps", "queue": "default", "action": "resume"})
        assert r3.status_code == 200
        assert r3.json()["paused"] is False


def test_reschedule_and_retry_now_endpoints_sqlite(monkeypatch, tmp_path):


    _setup_env(monkeypatch, tmp_path)
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)
    jm = JobManager()
    future = datetime.utcnow() + timedelta(hours=1)
    jm.create_job(domain="ps", queue="default", job_type="t", payload={}, owner_user_id="u", available_at=future)

    with TestClient(app, headers=headers) as client:
        # Dry-run reschedule
        r = client.post("/api/v1/jobs/reschedule", json={"domain": "ps", "queue": "default", "job_type": "t", "status": "queued", "set_now": True, "dry_run": True})
        assert r.status_code == 200 and r.json()["affected"] >= 1
        # Execute reschedule
        r2 = client.post("/api/v1/jobs/reschedule", json={"domain": "ps", "queue": "default", "job_type": "t", "status": "queued", "set_now": True, "dry_run": False})
        assert r2.status_code == 200 and r2.json()["affected"] >= 1
        # Retry-now dry-run (include scheduled queued as well)
        r3 = client.post("/api/v1/jobs/retry-now", json={"domain": "ps", "queue": "default", "only_failed": False, "dry_run": True})
        assert r3.status_code == 200


def test_job_detail_endpoint_sqlite(monkeypatch, tmp_path):


    _setup_env(monkeypatch, tmp_path)
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)
    jm = JobManager()
    job = jm.create_job(domain="ps", queue="default", job_type="detail", payload={"hello": "world"}, owner_user_id="u")

    with TestClient(app, headers=headers) as client:
        r = client.get(f"/api/v1/jobs/{int(job['id'])}", params={"domain": "ps"})
        assert r.status_code == 200
        body = r.json()
        assert body["id"] == int(job["id"])
        assert body["domain"] == "ps"
        assert body.get("payload", {}).get("hello") == "world"
        assert body.get("archived") is False
        assert "claim_count" not in body


def test_attachments_and_sla_endpoints_sqlite(monkeypatch, tmp_path):


    _setup_env(monkeypatch, tmp_path)
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)
    jm = JobManager()
    j = jm.create_job(domain="ps", queue="default", job_type="exp", payload={}, owner_user_id="u")

    with TestClient(app, headers=headers) as client:
        # Add attachment
        r = client.post(f"/api/v1/jobs/{int(j['id'])}/attachments", json={"kind": "log", "content_text": "hello"})
        assert r.status_code == 200
        # List attachments
        r2 = client.get(f"/api/v1/jobs/{int(j['id'])}/attachments")
        assert r2.status_code == 200 and isinstance(r2.json(), list) and len(r2.json()) >= 1
        # Upsert SLA policy
        r3 = client.post("/api/v1/jobs/sla/policy", json={"domain": "ps", "queue": "default", "job_type": "exp", "max_queue_latency_seconds": 0, "max_duration_seconds": 0, "enabled": True})
        assert r3.status_code == 200
        # List SLA policies
        r4 = client.get("/api/v1/jobs/sla/policies", params={"domain": "ps", "queue": "default", "job_type": "exp"})
        assert r4.status_code == 200 and isinstance(r4.json(), list) and len(r4.json()) == 1


@pytest.mark.parametrize("value", [
    datetime(2026, 1, 2, 13, tzinfo=timezone(timedelta(hours=3))),
    "2026-01-02T13:00:00+03:00", "2026-01-02T10:00:00Z", "2026-01-02 10:00:00",
])
def test_sla_breach_handles_database_timestamp_representations(value):
    from tldw_Server_API.app.api.v1.endpoints.jobs_admin import _parse_dt_safe

    assert _parse_dt_safe(value) == datetime(2026, 1, 2, 10, tzinfo=timezone.utc)


def test_domain_scoped_attachment_checks_parent_job_before_read_or_append(monkeypatch, tmp_path):
    _setup_env(monkeypatch, tmp_path)
    app, headers = _client(monkeypatch)
    monkeypatch.setenv("JOBS_DOMAIN_SCOPED_RBAC", "1")
    monkeypatch.setenv("JOBS_REQUIRE_DOMAIN_FILTER", "1")
    jm = JobManager()
    job = jm.create_job(domain="fixture", queue="default", job_type="render", payload={}, owner_user_id="1")
    path = f"/api/v1/jobs/{job['id']}/attachments"
    with TestClient(app, headers=headers) as client:
        assert client.get(path).status_code == 403
        assert client.get(path, params={"domain": "fixture"}).json() == []
        assert client.get(path, params={"domain": "empty-fixture"}).status_code == 404
        assert client.post(path, params={"domain": "empty-fixture"}, json={"kind": "log"}).status_code == 404
        assert client.get(path, params={"domain": "fixture"}).json() == []


def test_attachments_keep_their_job_uuid_after_archive(monkeypatch, tmp_path):
    _setup_env(monkeypatch, tmp_path)
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    app, headers = _client(monkeypatch)
    jobs_db = Path(os.environ["JOBS_DB_PATH"])
    jobs_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(jobs_db)) as legacy_conn, legacy_conn:
        legacy_conn.execute(
            """CREATE TABLE job_attachments (
                id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL, kind TEXT NOT NULL,
                content_text TEXT, url TEXT, created_at TEXT NOT NULL DEFAULT (DATETIME('now'))
            )"""
        )
    jm = JobManager()
    job = jm.create_job(domain="fixture", queue="default", job_type="report", payload={}, owner_user_id="1")
    path = f"/api/v1/jobs/{job['id']}/attachments"
    scope = {"domain": job["domain"], "job_uuid": job["uuid"]}
    with TestClient(app, headers=headers) as client:
        attachment = client.post(path, params=scope, json={"kind": "log", "content_text": "Report exported"})
        assert attachment.status_code == 200, attachment.text
        with closing(jm._connect()) as conn, conn:
            # A legacy attachment has no logical parent identity.
            conn.execute(
                "INSERT INTO job_attachments(job_id, kind, content_text) VALUES (?, 'log', 'Older record')",
                (job["id"],),
            )
            conn.execute(
                "UPDATE jobs SET status='completed', completed_at='2024-01-01 00:00:00' WHERE id=?",
                (job["id"],),
            )
        assert jm.prune_jobs(statuses=["completed"], older_than_days=1, domain=job["domain"]) == 1
        listed = client.get(path, params=scope)
        assert listed.status_code == 200, listed.text
        assert listed.json() == [attachment.json()]
        archived_note = client.post(path, params=scope, json={"kind": "tag", "content_text": "Reviewed"})
        assert archived_note.status_code == 200, archived_note.text
        assert client.get(path, params=scope).json() == [attachment.json(), archived_note.json()]


def test_crypto_rotate_endpoint_sqlite(monkeypatch, tmp_path):


    _setup_env(monkeypatch, tmp_path)
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)
    jm = JobManager()
    # Set encryption for domain
    monkeypatch.setenv("JOBS_ENCRYPT", "true")
    # Seed a job with payload to be encrypted
    j = jm.create_job(domain="ps", queue="default", job_type="t", payload={"a": 1}, owner_user_id="u")
    # Rotate keys: use two random-ish fixed keys (base64 32-byte strings)
    old_key = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkwMTIzNDU2Nzg5MDEy"[:44]
    new_key = "MDEyMzQ1Njc4OTAxMjM0NTY3ODkwQUJDREVGR0hJSktMTU5PUFFSU1RVVldY"[:44]
    with TestClient(app, headers=headers) as client:
        # Dry-run (no-op if key doesn't match envelopes yet)
        body = {"old_key_b64": old_key, "new_key_b64": new_key, "domain": "ps", "fields": ["payload"], "dry_run": True}
        r = client.post("/api/v1/jobs/crypto/rotate", json=body)
        assert r.status_code == 200
        # Execute requires X-Confirm; still safe as envelopes may not match provided keys
        r2 = client.post("/api/v1/jobs/crypto/rotate", headers={**headers, "X-Confirm": "true"}, json={**body, "dry_run": False})
        assert r2.status_code == 200


def test_job_events_list_returns_public_attrs_shape_sqlite(monkeypatch, tmp_path):
    _setup_env(monkeypatch, tmp_path)
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    ensure_jobs_tables(Path(os.environ["JOBS_DB_PATH"]))
    app, headers = _client(monkeypatch)
    jm = JobManager()
    jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="download",
        payload={},
        owner_user_id="u1",
    )
    jm.create_job(
        domain="chatbooks",
        queue="default",
        job_type="download",
        payload={},
        owner_user_id="u1",
    )

    with TestClient(app, headers=headers) as client:
        response = client.get(
            "/api/v1/jobs/events",
            params={
                "after_id": 0,
                "domain": "media_ingest",
                "queue": "default",
                "job_type": "download",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body) == 1
    assert body[0]["domain"] == "media_ingest"
    assert body[0]["event_type"] == "job.created"
    assert isinstance(body[0]["attrs"], dict)
    assert body[0]["attrs"]["owner_user_id"] == "u1"
    assert "attrs_json" not in body[0]
