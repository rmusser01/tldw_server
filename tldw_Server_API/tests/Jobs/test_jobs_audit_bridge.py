import json
import sqlite3
import time

import pytest

from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables


def test_audit_bridge_logs_job_create(monkeypatch, tmp_path):
    # Skip gracefully if unified audit is unavailable (optional dependency)
    try:
        from tldw_Server_API.app.core.Audit.unified_audit_service import UnifiedAuditService  # noqa: F401
    except Exception:
        pytest.skip("Unified audit service unavailable; skipping audit bridge test")
    audit_db = tmp_path / "jobs_audit.db"
    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "1")
    monkeypatch.setenv("JOBS_AUDIT_DB_PATH", str(audit_db))

    from tldw_Server_API.app.core.Jobs.audit_bridge import shutdown_jobs_audit_bridge
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    shutdown_jobs_audit_bridge()
    try:
        jobs_db = tmp_path / "jobs.db"
        ensure_jobs_tables(jobs_db)
        jm = JobManager(jobs_db, backend="sqlite")

        jm.create_job(
            domain="audit-test",
            queue="default",
            job_type="example",
            payload={"foo": "bar"},
            owner_user_id="u-1",
        )
    finally:
        # File creation can precede schema installation. Wait for the consumer
        # to drain the accepted event before reading its database.
        shutdown_jobs_audit_bridge()

    assert audit_db.exists()
    with sqlite3.connect(audit_db) as conn:
        row = conn.execute("SELECT metadata FROM audit_events ORDER BY rowid DESC LIMIT 1").fetchone()
    assert row is not None
    metadata = json.loads(row[0]) if isinstance(row[0], str) else row[0]
    assert metadata.get("idempotent") is False


def test_audit_bridge_applies_restart_cooldown_on_init_failure(monkeypatch):
    from tldw_Server_API.app.core.Jobs import audit_bridge

    if audit_bridge.UnifiedAuditService is None:
        pytest.skip("Unified audit service unavailable; skipping audit bridge test")

    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "1")
    shutdown = audit_bridge.shutdown_jobs_audit_bridge
    shutdown()
    init_calls = 0

    class FailingAuditService:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def initialize(self):
            nonlocal init_calls
            init_calls += 1
            raise RuntimeError("audit sink unavailable")

        async def flush(self):
            return None

        async def stop(self):
            return None

    monkeypatch.setattr(audit_bridge, "UnifiedAuditService", FailingAuditService)
    monkeypatch.setattr(audit_bridge, "_INIT_BACKOFF_BASE_SECONDS", 5.0)
    try:
        # First failure permits one immediate retry; second consecutive failure enters cooldown
        for idx in range(2):
            audit_bridge.submit_job_audit_event(
                "job.created",
                job={"id": idx + 1, "domain": "d", "queue": "q", "job_type": "t"},
                attrs={"idempotent": False},
            )
            worker = audit_bridge._WORKER_THREAD
            assert worker is not None
            worker.join(timeout=2.0)
            assert not worker.is_alive()
        assert init_calls == 2

        # Subsequent events during cooldown must be dropped without spawning new threads
        for idx in range(10):
            audit_bridge.submit_job_audit_event(
                "job.created",
                job={"id": idx + 3, "domain": "d", "queue": "q", "job_type": "t"},
                attrs={"idempotent": True},
            )
        time.sleep(0.05)
        assert init_calls == 2
        assert audit_bridge._INIT_BACKOFF.cooldown_dropped == 10

        # Once cooldown expires and sink recovers, backoff counters reset cleanly before shutdown
        import threading

        delivered = threading.Event()
        logged_metadata: list[dict] = []

        class RecoveringAuditService:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            async def initialize(self):
                nonlocal init_calls
                init_calls += 1

            async def log_event(self, **kwargs):
                logged_metadata.append(dict(kwargs.get("metadata") or {}))
                delivered.set()

            async def flush(self):
                return None

            async def stop(self):
                return None

        monkeypatch.setattr(audit_bridge, "UnifiedAuditService", RecoveringAuditService)
        audit_bridge._INIT_BACKOFF.next_start_at = 0.0
        audit_bridge.submit_job_audit_event(
            "job.created",
            job={"id": 99, "domain": "d", "queue": "q", "job_type": "t"},
            attrs={"idempotent": True, "reason": "x" * (audit_bridge._MAX_SNAPSHOT_STR_LEN + 100)},
        )
        assert delivered.wait(timeout=2.0)
        assert init_calls == 3
        assert audit_bridge._INIT_BACKOFF.consecutive_failures == 0
        assert audit_bridge._INIT_BACKOFF.cooldown_dropped == 0
        assert len(logged_metadata) == 1
        assert logged_metadata[0]["idempotent"] is True
        assert len(logged_metadata[0]["reason"]) == audit_bridge._MAX_SNAPSHOT_STR_LEN
        shutdown()

        snap = audit_bridge._snapshot(
            {"reason": "a" * (audit_bridge._MAX_SNAPSHOT_STR_LEN + 50), "idempotent": True},
            audit_bridge._ATTR_FIELDS,
        )
        assert len(snap["reason"]) == audit_bridge._MAX_SNAPSHOT_STR_LEN
        assert snap["idempotent"] is True
    finally:
        shutdown()
