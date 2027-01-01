"""Archive pruning preserves the failure diagnostics of the live Job."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = pytest.mark.jobs


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs-archive.db"))
    return JobManager()


def backdate(manager):
    with closing(manager._connect()) as conn, conn:
        conn.execute("UPDATE jobs SET completed_at='2024-01-01 00:00:00+00:00', updated_at='2024-01-01 00:00:00+00:00'")


def create(manager, kind, **kw):
    return manager.create_job(
        domain="archive-check",
        queue="default",
        job_type=kind,
        payload={"example": [1, 2]},
        owner_user_id="owner",
        **kw,
    )


def claim(manager, kind, domain="archive-check", queue="default"):
    return manager.acquire_next_job(
        domain=domain,
        queue=queue,
        job_type=kind,
        worker_id="writer",
        lease_seconds=60,
    )


def fail(manager, kind, domain="archive-check", queue="default", **kw):
    job = claim(manager, kind, domain=domain, queue=queue)
    assert manager.fail_job(
        job["id"],
        worker_id="writer",
        lease_id=job["lease_id"],
        enforce=True,
        completion_token=job["lease_id"],
        error="Processed test error",
        error_code="TEST_FAILURE",
        error_class="ExampleFailure",
        error_stack={"frames": [{"source": "step", "line": 5}]},
        **kw,
    )
    return job["id"]


def decoded(value):
    return json.loads(value) if isinstance(value, str) else value


def prune_over_http(monkeypatch):
    from fastapi.testclient import TestClient

    from tldw_Server_API.tests.Jobs.test_jobs_admin_test_mode_truthiness import _build_app

    with TestClient(_build_app(monkeypatch, manager_class=JobManager)) as client:
        response = client.post(
            "/api/v1/jobs/prune",
            json={
                "domain": "archive-check",
                "statuses": ["completed", "failed", "quarantined"],
                "older_than_days": 1,
                "dry_run": False,
            },
        )
    assert response.status_code == 200, response.text
    assert response.json()["deleted"] == 3


def run_scheduled_prune(monkeypatch):
    from tldw_Server_API.app.services import jobs_prune_scheduler

    async def tick():
        sleeps = 0

        async def sleep(_seconds):
            nonlocal sleeps
            sleeps += 1
            if sleeps == 2:
                raise asyncio.CancelledError

        monkeypatch.setattr(
            jobs_prune_scheduler, "asyncio", SimpleNamespace(sleep=sleep, create_task=asyncio.create_task)
        )
        task = await jobs_prune_scheduler.start_jobs_prune_scheduler()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setenv("JOBS_PRUNE_ENFORCE", "true")
    monkeypatch.setenv("JOBS_PRUNE_DRY_RUN", "false")
    monkeypatch.setenv("JOBS_PRUNE_DOMAIN", "archive-check")
    monkeypatch.setenv("JOBS_RETENTION_DAYS_TERMINAL", "1")
    asyncio.run(tick())


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("entry_point", ["admin", "scheduler"])
def test_prune_round_trips_failure_and_legacy_metadata(manager, monkeypatch, compress, entry_point):
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "1")
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS", "1" if compress else "0")
    monkeypatch.setenv("JOBS_ARCHIVE_COMPRESS_DROP_JSON", "1")
    create(manager, "failed", request_id="request", trace_id="trace")
    failed_id = fail(manager, "failed", retryable=False)
    create(manager, "quarantined", max_retries=2)
    quarantined_id = fail(manager, "quarantined", retryable=True)
    legacy = create(manager, "legacy")
    lease = claim(manager, "legacy")["lease_id"]
    assert manager.complete_job(
        legacy["id"],
        result={"example": "archived"},
        worker_id="writer",
        lease_id=lease,
        enforce=True,
        completion_token=lease,
    )
    fields = (
        "request_id",
        "trace_id",
        "error_code",
        "error_message",
        "error_class",
        "completion_token",
        "failure_streak_code",
        "failure_streak_count",
        "quarantined_at",
        "created_at",
        "updated_at",
        "completed_at",
        "acquired_at",
        "started_at",
        "status",
        "retry_count",
        "last_error",
    )
    backdate(manager)
    snapshots = {job_id: manager.get_job(job_id) for job_id in (failed_id, quarantined_id, legacy["id"])}
    failed = snapshots[failed_id]
    assert (failed["error_class"], failed["request_id"], failed["trace_id"]) == ("ExampleFailure", "request", "trace")
    assert failed["completion_token"]
    assert decoded(failed["failure_timeline"])
    assert snapshots[quarantined_id]["status"] == "quarantined"
    assert snapshots[quarantined_id]["quarantined_at"] is not None
    if entry_point == "admin":
        prune_over_http(monkeypatch)
    else:
        run_scheduled_prune(monkeypatch)

    with closing(manager._connect()) as conn:
        stored = conn.execute(
            "SELECT payload, result, payload_compressed, result_compressed FROM jobs_archive WHERE job_type='legacy'"
        ).fetchone()
        assert (stored[0] is None, stored[1] is None) == (compress, compress)
        assert (stored[2] is not None, stored[3] is not None) == (compress, compress)
    for job_id, active in snapshots.items():
        assert manager.get_job(job_id) is None
        archived = manager.get_job_or_archived(job_id, domain="archive-check", job_uuid=active["uuid"])
        assert archived is not None and archived["archived"]
        assert {k: archived[k] for k in fields} == {k: active[k] for k in fields}
        assert decoded(archived.get("error_stack")) == decoded(active.get("error_stack"))
        assert decoded(archived.get("failure_timeline")) == decoded(active.get("failure_timeline"))
        assert archived["payload"] == active["payload"]
        assert archived["result"] == active["result"]
        assert manager.get_job_or_archived(job_id, domain="different", job_uuid=active["uuid"]) is None


def test_upgrade_of_old_tables_keeps_historical_unknowns_and_accepts_new_failures(manager, monkeypatch):
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

    with closing(manager._connect()) as conn, conn:
        conn.execute("ALTER TABLE jobs DROP COLUMN error_stack")
        conn.execute("ALTER TABLE jobs_archive DROP COLUMN error_class")
        conn.execute("ALTER TABLE jobs_archive DROP COLUMN error_stack")
        conn.execute(
            "INSERT INTO jobs_archive(id, uuid, domain, queue, job_type, owner_user_id, status, request_id) "
            "VALUES (99, 'old', 'archive-check', 'default', 'old', 'owner', 'failed', 'prior-request')"
        )
    for _ in range(2):
        if manager.backend == "sqlite":
            ensure_jobs_tables(manager.db_path)
        else:
            ensure_jobs_tables_pg(manager.db_url)

    historical = manager.get_job_or_archived(99, domain="archive-check", job_uuid="old")
    assert historical["request_id"] == "prior-request"
    assert (historical["error_class"], historical["error_stack"]) == (None, None)
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    create(manager, "after-upgrade")
    job_id = fail(manager, "after-upgrade", retryable=False)
    backdate(manager)
    assert manager.prune_jobs(domain="archive-check", statuses=["failed"], older_than_days=1) == 1
    archived = manager.get_job_or_archived(job_id)
    assert archived["error_class"] == "ExampleFailure"
    assert decoded(archived["error_stack"]) == {"frames": [{"source": "step", "line": 5}]}


@pytest.mark.parametrize("kind", ["slides", "receipt"])
def test_exact_existing_archive_fills_only_unknown_diagnostics(manager, monkeypatch, kind):
    from tldw_Server_API.app.core.Jobs.migrations import SLIDES_ARCHIVE_EXACT_FIELDS
    from tldw_Server_API.tests.Jobs.test_jobs_prune_sqlite import _receipt_command

    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    if kind == "slides":
        job = manager.create_job(
            domain="slides",
            queue="default",
            job_type="presentation.generate",
            payload={"receipt_id": "r"},
            owner_user_id="owner",
            idempotency_key="key",
        )
    else:
        monkeypatch.setenv("JOBS_ALLOWED_QUEUES_SHARING", "workspace-clone")
        job = manager.admit_idempotent_operation(_receipt_command()).job
    job_id = fail(manager, job["job_type"], job["domain"], job["queue"], retryable=False)
    backdate(manager)
    columns = ", ".join(("id", *SLIDES_ARCHIVE_EXACT_FIELDS))
    with closing(manager._connect()) as conn, conn:
        conn.execute(f"INSERT INTO jobs_archive ({columns}) SELECT {columns} FROM jobs")  # nosec B608
        if kind == "slides":
            conn.execute("UPDATE jobs_archive SET error_class='OriginalFailure'")
        else:
            conn.execute("""UPDATE jobs_archive SET error_stack='{"original":true}'""")
    assert manager.prune_jobs(domain=job["domain"], statuses=["failed"], older_than_days=1) == 1
    assert manager.get_job(job_id) is None
    archived = manager.get_job_or_archived(job_id, domain=job["domain"], job_uuid=job["uuid"])
    assert archived["error_class"] == ("OriginalFailure" if kind == "slides" else "ExampleFailure")
    assert decoded(archived["error_stack"]) == (
        {"frames": [{"source": "step", "line": 5}]} if kind == "slides" else {"original": True}
    )
    with closing(manager._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs_archive").fetchone()[0] == 1


@pytest.mark.pg_jobs
def test_archive_failure_diagnostics_keep_owner_and_domain_visibility(_workflow_pg_case_factory, monkeypatch):
    case = _workflow_pg_case_factory()
    admin, reader = case.installer, case.manager
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    with admin.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id="system"):
        job = create(admin, "restricted")
        job_id = fail(admin, "restricted", retryable=False)
        backdate(admin)
    for archived in (False, True):
        if archived:
            with admin.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id="system"):
                assert admin.prune_jobs(domain="archive-check", statuses=["failed"], older_than_days=1) == 1
        for domain, owner, visible in (
            ("archive-check", "owner", True),
            ("archive-check", "other", False),
            ("other-domain", "owner", False),
            ("archive-check", None, False),
        ):
            with reader.scoped_rls_context(is_admin=False, domain_allowlist=domain, owner_user_id=owner):
                row = reader.get_job_or_archived(job_id, job_uuid=job["uuid"])
                assert (row is not None) is visible
                if visible:
                    assert bool(row.get("archived")) is archived
                    assert row["error_class"] == "ExampleFailure"
                    assert decoded(row["error_stack"]) == {"frames": [{"source": "step", "line": 5}]}
