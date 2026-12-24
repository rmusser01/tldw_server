"""Only an exact, still-live workspace indexing lease can extend its authority."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from time import monotonic, sleep

import pytest

from tldw_Server_API.app.core.Jobs import admin_operations
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import EnsureLeaseHorizonCommand
from tldw_Server_API.app.core.Jobs.operations.postgres import lifecycle as postgres
from tldw_Server_API.app.core.Jobs.operations.resource import ResourceAdmissionStore
from tldw_Server_API.app.core.Jobs.operations.sqlite import lifecycle as sqlite
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import make_command, make_request, sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire, admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration


def _ensure_horizon(manager: JobManager, attempt: ResourceAttempt) -> bool:
    """Exercise backend renewal directly; the manager facade is webhook-only."""
    job = manager.get_job(attempt.job_id)
    command = EnsureLeaseHorizonCommand(
        attempt.job_id, job["domain"], job["queue"], job["job_type"], job["payload"],
        attempt.worker_id, attempt.lease_id, 600,
    )
    with closing(manager._connect()) as conn:
        if manager.backend == "postgres":
            return postgres.ensure_lease_horizon(conn, manager._pg_cursor, command=command).ensured
        return sqlite.ensure_lease_horizon(conn, command=command).ensured


def test_expired_leases_cannot_be_revived_or_advanced(vector_manager: JobManager) -> None:
    """Even a matching lease cannot regain authority after the database deadline."""
    jm = vector_manager
    attempts = []
    for owner in ("1", "2", "3"):
        admit(jm, owner_user_id=owner)
        attempts.append(acquire(jm))
    reserved, dispatched, publishing = attempts
    assert jm.mark_vector_dispatched(dispatched)
    assert jm.mark_vector_dispatched(publishing)
    assert jm.begin_vector_publication(publishing)
    sql(jm, "UPDATE jobs SET leased_until='2000-01-01 00:00:00' WHERE status='processing'")
    items = [
        {"job_id": a.job_id, "worker_id": a.worker_id, "lease_id": a.lease_id, "seconds": 300}
        for a in attempts
    ]
    before = sql(jm, "SELECT * FROM jobs ORDER BY id", rows=True)
    for enforce in (True, False):
        assert jm.batch_renew_leases(items, enforce=enforce) == 0
        for item in items:
            assert not jm.renew_job_lease(**item, enforce=enforce, progress_message="late")
    for attempt in attempts:
        assert not _ensure_horizon(jm, attempt)
        assert not jm.renew_live_lease(attempt.job_id, attempt.lease_id, seconds=300)
        assert jm.renew_owned_job_lease(
            attempt.job_id, worker_id=attempt.worker_id, lease_id=attempt.lease_id, seconds=300
        ) is None
    assert not jm.mark_vector_dispatched(reserved)
    assert not jm.begin_vector_publication(dispatched)
    assert not jm.settle_vector_attempt(publishing, published=True)
    assert sql(jm, "SELECT * FROM jobs ORDER BY id", rows=True) == before


def test_live_renewals_require_both_ids_even_with_enforcement_off(vector_manager: JobManager) -> None:
    """Valid renewals work across the phase changes; stale and token-only calls cannot write."""
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    job_id = attempt.job_id
    worker, lease = attempt.worker_id, attempt.lease_id
    before = jm.get_job(job_id)["leased_until"]
    for w, token in ((None, None), ("", lease), (worker, ""), ("other", lease), (worker, "stale")):
        item = {"job_id": job_id, "worker_id": w, "lease_id": token, "seconds": 600}
        assert not jm.renew_job_lease(**item, enforce=False)
        assert jm.batch_renew_leases([item], enforce=False) == 0
    assert not jm.renew_live_lease(job_id, lease, seconds=600)
    assert jm.get_job(job_id)["leased_until"] == before
    assert jm.renew_job_lease(
        job_id, worker_id=worker, lease_id=lease, seconds=120, enforce=False, progress_percent=12
    )
    renewed = jm.get_job(job_id)["leased_until"]
    assert renewed > before
    assert jm.mark_vector_dispatched(attempt)
    valid = {"job_id": job_id, "worker_id": worker, "lease_id": lease, "seconds": 240}
    assert jm.batch_renew_leases([{**valid, "lease_id": "stale"}, valid], enforce=False) == 1
    assert jm.get_job(job_id)["leased_until"] > renewed
    assert jm.begin_vector_publication(attempt)
    assert jm.renew_owned_job_lease(job_id, worker_id=worker, lease_id=lease, seconds=360) is not None
    assert _ensure_horizon(jm, attempt)
    assert jm.settle_vector_attempt(attempt, published=True)


def test_nonresource_previews_do_not_materialize_jobs(vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrelated domains need only a count, not payloads and mutation locks."""
    jm = vector_manager

    def unexpected_mutation(*args: object, **kwargs: object) -> None:
        pytest.fail("unrelated preview entered resource mutation")

    monkeypatch.setattr(jm, "_resource_mutation", unexpected_mutation)
    filters = {"domain": "audio", "queue": None, "job_type": None, "job_id": None, "dry_run": True}
    assert admin_operations.batch_cancel(jm, **filters) == 0
    assert admin_operations.batch_requeue_quarantined(jm, **filters) == 0
    assert jm.retry_now_jobs(**filters) == 0


def test_claims_retry_preview_respects_active_successor(vector_manager: JobManager) -> None:
    """Claims is also a resource domain; the raw failed count is not its retry count."""
    jm = vector_manager
    failed = jm.admit_resource_job(make_command(), request=make_request(key="old")).job
    lease = jm.acquire_next_job(domain="claims", queue="default", worker_id="claims", lease_seconds=60)
    assert jm.fail_job(
        failed["id"], worker_id="claims", lease_id=lease["lease_id"], error="test", retryable=False
    )
    assert jm.admit_resource_job(make_command(), request=make_request(key="next")).kind == "created"
    assert jm.retry_now_jobs(domain="claims", dry_run=True) == jm.retry_now_jobs(domain="claims") == 0


def _population(jm: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mix ordinary, queued, protected, finished and superseded work under both resource domains."""
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    admit(jm)
    publishing = acquire(jm)
    assert jm.mark_vector_dispatched(publishing) and jm.begin_vector_publication(publishing)
    admit(jm, owner_user_id="2")
    admit(jm, owner_user_id="3")
    cancelled = admit(jm, owner_user_id="4").job
    assert jm.cancel_job(cancelled["id"], expected_uuid=cancelled["uuid"])
    for retryable in (False, False, True):
        jm.create_job(
            domain="media_ingest", queue="default", job_type="ordinary", payload={"text": "private body"},
            owner_user_id="1",
        )
        job = jm.acquire_next_job(domain="media_ingest", queue="default", worker_id="worker", lease_seconds=60)
        assert jm.fail_job(
            job["id"], worker_id="worker", lease_id=job["lease_id"], error="stopped", error_code="stopped",
            retryable=retryable,
        )
    jm.create_job(domain="media_ingest", queue="default", job_type="ordinary", payload={}, owner_user_id="1")
    failed = jm.admit_resource_job(make_command(), request=make_request(key="old")).job
    lease = jm.acquire_next_job(domain="claims", queue="default", worker_id="claims", lease_seconds=60)
    assert jm.fail_job(failed["id"], worker_id="claims", lease_id=lease["lease_id"], error="test", retryable=False)
    assert jm.admit_resource_job(make_command(), request=make_request(key="next")).kind == "created"


_PREVIEWS = {
    "cancel": lambda jm, domain, dry_run: admin_operations.batch_cancel(
        jm, domain=domain, queue=None, job_type=None, job_id=None, dry_run=dry_run),
    "requeue": lambda jm, domain, dry_run: admin_operations.batch_requeue_quarantined(
        jm, domain=domain, queue=None, job_type=None, job_id=None, dry_run=dry_run),
    "retry": lambda jm, domain, dry_run: jm.retry_now_jobs(domain=domain, dry_run=dry_run),
    "retry-everywhere": lambda jm, domain, dry_run: jm.retry_now_jobs(only_failed=False, dry_run=dry_run),
}


@pytest.mark.parametrize("operation,domain,count", [
    ("cancel", "media_ingest", 3), ("cancel", "claims", 1), ("requeue", "media_ingest", 1),
    ("retry", "media_ingest", 2), ("retry", "claims", 0), ("retry-everywhere", None, 2),
])
def test_preview_counts_the_change_without_reading_payloads_or_locking(
    vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch, operation: str, domain: str | None, count: int
) -> None:
    """A dry run touches only what it matches on, and names exactly what the operation then changes."""
    jm = vector_manager
    _population(jm, monkeypatch)
    statements: list[str] = []
    execute = ResourceAdmissionStore.execute

    def record(store: ResourceAdmissionStore, statement: str, values: tuple = ()) -> object:
        """Observe the preview's own SQL and still run it."""
        statements.append(statement)
        return execute(store, statement, values)

    run = _PREVIEWS[operation]
    with monkeypatch.context() as watched:
        watched.setattr(ResourceAdmissionStore, "execute", record)
        assert run(jm, domain, True) == count
    assert statements
    for statement in statements:
        assert "FOR UPDATE" not in statement and "payload" not in statement
        assert not ("SELECT *" in statement and "FROM jobs" in statement), statement
    assert run(jm, domain, False) == count


@pytest.mark.pg_jobs
@pytest.mark.parametrize("vector_manager", ["postgres"], indirect=True)
def test_preview_neither_waits_for_nor_takes_row_locks(vector_manager: JobManager, jobs_pg_dsn: str) -> None:
    """Counting must not stall behind the workers it counts."""
    import psycopg

    admit(vector_manager)
    with psycopg.connect(jobs_pg_dsn) as blocker:
        for table in ("job_resource_heads", "jobs", "workspace_vector_attempts"):
            blocker.execute(f"SELECT * FROM {table} FOR UPDATE")
        assert _PREVIEWS["cancel"](vector_manager, "media_ingest", True) == 1


@pytest.mark.pg_jobs
@pytest.mark.parametrize("vector_manager", ["postgres"], indirect=True)
def test_postgres_renewal_rechecks_deadline_after_lock_wait(vector_manager: JobManager, jobs_pg_dsn: str) -> None:
    """An UPDATE predicate checked before waiting on an unchanged row is insufficient."""
    import psycopg

    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    item = {
        "job_id": attempt.job_id, "worker_id": attempt.worker_id,
        "lease_id": attempt.lease_id, "seconds": 300,
    }
    with ThreadPoolExecutor(max_workers=1) as pool, psycopg.connect(jobs_pg_dsn) as blocker:
        for batch in (False, True):
            # Let the lease expire before Jobs' two-second PG lock timeout.
            blocker.execute(
                "UPDATE jobs SET leased_until=clock_timestamp()+interval '1 second' WHERE id=%s",
                (attempt.job_id,),
            )
            blocker.commit()
            blocker.execute("SELECT id FROM jobs WHERE id=%s FOR UPDATE", (attempt.job_id,))
            if batch:
                future = pool.submit(jm.batch_renew_leases, [item], enforce=False)
            else:
                future = pool.submit(jm.renew_job_lease, **item, enforce=False)
            deadline = monotonic() + 5
            while not blocker.execute(
                "SELECT EXISTS(SELECT 1 FROM pg_locks WHERE NOT granted "
                "AND pg_backend_pid() = ANY(pg_blocking_pids(pid)))"
            ).fetchone()[0]:
                assert monotonic() < deadline and not future.done(), "renewal did not wait on the Job lock"
                sleep(0.01)
            remaining = blocker.execute(
                "SELECT EXTRACT(EPOCH FROM leased_until-clock_timestamp()) FROM jobs WHERE id=%s", (attempt.job_id,)
            ).fetchone()[0]
            assert remaining > 0
            blocker.execute("SELECT pg_sleep(%s)", (float(remaining) + 0.05,))
            blocker.commit()
            assert not future.result(timeout=10)
