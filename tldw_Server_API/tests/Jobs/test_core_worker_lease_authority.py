"""Exercise the core worker's lease and claim guarantees against owned test databases."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Jobs import manager as manager_module
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.postgres import lifecycle as postgres_lifecycle


def _enqueue(manager: JobManager) -> int:
    return manager.create_job(
        domain="chatbooks", queue="default", job_type="import", payload={}, owner_user_id="owner-1"
    )["id"]


def _claim(manager: JobManager, *, lease_seconds: int = 60, **kwargs):
    return manager.acquire_next_job(
        domain="chatbooks", queue="default", worker_id="worker-1", lease_seconds=lease_seconds, **kwargs
    )


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def test_owned_renewal_reports_committed_deadline_and_never_revives_a_lease(
    backend: str, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend == "postgres":
        manager = JobManager(None, backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    # This worker must keep its ownership predicate even when legacy enforcement is off.
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "0")
    job_id = _enqueue(manager)
    claim = _claim(manager, cooperative=True)
    assert claim is not None and claim["id"] == job_id
    assert claim["lease_deadline_monotonic"] > monotonic() + 45
    lease_id = claim["lease_id"]
    assert manager.renew_owned_job_lease(job_id, seconds=120, worker_id="wrong", lease_id=lease_id) is None
    assert manager.renew_owned_job_lease(job_id, seconds=120, worker_id="worker-1", lease_id="wrong") is None

    # Guarded renewal must use the database clock, not a skewed application clock.
    monkeypatch.setattr(manager, "_clock", SimpleNamespace(now_utc=lambda: datetime.now(timezone.utc) - timedelta(hours=1)))
    deadline = manager.renew_owned_job_lease(job_id, seconds=120, worker_id="worker-1", lease_id=lease_id)
    assert deadline is not None
    persisted = datetime.fromisoformat(str(manager.get_job(job_id)["leased_until"]))
    if persisted.tzinfo is None:
        persisted = persisted.replace(tzinfo=timezone.utc)
    remaining = (persisted - datetime.now(timezone.utc)).total_seconds()
    assert remaining > 90 and deadline > monotonic() + 90
    assert deadline - monotonic() == pytest.approx(remaining, abs=2)

    with closing(manager._connect()) as conn, conn:
        if backend == "postgres":
            conn.execute("UPDATE jobs SET leased_until = now() - interval '1 minute' WHERE id = %s", (job_id,))
        else:
            conn.execute("UPDATE jobs SET leased_until = datetime('now', '-1 minute') WHERE id = ?", (job_id,))
    expired = manager.get_job(job_id)["leased_until"]
    assert manager.renew_owned_job_lease(job_id, seconds=120, worker_id="worker-1", lease_id=lease_id) is None
    assert manager.get_job(job_id)["leased_until"] == expired


def test_sqlite_cooperative_one_second_lease_can_extend_before_expiration(tmp_path: Path) -> None:
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    job_id = _enqueue(manager)
    claim = _claim(manager, cooperative=True, lease_seconds=1)
    assert claim is not None
    assert "." in claim["leased_until"], "a whole-second lease can be nearly expired on arrival"
    sleep(0.10)
    deadline = manager.renew_owned_job_lease(job_id, seconds=1, worker_id="worker-1", lease_id=claim["lease_id"])
    assert deadline is not None and deadline > claim["lease_deadline_monotonic"]


@pytest.mark.pg_jobs
@pytest.mark.parametrize("report", [False, True])
def test_postgres_claim_report_requires_a_rolled_back_mutation(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch, report: bool
) -> None:
    from psycopg.errors import QueryCanceled

    from tldw_Server_API.app.core.Utils.jobs_errors import JobClaimRolledBack

    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "1")
    manager = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    job_id = _enqueue(manager)

    def time_out_after_claim(cur, *, acquired):
        assert acquired["id"] == job_id and acquired["status"] == "processing"
        cur.execute("SET LOCAL statement_timeout = '30ms'")
        cur.execute("SELECT pg_sleep(1)")

    with monkeypatch.context() as staged:
        staged.setattr(postgres_lifecycle, "_bump_acquired_counters_best_effort", time_out_after_claim)
        with pytest.raises(JobClaimRolledBack if report else QueryCanceled) as timeout:
            _claim(manager, **({"cooperative": True} if report else {}))
    if report:
        assert isinstance(timeout.value.__cause__, QueryCanceled)
    queued = manager.get_job(job_id)
    assert queued["status"] == "queued" and queued["lease_id"] is None
    assert _claim(manager)["id"] == job_id


@pytest.mark.pg_jobs
def test_postgres_claim_commit_error_does_not_report_rollback(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from psycopg.errors import QueryCanceled

    manager = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    job_id = _enqueue(manager)

    def lose_commit_response(conn, *args, **kwargs):
        commit = conn.commit

        def commit_then_raise():
            commit()
            raise QueryCanceled("claim commit response was lost")

        monkeypatch.setattr(conn, "commit", commit_then_raise)
        return postgres_lifecycle.acquire_job(conn, *args, **kwargs)

    monkeypatch.setattr(manager_module, "_postgres_acquire_job", lose_commit_response)
    with pytest.raises(QueryCanceled, match="claim commit response was lost"):
        _claim(manager, cooperative=True)
    assert manager.get_job(job_id)["status"] == "processing"


@pytest.mark.pg_jobs
def test_postgres_renewal_cannot_revive_lease_that_expires_while_waiting_for_row_lock(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    manager = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    renewing_worker = JobManager(None, backend="postgres", db_url=jobs_pg_dsn)
    # Keep this fixture-owned checkout waiting longer than the lease, but still bounded.
    monkeypatch.setattr(
        renewing_worker, "_connect",
        lambda: psycopg.connect(jobs_pg_dsn, options="-c lock_timeout=6s -c statement_timeout=7s"),
    )
    job_id = _enqueue(manager)
    claim = _claim(manager)
    assert claim is not None
    with manager._connect() as setup:
        expected = setup.execute(
            "UPDATE jobs SET leased_until=clock_timestamp()+interval '3 seconds' WHERE id=%s RETURNING leased_until",
            (job_id,),
        ).fetchone()[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        with manager._connect() as blocker:
            blocker.execute("SELECT id FROM jobs WHERE id=%s FOR UPDATE", (job_id,))
            pending = pool.submit(
                renewing_worker.renew_owned_job_lease,
                job_id, seconds=120, worker_id="worker-1", lease_id=claim["lease_id"],
            )
            # Observe the real waiter while the stored lease is still valid.
            while True:
                now, waiting = blocker.execute(
                    "SELECT clock_timestamp(), EXISTS (SELECT 1 FROM pg_locks "
                    "WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid)))"
                ).fetchone()
                assert now < expected, "no renewal was blocked before the lease expired"
                if waiting:
                    break
                sleep(0.02)
            blocker.execute("SELECT pg_sleep_until(%s)", (expected,))
        assert pending.result(timeout=5) is None
    assert manager.get_job(job_id)["leased_until"] == expected


def test_claim_rollback_error_is_not_classified_as_confirmed() -> None:
    errors = pytest.importorskip("psycopg.errors")

    class BrokenRollback:
        def rollback(self):
            raise errors.QueryCanceled("rollback did not complete")

    with pytest.raises(errors.QueryCanceled, match="rollback did not complete"):
        with postgres_lifecycle._report_rolled_back_claim_timeout(BrokenRollback(), enabled=True):
            raise errors.LockNotAvailable("claim timed out")
