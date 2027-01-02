"""Native coverage for overlapping, failure-recoverable PostgreSQL Jobs startup."""

from __future__ import annotations

import multiprocessing
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

from tldw_Server_API.app.core.DB_Management import jobs_transaction_helpers
from tldw_Server_API.app.core.DB_Management.jobs_failed_requeue import ensure_retry_admission_index
from tldw_Server_API.app.core.exceptions import JobsRetryAdmissionIndexError
from tldw_Server_API.app.core.Jobs import pg_migrations
from tldw_Server_API.app.core.Jobs.manager import JobManager

psycopg = pytest.importorskip("psycopg")
pytestmark = pytest.mark.pg_jobs


@pytest.fixture
def _pg_jobs_db_url(pg_temp_db, monkeypatch):
    """This module exercises bootstrap itself on the unprovisioned repository fixture."""
    monkeypatch.setenv("JOBS_DB_URL", pg_temp_db["dsn"])


def _start_worker(dsn: str, number: int) -> None:
    """The operator's direct initializer must coexist with normal Jobs workers."""
    if number == 0:
        pg_migrations.ensure_jobs_tables_pg(dsn)
    else:
        JobManager(backend="postgres", db_url=dsn)


def _named_connection(dsn: str, number: int) -> str:
    url = urlsplit(dsn)
    query = dict(parse_qsl(url.query))
    query["application_name"] = f"jobs-schema-worker-{number}"
    return urlunsplit(url._replace(query=urlencode(query)))


def _enqueue_and_claim(dsn: str) -> None:
    manager = JobManager(backend="postgres", db_url=dsn)
    job = manager.create_job(
        domain="jobs-schema-startup", queue="default", job_type="probe", payload={}, owner_user_id="owner"
    )
    claim = manager.acquire_next_job(
        domain="jobs-schema-startup", queue="default", worker_id="probe-worker", lease_seconds=60
    )
    assert claim and (claim["id"], claim["status"]) == (job["id"], "processing")


def _wait_for_workers(observer: psycopg.Connection, results: list[Future]) -> None:
    """Observe every worker in PostgreSQL while the test holds the migration gate."""
    deadline = time.monotonic() + 15
    waiting = 0
    while time.monotonic() < deadline:
        waiting = observer.execute("""
            SELECT COUNT(DISTINCT application_name) FROM pg_stat_activity
            WHERE datname=current_database() AND application_name LIKE 'jobs-schema-worker-%'
              AND (wait_event_type='Lock' OR
                   (state='idle' AND query LIKE 'SELECT pg_try_advisory_lock(%'))
        """).fetchone()[0]
        if waiting == len(results):
            return
        for result in results:
            if result.done():
                result.result()
                pytest.fail("A schema worker finished before the installer was released")
        time.sleep(0.025)
    pytest.fail(f"Only {waiting} of {len(results)} schema workers reached the migration gate")


@pytest.mark.parametrize("existing", [False, True], ids=["fresh", "existing"])
def test_independent_workers_initialize_one_database(pg_temp_db, monkeypatch, existing):
    dsn = pg_temp_db["dsn"]
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")
    if existing:
        JobManager(backend="postgres", db_url=dsn)
    # Hold the first real DDL statement until every worker reaches PostgreSQL.
    # Rolling back the temporary relation restores a completely empty database.
    with (
        ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as workers,
        psycopg.connect(dsn) as gate,
        psycopg.connect(dsn, autocommit=True) as observer,
    ):
        gate.execute("LOCK TABLE jobs IN ACCESS EXCLUSIVE MODE" if existing else "CREATE TABLE jobs (id BIGINT)")
        results = [workers.submit(_start_worker, _named_connection(dsn, n), n) for n in range(4)]
        try:
            _wait_for_workers(observer, results)
        finally:
            gate.rollback()
        for result in results:
            result.result(timeout=45)
    _enqueue_and_claim(dsn)


def test_failed_migration_can_be_retried_and_external_schema_is_untouched(pg_temp_db, monkeypatch):
    dsn = pg_temp_db["dsn"]
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute("CREATE TABLE startup_index_name_conflict (id INTEGER)")
        admin.execute("CREATE INDEX idx_jobs_archive_lookup_id ON startup_index_name_conflict(id)")
        with pytest.raises(RuntimeError, match="belongs to another table"):
            JobManager(backend="postgres", db_url=dsn)
        admin.execute("ALTER INDEX idx_jobs_archive_lookup_id RENAME TO original_index")
        _enqueue_and_claim(dsn)
        admin.execute("DROP INDEX idx_jobs_archive_lookup_id")
        monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")
        _enqueue_and_claim(dsn)
        assert admin.execute("SELECT to_regclass('idx_jobs_archive_lookup_id')").fetchone()[0] is None


def test_standalone_helpers_wait_during_concurrent_index_install(pg_temp_db, monkeypatch):
    """Separate callers must respect ownership after initial transactional DDL commits."""
    dsn = pg_temp_db["dsn"]
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")
    monkeypatch.delenv("JOBS_PG_RLS_ROLE", raising=False)
    JobManager(backend="postgres", db_url=dsn)
    # A process that has not installed yet, as after a restart.
    monkeypatch.setattr(pg_migrations, "_INSTALLED_JOBS_SCHEMAS", {})
    retry_index_key = "tldw.jobs.job_events.retry_admission_index.v1"
    with ThreadPoolExecutor(max_workers=4) as workers, psycopg.connect(dsn, autocommit=True) as gate:
        gate.execute("DROP INDEX idx_jobs_archive_lookup_id")
        gate.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (retry_index_key,))
        installer = workers.submit(JobManager, backend="postgres", db_url=dsn)
        try:
            # This index is restored after the audit commits, immediately before
            # the installer's concurrent retry-index phase waits on our session.
            deadline = time.monotonic() + 15
            while not gate.execute("SELECT to_regclass('idx_jobs_archive_lookup_id')").fetchone()[0]:
                if installer.done():
                    installer.result()
                    pytest.fail("The installer finished before the retry index was released")
                if time.monotonic() >= deadline:
                    pytest.fail("The installer did not reach the concurrent-index phase")
                time.sleep(0.025)
            helpers = [
                workers.submit(helper, _named_connection(dsn, number))
                for number, helper in enumerate(
                    (
                        pg_migrations.ensure_job_events_pg,
                        pg_migrations.ensure_job_counters_pg,
                        pg_migrations.ensure_jobs_rls_policies_pg,
                    )
                )
            ]
            _wait_for_workers(gate, helpers)
        finally:
            gate.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (retry_index_key,))
        installer.result(timeout=30)
        for result in helpers:
            result.result(timeout=30)
        assert gate.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_policies WHERE schemaname=current_schema() "
            "AND tablename='job_idempotency_receipts' AND policyname='job_idempotency_receipts_select')"
        ).fetchone()[0]


def test_contended_startup_times_out_and_external_workers_still_run(pg_temp_db, monkeypatch):
    """A bounded lock failure must leave both external and later regular workers usable."""
    dsn = pg_temp_db["dsn"]
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")
    JobManager(backend="postgres", db_url=dsn)
    # A process that has not installed yet, as after a restart.
    monkeypatch.setattr(pg_migrations, "_INSTALLED_JOBS_SCHEMAS", {})
    with psycopg.connect(dsn, autocommit=True) as owner:
        owner.execute("DROP INDEX idx_jobs_archive_lookup_id")
        owner.execute("SELECT pg_advisory_lock(hashtextextended('tldw.jobs.schema_startup', 0))")
        with monkeypatch.context() as settings:
            settings.setenv("JOBS_PG_ARCHIVE_MIGRATION_STATEMENT_TIMEOUT_MS", "200")
            with pytest.raises(psycopg.errors.LockNotAvailable, match="schema initialization advisory lock timeout"):
                JobManager(backend="postgres", db_url=dsn)
            settings.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")
            _enqueue_and_claim(dsn)
        assert owner.execute("SELECT to_regclass('idx_jobs_archive_lookup_id')").fetchone()[0] is None
    _enqueue_and_claim(dsn)


@pytest.mark.integration
def test_disabled_retry_index_timeouts_use_bounded_thirty_second_fallback(
    pg_temp_db: dict[str, object], monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    """Real lock contention stays bounded without server timeouts or an AuthNZ lifespan."""
    assert "jobs_pg_dsn" not in request.fixturenames
    assert "isolated_test_environment" not in request.fixturenames
    dsn = str(pg_temp_db["dsn"])
    pg_migrations.ensure_jobs_tables_pg(dsn)
    lock_key = "tldw.jobs.job_events.retry_admission_index.v1"
    with psycopg.connect(dsn, autocommit=True) as leader:
        leader.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (lock_key,))
        with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("SET lock_timeout=0")
            cur.execute("SET statement_timeout=0")
            # Advance only the Python wait budget, not PostgreSQL state or clocks.
            ticks = iter([100.0, 129.99, 130.01])
            sleeps: list[float] = []
            with monkeypatch.context() as patch:
                patch.setattr(jobs_transaction_helpers, "monotonic", ticks.__next__)
                patch.setattr(jobs_transaction_helpers, "sleep", sleeps.append)
                with pytest.raises(JobsRetryAdmissionIndexError, match="retry.admission.*advisory lock.*timeout"):
                    ensure_retry_admission_index(cur, backend="postgres")
            assert sleeps == pytest.approx([0.01])
            leader.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (lock_key,))
            ensure_retry_admission_index(cur, backend="postgres")
