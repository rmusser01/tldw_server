"""Native transaction and observer checks for queue counter reconciliation."""

import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.services import jobs_metrics_service

pytestmark = pytest.mark.jobs


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def reconciler(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_BACKEND", "sqlite")
        monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "reconcile.db"))
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    return jobs_metrics_service.JobsMetricsService()


def counters(manager, job_type):
    with closing(manager._connect()) as conn:
        statement = (
            "SELECT ready_count, scheduled_count, processing_count, quarantined_count "
            "FROM job_counters WHERE domain='check' AND queue='default' AND job_type=?"
        )
        if manager.backend == "postgres":
            statement = statement.replace("?", "%s")
        row = conn.execute(statement, (job_type,)).fetchone()
        return tuple(row)


def create_job(manager, job_type, *, available_at=None):
    return manager.create_job(
        domain="check", queue="default", job_type=job_type,
        payload={}, owner_user_id="42", available_at=available_at,
    )


def corrupt_counters(manager):
    with closing(manager._connect()) as conn, conn:
        conn.execute(
            "UPDATE job_counters SET ready_count=71, scheduled_count=72, processing_count=73, "
            "quarantined_count=2, updated_at='2000-01-01 00:00:00'"
        )


def test_bounded_reconciliation_publishes_the_committed_values(reconciler, monkeypatch):
    manager = reconciler.jm
    create_job(manager, "alpha")
    create_job(manager, "alpha")
    manager.acquire_next_job(domain="check", queue="default", job_type="alpha", worker_id="worker", lease_seconds=60)
    create_job(manager, "alpha", available_at=datetime.now(timezone.utc) + timedelta(days=1))
    create_job(manager, "bravo")
    corrupt_counters(manager)
    published = []

    def observe(domain, queue, job_type, queued, processing, *, backlog, scheduled):
        published.append((domain, queue, job_type, queued, scheduled, processing, backlog, counters(manager, job_type)))

    monkeypatch.setattr(jobs_metrics_service, "set_queue_gauges", observe)
    assert reconciler.reconcile_once(limit_groups=1) == 1
    assert counters(manager, "alpha") == (1, 1, 1, 2)
    assert counters(manager, "bravo") == (71, 72, 73, 2)
    assert reconciler.reconcile_once(limit_groups=1) == 1
    assert counters(manager, "bravo") == (1, 0, 0, 2)
    assert published == [
        ("check", "default", "alpha", 1, 1, 1, 2, (1, 1, 1, 2)),
        ("check", "default", "bravo", 1, 0, 0, 1, (1, 0, 0, 2)),
    ]


def test_failed_second_counter_upsert_rolls_back_the_tick(reconciler, monkeypatch):
    manager = reconciler.jm
    create_job(manager, "alpha")
    create_job(manager, "bravo")
    corrupt_counters(manager)
    published = []
    monkeypatch.setattr(jobs_metrics_service, "set_queue_gauges", lambda *args, **kwargs: published.append(args))
    with closing(manager._connect()) as conn, conn:
        if manager.backend == "postgres":
            conn.execute("""
                CREATE FUNCTION reject_second_group() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    RAISE EXCEPTION 'cannot update second group';
                END;
                $$
                """)
            conn.execute("""
                CREATE TRIGGER reject_second_group BEFORE UPDATE ON job_counters FOR EACH ROW
                WHEN (OLD.job_type = 'bravo') EXECUTE FUNCTION reject_second_group()
                """)
        else:
            conn.execute("""
                CREATE TRIGGER reject_second_group BEFORE UPDATE ON job_counters
                WHEN OLD.job_type = 'bravo' BEGIN SELECT RAISE(ABORT, 'cannot update second group'); END
                """)

    if manager.backend == "postgres":
        from psycopg.errors import RaiseException

        error = RaiseException
    else:
        error = sqlite3.IntegrityError
    with pytest.raises(error, match="cannot update second group"):
        reconciler.reconcile_once(limit_groups=2)
    assert counters(manager, "alpha") == (71, 72, 73, 2)
    assert counters(manager, "bravo") == (71, 72, 73, 2)
    assert published == []


@pytest.mark.pg_jobs
def test_concurrent_pg_counter_change_prevents_a_stale_reconcile(
    jobs_pg_dsn, monkeypatch,
):
    from psycopg.errors import SerializationFailure

    monkeypatch.setenv("JOBS_DB_URL", jobs_pg_dsn)
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    reconciler = jobs_metrics_service.JobsMetricsService()
    manager = reconciler.jm
    create_job(manager, "alpha")
    corrupt_counters(manager)
    publisher = []
    monkeypatch.setattr(jobs_metrics_service, "set_queue_gauges", lambda *args, **kwargs: publisher.append(args))
    original_cursor = manager._pg_cursor
    injected = False

    class InterleavedCursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def __getattr__(self, name):
            return getattr(self.cursor, name)

        def execute(self, sql, params=None):
            nonlocal injected
            if sql.startswith("INSERT INTO job_counters") and not injected:
                injected = True
                create_job(manager, "alpha")
            return self.cursor.execute(sql, params)

    @contextmanager
    def interleave_admission(conn):
        with original_cursor(conn) as cursor:
            yield InterleavedCursor(cursor)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_pg_cursor", interleave_admission)
        with pytest.raises(SerializationFailure):
            reconciler.reconcile_once(limit_groups=1)
    assert counters(manager, "alpha") == (72, 72, 73, 2)
    assert publisher == []
    assert reconciler.reconcile_once(limit_groups=1) == 1
    assert counters(manager, "alpha") == (2, 0, 0, 2)
