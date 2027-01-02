"""The first JobManager creates a PostgreSQL Jobs database that does not exist yet."""

from __future__ import annotations

import multiprocessing
import secrets
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

import pytest
from loguru import logger

from tldw_Server_API.app.core.Jobs.manager import JobManager

psycopg = pytest.importorskip("psycopg")
from psycopg import sql  # noqa: E402 -- follows the importorskip guard

pytestmark = pytest.mark.pg_jobs


@pytest.fixture
def _pg_jobs_db_url(pg_temp_db, monkeypatch):
    """Leave provisioning to the tests; pg_temp_db only supplies the server and its login."""
    monkeypatch.setenv("JOBS_DB_URL", pg_temp_db["dsn"])
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")


@pytest.fixture
def admin(pg_temp_db) -> Iterator[psycopg.Connection]:
    """Autocommit session outside the missing database."""
    with psycopg.connect(pg_temp_db["dsn"], autocommit=True) as conn:
        yield conn


@pytest.fixture
def missing(admin) -> Iterator[str]:
    """Name of a database that does not exist, and that needs quoting in SQL and in a URL."""
    name = f'jobs missing/"{secrets.token_hex(6)}'
    yield name
    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def _url(pg_temp_db: dict, name: str, *, login: str | None = None, **query: str) -> str:
    parts = urlsplit(str(pg_temp_db["dsn"]))
    netloc = f"{login}@{parts.netloc.rpartition('@')[2]}" if login else parts.netloc
    return urlunsplit(
        parts._replace(netloc=netloc, path="/" + quote(name, safe=""), query=urlencode(query, quote_via=quote))
    )


def _warm_up(barrier) -> None:
    """Return once every worker process has started and imported this module."""
    barrier.wait(timeout=90)


def _exists(admin: psycopg.Connection, name: str) -> bool:
    return admin.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone() is not None


def _enqueue(dsn: str) -> dict:
    return JobManager(backend="postgres", db_url=dsn).create_job(
        domain="missing-db", queue="default", job_type="probe", payload={}, owner_user_id="owner"
    )


def test_first_manager_creates_and_provisions_missing_database(pg_temp_db, missing):
    dsn = _url(pg_temp_db, missing)
    job = _enqueue(dsn)
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT id FROM jobs").fetchall() == [(job["id"],)]


def test_running_process_does_not_replace_a_database_that_was_removed(pg_temp_db, admin, missing):
    """An operator may be restoring or renaming it; an empty copy would silently take new jobs."""
    dsn = _url(pg_temp_db, missing)
    _enqueue(dsn)
    admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(missing)))
    with pytest.raises(psycopg.OperationalError, match="does not exist"):
        JobManager(backend="postgres", db_url=dsn)
    assert not _exists(admin, missing)


def test_creation_is_logged_without_the_login(pg_temp_db, missing):
    """A mistyped name now starts on an empty queue, so the log has to say so."""
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        JobManager(backend="postgres", db_url=_url(pg_temp_db, missing))
    finally:
        logger.remove(sink)
    created = [message for message in messages if missing in message]
    assert len(created) == 1
    assert urlsplit(str(pg_temp_db["dsn"])).netloc.rpartition("@")[0] not in created[0]


def test_processes_creating_the_database_together_all_succeed(pg_temp_db, admin, missing):
    """Hold both CREATE DATABASE statements after their existence check, then release them.

    Finding the sessions by application_name also shows that the maintenance connection
    keeps the query options of the URL, which include sslmode in real deployments.
    """
    tag = f"jobs-missing-{secrets.token_hex(6)}"
    dsn = _url(pg_temp_db, missing, application_name=tag)
    context = multiprocessing.get_context("spawn")
    with (
        context.Manager() as manager,
        ProcessPoolExecutor(max_workers=2, mp_context=context) as workers,
        psycopg.connect(pg_temp_db["dsn"]) as gate,
    ):
        # Start both processes first: the lock below holds up every CREATE DATABASE on the server.
        barrier = manager.Barrier(2)
        for started in [workers.submit(_warm_up, barrier) for _ in range(2)]:
            started.result(timeout=90)
        # SHARE lets sessions connect but blocks the catalog insert of CREATE DATABASE.
        gate.execute("LOCK TABLE pg_database IN SHARE MODE")
        results = [workers.submit(_enqueue, dsn) for _ in range(2)]
        try:
            deadline = time.monotonic() + 20
            waiting = 0
            while waiting < 2 and time.monotonic() < deadline and not any(r.done() for r in results):
                waiting = admin.execute(
                    "SELECT count(*) FROM pg_stat_activity WHERE application_name=%s "
                    "AND query LIKE 'CREATE DATABASE%%' AND wait_event_type='Lock'",
                    (tag,),
                ).fetchone()[0]
                time.sleep(0.02)
        finally:
            gate.rollback()
        jobs = [result.result(timeout=90) for result in results]
    assert waiting == 2
    assert len({job["id"] for job in jobs}) == 2


def test_login_that_may_not_create_databases_sees_the_original_error(pg_temp_db, admin, missing):
    role = f"jobs_nocreate_{secrets.token_hex(6)}"
    password = secrets.token_hex(12)
    admin.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(sql.Identifier(role), sql.Literal(password)))
    try:
        with pytest.raises(psycopg.OperationalError, match="does not exist") as caught:
            JobManager(backend="postgres", db_url=_url(pg_temp_db, missing, login=f"{role}:{password}"))
        assert isinstance(caught.value.__cause__, psycopg.errors.InsufficientPrivilege)
        assert caught.value.__cause__.__context__ is None  # No cycle for code that walks the chain.
        assert not _exists(admin, missing)
    finally:
        admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_other_connection_errors_do_not_create_a_database(pg_temp_db, admin, missing):
    with pytest.raises(psycopg.OperationalError) as caught:
        JobManager(backend="postgres", db_url=_url(pg_temp_db, missing, login=f"no_such_role_{secrets.token_hex(4)}:x"))
    assert caught.value.__cause__ is None
    assert not _exists(admin, missing)
