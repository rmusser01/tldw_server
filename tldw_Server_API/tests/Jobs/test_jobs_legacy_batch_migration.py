"""First-use Jobs contracts on databases created before batch grouping."""

import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import jobs_admin
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs import pg_migrations
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = pytest.mark.integration
USE_SHARED_JOBS_POSTGRES = True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def connect(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], Any]:
    """Bind production manager selection and raw inspection to the same isolated DB."""
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.delenv("JOBS_PG_SKIP_SCHEMA_INIT", raising=False)
    if request.param == "postgres":
        import psycopg

        return partial(psycopg.connect, request.getfixturevalue("jobs_pg_dsn"))
    path = ensure_jobs_tables(tmp_path / "jobs.db")
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    return partial(sqlite3.connect, path)


@pytest.mark.parametrize("old_archive", [True, False], ids=["populated-archive", "no-archive"])
def test_first_manager_upgrades_legacy_batch_storage(
    connect: Callable[[], Any], old_archive: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore indexing, replay and durable events on the first use after an upgrade."""
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT INTO jobs(id,domain,queue,job_type,status) VALUES (19,'media','default','legacy','queued')"
        )
        conn.execute("DROP INDEX idx_jobs_batch_group")
        conn.execute("ALTER TABLE jobs DROP COLUMN batch_group")
        if old_archive:
            conn.execute(
                "INSERT INTO jobs_archive(archive_id,id,domain,queue,job_type,status) "
                "VALUES (23,41,'media','default','old','completed')"
            )
            conn.execute("DROP INDEX idx_jobs_archive_batch_group_scope")
            conn.execute("ALTER TABLE jobs_archive DROP COLUMN batch_group")
        else:
            conn.execute("DROP TABLE jobs_archive")
        conn.execute("DROP TABLE job_events")
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent")
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_unique")

    # The upgrade happens in a process that has not installed yet.
    monkeypatch.setattr(pg_migrations, "_INSTALLED_JOBS_SCHEMAS", {})
    manager = JobManager()
    # Inspect committed schema before any operation can run the SQLite request-local repair.
    with closing(connect()) as conn, conn:
        if isinstance(conn, sqlite3.Connection):
            assert [row[2] for row in conn.execute("PRAGMA index_info(idx_jobs_batch_group)")] == ["batch_group"]
            assert conn.execute("PRAGMA index_info(idx_jobs_archive_batch_group_scope)").fetchone()[2] == "batch_group"
        else:
            assert conn.execute(
                "SELECT pg_get_indexdef('idx_jobs_batch_group'::regclass,1,true),"
                "pg_get_indexdef('idx_jobs_archive_batch_group_scope'::regclass,1,true)"
            ).fetchone() == ("batch_group", "batch_group")
        assert conn.execute("SELECT COUNT(*) FROM job_events").fetchone() == (0,)

    options = {
        "domain": "media",
        "queue": "default",
        "job_type": "process",
        "payload": {"item": 12},
        "owner_user_id": "7",
        "batch_group": "batch-12",
        "idempotency_key": "submit-12",
    }
    job = manager.create_job(**options)
    assert [e["event_type"] for e in manager.list_job_events_after(job_id=job["id"])] == ["job.created"]
    assert manager.create_job(**options)["id"] == job["id"]
    assert [row["id"] for row in manager.list_jobs(batch_group="batch-12")] == [job["id"]]
    with closing(connect()) as conn, pytest.raises(conn.IntegrityError), conn:
        conn.execute(
            "INSERT INTO jobs(domain,queue,job_type,status,owner_user_id,idempotency_key) "
            "SELECT domain,queue,job_type,status,owner_user_id,idempotency_key FROM jobs "
            "WHERE idempotency_key='submit-12'"
        )

    # The HTTP reader constructs the next manager. Startup must preserve the event and original rows.
    app = FastAPI()
    app.include_router(jobs_admin.router, prefix="/api/v1")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=7, roles=["admin"], is_admin=True
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/jobs/events", params={"domain": "media", "job_type": "process"})
    assert response.status_code == 200, response.text
    assert [(e["job_id"], e["event_type"], e["attrs"]["idempotent"]) for e in response.json()] == [
        (job["id"], "job.created", False),
        (job["id"], "job.created", True),
    ]
    with closing(connect()) as conn, conn:
        assert conn.execute("SELECT id,job_type,status,batch_group FROM jobs ORDER BY job_type").fetchall() == [
            (19, "legacy", "queued", None),
            (job["id"], "process", "queued", "batch-12"),
        ]
        assert conn.execute("SELECT archive_id,id,job_type,status,batch_group FROM jobs_archive").fetchall() == (
            [(23, 41, "old", "completed", None)] if old_archive else []
        )


def test_sqlite_workers_retry_a_failed_batch_index_upgrade(tmp_path: Path) -> None:
    """A failed index creation rolls back its column and releases the writer lock."""
    path = ensure_jobs_tables(tmp_path / "retry.sqlite")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO jobs(domain,queue,job_type,status) VALUES ('media','default','legacy','queued')")
        conn.execute("DROP INDEX idx_jobs_batch_group")
        conn.execute("ALTER TABLE jobs DROP COLUMN batch_group")
        conn.execute("CREATE TABLE idx_jobs_batch_group (unrelated TEXT)")

    with pytest.raises(sqlite3.OperationalError, match="already a table"):
        JobManager(backend="sqlite", db_path=path)
    with closing(sqlite3.connect(path)) as conn, conn:
        assert "batch_group" not in {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        conn.execute("DROP TABLE idx_jobs_batch_group")

    start = Barrier(3)

    def install() -> None:
        start.wait(timeout=10)
        JobManager(backend="sqlite", db_path=path)

    with ThreadPoolExecutor(max_workers=3) as workers:
        pending = [workers.submit(install) for _ in range(3)]
        for worker in pending:
            worker.result(timeout=30)

    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT job_type, batch_group FROM jobs").fetchall() == [("legacy", None)]
        assert [row[2] for row in conn.execute("PRAGMA index_info(idx_jobs_batch_group)")] == ["batch_group"]


@pytest.mark.pg_jobs
def test_postgres_rolls_back_batch_upgrade_if_later_ddl_fails(
    jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave the old schema and its jobs intact until the bootstrap transaction succeeds."""
    import psycopg

    with psycopg.connect(jobs_pg_dsn) as conn:
        conn.execute("INSERT INTO jobs(domain,queue,job_type,status) VALUES ('media','default','legacy','queued')")
        conn.execute("DROP INDEX idx_jobs_batch_group")
        conn.execute("ALTER TABLE jobs DROP COLUMN batch_group")
        conn.execute("DROP TABLE job_events")
        conn.execute("CREATE TABLE job_events (id BIGINT PRIMARY KEY)")

    # The upgrade happens in a process that has not installed yet.
    monkeypatch.setattr(pg_migrations, "_INSTALLED_JOBS_SCHEMAS", {})
    with pytest.raises(psycopg.errors.UndefinedColumn, match="job_id"):
        JobManager(backend="postgres", db_url=jobs_pg_dsn)
    with psycopg.connect(jobs_pg_dsn) as conn:
        assert (
            conn.execute(
                "SELECT attname FROM pg_attribute WHERE attrelid='jobs'::regclass AND attname='batch_group'"
            ).fetchone()
            is None
        )
        conn.execute("DROP TABLE job_events")

    JobManager(backend="postgres", db_url=jobs_pg_dsn)
    with psycopg.connect(jobs_pg_dsn) as conn:
        assert conn.execute("SELECT job_type,batch_group FROM jobs").fetchall() == [("legacy", None)]
        assert conn.execute("SELECT to_regclass('idx_jobs_batch_group'),count(*) FROM job_events").fetchone() == (
            "idx_jobs_batch_group",
            0,
        )
