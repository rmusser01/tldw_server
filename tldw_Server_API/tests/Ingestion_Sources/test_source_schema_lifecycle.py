"""Exercise source schema migration and the SQL issued by warm entry points."""

import asyncio
import sqlite3
from types import SimpleNamespace

import aiosqlite
import pytest
import pytest_asyncio

from tldw_Server_API.app.api.v1.endpoints import ingestion_sources as endpoints
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Ingestion_Sources import jobs as source_jobs
from tldw_Server_API.app.core.Ingestion_Sources import service
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services import ingestion_sources_cleanup_service as cleanup
from tldw_Server_API.app.services import ingestion_sources_scheduler as scheduler
from tldw_Server_API.app.services import ingestion_sources_worker as worker

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.mark.parametrize("catalog", ["new", "pre-presence", "independent-migration"])
async def test_sqlite_pool_migrates_source_catalog(tmp_path, catalog):
    path = tmp_path / "auth.sqlite"
    if catalog != "new":
        # Model a fully migrated old installation, with an item predating presence.
        await asyncio.to_thread(apply_authnz_migrations, path, 111)
        async with aiosqlite.connect(path) as db:
            db.row_factory = aiosqlite.Row
            await service.ensure_ingestion_sources_schema(db)
            source = await service.create_source(
                db, user_id=19, payload={"source_type": "local_directory", "sink_type": "notes"}
            )
            item = await service.upsert_source_item(
                db,
                source_id=source["id"],
                normalized_relative_path="retained.md",
                content_hash="content",
                sync_status="active",
                binding={"note_id": 37},
                present_in_source=True,
            )
            await db.execute("ALTER TABLE ingestion_source_items DROP COLUMN present_in_source")
            if catalog == "independent-migration":
                await db.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at) VALUES (112, ?, CURRENT_TIMESTAMP)",
                    ("Independent migration",),
                )
            await db.commit()

    settings = Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{path}")
    async def open_and_read():
        pool = database.DatabasePool(settings)
        try:
            await pool.initialize()
            async with pool.acquire() as db:
                if catalog != "new":
                    assert await service.list_source_items(db, source_id=source["id"]) == [item]  # nosec B101
                else:
                    assert await service.list_sources_by_user(db, user_id=19) == []  # nosec B101
        finally:
            await pool.close()

    if catalog != "new":
        # Two processes can open the same pre-presence store before either has repaired it.
        await asyncio.gather(open_and_read(), open_and_read())
    else:
        await open_and_read()
    await open_and_read()
    with sqlite3.connect(path) as db:
        names = [row[0] for row in db.execute("SELECT name FROM schema_migrations")]
    assert "Create and upgrade ingestion source tables" not in names  # nosec B101 -- Independent bootstrap.
    if catalog == "independent-migration":
        assert "Independent migration" in names  # nosec B101 -- Preserve existing migration history.


@pytest_asyncio.fixture
async def warm_sqlite_env(tmp_path, monkeypatch):
    path = tmp_path / "auth.sqlite"
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    resolved_source_dir = str(source_dir.resolve())
    jobs_db_path = tmp_path / "jobs.sqlite"
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(jobs_db_path))
    monkeypatch.setenv("INGESTION_SOURCE_ALLOWED_ROOTS", resolved_source_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    settings = Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{path}")
    pool = database.DatabasePool(settings)
    await pool.initialize()
    user = SimpleNamespace(id=19)
    async with pool.transaction() as db:
        source = await service.create_source(
            db,
            user_id=user.id,
            payload={
                "source_type": "local_directory",
                "sink_type": "notes",
                "config": {"path": resolved_source_dir},
            },
        )
    monkeypatch.setattr(app_services(), "db_pool", pool)
    monkeypatch.setattr(database, "get_settings", lambda: settings)
    traced: list[str] = []
    configure = database.configure_sqlite_connection_async

    async def trace(conn, **kwargs):
        await conn.set_trace_callback(lambda sql: traced.append(" ".join(sql.upper().split())))
        await configure(conn, **kwargs)

    monkeypatch.setattr(database, "configure_sqlite_connection_async", trace)
    try:
        yield SimpleNamespace(
            path=path,
            user=user,
            source_id=source["id"],
            jobs=JobManager(db_path=jobs_db_path),
            traced=traced,
        )
    finally:
        await pool.close()


async def test_sqlite_warm_readers_and_worker_sql(warm_sqlite_env):
    env = warm_sqlite_env
    user = env.user
    source_id = env.source_id

    async def read():
        await scheduler._IngestionSourcesScheduler()._scan_once()
        assert (await cleanup.run_ingestion_sources_cleanup_once())["scanned"] == 0  # nosec B101 -- Test assertion.
        for _ in range(2):
            assert (await endpoints.list_ingestion_sources(user))[0]["id"] == source_id  # nosec B101 -- Test assertion.
            assert (await endpoints.get_ingestion_source(source_id, user))["id"] == source_id  # nosec B101 -- Test assertion.
            assert await endpoints.list_ingestion_source_items(source_id, user) == []  # nosec B101 -- Test assertion.
            triggered = await endpoints.trigger_ingestion_source_sync(source_id, user)
            assert isinstance(triggered["job_id"], int) and triggered["job_id"] > 0  # nosec B101 -- Test assertion.

    with sqlite3.connect(env.path) as writer:
        writer.execute("BEGIN IMMEDIATE")
        readers = [asyncio.create_task(read()) for _ in range(3)]
        _, pending = await asyncio.wait(readers, timeout=3)
    # Drain on both paths after releasing the lock, before inspecting the trace.
    await asyncio.gather(*readers)
    assert not pending, "source reads waited for the outstanding SQLite writer"  # nosec B101 -- Test assertion.
    assert "BEGIN IMMEDIATE" not in env.traced  # nosec B101 -- Test assertion.
    for _ in range(2):
        job = env.jobs.acquire_next_job(
            domain=source_jobs.DOMAIN,
            queue=source_jobs.ingestion_sources_queue(),
            lease_seconds=60,
            worker_id="worker",
        )
        assert job is not None  # nosec B101 -- Test assertion.
        await worker._process_sync_job(env.jobs, job["id"], job["lease_id"], "worker", source_id, user.id)
        assert env.jobs.get_job(job["id"])["status"] == "completed"  # nosec B101 -- Test assertion.
    assert any("UPDATE INGESTION_SOURCE_STATE" in sql for sql in env.traced)  # nosec B101 -- Test assertion.
    assert not [  # nosec B101 -- Test assertion.
        sql
        for sql in env.traced
        if sql.startswith(("ALTER ", "CREATE ", "PRAGMA TABLE_INFO", "DROP "))
        or "PRAGMA_TABLE_INFO" in sql
        or "SQLITE_MASTER" in sql
        or "SQLITE_SCHEMA" in sql
    ]
