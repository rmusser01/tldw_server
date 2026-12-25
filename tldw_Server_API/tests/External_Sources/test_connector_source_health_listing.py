"""Owner source lists preserve detail health while bounding connector and Jobs reads."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiosqlite
import asyncpg
import psycopg
import pytest

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.External_Sources import connectors_service as svc
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def seed_jobs():
    manager = JobManager()
    return [
        str(manager.create_job(domain=domain, queue="default", job_type="sync", payload={}, owner_user_id=owner)["id"])
        for owner, domain in [("7", "connectors"), ("9", "connectors"), ("7", "other")]
    ]


def _seed_postgres_jobs(dsn: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("JOBS_DB_URL", dsn)
    monkeypatch.delenv("JOBS_PG_SKIP_SCHEMA_INIT", raising=False)
    job_ids = seed_jobs()
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "1")
    return job_ids


async def check_owner_list(db, queries, job_ids, job_queries):
    job_id, foreign_job_id, other_domain_job_id = job_ids

    async def execute_bound(sql, *args):
        if isinstance(db, aiosqlite.Connection):
            return await db.execute(sql.replace("$", "?"), args)
        return await db.execute(sql, *args)

    owner = SimpleNamespace(user_id=7)
    await svc._ensure_tables(db)
    await db.execute("INSERT INTO external_accounts (id, user_id, provider) VALUES (1, 7, 'drive'), (2, 9, 'drive')")
    await db.execute(
        """INSERT INTO external_sources (id, account_id, provider, remote_id, type)
           VALUES (1, 1, 'drive', 'root', 'folder'), (200, 2, 'drive', 'root', 'folder')"""
    )
    state_sql = """INSERT INTO external_source_sync_state (
                       source_id, sync_mode, needs_full_rescan, last_error, last_sync_failed_at, webhook_status, active_job_id
                   ) VALUES (1, 'hybrid', TRUE, 'cursor expired', '2026-03-06 10:02:00', 'active', $1)"""
    await execute_bound(state_sql, job_id)
    await db.execute(
        """INSERT INTO external_items (source_id, provider, external_id, media_id, sync_status) VALUES
           (1,'drive','active',1,NULL), (1,'drive','degraded',2,'degraded'),
           (1,'drive','deleted',3,'archived_upstream_removed'), (200,'drive','degraded',4,'degraded')"""
    )
    await db.execute(
        """INSERT INTO external_reference_items (source_id, provider, provider_item_key, media_id, dedupe_match_reason)
           VALUES (1,'zotero','duplicate',1,'doi'), (1,'zotero','metadata',NULL,'metadata'),
                  (1,'zotero','only-id',1,NULL), (1,'zotero','neither',NULL,NULL),
                  (200,'zotero','duplicate',1,'doi')"""
    )

    async def listed_reads(size):
        await asyncio.sleep(0)  # Drain any asyncpg setup callbacks before measuring.
        queries.clear()
        job_queries.clear()
        sources = await api.get_sources(db, owner)
        # Native asyncpg schedules its query logger callbacks on the event loop.
        await asyncio.sleep(0)
        assert [row.id for row in sources] == list(range(size, 0, -1))
        # Bound the entire warm path, including the two version metadata reads.
        assert len(queries) == 3
        assert all(q.lstrip().upper().startswith(("SELECT", "WITH")) for q in queries)
        data_reads = [q for q in queries if "external_connector_migrations" not in q]
        job_reads = [q for q in job_queries if q.lstrip().upper().startswith(("SELECT", "WITH"))]
        return sources, (len(data_reads), len(job_reads))

    one, one_reads = await listed_reads(1)
    summary = one[0].sync.model_dump()
    assert summary == {
        "state": "queued",
        "sync_mode": "hybrid",
        "last_sync_succeeded_at": None,
        "last_sync_failed_at": "2026-03-06 10:02:00",
        "last_error": "cursor expired",
        "webhook_status": "active",
        "needs_full_rescan": True,
        "active_job_id": job_id,
        "tracked_item_count": 7,
        "degraded_item_count": 1,
        "duplicate_count": 1,
        "metadata_only_count": 1,
    }
    detail = (await api.get_source_sync_status(1, db, owner)).model_dump()
    assert {field: detail[field] for field in summary} == summary
    await db.execute(
        """WITH RECURSIVE ids(id) AS (SELECT 2 UNION ALL SELECT id+1 FROM ids WHERE id < 100)
           INSERT INTO external_sources (id, account_id, provider, remote_id, type)
           SELECT id, 1, 'drive', 'folder-' || id, 'folder' FROM ids"""
    )
    # Legacy source 100 has no state. The remaining sources have no bindings,
    # and most carry stale job IDs. Neither case should trigger single-row lookups.
    await execute_bound(
        """INSERT INTO external_source_sync_state (source_id, active_job_id)
           SELECT id, CASE id WHEN 2 THEN 'invalid' WHEN 3 THEN '9223372036854775808'
                              WHEN 4 THEN $1 WHEN 5 THEN $2 ELSE CAST(id + 1000 AS TEXT) END
           FROM external_sources WHERE id BETWEEN 2 AND 99""",
        foreign_job_id,
        other_domain_job_id,
    )
    many, many_reads = await listed_reads(100)
    assert many[-1].sync.model_dump() == summary
    assert many[0].sync is None
    for source in many[1:-1]:
        assert source.sync.state == "idle"
    for sid in (4, 5):
        detail = await api.get_source_sync_status(sid, db, owner)
        assert detail.active_job is None
        assert detail.state == "idle"
    empty = many[1].sync
    assert (empty.tracked_item_count, empty.degraded_item_count, empty.duplicate_count, empty.metadata_only_count) == (
        0,
        0,
        0,
        0,
    )
    assert one_reads == many_reads == (1, 1)


async def test_sqlite_owner_list_query_count(tmp_path, monkeypatch):
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    job_ids = seed_jobs()
    job_queries = []
    connect = JobManager._connect

    def traced_connect(self):
        connection = connect(self)
        connection.set_trace_callback(job_queries.append)
        return connection

    monkeypatch.setattr(JobManager, "_connect", traced_connect)
    async with aiosqlite.connect(tmp_path / "connectors.db") as db:
        db.row_factory = aiosqlite.Row
        queries = []
        await db.set_trace_callback(queries.append)
        await check_owner_list(db, queries, job_ids, job_queries)
        # Legacy SQLite callers can leave the native row factory positional.
        db.row_factory = None
        listed = await api.get_sources(db, SimpleNamespace(user_id=7))
        assert listed[-1].sync.tracked_item_count == 7
        assert listed[0].sync is None


@pytest.mark.postgres
async def test_postgres_owner_list_query_count(pg_temp_db, monkeypatch):
    job_ids = _seed_postgres_jobs(pg_temp_db["dsn"], monkeypatch)
    job_queries = []
    execute = psycopg.Cursor.execute

    def traced_execute(self, query, *args, **kwargs):
        job_queries.append(query.as_string(self.connection) if isinstance(query, psycopg.sql.Composable) else query)
        return execute(self, query, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", traced_execute)
    db = await asyncpg.connect(pg_temp_db["dsn"])
    queries = []
    try:
        with db.query_logger(lambda record: queries.append(record.query)):
            await check_owner_list(db, queries, job_ids, job_queries)
    finally:
        await db.close()
