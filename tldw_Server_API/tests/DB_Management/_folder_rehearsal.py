"""Disposable Smart Folder populations and query plans for the two real backends."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import SourceRow, WatchlistsDatabase
from tldw_Server_API.app.core.Jobs.manager import JobManager


def expire_lease(manager: Any, job: dict[str, Any]) -> None:
    """Advance just this disposable attempt to database-time expiry without sleeping."""
    connection = manager._connect()
    try:
        with connection:
            query = "UPDATE jobs SET leased_until=CURRENT_TIMESTAMP WHERE id=? AND lease_id=?"
            if manager.backend == "postgres":
                query = query.replace("?", "%s")
            cursor = connection.cursor()
            try:
                cursor.execute(query, (job["id"], job["lease_id"]))
                assert cursor.rowcount == 1
            finally:
                cursor.close()
    finally:
        connection.close()


@contextmanager
def locked_expired_job(manager: JobManager, job: dict[str, Any]) -> Iterator[None]:
    """Keep one committed expired PostgreSQL row locked on a separate connection."""
    expire_lease(manager, job)
    with manager._connect() as connection, manager._pg_cursor(connection) as cursor:
        cursor.execute("SELECT id FROM jobs WHERE id=%s AND leased_until<=clock_timestamp() FOR UPDATE", (job["id"],))
        assert cursor.fetchone()["id"] == job["id"]
        yield


def _observe_wait(cursor: Any, pending: Future[Any], *, advisory: bool) -> datetime:
    """Require a worker to be blocked by this exact backend before advancing an interleaving."""
    stop = time.monotonic() + 5
    while True:
        cursor.execute(
            """SELECT clock_timestamp() AS observed WHERE EXISTS (
                 SELECT 1 FROM pg_locks WHERE (locktype='advisory')=%s AND NOT granted
                   AND pg_backend_pid()=ANY(pg_blocking_pids(pid)))""",
            (advisory,),
        )
        waiting = cursor.fetchone()
        if waiting:
            return waiting["observed"]
        assert not pending.done() and time.monotonic() < stop, "Worker did not wait for this transaction"
        time.sleep(0.01)


def delay_admission(manager: JobManager, pool: ThreadPoolExecutor, action: Callable[[], Any]) -> tuple[datetime, Any]:
    """Record database time only after observing a real advisory lock wait, then release it."""
    with manager._connect() as connection, manager._pg_cursor(connection) as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(15514,hashtext('smart_folders'))")
        pending = pool.submit(action)
        observed = _observe_wait(cursor, pending, advisory=True)
    return observed, pending.result(timeout=5)


@contextmanager
def blocked_renewal(
    manager: JobManager, pool: ThreadPoolExecutor, job: dict[str, Any], *, expire: bool
) -> Iterator[Future[bool]]:
    """Hold an active attempt's row until its worker is visibly waiting, optionally expiring it before release."""
    with manager._connect() as connection, manager._pg_cursor(connection) as cursor:
        cursor.execute("SELECT id FROM jobs WHERE id=%s AND leased_until>clock_timestamp() FOR UPDATE", (job["id"],))
        assert cursor.fetchone()["id"] == job["id"]
        pending = pool.submit(
            manager.renew_job_lease, job["id"], worker_id=job["worker_id"], lease_id=job["lease_id"], seconds=90
        )
        _observe_wait(cursor, pending, advisory=False)
        yield pending
        if expire:
            cursor.execute("UPDATE jobs SET leased_until=clock_timestamp() WHERE id=%s", (job["id"],))
            assert cursor.rowcount == 1


def populate(db: WatchlistsDatabase, feeds: list[SourceRow], count: int) -> None:
    """Bulk-load ordinary ingested occurrences in pairs at the same URL, using production triggers."""
    stamp = datetime.now(timezone.utc).isoformat()
    with db.transaction() as conn:
        end = db.backend.execute(
            "UPDATE watchlist_reader_owners SET last_seq=last_seq+? WHERE user_id=? AND ready=1 RETURNING last_seq",
            (count, db.user_id),
            connection=conn,
        ).scalar
        for start in range(0, count, 1000):
            rows = []
            for index in range(start, min(count, start + 1000)):
                feed = feeds[index % len(feeds)]
                uid = str(uuid4())
                rows.append(
                    (
                        db.user_id,
                        feed.id,
                        feed.uid,
                        uid,
                        end - count + index + 1,
                        stamp,
                        f"https://example.org/synthetic/{index//2}",
                        f"Physics {index//2}",
                        "legacy:" + uid,
                    )
                )
            db.backend.execute_many(
                """INSERT INTO scraped_items(user_id,source_id,source_uid,uid,arrival_seq,created_at,
                    url,title,delivery_key,content,status,ingestion_outcome,read_origin,reader_dirty)
                   VALUES (?,?,?,?,?,?,?,?,?,'body sentinel','ingested','ingested','initial',0)""",
                rows,
                connection=conn,
            )


def lose_checkpoint(db: WatchlistsDatabase, uid: UUID) -> None:
    """Simulate a lost operation cursor without disturbing the scan or its staged evidence."""
    db.backend.execute(
        "UPDATE smart_folder_operations SET cursor=NULL WHERE user_id=? AND scan_uid=?",
        (db.user_id, str(uid)),
    )


def operation_ids(db: WatchlistsDatabase) -> list[UUID]:
    """Return actual decisions, allowing a duplicate write under the same operation ID to surface."""
    return [
        UUID(row["operation_id"])
        for row in db.backend.execute(
            "SELECT operation_id FROM reader_decisions WHERE user_id=? ORDER BY seq", (db.user_id,)
        ).rows
    ]


def reader_boundary(db: WatchlistsDatabase) -> int:
    """Observe the owner serialization boundary without advancing it."""
    return db.backend.execute("SELECT last_seq FROM watchlist_reader_owners WHERE user_id=?", (db.user_id,)).scalar


def indexed_copies(db: WatchlistsDatabase, uid: UUID) -> list[tuple[Any, ...]]:
    """Compare each stored exact head and all its live copies independently of publication IDs."""
    from tldw_Server_API.app.core.DB_Management.smart_folders import _VISIBLE

    copies = """SELECT h.group_uid,h.head_uid,h.copies,h.unread,g.entry_uid,g.source_uid,
                       g.unread AS copy_unread,g.read_version,g.input_version
                FROM grouped g LEFT JOIN smart_folder_heads h ON g.user_id=h.user_id
                  AND g.bucket=h.bucket AND g.group_uid=h.group_uid AND g.revision=h.revision
                ORDER BY h.group_uid,g.entry_uid"""
    rows = db.backend.execute(_VISIBLE + copies, (db.user_id, str(uid))).rows
    return [tuple(row.values()) for row in rows]


def plans(db: WatchlistsDatabase, statements: list[tuple[str, Any]]) -> str:
    """Explain only synthetic reads against this owner's isolated content database."""
    prefix = "EXPLAIN " if db.backend.backend_type == BackendType.POSTGRESQL else "EXPLAIN QUERY PLAN "
    return "\n".join(
        str(next(reversed(row.values())))
        for query, params in statements
        for row in db.backend.execute(prefix + query, params).rows
    )


def legacy_schema(backend: Any, monkeypatch: Any) -> tuple[int, int]:
    """Build the pre-reader schema with mandatory polling provenance and real source/run records."""
    from tldw_Server_API.app.core.DB_Management import Watchlists_DB
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import ensure_reader_schema

    if backend.backend_type == BackendType.POSTGRESQL:
        backend.execute("""CREATE TABLE scraped_items (
            id BIGSERIAL PRIMARY KEY,run_id BIGINT NOT NULL,job_id BIGINT NOT NULL, source_id BIGINT NOT NULL,
            media_id BIGINT, media_uuid TEXT,url TEXT,title TEXT,summary TEXT,content TEXT,published_at TEXT,
            tags_json TEXT,status TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0,
            queued_for_briefing INTEGER NOT NULL DEFAULT 0,created_at TEXT NOT NULL)""")
    else:
        backend.execute("""CREATE TABLE scraped_items (
            id INTEGER PRIMARY KEY,run_id INTEGER NOT NULL,job_id INTEGER NOT NULL, source_id INTEGER NOT NULL,
            media_id INTEGER, media_uuid TEXT,url TEXT,title TEXT,summary TEXT,content TEXT,published_at TEXT,
            tags_json TEXT,status TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0,
            queued_for_briefing INTEGER NOT NULL DEFAULT 0,created_at TEXT NOT NULL)""")

    class LegacyStop(Exception):
        """End legacy bootstrap immediately before installing reader infrastructure."""

    def stop(*args: Any) -> None:
        raise LegacyStop

    with monkeypatch.context() as patch:
        patch.setattr(Watchlists_DB, "ensure_reader_schema", stop)
        try:
            WatchlistsDatabase("124", backend=backend)
        except LegacyStop:
            pass
        else:
            raise AssertionError("legacy schema did not reach the upgrade boundary")
    with backend.transaction() as conn:

        def run(query: str, args: tuple[Any, ...] = ()) -> Any:
            return backend.execute(query, args, connection=conn)

        for owner in ("124", "125"):
            source = run(
                """INSERT INTO sources(user_id,name,url,source_type,created_at,updated_at)
                VALUES (?,'legacy','https://example.org/legacy','rss','2019-01-01','2019-01-01') RETURNING id""",
                (owner,),
            ).scalar
            job = run(
                """INSERT INTO scrape_jobs(user_id,name,created_at,updated_at)
                VALUES (?,'legacy','2019-01-02','2019-01-02') RETURNING id""",
                (owner,),
            ).scalar
            run_id = run(
                """INSERT INTO scrape_runs(job_id,status,started_at)
                VALUES (?,'finished','2019-01-03') RETURNING id""",
                (job,),
            ).scalar
            run("INSERT INTO scrape_run_items(run_id,media_id,source_id) VALUES(?,71,?)", (run_id, source))
            ids = []
            for reviewed in (0, 1):
                ids.append(
                    run(
                        """INSERT INTO scraped_items(run_id,job_id,source_id,media_id,status,reviewed,queued_for_briefing,created_at)
                    VALUES(?,?,?,71,'ingested',?,1,'2019-01-04') RETURNING id""",
                        (run_id, job, source, reviewed),
                    ).scalar
                )
            run(
                """INSERT INTO watchlist_content_alerts(user_id,watchlist_id,rule_id,item_id,run_id,job_id,source_id,
                severity,status,dedupe_key,created_at,dismissed_at)
                VALUES(?,1,1,?,?,?,?,'low','dismissed',?,'2019-01-04','2019-01-05')""",
                (owner, ids[0], run_id, job, source, "legacy-" + owner),
            )
            if owner == "124":
                local_ids = tuple(ids)
        original = run("SELECT * FROM scraped_items ORDER BY id").rows
        # Pin a real database savepoint to exercise the DDL rollback path,
        # including mandatory provenance, legacy rows and unique IDs.
        run("SAVEPOINT before_upgrade")
        transaction = backend.transaction
        with monkeypatch.context() as patch:
            patch.setattr(backend, "transaction", lambda: transaction(connection=conn))
            ensure_reader_schema(backend)
        assert run("SELECT COUNT(uid) FROM scraped_items").scalar == 4
        run("ROLLBACK TO SAVEPOINT before_upgrade")
        assert run("SELECT * FROM scraped_items ORDER BY id").rows == original
        assert run("SELECT COUNT(*) FROM watchlist_content_alerts WHERE status='dismissed'").scalar == 2
        run("RELEASE SAVEPOINT before_upgrade")
    return local_ids


def migration_audit(db: WatchlistsDatabase) -> dict[str, Any]:
    """Compare retained identifiers, personal choices and unrelated state on every restart."""
    statements = {
        "sources": "SELECT uid FROM sources WHERE user_id=? ORDER BY uid",
        "entries": """SELECT id,uid,source_uid,is_read,read_version,reviewed,queued_for_briefing,ingestion_outcome
                     FROM scraped_items WHERE user_id=? ORDER BY id""",
        "links": "SELECT entry_uid,article_uid FROM reader_delivery_links WHERE user_id=? ORDER BY entry_uid",
        "alerts": "SELECT status,dismissed_at FROM watchlist_content_alerts WHERE user_id=?",
        "exceptions": "SELECT target_uid,kind FROM smart_folder_exceptions WHERE user_id=?",
        "decisions": """SELECT j.name,d.decision FROM reader_delivery_decisions d JOIN scrape_jobs j
                    ON j.uid=d.monitor_uid AND j.user_id=d.user_id WHERE d.user_id=? ORDER BY j.name""",
        "migration": "SELECT unresolved,complete FROM reader_delivery_migration WHERE user_id=?",
        "filing": "SELECT uid FROM filing_batches WHERE user_id=?",
        "vectors": "SELECT entry_uid FROM smart_folder_vectors WHERE user_id=?",
    }
    return {name: db.backend.execute(query, (db.user_id,)).rows for name, query in statements.items()}


def restore_decisions(db: WatchlistsDatabase) -> None:
    """Logically restore the affected owner tables after a deliberate, committed loss on a disposable fixture."""
    with db.transaction() as conn:
        for statement in (
            "CREATE TABLE restore_links AS SELECT * FROM reader_delivery_links WHERE user_id=?",
            "CREATE TABLE restore_exceptions AS SELECT * FROM smart_folder_exceptions WHERE user_id=?",
            "CREATE TABLE restore_flags AS SELECT id,is_read,read_version FROM scraped_items WHERE user_id=?",
            "DELETE FROM reader_delivery_links WHERE user_id=?",
            "DELETE FROM smart_folder_exceptions WHERE user_id=?",
            "UPDATE scraped_items SET is_read=NOT is_read,read_version=read_version+1 WHERE user_id=?",
        ):
            db.backend.execute(statement, (db.user_id,), connection=conn)
    damaged = migration_audit(db)
    assert not damaged["links"] and not damaged["exceptions"]
    with db.transaction() as conn:
        for statement in (
            "INSERT INTO reader_delivery_links SELECT * FROM restore_links WHERE user_id=?",
            "INSERT INTO smart_folder_exceptions SELECT * FROM restore_exceptions WHERE user_id=?",
            """UPDATE scraped_items SET (is_read,read_version)=(SELECT f.is_read,f.read_version FROM restore_flags f
                  WHERE f.id=scraped_items.id) WHERE user_id=?""",
        ):
            db.backend.execute(statement, (db.user_id,), connection=conn)
