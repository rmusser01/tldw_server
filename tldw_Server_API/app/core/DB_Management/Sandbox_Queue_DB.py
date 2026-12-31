"""Sandbox run queue database abstraction.

Provides the SQL layer for the durable run queue used by the Sandbox
orchestrator.  Keeps raw SQL out of ``Sandbox/store.py`` and follows
the project convention of placing all DB operations under
``/app/core/DB_Management/``.

Two concrete implementations:

* :class:`SQLiteRunQueueDB` -- for the SQLite sandbox store.
* :class:`PostgresRunQueueDB` -- for the PostgreSQL sandbox store.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any


def _queue_entry(row: Any) -> dict[str, Any]:
    """Decode before acknowledging, including psycopg dict_row and sqlite3.Row."""
    if isinstance(row, (sqlite3.Row, dict)):
        run_id, user_id, priority, timestamp = (row[k] for k in ("run_id", "user_id", "priority", "enqueued_at"))
    else:
        run_id, user_id, priority, timestamp = row[:4]
    return {"run_id": run_id, "user_id": user_id, "priority": int(priority), "enqueued_at": str(timestamp)}

# ---------------------------------------------------------------------------
# SQLite implementation
# ---------------------------------------------------------------------------


class SQLiteRunQueueDB:
    """SQLite-backed run queue operations.

    Accepts either a ``sqlite3.Connection`` factory (callable returning a
    context-managed connection) or a raw connection.
    """

    _INIT_SQL = """\
    CREATE TABLE IF NOT EXISTS run_queue (
        run_id   TEXT PRIMARY KEY,
        user_id  TEXT NOT NULL,
        priority INTEGER DEFAULT 0,
        enqueued_at TEXT NOT NULL DEFAULT (datetime('now'))
    );
    """

    def __init__(self, conn_factory: Any, lock: threading.Lock | None = None) -> None:
        self._conn = conn_factory
        self._lock = lock or threading.RLock()

    def ensure_table(self, con: Any) -> None:
        """Create the ``run_queue`` table if it does not exist."""
        con.executescript(self._INIT_SQL)

    def enqueue_in_transaction(self, con: sqlite3.Connection, run_id: str, user_id: str, priority: int = 0) -> None:
        """Persist the queue timestamp in the same transaction as the run, refusing owner mismatches."""
        cur = con.execute(
            "INSERT INTO run_queue(run_id, user_id, priority, enqueued_at) "
            "SELECT ?, ?, ?, ? WHERE NOT EXISTS "
            "(SELECT 1 FROM sandbox_runs WHERE id=? AND user_id IS NOT ?) "
            "ON CONFLICT(run_id) DO UPDATE SET priority=excluded.priority, enqueued_at=excluded.enqueued_at "
            "WHERE run_queue.user_id=excluded.user_id",
            (
                str(run_id),
                str(user_id),
                int(priority),
                datetime.now(timezone.utc).isoformat(sep=" "),
                str(run_id),
                str(user_id),
            ),
        )
        if cur.rowcount == 0:
            raise PermissionError("Sandbox queue owner mismatch")

    def enqueue(self, run_id: str, user_id: str, priority: int = 0) -> None:
        """Update priority only when both persisted owners agree."""
        with self._lock, self._conn() as con:
            self.enqueue_in_transaction(con, run_id, user_id, priority)

    def dequeue(self, worker_id: str) -> dict[str, Any] | None:
        """Lease a queued run, or pop a legacy metadata-only entry after decoding."""
        if not worker_id.strip():
            return None
        with self._lock, self._conn() as con:
            # Reserve the write lock before selecting across independent store instances.
            con.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc)
            row = con.execute(
                """
                SELECT q.run_id, q.user_id, q.priority, q.enqueued_at, r.id AS status_id
                FROM run_queue q LEFT JOIN sandbox_runs r ON r.id = q.run_id
                WHERE r.id IS NULL OR (r.phase='queued' AND
                    (r.claim_owner IS NULL OR r.claim_expires_at IS NULL OR julianday(r.claim_expires_at) <= julianday(?)))
                ORDER BY q.priority DESC, q.enqueued_at, q.rowid LIMIT 1
                """,
                (now.isoformat(),),
            ).fetchone()
            if row is None:
                return None
            entry = _queue_entry(row)
            if row[4] is None:
                con.execute("DELETE FROM run_queue WHERE run_id=?", (entry["run_id"],))
            else:
                con.execute(
                    "UPDATE sandbox_runs SET claim_owner=?, claim_expires_at=? WHERE id=?",
                    (worker_id.strip(), (now + timedelta(seconds=30)).isoformat(), entry["run_id"]),
                )
            return entry

    def expire(self, cutoff: datetime, now: datetime) -> list[tuple[str, str | None]]:
        """Atomically fail expired, unclaimed queued work and release its queue slot."""
        with self._lock, self._conn() as con:
            rows = con.execute(
                """
                UPDATE sandbox_runs SET phase='failed', message='queue_ttl_expired',
                    finished_at=?, claim_owner=NULL, claim_expires_at=NULL
                WHERE phase='queued' AND (claim_owner IS NULL OR claim_expires_at IS NULL OR julianday(claim_expires_at) <= julianday(?))
                    AND id IN (SELECT run_id FROM run_queue WHERE julianday(enqueued_at) < julianday(?))
                RETURNING id, runtime
                """,
                (now.replace(tzinfo=None).isoformat(), now.isoformat(), cutoff.isoformat()),
            ).fetchall()
            con.execute(
                """
                DELETE FROM run_queue WHERE julianday(enqueued_at) < julianday(?)
                AND NOT EXISTS (SELECT 1 FROM sandbox_runs WHERE id=run_queue.run_id AND phase='queued')
                """,
                (cutoff.isoformat(),),
            )
            return [(row[0], row[1]) for row in rows]

    def remove(self, run_id: str) -> bool:
        """Remove a specific run from the queue. Returns ``True`` if found."""
        with self._lock, self._conn() as con:
            cur = con.execute(
                "DELETE FROM run_queue WHERE run_id = ?",
                (str(run_id),),
            )
            return bool(cur.rowcount and cur.rowcount > 0)


# ---------------------------------------------------------------------------
# PostgreSQL implementation
# ---------------------------------------------------------------------------


class PostgresRunQueueDB:
    """PostgreSQL-backed run queue operations.

    Accepts a connection factory (callable returning a context-managed
    connection) and an optional lock.
    """

    _INIT_SQL = """\
    CREATE TABLE IF NOT EXISTS run_queue (
        run_id      TEXT PRIMARY KEY,
        user_id     TEXT NOT NULL,
        priority    INTEGER DEFAULT 0,
        enqueue_order BIGSERIAL,
        enqueued_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
    );
    """

    def __init__(self, conn_factory: Any, lock: threading.Lock | None = None) -> None:
        self._conn = conn_factory
        self._lock = lock or threading.RLock()

    def ensure_table(self, con: Any, cur: Any) -> None:
        """Create the ``run_queue`` table if it does not exist."""
        cur.execute(self._INIT_SQL)

    def enqueue_in_transaction(self, cur: Any, run_id: str, user_id: str, priority: int = 0) -> None:
        """Persist the queue timestamp in the same transaction as the run, refusing owner mismatches."""
        cur.execute(
            "INSERT INTO run_queue(run_id, user_id, priority, enqueued_at) "
            "SELECT %s, %s, %s, clock_timestamp() WHERE NOT EXISTS "
            "(SELECT 1 FROM sandbox_runs WHERE id=%s AND user_id IS DISTINCT FROM %s) "
            "ON CONFLICT (run_id) DO UPDATE SET priority=EXCLUDED.priority, "
            "enqueued_at=EXCLUDED.enqueued_at, enqueue_order=EXCLUDED.enqueue_order "
            "WHERE run_queue.user_id=EXCLUDED.user_id",
            (str(run_id), str(user_id), int(priority), str(run_id), str(user_id)),
        )
        if cur.rowcount == 0:
            raise PermissionError("Sandbox queue owner mismatch")

    def enqueue(self, run_id: str, user_id: str, priority: int = 0) -> None:
        """Insert or update a run in the queue."""
        with self._lock, self._conn() as con, con.cursor() as cur:
            self.enqueue_in_transaction(cur, run_id, user_id, priority)

    def dequeue(self, worker_id: str) -> dict[str, Any] | None:
        """Lease a queued run, or pop a legacy metadata-only entry after decoding."""
        if not worker_id.strip():
            return None
        with self._lock, self._conn() as con, con.transaction(), con.cursor() as cur:
            now = datetime.now(timezone.utc)
            cur.execute(
                """
                SELECT q.run_id, q.user_id, q.priority, q.enqueued_at, r.id AS status_id
                FROM run_queue q LEFT JOIN sandbox_runs r ON r.id = q.run_id
                WHERE r.id IS NULL OR (r.phase='queued' AND
                    (r.claim_owner IS NULL OR r.claim_expires_at IS NULL OR r.claim_expires_at::timestamptz <= %s))
                ORDER BY q.priority DESC, q.enqueued_at, q.enqueue_order LIMIT 1 FOR UPDATE OF q SKIP LOCKED
                """,
                (now,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            entry = _queue_entry(row)
            status_id = row["status_id"] if isinstance(row, dict) else row[4]
            if status_id is None:
                cur.execute("DELETE FROM run_queue WHERE run_id=%s", (entry["run_id"],))
            else:
                # The request path can independently claim or admit this run by id.
                cur.execute(
                    """
                    UPDATE sandbox_runs SET claim_owner=%s, claim_expires_at=%s
                    WHERE id=%s AND phase='queued' AND
                        (claim_owner IS NULL OR claim_expires_at IS NULL OR claim_expires_at::timestamptz <= %s)
                    """,
                    (worker_id.strip(), (now + timedelta(seconds=30)).isoformat(), status_id, now),
                )
                if cur.rowcount != 1:
                    return None
            return entry

    def expire(self, cutoff: datetime, now: datetime) -> list[tuple[str, str | None]]:
        """Lock queue entries before status rows, in the same order as dequeue."""
        with self._lock, self._conn() as con, con.transaction(), con.cursor() as cur:
            cur.execute(
                """
                WITH candidates AS (
                    SELECT run_id FROM run_queue WHERE enqueued_at < %s FOR UPDATE SKIP LOCKED
                )
                UPDATE sandbox_runs SET phase='failed', message='queue_ttl_expired',
                    finished_at=%s, claim_owner=NULL, claim_expires_at=NULL
                WHERE phase='queued' AND
                    (claim_owner IS NULL OR claim_expires_at IS NULL OR claim_expires_at::timestamptz <= %s)
                    AND id IN (SELECT run_id FROM candidates)
                RETURNING id, runtime
                """,
                (cutoff, now.replace(tzinfo=None).isoformat(), now),
            )
            rows = cur.fetchall()
            cur.execute(
                """
                DELETE FROM run_queue
                WHERE run_id IN (
                    SELECT run_id FROM run_queue
                    WHERE enqueued_at < %s
                    AND NOT EXISTS (SELECT 1 FROM sandbox_runs WHERE id=run_queue.run_id AND phase='queued')
                    FOR UPDATE SKIP LOCKED
                )
                """,
                (cutoff,),
            )
            return [(row["id"], row["runtime"]) if isinstance(row, dict) else (row[0], row[1]) for row in rows]

    def remove(self, run_id: str) -> bool:
        """Remove a specific run from the queue. Returns ``True`` if found."""
        with self._lock, self._conn() as con, con.cursor() as cur:
            cur.execute(
                "DELETE FROM run_queue WHERE run_id = %s",
                (str(run_id),),
            )
            return bool(cur.rowcount and cur.rowcount > 0)
