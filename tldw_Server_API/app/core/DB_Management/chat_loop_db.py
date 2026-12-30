"""Per-user, bounded SQLite persistence for chat loop workers sharing a database directory."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager

from loguru import logger

from tldw_Server_API.app.core.DB_Management import sqlite_policy
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE chat_loop_runs (
    run_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at REAL NOT NULL,
    last_seq INTEGER NOT NULL
);
CREATE INDEX chat_loop_runs_expiry ON chat_loop_runs(expires_at);
CREATE TABLE chat_loop_events (
    run_id TEXT NOT NULL REFERENCES chat_loop_runs(run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    envelope TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
) WITHOUT ROWID;
"""

_SQLITE_CONTENTION_CODES = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class ChatLoopSQLiteStore:
    """Serialize writes per user and replay a single page from a consistent snapshot."""

    def __init__(
        self,
        owner_id: str,
        *,
        clock: Callable[[], float] = time.time,
        ttl_seconds: int = 86400,
        max_runs: int = 256,
        max_events: int = 4096,
        page_size: int = 200,
    ) -> None:
        if min(ttl_seconds, max_runs, max_events, page_size) < 1:
            raise ValueError("Chat loop retention and page limits must be positive")
        self.path = DatabasePaths.get_user_base_directory(owner_id) / "chat_loop.db"
        self.owner_id = owner_id
        self.clock = clock
        self.ttl_seconds = ttl_seconds
        self.max_runs = max_runs
        self.max_events = max_events
        self.page_size = page_size

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(
            sqlite_policy.open_versioned_sqlite_connection(str(self.path), "chat loop", _SCHEMA_VERSION)
        ) as db:
            with sqlite_policy.sqlite_schema_upgrade(db, "chat loop", _SCHEMA_VERSION) as version:
                if version == 0:
                    sqlite_policy.execute_sqlite_schema(db, _SCHEMA)
            with db:
                yield db

    def append_envelope(
        self,
        run_id: str,
        *,
        create_run: bool,
        build_envelope: Callable[[int], str],
    ) -> tuple[int, str] | None:
        """Only create_run=True may create a run. Missing or expired actions return None."""
        if not create_run and not self.path.exists():
            return None
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            db.execute(
                "DELETE FROM chat_loop_runs WHERE owner_id = ? AND expires_at <= ?",
                (self.owner_id, now),
            )
            if create_run:
                db.execute(
                    "INSERT INTO chat_loop_runs (run_id, owner_id, expires_at, last_seq) VALUES (?, ?, ?, 0)",
                    (run_id, self.owner_id, now + self.ttl_seconds),
                )
                db.execute(
                    "DELETE FROM chat_loop_runs WHERE owner_id = ? AND run_id IN "
                    "(SELECT run_id FROM chat_loop_runs WHERE owner_id = ? AND run_id <> ? "
                    "ORDER BY expires_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                    (self.owner_id, self.owner_id, run_id, self.max_runs - 1),
                )

            row = db.execute(
                "UPDATE chat_loop_runs SET last_seq = last_seq + 1, expires_at = ? "
                "WHERE run_id = ? AND owner_id = ? RETURNING last_seq",
                (now + self.ttl_seconds, run_id, self.owner_id),
            ).fetchone()
            if row is None:
                return None

            seq = int(row[0])
            envelope = build_envelope(seq)
            db.execute(
                "INSERT INTO chat_loop_events (run_id, seq, envelope) VALUES (?, ?, ?)",
                (run_id, seq, envelope),
            )
            if seq > self.max_events:
                db.execute(
                    "DELETE FROM chat_loop_events WHERE run_id = ? AND seq <= ?",
                    (run_id, seq - self.max_events),
                )
            return seq, envelope

    def list_envelopes_after(self, run_id: str, seq: int) -> list[str] | None:
        """Return a bounded ordered page of raw JSON envelopes, or None if missing/expired."""
        if not self.path.exists():
            return None
        cursor_seq = max(0, seq)
        with self._connection() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT expires_at, last_seq FROM chat_loop_runs WHERE run_id = ? AND owner_id = ?",
                (run_id, self.owner_id),
            ).fetchone()
            if row is None:
                return None
            now = self.clock()
            if row["expires_at"] <= now:
                # Release the read snapshot before acquiring a write lock. A
                # concurrent append may have refreshed the deadline meanwhile.
                db.commit()
                try:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        "DELETE FROM chat_loop_runs WHERE run_id = ? AND owner_id = ? AND expires_at <= ?",
                        (run_id, self.owner_id, now),
                    )
                    db.commit()
                except sqlite3.OperationalError as exc:
                    if (getattr(exc, "sqlite_errorcode", 0) & 0xFF) in _SQLITE_CONTENTION_CODES:
                        logger.debug("Skipping opportunistic chat loop expiry cleanup under lock contention")
                    else:
                        raise
                return None
            if cursor_seq >= row["last_seq"]:
                return []
            rows = db.execute(
                "SELECT envelope FROM chat_loop_events WHERE run_id = ? AND seq > ? ORDER BY seq LIMIT ?",
                (run_id, cursor_seq, self.page_size),
            )
            return [str(item[0]) for item in rows]
