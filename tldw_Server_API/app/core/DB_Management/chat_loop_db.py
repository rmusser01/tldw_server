"""Per-user, bounded replay for chat loop workers sharing a database directory."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from typing import Any

from tldw_Server_API.app.core.Chat.chat_loop_schemas import ChatLoopEvent, ChatLoopEventType
from tldw_Server_API.app.core.DB_Management import sqlite_policy
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at REAL NOT NULL,
    last_seq INTEGER NOT NULL
);
CREATE INDEX runs_expiry ON runs(expires_at);
CREATE TABLE events (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    envelope TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
) WITHOUT ROWID;
"""


class ChatLoopStore:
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

    def append(self, run_id: str, event: ChatLoopEventType, data: dict[str, Any]) -> ChatLoopEvent | None:
        """Only run_started may create a run. Missing or expired actions return None."""
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            db.execute("DELETE FROM runs WHERE expires_at <= ?", (now,))
            if event == "run_started":
                db.execute(
                    "INSERT INTO runs (run_id, owner_id, expires_at, last_seq) VALUES (?, ?, ?, 0)",
                    (run_id, self.owner_id, now + self.ttl_seconds),
                )
                db.execute(
                    "DELETE FROM runs WHERE run_id IN "
                    "(SELECT run_id FROM runs WHERE run_id <> ? ORDER BY expires_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                    (run_id, self.max_runs - 1),
                )

            row = db.execute(
                "UPDATE runs SET last_seq = last_seq + 1, expires_at = ? "
                "WHERE run_id = ? AND owner_id = ? RETURNING last_seq",
                (now + self.ttl_seconds, run_id, self.owner_id),
            ).fetchone()
            if row is None:
                return None

            record = ChatLoopEvent(run_id=run_id, seq=row[0], event=event, data=data)
            db.execute(
                "INSERT INTO events (run_id, seq, envelope) VALUES (?, ?, ?)",
                (run_id, record.seq, record.model_dump_json()),
            )
            if record.seq > self.max_events:
                db.execute("DELETE FROM events WHERE run_id = ? AND seq <= ?", (run_id, record.seq - self.max_events))
            return record

    def list_after(self, run_id: str, seq: int) -> list[ChatLoopEvent] | None:
        """Return a bounded ordered page, distinguishing missing runs from empty tails."""
        with self._connection() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT expires_at, last_seq FROM runs WHERE run_id = ? AND owner_id = ?",
                (run_id, self.owner_id),
            ).fetchone()
            if row is None:
                return None
            now = self.clock()
            if row["expires_at"] <= now:
                # Release the read snapshot before acquiring a write lock. A
                # concurrent append may have refreshed the deadline meanwhile.
                db.commit()
                db.execute(
                    "DELETE FROM runs WHERE run_id = ? AND owner_id = ? AND expires_at <= ?",
                    (run_id, self.owner_id, now),
                )
                return None
            if seq >= row["last_seq"]:
                return []
            rows = db.execute(
                "SELECT envelope FROM events WHERE run_id = ? AND seq > ? ORDER BY seq LIMIT ?",
                (run_id, seq, self.page_size),
            )
            return [ChatLoopEvent.model_validate_json(row[0]) for row in rows]
