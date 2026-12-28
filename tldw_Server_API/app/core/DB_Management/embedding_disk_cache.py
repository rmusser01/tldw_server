"""Transactional L2 embedding cache with shared byte counts and indexed LRU eviction."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    execute_sqlite_schema,
    open_versioned_sqlite_connection,
    sqlite_schema_upgrade,
)

_NAME = "embedding disk cache"
_VERSION = 1
_SCHEMA = """
CREATE TABLE totals (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    entries INTEGER NOT NULL CHECK (entries >= 0),
    bytes INTEGER NOT NULL CHECK (bytes >= 0),
    sequence INTEGER NOT NULL
);
INSERT INTO totals VALUES (1, 0, 0, 0);
CREATE TABLE entries (
    key TEXT PRIMARY KEY NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_accessed REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    access_order INTEGER NOT NULL
);
CREATE INDEX entries_lru ON entries(access_order);
CREATE TABLE payloads (
    key TEXT PRIMARY KEY NOT NULL REFERENCES entries(key) ON DELETE CASCADE,
    payload BLOB NOT NULL
);
CREATE TRIGGER on_add AFTER INSERT ON entries BEGIN
    UPDATE totals SET entries = entries + 1, bytes = bytes + NEW.size_bytes;
END;
CREATE TRIGGER on_remove AFTER DELETE ON entries BEGIN
    UPDATE totals SET entries = entries - 1, bytes = bytes - OLD.size_bytes;
END;
"""


class EmbeddingDiskIndex(Mapping[str, dict[str, Any]]):
    """Read metadata on demand. Values and quotas commit in the same transaction.

    Each operation owns its connection, including in executor threads and forked
    workers. Separate payload rows avoid rewriting large values on every hit.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(self._connect()) as db, sqlite_schema_upgrade(db, _NAME, _VERSION) as version:
            if version == 0:
                execute_sqlite_schema(db, _SCHEMA)
        if os.name == "posix":
            with suppress(OSError):
                os.chmod(self.path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        return open_versioned_sqlite_connection(str(self.path), _NAME, _VERSION)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """Reserve the writer before reading any state used to decide a mutation."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _totals(db: sqlite3.Connection) -> tuple[int, int]:
        count, size = db.execute("SELECT entries, bytes FROM totals").fetchone()
        return count, size

    def totals(self) -> tuple[int, int]:
        """Read both counters from one committed snapshot."""
        with closing(self._connect()) as db:
            return self._totals(db)

    def __len__(self) -> int:
        return self.totals()[0]

    def __iter__(self) -> Iterator[str]:
        """Take an explicit key snapshot only for callers requesting enumeration."""
        with closing(self._connect()) as db:
            return iter([row[0] for row in db.execute("SELECT key FROM entries")])

    def __getitem__(self, key: str) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute("SELECT *, expires_at - created_at AS ttl FROM entries WHERE key = ?", (key,)).fetchone()
            if row is None:
                raise KeyError(key)
            return dict(row)

    def put(
        self,
        key: str,
        payload: bytes,
        now: float,
        expires_at: float,
        max_bytes: int,
        max_entries: int | None,
    ) -> int:
        """Return the number evicted. A failed replacement restores all prior entries."""
        size = len(payload)
        if size > max_bytes or (max_entries is not None and max_entries < 1):
            raise ValueError("Entry exceeds cache capacity")
        with self._write() as db:
            db.execute("DELETE FROM entries WHERE key = ?", (key,))
            count, used = self._totals(db)
            evicted = 0
            while used + size > max_bytes or (max_entries is not None and count >= max_entries):
                removed = db.execute(
                    "DELETE FROM entries WHERE key = (SELECT key FROM entries ORDER BY access_order LIMIT 1)"
                )
                if not removed.rowcount:
                    raise sqlite3.DatabaseError("Inconsistent embedding cache occupancy")
                count, used = self._totals(db)
                evicted += 1
            db.execute("UPDATE totals SET sequence = sequence + 1")
            db.execute(
                """INSERT INTO entries (key, size_bytes, created_at, expires_at, last_accessed, access_order)
                   SELECT ?, ?, ?, ?, ?, sequence FROM totals""",
                (key, size, now, expires_at, now),
            )
            db.execute("INSERT INTO payloads VALUES (?, ?)", (key, payload))
            return evicted

    def read(self, key: str, clock: Callable[[], float]) -> tuple[bytes | None, bool, dict[str, Any] | None]:
        """Read and touch one live value, or retire the expired row in place."""
        with closing(self._connect()) as db:
            if db.execute("SELECT 1 FROM entries WHERE key = ?", (key,)).fetchone() is None:
                return None, False, None
        with self._write() as db:
            now = clock()
            row = db.execute("SELECT expires_at FROM entries WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None, False, None
            if now >= row[0]:
                db.execute("DELETE FROM entries WHERE key = ?", (key,))
                return None, True, None
            db.execute("UPDATE totals SET sequence = sequence + 1")
            db.execute(
                """UPDATE entries SET last_accessed = ?, access_count = access_count + 1,
                   access_order = (SELECT sequence FROM totals) WHERE key = ?""",
                (now, key),
            )
            joined = db.execute(
                """SELECT e.key, e.size_bytes, e.created_at, e.expires_at,
                          e.last_accessed, e.access_count, e.access_order, p.payload
                   FROM entries e LEFT JOIN payloads p ON p.key = e.key WHERE e.key = ?""",
                (key,),
            ).fetchone()
            if joined is None or joined["payload"] is None:
                db.execute("DELETE FROM entries WHERE key = ?", (key,))
                return None, False, None
            metadata = dict(joined)
            payload = metadata.pop("payload")
            return payload, False, metadata

    def discard(self, key: str, *, before: float | None = None, access_order: int | None = None) -> None:
        """Optionally condition invalidation on a stale write or a corrupt read."""
        with self._write() as db:
            db.execute(
                """DELETE FROM entries WHERE key = ? AND (? IS NULL OR created_at <= ?)
                   AND (? IS NULL OR access_order = ?)""",
                (key, before, before, access_order, access_order),
            )

    def clear(self) -> None:
        """Discard all rows without resetting the access sequence."""
        with self._write() as db:
            db.execute("DELETE FROM entries")
