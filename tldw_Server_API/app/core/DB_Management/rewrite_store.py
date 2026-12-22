"""SQLite storage for owner-scoped RAG rewrites and one-time JSONL import."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    open_versioned_sqlite_connection,
    sqlite_schema_upgrade,
)

_NAME = "rewrite cache"
_VERSION = 1
_MAX_REWRITES = 20
_UPSERT = """
    INSERT INTO rewrites (owner, cluster_id, candidates, last_used)
    VALUES (?, ?, ?, ?)
    ON CONFLICT (owner, cluster_id) DO UPDATE SET
        candidates = excluded.candidates, last_used = excluded.last_used
"""


def _ordered(values: list[str]) -> list[str]:
    """Keep insertion order with the same persisted tail limit as the JSONL cache."""
    return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))[-_MAX_REWRITES:]


def _import_history(conn: sqlite3.Connection, path: Path, owner: str, now: float) -> None:
    """Replay complete snapshots in order, leaving the input untouched."""
    if not path.is_file():
        return
    with path.open("rb") as source:
        for line in source:
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                key, values = row.get("cluster_id"), row.get("rewrites")
                if not isinstance(key, str) or not key or not isinstance(values, list):
                    continue
                last = float(row.get("last_used") or row.get("created_at") or now)
                if not math.isfinite(last):
                    continue
                key.encode("utf-8")  # SQLite text keys cannot contain unpaired surrogates.
                candidates = json.dumps(_ordered(values))
            except (TypeError, ValueError, OverflowError):
                continue
            conn.execute(_UPSERT, (owner, key, candidates, last))


class RewriteStore:
    """Store the latest snapshot for each owner and cluster, shared across processes."""

    def __init__(self, path: Path, owner: str, legacy_owner: str | None) -> None:
        self.legacy_path = path
        self.path = path.with_name(path.name + ".sqlite3")
        self.owner = owner
        self.legacy_owner = legacy_owner

    @contextmanager
    def _connect(self, now: float) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_versioned_sqlite_connection(str(self.path), _NAME, _VERSION)) as conn:
            with sqlite_schema_upgrade(conn, _NAME, _VERSION) as current:
                if current == 0:
                    conn.execute(
                        "CREATE TABLE rewrites (owner TEXT NOT NULL, cluster_id TEXT NOT NULL, "
                        "candidates TEXT NOT NULL, last_used REAL NOT NULL, PRIMARY KEY(owner, cluster_id))"
                    )
                    conn.execute("CREATE INDEX rewrite_expiry ON rewrites(owner, last_used)")
                    if self.legacy_owner is not None:
                        _import_history(conn, self.legacy_path, self.legacy_owner, now)
            yield conn

    def _prune(self, conn: sqlite3.Connection, cutoff: float) -> None:
        """Reclaim a bounded page per operation without affecting other owners."""
        expired = conn.execute(
            "SELECT 1 FROM rewrites WHERE owner = ? AND last_used < ? LIMIT 1",
            (self.owner, cutoff),
        ).fetchone()
        if not expired:
            return
        conn.execute(
            "DELETE FROM rewrites WHERE rowid IN ("
            "SELECT rowid FROM rewrites WHERE owner = ? AND last_used < ? ORDER BY last_used LIMIT 128)",
            (self.owner, cutoff),
        )

    def get(self, key: str, now: float, cutoff: float | None) -> tuple[list[str] | None, bool]:
        """Return candidates and distinguish expiry from a cold miss for metrics."""
        with self._connect(now) as conn, conn:
            row = conn.execute(
                "SELECT candidates, last_used FROM rewrites WHERE owner = ? AND cluster_id = ?",
                (self.owner, key),
            ).fetchone()
            if cutoff is not None:
                self._prune(conn, cutoff)
                if row and row["last_used"] < cutoff:
                    return None, True
            return (json.loads(row["candidates"]) if row else None), False

    def put(self, key: str, values: list[str], now: float, cutoff: float | None) -> None:
        """Serialize read/merge/write so simultaneous updates cannot overwrite each other."""
        with self._connect(now) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if cutoff is not None:
                self._prune(conn, cutoff)
            row = conn.execute(
                "SELECT candidates, last_used FROM rewrites WHERE owner = ? AND cluster_id = ?",
                (self.owner, key),
            ).fetchone()
            if row and (cutoff is None or row["last_used"] >= cutoff):
                values = json.loads(row["candidates"]) + values
                now = max(now, row["last_used"])
            conn.execute(_UPSERT, (self.owner, key, json.dumps(_ordered(values)), now))
