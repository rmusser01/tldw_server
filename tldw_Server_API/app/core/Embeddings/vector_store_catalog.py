"""Serialize name claims in the existing per-user vector store registry."""

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Any

from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as meta


class StoreNotFound(Exception):
    """The managed store was deleted before its writer obtained a claim."""


class NameConflict(Exception):
    """Another store owns the name, or the same store is already being changed."""


@contextmanager
def _writer(uid: str) -> Iterator[sqlite3.Connection]:
    """Keep provider calls outside the SQLite writer transaction."""
    with closing(meta._connect(uid)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        yield conn


def needs_discovery(uid: str) -> bool:
    """Upgrade legacy registries without modifying any vector tables."""
    meta.init_meta_db(uid)
    with closing(meta._connect(uid)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS store_claims (id TEXT PRIMARY KEY, name_lower TEXT UNIQUE NOT NULL)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS store_details "
            "(id TEXT PRIMARY KEY REFERENCES vector_stores(id) ON DELETE CASCADE, metadata TEXT NOT NULL)"
        )
        # Legacy registry connections intentionally run with foreign_keys disabled.
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS store_details_cleanup AFTER DELETE ON vector_stores "
            "BEGIN DELETE FROM store_details WHERE id=old.id; END"
        )
        conn.execute("CREATE TABLE IF NOT EXISTS store_migrations (version INTEGER PRIMARY KEY)")
        return conn.execute("SELECT 1 FROM store_migrations WHERE version=1").fetchone() is None


def finish_discovery(uid: str, legacy: list[tuple[str, str, int]]) -> None:
    """Import names once. A competing initializer may already have finished."""
    with _writer(uid) as conn:
        if conn.execute("SELECT 1 FROM store_migrations WHERE version=1").fetchone():
            return
        conn.executemany(
            "INSERT OR IGNORE INTO vector_stores (id,name,name_lower,created_at,updated_at) VALUES (?,?,?,?,?)",
            [(sid, name, name.strip().lower(), ts, ts) for sid, name, ts in legacy],
        )
        conn.execute("INSERT INTO store_migrations VALUES (1)")


def reserve_store(
    uid: str, sid: str, name: str | None, *, creating: bool, require_existing: bool = False,
) -> None:
    """Claim a proposed name, or the current name for a managed deletion."""
    with _writer(uid) as conn:
        current = conn.execute("SELECT name_lower FROM vector_stores WHERE id=?", (sid,)).fetchone()
        if current is None and (require_existing or name is None):
            raise StoreNotFound
        if creating and current is not None:
            raise NameConflict
        key = name.strip().lower() if name is not None else current[0]
        row = conn.execute("SELECT id FROM vector_stores WHERE name_lower=?", (key,)).fetchone()
        if row and row[0] != sid:
            raise NameConflict
        try:
            conn.execute("INSERT INTO store_claims VALUES (?,?)", (sid, key))
        except sqlite3.IntegrityError as exc:
            raise NameConflict from exc


def release_store(uid: str, sid: str, *, deleted: bool = False) -> None:
    """Drop the published row with the claim only after provider deletion succeeds."""
    with _writer(uid) as conn:
        if deleted:
            conn.execute("DELETE FROM vector_stores WHERE id=?", (sid,))
        conn.execute("DELETE FROM store_claims WHERE id=?", (sid,))


def publish_store(uid: str, sid: str, metadata: dict[str, Any]) -> None:
    """Atomically replace the projection and convert a pending claim into a live name."""
    name = metadata["name"]
    key = name.strip().lower()
    with _writer(uid) as conn:
        claim = conn.execute("DELETE FROM store_claims WHERE id=? AND name_lower=?", (sid, key))
        if claim.rowcount != 1:
            raise RuntimeError("Missing vector store claim")
        conn.execute(
            "INSERT INTO vector_stores (id,name,name_lower,created_at,updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET name=excluded.name,name_lower=excluded.name_lower,"
            "updated_at=excluded.updated_at",
            (sid, name, key, metadata["created_at"], int(time.time())),
        )
        conn.execute(
            "INSERT INTO store_details VALUES (?,?) ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata",
            (sid, json.dumps(metadata)),
        )


def _snapshot(name: str, created: int, data: str | None) -> dict[str, Any]:
    """The original registry can rename a store without updating the JSON snapshot."""
    if data is None:
        return {"name": name, "created_at": created}
    return {**json.loads(data), "name": name}


def details(uid: str, sid: str) -> dict[str, Any] | None:
    """Read the owner registration and optional details at one SQLite snapshot."""
    with closing(meta._connect(uid)) as conn, conn:
        conn.execute("BEGIN")
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('vector_stores', 'store_details')"
            )
        }
        if "vector_stores" not in tables:
            return None
        row = conn.execute("SELECT name, created_at FROM vector_stores WHERE id=?", (sid,)).fetchone()
        if row is None:
            return None
        detail = None
        if "store_details" in tables:
            detail = conn.execute("SELECT metadata FROM store_details WHERE id=?", (sid,)).fetchone()
        return _snapshot(row[0], row[1], detail[0] if detail else None)


def list_details(uid: str) -> dict[str, dict[str, Any]]:
    """Fetch all live projections in one read for the list endpoint."""
    with closing(meta._connect(uid)) as conn:
        return {
            sid: _snapshot(name, created, data)
            for sid, name, created, data in conn.execute(
                "SELECT s.id, s.name, s.created_at, d.metadata FROM vector_stores s "
                "LEFT JOIN store_details d ON d.id=s.id ORDER BY s.created_at DESC"
            )
        }
