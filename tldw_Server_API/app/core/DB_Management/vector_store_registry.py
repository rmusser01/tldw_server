"""Bounded SQLite reads on the vector registry connection selected by the metadata owner."""

import sqlite3
from typing import Any


def fetch_store_by_id(connection: sqlite3.Connection, store_id: str) -> dict[str, Any] | None:
    """Return the same metadata fields as a registry listing for one exact store ID."""
    cursor = connection.cursor()
    cursor.row_factory = sqlite3.Row
    row = cursor.execute(
        "SELECT id, name, name_lower, created_at, updated_at FROM vector_stores WHERE id = ?",
        (store_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def count_stores(connection: sqlite3.Connection) -> int:
    """Count registered stores, including collections with no vectors."""
    return int(connection.execute("SELECT COUNT(*) FROM vector_stores").fetchone()[0])
