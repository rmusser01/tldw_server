"""Repair additive SQLite Claims columns before installing their indexes."""

from __future__ import annotations

import sqlite3
from typing import Any

# Older stores may contain only some of these tables or columns.
_EXTENSION_COLUMNS = {
    "Claims": {
        "review_status": "TEXT NOT NULL DEFAULT 'pending'",
        "reviewer_id": "INTEGER",
        "review_group": "TEXT",
        "reviewed_at": "DATETIME",
        "review_notes": "TEXT",
        "review_version": "INTEGER NOT NULL DEFAULT 1",
        "review_reason_code": "TEXT",
        "claim_cluster_id": "INTEGER",
    },
    "claims_monitoring_events": {
        "delivered_at": "DATETIME",
        "delivery_receipts": "TEXT NOT NULL DEFAULT '{}'",
    },
    "claims_notifications": {
        "delivered_at": "DATETIME",
        "delivery_receipts": "TEXT NOT NULL DEFAULT '{}'",
    },
    "claims_analytics_exports": {
        "job_id": "INTEGER",
        "error_code": "TEXT",
        "snapshot_at": "TEXT",
        "snapshot_event_id": "INTEGER",
    },
}


def ensure_sqlite_claims_extensions(db: Any, conn: sqlite3.Connection) -> None:
    """Install missing columns and the complete Claims schema in one transaction."""
    with db.backend.transaction(conn):
        for table, definitions in _EXTENSION_COLUMNS.items():
            columns = {row[0] for row in conn.execute("SELECT name FROM pragma_table_info(?)", (table,))}
            if columns:
                for name, declaration in definitions.items():
                    if name not in columns:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
        db.backend.create_tables(db._CLAIMS_TABLE_SQL, connection=conn)


__all__ = ["ensure_sqlite_claims_extensions"]
