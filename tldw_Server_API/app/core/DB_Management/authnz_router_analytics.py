"""SQLite time indexes shared by AuthNZ setup and router analytics queries."""

from __future__ import annotations

import sqlite3

# These SQLite keywords resolve to the query clock rather than a persisted
# event time. Including them would make datetime(ts) an invalid index key.
SQLITE_EVENT_TIME_FILTER = "ts COLLATE NOCASE NOT IN ('now', 'subsec', 'subsecond')"


def ensure_router_time_indexes(conn: sqlite3.Connection) -> None:
    """Match the dashboard's UTC expression for both global and key-scoped ranges."""
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_llm_usage_log_router_time "
        f"ON llm_usage_log(datetime(ts)) WHERE {SQLITE_EVENT_TIME_FILTER}"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_llm_usage_log_router_key_time "
        f"ON llm_usage_log(key_id, datetime(ts)) WHERE {SQLITE_EVENT_TIME_FILTER}"
    )
