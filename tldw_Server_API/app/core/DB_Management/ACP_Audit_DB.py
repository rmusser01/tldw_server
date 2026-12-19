"""SQLite-backed ACP audit event persistence.

Provides durable audit logging for ACP sessions with configurable retention.
Uses a simple single-table schema optimized for append-heavy workloads.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import Counter, deque
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from loguru import logger
from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    configure_sqlite_connection,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acp_audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    payload_json TEXT DEFAULT '{}',
    created_at REAL NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_acp_audit_session ON acp_audit_events(session_id);
CREATE INDEX IF NOT EXISTS idx_acp_audit_user ON acp_audit_events(user_id);
CREATE INDEX IF NOT EXISTS idx_acp_audit_ts ON acp_audit_events(created_at);
"""


def _normalize_retention_days(value: Any, *, default: int = 30) -> int:
    """Return a non-negative retention window in days."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return max(0, int(default))


def _event_timestamp_seconds(event: dict[str, Any]) -> float | None:
    """Best-effort conversion of an audit event timestamp to epoch seconds."""
    value = event.get("timestamp")
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _metadata_key(payload: Any) -> str:
    """Use the same order-independent identity as the detailed ACP history."""
    try:
        return json.dumps(payload or {}, sort_keys=True, default=str)
    except TypeError:
        return str(payload)


def _stored_metadata_key(raw: str | None) -> str:
    """Decode only persisted rows that share a timestamp and action."""
    try:
        return _metadata_key(json.loads(raw) if raw else {})
    except (json.JSONDecodeError, TypeError):
        return _metadata_key({})


class ACPAuditDB:
    """SQLite-backed audit event store with in-memory hot cache."""

    def __init__(
        self,
        db_path: str | None = None,
        hot_cache_size: int = 5000,
        retention_days: int = 30,
    ) -> None:
        if db_path is None:
            db_path = os.getenv("ACP_AUDIT_DB_PATH") or os.path.join(
                os.path.dirname(__file__),
                "..", "..", "..", "Databases", "acp_audit.db",
            )
        self._db_path = os.path.abspath(db_path)
        self._retention_days = _normalize_retention_days(retention_days)
        self._hot_cache: deque[dict[str, Any]] = deque(maxlen=hot_cache_size)
        self._write_buffer: list[tuple[str, str, str, int, str]] = []
        self._buffer_lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._closed = False
        self._conn_local = threading.local()
        self._initialized = False
        self._init_lock = threading.Lock()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a thread-local SQLite connection."""
        conn = getattr(self._conn_local, "conn", None)
        if conn is None:
            os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
            conn = sqlite3.connect(self._db_path, timeout=10)
            configure_sqlite_connection(conn)
            conn.create_function("acp_metadata_key", 1, _stored_metadata_key, deterministic=True)
            self._conn_local.conn = conn
        return conn

    def _ensure_schema(self) -> None:
        """Create tables if needed (idempotent)."""
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            conn = self._get_conn()
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
            self._initialized = True

    def record_event(
        self,
        *,
        action: str,
        user_id: int,
        session_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an audit event. Adds to hot cache and write buffer."""
        user_id = int(user_id)
        if not -(2**63) <= user_id < 2**63:
            raise ValueError("ACP audit user ID is outside SQLite's INTEGER range")
        # SQLite binds TEXT as UTF-8. Reject invalid fields before queuing the row.
        action = str(action)
        session_id = str(session_id)
        action.encode("utf-8")
        session_id.encode("utf-8")
        timestamp = datetime.now(timezone.utc).isoformat()
        payload = dict(metadata or {})
        event: dict[str, Any] = {
            "timestamp": timestamp,
            "action": action,
            "user_id": user_id,
            "session_id": session_id,
            "metadata": payload,
        }
        row = (
            timestamp,
            action,
            session_id,
            user_id,
            json.dumps(payload),
        )
        with self._buffer_lock:
            if self._closed:
                raise RuntimeError("ACP audit writer is closed")
            self._hot_cache.append(deepcopy(event))
            self._write_buffer.append(row)
        return event

    def flush_if_needed(self, threshold: int = 10) -> int:
        """Flush if buffer has reached threshold. Returns count written or 0."""
        with self._buffer_lock:
            if len(self._write_buffer) < threshold:
                return 0
        return self.flush()

    def flush(self) -> int:
        """Flush buffered events to SQLite. Returns count written."""
        try:
            return self._flush_pending()
        except (OSError, sqlite3.Error) as exc:
            logger.error("ACP audit flush failed ({}), pending events retained", type(exc).__name__)
            return 0

    def _flush_pending(self) -> int:
        """Commit one ordered prefix while producers can continue accepting events."""
        with self._flush_lock:
            with self._buffer_lock:
                if not self._write_buffer:
                    return 0
                batch = self._write_buffer.copy()
            self._ensure_schema()
            with self._get_conn() as conn:
                conn.executemany(
                    "INSERT INTO acp_audit_events (timestamp, event_type, session_id, user_id, payload_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    batch,
                )
            with self._buffer_lock:
                del self._write_buffer[:len(batch)]
            return len(batch)

    def count_session_events(
        self,
        session_ids: set[str],
        user_id: int,
        memory_events: list[dict[str, Any]],
    ) -> dict[str, int]:
        """Count retained identities without loading a detail page for each session."""
        if not session_ids:
            return {}
        self.flush()
        cutoff = time.time() - self._retention_days * 86400
        with self._buffer_lock:
            cached = list(self._hot_cache)
            pending = self._write_buffer.copy()
        # A failed flush may leave more events than either bounded cache holds.
        hot = {
            (sid, stamp, action, _stored_metadata_key(raw))
            for stamp, action, sid, owner, raw in pending
            if owner == user_id and sid in session_ids and datetime.fromisoformat(stamp).timestamp() >= cutoff
        }
        for event in [*cached, *memory_events]:
            sid = str(event.get("session_id") or "")
            if sid not in session_ids or event.get("user_id") != user_id:
                continue
            timestamp = _event_timestamp_seconds(event)
            if timestamp is not None and timestamp < cutoff:
                continue
            hot.add(
                (
                    sid,
                    str(event.get("timestamp") or ""),
                    str(event.get("action") or ""),
                    _metadata_key(event.get("metadata")),
                )
            )

        try:
            return self._count_retained(session_ids, user_id, cutoff, hot)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("ACP audit read failed ({}), counting cached events only", type(exc).__name__)
            return dict(Counter(key[0] for key in hot))

    def _count_retained(
        self,
        session_ids: set[str],
        user_id: int,
        cutoff: float,
        hot: set[tuple[str, str, str, str]],
    ) -> dict[str, int]:
        """Reconcile the memory snapshot with durable event identities."""
        self._ensure_schema()
        # Keep payloads out of the window. Only timestamp/action collisions
        # (including a durable event still cached) require a metadata comparison.
        rows = self._get_conn().execute(
            """
            WITH candidates(sid, stamp, action, stored_id, hot_key) AS (
                SELECT session_id, timestamp, event_type, id, NULL
                  FROM acp_audit_events
                 WHERE user_id = ? AND created_at >= ?
                   AND session_id IN (SELECT value FROM json_each(?))
                UNION ALL
                SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'),
                       json_extract(value, '$[2]'), NULL, json_extract(value, '$[3]')
                  FROM json_each(?)
            ), tagged AS (
                SELECT *, count(*) OVER (PARTITION BY sid, stamp, action) AS copies
                  FROM candidates
            ), identities AS (
                SELECT DISTINCT sid, stamp, action,
                       CASE WHEN copies = 1 THEN NULL
                            WHEN stored_id IS NULL THEN hot_key
                            ELSE (SELECT acp_metadata_key(payload_json)
                                    FROM acp_audit_events WHERE id = tagged.stored_id)
                       END AS metadata_key
                  FROM tagged
            )
            SELECT sid, count(*) FROM identities GROUP BY sid
            """,
            (user_id, cutoff, json.dumps(sorted(session_ids)), json.dumps(list(hot))),
        )
        return dict(rows)

    def query_events(
        self,
        *,
        session_id: str | None = None,
        user_id: int | None = None,
        action: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query persisted events from SQLite."""
        self._ensure_schema()
        conn = self._get_conn()
        conditions: list[str] = []
        params: list[Any] = []
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if action:
            conditions.append("event_type = ?")
            params.append(action)

        where = " AND ".join(conditions) if conditions else "1=1"
        sql = f"SELECT timestamp, event_type, session_id, user_id, payload_json FROM acp_audit_events WHERE {where} ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor = conn.execute(sql, params)
        results = []
        for row in cursor.fetchall():
            try:
                payload = json.loads(row[4]) if row[4] else {}
            except (json.JSONDecodeError, TypeError):
                payload = {}
            results.append({
                "timestamp": row[0],
                "action": row[1],
                "session_id": row[2],
                "user_id": row[3],
                "metadata": payload,
            })
        return results

    def get_hot_cache(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        """Get events from in-memory hot cache."""
        with self._buffer_lock:
            cached = list(self._hot_cache)
        return [
            deepcopy(event)
            for event in cached
            if not session_id or str(event.get("session_id")) == str(session_id)
        ]

    def purge_old_events(self, *, now: float | None = None) -> int:
        """Remove events older than retention_days. Returns count deleted."""
        self._ensure_schema()
        conn = self._get_conn()
        retention_days = _normalize_retention_days(self._retention_days)
        self._retention_days = retention_days
        cutoff = (time.time() if now is None else float(now)) - (retention_days * 86400)
        with conn:
            cursor = conn.execute(
                "DELETE FROM acp_audit_events WHERE created_at < ?",
                (cutoff,),
            )
        deleted = cursor.rowcount
        with self._buffer_lock:
            retained_hot_cache = []
            for event in self._hot_cache:
                event_timestamp = _event_timestamp_seconds(event)
                if event_timestamp is None or event_timestamp >= cutoff:
                    retained_hot_cache.append(event)
            self._hot_cache = deque(retained_hot_cache, maxlen=self._hot_cache.maxlen)
        if deleted:
            logger.info("Purged {} old ACP audit events (retention={}d)", deleted, retention_days)
        return deleted

    def close(self) -> None:
        """Drain pending events, then close the thread-local connection."""
        try:
            while True:
                self._flush_pending()
                with self._buffer_lock:
                    if not self._write_buffer:
                        self._closed = True
                        break
        finally:
            conn = getattr(self._conn_local, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error as exc:
                    logger.warning("Could not close ACP audit connection ({})", type(exc).__name__)
                finally:
                    self._conn_local.conn = None


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_audit_db: ACPAuditDB | None = None
_audit_db_lock = threading.Lock()


def _set_audit_db(store: ACPAuditDB | None) -> None:
    """Assign the module-level ACPAuditDB singleton."""
    global _audit_db
    _audit_db = store


def _default_audit_retention_days() -> int:
    """Resolve ACP audit retention from config with a safe default."""
    raw = os.getenv("ACP_AUDIT_RETENTION_DAYS")
    if raw:
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            logger.warning(
                "Invalid ACP_AUDIT_RETENTION_DAYS value {!r}; falling back to 30 days",
                raw,
            )
            return 30
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config

        return _normalize_retention_days(load_acp_sandbox_config().audit_retention_days)
    except Exception as exc:
        logger.warning("Failed to resolve ACP audit retention from config; falling back to 30 days: {}", exc)
        return 30


def get_acp_audit_db(
    db_path: str | None = None,
    retention_days: int | None = None,
) -> ACPAuditDB:
    """Get or create the module-level ACPAuditDB singleton."""
    with _audit_db_lock:
        store = _audit_db
        if store is None:
            store = ACPAuditDB(
                db_path=db_path,
                retention_days=_default_audit_retention_days()
                if retention_days is None
                else retention_days,
            )
            _set_audit_db(store)
        elif retention_days is not None:
            store._retention_days = _normalize_retention_days(retention_days)
        return store


def shutdown_acp_audit_db() -> None:
    """Close the active audit store, retaining it for retry if the drain fails."""
    with _audit_db_lock:
        store = _audit_db
        if store is not None:
            store.close()
            _set_audit_db(None)
