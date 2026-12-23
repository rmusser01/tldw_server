"""SQLite-backed ACP session persistence.

Provides durable storage for ACP session records. Returns plain dicts
to avoid circular imports with the in-memory session store layer.
"""
from __future__ import annotations

import fnmatch as _fnmatch
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.sqlite_policy import (
    execute_sqlite_schema,
    open_versioned_sqlite_connection,
    sqlite_schema_upgrade,
)
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

_SCHEMA_VERSION = 22
_WEBHOOK_WINDOW_SECONDS = 60
_WEBHOOK_RECEIPT_SECONDS = 300


@dataclass(frozen=True)
class WebhookAdmission:
    """A delivery decision or a fenced right to submit one Scheduler task."""

    status: str
    handoff_key: str | None = None
    claim_id: str | None = None
    task_id: str | None = None



_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    agent_type TEXT NOT NULL DEFAULT 'custom',
    name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    cwd TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    last_activity_at TEXT,
    message_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    bootstrap_ready INTEGER NOT NULL DEFAULT 1,
    needs_bootstrap INTEGER NOT NULL DEFAULT 0,
    forked_from TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    mcp_servers TEXT NOT NULL DEFAULT '[]',
    persona_id TEXT,
    workspace_id TEXT,
    workspace_group_id TEXT,
    scope_snapshot_id TEXT,
    sandbox_session_id TEXT,
    sandbox_run_id TEXT,
    policy_snapshot_version TEXT,
    policy_snapshot_fingerprint TEXT,
    policy_snapshot_refreshed_at TEXT,
    policy_summary TEXT,
    policy_provenance_summary TEXT,
    policy_refresh_error TEXT,
    model TEXT,
    token_budget INTEGER DEFAULT NULL,
    auto_terminate_at_budget INTEGER NOT NULL DEFAULT 0,
    budget_exhausted INTEGER NOT NULL DEFAULT 0,
    ancestry_chain_json TEXT,
    linked_run_id TEXT,
    linked_branch_id TEXT,
    linked_generation INTEGER,
    linked_root_session_id TEXT,
    linked_conversation_activity_at TEXT,
    linked_history_status TEXT,
    linked_history_bytes INTEGER NOT NULL DEFAULT 0,
    linked_stop_intent_at TEXT,
    linked_stop_reason TEXT,
    linked_teardown_verified INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sessions_user_status ON sessions(user_id, status);
CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_created_agent ON sessions(created_at, agent_type);
CREATE INDEX IF NOT EXISTS idx_sessions_forked ON sessions(forked_from);
CREATE INDEX IF NOT EXISTS idx_sessions_workspace ON sessions(workspace_id);
CREATE INDEX IF NOT EXISTS idx_sessions_linked_branch
    ON sessions(user_id, linked_run_id, linked_branch_id)
    WHERE linked_run_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS session_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    message_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    timestamp TEXT NOT NULL,
    raw_data TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_session_idx
    ON session_messages(session_id, message_index);

CREATE TABLE IF NOT EXISTS admin_agent_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    settings TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS agent_registry (
    agent_type TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    command TEXT NOT NULL DEFAULT '',
    args TEXT NOT NULL DEFAULT '[]',
    env TEXT NOT NULL DEFAULT '{}',
    requires_api_key TEXT,
    is_default INTEGER NOT NULL DEFAULT 0,
    install_instructions TEXT NOT NULL DEFAULT '[]',
    docs_url TEXT,
    mcp_orchestration TEXT NOT NULL DEFAULT 'agent_driven',
    mcp_entry_tool TEXT NOT NULL DEFAULT 'execute',
    mcp_structured_response INTEGER NOT NULL DEFAULT 0,
    mcp_llm_provider TEXT,
    mcp_llm_model TEXT,
    mcp_max_iterations INTEGER NOT NULL DEFAULT 20,
    mcp_refresh_tools INTEGER NOT NULL DEFAULT 0,
    entrypoint_strategy TEXT NOT NULL DEFAULT 'documented_candidate',
    acp_command TEXT NOT NULL DEFAULT '',
    acp_args TEXT NOT NULL DEFAULT '[]',
    adapter_source TEXT,
    adapter_package TEXT,
    adapter_version TEXT,
    adapter_version_policy TEXT NOT NULL DEFAULT 'unknown',
    adapter_install_source TEXT NOT NULL DEFAULT 'unknown',
    adapter_docs_url TEXT,
    certification_blocker TEXT,
    credential_policy TEXT NOT NULL DEFAULT 'unknown',
    runtime_backend TEXT NOT NULL DEFAULT 'acp_downstream',
    source TEXT NOT NULL DEFAULT 'api',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_health_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_type TEXT NOT NULL,
    health TEXT NOT NULL,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    details TEXT NOT NULL DEFAULT '{}',
    checked_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_health_agent_time
    ON agent_health_history(agent_type, checked_at DESC);

CREATE TABLE IF NOT EXISTS permission_policies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    rules_json TEXT NOT NULL,
    conditions_json TEXT,
    org_id TEXT,
    team_id TEXT,
    priority INTEGER DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS permission_decisions (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    tool_pattern TEXT NOT NULL,
    decision TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'session',
    session_id TEXT,
    persona_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at TEXT,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_perm_dec_user ON permission_decisions(user_id);
CREATE INDEX IF NOT EXISTS idx_perm_dec_pattern ON permission_decisions(tool_pattern);

CREATE TABLE IF NOT EXISTS webhook_triggers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'generic',
    secret_encrypted TEXT NOT NULL,
    owner_user_id INTEGER NOT NULL,
    agent_config_json TEXT NOT NULL DEFAULT '{}',
    prompt_template TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_webhook_triggers_owner
    ON webhook_triggers(owner_user_id);

CREATE TABLE IF NOT EXISTS webhook_deliveries (
    trigger_id TEXT NOT NULL REFERENCES webhook_triggers(id) ON DELETE CASCADE,
    delivery_hash TEXT NOT NULL,
    handoff_key TEXT NOT NULL UNIQUE,
    claim_id TEXT,
    admitted_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    task_id TEXT,
    PRIMARY KEY (trigger_id, delivery_hash)
);
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_expiry ON webhook_deliveries(expires_at);
CREATE INDEX IF NOT EXISTS idx_webhook_deliveries_window ON webhook_deliveries(trigger_id, admitted_at);

CREATE TABLE IF NOT EXISTS config_templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'system',
    scope_id TEXT,
    base_template_id INTEGER,
    schema_version TEXT NOT NULL DEFAULT '1',
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_config_templates_scope
    ON config_templates(scope, scope_id);
CREATE INDEX IF NOT EXISTS idx_config_templates_name
    ON config_templates(name);

CREATE TABLE IF NOT EXISTS acp_linked_branch_fences (
    user_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    current_generation INTEGER NOT NULL DEFAULT 0,
    stopped_generation INTEGER NOT NULL DEFAULT 0,
    stopped_not_created INTEGER NOT NULL DEFAULT 0,
    stopped_replay_window_seconds INTEGER,
    history_revision INTEGER NOT NULL DEFAULT 0,
    latest_session_id TEXT,
    root_session_id TEXT,
    active_receipt_id TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, run_id, branch_id)
);

CREATE TABLE IF NOT EXISTS acp_linked_operation_receipts (
    receipt_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    expected_generation INTEGER NOT NULL,
    expected_history_revision INTEGER NOT NULL,
    kind TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    state TEXT NOT NULL,
    runtime_state TEXT NOT NULL DEFAULT 'not_created',
    session_id TEXT,
    turn_id TEXT,
    job_key TEXT,
    owner_id TEXT,
    epoch INTEGER,
    cleanup_handle TEXT,
    runtime_stopped INTEGER NOT NULL DEFAULT 0,
    resources_destroyed INTEGER NOT NULL DEFAULT 0,
    not_created INTEGER NOT NULL DEFAULT 0,
    refs_reconciled INTEGER NOT NULL DEFAULT 0,
    reconcile_attempts INTEGER NOT NULL DEFAULT 0,
    reconcile_error_code TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE (user_id, run_id, branch_id, kind, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_acp_linked_receipts_branch_gen
    ON acp_linked_operation_receipts(user_id, run_id, branch_id, generation);
CREATE INDEX IF NOT EXISTS idx_acp_linked_receipts_session
    ON acp_linked_operation_receipts(session_id)
    WHERE session_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS acp_linked_capacity_reservations (
    receipt_id TEXT PRIMARY KEY REFERENCES acp_linked_operation_receipts(receipt_id) ON DELETE RESTRICT,
    user_id INTEGER NOT NULL,
    session_id TEXT,
    history_bytes INTEGER NOT NULL DEFAULT 0,
    copies INTEGER NOT NULL DEFAULT 0,
    receipts INTEGER NOT NULL DEFAULT 0,
    runtime_slots INTEGER NOT NULL DEFAULT 0,
    runtime_released INTEGER NOT NULL DEFAULT 0,
    storage_released INTEGER NOT NULL DEFAULT 0,
    replay_window_seconds INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_acp_linked_reservations_user
    ON acp_linked_capacity_reservations(user_id);
CREATE INDEX IF NOT EXISTS idx_acp_linked_reservations_session
    ON acp_linked_capacity_reservations(session_id)
    WHERE session_id IS NOT NULL;
"""

# Columns that are stored as INTEGER 0/1 but should be returned as bool
_BOOL_FIELDS = frozenset({
    "bootstrap_ready",
    "needs_bootstrap",
    "mcp_structured_response",
    "mcp_refresh_tools",
    "auto_terminate_at_budget",
    "budget_exhausted",
    "linked_teardown_verified",
})

# Columns that are stored as JSON TEXT but should be returned as parsed objects
_JSON_LIST_FIELDS = frozenset({"tags", "mcp_servers", "ancestry_chain_json"})
_JSON_OBJECT_FIELDS = frozenset({"policy_summary", "policy_provenance_summary"})
_ALLOWED_MIGRATION_COLUMNS = {
    "sessions": {
        "policy_snapshot_version": "policy_snapshot_version TEXT",
        "policy_snapshot_fingerprint": "policy_snapshot_fingerprint TEXT",
        "policy_snapshot_refreshed_at": "policy_snapshot_refreshed_at TEXT",
        "policy_summary": "policy_summary TEXT",
        "policy_provenance_summary": "policy_provenance_summary TEXT",
        "policy_refresh_error": "policy_refresh_error TEXT",
        "model": "model TEXT",
        "token_budget": "token_budget INTEGER DEFAULT NULL",
        "auto_terminate_at_budget": "auto_terminate_at_budget INTEGER NOT NULL DEFAULT 0",
        "budget_exhausted": "budget_exhausted INTEGER NOT NULL DEFAULT 0",
        "ancestry_chain_json": "ancestry_chain_json TEXT",
        "sandbox_session_id": "sandbox_session_id TEXT",
        "sandbox_run_id": "sandbox_run_id TEXT",
        "linked_run_id": "linked_run_id TEXT",
        "linked_branch_id": "linked_branch_id TEXT",
        "linked_generation": "linked_generation INTEGER",
        "linked_root_session_id": "linked_root_session_id TEXT",
        "linked_conversation_activity_at": "linked_conversation_activity_at TEXT",
        "linked_history_status": "linked_history_status TEXT",
        "linked_history_bytes": "linked_history_bytes INTEGER NOT NULL DEFAULT 0",
        "linked_stop_intent_at": "linked_stop_intent_at TEXT",
        "linked_stop_reason": "linked_stop_reason TEXT",
        "linked_teardown_verified": "linked_teardown_verified INTEGER NOT NULL DEFAULT 0",
    },
    "agent_registry": {
        "mcp_orchestration": "mcp_orchestration TEXT NOT NULL DEFAULT 'agent_driven'",
        "mcp_entry_tool": "mcp_entry_tool TEXT NOT NULL DEFAULT 'execute'",
        "mcp_structured_response": "mcp_structured_response INTEGER NOT NULL DEFAULT 0",
        "mcp_llm_provider": "mcp_llm_provider TEXT",
        "mcp_llm_model": "mcp_llm_model TEXT",
        "mcp_max_iterations": "mcp_max_iterations INTEGER NOT NULL DEFAULT 20",
        "mcp_refresh_tools": "mcp_refresh_tools INTEGER NOT NULL DEFAULT 0",
        "entrypoint_strategy": "entrypoint_strategy TEXT NOT NULL DEFAULT 'documented_candidate'",
        "acp_command": "acp_command TEXT NOT NULL DEFAULT ''",
        "acp_args": "acp_args TEXT NOT NULL DEFAULT '[]'",
        "adapter_source": "adapter_source TEXT",
        "adapter_package": "adapter_package TEXT",
        "adapter_version": "adapter_version TEXT",
        "adapter_version_policy": "adapter_version_policy TEXT NOT NULL DEFAULT 'unknown'",
        "adapter_install_source": "adapter_install_source TEXT NOT NULL DEFAULT 'unknown'",
        "adapter_docs_url": "adapter_docs_url TEXT",
        "certification_blocker": "certification_blocker TEXT",
        "credential_policy": "credential_policy TEXT NOT NULL DEFAULT 'unknown'",
        "runtime_backend": "runtime_backend TEXT NOT NULL DEFAULT 'acp_downstream'",
    },
    "permission_policies": {
        "conditions_json": "conditions_json TEXT",
    },
    "acp_linked_operation_receipts": {
        "reconcile_attempts": "reconcile_attempts INTEGER NOT NULL DEFAULT 0",
        "reconcile_error_code": "reconcile_error_code TEXT",
    },
}


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _reported_usage(result: dict[str, Any]) -> tuple[int, int, int]:
    """Read provider counters, including an independently reported total."""
    usage = result.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    def reported_tokens(*names: str) -> int | None:
        for name in names:
            value = usage.get(name)
            if type(value) is int and value >= 0:
                return value
        return None

    p_tokens = reported_tokens("prompt_tokens", "input_tokens", "inputTokens") or 0
    c_tokens = reported_tokens("completion_tokens", "output_tokens", "outputTokens") or 0
    reported_total = reported_tokens("total_tokens", "totalTokens")
    t_tokens = reported_total if reported_total is not None else p_tokens + c_tokens
    return p_tokens, c_tokens, t_tokens


def _add_daily_usage(
    conn: sqlite3.Connection, session_id: str, day: str, prompt: int, completion: int, total: int,
) -> None:
    """Accumulate this session's UTC bucket in the same transaction as its lifetime counters."""
    if prompt or completion or total:
        conn.execute(
            """INSERT INTO session_daily_usage (usage_day, session_id, prompt, completion, total)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT (usage_day, session_id) DO UPDATE SET
                   prompt = prompt + excluded.prompt, completion = completion + excluded.completion,
                   total = total + excluded.total""",
            (day, session_id, prompt, completion, total),
        )


def _backfill_current_day(conn: sqlite3.Connection) -> None:
    """Recover v18 usage attributable to the current day at cutover."""
    today = _utcnow_iso()[:10]

    def utc_day(value: str | None) -> str | None:
        stamp = parse_iso_utc(value)
        return stamp.date().isoformat() if stamp is not None else None

    conn.create_function("acp_migration_utc_day", 1, utc_day, deterministic=True)
    try:
        # A session wholly within this UTC day has exact counters, including
        # legacy direct updates and excluding any inherited fork transcript.
        conn.execute(
            """INSERT INTO session_daily_usage (usage_day, session_id, prompt, completion, total)
               SELECT ?, session_id, prompt_tokens, completion_tokens, total_tokens FROM sessions
               WHERE acp_migration_utc_day(created_at) = ? AND acp_migration_utc_day(last_activity_at) = ?
                 AND (prompt_tokens != 0 OR completion_tokens != 0 OR total_tokens != 0)""",
            (today, today, today),
        )
        # The activity timestamp can move backwards when writers commit out of
        # order. Attribute spanning sessions by retained provider responses.
        rows = conn.execute(
            """SELECT s.session_id, s.created_at, s.forked_from, m.timestamp, m.raw_data, EXISTS (
                   SELECT 1 FROM session_messages AS following
                   WHERE following.session_id = m.session_id AND following.message_index = m.message_index + 1
                     AND following.timestamp = m.timestamp
               ) AS followed_in_exchange
               FROM session_messages AS m JOIN sessions AS s ON s.session_id = m.session_id
               WHERE m.role = 'assistant' AND m.raw_data IS NOT NULL AND acp_migration_utc_day(m.timestamp) = ?
                 AND NOT coalesce(acp_migration_utc_day(s.created_at) = ?
                                  AND acp_migration_utc_day(s.last_activity_at) = ?, 0)
                 AND (s.prompt_tokens != 0 OR s.completion_tokens != 0 OR s.total_tokens != 0)
                 AND NOT EXISTS (
                     SELECT 1 FROM session_messages AS parent
                     WHERE parent.session_id = s.forked_from AND parent.message_index = m.message_index
                       AND parent.timestamp = m.timestamp AND parent.raw_data = m.raw_data
                 )""", (today, today, today),
        )
        for row in rows:
            if row["forked_from"]:
                created = parse_iso_utc(row["created_at"])
                stamp = parse_iso_utc(row["timestamp"])
                if created is None or stamp is None or stamp <= created:
                    continue
            try:
                result = json.loads(row["raw_data"])
            except (TypeError, ValueError):
                continue
            if not isinstance(result, dict):
                continue
            # v18 had no exchange marker. An assistant-role object followed at
            # the same timestamp may be caller-supplied prompt history.
            if result.get("role") == "assistant" and row["followed_in_exchange"]:
                continue
            _add_daily_usage(conn, row["session_id"], today, *_reported_usage(result))
    finally:
        conn.create_function("acp_migration_utc_day", 1, None)


def _session_expired(
    created_at: str, last_activity_at: str | None, now_iso: str, ttl: int, max_duration: int,
) -> bool:
    """Check a candidate row with the full precision and formats of historical ACP timestamps."""
    created = parse_iso_utc(created_at)
    if created is None:
        return False
    now = datetime.fromisoformat(now_iso)
    if (now - created).total_seconds() >= max_duration:
        return True
    last_active = parse_iso_utc(last_activity_at) or created
    return (now - last_active).total_seconds() >= ttl


def _linked_retention_anchor_raw(
    linked_conversation_activity_at: object,
    created_at: object,
) -> str:
    """Return the immutable/turn-only retention anchor string, never mutable last_activity_at."""
    if isinstance(linked_conversation_activity_at, str) and linked_conversation_activity_at.strip():
        return linked_conversation_activity_at
    if linked_conversation_activity_at is not None and not isinstance(linked_conversation_activity_at, str):
        return str(linked_conversation_activity_at)
    return str(created_at) if created_at is not None else ""


def _linked_anchor_expired_seconds(
    linked_conversation_activity_at: object,
    created_at: object,
    *,
    now: datetime,
    retention_seconds: int,
) -> tuple[str, bool]:
    """Evaluate linked expiry in seconds; negative retention disables age expiry only."""
    anchor_str = _linked_retention_anchor_raw(linked_conversation_activity_at, created_at)
    if retention_seconds < 0:
        return anchor_str, False
    anchor_dt = parse_iso_utc(anchor_str)
    now_utc = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    if anchor_dt is None or anchor_dt + timedelta(seconds=retention_seconds) <= now_utc:
        return anchor_str, True
    return anchor_str, False


def _linked_session_expired(
    created_at: str,
    linked_conversation_activity_at: str | None,
    last_activity_at: str | None,
    now_iso: str,
    ttl: int,
    max_duration: int,
) -> bool:
    """Check linked session expiry without anchoring on mutable last_activity_at."""
    del last_activity_at
    created = parse_iso_utc(created_at)
    if created is None:
        return False
    now = datetime.fromisoformat(now_iso)
    if (now - created).total_seconds() >= max_duration:
        return True
    raw_activity = (
        parse_iso_utc(linked_conversation_activity_at)
        if isinstance(linked_conversation_activity_at, str) and linked_conversation_activity_at.strip()
        else None
    )
    idle_anchor = max(created, raw_activity) if raw_activity is not None else created
    return (now - idle_anchor).total_seconds() >= ttl


def _session_duration_expired(created_at: str, now_iso: str, max_duration: int) -> bool:
    """Return True when a session has reached or exceeded max duration."""
    created = parse_iso_utc(created_at)
    if created is None:
        return False
    return (datetime.fromisoformat(now_iso) - created).total_seconds() >= max_duration


def _message_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Decode stored message JSON, retaining non-JSON legacy values."""
    message = dict(row)
    if message.get("raw_data"):
        try:
            message["raw_data"] = json.loads(message["raw_data"])
        except (json.JSONDecodeError, TypeError):
            pass
    return message


def _ensure_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_sql: str,
) -> None:
    expected_column_sql = _ALLOWED_MIGRATION_COLUMNS.get(table_name, {}).get(column_name)
    if expected_column_sql != column_sql:
        raise ValueError("Unsupported ACP session migration target")

    existing_columns = {
        str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    }
    if column_name in existing_columns:
        return
    conn.execute(f'ALTER TABLE "{table_name}" ADD COLUMN {column_sql}')


def _ensure_config_template_unique_index(conn: sqlite3.Connection) -> None:
    """Enforce deterministic template lookup within a scope."""
    duplicate = conn.execute(
        """
        SELECT name, scope, COALESCE(scope_id, '') AS normalized_scope_id, COUNT(*) AS duplicate_count
        FROM config_templates
        GROUP BY name, scope, COALESCE(scope_id, '')
        HAVING COUNT(*) > 1
        LIMIT 1
        """
    ).fetchone()
    if duplicate is not None:
        raise sqlite3.IntegrityError(
            "Duplicate config_templates rows detected for "
            f"name={duplicate['name']!r}, scope={duplicate['scope']!r}, "
            f"scope_id={duplicate['normalized_scope_id']!r}"
        )

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_config_templates_name_scope_unique
        ON config_templates(name, scope, COALESCE(scope_id, ''))
        """
    )


class SessionQuotaExceeded(Exception):
    """The final session slot was taken before this registration acquired its write lock."""

    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(detail["message"])
        self.detail = detail


class ACPSessionsDB:
    """SQLite-backed ACP session store."""

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            db_path = str(os.getenv("ACP_SESSIONS_DB_PATH") or "").strip()
            if not db_path:
                db_path = os.path.join(
                    os.path.dirname(__file__),
                    "..", "..", "..", "Databases", "acp_sessions.db",
                )
        self._db_path = os.path.abspath(db_path)
        self._conn_local = threading.local()
        self._initialized = False
        self._init_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        """Get a thread-local SQLite connection."""
        conn: sqlite3.Connection | None = getattr(self._conn_local, "conn", None)
        if conn is None:
            os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
            conn = open_versioned_sqlite_connection(self._db_path, "ACP sessions", _SCHEMA_VERSION)
            conn.create_function("acp_session_expired", 5, _session_expired, deterministic=True)
            conn.create_function("acp_linked_session_expired", 6, _linked_session_expired, deterministic=True)
            conn.create_function("acp_session_duration_expired", 3, _session_duration_expired, deterministic=True)
            self._conn_local.conn = conn
        self._ensure_schema()
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Commit this operation on its own, or nest it in the caller's transaction."""
        conn = self._get_conn()
        conn.execute("SAVEPOINT acp_session_operation")
        try:
            yield conn
            conn.execute("RELEASE acp_session_operation")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK TO acp_session_operation")
                conn.execute("RELEASE acp_session_operation")
            raise

    def _ensure_schema(self) -> None:
        """Create tables if needed (idempotent, double-checked locking)."""
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            conn: sqlite3.Connection | None = getattr(self._conn_local, "conn", None)
            if conn is None:
                return  # _get_conn will call us again after creating conn
            self._upgrade_schema(conn)
            self._initialized = True
            logger.debug("ACP Sessions DB schema initialized at {}", self._db_path)

    @staticmethod
    def _upgrade_schema(conn: sqlite3.Connection) -> None:
        """Apply the base tables and migrations only for a supported, older schema."""
        with sqlite_schema_upgrade(conn, "ACP sessions", _SCHEMA_VERSION) as current_version:
            if current_version == _SCHEMA_VERSION:
                return
            if 0 < current_version < 21:
                # _SCHEMA_SQL creates idx_sessions_linked_branch on existing sessions tables.
                has_sessions = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sessions'"
                    ).fetchone()
                    is not None
                )
                if has_sessions:
                    _ensure_column(conn, "sessions", "linked_run_id", "linked_run_id TEXT")
                    _ensure_column(conn, "sessions", "linked_branch_id", "linked_branch_id TEXT")
            execute_sqlite_schema(conn, _SCHEMA_SQL)
            if current_version < 2:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS agent_registry (
                        agent_type TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        command TEXT NOT NULL DEFAULT '',
                        args TEXT NOT NULL DEFAULT '[]',
                        env TEXT NOT NULL DEFAULT '{}',
                        requires_api_key TEXT,
                        is_default INTEGER NOT NULL DEFAULT 0,
                        install_instructions TEXT NOT NULL DEFAULT '[]',
                        docs_url TEXT,
                        mcp_orchestration TEXT NOT NULL DEFAULT 'agent_driven',
                        mcp_entry_tool TEXT NOT NULL DEFAULT 'execute',
                        mcp_structured_response INTEGER NOT NULL DEFAULT 0,
                        mcp_llm_provider TEXT,
                        mcp_llm_model TEXT,
                        mcp_max_iterations INTEGER NOT NULL DEFAULT 20,
                        mcp_refresh_tools INTEGER NOT NULL DEFAULT 0,
                        entrypoint_strategy TEXT NOT NULL DEFAULT 'documented_candidate',
                        acp_command TEXT NOT NULL DEFAULT '',
                        acp_args TEXT NOT NULL DEFAULT '[]',
                        adapter_source TEXT,
                        adapter_package TEXT,
                        adapter_version TEXT,
                        adapter_version_policy TEXT NOT NULL DEFAULT 'unknown',
                        adapter_install_source TEXT NOT NULL DEFAULT 'unknown',
                        adapter_docs_url TEXT,
                        certification_blocker TEXT,
                        credential_policy TEXT NOT NULL DEFAULT 'unknown',
                        runtime_backend TEXT NOT NULL DEFAULT 'acp_downstream',
                        source TEXT NOT NULL DEFAULT 'api',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                """)
            if current_version < 3:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS agent_health_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        agent_type TEXT NOT NULL,
                        health TEXT NOT NULL,
                        consecutive_failures INTEGER NOT NULL DEFAULT 0,
                        details TEXT NOT NULL DEFAULT '{}',
                        checked_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_health_agent_time
                        ON agent_health_history(agent_type, checked_at DESC);
                """)
            if current_version < 4:
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_snapshot_version",
                    "policy_snapshot_version TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_snapshot_fingerprint",
                    "policy_snapshot_fingerprint TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_snapshot_refreshed_at",
                    "policy_snapshot_refreshed_at TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_summary",
                    "policy_summary TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_provenance_summary",
                    "policy_provenance_summary TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "policy_refresh_error",
                    "policy_refresh_error TEXT",
                )
            if current_version < 5:
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_orchestration",
                    "mcp_orchestration TEXT NOT NULL DEFAULT 'agent_driven'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_entry_tool",
                    "mcp_entry_tool TEXT NOT NULL DEFAULT 'execute'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_structured_response",
                    "mcp_structured_response INTEGER NOT NULL DEFAULT 0",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_llm_provider",
                    "mcp_llm_provider TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_llm_model",
                    "mcp_llm_model TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_max_iterations",
                    "mcp_max_iterations INTEGER NOT NULL DEFAULT 20",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "mcp_refresh_tools",
                    "mcp_refresh_tools INTEGER NOT NULL DEFAULT 0",
                )
            if current_version < 6:
                _ensure_column(
                    conn,
                    "sessions",
                    "model",
                    "model TEXT",
                )
            if current_version < 7:
                _ensure_column(
                    conn,
                    "sessions",
                    "token_budget",
                    "token_budget INTEGER DEFAULT NULL",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "auto_terminate_at_budget",
                    "auto_terminate_at_budget INTEGER NOT NULL DEFAULT 0",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "budget_exhausted",
                    "budget_exhausted INTEGER NOT NULL DEFAULT 0",
                )
            if current_version < 8:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS permission_policies (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT DEFAULT '',
                        rules_json TEXT NOT NULL,
                        org_id TEXT,
                        team_id TEXT,
                        priority INTEGER DEFAULT 0,
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                    );
                """)
            if current_version < 9:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS permission_decisions (
                        id TEXT PRIMARY KEY,
                        user_id INTEGER NOT NULL,
                        tool_pattern TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        scope TEXT NOT NULL DEFAULT 'session',
                        session_id TEXT,
                        persona_id TEXT,
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        expires_at TEXT,
                        reason TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_perm_dec_user
                        ON permission_decisions(user_id);
                    CREATE INDEX IF NOT EXISTS idx_perm_dec_pattern
                        ON permission_decisions(tool_pattern);
                """)
            if current_version < 10:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS webhook_triggers (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        source_type TEXT NOT NULL DEFAULT 'generic',
                        secret_encrypted TEXT NOT NULL,
                        owner_user_id INTEGER NOT NULL,
                        agent_config_json TEXT NOT NULL DEFAULT '{}',
                        prompt_template TEXT NOT NULL DEFAULT '',
                        enabled INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                    );
                    CREATE INDEX IF NOT EXISTS idx_webhook_triggers_owner
                        ON webhook_triggers(owner_user_id);
                """)
            if current_version < 11:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS config_templates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        scope TEXT NOT NULL DEFAULT 'system',
                        scope_id TEXT,
                        base_template_id INTEGER,
                        schema_version TEXT NOT NULL DEFAULT '1',
                        config_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL DEFAULT (datetime('now')),
                        updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                    );
                    CREATE INDEX IF NOT EXISTS idx_config_templates_scope
                        ON config_templates(scope, scope_id);
                    CREATE INDEX IF NOT EXISTS idx_config_templates_name
                        ON config_templates(name);
                """)
            if current_version < 12:
                _ensure_column(
                    conn,
                    "permission_policies",
                    "conditions_json",
                    "conditions_json TEXT",
                )
                _ensure_column(
                    conn,
                    "sessions",
                    "ancestry_chain_json",
                    "ancestry_chain_json TEXT",
                )
            if current_version < 13:
                _ensure_config_template_unique_index(conn)
            if current_version < 14:
                _ensure_column(
                    conn,
                    "agent_registry",
                    "entrypoint_strategy",
                    "entrypoint_strategy TEXT NOT NULL DEFAULT 'documented_candidate'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "acp_command",
                    "acp_command TEXT NOT NULL DEFAULT ''",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "acp_args",
                    "acp_args TEXT NOT NULL DEFAULT '[]'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_source",
                    "adapter_source TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_docs_url",
                    "adapter_docs_url TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "certification_blocker",
                    "certification_blocker TEXT",
                )
            if current_version < 15:
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_package",
                    "adapter_package TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_version",
                    "adapter_version TEXT",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_version_policy",
                    "adapter_version_policy TEXT NOT NULL DEFAULT 'unknown'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "adapter_install_source",
                    "adapter_install_source TEXT NOT NULL DEFAULT 'unknown'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "credential_policy",
                    "credential_policy TEXT NOT NULL DEFAULT 'unknown'",
                )
                _ensure_column(
                    conn,
                    "agent_registry",
                    "runtime_backend",
                    "runtime_backend TEXT NOT NULL DEFAULT 'acp_downstream'",
                )
            if current_version < 16:
                ACPSessionsDB._upgrade_schema_v16(conn)
            if current_version < 17:
                ACPSessionsDB._upgrade_schema_v17(conn)
            if current_version < 19:
                execute_sqlite_schema(conn, """
                    CREATE TABLE IF NOT EXISTS session_daily_usage (
                        usage_day TEXT NOT NULL,
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        prompt INTEGER NOT NULL, completion INTEGER NOT NULL, total INTEGER NOT NULL,
                        PRIMARY KEY (usage_day, session_id)
                    ) WITHOUT ROWID;
                    CREATE INDEX IF NOT EXISTS idx_daily_usage_session ON session_daily_usage(session_id);
                    CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(status) WHERE status = 'active';
                """)
                _backfill_current_day(conn)
            if current_version < 21:
                ACPSessionsDB._upgrade_schema_v21(conn)
            if current_version < 22:
                ACPSessionsDB._upgrade_schema_v22(conn)

    @staticmethod
    def _upgrade_schema_v16(conn: sqlite3.Connection) -> None:
        _ensure_column(conn, "sessions", "sandbox_session_id", "sandbox_session_id TEXT")
        _ensure_column(conn, "sessions", "sandbox_run_id", "sandbox_run_id TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_workspace ON sessions(workspace_id)")

    @staticmethod
    def _upgrade_schema_v17(conn: sqlite3.Connection) -> None:
        execute_sqlite_schema(
            conn,
            """
            CREATE TABLE IF NOT EXISTS session_attempts (
                attempt_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                command_id TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                stop_reason TEXT,
                started_at TEXT NOT NULL,
                settled_at TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_attempts_session_gen
                ON session_attempts(session_id, generation DESC);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_attempts_session_command
                ON session_attempts(session_id, command_id)
                WHERE command_id IS NOT NULL;

            CREATE TABLE IF NOT EXISTS session_pending_decisions (
                request_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                attempt_id TEXT,
                generation INTEGER NOT NULL DEFAULT 0,
                decision_kind TEXT NOT NULL DEFAULT 'permission',
                tool_name TEXT,
                payload_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                expires_at TEXT,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_pending_decisions_session_status
                ON session_pending_decisions(session_id, status);
            """,
        )

    @staticmethod
    def _upgrade_schema_v21(conn: sqlite3.Connection) -> None:
        for column_name, column_sql in (
            ("linked_run_id", "linked_run_id TEXT"),
            ("linked_branch_id", "linked_branch_id TEXT"),
            ("linked_generation", "linked_generation INTEGER"),
            ("linked_root_session_id", "linked_root_session_id TEXT"),
            ("linked_conversation_activity_at", "linked_conversation_activity_at TEXT"),
            ("linked_history_status", "linked_history_status TEXT"),
            ("linked_history_bytes", "linked_history_bytes INTEGER NOT NULL DEFAULT 0"),
            ("linked_stop_intent_at", "linked_stop_intent_at TEXT"),
            ("linked_stop_reason", "linked_stop_reason TEXT"),
            ("linked_teardown_verified", "linked_teardown_verified INTEGER NOT NULL DEFAULT 0"),
        ):
            _ensure_column(conn, "sessions", column_name, column_sql)
        execute_sqlite_schema(
            conn,
            """
            CREATE TABLE IF NOT EXISTS acp_linked_branch_fences (
                user_id INTEGER NOT NULL,
                run_id TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                current_generation INTEGER NOT NULL DEFAULT 0,
                stopped_generation INTEGER NOT NULL DEFAULT 0,
                stopped_not_created INTEGER NOT NULL DEFAULT 0,
                stopped_replay_window_seconds INTEGER,
                history_revision INTEGER NOT NULL DEFAULT 0,
                latest_session_id TEXT,
                root_session_id TEXT,
                active_receipt_id TEXT,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, run_id, branch_id)
            );
            CREATE TABLE IF NOT EXISTS acp_linked_operation_receipts (
                receipt_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                run_id TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                expected_generation INTEGER NOT NULL,
                expected_history_revision INTEGER NOT NULL,
                kind TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                input_fingerprint TEXT NOT NULL,
                state TEXT NOT NULL,
                runtime_state TEXT NOT NULL DEFAULT 'not_created',
                session_id TEXT,
                turn_id TEXT,
                job_key TEXT,
                owner_id TEXT,
                epoch INTEGER,
                cleanup_handle TEXT,
                runtime_stopped INTEGER NOT NULL DEFAULT 0,
                resources_destroyed INTEGER NOT NULL DEFAULT 0,
                not_created INTEGER NOT NULL DEFAULT 0,
                refs_reconciled INTEGER NOT NULL DEFAULT 0,
                reconcile_attempts INTEGER NOT NULL DEFAULT 0,
                reconcile_error_code TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                UNIQUE (user_id, run_id, branch_id, kind, idempotency_key)
            );
            CREATE INDEX IF NOT EXISTS idx_acp_linked_receipts_branch_gen
                ON acp_linked_operation_receipts(user_id, run_id, branch_id, generation);
            CREATE INDEX IF NOT EXISTS idx_acp_linked_receipts_session
                ON acp_linked_operation_receipts(session_id)
                WHERE session_id IS NOT NULL;
            CREATE TABLE IF NOT EXISTS acp_linked_capacity_reservations (
                receipt_id TEXT PRIMARY KEY REFERENCES acp_linked_operation_receipts(receipt_id) ON DELETE RESTRICT,
                user_id INTEGER NOT NULL,
                session_id TEXT,
                history_bytes INTEGER NOT NULL DEFAULT 0,
                copies INTEGER NOT NULL DEFAULT 0,
                receipts INTEGER NOT NULL DEFAULT 0,
                runtime_slots INTEGER NOT NULL DEFAULT 0,
                runtime_released INTEGER NOT NULL DEFAULT 0,
                storage_released INTEGER NOT NULL DEFAULT 0,
                replay_window_seconds INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_acp_linked_reservations_user
                ON acp_linked_capacity_reservations(user_id);
            CREATE INDEX IF NOT EXISTS idx_acp_linked_reservations_session
                ON acp_linked_capacity_reservations(session_id)
                WHERE session_id IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_sessions_linked_branch
                ON sessions(user_id, linked_run_id, linked_branch_id)
                WHERE linked_run_id IS NOT NULL;
            """,
        )

    @staticmethod
    def _upgrade_schema_v22(conn: sqlite3.Connection) -> None:
        _ensure_column(
            conn,
            "acp_linked_operation_receipts",
            "reconcile_attempts",
            "reconcile_attempts INTEGER NOT NULL DEFAULT 0",
        )
        _ensure_column(
            conn,
            "acp_linked_operation_receipts",
            "reconcile_error_code",
            "reconcile_error_code TEXT",
        )

    # ------------------------------------------------------------------
    # Row conversion
    # ------------------------------------------------------------------

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        """Convert a sqlite3.Row to a plain dict with deserialized fields."""
        d: dict[str, Any] = dict(row)
        for field in _BOOL_FIELDS:
            if field in d:
                d[field] = bool(d[field])
        for field in _JSON_LIST_FIELDS:
            if field in d and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    d[field] = []
        for field in _JSON_OBJECT_FIELDS:
            if field in d and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    d[field] = None
        return d

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    def register_session(
        self,
        session_id: str,
        user_id: int,
        agent_type: str = "custom",
        name: str = "",
        cwd: str = "",
        tags: list[str] | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
        scope_snapshot_id: str | None = None,
        sandbox_session_id: str | None = None,
        sandbox_run_id: str | None = None,
        policy_snapshot_version: str | None = None,
        policy_snapshot_fingerprint: str | None = None,
        policy_snapshot_refreshed_at: str | None = None,
        policy_summary: dict[str, Any] | None = None,
        policy_provenance_summary: dict[str, Any] | None = None,
        policy_refresh_error: str | None = None,
        forked_from: str | None = None,
        needs_bootstrap: bool = False,
        model: str | None = None,
        token_budget: int | None = None,
        auto_terminate_at_budget: bool = False,
        *,
        enforce_quota: bool = False,
    ) -> dict[str, Any]:
        """Insert a new session record and return it as a dict."""
        conn = self._get_conn()
        now = _utcnow_iso()
        with conn:
            if enforce_quota:
                # The preflight count can change while a runner opens its session.
                conn.execute("BEGIN IMMEDIATE")
                quota_error = self.check_session_quota(user_id)
                if quota_error is not None:
                    raise SessionQuotaExceeded(quota_error)
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, agent_type, name, status, cwd,
                    created_at, last_activity_at,
                    tags, mcp_servers,
                    persona_id, workspace_id, workspace_group_id, scope_snapshot_id,
                    sandbox_session_id, sandbox_run_id,
                    policy_snapshot_version, policy_snapshot_fingerprint, policy_snapshot_refreshed_at,
                    policy_summary, policy_provenance_summary, policy_refresh_error,
                    forked_from, needs_bootstrap, model,
                    token_budget, auto_terminate_at_budget
                ) VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id, user_id, agent_type, name, cwd,
                    now, now,
                    json.dumps(tags or []),
                    json.dumps(mcp_servers or []),
                    persona_id, workspace_id, workspace_group_id, scope_snapshot_id,
                    sandbox_session_id, sandbox_run_id,
                    policy_snapshot_version,
                    policy_snapshot_fingerprint,
                    policy_snapshot_refreshed_at,
                    json.dumps(policy_summary) if policy_summary is not None else None,
                    json.dumps(policy_provenance_summary)
                    if policy_provenance_summary is not None
                    else None,
                    policy_refresh_error,
                    forked_from, int(needs_bootstrap),
                    model,
                    token_budget,
                    int(auto_terminate_at_budget),
                ),
            )
        return self.get_session(session_id)  # type: ignore[return-value]

    @contextmanager
    def _immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize with BEGIN IMMEDIATE when outermost, or nest via SAVEPOINT."""
        conn = self._get_conn()
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN IMMEDIATE")
        else:
            conn.execute("SAVEPOINT acp_session_operation")
        try:
            yield conn
            if started:
                conn.commit()
            else:
                conn.execute("RELEASE acp_session_operation")
        except BaseException:
            if conn.in_transaction:
                if started:
                    conn.rollback()
                else:
                    conn.execute("ROLLBACK TO acp_session_operation")
                    conn.execute("RELEASE acp_session_operation")
            raise

    @staticmethod
    def _has_macro_origin_in_conn(
        conn: sqlite3.Connection,
        session_id: str,
        *,
        max_nodes: int = 1024,
    ) -> bool:
        """Return True if session_id or any bounded ancestor carries durable macro origin."""
        if not isinstance(session_id, str) or not session_id.strip():
            return False
        seen: set[str] = set()
        pending: list[str] = [session_id]
        visited = 0
        while pending:
            if visited >= max_nodes:
                return True
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            visited += 1
            row = conn.execute(
                """
                SELECT linked_run_id, linked_root_session_id, forked_from, ancestry_chain_json
                FROM sessions
                WHERE session_id = ?
                """,
                (current,),
            ).fetchone()
            if row is None:
                # Ancestor row may already be purged; check durable linked provenance tables.
                receipt_hit = conn.execute(
                    "SELECT 1 FROM acp_linked_operation_receipts WHERE session_id = ? LIMIT 1",
                    (current,),
                ).fetchone()
                if receipt_hit is not None:
                    return True
                fence_hit = conn.execute(
                    "SELECT 1 FROM acp_linked_branch_fences WHERE latest_session_id = ? OR root_session_id = ? LIMIT 1",
                    (current, current),
                ).fetchone()
                if fence_hit is not None:
                    return True
                continue
            if row["linked_run_id"] is not None or row["linked_root_session_id"] is not None:
                return True
            parent = row["forked_from"]
            if isinstance(parent, str) and parent.strip() and parent not in seen:
                pending.append(parent)
            raw_chain = row["ancestry_chain_json"]
            chain: Any = raw_chain
            if isinstance(raw_chain, str):
                try:
                    chain = json.loads(raw_chain)
                except (json.JSONDecodeError, TypeError):
                    chain = None
            if isinstance(chain, list):
                for anc in chain:
                    if isinstance(anc, str) and anc.strip() and anc not in seen:
                        pending.append(anc)
        return False

    def has_macro_origin(self, session_id: str) -> bool:
        """Return True when a session or its lineage originates from a chat macro run."""
        if not isinstance(session_id, str) or not session_id.strip():
            return False
        return self._has_macro_origin_in_conn(self._get_conn(), session_id)

    @staticmethod
    def _resolve_macro_origin_branch_in_conn(
        conn: sqlite3.Connection,
        session_id: str,
        *,
        max_nodes: int = 1024,
    ) -> tuple[int, str, str] | None:
        """Walk macro lineage/provenance tables to recover (user_id, run_id, branch_id), if available."""
        if not isinstance(session_id, str) or not session_id.strip():
            return None
        seen: set[str] = set()
        pending: list[str] = [session_id]
        visited = 0
        while pending:
            if visited >= max_nodes:
                return None
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            visited += 1
            row = conn.execute(
                """
                SELECT user_id, linked_run_id, linked_branch_id, linked_root_session_id,
                       forked_from, ancestry_chain_json
                FROM sessions
                WHERE session_id = ?
                """,
                (current,),
            ).fetchone()
            if row is None:
                receipt_row = conn.execute(
                    """
                    SELECT user_id, run_id, branch_id
                    FROM acp_linked_operation_receipts
                    WHERE session_id = ?
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    (current,),
                ).fetchone()
                if receipt_row is not None:
                    return (int(receipt_row["user_id"]), str(receipt_row["run_id"]), str(receipt_row["branch_id"]))
                fence_row = conn.execute(
                    """
                    SELECT user_id, run_id, branch_id
                    FROM acp_linked_branch_fences
                    WHERE latest_session_id = ? OR root_session_id = ?
                    LIMIT 1
                    """,
                    (current, current),
                ).fetchone()
                if fence_row is not None:
                    return (int(fence_row["user_id"]), str(fence_row["run_id"]), str(fence_row["branch_id"]))
                continue
            if row["linked_run_id"] is not None and row["linked_branch_id"] is not None:
                return (int(row["user_id"]), str(row["linked_run_id"]), str(row["linked_branch_id"]))
            root_id = row["linked_root_session_id"]
            if isinstance(root_id, str) and root_id.strip() and root_id not in seen:
                pending.append(root_id)
            parent = row["forked_from"]
            if isinstance(parent, str) and parent.strip() and parent not in seen:
                pending.append(parent)
            raw_chain = row["ancestry_chain_json"]
            chain: Any = raw_chain
            if isinstance(raw_chain, str):
                try:
                    chain = json.loads(raw_chain)
                except (json.JSONDecodeError, TypeError):
                    chain = None
            if isinstance(chain, list):
                for anc in chain:
                    if isinstance(anc, str) and anc.strip() and anc not in seen:
                        pending.append(anc)
        return None

    @classmethod
    def _is_row_macro_expired(
        cls,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        now: datetime,
        retention_seconds: int,
    ) -> bool:
        """Return True when a row has macro origin and is marked or age-expired."""
        sid = str(row["session_id"])
        is_macro = row["linked_run_id"] is not None or cls._has_macro_origin_in_conn(conn, sid)
        if not is_macro:
            return False
        if row["linked_history_status"] == "expired":
            return True
        _, expired = _linked_anchor_expired_seconds(
            row["linked_conversation_activity_at"],
            row["created_at"],
            now=now,
            retention_seconds=retention_seconds,
        )
        return expired

    def apply_macro_expiry_projection(
        self,
        rows: list[dict[str, Any]],
        *,
        now: datetime,
        retention_seconds: int,
    ) -> list[dict[str, Any]]:
        """Annotate macro origin without N+1 on unlinked rows and project expired metadata."""
        if not rows:
            return rows
        conn = self._get_conn()
        for row in rows:
            sid = str(row.get("session_id") or "")
            has_origin = bool(
                row.get("has_macro_origin")
                or row.get("linked_run_id")
                or row.get("linked_root_session_id")
            )
            if not has_origin and sid and (row.get("forked_from") or row.get("ancestry_chain_json")):
                has_origin = self._has_macro_origin_in_conn(conn, sid)
            row["has_macro_origin"] = has_origin
            if not has_origin:
                continue
            if row.get("linked_history_status") == "expired":
                row["message_count"] = 0
                continue
            _, expired = _linked_anchor_expired_seconds(
                row.get("linked_conversation_activity_at"),
                row.get("created_at"),
                now=now,
                retention_seconds=retention_seconds,
            )
            if expired:
                row["linked_history_status"] = "expired"
                row["message_count"] = 0
        return rows

    def read_session_with_messages(
        self,
        session_id: str,
        *,
        now: datetime,
        retention_seconds: int,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool]:
        """Read session metadata and messages serialized against purge, suppressing expired linked content."""
        with self._immediate_transaction() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row is None:
                return None, [], False
            expired = self._is_row_macro_expired(conn, row, now=now, retention_seconds=retention_seconds)
            data = self._row_to_dict(row)
            if expired:
                data["linked_history_status"] = "expired"
                return data, [], True
            msg_rows = conn.execute(
                "SELECT role, content, timestamp, raw_data FROM session_messages "
                "WHERE session_id = ? ORDER BY message_index",
                (session_id,),
            ).fetchall()
            return data, [_message_dict(msg_row) for msg_row in msg_rows], False

    def list_sessions_with_messages_guarded(
        self,
        session_ids: list[str],
        *,
        now: datetime,
        retention_seconds: int,
        chunk_size: int = 500,
    ) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
        """Batch-load messages serialized against purge while omitting expired macro-linked payloads."""
        if not session_ids:
            return {}, set()
        grouped: dict[str, list[dict[str, Any]]] = {sid: [] for sid in session_ids}
        expired_ids: set[str] = set()
        unique_ids = list(grouped)
        safe_chunk_size = max(1, int(chunk_size))
        session_sql = """
            SELECT session_id, created_at, linked_run_id, linked_conversation_activity_at, linked_history_status
            FROM sessions
            WHERE session_id IN (SELECT value FROM json_each(?))
        """
        msg_sql = """
            SELECT session_id, role, content, timestamp, raw_data
            FROM session_messages
            WHERE session_id IN (SELECT value FROM json_each(?))
            ORDER BY session_id, message_index
        """
        with self._immediate_transaction() as conn:
            for start in range(0, len(unique_ids), safe_chunk_size):
                chunk = unique_ids[start:start + safe_chunk_size]
                allowed: list[str] = []
                with closing(conn.execute(session_sql, (json.dumps(chunk),))) as sess_rows:
                    for sess_row in sess_rows:
                        sid = str(sess_row["session_id"])
                        if self._is_row_macro_expired(conn, sess_row, now=now, retention_seconds=retention_seconds):
                            expired_ids.add(sid)
                        else:
                            allowed.append(sid)
                if not allowed:
                    continue
                with closing(conn.execute(msg_sql, (json.dumps(allowed),))) as msg_rows:
                    for msg_row in msg_rows:
                        message = _message_dict(msg_row)
                        grouped[message.pop("session_id")].append(message)
        return grouped, expired_ids

    def update_policy_snapshot_state(
        self,
        session_id: str,
        *,
        policy_snapshot_version: str | None,
        policy_snapshot_fingerprint: str | None,
        policy_snapshot_refreshed_at: str | None,
        policy_summary: dict[str, Any] | None,
        policy_provenance_summary: dict[str, Any] | None,
        policy_refresh_error: str | None,
    ) -> None:
        """Update persisted ACP policy snapshot metadata for a session."""
        conn = self._get_conn()
        conn.execute(
            """
            UPDATE sessions
            SET policy_snapshot_version = ?,
                policy_snapshot_fingerprint = ?,
                policy_snapshot_refreshed_at = ?,
                policy_summary = ?,
                policy_provenance_summary = ?,
                policy_refresh_error = ?,
                last_activity_at = CASE WHEN linked_run_id IS NULL THEN ? ELSE last_activity_at END
            WHERE session_id = ?
            """,
            (
                policy_snapshot_version,
                policy_snapshot_fingerprint,
                policy_snapshot_refreshed_at,
                json.dumps(policy_summary) if policy_summary is not None else None,
                json.dumps(policy_provenance_summary)
                if policy_provenance_summary is not None
                else None,
                policy_refresh_error,
                _utcnow_iso(),
                session_id,
            ),
        )
        conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a single session by ID, or None if not found."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def close_session(self, session_id: str) -> None:
        """Mark a session as closed."""
        self.set_session_status(session_id, "closed")

    def set_session_status(self, session_id: str, status: str) -> None:
        """Update the status of a session."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE sessions SET status = ?, "
            "last_activity_at = CASE WHEN linked_run_id IS NULL THEN ? ELSE last_activity_at END "
            "WHERE session_id = ?",
            (status, _utcnow_iso(), session_id),
        )
        conn.commit()

    def update_activity(self, session_id: str) -> None:
        """Touch the last_activity_at timestamp for ordinary unlinked sessions."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE session_id = ? AND linked_run_id IS NULL",
            (_utcnow_iso(), session_id),
        )
        conn.commit()

    def set_bootstrap_ready(self, session_id: str, ready: bool) -> None:
        """Set the bootstrap_ready flag for a session."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE sessions SET bootstrap_ready = ? WHERE session_id = ?",
                (int(ready), session_id),
            )

    def clear_needs_bootstrap(self, session_id: str) -> None:
        """Clear the needs_bootstrap flag and update activity timestamp for unlinked sessions."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE sessions SET needs_bootstrap = 0, "
            "last_activity_at = CASE WHEN linked_run_id IS NULL THEN ? ELSE last_activity_at END "
            "WHERE session_id = ?",
            (_utcnow_iso(), session_id),
        )
        conn.commit()

    def delete_session(self, session_id: str) -> bool:
        """Delete a session. Returns True if a row was actually removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM sessions WHERE session_id = ?", (session_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    def list_sessions(
        self,
        *,
        user_id: int | None = None,
        status: str | None = None,
        agent_type: str | None = None,
        workspace_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List sessions with optional filters. Returns (rows, total_count)."""
        conn = self._get_conn()
        where_clauses: list[str] = []
        filter_params: list[Any] = []
        for column, value in (
            ("user_id", user_id),
            ("status", status),
            ("agent_type", agent_type),
            ("workspace_id", workspace_id),
        ):
            if value is None:
                continue
            where_clauses.append(f"{column} = ?")
            filter_params.append(value)
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        # Safe dynamic SQL: column names are fixed above; values remain bound parameters.
        count_query = f"SELECT COUNT(*) FROM sessions{where_sql}"  # nosec B608
        rows_query = f"SELECT * FROM sessions{where_sql} ORDER BY created_at DESC, session_id ASC LIMIT ? OFFSET ?"  # nosec B608

        count_row = conn.execute(count_query, filter_params).fetchone()
        total = count_row[0] if count_row else 0

        rows = conn.execute(
            rows_query,
            filter_params + [limit, offset],
        ).fetchall()

        return [self._row_to_dict(r) for r in rows], total

    def list_sessions_since(
        self,
        *,
        since_iso: str,
        limit: int = 1000,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List sessions created or active at or after an ISO timestamp."""
        conn = self._get_conn()
        count_row = conn.execute(
            "SELECT COUNT(*) FROM sessions "
            "WHERE (created_at >= ? OR COALESCE(last_activity_at, '') >= ?)",
            (since_iso, since_iso),
        ).fetchone()
        total = count_row[0] if count_row else 0
        rows = conn.execute(
            "SELECT * FROM sessions "
            "WHERE (created_at >= ? OR COALESCE(last_activity_at, '') >= ?) "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (since_iso, since_iso, limit, offset),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows], total

    def aggregate_metrics_by_agent(self) -> list[dict[str, Any]]:
        """Aggregate session metrics grouped by agent_type.

        Returns a list of dicts sorted by total_tokens descending, each with:
        agent_type, session_count, active_sessions, total_prompt_tokens,
        total_completion_tokens, total_tokens, total_messages, last_used_at.
        """
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT
                agent_type,
                COUNT(*)                                       AS session_count,
                SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_sessions,
                COALESCE(SUM(prompt_tokens), 0)                AS total_prompt_tokens,
                COALESCE(SUM(completion_tokens), 0)            AS total_completion_tokens,
                COALESCE(SUM(total_tokens), 0)                 AS total_tokens,
                COALESCE(SUM(message_count), 0)                AS total_messages,
                MAX(COALESCE(last_activity_at, created_at))    AS last_used_at
            FROM sessions
            GROUP BY agent_type
            ORDER BY total_tokens DESC
            """
        ).fetchall()
        return [
            {
                "agent_type": r["agent_type"],
                "session_count": r["session_count"],
                "active_sessions": r["active_sessions"],
                "total_prompt_tokens": r["total_prompt_tokens"],
                "total_completion_tokens": r["total_completion_tokens"],
                "total_tokens": r["total_tokens"],
                "total_messages": r["total_messages"],
                "last_used_at": r["last_used_at"],
            }
            for r in rows
        ]

    def get_session_cost_data(self) -> list[dict[str, Any]]:
        """Return per-session (agent_type, model, prompt_tokens, completion_tokens).

        Used by the service layer to compute estimated costs using the
        pricing catalog (which lives outside the DB module).
        """
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT agent_type, model, prompt_tokens, completion_tokens FROM sessions"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_agent_usage_stats(self, *, since_iso: str, by_model: bool = False) -> list[dict[str, Any]]:
        """Aggregate per-agent token usage for sessions created on or after *since_iso*."""
        conn = self._get_conn()
        query = (
            "SELECT "
            "  agent_type, CASE WHEN :by_model THEN model END AS cost_model, "
            "  MAX(total_tokens != prompt_tokens + completion_tokens) AS incomplete_tokens, "
            "  COUNT(*) AS invocation_count, "
            "  COALESCE(SUM(total_tokens), 0) AS total_tokens, "
            "  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens, "
            "  COALESCE(SUM(completion_tokens), 0) AS completion_tokens, "
            "  SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_count, "
            "  CASE WHEN COUNT(*) > 0 "
            "    THEN CAST(COALESCE(SUM(total_tokens), 0) AS REAL) / COUNT(*) "
            "    ELSE 0 "
            "  END AS avg_tokens_per_session "
            "FROM sessions "
            "WHERE created_at >= :since "
            "GROUP BY agent_type, cost_model "
            "ORDER BY total_tokens DESC"
        )
        rows = conn.execute(query, {"since": since_iso, "by_model": by_model}).fetchall()
        result = [dict(row) for row in rows]
        if not by_model:
            for row in result:
                del row["cost_model"], row["incomplete_tokens"]
        return result

    # ------------------------------------------------------------------
    # Run history queries (date-filtered)
    # ------------------------------------------------------------------

    def list_runs(
        self,
        *,
        user_id: int | None = None,
        status: str | None = None,
        agent_type: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Query session records with optional filters including date range.

        Returns ``(rows, total_count)`` where each row is a deserialized dict.
        """
        conn = self._get_conn()
        clauses: list[str] = []
        params: list[Any] = []

        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if agent_type is not None:
            clauses.append("agent_type = ?")
            params.append(agent_type)
        if from_date is not None:
            clauses.append("created_at >= ?")
            params.append(from_date)
        if to_date is not None:
            clauses.append("created_at <= ?")
            params.append(to_date)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

        count_row = conn.execute(
            f"SELECT COUNT(*) FROM sessions{where}", params,
        ).fetchone()
        total = count_row[0] if count_row else 0

        rows = conn.execute(
            f"SELECT * FROM sessions{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()

        return [self._row_to_dict(r) for r in rows], total

    def aggregate_runs(
        self,
        *,
        user_id: int | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate token usage and session counts with optional filters.

        Returns a summary dict with total_sessions, prompt_tokens,
        completion_tokens, total_tokens, and per-session cost data for the
        service layer to compute estimated costs.
        """
        conn = self._get_conn()
        clauses: list[str] = []
        params: list[Any] = []

        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if from_date is not None:
            clauses.append("created_at >= ?")
            params.append(from_date)
        if to_date is not None:
            clauses.append("created_at <= ?")
            params.append(to_date)

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

        row = conn.execute(
            f"SELECT "
            f"  COUNT(*) AS total_sessions, "
            f"  COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens, "
            f"  COALESCE(SUM(completion_tokens), 0) AS completion_tokens, "
            f"  COALESCE(SUM(total_tokens), 0) AS total_tokens "
            f"FROM sessions{where}",
            params,
        ).fetchone()

        result: dict[str, Any] = {
            "total_sessions": row["total_sessions"] if row else 0,
            "prompt_tokens": row["prompt_tokens"] if row else 0,
            "completion_tokens": row["completion_tokens"] if row else 0,
            "total_tokens": row["total_tokens"] if row else 0,
        }

        # Also return per-session cost data so the service layer can compute costs
        cost_rows = conn.execute(
            f"SELECT model, prompt_tokens, completion_tokens FROM sessions{where}",
            params,
        ).fetchall()
        result["_cost_rows"] = [dict(r) for r in cost_rows]

        return result

    # ------------------------------------------------------------------
    # Text normalization (local helper — no external imports)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_text_content(value: Any) -> str | None:
        """Extract plain text from various content representations.

        Handles:
        - str: return stripped (or None if empty)
        - list: join text parts from content block lists
        - dict with type in (text, input_text, output_text): return text field
        - dict with content/text keys: recurse
        """
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    t = item.get("type", "")
                    if t in ("text", "input_text", "output_text"):
                        txt = item.get("text", "")
                        if txt:
                            parts.append(str(txt))
                    else:
                        # Try content/text keys
                        for key in ("content", "text"):
                            if key in item:
                                resolved = ACPSessionsDB._normalize_text_content(item[key])
                                if resolved:
                                    parts.append(resolved)
                                break
            return "\n".join(parts) if parts else None
        if isinstance(value, dict):
            d = value
            t = d.get("type", "")
            if t in ("text", "input_text", "output_text"):
                txt = d.get("text", "")
                return str(txt).strip() if txt else None
            for key in ("content", "text", "message", "output", "detail", "value"):
                resolved = ACPSessionsDB._normalize_text_content(d.get(key))
                if resolved:
                    return resolved
            return None
        return None

    # ------------------------------------------------------------------
    # Message recording
    # ------------------------------------------------------------------

    @classmethod
    def select_assistant_text(cls, result: dict[str, Any], assistant_text: str | None = None) -> str:
        """Choose legacy final content first, then exact captured native text."""
        final_text = cls._normalize_text_content(result.get("content"))
        if final_text:
            return final_text
        return assistant_text if isinstance(assistant_text, str) else ""

    def record_prompt(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
        result: dict[str, Any],
        *, assistant_text: str | None = None,
    ) -> dict[str, Any] | None:
        """Record a prompt+response exchange and update token counters.

        Returns a dict with prompt_tokens, completion_tokens, total_tokens
        for this exchange, or None if the session does not exist.
        """
        conn = self._get_conn()
        session = self.get_session(session_id)
        if session is None:
            return None

        now = _utcnow_iso()

        # Use BEGIN IMMEDIATE to serialize writers, preventing
        # concurrent MAX(message_index) from picking duplicate indices.
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Determine current max message_index for this session
            row = conn.execute(
                "SELECT COALESCE(MAX(message_index), -1) FROM session_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_idx: int = row[0] + 1 if row else 0

            inserted = 0
            # Insert user messages from prompt
            for msg in prompt:
                role = msg.get("role", "user")
                content = self._normalize_text_content(msg.get("content")) or ""
                conn.execute(
                    "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, next_idx, role, content, now, json.dumps(msg)),
                )
                next_idx += 1
                inserted += 1

            # Insert assistant response
            assistant_text = self.select_assistant_text(result, assistant_text)
            conn.execute(
                "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, next_idx, "assistant", assistant_text, now, json.dumps(result)),
            )
            inserted += 1

            # Extract token usage
            p_tokens, c_tokens, t_tokens = _reported_usage(result)
            _add_daily_usage(conn, session_id, now[:10], p_tokens, c_tokens, t_tokens)

            # Update session counters
            conn.execute(
                """
                UPDATE sessions SET
                    message_count = message_count + ?,
                    prompt_tokens = prompt_tokens + ?,
                    completion_tokens = completion_tokens + ?,
                    total_tokens = total_tokens + ?,
                    last_activity_at = ?
                WHERE session_id = ?
                """,
                (inserted, p_tokens, c_tokens, t_tokens, now, session_id),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        return {
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": t_tokens,
        }

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return messages for a session ordered by message_index."""
        conn = self._get_conn()
        sql = (
            "SELECT role, content, timestamp, raw_data FROM session_messages"
            " WHERE session_id = ? ORDER BY message_index"
        )
        params: list[Any] = [session_id]
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)

        with closing(conn.execute(sql, params)) as rows:
            return [_message_dict(row) for row in rows]

    def get_messages_for_sessions(
        self,
        session_ids: list[str],
        *,
        chunk_size: int = 500,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return ordered messages grouped by session ID for multiple sessions."""
        if not session_ids:
            return {}

        grouped: dict[str, list[dict[str, Any]]] = {
            session_id: [] for session_id in session_ids
        }
        unique_ids = list(grouped)
        safe_chunk_size = max(1, int(chunk_size))
        sql = """
            SELECT session_id, role, content, timestamp, raw_data
            FROM session_messages
            WHERE session_id IN (SELECT value FROM json_each(?))
            ORDER BY session_id, message_index
        """
        # All batches share a read snapshot, including when an export spans a heartbeat or prompt.
        with self._transaction() as conn:
            for start in range(0, len(unique_ids), safe_chunk_size):
                chunk = unique_ids[start:start + safe_chunk_size]
                with closing(conn.execute(sql, (json.dumps(chunk),))) as rows:
                    for row in rows:
                        message = _message_dict(row)
                        grouped[message.pop("session_id")].append(message)
        return grouped

    def update_token_usage(
        self,
        session_id: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Directly increment token counters for a session."""
        total = prompt_tokens + completion_tokens
        now = _utcnow_iso()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE sessions SET
                    prompt_tokens = prompt_tokens + ?,
                    completion_tokens = completion_tokens + ?,
                    total_tokens = total_tokens + ?,
                    last_activity_at = CASE WHEN linked_run_id IS NULL THEN ? ELSE last_activity_at END
                WHERE session_id = ?
                """,
                (prompt_tokens, completion_tokens, total, now, session_id),
            )
            if cursor.rowcount:
                _add_daily_usage(conn, session_id, now[:10], prompt_tokens, completion_tokens, total)

    def get_realtime_stats(self) -> dict[str, Any]:
        """Read active sessions and today's UTC usage in one SQLite snapshot."""
        row = self._get_conn().execute(
            """SELECT (SELECT count(*) FROM sessions WHERE status = 'active') AS active_sessions,
                      coalesce(sum(prompt), 0) AS prompt, coalesce(sum(completion), 0) AS completion,
                      coalesce(sum(total), 0) AS total
               FROM session_daily_usage WHERE usage_day = ?""", (_utcnow_iso()[:10],),
        ).fetchone()
        return {"active_sessions": row["active_sessions"],
                "tokens_today": {name: row[name] for name in ("prompt", "completion", "total")}}

    def update_session_budget(
        self,
        session_id: str,
        token_budget: int | None,
        auto_terminate_at_budget: bool,
    ) -> bool:
        """Update token budget settings for a session.

        Returns True if the session was found and updated.
        """
        conn = self._get_conn()
        cursor = conn.execute(
            """
            UPDATE sessions
            SET token_budget = ?,
                auto_terminate_at_budget = ?,
                last_activity_at = CASE WHEN linked_run_id IS NULL THEN ? ELSE last_activity_at END
            WHERE session_id = ?
            """,
            (
                token_budget,
                int(auto_terminate_at_budget),
                _utcnow_iso(),
                session_id,
            ),
        )
        conn.commit()
        return cursor.rowcount > 0

    @staticmethod
    def _count_active_runtime_slots(
        conn: sqlite3.Connection,
        user_id: int | None = None,
        *,
        exclude_session_id: str | None = None,
    ) -> int:
        """Count active ordinary sessions, unreleased linked reservations, and unreserved linked sessions once each."""
        if user_id is None:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM sessions WHERE status = 'active' AND linked_run_id IS NULL)
                    + (SELECT COALESCE(SUM(runtime_slots), 0)
                       FROM acp_linked_capacity_reservations
                       WHERE runtime_released = 0)
                    + (SELECT COUNT(*)
                       FROM sessions s
                       WHERE s.status = 'active' AND s.linked_run_id IS NOT NULL
                         AND (? IS NULL OR s.session_id != ?)
                         AND NOT EXISTS (
                             SELECT 1 FROM acp_linked_capacity_reservations r
                             WHERE r.runtime_slots > 0
                               AND r.runtime_released = 0
                               AND (
                                   r.session_id = s.session_id
                                   OR (
                                       r.session_id IS NULL
                                       AND EXISTS (
                                           SELECT 1
                                           FROM acp_linked_operation_receipts o
                                           WHERE o.receipt_id = r.receipt_id
                                             AND o.user_id = s.user_id
                                             AND o.run_id = s.linked_run_id
                                             AND o.branch_id = s.linked_branch_id
                                             AND o.generation = s.linked_generation
                                       )
                                   )
                               )
                         ))
                """,
                (exclude_session_id, exclude_session_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM sessions
                     WHERE user_id = ? AND status = 'active' AND linked_run_id IS NULL)
                    + (SELECT COALESCE(SUM(runtime_slots), 0)
                       FROM acp_linked_capacity_reservations
                       WHERE user_id = ? AND runtime_released = 0)
                    + (SELECT COUNT(*)
                       FROM sessions s
                       WHERE s.user_id = ? AND s.status = 'active' AND s.linked_run_id IS NOT NULL
                         AND (? IS NULL OR s.session_id != ?)
                         AND NOT EXISTS (
                             SELECT 1 FROM acp_linked_capacity_reservations r
                             WHERE r.runtime_slots > 0
                               AND r.runtime_released = 0
                               AND (
                                   r.session_id = s.session_id
                                   OR (
                                       r.session_id IS NULL
                                       AND EXISTS (
                                           SELECT 1
                                           FROM acp_linked_operation_receipts o
                                           WHERE o.receipt_id = r.receipt_id
                                             AND o.user_id = s.user_id
                                             AND o.run_id = s.linked_run_id
                                             AND o.branch_id = s.linked_branch_id
                                             AND o.generation = s.linked_generation
                                       )
                                   )
                               )
                         ))
                """,
                (user_id, user_id, user_id, exclude_session_id, exclude_session_id),
            ).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _mark_linked_stop_intent(
        conn: sqlite3.Connection,
        session_id: str,
        reason: str,
        now_iso: str,
    ) -> bool:
        """Record durable stop intent for a linked session and mark active receipts stopping."""
        cursor = conn.execute(
            """
            UPDATE sessions
            SET linked_stop_intent_at = COALESCE(linked_stop_intent_at, ?),
                linked_stop_reason = COALESCE(linked_stop_reason, ?)
            WHERE session_id = ? AND linked_run_id IS NOT NULL
            """,
            (now_iso, reason, session_id),
        )
        if cursor.rowcount != 1:
            return False
        linked = conn.execute(
            """
            SELECT user_id, linked_run_id, linked_branch_id, linked_generation
            FROM sessions
            WHERE session_id = ? AND linked_run_id IS NOT NULL
            """,
            (session_id,),
        ).fetchone()
        if linked is not None:
            conn.execute(
                """
                UPDATE acp_linked_operation_receipts
                SET runtime_state = 'stopping', updated_at = ?
                WHERE runtime_state IN ('creating', 'active')
                  AND kind IN ('create', 'reopen')
                  AND (
                      session_id = ?
                      OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                  )
                """,
                (
                    now_iso,
                    session_id,
                    linked["user_id"],
                    linked["linked_run_id"],
                    linked["linked_branch_id"],
                    linked["linked_generation"],
                ),
            )
        return True

    def check_budget_and_terminate(self, session_id: str) -> bool:
        """Check if a session has exceeded its token budget.

        If auto_terminate_at_budget is enabled and total_tokens >= token_budget,
        ordinary sessions are closed with budget_exhausted = 1 while linked
        sessions record stop intent and remain active until verified stop.

        Returns True if the session was terminated or marked for stop due to
        budget exhaustion.
        """
        conn = self._get_conn()
        started = not conn.in_transaction
        if started:
            conn.execute("BEGIN IMMEDIATE")
        else:
            conn.execute("SAVEPOINT acp_session_operation")
        try:
            row = conn.execute(
                "SELECT total_tokens, token_budget, auto_terminate_at_budget, status, linked_run_id "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if (
                row is None
                or row["token_budget"] is None
                or not row["auto_terminate_at_budget"]
                or row["status"] != "active"
                or row["total_tokens"] < row["token_budget"]
            ):
                terminated = False
            else:
                now = _utcnow_iso()
                if row["linked_run_id"] is not None:
                    conn.execute(
                        "UPDATE sessions SET budget_exhausted = 1 WHERE session_id = ?",
                        (session_id,),
                    )
                    self._mark_linked_stop_intent(conn, session_id, "budget_exhausted", now)
                else:
                    conn.execute(
                        "UPDATE sessions SET status = 'closed', budget_exhausted = 1, "
                        "last_activity_at = ? WHERE session_id = ?",
                        (now, session_id),
                    )
                terminated = True
            if started:
                conn.commit()
            else:
                conn.execute("RELEASE acp_session_operation")
        except BaseException:
            if conn.in_transaction:
                if started:
                    conn.rollback()
                else:
                    conn.execute("ROLLBACK TO acp_session_operation")
                    conn.execute("RELEASE acp_session_operation")
            raise
        if not terminated:
            return False
        if row["linked_run_id"] is not None:
            logger.info(
                "Linked ACP session {} marked for stop: token budget exhausted ({}/{})",
                session_id,
                row["total_tokens"],
                row["token_budget"],
            )
        else:
            logger.info(
                "ACP session {} auto-terminated: token budget exhausted ({}/{})",
                session_id,
                row["total_tokens"],
                row["token_budget"],
            )
        return True

    # ------------------------------------------------------------------
    # Fork
    # ------------------------------------------------------------------

    def fork_session(
        self,
        source_session_id: str,
        new_session_id: str,
        message_index: int,
        user_id: int,
        name: str | None = None,
    ) -> dict[str, Any] | None:
        """Fork a session, copying messages up to *message_index* (inclusive).

        Returns the new session dict, or None if the source does not exist
        or is not owned by *user_id*.
        """
        with self.fork_session_transaction(
            source_session_id, new_session_id, message_index, user_id, name,
        ) as child:
            return child

    @contextmanager
    def fork_session_transaction(
        self,
        source_session_id: str,
        new_session_id: str,
        message_index: int,
        user_id: int,
        name: str | None = None,
    ) -> Iterator[dict[str, Any] | None]:
        """Keep the child uncommitted while the caller loads its transcript and sets readiness."""
        now = _utcnow_iso()
        with self._immediate_transaction() as conn:
            source_row = conn.execute(
                "SELECT user_id FROM sessions WHERE session_id = ?",
                (source_session_id,),
            ).fetchone()
            if source_row is None or int(source_row["user_id"]) != int(user_id):
                yield None
                return
            if self._has_macro_origin_in_conn(conn, source_session_id):
                from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

                raise LinkedACPError("linked_session_fork_unsupported")
            child = conn.execute(
                """
                INSERT INTO sessions (
                    session_id, user_id, agent_type, name, cwd, created_at, last_activity_at,
                    tags, mcp_servers, persona_id, workspace_id, workspace_group_id,
                    scope_snapshot_id, forked_from, needs_bootstrap, model
                )
                SELECT ?, user_id, agent_type, COALESCE(?, name), cwd, ?, ?,
                       tags, mcp_servers, persona_id, workspace_id, workspace_group_id,
                       scope_snapshot_id, session_id, 1, model
                FROM sessions WHERE session_id = ? AND user_id = ?
                """,
                (new_session_id, name or None, now, now, source_session_id, user_id),
            )
            if not child.rowcount:
                yield None
                return

            copied = conn.execute(
                """
                INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data)
                SELECT ?, message_index, role, content, timestamp, raw_data
                FROM session_messages WHERE session_id = ? AND message_index <= ?
                ORDER BY message_index
                """,
                (new_session_id, source_session_id, message_index),
            )
            conn.execute(
                "UPDATE sessions SET message_count = ? WHERE session_id = ?",
                (copied.rowcount, new_session_id),
            )
            yield self.get_session(new_session_id)

    def get_fork_lineage(
        self,
        session_id: str,
        *,
        max_depth: int = 50,
    ) -> list[str]:
        """Walk the forked_from chain and return ancestor IDs (oldest first)."""
        conn = self._get_conn()
        ancestors: list[str] = []
        seen: set[str] = {session_id}
        current = session_id

        for _ in range(max_depth):
            row = conn.execute(
                "SELECT forked_from FROM sessions WHERE session_id = ?",
                (current,),
            ).fetchone()
            if row is None or row["forked_from"] is None:
                break
            parent = row["forked_from"]
            if parent in seen:
                break  # cycle guard
            seen.add(parent)
            ancestors.append(parent)
            current = parent

        ancestors.reverse()
        return ancestors

    # ------------------------------------------------------------------
    # Quota configuration
    # ------------------------------------------------------------------

    def configure_quotas(
        self,
        *,
        max_concurrent_per_user: int = 5,
        max_tokens_per_session: int = 1_000_000,
        session_ttl_seconds: int = 86400,
        max_session_duration_seconds: int = 14400,
    ) -> None:
        """Store quota limits as instance attributes (from server config)."""
        self._max_concurrent_per_user = max_concurrent_per_user
        self._max_tokens_per_session = max_tokens_per_session
        self._session_ttl_seconds = session_ttl_seconds
        self._max_session_duration_seconds = max_session_duration_seconds

    def check_session_quota(self, user_id: int) -> dict[str, Any] | None:
        """Check if user has reached the concurrent session limit.

        Returns an error dict if quota exceeded, None otherwise.
        """
        limit = getattr(self, "_max_concurrent_per_user", 5)
        conn = self._get_conn()
        count = self._count_active_runtime_slots(conn, user_id)
        if count >= limit:
            return {
                "code": "quota_exceeded",
                "message": f"Max concurrent sessions ({limit}) exceeded",
                "current": count,
                "limit": limit,
            }
        return None

    def check_token_quota(self, session_id: str) -> dict[str, Any] | None:
        """Check if session has exceeded the token limit.

        Returns an error dict if quota exceeded, None if under limit
        or session not found.
        """
        limit = getattr(self, "_max_tokens_per_session", 1_000_000)
        conn = self._get_conn()
        row = conn.execute(
            "SELECT total_tokens FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        if row[0] >= limit:
            return {
                "code": "token_quota_exceeded",
                "message": f"Session token limit ({limit}) exceeded",
                "current": row[0],
                "limit": limit,
            }
        return None

    def get_quota_status(
        self, user_id: int, session_id: str | None = None
    ) -> dict[str, Any]:
        """Return current quota usage stats."""
        conn = self._get_conn()
        concurrent_limit = getattr(self, "_max_concurrent_per_user", 5)
        active_count = self._count_active_runtime_slots(conn, user_id)

        result: dict[str, Any] = {
            "concurrent_sessions": {
                "current": active_count,
                "limit": concurrent_limit,
            },
        }

        if session_id is not None:
            token_limit = getattr(self, "_max_tokens_per_session", 1_000_000)
            sess_row = conn.execute(
                "SELECT total_tokens FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            total = sess_row[0] if sess_row else 0
            result["session_tokens"] = {
                "current": total,
                "limit": token_limit,
            }

        return result

    def evict_expired_sessions(self) -> int:
        """Close active sessions that have exceeded TTL (since last activity)
        or max duration (since creation).

        Returns the number of sessions evicted.
        """
        ttl = getattr(self, "_session_ttl_seconds", 86400)
        max_dur = getattr(self, "_max_session_duration_seconds", 14400)
        now_iso = _utcnow_iso()

        with self._transaction() as conn:
            # Keep ordinary eviction and linked stop-intent marking in a single UPDATE
            # so ordinary sweeps execute no extra SELECT or UPDATE statements.
            params = {
                "now": now_iso,
                "creation_window": f"{-min(ttl, max_dur)} seconds",
                "idle_window": f"{-ttl} seconds",
                "ttl": ttl,
                "max_duration": max_dur,
            }
            affected_rows = conn.execute(
                """
                UPDATE sessions
                SET status = CASE WHEN linked_run_id IS NULL THEN 'closed' ELSE status END,
                    last_activity_at = CASE WHEN linked_run_id IS NULL THEN :now ELSE last_activity_at END,
                    linked_stop_intent_at = CASE
                        WHEN linked_run_id IS NOT NULL THEN COALESCE(linked_stop_intent_at, :now)
                        ELSE linked_stop_intent_at
                    END,
                    linked_stop_reason = CASE
                        WHEN linked_run_id IS NOT NULL THEN COALESCE(
                            linked_stop_reason,
                            CASE
                                WHEN acp_session_duration_expired(created_at, :now, :max_duration)
                                THEN 'max_duration_exceeded'
                                ELSE 'ttl_expired'
                            END
                        )
                        ELSE linked_stop_reason
                    END
                WHERE status = 'active'
                  AND (
                      (
                          linked_run_id IS NULL
                          AND (COALESCE(julianday(created_at) <= julianday(:now, :creation_window), 1)
                               OR COALESCE(julianday(last_activity_at) <= julianday(:now, :idle_window), 1))
                          AND acp_session_expired(created_at, last_activity_at, :now, :ttl, :max_duration)
                      )
                      OR (
                          linked_run_id IS NOT NULL
                          AND COALESCE(julianday(created_at) <= julianday(:now, :creation_window), 1)
                          AND acp_linked_session_expired(
                              created_at,
                              linked_conversation_activity_at,
                              last_activity_at,
                              :now,
                              :ttl,
                              :max_duration
                          )
                          AND (
                              linked_stop_intent_at IS NULL
                              OR EXISTS (
                                  SELECT 1 FROM acp_linked_operation_receipts r
                                  WHERE r.runtime_state IN ('creating', 'active')
                                    AND r.kind IN ('create', 'reopen')
                                    AND (
                                        r.session_id = sessions.session_id
                                        OR (
                                            r.user_id = sessions.user_id
                                            AND r.run_id = sessions.linked_run_id
                                            AND r.branch_id = sessions.linked_branch_id
                                            AND r.generation = sessions.linked_generation
                                        )
                                    )
                              )
                          )
                      )
                  )
                RETURNING session_id, user_id, linked_run_id, linked_branch_id, linked_generation
                """,
                params,
            ).fetchall()
            linked_rows = [row for row in affected_rows if row["linked_run_id"] is not None]
            for row in linked_rows:
                conn.execute(
                    """
                    UPDATE acp_linked_operation_receipts
                    SET runtime_state = 'stopping', updated_at = ?
                    WHERE runtime_state IN ('creating', 'active')
                      AND kind IN ('create', 'reopen')
                      AND (
                          session_id = ?
                          OR (user_id = ? AND run_id = ? AND branch_id = ? AND generation = ?)
                      )
                    """,
                    (
                        now_iso,
                        row["session_id"],
                        row["user_id"],
                        row["linked_run_id"],
                        row["linked_branch_id"],
                        row["linked_generation"],
                    ),
                )
        ordinary_closed = len(affected_rows) - len(linked_rows)
        linked_marked = len(linked_rows)
        total = len(affected_rows)
        if total:
            logger.info(
                "Evicted {} expired ACP sessions ({} ordinary closed, {} linked marked for stop)",
                total,
                ordinary_closed,
                linked_marked,
            )
        return total

    def list_linked_sessions_pending_stop(self, limit: int = 100) -> list[tuple[str, str]]:
        """Return (session_id, reason) for active linked sessions carrying durable stop intent."""
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            return []
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT session_id, COALESCE(linked_stop_reason, 'ttl_expired') AS reason
            FROM sessions
            WHERE status = 'active'
              AND linked_run_id IS NOT NULL
              AND linked_stop_intent_at IS NOT NULL
            ORDER BY linked_stop_intent_at ASC, session_id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [(str(row["session_id"]), str(row["reason"])) for row in rows]

    def purge_retained_sessions(
        self,
        *,
        retention_days: int,
        now: datetime | None = None,
    ) -> int:
        """Hard-delete closed/error sessions older than the retention window.

        Session messages are deleted through the session table's cascade
        relationship. Active sessions are never hard-deleted by retention; TTL
        eviction must close them first.
        """
        try:
            retention_days_int = int(retention_days)
        except (TypeError, ValueError):
            retention_days_int = 30
        if retention_days_int < 0:
            return 0

        now_dt = now or datetime.now(timezone.utc)
        cutoff = now_dt - timedelta(days=retention_days_int)
        cutoff_iso = cutoff.isoformat()
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                """
                DELETE FROM sessions
                WHERE status IN ('closed', 'error')
                  AND linked_run_id IS NULL
                  AND COALESCE(last_activity_at, created_at) < ?
                """,
                (cutoff_iso,),
            )
        deleted = cursor.rowcount
        if deleted:
            logger.info(
                "Purged {} retained ACP sessions (retention={}d)",
                deleted,
                retention_days_int,
            )
        return deleted

    # ------------------------------------------------------------------
    # Agent Registry CRUD
    # ------------------------------------------------------------------

    def save_agent_entry(self, entry_dict: dict[str, Any]) -> dict[str, Any]:
        """Insert or replace an agent registry entry. Returns the saved entry."""
        conn = self._get_conn()
        now = _utcnow_iso()
        agent_type = entry_dict.get("agent_type", "")
        name = entry_dict.get("name", "")
        description = entry_dict.get("description", "")
        command = entry_dict.get("command", "")
        args = entry_dict.get("args", "[]")
        env = entry_dict.get("env", "{}")
        requires_api_key = entry_dict.get("requires_api_key")
        is_default = int(entry_dict.get("is_default", 0))
        install_instructions = entry_dict.get("install_instructions", "[]")
        docs_url = entry_dict.get("docs_url")
        mcp_orchestration = entry_dict.get("mcp_orchestration", "agent_driven")
        mcp_entry_tool = entry_dict.get("mcp_entry_tool", "execute")
        mcp_structured_response = int(bool(entry_dict.get("mcp_structured_response", 0)))
        mcp_llm_provider = entry_dict.get("mcp_llm_provider")
        mcp_llm_model = entry_dict.get("mcp_llm_model")
        mcp_max_iterations = int(entry_dict.get("mcp_max_iterations", 20))
        mcp_refresh_tools = int(bool(entry_dict.get("mcp_refresh_tools", 0)))
        entrypoint_strategy = entry_dict.get("entrypoint_strategy", "documented_candidate")
        if str(entrypoint_strategy) == "adapter_acp":
            entrypoint_strategy = "external_acp_adapter"
        acp_command = entry_dict.get("acp_command", "")
        acp_args = entry_dict.get("acp_args", "[]")
        adapter_source = entry_dict.get("adapter_source")
        adapter_package = entry_dict.get("adapter_package")
        adapter_version = entry_dict.get("adapter_version")
        adapter_version_policy = entry_dict.get("adapter_version_policy") or "unknown"
        adapter_install_source = entry_dict.get("adapter_install_source") or "unknown"
        adapter_docs_url = entry_dict.get("adapter_docs_url")
        certification_blocker = entry_dict.get("certification_blocker")
        credential_policy = entry_dict.get("credential_policy") or "unknown"
        runtime_backend = entry_dict.get("runtime_backend") or "acp_downstream"
        source = entry_dict.get("source", "api")

        conn.execute(
            """
            INSERT INTO agent_registry (
                agent_type, name, description, command, args, env,
                requires_api_key, is_default, install_instructions, docs_url,
                mcp_orchestration, mcp_entry_tool, mcp_structured_response,
                mcp_llm_provider, mcp_llm_model, mcp_max_iterations, mcp_refresh_tools,
                entrypoint_strategy, acp_command, acp_args,
                adapter_source, adapter_package, adapter_version,
                adapter_version_policy, adapter_install_source,
                adapter_docs_url, certification_blocker,
                credential_policy, runtime_backend,
                source, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_type) DO UPDATE SET
                name = excluded.name,
                description = excluded.description,
                command = excluded.command,
                args = excluded.args,
                env = excluded.env,
                requires_api_key = excluded.requires_api_key,
                is_default = excluded.is_default,
                install_instructions = excluded.install_instructions,
                docs_url = excluded.docs_url,
                mcp_orchestration = excluded.mcp_orchestration,
                mcp_entry_tool = excluded.mcp_entry_tool,
                mcp_structured_response = excluded.mcp_structured_response,
                mcp_llm_provider = excluded.mcp_llm_provider,
                mcp_llm_model = excluded.mcp_llm_model,
                mcp_max_iterations = excluded.mcp_max_iterations,
                mcp_refresh_tools = excluded.mcp_refresh_tools,
                entrypoint_strategy = excluded.entrypoint_strategy,
                acp_command = excluded.acp_command,
                acp_args = excluded.acp_args,
                adapter_source = excluded.adapter_source,
                adapter_package = excluded.adapter_package,
                adapter_version = excluded.adapter_version,
                adapter_version_policy = excluded.adapter_version_policy,
                adapter_install_source = excluded.adapter_install_source,
                adapter_docs_url = excluded.adapter_docs_url,
                certification_blocker = excluded.certification_blocker,
                credential_policy = excluded.credential_policy,
                runtime_backend = excluded.runtime_backend,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (
                agent_type, name, description, command, args, env,
                requires_api_key, is_default, install_instructions, docs_url,
                mcp_orchestration, mcp_entry_tool, mcp_structured_response,
                mcp_llm_provider, mcp_llm_model, mcp_max_iterations, mcp_refresh_tools,
                entrypoint_strategy, acp_command, acp_args,
                adapter_source, adapter_package, adapter_version,
                adapter_version_policy, adapter_install_source,
                adapter_docs_url, certification_blocker,
                credential_policy, runtime_backend,
                source, now, now,
            ),
        )
        conn.commit()
        return self.get_agent_entry(agent_type)  # type: ignore[return-value]

    def delete_agent_entry(self, agent_type: str) -> bool:
        """Delete an agent entry. Returns True if a row was removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM agent_registry WHERE agent_type = ?", (agent_type,)
        )
        conn.commit()
        return cursor.rowcount > 0

    def list_agent_entries(self, source: str | None = None) -> list[dict[str, Any]]:
        """List agent entries, optionally filtered by source."""
        conn = self._get_conn()
        if source is not None:
            rows = conn.execute(
                "SELECT * FROM agent_registry WHERE source = ? ORDER BY name",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM agent_registry ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_agent_entry(self, agent_type: str) -> dict[str, Any] | None:
        """Fetch a single agent entry by type, or None."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM agent_registry WHERE agent_type = ?", (agent_type,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    # ------------------------------------------------------------------
    # Health History
    # ------------------------------------------------------------------

    def record_health_check(
        self,
        agent_type: str,
        health: str,
        consecutive_failures: int = 0,
        details: str = "{}",
    ) -> None:
        """Record a health check result."""
        conn = self._get_conn()
        conn.execute(
            """INSERT INTO agent_health_history
               (agent_type, health, consecutive_failures, details, checked_at)
               VALUES (?, ?, ?, ?, ?)""",
            (agent_type, health, consecutive_failures, details, _utcnow_iso()),
        )
        conn.commit()

    def get_health_history(
        self,
        agent_type: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Get recent health check history for an agent."""
        conn = self._get_conn()
        rows = conn.execute(
            """SELECT * FROM agent_health_history
               WHERE agent_type = ? ORDER BY checked_at DESC LIMIT ?""",
            (agent_type, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Admin editor agent configurations (separate from the runtime registry)
    # ------------------------------------------------------------------

    @staticmethod
    def _admin_agent_config(row: sqlite3.Row) -> dict[str, Any]:
        """Restore JSON settings along with their database-owned identity and timestamps."""
        return {
            **json.loads(row["settings"]),
            "id": row["id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_admin_agent_config(self, settings: dict[str, Any], created_at: str) -> int:
        """Allocate a stable ID in the shared database and persist the entire configuration."""
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO admin_agent_configs (settings, created_at) VALUES (?, ?)",
                (json.dumps(settings), created_at),
            )
            if cursor.lastrowid is None:
                raise sqlite3.DatabaseError("Insert did not return a row ID")
            return cursor.lastrowid

    def get_admin_agent_config(self, config_id: int) -> dict[str, Any] | None:
        """Fetch one editor configuration with its original settings."""
        row = self._get_conn().execute("SELECT * FROM admin_agent_configs WHERE id = ?", (config_id,)).fetchone()
        return self._admin_agent_config(row) if row is not None else None

    def update_admin_agent_config(self, config_id: int, changes: dict[str, Any]) -> dict[str, Any] | None:
        """Atomically replace supplied top-level settings, including explicit JSON nulls."""
        now = _utcnow_iso()
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE admin_agent_configs SET settings = json_set(settings, ?, json(?)), updated_at = ? WHERE id = ?",
                [(f"$.{key}", json.dumps(value), now, config_id) for key, value in changes.items()],
            )
            return self.get_admin_agent_config(config_id)

    def delete_admin_agent_config(self, config_id: int) -> bool:
        """Remove an editor configuration without touching runtime registry entries."""
        with self._transaction() as conn:
            return conn.execute("DELETE FROM admin_agent_configs WHERE id = ?", (config_id,)).rowcount > 0

    def list_admin_agent_configs(
        self, org_id: int | None, team_id: int | None, enabled_only: bool,
    ) -> list[dict[str, Any]]:
        """Return configurations visible to the requested scope, including unscoped defaults."""
        rows = self._get_conn().execute(
            """SELECT * FROM admin_agent_configs
               WHERE (? IS NULL OR json_extract(settings, '$.org_id') IS NULL OR json_extract(settings, '$.org_id') = ?)
                 AND (? IS NULL OR json_extract(settings, '$.team_id') IS NULL OR json_extract(settings, '$.team_id') = ?)
                 AND (NOT ? OR COALESCE(json_extract(settings, '$.enabled'), 1))
               ORDER BY id""",
            (org_id, org_id, team_id, team_id, enabled_only),
        )
        return [self._admin_agent_config(row) for row in rows]

    # ------------------------------------------------------------------
    # Permission Policy CRUD
    # ------------------------------------------------------------------

    def create_permission_policy(
        self,
        name: str,
        rules_json: str,
        priority: int = 0,
        description: str = "",
        org_id: str | None = None,
        team_id: str | None = None,
    ) -> int:
        """Insert a permission policy. Returns the new row ID."""
        conn = self._get_conn()
        now = _utcnow_iso()
        cursor = conn.execute(
            """
            INSERT INTO permission_policies
                (name, description, rules_json, org_id, team_id, priority,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (name, description, rules_json, org_id, team_id, priority, now, now),
        )
        conn.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    def get_permission_policy(self, policy_id: int) -> dict[str, Any] | None:
        """Fetch a single policy by ID, or None."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM permission_policies WHERE id = ?", (policy_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_permission_policies(self) -> list[dict[str, Any]]:
        """List all policies ordered by priority DESC, then name ASC."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM permission_policies ORDER BY priority DESC, name ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def update_permission_policy(self, policy_id: int, **kwargs: Any) -> bool:
        """Update fields on a permission policy.

        Accepted kwargs: name, description, rules_json, org_id, team_id, priority.
        Returns True if the row was found and updated.
        """
        allowed = {"name", "description", "rules_json", "org_id", "team_id", "priority"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return False
        updates["updated_at"] = _utcnow_iso()
        set_clause = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [policy_id]
        conn = self._get_conn()
        cursor = conn.execute(
            f"UPDATE permission_policies SET {set_clause} WHERE id = ?",
            values,
        )
        conn.commit()
        return cursor.rowcount > 0

    def delete_permission_policy(self, policy_id: int) -> bool:
        """Delete a policy by ID. Returns True if a row was removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM permission_policies WHERE id = ?", (policy_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    def resolve_permission_tier(self, tool_name: str) -> str | None:
        """Query all policies, match tool_name against rules using fnmatch.

        Returns the tier from the highest-priority matching rule, or None
        if no rule matches.
        """
        policies = self.list_permission_policies()
        best_priority = -1
        best_tier: str | None = None
        for pol in policies:
            priority = pol.get("priority", 0)
            raw = pol.get("rules_json", "[]")
            try:
                rules = json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError):
                continue
            for rule in rules:
                pattern = rule.get("tool_pattern", "")
                tier = rule.get("tier", "")
                if _fnmatch.fnmatch(tool_name.lower(), pattern.lower()):
                    if priority > best_priority:
                        best_priority = priority
                        best_tier = tier
        return best_tier

    # ------------------------------------------------------------------
    # Permission Decision CRUD
    # ------------------------------------------------------------------

    def insert_permission_decision(
        self,
        id: str,
        user_id: int,
        tool_pattern: str,
        decision: str,
        scope: str = "session",
        session_id: str | None = None,
        persona_id: str | None = None,
        reason: str | None = None,
        expires_at: str | None = None,
    ) -> None:
        """Insert a persisted permission decision."""
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO permission_decisions
                (id, user_id, tool_pattern, decision, scope,
                 session_id, persona_id, created_at, expires_at, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id, user_id, tool_pattern, decision, scope,
                session_id, persona_id, _utcnow_iso(), expires_at, reason,
            ),
        )
        conn.commit()

    def list_permission_decisions(
        self,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """List permission decisions, optionally filtered by user_id."""
        conn = self._get_conn()
        if user_id is not None:
            rows = conn.execute(
                "SELECT * FROM permission_decisions WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM permission_decisions ORDER BY created_at DESC"
            ).fetchall()
        now_iso = _utcnow_iso()
        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            # Skip expired decisions
            if d.get("expires_at") and d["expires_at"] < now_iso:
                continue
            results.append(d)
        return results

    def check_permission_decision(
        self,
        user_id: int,
        tool_name: str,
        session_id: str | None = None,
    ) -> str | None:
        """Find a matching persisted decision for user_id + tool_name.

        Returns ``'allow'`` or ``'deny'`` if a matching non-expired decision
        exists, otherwise ``None``.  Global scope is checked first, then
        session scope (if *session_id* is provided).
        """
        decisions = self.list_permission_decisions(user_id=user_id)
        for d in decisions:
            if not _fnmatch.fnmatch(tool_name, d["tool_pattern"]):
                continue
            if d["scope"] == "global":
                return d["decision"]
            if d["scope"] == "session" and d.get("session_id") == session_id:
                return d["decision"]
        return None

    def delete_permission_decision(self, decision_id: str) -> bool:
        """Delete a permission decision by ID. Returns True if a row was removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM permission_decisions WHERE id = ?", (decision_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    def get_permission_decision(self, decision_id: str) -> dict[str, Any] | None:
        """Fetch a single permission decision by ID, or None."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM permission_decisions WHERE id = ?", (decision_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    # ------------------------------------------------------------------
    # Webhook trigger CRUD
    # ------------------------------------------------------------------

    def claim_webhook_delivery(
        self,
        trigger_id: str,
        delivery_hash: str,
        *,
        max_per_minute: int,
        now: float | None = None,
    ) -> WebhookAdmission:
        """Serialize duplicate checks and admission without holding a lock across submission."""
        with self._transaction() as conn:
            # Write first to serialize readers on other connections, even if nothing expired.
            current = time.time() if now is None else now
            conn.execute("DELETE FROM webhook_deliveries WHERE expires_at <= ?", (current,))
            cutoff = current - _WEBHOOK_WINDOW_SECONDS
            row = conn.execute(
                "SELECT * FROM webhook_deliveries WHERE trigger_id = ? AND delivery_hash = ?",
                (trigger_id, delivery_hash),
            ).fetchone()
            if row and row["task_id"] is not None:
                return WebhookAdmission("accepted", task_id=row["task_id"])
            if row and row["admitted_at"] > cutoff:
                if row["claim_id"] is not None:
                    return WebhookAdmission("pending")
                # A known failure retries in the same rate slot, even at a limit of one.
            else:
                count = conn.execute(
                    "SELECT COUNT(*) FROM webhook_deliveries WHERE trigger_id = ? AND admitted_at > ?",
                    (trigger_id, cutoff),
                ).fetchone()[0]
                if count >= max_per_minute:
                    return WebhookAdmission("limited")

            handoff_key = row["handoff_key"] if row else f"acp-webhook:{uuid.uuid4().hex}"
            claim_id = uuid.uuid4().hex
            conn.execute(
                """
                INSERT INTO webhook_deliveries
                    (trigger_id, delivery_hash, handoff_key, claim_id, admitted_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(trigger_id, delivery_hash) DO UPDATE SET
                    claim_id = excluded.claim_id,
                    admitted_at = excluded.admitted_at,
                    expires_at = excluded.expires_at
                """,
                (trigger_id, delivery_hash, handoff_key, claim_id, current, current + _WEBHOOK_RECEIPT_SECONDS),
            )
            return WebhookAdmission("claimed", handoff_key=handoff_key, claim_id=claim_id)

    def finish_webhook_delivery(
        self, claim: WebhookAdmission, *, task_id: str | None, now: float | None = None,
    ) -> bool:
        """Record acceptance or release a failed claim, retaining its retry key."""
        current = time.time() if now is None else now
        with self._transaction() as conn:
            updated = conn.execute(
                """
                UPDATE webhook_deliveries SET task_id = ?, claim_id = NULL, expires_at = ?
                WHERE handoff_key = ? AND claim_id = ?
                """,
                (task_id, current + _WEBHOOK_RECEIPT_SECONDS, claim.handoff_key, claim.claim_id),
            )
            return updated.rowcount == 1

    def create_webhook_trigger(
        self,
        trigger_id: str,
        name: str,
        source_type: str,
        secret_encrypted: str,
        owner_user_id: int,
        agent_config_json: str = "{}",
        prompt_template: str = "",
        enabled: bool = True,
    ) -> None:
        """Insert a new webhook trigger row."""
        conn = self._get_conn()
        now = _utcnow_iso()
        conn.execute(
            """
            INSERT INTO webhook_triggers
                (id, name, source_type, secret_encrypted, owner_user_id,
                 agent_config_json, prompt_template, enabled,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trigger_id,
                name,
                source_type,
                secret_encrypted,
                owner_user_id,
                agent_config_json,
                prompt_template,
                1 if enabled else 0,
                now,
                now,
            ),
        )
        conn.commit()

    def list_webhook_triggers(self, owner_user_id: int) -> list[dict[str, Any]]:
        """Return all webhook triggers owned by *owner_user_id*."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM webhook_triggers WHERE owner_user_id = ? ORDER BY created_at DESC",
            (owner_user_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_webhook_trigger(self, trigger_id: str) -> dict[str, Any] | None:
        """Return a single webhook trigger by id, or ``None``."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM webhook_triggers WHERE id = ?", (trigger_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    _WEBHOOK_TRIGGER_UPDATABLE_COLS = frozenset({
        "name", "source_type", "secret_encrypted", "agent_config_json",
        "prompt_template", "enabled", "updated_at",
    })

    def update_webhook_trigger(self, trigger_id: str, updates: dict[str, Any]) -> bool:
        """Update fields of a webhook trigger. Returns True if a row was modified."""
        if not updates:
            return False
        for k in updates:
            if k not in self._WEBHOOK_TRIGGER_UPDATABLE_COLS:
                raise ValueError(f"Cannot update column: {k!r}")
        conn = self._get_conn()
        updates["updated_at"] = _utcnow_iso()
        set_clauses = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [trigger_id]
        cursor = conn.execute(
            f"UPDATE webhook_triggers SET {set_clauses} WHERE id = ?",
            values,
        )
        conn.commit()
        return cursor.rowcount > 0

    def delete_webhook_trigger(self, trigger_id: str) -> bool:
        """Delete a webhook trigger. Returns True if a row was removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM webhook_triggers WHERE id = ?", (trigger_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Config Template CRUD
    # ------------------------------------------------------------------

    def create_config_template(
        self,
        name: str,
        description: str = "",
        scope: str = "system",
        scope_id: str | None = None,
        base_template_id: int | None = None,
        schema_version: str = "1",
        config_json: str = "{}",
    ) -> int:
        """Insert a new config template. Returns the new row ID."""
        now = _utcnow_iso()
        try:
            with self._transaction() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO config_templates
                        (name, description, scope, scope_id, base_template_id,
                         schema_version, config_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name, description, scope, scope_id, base_template_id,
                        schema_version, config_json, now, now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Config template already exists for this scope") from exc
        return cursor.lastrowid  # type: ignore[return-value]

    def get_config_template(self, template_id: int) -> dict[str, Any] | None:
        """Fetch a single config template by ID, or None."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM config_templates WHERE id = ?", (template_id,)
        ).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_config_templates(
        self,
        *,
        scope: str | None = None,
        scope_id: str | None = None,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        """List config templates with optional filters.

        Filters are AND-combined when provided.
        """
        conn = self._get_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if scope_id is not None:
            clauses.append("scope_id = ?")
            params.append(scope_id)
        if name is not None:
            clauses.append("name = ?")
            params.append(name)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM config_templates{where} ORDER BY id",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    _CONFIG_TEMPLATE_UPDATABLE_COLS = frozenset({
        "name", "description", "scope", "scope_id", "base_template_id",
        "schema_version", "config_json",
    })

    def update_config_template(self, template_id: int, **kwargs: Any) -> bool:
        """Update fields on a config template.

        Returns True if the row was found and updated.
        """
        updates = {k: v for k, v in kwargs.items() if k in self._CONFIG_TEMPLATE_UPDATABLE_COLS}
        if not updates:
            return False
        updates["updated_at"] = _utcnow_iso()
        set_clause = ", ".join(f"{col} = ?" for col in updates)
        values = list(updates.values()) + [template_id]
        try:
            with self._transaction() as conn:
                cursor = conn.execute(
                    f"UPDATE config_templates SET {set_clause} WHERE id = ?",  # nosec B608
                    values,
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Config template already exists for this scope") from exc
        return cursor.rowcount > 0

    def delete_config_template(self, template_id: int) -> bool:
        """Delete a config template by ID. Returns True if a row was removed."""
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM config_templates WHERE id = ?", (template_id,)
        )
        conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Durable Attempts & Pending Decisions (D5 / Horizon 3)
    # ------------------------------------------------------------------

    def record_session_attempt(
        self,
        *,
        attempt_id: str,
        session_id: str,
        generation: int,
        command_id: str | None = None,
        status: str = "running",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist an accepted ACP prompt attempt before downstream dispatch."""
        now = _utcnow_iso()
        conn = self._get_conn()
        if command_id:
            existing = conn.execute(
                "SELECT * FROM session_attempts WHERE session_id = ? AND command_id = ?",
                (session_id, command_id),
            ).fetchone()
            if existing is not None:
                return dict(existing)
        conn.execute(
            """
            INSERT INTO session_attempts (
                attempt_id, session_id, generation, command_id, status,
                started_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt_id,
                session_id,
                int(generation),
                command_id,
                status,
                now,
                json.dumps(metadata or {}, ensure_ascii=True),
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM session_attempts WHERE attempt_id = ?",
            (attempt_id,),
        ).fetchone()
        return dict(row) if row is not None else {
            "attempt_id": attempt_id,
            "session_id": session_id,
            "generation": int(generation),
            "command_id": command_id,
            "status": status,
            "started_at": now,
        }

    def settle_session_attempt(
        self,
        attempt_id: str,
        *,
        status: str,
        stop_reason: str | None = None,
    ) -> bool:
        """Record terminal settlement for a previously accepted attempt."""
        now = _utcnow_iso()
        conn = self._get_conn()
        cursor = conn.execute(
            """
            UPDATE session_attempts
               SET status = ?, stop_reason = ?, settled_at = ?
             WHERE attempt_id = ?
            """,
            (status, stop_reason, now, attempt_id),
        )
        conn.commit()
        return cursor.rowcount > 0

    def get_attempt_by_command_id(self, session_id: str, command_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM session_attempts WHERE session_id = ? AND command_id = ?",
            (session_id, command_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_latest_attempt(self, session_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM session_attempts WHERE session_id = ? ORDER BY generation DESC, started_at DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_session_attempts(self, session_id: str, limit: int = 25) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM session_attempts WHERE session_id = ? ORDER BY generation DESC, started_at DESC LIMIT ?",
            (session_id, max(1, int(limit))),
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_pending_decision(
        self,
        *,
        request_id: str,
        session_id: str,
        attempt_id: str | None,
        generation: int,
        decision_kind: str = "permission",
        tool_name: str | None = None,
        payload: dict[str, Any] | None = None,
        expires_at: str | None = None,
    ) -> None:
        now = _utcnow_iso()
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO session_pending_decisions (
                request_id, session_id, attempt_id, generation, decision_kind,
                tool_name, payload_json, status, expires_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            ON CONFLICT(request_id) DO UPDATE SET
                payload_json = excluded.payload_json,
                expires_at = excluded.expires_at,
                status = 'pending'
            """,
            (
                request_id,
                session_id,
                attempt_id,
                int(generation),
                decision_kind,
                tool_name,
                json.dumps(payload or {}, ensure_ascii=True, default=str),
                expires_at,
                now,
            ),
        )
        conn.commit()

    def resolve_pending_decision(self, request_id: str, *, status: str) -> bool:
        now = _utcnow_iso()
        conn = self._get_conn()
        cursor = conn.execute(
            """
            UPDATE session_pending_decisions
               SET status = ?, resolved_at = ?
             WHERE request_id = ?
            """,
            (status, now, request_id),
        )
        conn.commit()
        return cursor.rowcount > 0

    def list_pending_decisions(self, session_id: str) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM session_pending_decisions WHERE session_id = ? AND status = 'pending' ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            try:
                item["payload"] = json.loads(item.get("payload_json") or "{}")
            except json.JSONDecodeError:
                item["payload"] = {}
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the thread-local connection."""
        conn: sqlite3.Connection | None = getattr(self._conn_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            self._conn_local.conn = None
