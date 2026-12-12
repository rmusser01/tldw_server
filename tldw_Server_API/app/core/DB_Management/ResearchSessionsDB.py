"""Persistence for deep research sessions, checkpoints, and artifacts."""

from __future__ import annotations

import json
import sqlite3
import stat
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Callable

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.Research.handoff_authority import (
    ResearchHandoffRejected,
    decode_original_research_chat,
    read_original_research_chat,
)
from tldw_Server_API.app.core.Research.phase_dispatch import read_phase_dispatch

_UNSET = object()
_RESEARCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_sessions (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    phase TEXT NOT NULL,
    query TEXT NOT NULL,
    source_policy TEXT NOT NULL,
    autonomy_mode TEXT NOT NULL,
    limits_json TEXT NOT NULL DEFAULT '{}',
    provider_overrides_json TEXT NOT NULL DEFAULT '{}',
    phase_dispatch_json TEXT NOT NULL DEFAULT '{}',
    follow_up_json TEXT NOT NULL DEFAULT '{}',
    control_state TEXT NOT NULL DEFAULT 'running',
    progress_percent REAL,
    progress_message TEXT,
    active_job_id TEXT,
    latest_checkpoint_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS research_checkpoints (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    checkpoint_type TEXT NOT NULL,
    status TEXT NOT NULL,
    resolution TEXT,
    proposed_payload TEXT NOT NULL DEFAULT '{}',
    user_patch_payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_artifacts (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    artifact_name TEXT NOT NULL,
    artifact_version INTEGER NOT NULL,
    storage_path TEXT NOT NULL,
    content_type TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    checksum TEXT NOT NULL,
    phase TEXT NOT NULL,
    job_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_run_events (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_payload_json TEXT NOT NULL,
    phase TEXT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE TABLE IF NOT EXISTS research_discovery_snapshots (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    query TEXT NOT NULL,
    request_json TEXT NOT NULL DEFAULT '{}',
    response_json TEXT NOT NULL DEFAULT '{}',
    effective_config_json TEXT NOT NULL DEFAULT '{}',
    catalog_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_chat_handoffs (
    session_id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    launch_message_id TEXT,
    handoff_status TEXT NOT NULL,
    delivered_chat_message_id TEXT,
    delivered_notification_id INTEGER,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    delivered_at TEXT,
    FOREIGN KEY(session_id) REFERENCES research_sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_research_sessions_owner
    ON research_sessions(owner_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_checkpoints_session
    ON research_checkpoints(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_artifacts_session
    ON research_artifacts(session_id, artifact_name, artifact_version DESC);
CREATE INDEX IF NOT EXISTS idx_research_run_events_owner_session
    ON research_run_events(owner_user_id, session_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_research_discovery_snapshots_owner_created
    ON research_discovery_snapshots(owner_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_research_discovery_snapshots_owner_expires
    ON research_discovery_snapshots(owner_user_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_research_chat_handoffs_owner_chat
    ON research_chat_handoffs(owner_user_id, chat_id, handoff_status);
"""
_RESEARCH_STATEMENTS = tuple(statement.strip() for statement in _RESEARCH_SCHEMA.split(";") if statement.strip())
_SESSION_TABLE = "research_sessions"
_HANDOFF_TABLE = "research_chat_handoffs"
_BASE_MARKER = "research_schema_version"
_HANDOFF_MARKER = "research_chat_handoff_schema"
_HANDOFF_CATALOG_ERROR = "research_handoff_catalog_invalid"
_BASE_ADDITIONS = (
    "CREATE TABLE IF NOT EXISTS research_schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)",
    "INSERT INTO research_schema_version (id, version) VALUES (1, 1)",
)
_WORKSPACE_LAUNCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_workspace_launches (
    owner_user_id TEXT NOT NULL,
    launch_id TEXT NOT NULL,
    request_digest TEXT NOT NULL CHECK(length(request_digest) = 64),
    session_id TEXT UNIQUE REFERENCES research_sessions(id) ON DELETE SET NULL,
    workspace_context_json TEXT CHECK(
        workspace_context_json IS NULL OR length(workspace_context_json) <= 65536
    ),
    PRIMARY KEY(owner_user_id, launch_id),
    CHECK(session_id IS NOT NULL OR workspace_context_json IS NULL)
)
"""
_SESSION_ADDITIONS = (
    "phase_dispatch_json",
    "provider_overrides_json",
    "follow_up_json",
    "control_state",
    "progress_percent",
    "progress_message",
)
# SQLite may expose an omitted BEFORE INSERT rowid as -1. An inherited
# protected row at -1 must also reject ambiguous inserts on that table.
_HANDOFF_ADDITIONS = (
    "ALTER TABLE research_chat_handoffs ADD COLUMN chat_admission_json TEXT",
    "ALTER TABLE research_chat_handoffs ADD COLUMN chat_subject_json TEXT",
    """
    CREATE TABLE research_chat_handoff_schema (
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        version INTEGER NOT NULL CHECK(version = 1)
    )
    """,
    "INSERT INTO research_chat_handoff_schema(singleton, version) VALUES (1, 1)",
    """
    CREATE TRIGGER research_handoff_insert_identity
    BEFORE INSERT ON research_chat_handoffs
    WHEN EXISTS (
        SELECT 1 FROM research_chat_handoffs WHERE session_id = NEW.session_id OR rowid = NEW.rowid
    )
    OR NOT EXISTS (
        SELECT 1 FROM research_sessions
        WHERE id = NEW.session_id AND owner_user_id = NEW.owner_user_id
    )
    BEGIN
        SELECT RAISE(ABORT, 'research_handoff_identity_invalid');
    END
    """,
    """
    CREATE TRIGGER research_handoff_update_identity
    BEFORE UPDATE ON research_chat_handoffs
    WHEN NEW.session_id IS NOT OLD.session_id
        OR NEW.rowid IS NOT OLD.rowid
        OR NEW.owner_user_id IS NOT OLD.owner_user_id
        OR NEW.chat_id IS NOT OLD.chat_id
        OR NEW.launch_message_id IS NOT OLD.launch_message_id
        OR NEW.chat_admission_json IS NOT OLD.chat_admission_json
        OR NEW.chat_subject_json IS NOT OLD.chat_subject_json
    BEGIN
        SELECT RAISE(ABORT, 'research_handoff_identity_immutable');
    END
    """,
    """
    CREATE TRIGGER research_session_handoff_identity
    BEFORE UPDATE ON research_sessions
    WHEN (NEW.id IS NOT OLD.id OR NEW.owner_user_id IS NOT OLD.owner_user_id OR NEW.rowid IS NOT OLD.rowid)
        AND EXISTS (
            SELECT 1 FROM research_chat_handoffs
            WHERE session_id IN (OLD.id, NEW.id)
                OR session_id = (SELECT id FROM research_sessions WHERE rowid = NEW.rowid)
        )
    BEGIN
        SELECT RAISE(ABORT, 'research_handoff_identity_immutable');
    END
    """,
    """
    CREATE TRIGGER research_session_handoff_replace_identity
    BEFORE INSERT ON research_sessions
    WHEN EXISTS (
        SELECT 1 FROM research_chat_handoffs
        WHERE session_id = NEW.id
            OR session_id = (SELECT id FROM research_sessions WHERE rowid = NEW.rowid)
    )
    BEGIN
        SELECT RAISE(ABORT, 'research_handoff_identity_immutable');
    END
    """,
)
_ResearchCatalog = dict[str, tuple[str, str, str]]


def _research_catalog(conn: sqlite3.Connection) -> _ResearchCatalog:
    """Read main catalog definitions without creating or repairing research data."""
    return {
        row[0]: (row[1], row[2], " ".join((row[3] or "").split()))
        for row in conn.execute(
            "SELECT name, type, tbl_name, sql FROM main.sqlite_master WHERE name NOT GLOB 'sqlite_*'"
        )
    }


@cache
def _reference_research_catalogs() -> tuple[_ResearchCatalog, _ResearchCatalog, _ResearchCatalog, _ResearchCatalog]:
    """Derive catalog checks from the same fixed DDL the migrations execute."""
    with closing(sqlite3.connect(":memory:")) as reference:
        for statement in _RESEARCH_STATEMENTS:
            reference.execute(statement)
        legacy = _research_catalog(reference)
        for statement in _BASE_ADDITIONS:
            reference.execute(statement)
        base = _research_catalog(reference)
        reference.execute(_WORKSPACE_LAUNCH_SCHEMA)
        launched = _research_catalog(reference)
        for statement in _HANDOFF_ADDITIONS:
            reference.execute(statement)
        return legacy, base, launched, _research_catalog(reference)


def _session_column_definitions(sql: str) -> tuple[str, ...]:
    """Read the deployed table declaration, which has simple comma-free column defaults."""
    table, separator, columns = sql.partition("(")
    if not separator or table.rstrip() != "CREATE TABLE research_sessions" or not columns.endswith(")"):
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    return tuple(part.strip() for part in columns[:-1].split(","))


def _require_research_catalog(
    conn: sqlite3.Connection,
    actual: _ResearchCatalog,
) -> int:
    """Qualify the catalog and return the installed Research schema version."""
    legacy, base, launched, current = _reference_research_catalogs()
    if (
        conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1
        or conn.execute("PRAGMA ignore_check_constraints").fetchone()[0] != 0
    ):
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    if any(row[0].casefold() in current for row in conn.execute("SELECT name FROM temp.sqlite_master")):
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    if not actual:
        return 0

    has_base = _BASE_MARKER in actual
    has_handoff = _HANDOFF_MARKER in actual
    version = 0
    if has_base:
        if actual[_BASE_MARKER] != base[_BASE_MARKER]:
            raise ValueError(_HANDOFF_CATALOG_ERROR)
        rows = conn.execute("SELECT id, version FROM research_schema_version").fetchall()
        if len(rows) != 1 or rows[0][0] != 1 or type(rows[0][1]) is not int:
            raise ValueError(_HANDOFF_CATALOG_ERROR)
        version = rows[0][1]
        if version not in (1, 2):
            raise RuntimeError(f"Unsupported research schema version {version}")
    if has_handoff and version != 2:
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    expected = current if has_handoff else (legacy, base, launched)[version]
    research_objects = {
        name
        for name, (_, table, _) in actual.items()
        if name.casefold().startswith(("research_", "idx_research_")) or table.casefold() in current
    }
    session_only = not has_base and research_objects == {_SESSION_TABLE}
    if not session_only and research_objects != expected.keys():
        raise ValueError(_HANDOFF_CATALOG_ERROR)

    for name in research_objects - {_SESSION_TABLE}:
        if actual[name] != expected[name]:
            raise ValueError(_HANDOFF_CATALOG_ERROR)
    if actual[_SESSION_TABLE][:2] != expected[_SESSION_TABLE][:2]:
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    session_columns = _session_column_definitions(actual[_SESSION_TABLE][2])
    canonical_columns = _session_column_definitions(expected[_SESSION_TABLE][2])
    additions = {
        definition.split()[0]: definition
        for definition in canonical_columns
        if definition.split()[0] in _SESSION_ADDITIONS
    }
    required_columns = tuple(definition for definition in canonical_columns if definition.split()[0] not in additions)
    canonical_shape = (
        set(session_columns) <= set(canonical_columns)
        and tuple(definition for definition in session_columns if definition.split()[0] not in additions)
        == required_columns
        and (not has_base or set(session_columns) == set(canonical_columns))
    )
    if canonical_shape and not has_base:
        # Only stock version 1 declared phase dispatch inline. Older stores appended it.
        original_columns = session_columns[: session_columns.index(required_columns[-1])]
        canonical_shape = additions["phase_dispatch_json"] not in original_columns
    # Stock restoration accepts a session-only table with exactly this nullable parent
    # shape. Only the six canonical ALTERs can accompany it in a marked database.
    restored_columns = tuple(
        definition if definition.startswith("owner_user_id ") else definition.split(" NOT NULL", 1)[0]
        for definition in required_columns
    )
    if has_base:
        restored_columns += tuple(additions[name] for name in _SESSION_ADDITIONS)
    restored_shape = (session_only or has_base) and session_columns == restored_columns
    if not (canonical_shape or restored_shape):
        raise ValueError(_HANDOFF_CATALOG_ERROR)

    if has_handoff and [
        tuple(row) for row in conn.execute("SELECT singleton, version FROM research_chat_handoff_schema")
    ] != [(1, 1)]:
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    if _HANDOFF_TABLE in actual and conn.execute("""
        SELECT 1
        FROM research_chat_handoffs AS h
        LEFT JOIN research_sessions AS s ON s.id = h.session_id
        WHERE s.id IS NULL OR s.owner_user_id IS NOT h.owner_user_id
        LIMIT 1
        """).fetchone():
        raise ValueError(_HANDOFF_CATALOG_ERROR)
    return version


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _parse_phase_dispatch_json(raw: Any) -> dict[str, Any]:
    """Never confuse corrupt dispatch authority with an empty legacy descriptor."""
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError) as error:
        raise ValueError("research_phase_dispatch_corrupt") from error
    if not isinstance(parsed, dict):
        raise ValueError("research_phase_dispatch_corrupt")
    return parsed


@dataclass(frozen=True)
class ResearchSessionRow:
    id: str
    owner_user_id: str
    status: str
    phase: str
    query: str
    source_policy: str
    autonomy_mode: str
    limits_json: dict[str, Any]
    provider_overrides_json: dict[str, Any]
    follow_up_json: dict[str, Any]
    control_state: str
    progress_percent: float | None
    progress_message: str | None
    active_job_id: str | None
    latest_checkpoint_id: str | None
    created_at: str
    updated_at: str
    completed_at: str | None
    chat_id: str | None = None
    phase_dispatch_json: dict[str, Any] = field(default_factory=dict)
    workspace_launch: dict[str, Any] | None = None


@dataclass(frozen=True)
class ResearchCheckpointRow:
    id: str
    session_id: str
    checkpoint_type: str
    status: str
    resolution: str | None
    proposed_payload: dict[str, Any]
    user_patch_payload: dict[str, Any]
    created_at: str
    resolved_at: str | None


@dataclass(frozen=True)
class ResearchArtifactRow:
    id: str
    session_id: str
    artifact_name: str
    artifact_version: int
    storage_path: str
    content_type: str
    byte_size: int
    checksum: str
    phase: str
    job_id: str | None
    created_at: str


@dataclass(frozen=True)
class ResearchRunEventRow:
    id: int
    session_id: str
    owner_user_id: str
    event_type: str
    event_payload: dict[str, Any]
    phase: str | None
    job_id: str | None
    created_at: str


@dataclass(frozen=True)
class ResearchDiscoverySnapshotRow:
    id: str
    owner_user_id: str
    query: str
    request_json: dict[str, Any]
    response_json: dict[str, Any]
    effective_config_json: dict[str, Any]
    catalog_version: str
    created_at: str
    expires_at: str


@dataclass(frozen=True)
class ResearchChatHandoffRow:
    session_id: str
    owner_user_id: str
    chat_id: str
    launch_message_id: str | None
    handoff_status: str
    delivered_chat_message_id: str | None
    delivered_notification_id: int | None
    last_error: str | None
    created_at: str
    updated_at: str
    delivered_at: str | None
    chat_admission_json: str | None = None
    chat_subject_json: str | None = None


@dataclass(frozen=True)
class ResearchChatLinkedRunRow:
    run_id: str
    query: str
    status: str
    phase: str
    control_state: str
    latest_checkpoint_id: str | None
    updated_at: str


class ResearchPhaseChangedError(ValueError):
    """A worker's captured phase no longer authorizes canonical publication."""

    retryable = False


class ResearchWorkspaceLaunchConflict(ValueError):
    """The same authenticated launch already has a different or deleted run."""


class ResearchSessionsDB:
    """SQLite-backed storage for research sessions and related metadata."""

    def __init__(self, db_path: str | Path, *, eager: bool = True):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._phase_writer: ResearchSessionRow | None = None
        self._phase_lease_check: Callable[[], None] | None = None
        if eager:
            # Direct constructors historically provision the file before returning.
            self._connect().close()

    @classmethod
    def for_user(cls, owner_user_id: str, *, db_path: str | Path | None = None) -> ResearchSessionsDB:
        """Resolve the owner path each time. The first real operation opens and validates it."""
        return cls(db_path or DatabasePaths.get_research_sessions_db_path(owner_user_id), eager=False)

    def bind_phase_writer(self, expected: ResearchSessionRow, lease_check: Callable[[], None]) -> None:
        """Bind one worker instance to its captured phase and externally owned Job lease."""
        self._phase_writer = expected
        self._phase_lease_check = lease_check

    def _assert_phase_writer(self, conn: sqlite3.Connection) -> None:
        expected = self._phase_writer
        if expected is None:
            return
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if self._phase_lease_check is None:
            raise ResearchPhaseChangedError("research_phase_lease_unbound")
        self._phase_lease_check()
        current = self._session_from_row(
            conn.execute(
                "SELECT * FROM research_sessions WHERE id = ?",
                (expected.id,),
            ).fetchone()
        )
        if (
            current is None
            or current.owner_user_id != expected.owner_user_id
            or current.phase != expected.phase
            or current.status != expected.status
            or current.active_job_id != expected.active_job_id
            or current.latest_checkpoint_id != expected.latest_checkpoint_id
            or current.phase_dispatch_json != expected.phase_dispatch_json
            or current.control_state not in {"running", "pause_requested"}
        ):
            raise ResearchPhaseChangedError("research_phase_changed")

    def assert_phase_writer(self) -> None:
        """Check before functional file work; the manifest write checks again under its lock."""
        if self._phase_writer is not None:
            with self._transaction() as conn:
                self._assert_phase_writer(conn)

    def _connect(self) -> sqlite3.Connection:
        """Return an initialized SQLite connection owned by the caller."""
        conn = sqlite3.connect(self.db_path)
        try:
            conn.row_factory = sqlite3.Row
            configure_sqlite_connection(conn)
            with conn:
                self._ensure_schema(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Commit or roll back before closing the operation's connection."""
        with closing(self._connect()) as conn, conn:
            yield conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        """Qualify warm reads and migrate known predecessors on the operation's connection."""
        conn.execute("BEGIN")
        catalog = _research_catalog(conn)
        if _HANDOFF_MARKER in catalog:
            _require_research_catalog(conn, catalog)
            return

        # End the read snapshot before taking the write lock and recheck after it.
        conn.rollback()
        conn.execute("BEGIN IMMEDIATE")
        catalog = _research_catalog(conn)
        version = _require_research_catalog(conn, catalog)
        if _HANDOFF_MARKER in catalog:
            return

        if version == 0:
            for statement in _RESEARCH_STATEMENTS:
                conn.execute(statement)
            columns = {row["name"] for row in conn.execute("PRAGMA main.table_info('research_sessions')")}
            legacy, _, _, _ = _reference_research_catalogs()
            definitions = {
                definition.split()[0]: definition
                for definition in _session_column_definitions(legacy[_SESSION_TABLE][2])
            }
            for name in _SESSION_ADDITIONS:
                if name not in columns:
                    definition = definitions[name]
                    conn.execute(f"ALTER TABLE research_sessions ADD COLUMN {definition}")
            for statement in _BASE_ADDITIONS:
                conn.execute(statement)
        if version < 2:
            conn.execute(_WORKSPACE_LAUNCH_SCHEMA)
            conn.execute("UPDATE research_schema_version SET version = 2 WHERE id = 1")
        for statement in _HANDOFF_ADDITIONS:
            conn.execute(statement)
        _require_research_catalog(conn, _research_catalog(conn))

    @staticmethod
    def _session_from_row(row: sqlite3.Row | None) -> ResearchSessionRow | None:
        if row is None:
            return None
        keys = set(row.keys())
        return ResearchSessionRow(
            id=str(row["id"]),
            owner_user_id=str(row["owner_user_id"]),
            status=str(row["status"]),
            phase=str(row["phase"]),
            query=str(row["query"]),
            source_policy=str(row["source_policy"]),
            autonomy_mode=str(row["autonomy_mode"]),
            limits_json=_parse_json_dict(row["limits_json"]),
            provider_overrides_json=(
                _parse_json_dict(row["provider_overrides_json"]) if "provider_overrides_json" in keys else {}
            ),
            follow_up_json=(_parse_json_dict(row["follow_up_json"]) if "follow_up_json" in keys else {}),
            phase_dispatch_json=_parse_phase_dispatch_json(row["phase_dispatch_json"])
            if "phase_dispatch_json" in keys
            else {},
            control_state=(
                str(row["control_state"]) if "control_state" in keys and row["control_state"] is not None else "running"
            ),
            progress_percent=(
                float(row["progress_percent"])
                if "progress_percent" in keys and row["progress_percent"] is not None
                else None
            ),
            progress_message=(
                str(row["progress_message"])
                if "progress_message" in keys and row["progress_message"] is not None
                else None
            ),
            active_job_id=str(row["active_job_id"]) if row["active_job_id"] else None,
            latest_checkpoint_id=str(row["latest_checkpoint_id"]) if row["latest_checkpoint_id"] else None,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=str(row["completed_at"]) if row["completed_at"] else None,
        )

    @staticmethod
    def _checkpoint_from_row(row: sqlite3.Row | None) -> ResearchCheckpointRow | None:
        if row is None:
            return None
        return ResearchCheckpointRow(
            id=str(row["id"]),
            session_id=str(row["session_id"]),
            checkpoint_type=str(row["checkpoint_type"]),
            status=str(row["status"]),
            resolution=str(row["resolution"]) if row["resolution"] else None,
            proposed_payload=_parse_json_dict(row["proposed_payload"]),
            user_patch_payload=_parse_json_dict(row["user_patch_payload"]),
            created_at=str(row["created_at"]),
            resolved_at=str(row["resolved_at"]) if row["resolved_at"] else None,
        )

    @staticmethod
    def _artifact_from_row(row: sqlite3.Row | None) -> ResearchArtifactRow | None:
        if row is None:
            return None
        return ResearchArtifactRow(
            id=str(row["id"]),
            session_id=str(row["session_id"]),
            artifact_name=str(row["artifact_name"]),
            artifact_version=int(row["artifact_version"]),
            storage_path=str(row["storage_path"]),
            content_type=str(row["content_type"]),
            byte_size=int(row["byte_size"]),
            checksum=str(row["checksum"]),
            phase=str(row["phase"]),
            job_id=str(row["job_id"]) if row["job_id"] else None,
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _run_event_from_row(row: sqlite3.Row | None) -> ResearchRunEventRow | None:
        if row is None:
            return None
        return ResearchRunEventRow(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            owner_user_id=str(row["owner_user_id"]),
            event_type=str(row["event_type"]),
            event_payload=_parse_json_dict(row["event_payload_json"]),
            phase=str(row["phase"]) if row["phase"] else None,
            job_id=str(row["job_id"]) if row["job_id"] else None,
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _discovery_snapshot_from_row(row: sqlite3.Row | None) -> ResearchDiscoverySnapshotRow | None:
        if row is None:
            return None
        return ResearchDiscoverySnapshotRow(
            id=str(row["id"]),
            owner_user_id=str(row["owner_user_id"]),
            query=str(row["query"]),
            request_json=_parse_json_dict(row["request_json"]),
            response_json=_parse_json_dict(row["response_json"]),
            effective_config_json=_parse_json_dict(row["effective_config_json"]),
            catalog_version=str(row["catalog_version"]),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
        )

    @staticmethod
    def _discovery_snapshot_is_expired(snapshot: ResearchDiscoverySnapshotRow) -> bool:
        try:
            expires_at = datetime.fromisoformat(snapshot.expires_at)
        except ValueError:
            return True
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        return expires_at <= datetime.now(UTC)

    @staticmethod
    def _chat_handoff_from_row(row: sqlite3.Row | None) -> ResearchChatHandoffRow | None:
        if row is None:
            return None
        return ResearchChatHandoffRow(
            session_id=str(row["session_id"]),
            owner_user_id=str(row["owner_user_id"]),
            chat_id=str(row["chat_id"]),
            launch_message_id=str(row["launch_message_id"]) if row["launch_message_id"] else None,
            handoff_status=str(row["handoff_status"]),
            delivered_chat_message_id=(
                str(row["delivered_chat_message_id"]) if row["delivered_chat_message_id"] else None
            ),
            delivered_notification_id=(
                int(row["delivered_notification_id"]) if row["delivered_notification_id"] is not None else None
            ),
            last_error=str(row["last_error"]) if row["last_error"] else None,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            delivered_at=str(row["delivered_at"]) if row["delivered_at"] else None,
            chat_admission_json=row["chat_admission_json"],
            chat_subject_json=row["chat_subject_json"],
        )

    @staticmethod
    def _chat_linked_run_from_row(row: sqlite3.Row | None) -> ResearchChatLinkedRunRow | None:
        if row is None:
            return None
        return ResearchChatLinkedRunRow(
            run_id=str(row["run_id"]),
            query=str(row["query"]),
            status=str(row["status"]),
            phase=str(row["phase"]),
            control_state=str(row["control_state"]),
            latest_checkpoint_id=str(row["latest_checkpoint_id"]) if row["latest_checkpoint_id"] else None,
            updated_at=str(row["updated_at"]),
        )

    def create_session(
        self,
        *,
        owner_user_id: str,
        query: str,
        source_policy: str,
        autonomy_mode: str,
        limits_json: dict[str, Any],
        provider_overrides_json: dict[str, Any] | None = None,
        follow_up_json: dict[str, Any] | None = None,
        status: str = "queued",
        phase: str = "drafting_plan",
        handoff_chat_id: str | None = None,
        handoff_launch_message_id: str | None = None,
        handoff_chat_admission_json: str | None = None,
        handoff_chat_subject_json: str | None = None,
    ) -> ResearchSessionRow:
        with self._transaction() as conn:
            session = self._insert_session(
                conn,
                owner_user_id=owner_user_id,
                query=query,
                source_policy=source_policy,
                autonomy_mode=autonomy_mode,
                limits_json=limits_json,
                provider_overrides_json=provider_overrides_json,
                follow_up_json=follow_up_json,
                status=status,
                phase=phase,
            )
            if handoff_chat_id is not None:
                self._insert_chat_handoff(
                    conn,
                    session_id=session.id,
                    owner_user_id=owner_user_id,
                    chat_id=handoff_chat_id,
                    launch_message_id=handoff_launch_message_id,
                    chat_admission_json=handoff_chat_admission_json,
                    chat_subject_json=handoff_chat_subject_json,
                    now=session.created_at,
                )
            return session

    @classmethod
    def _insert_session(
        cls,
        conn: sqlite3.Connection,
        *,
        owner_user_id: str,
        query: str,
        source_policy: str,
        autonomy_mode: str,
        limits_json: dict[str, Any] | None = None,
        provider_overrides_json: dict[str, Any] | None = None,
        follow_up_json: dict[str, Any] | None = None,
        status: str = "queued",
        phase: str = "drafting_plan",
        phase_dispatch_json: dict[str, Any] | None = None,
    ) -> ResearchSessionRow:
        session_id = f"rs_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        conn.execute(
            """
            INSERT INTO research_sessions (
                id, owner_user_id, status, phase, query, source_policy,
                autonomy_mode, limits_json, provider_overrides_json, follow_up_json,
                control_state, created_at, updated_at, phase_dispatch_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id, str(owner_user_id), status, phase, query, source_policy,
                autonomy_mode, json.dumps(limits_json or {}, sort_keys=True),
                json.dumps(provider_overrides_json or {}, sort_keys=True),
                json.dumps(follow_up_json or {}, sort_keys=True), "running", now, now,
                json.dumps(phase_dispatch_json or {}, sort_keys=True, allow_nan=False),
            ),
        )
        session = cls._session_from_row(
            conn.execute("SELECT * FROM research_sessions WHERE id = ?", (session_id,)).fetchone()
        )
        if session is None:
            raise RuntimeError("failed_to_create_research_session")
        return session

    @classmethod
    def _lookup_workspace_launch(
        cls, conn: sqlite3.Connection, owner_user_id: str, launch_id: str, request_digest: str
    ) -> ResearchSessionRow | None:
        row = conn.execute(
            "SELECT session_id, request_digest FROM research_workspace_launches "
            "WHERE owner_user_id = ? AND launch_id = ?",
            (owner_user_id, launch_id),
        ).fetchone()
        if row is None:
            return None
        if row["request_digest"] != request_digest:
            raise ResearchWorkspaceLaunchConflict("This launch has a different saved request")
        session = cls._session_from_row(conn.execute(
            "SELECT * FROM research_sessions WHERE id = ? AND owner_user_id = ?",
            (row["session_id"], owner_user_id),
        ).fetchone())
        if session is None:
            raise ResearchWorkspaceLaunchConflict("The native research run was deleted")
        return session

    def find_workspace_launch(
        self, owner_user_id: str, launch_id: str, request_digest: str
    ) -> ResearchSessionRow | None:
        """Resolve the native owner for this exact request, including after a restart."""
        with self._transaction() as conn:
            return self._lookup_workspace_launch(conn, owner_user_id, launch_id, request_digest)

    def create_workspace_session(
        self,
        *,
        owner_user_id: str,
        launch_id: str,
        query: str,
        request_digest: str,
        workspace_context_json: str,
        phase_dispatch: dict[str, Any],
    ) -> ResearchSessionRow:
        """Commit the run, its launch record, and initial dispatch in one transaction."""
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = self._lookup_workspace_launch(conn, owner_user_id, launch_id, request_digest)
            if existing is not None:
                return existing
            session = self._insert_session(
                conn, owner_user_id=owner_user_id, query=query,
                source_policy="balanced", autonomy_mode="checkpointed", phase_dispatch_json=phase_dispatch,
            )
            conn.execute(
                "INSERT INTO research_workspace_launches "
                "(owner_user_id, launch_id, request_digest, session_id, workspace_context_json) VALUES (?, ?, ?, ?, ?)",
                (owner_user_id, launch_id, request_digest, session.id, workspace_context_json),
            )
            return session

    def get_workspace_launch(self, owner_user_id: str, session_id: str) -> dict[str, Any] | None:
        """Read the launch for a current native run under its account."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT workspace_context_json FROM research_workspace_launches "
                "WHERE session_id = ? AND owner_user_id = ?",
                (session_id, owner_user_id),
            ).fetchone()
        return json.loads(row["workspace_context_json"]) if row else None

    def create_discovery_snapshot(
        self,
        *,
        owner_user_id: str,
        query: str,
        request_json: dict[str, Any],
        response_json: dict[str, Any],
        effective_config_json: dict[str, Any],
        catalog_version: str,
        retention_hours: int = 24,
    ) -> ResearchDiscoverySnapshotRow:
        snapshot_id = f"rd_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(UTC)
        expires_at = created_at + timedelta(hours=retention_hours)
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO research_discovery_snapshots (
                    id, owner_user_id, query, request_json, response_json,
                    effective_config_json, catalog_version, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    str(owner_user_id),
                    query,
                    json.dumps(request_json or {}, sort_keys=True),
                    json.dumps(response_json or {}, sort_keys=True),
                    json.dumps(effective_config_json or {}, sort_keys=True),
                    catalog_version,
                    created_at.isoformat(),
                    expires_at.isoformat(),
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM research_discovery_snapshots
                WHERE id = ? AND owner_user_id = ?
                """,
                (snapshot_id, str(owner_user_id)),
            ).fetchone()
        snapshot = self._discovery_snapshot_from_row(row)
        if snapshot is None:
            raise RuntimeError("failed_to_create_research_discovery_snapshot")
        return snapshot

    def get_discovery_snapshot(
        self,
        snapshot_id: str,
        *,
        owner_user_id: str,
    ) -> ResearchDiscoverySnapshotRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM research_discovery_snapshots
                WHERE id = ? AND owner_user_id = ?
                """,
                (snapshot_id, str(owner_user_id)),
            ).fetchone()
        snapshot = self._discovery_snapshot_from_row(row)
        if snapshot is None or self._discovery_snapshot_is_expired(snapshot):
            return None
        return snapshot

    def delete_expired_discovery_snapshots(self, now: str | None = None) -> int:
        cutoff = now or _utc_now()
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM research_discovery_snapshots WHERE expires_at <= ?",
                (cutoff,),
            )
        return int(cursor.rowcount)

    def create_chat_handoff(
        self,
        *,
        session_id: str,
        owner_user_id: str,
        chat_id: str,
        launch_message_id: str | None = None,
        chat_admission_json: str | None = None,
        chat_subject_json: str | None = None,
    ) -> ResearchChatHandoffRow:
        with self._transaction() as conn:
            self._insert_chat_handoff(
                conn,
                session_id=session_id,
                owner_user_id=owner_user_id,
                chat_id=chat_id,
                launch_message_id=launch_message_id,
                now=_utc_now(),
                chat_admission_json=chat_admission_json,
                chat_subject_json=chat_subject_json,
            )
        handoff = self.get_chat_handoff(session_id)
        if handoff is None:
            raise RuntimeError("failed_to_create_research_chat_handoff")
        return handoff

    @staticmethod
    def _insert_chat_handoff(
        conn: sqlite3.Connection,
        *,
        session_id: str,
        owner_user_id: str,
        chat_id: str,
        launch_message_id: str | None,
        now: str,
        chat_admission_json: str | None = None,
        chat_subject_json: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO research_chat_handoffs (
                session_id, owner_user_id, chat_id, launch_message_id,
                handoff_status, delivered_chat_message_id, delivered_notification_id,
                last_error, created_at, updated_at, delivered_at, chat_admission_json, chat_subject_json
            ) VALUES (?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, ?, NULL, ?, ?)
            """,
            (
                session_id,
                str(owner_user_id),
                chat_id,
                launch_message_id,
                now,
                now,
                chat_admission_json,
                chat_subject_json,
            ),
        )

    def get_chat_handoff(self, session_id: str) -> ResearchChatHandoffRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM research_chat_handoffs WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._chat_handoff_from_row(row)

    def list_chat_linked_runs(
        self,
        *,
        owner_user_id: str,
        chat_id: str,
        source_incarnation_id: str,
        terminal_limit: int = 10,
    ) -> list[ResearchChatLinkedRunRow]:
        """List links for the live chat incarnation before ranking terminal runs."""
        bounded_terminal_limit = max(0, int(terminal_limit))

        def matches_live_chat(admission_json: str | None, subject_json: str | None) -> bool:
            try:
                original = decode_original_research_chat(
                    chat_id=chat_id,
                    owner_user_id=owner_user_id,
                    chat_admission_json=admission_json,
                    chat_subject_json=subject_json,
                )
            except ResearchHandoffRejected:
                return False
            return original.source_incarnation_id == source_incarnation_id

        with self._transaction() as conn:
            conn.create_function("matches_live_chat", 2, matches_live_chat, deterministic=True)
            rows = conn.execute(
                """
                WITH linked_runs AS (
                    SELECT
                        s.id AS run_id,
                        s.query,
                        s.status,
                        s.phase,
                        s.control_state,
                        s.latest_checkpoint_id,
                        s.updated_at,
                        CASE
                            WHEN s.status IN ('completed', 'failed', 'cancelled') THEN 1
                            ELSE 0
                        END AS is_terminal,
                        CASE
                            WHEN s.status IN ('completed', 'failed', 'cancelled') THEN
                                ROW_NUMBER() OVER (
                                    PARTITION BY CASE
                                        WHEN s.status IN ('completed', 'failed', 'cancelled') THEN 1
                                        ELSE 0
                                    END
                                    ORDER BY s.updated_at DESC, s.id DESC
                                )
                            ELSE 0
                        END AS terminal_rank
                    FROM research_chat_handoffs AS h
                    INNER JOIN research_sessions AS s
                        ON s.id = h.session_id
                    WHERE h.owner_user_id = ?
                      AND h.chat_id = ?
                      AND s.owner_user_id = ?
                      AND matches_live_chat(h.chat_admission_json, h.chat_subject_json)
                )
                SELECT
                    run_id,
                    query,
                    status,
                    phase,
                    control_state,
                    latest_checkpoint_id,
                    updated_at
                FROM linked_runs
                WHERE is_terminal = 0 OR terminal_rank <= ?
                ORDER BY is_terminal ASC, updated_at DESC, run_id DESC
                """,
                (str(owner_user_id), str(chat_id), str(owner_user_id), bounded_terminal_limit),
            ).fetchall()
        return [run for row in rows if (run := self._chat_linked_run_from_row(row)) is not None]

    def mark_chat_handoff_chat_inserted(
        self,
        session_id: str,
        *,
        delivered_chat_message_id: str,
    ) -> ResearchChatHandoffRow:
        now = _utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE research_chat_handoffs
                SET handoff_status = ?, delivered_chat_message_id = ?, last_error = NULL,
                    updated_at = ?, delivered_at = ?
                WHERE session_id = ?
                """,
                (
                    "chat_inserted",
                    str(delivered_chat_message_id),
                    now,
                    now,
                    session_id,
                ),
            )
        handoff = self.get_chat_handoff(session_id)
        if handoff is None:
            raise KeyError(session_id)
        return handoff

    def redact_owner_chat_payloads(self, subject: FrozenChatSubject, *, closed_epoch: int, limit: int) -> int:
        """Retire exact chat handoffs while preserving the original Research sessions."""
        if (
            not isinstance(subject, FrozenChatSubject) or type(closed_epoch) is not int or closed_epoch < 1
            or type(limit) is not int or not 1 <= limit <= 1000
        ):
            raise ValueError("native_erasure_research_copy_unqualified")
        with self._erasure_handoff_transaction(write=True) as conn:
            rows = conn.execute(
                "SELECT session_id,owner_user_id,chat_id,chat_admission_json,chat_subject_json "
                "FROM research_chat_handoffs WHERE owner_user_id=? ORDER BY session_id LIMIT ?",
                (subject.client_id, limit),
            ).fetchall()
            for row in rows:
                try:
                    original = decode_original_research_chat(
                        chat_id=row["chat_id"], owner_user_id=row["owner_user_id"],
                        chat_admission_json=row["chat_admission_json"], chat_subject_json=row["chat_subject_json"],
                    )
                except ResearchHandoffRejected:
                    raise ValueError("native_erasure_research_copy_unqualified") from None
                if original.subject != subject or original.admission.epoch >= closed_epoch:
                    raise ValueError("native_erasure_research_copy_unqualified")
                conn.execute(
                    "DELETE FROM research_chat_handoffs WHERE session_id=? AND owner_user_id=?",
                    (row["session_id"], subject.client_id),
                )
            return len(rows)

    def verify_owner_chat_payloads_erased(self, subject: FrozenChatSubject) -> None:
        """Require the original store and an empty managed chat handoff inventory."""
        if not isinstance(subject, FrozenChatSubject):
            raise ValueError("native_erasure_research_copy_unqualified")
        with self._erasure_handoff_transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM research_chat_handoffs WHERE owner_user_id=? LIMIT 1", (subject.client_id,),
            ).fetchone() is not None:
                raise ValueError("native_erasure_research_copy_incomplete")

    @contextmanager
    def _erasure_handoff_transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """Use the exact existing qualified catalog for destructive work or proof."""
        error = "native_erasure_research_copy_unqualified"
        try:
            original = self.db_path.lstat()
            if not stat.S_ISREG(original.st_mode):
                raise ValueError(error)
            uri = self.db_path.absolute().as_uri() + "?mode=rw"
            with closing(sqlite3.connect(uri, uri=True)) as conn, conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                catalog = _research_catalog(conn)
                if _HANDOFF_MARKER not in catalog:
                    raise ValueError(error)
                try:
                    _require_research_catalog(conn, catalog)
                except (ValueError, RuntimeError):
                    raise ValueError(error) from None
                yield conn
                current = self.db_path.lstat()
                if (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino):
                    raise ValueError(error)
        except (OSError, sqlite3.Error):
            raise ValueError(error) from None

    def mark_chat_handoff_notification_only(
        self,
        session_id: str,
        *,
        delivered_notification_id: int,
    ) -> ResearchChatHandoffRow:
        now = _utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE research_chat_handoffs
                SET handoff_status = ?, delivered_notification_id = ?, last_error = NULL,
                    updated_at = ?, delivered_at = ?
                WHERE session_id = ?
                """,
                (
                    "notification_only",
                    int(delivered_notification_id),
                    now,
                    now,
                    session_id,
                ),
            )
        handoff = self.get_chat_handoff(session_id)
        if handoff is None:
            raise KeyError(session_id)
        return handoff

    def mark_chat_handoff_failed(self, session_id: str, *, last_error: str) -> ResearchChatHandoffRow:
        now = _utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE research_chat_handoffs
                SET handoff_status = ?, last_error = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (
                    "failed",
                    str(last_error),
                    now,
                    session_id,
                ),
            )
        handoff = self.get_chat_handoff(session_id)
        if handoff is None:
            raise KeyError(session_id)
        return handoff

    def get_terminal_chat_handoff(self, expected: ResearchSessionRow, *, job_id: str) -> ResearchChatHandoffRow | None:
        """Read a pending receipt against the exact terminal lease and numeric Job evidence."""
        with self._transaction() as conn:
            self._require_terminal_chat_writer(conn, expected)
            events = conn.execute(
                """
                SELECT job_id FROM research_run_events
                WHERE session_id = ? AND owner_user_id = ? AND event_type = 'terminal' AND phase = 'completed'
                LIMIT 2
                """,
                (expected.id, expected.owner_user_id),
            ).fetchall()
            if [row["job_id"] for row in events] != [job_id]:
                return None
            return self._pending_chat_handoff(conn, expected)

    def _require_terminal_chat_writer(self, conn: sqlite3.Connection, expected: ResearchSessionRow) -> None:
        if (
            self._phase_writer != expected
            or self._phase_lease_check is None
            or expected.phase != "completed"
            or expected.status != "completed"
            or expected.active_job_id is not None
            or expected.control_state != "running"
            or not expected.phase_dispatch_json
        ):
            raise ResearchPhaseChangedError("research_chat_terminal_writer_invalid")
        self._assert_phase_writer(conn)
        current = self._session_from_row(
            conn.execute("SELECT * FROM research_sessions WHERE id = ?", (expected.id,)).fetchone()
        )
        if current != expected:
            raise ResearchPhaseChangedError("research_chat_terminal_changed")

    def _pending_chat_handoff(
        self,
        conn: sqlite3.Connection,
        expected: ResearchSessionRow,
    ) -> ResearchChatHandoffRow | None:
        return self._chat_handoff_from_row(
            conn.execute(
                """
            SELECT * FROM research_chat_handoffs WHERE session_id = ? AND owner_user_id = ?
              AND handoff_status IN ('pending', 'pending_notification')
            """,
                (expected.id, expected.owner_user_id),
            ).fetchone()
        )

    def transition_terminal_chat_handoff(
        self,
        expected: ResearchSessionRow,
        handoff: ResearchChatHandoffRow,
        *,
        status: str,
        message_id: str | None = None,
        notification_id: int | None = None,
        last_error: str | None = None,
    ) -> ResearchChatHandoffRow:
        """Reserve one channel or acknowledge it and release the retained dispatch atomically."""
        allowed = (
            {"pending_notification", "chat_inserted", "failed"}
            if handoff.handoff_status == "pending"
            else {"notification_only", "failed"}
        )
        if (
            status not in allowed
            or (message_id is not None) != (status == "chat_inserted")
            or (notification_id is not None) != (status == "notification_only")
            or (last_error is not None) != (status == "failed")
        ):
            raise ValueError("research_chat_terminal_handoff_invalid_transition")
        now = _utc_now()
        with self._transaction() as conn:
            self._require_terminal_chat_writer(conn, expected)
            if self._pending_chat_handoff(conn, expected) != handoff:
                raise ResearchPhaseChangedError("research_chat_terminal_handoff_changed")
            result = conn.execute(
                """
                UPDATE research_chat_handoffs
                SET handoff_status = ?, delivered_chat_message_id = ?, delivered_notification_id = ?,
                    last_error = ?, updated_at = ?, delivered_at = ?
                WHERE session_id = ? AND owner_user_id = ? AND handoff_status = ?
                RETURNING *
                """,
                (
                    status,
                    message_id,
                    notification_id,
                    last_error,
                    now,
                    now if status in {"chat_inserted", "notification_only"} else None,
                    handoff.session_id,
                    handoff.owner_user_id,
                    handoff.handoff_status,
                ),
            ).fetchone()
            if result is None:
                raise ResearchPhaseChangedError("research_chat_terminal_handoff_changed")
            if status != "pending_notification":
                changed = conn.execute(
                    "UPDATE research_sessions SET phase_dispatch_json = '{}' WHERE id = ? AND owner_user_id = ?",
                    (expected.id, expected.owner_user_id),
                )
                if changed.rowcount != 1:
                    raise ResearchPhaseChangedError("research_chat_terminal_changed")
            return self._chat_handoff_from_row(result)

    def get_session(self, session_id: str) -> ResearchSessionRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM research_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return self._session_from_row(row)

    def list_sessions(
        self,
        owner_user_id: str,
        *,
        limit: int = 25,
        offset: int = 0,
        status: str | None = None,
        session_id: str | None = None,
    ) -> list[ResearchSessionRow]:
        bounded_limit = max(1, int(limit))
        bounded_offset = max(0, int(offset))
        query = """
                SELECT * FROM research_sessions
                WHERE owner_user_id = ?
                """
        params: list[Any] = [str(owner_user_id)]
        if session_id:
            query += " AND id = ?"
            params.append(str(session_id))
        if status:
            query += " AND status = ?"
            params.append(str(status))
        query += """
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """
        params.extend([bounded_limit, bounded_offset])
        with self._transaction() as conn:
            rows = conn.execute(
                query,
                tuple(params),
            ).fetchall()
        return [session for row in rows if (session := self._session_from_row(row)) is not None]

    @staticmethod
    def _delete_session_rows(conn: sqlite3.Connection, session_id: str) -> bool:
        conn.execute(
            "UPDATE research_workspace_launches SET workspace_context_json = NULL WHERE session_id = ?",
            (session_id,),
        )
        conn.execute(
            "DELETE FROM research_chat_handoffs WHERE session_id = ?",
            (session_id,),
        )
        conn.execute(
            "DELETE FROM research_run_events WHERE session_id = ?",
            (session_id,),
        )
        conn.execute(
            "DELETE FROM research_artifacts WHERE session_id = ?",
            (session_id,),
        )
        conn.execute(
            "DELETE FROM research_checkpoints WHERE session_id = ?",
            (session_id,),
        )
        cursor = conn.execute(
            "DELETE FROM research_sessions WHERE id = ?",
            (session_id,),
        )
        return bool(cursor.rowcount)

    def delete_session_cascade(self, session_id: str) -> bool:
        """Remove database records only."""
        with self._transaction() as conn:
            return self._delete_session_rows(conn, session_id)

    @staticmethod
    def _has_cleanup_schema(conn: sqlite3.Connection) -> bool:
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'research_run_cleanup'"
        ).fetchone() is not None

    @staticmethod
    def _install_cleanup_schema(conn: sqlite3.Connection) -> None:
        # The caller owns BEGIN IMMEDIATE. Individual statements keep setup and the
        # first receipt in the same transaction, including on upgraded databases.
        conn.execute("""CREATE TABLE research_run_cleanup (
            session_id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, outputs_dir TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE research_run_cleanup_files (
            id INTEGER PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES research_run_cleanup(session_id) ON DELETE CASCADE,
            artifact_name TEXT NOT NULL, storage_path TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE research_shared_outputs (
            storage_path TEXT PRIMARY KEY, outputs_dir TEXT NOT NULL, session_id TEXT NOT NULL
        )""")
        conn.execute("CREATE INDEX idx_research_cleanup_files_session ON research_run_cleanup_files(session_id, id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_research_artifacts_storage_path ON research_artifacts(storage_path)")

    def pending_cleanup_root(self, session_id: str, owner: str) -> Path | None:
        with closing(self._connect()) as conn:
            if not self._has_cleanup_schema(conn):
                return None
            row = conn.execute(
                "SELECT outputs_dir FROM research_run_cleanup WHERE session_id = ? AND owner_user_id = ?",
                (session_id, owner),
            ).fetchone()
        return Path(row["outputs_dir"]) if row else None

    def begin_output_cleanup(self, session_id: str, owner: str, outputs_dir: Path) -> Path:
        """Detach the run and transfer its manifest to a retryable owner-scoped cleanup."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if not self._has_cleanup_schema(conn):
                self._install_cleanup_schema(conn)
            pending = conn.execute(
                "SELECT outputs_dir FROM research_run_cleanup WHERE session_id = ? AND owner_user_id = ?",
                (session_id, owner),
            ).fetchone()
            if pending:
                return Path(pending["outputs_dir"])
            if not conn.execute(
                "SELECT 1 FROM research_sessions WHERE id = ? AND owner_user_id = ?", (session_id, owner)
            ).fetchone():
                raise KeyError(session_id)
            conn.execute(
                "INSERT INTO research_run_cleanup(session_id, owner_user_id, outputs_dir) VALUES (?, ?, ?)",
                (session_id, owner, str(outputs_dir)),
            )
            conn.execute(
                """INSERT INTO research_run_cleanup_files(session_id, artifact_name, storage_path)
                   SELECT DISTINCT session_id, artifact_name, storage_path FROM research_artifacts
                   WHERE session_id = ?""",
                (session_id,),
            )
            self._delete_session_rows(conn, session_id)
            return outputs_dir

    def cleanup_manifest_page(self, session_id: str, after: int, limit: int) -> list[sqlite3.Row]:
        with closing(self._connect()) as conn:
            return conn.execute(
                """SELECT id, artifact_name, storage_path FROM research_run_cleanup_files
                   WHERE session_id = ? AND id > ? ORDER BY id LIMIT ?""",
                (session_id, after, limit),
            ).fetchall()

    @contextmanager
    def retire_output_paths(
        self, owned: dict[str, tuple[str, str]], aliases: dict[str, str]
    ) -> Iterator[dict[str, tuple[str, str]]]:
        """Hold verified ownership through the final live reference, including across restarts."""
        if not aliases:
            yield {}
            return
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            # A path merely appearing in a manifest is insufficient to claim it. Only
            # an original writer's private path or an earlier verified receipt qualifies.
            candidates = owned.copy()
            for row in conn.execute(
                """SELECT storage_path, outputs_dir, session_id FROM research_shared_outputs
                   WHERE storage_path IN (SELECT value FROM json_each(?))""",
                (json.dumps(list(set(aliases.values()))),),
            ):
                candidates[row["storage_path"]] = (row["outputs_dir"], row["session_id"])
            shared = {aliases[row[0]] for row in conn.execute(
                """SELECT DISTINCT storage_path FROM research_artifacts
                   WHERE storage_path IN (SELECT value FROM json_each(?))""",
                (json.dumps(list(aliases)),),
            )}
            conn.executemany(
                """INSERT OR IGNORE INTO research_shared_outputs(storage_path, outputs_dir, session_id)
                   VALUES (?, ?, ?)""",
                [(path, *origin) for path, origin in candidates.items() if path in shared],
            )
            available = {path: origin for path, origin in candidates.items() if path not in shared}
            # Serialize new registrations with this bounded batch of unlinks. A failed
            # unlink rolls back receipt retirement; files already absent are replay-safe.
            yield available
            conn.executemany("DELETE FROM research_shared_outputs WHERE storage_path = ?", [(p,) for p in available])

    def finish_output_cleanup(self, session_id: str, owner: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """DELETE FROM research_run_cleanup_files WHERE session_id = ? AND EXISTS
                   (SELECT 1 FROM research_run_cleanup WHERE session_id = ? AND owner_user_id = ?)""",
                (session_id, session_id, owner),
            )
            conn.execute("DELETE FROM research_run_cleanup WHERE session_id = ? AND owner_user_id = ?",
                         (session_id, owner))

    def compare_and_set_phase(
        self,
        expected: ResearchSessionRow,
        *,
        phase: str,
        status: str,
        control_state: str,
        active_job_id: str | None,
        phase_dispatch_json: dict[str, Any],
        completed_at: str | None = None,
        progress_message: str | None | object = _UNSET,
    ) -> ResearchSessionRow | None:
        """Commit a still-owned phase, its dispatch descriptor and status event together."""
        with self._transaction() as conn:
            return self._compare_and_set_phase(
                conn,
                expected,
                phase=phase,
                status=status,
                control_state=control_state,
                active_job_id=active_job_id,
                phase_dispatch_json=phase_dispatch_json,
                completed_at=completed_at,
                progress_message=progress_message,
            )

    def _compare_and_set_phase(
        self,
        conn: sqlite3.Connection,
        expected: ResearchSessionRow,
        *,
        phase: str,
        status: str,
        control_state: str,
        active_job_id: str | None,
        phase_dispatch_json: dict[str, Any],
        completed_at: str | None = None,
        progress_message: str | None | object = _UNSET,
    ) -> ResearchSessionRow | None:
        """Apply the conditional transition inside the caller's transaction."""
        now = _utc_now()
        message = expected.progress_message if progress_message is _UNSET else progress_message
        if message is not None and not isinstance(message, str):
            raise ValueError("research_progress_message_invalid")
        previous_dispatch = json.dumps(expected.phase_dispatch_json, sort_keys=True, allow_nan=False)
        self._assert_phase_writer(conn)
        if (
            not phase_dispatch_json
            and phase == status == "completed"
            and control_state == "running"
            and active_job_id is None
            and expected.phase == "packaging"
            and expected.active_job_id
            and expected.phase_dispatch_json
            and self._phase_writer is not None
        ):
            bound = read_phase_dispatch(expected.phase_dispatch_json)
            handoff = self._pending_chat_handoff(conn, expected)
            if bound["phase"] == "packaging" and bound["job_uuid"] and handoff and handoff.handoff_status == "pending":
                try:
                    read_original_research_chat(handoff)
                except ResearchHandoffRejected:
                    pass
                else:
                    phase_dispatch_json = bound
        dispatch = json.dumps(phase_dispatch_json, sort_keys=True, allow_nan=False)
        changed = conn.execute(
            """
            UPDATE research_sessions
            SET phase = ?, status = ?, control_state = ?, active_job_id = ?,
                phase_dispatch_json = ?, completed_at = ?, progress_message = ?, updated_at = ?
            WHERE id = ? AND owner_user_id = ? AND phase = ? AND status = ?
                AND control_state = ? AND active_job_id IS ? AND latest_checkpoint_id IS ?
                AND phase_dispatch_json = ?
            """,
            (
                phase,
                status,
                control_state,
                active_job_id,
                dispatch,
                completed_at,
                message,
                now,
                expected.id,
                expected.owner_user_id,
                expected.phase,
                expected.status,
                expected.control_state,
                expected.active_job_id,
                expected.latest_checkpoint_id,
                previous_dispatch,
            ),
        )
        if changed.rowcount != 1:
            return None
        payload = json.dumps(
            {
                "id": expected.id,
                "status": status,
                "phase": phase,
                "control_state": control_state,
                "active_job_id": active_job_id,
                "latest_checkpoint_id": expected.latest_checkpoint_id,
                "completed_at": completed_at,
            },
            sort_keys=True,
        )
        for event_type in ("status", "terminal") if status in {"completed", "failed", "cancelled"} else ("status",):
            self._record_run_event_with_conn(
                conn,
                owner_user_id=expected.owner_user_id,
                session_id=expected.id,
                event_type=event_type,
                event_payload_json=payload,
                phase=phase,
                job_id=expected.active_job_id,
                created_at=now,
                check_phase_writer=False,
            )
        row = conn.execute("SELECT * FROM research_sessions WHERE id = ?", (expected.id,)).fetchone()
        return self._session_from_row(row)

    def commit_checkpoint_approval(
        self,
        expected: ResearchSessionRow,
        checkpoint: ResearchCheckpointRow,
        *,
        next_phase: str,
        dispatch: dict[str, Any],
        resolution: str,
        patch_payload: dict[str, Any],
        artifact: dict[str, Any],
    ) -> tuple[ResearchArtifactRow, ResearchRunEventRow]:
        """Commit the winning approval, immutable artifact and next dispatch together."""
        now = _utc_now()
        artifact_id = f"ra_{uuid.uuid4().hex[:12]}"
        if (
            artifact["session_id"] != expected.id
            or artifact["owner_user_id"] != expected.owner_user_id
            or artifact["phase"] != next_phase
            or artifact["job_id"] is not None
            or artifact["event_type"] != "artifact"
        ):
            raise ValueError("research_checkpoint_artifact_invalid")
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current_checkpoint = self._checkpoint_from_row(
                conn.execute(
                    "SELECT * FROM research_checkpoints WHERE id = ?",
                    (checkpoint.id,),
                ).fetchone()
            )
            if (
                current_checkpoint != checkpoint
                or checkpoint.session_id != expected.id
                or checkpoint.status != "pending"
                or expected.latest_checkpoint_id != checkpoint.id
                or expected.status != "waiting_human"
                or expected.control_state != "running"
            ):
                raise ResearchPhaseChangedError("checkpoint_approval_not_allowed")
            conn.execute(
                """UPDATE research_checkpoints SET status = 'resolved', resolution = ?,
                   user_patch_payload = ?, resolved_at = ? WHERE id = ? AND status = 'pending'""",
                (resolution, json.dumps(patch_payload, sort_keys=True), now, checkpoint.id),
            )
            self._record_artifact_with_conn(
                conn,
                artifact_id=artifact_id,
                session_id=expected.id,
                artifact_name=artifact["artifact_name"],
                artifact_version=artifact["artifact_version"],
                storage_path=artifact["storage_path"],
                content_type=artifact["content_type"],
                byte_size=artifact["byte_size"],
                checksum=artifact["checksum"],
                phase=next_phase,
                job_id=None,
                created_at=now,
            )
            self._record_run_event_with_conn(
                conn,
                owner_user_id=expected.owner_user_id,
                session_id=expected.id,
                event_type="checkpoint",
                event_payload_json=json.dumps(
                    {
                        "checkpoint_id": checkpoint.id,
                        "checkpoint_type": checkpoint.checkpoint_type,
                        "status": "resolved",
                        "resolution": resolution,
                        "phase": expected.phase,
                        "has_proposed_payload": bool(checkpoint.proposed_payload),
                    },
                    sort_keys=True,
                ),
                phase=expected.phase,
                job_id=None,
                created_at=now,
            )
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=expected.owner_user_id,
                session_id=expected.id,
                event_type="artifact",
                event_payload_json=json.dumps(artifact["event_payload"], sort_keys=True),
                phase=next_phase,
                job_id=None,
                created_at=now,
            )
            advanced = self._compare_and_set_phase(
                conn,
                expected,
                phase=next_phase,
                status="queued",
                control_state="running",
                active_job_id=None,
                phase_dispatch_json=dispatch,
            )
            if advanced is None:
                raise ResearchPhaseChangedError("research_run_changed")
            artifact_row = self._artifact_from_row(
                conn.execute(
                    "SELECT * FROM research_artifacts WHERE id = ?",
                    (artifact_id,),
                ).fetchone()
            )
            event = self._run_event_from_row(
                conn.execute(
                    "SELECT * FROM research_run_events WHERE id = ?",
                    (event_id,),
                ).fetchone()
            )
        return artifact_row, event

    def update_phase(
        self,
        session_id: str,
        *,
        phase: str,
        status: str,
        completed_at: str | None = None,
        control_state: str | None = None,
        active_job_id: str | None | object = _UNSET,
    ) -> ResearchSessionRow:
        now = _utc_now()
        params: tuple[Any, ...]
        sql: str
        if active_job_id is _UNSET and control_state is None:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, now, session_id)
        elif active_job_id is _UNSET:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, control_state = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, control_state, now, session_id)
        elif control_state is None:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, active_job_id, now, session_id)
        else:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, control_state = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, control_state, active_job_id, now, session_id)
        return self._execute_session_update(session_id=session_id, sql=sql, params=params)

    def update_phase_with_event(
        self,
        session_id: str,
        *,
        phase: str,
        status: str,
        owner_user_id: str,
        event_type: str,
        event_payload: dict[str, Any],
        event_phase: str | None = None,
        event_job_id: str | None = None,
        completed_at: str | None = None,
        control_state: str | None = None,
        active_job_id: str | None | object = _UNSET,
    ) -> tuple[ResearchSessionRow, ResearchRunEventRow]:
        now = _utc_now()
        params: tuple[Any, ...]
        sql: str
        if active_job_id is _UNSET and control_state is None:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, now, session_id)
        elif active_job_id is _UNSET:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, control_state = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, control_state, now, session_id)
        elif control_state is None:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, active_job_id, now, session_id)
        else:
            sql = """
                UPDATE research_sessions
                SET phase = ?, status = ?, completed_at = ?, control_state = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """
            params = (phase, status, completed_at, control_state, active_job_id, now, session_id)
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            conn.execute(sql, params)
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=event_phase,
                job_id=event_job_id,
                created_at=now,
            )
        session = self.get_session(session_id)
        event = self.get_run_event(event_id)
        if session is None:
            raise KeyError(session_id)
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return session, event

    def attach_active_job(self, session_id: str, job_id: str | None) -> ResearchSessionRow:
        now = _utc_now()
        return self._execute_session_update(
            session_id=session_id,
            sql="""
                UPDATE research_sessions
                SET active_job_id = ?, updated_at = ?
                WHERE id = ?
            """,
            params=(job_id, now, session_id),
        )

    def update_control_state(
        self,
        session_id: str,
        *,
        control_state: str,
        active_job_id: str | None | object = _UNSET,
    ) -> ResearchSessionRow:
        now = _utc_now()
        if active_job_id is _UNSET:
            return self._execute_session_update(
                session_id=session_id,
                sql="""
                    UPDATE research_sessions
                    SET control_state = ?, updated_at = ?
                    WHERE id = ?
                """,
                params=(control_state, now, session_id),
            )
        return self._execute_session_update(
            session_id=session_id,
            sql="""
                UPDATE research_sessions
                SET control_state = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """,
            params=(control_state, active_job_id, now, session_id),
        )

    def update_control_state_with_event(
        self,
        session_id: str,
        *,
        control_state: str,
        owner_user_id: str,
        event_type: str,
        event_payload: dict[str, Any],
        event_phase: str | None = None,
        event_job_id: str | None = None,
        active_job_id: str | None | object = _UNSET,
    ) -> tuple[ResearchSessionRow, ResearchRunEventRow]:
        now = _utc_now()
        if active_job_id is _UNSET:
            sql = """
                UPDATE research_sessions
                SET control_state = ?, updated_at = ?
                WHERE id = ?
            """
            params: tuple[Any, ...] = (control_state, now, session_id)
        else:
            sql = """
                UPDATE research_sessions
                SET control_state = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """
            params = (control_state, active_job_id, now, session_id)
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            conn.execute(sql, params)
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=event_phase,
                job_id=event_job_id,
                created_at=now,
            )
        session = self.get_session(session_id)
        event = self.get_run_event(event_id)
        if session is None:
            raise KeyError(session_id)
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return session, event

    def update_progress(
        self,
        session_id: str,
        *,
        progress_percent: float | None,
        progress_message: str | None,
    ) -> ResearchSessionRow:
        now = _utc_now()
        return self._execute_session_update(
            session_id=session_id,
            sql="""
                UPDATE research_sessions
                SET progress_percent = ?, progress_message = ?, updated_at = ?
                WHERE id = ?
            """,
            params=(progress_percent, progress_message, now, session_id),
        )

    def update_progress_with_event(
        self,
        session_id: str,
        *,
        progress_percent: float | None,
        progress_message: str | None,
        owner_user_id: str,
        event_type: str,
        event_payload: dict[str, Any],
        event_phase: str | None = None,
        event_job_id: str | None = None,
    ) -> tuple[ResearchSessionRow, ResearchRunEventRow]:
        now = _utc_now()
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE research_sessions
                SET progress_percent = ?, progress_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (progress_percent, progress_message, now, session_id),
            )
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=event_phase,
                job_id=event_job_id,
                created_at=now,
            )
        session = self.get_session(session_id)
        event = self.get_run_event(event_id)
        if session is None:
            raise KeyError(session_id)
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return session, event

    def update_status(
        self,
        session_id: str,
        *,
        status: str,
        control_state: str | None = None,
        active_job_id: str | None | object = _UNSET,
        completed_at: str | None = None,
    ) -> ResearchSessionRow:
        now = _utc_now()
        sql, params = self._build_update_status_statement(
            session_id=session_id,
            status=status,
            control_state=control_state,
            active_job_id=active_job_id,
            completed_at=completed_at,
            updated_at=now,
        )
        return self._execute_session_update(session_id=session_id, sql=sql, params=params)

    @staticmethod
    def _build_update_status_statement(
        *,
        session_id: str,
        status: str,
        control_state: str | None = None,
        active_job_id: str | None | object = _UNSET,
        completed_at: str | None = None,
        updated_at: str,
    ) -> tuple[str, tuple[Any, ...]]:
        if active_job_id is _UNSET and control_state is None:
            return (
                """
                    UPDATE research_sessions
                    SET status = ?, completed_at = ?, updated_at = ?
                    WHERE id = ?
                """,
                (status, completed_at, updated_at, session_id),
            )
        if active_job_id is _UNSET:
            return (
                """
                    UPDATE research_sessions
                    SET status = ?, completed_at = ?, control_state = ?, updated_at = ?
                    WHERE id = ?
                """,
                (status, completed_at, control_state, updated_at, session_id),
            )
        if control_state is None:
            return (
                """
                    UPDATE research_sessions
                    SET status = ?, completed_at = ?, active_job_id = ?, updated_at = ?
                    WHERE id = ?
                """,
                (status, completed_at, active_job_id, updated_at, session_id),
            )
        return (
            """
                UPDATE research_sessions
                SET status = ?, completed_at = ?, control_state = ?, active_job_id = ?, updated_at = ?
                WHERE id = ?
            """,
            (status, completed_at, control_state, active_job_id, updated_at, session_id),
        )

    def _execute_session_update(
        self,
        *,
        session_id: str,
        sql: str,
        params: tuple[Any, ...],
    ) -> ResearchSessionRow:
        with self._transaction() as conn:
            self._assert_phase_writer(conn)
            conn.execute(sql, params)
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def create_checkpoint(
        self,
        *,
        session_id: str,
        checkpoint_type: str,
        proposed_payload: dict[str, Any],
        status: str = "pending",
    ) -> ResearchCheckpointRow:
        checkpoint_id = f"cp_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        proposed_json = json.dumps(proposed_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            self._assert_phase_writer(conn)
            conn.execute(
                """
                INSERT INTO research_checkpoints (
                    id, session_id, checkpoint_type, status, proposed_payload,
                    user_patch_payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    session_id,
                    checkpoint_type,
                    status,
                    proposed_json,
                    "{}",
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE research_sessions
                SET latest_checkpoint_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (checkpoint_id, now, session_id),
            )
        if self._phase_writer is not None:
            self._phase_writer = replace(self._phase_writer, latest_checkpoint_id=checkpoint_id)
        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint is None:
            raise RuntimeError("failed_to_create_research_checkpoint")
        return checkpoint

    def get_checkpoint(self, checkpoint_id: str) -> ResearchCheckpointRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM research_checkpoints WHERE id = ?",
                (checkpoint_id,),
            ).fetchone()
        return self._checkpoint_from_row(row)

    def resolve_checkpoint(
        self,
        checkpoint_id: str,
        *,
        resolution: str,
        user_patch_payload: dict[str, Any] | None = None,
    ) -> ResearchCheckpointRow:
        now = _utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE research_checkpoints
                SET status = ?, resolution = ?, user_patch_payload = ?, resolved_at = ?
                WHERE id = ?
                """,
                (
                    "resolved",
                    resolution,
                    json.dumps(user_patch_payload or {}, sort_keys=True),
                    now,
                    checkpoint_id,
                ),
            )
        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint is None:
            raise KeyError(checkpoint_id)
        return checkpoint

    def record_artifact(
        self,
        *,
        session_id: str,
        artifact_name: str,
        artifact_version: int,
        storage_path: str,
        content_type: str,
        byte_size: int,
        checksum: str,
        phase: str,
        job_id: str | None = None,
    ) -> ResearchArtifactRow:
        artifact_id = f"ra_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._transaction() as conn:
            self._record_artifact_with_conn(
                conn,
                artifact_id=artifact_id,
                session_id=session_id,
                artifact_name=artifact_name,
                artifact_version=artifact_version,
                storage_path=storage_path,
                content_type=content_type,
                byte_size=byte_size,
                checksum=checksum,
                phase=phase,
                job_id=job_id,
                created_at=now,
            )
        artifact = self.get_artifact(artifact_id)
        if artifact is None:
            raise RuntimeError("failed_to_record_research_artifact")
        return artifact

    def _record_artifact_with_conn(
        self,
        conn: sqlite3.Connection,
        *,
        artifact_id: str,
        session_id: str,
        artifact_name: str,
        artifact_version: int,
        storage_path: str,
        content_type: str,
        byte_size: int,
        checksum: str,
        phase: str,
        job_id: str | None,
        created_at: str,
    ) -> None:
        self._assert_phase_writer(conn)
        conn.execute(
            """
            INSERT INTO research_artifacts (
                id, session_id, artifact_name, artifact_version, storage_path,
                content_type, byte_size, checksum, phase, job_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                session_id,
                artifact_name,
                int(artifact_version),
                storage_path,
                content_type,
                int(byte_size),
                checksum,
                phase,
                job_id,
                created_at,
            ),
        )

    def record_artifact_with_event(
        self,
        *,
        owner_user_id: str,
        session_id: str,
        artifact_name: str,
        artifact_version: int,
        storage_path: str,
        content_type: str,
        byte_size: int,
        checksum: str,
        phase: str,
        job_id: str | None,
        event_type: str,
        event_payload: dict[str, Any],
    ) -> tuple[ResearchArtifactRow, ResearchRunEventRow]:
        artifact_id = f"ra_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            self._record_artifact_with_conn(
                conn,
                artifact_id=artifact_id,
                session_id=session_id,
                artifact_name=artifact_name,
                artifact_version=artifact_version,
                storage_path=storage_path,
                content_type=content_type,
                byte_size=byte_size,
                checksum=checksum,
                phase=phase,
                job_id=job_id,
                created_at=now,
            )
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=phase,
                job_id=job_id,
                created_at=now,
            )
        artifact = self.get_artifact(artifact_id)
        event = self.get_run_event(event_id)
        if artifact is None:
            raise RuntimeError("failed_to_record_research_artifact")
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return artifact, event

    def record_run_event(
        self,
        *,
        owner_user_id: str,
        session_id: str,
        event_type: str,
        event_payload: dict[str, Any],
        phase: str | None = None,
        job_id: str | None = None,
    ) -> ResearchRunEventRow:
        now = _utc_now()
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=phase,
                job_id=job_id,
                created_at=now,
            )
        event = self.get_run_event(event_id)
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return event

    def _record_run_event_with_conn(
        self,
        conn: sqlite3.Connection,
        *,
        owner_user_id: str,
        session_id: str,
        event_type: str,
        event_payload_json: str,
        phase: str | None,
        job_id: str | None,
        created_at: str,
        check_phase_writer: bool = True,
    ) -> int:
        if check_phase_writer:
            self._assert_phase_writer(conn)
        cursor = conn.execute(
            """
            INSERT INTO research_run_events (
                session_id, owner_user_id, event_type, event_payload_json,
                phase, job_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                owner_user_id,
                event_type,
                event_payload_json,
                phase,
                job_id,
                created_at,
            ),
        )
        return int(cursor.lastrowid)

    def update_status_with_event(
        self,
        session_id: str,
        *,
        status: str,
        owner_user_id: str,
        event_type: str,
        event_payload: dict[str, Any],
        phase: str | None = None,
        job_id: str | None = None,
        control_state: str | None = None,
        active_job_id: str | None | object = _UNSET,
        completed_at: str | None = None,
    ) -> tuple[ResearchSessionRow, ResearchRunEventRow]:
        now = _utc_now()
        sql, params = self._build_update_status_statement(
            session_id=session_id,
            status=status,
            control_state=control_state,
            active_job_id=active_job_id,
            completed_at=completed_at,
            updated_at=now,
        )
        payload_json = json.dumps(event_payload or {}, sort_keys=True)
        with self._transaction() as conn:
            conn.execute(sql, params)
            event_id = self._record_run_event_with_conn(
                conn,
                owner_user_id=str(owner_user_id),
                session_id=session_id,
                event_type=event_type,
                event_payload_json=payload_json,
                phase=phase,
                job_id=job_id,
                created_at=now,
            )
        session = self.get_session(session_id)
        event = self.get_run_event(event_id)
        if session is None:
            raise KeyError(session_id)
        if event is None:
            raise RuntimeError("failed_to_record_research_run_event")
        return session, event

    def get_run_event(self, event_id: int) -> ResearchRunEventRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM research_run_events WHERE id = ?",
                (int(event_id),),
            ).fetchone()
        return self._run_event_from_row(row)

    def list_run_events_after(
        self,
        *,
        owner_user_id: str,
        session_id: str,
        after_id: int,
        limit: int | None = None,
    ) -> list[ResearchRunEventRow]:
        sql = """
            SELECT * FROM research_run_events
            WHERE owner_user_id = ? AND session_id = ? AND id > ?
            ORDER BY id ASC
        """
        params: tuple[Any, ...] = (str(owner_user_id), session_id, int(after_id))
        if limit is not None:
            sql += " LIMIT ?"
            params = params + (int(limit),)
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [event for row in rows if (event := self._run_event_from_row(row)) is not None]

    def get_latest_run_event(
        self,
        *,
        owner_user_id: str,
        session_id: str,
        event_type: str,
    ) -> ResearchRunEventRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM research_run_events
                WHERE owner_user_id = ? AND session_id = ? AND event_type = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (str(owner_user_id), session_id, event_type),
            ).fetchone()
        return self._run_event_from_row(row)

    def get_latest_run_event_id(
        self,
        *,
        owner_user_id: str,
        session_id: str,
    ) -> int:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT id FROM research_run_events
                WHERE owner_user_id = ? AND session_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (str(owner_user_id), session_id),
            ).fetchone()
        if row is None:
            return 0
        return int(row["id"])

    def get_artifact(self, artifact_id: str) -> ResearchArtifactRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM research_artifacts WHERE id = ?",
                (artifact_id,),
            ).fetchone()
        return self._artifact_from_row(row)

    def list_artifacts(self, session_id: str) -> list[ResearchArtifactRow]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM research_artifacts
                WHERE session_id = ?
                ORDER BY artifact_name ASC, artifact_version DESC, created_at DESC
                """,
                (session_id,),
            ).fetchall()
        return [artifact for row in rows if (artifact := self._artifact_from_row(row)) is not None]


__all__ = [
    "ResearchArtifactRow",
    "ResearchChatLinkedRunRow",
    "ResearchCheckpointRow",
    "ResearchRunEventRow",
    "ResearchSessionRow",
    "ResearchSessionsDB",
]
