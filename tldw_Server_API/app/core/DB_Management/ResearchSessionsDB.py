"""Persistence for deep research sessions, checkpoints, and artifacts."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

_UNSET = object()
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection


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

    def require_active_pending(self, session: ResearchSessionRow) -> None:
        """Only the current human review can authorize its next phase."""
        phases = {
            "plan_review": "awaiting_plan_review",
            "sources_review": "awaiting_source_review",
            "outline_review": "awaiting_outline_review",
        }
        if self.checkpoint_type not in phases:
            raise ValueError(f"unsupported checkpoint type: {self.checkpoint_type}")
        if (
            session.id != self.session_id
            or session.latest_checkpoint_id != self.id
            or self.status != "pending"
            or session.control_state != "running"
            or session.status != "waiting_human"
            or session.phase != phases[self.checkpoint_type]
        ):
            raise ResearchCheckpointConflict("checkpoint_approval_not_allowed")

    def require_same_decision(self, resolution: str, patch: dict[str, Any]) -> None:
        """Preserve JSON types as well as values while ignoring object key order."""
        if self.resolution != resolution or json.dumps(self.user_patch_payload, sort_keys=True) != json.dumps(
            patch, sort_keys=True
        ):
            raise ResearchCheckpointConflict("checkpoint_decision_conflict")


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


class ResearchCheckpointConflict(ResearchPhaseChangedError):
    """The current Research state cannot accept this checkpoint decision."""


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
    def _schema_version(conn: sqlite3.Connection) -> int:
        try:
            row = conn.execute("SELECT version FROM research_schema_version WHERE id = 1").fetchone()
        except sqlite3.OperationalError as exc:
            if str(exc) != "no such table: research_schema_version":
                raise
            return 0
        if row and row[0] not in (1, 2):
            raise RuntimeError(f"Unsupported research schema version {row[0]}")
        return int(row[0]) if row else 0

    @classmethod
    def _ensure_schema(cls, conn: sqlite3.Connection) -> None:
        # Read the marker from this connection, so restoring a file at the same owner
        # path also restores its migration state. Phase-writer authority stays per instance.
        if cls._schema_version(conn) >= 2:
            return
        conn.execute("BEGIN IMMEDIATE")
        version = cls._schema_version(conn)
        if version < 1:
            # These are fixed table/index declarations. executescript would implicitly
            # commit the writer lock before the legacy ALTERs and the version marker.
            statements = """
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
            for statement in statements.split(";"):
                if statement.strip():
                    conn.execute(statement)
            columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info('research_sessions')").fetchall()}
            if "phase_dispatch_json" not in columns:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN phase_dispatch_json TEXT NOT NULL DEFAULT '{}'")
            if "provider_overrides_json" not in columns:
                conn.execute(
                    "ALTER TABLE research_sessions ADD COLUMN provider_overrides_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "follow_up_json" not in columns:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN follow_up_json TEXT NOT NULL DEFAULT '{}'")
            if "control_state" not in columns:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN control_state TEXT NOT NULL DEFAULT 'running'")
            if "progress_percent" not in columns:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN progress_percent REAL")
            if "progress_message" not in columns:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN progress_message TEXT")

            conn.execute("CREATE TABLE IF NOT EXISTS research_schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)")
            conn.execute("INSERT INTO research_schema_version (id, version) VALUES (1, 1)")
            version = 1

        if version < 2:
            conn.execute(
                """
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
            )
            conn.execute("UPDATE research_schema_version SET version = 2 WHERE id = 1")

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
    ) -> ResearchSessionRow:
        with self._transaction() as conn:
            return self._insert_session(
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

    @staticmethod
    def _require_session_owner(conn: sqlite3.Connection, session_id: str, owner_user_id: str) -> None:
        """Bind research child writes to the owner of the parent session."""
        if conn.execute(
            "SELECT 1 FROM research_sessions WHERE id = ? AND owner_user_id = ?", (session_id, str(owner_user_id))
        ).fetchone() is None:
            raise KeyError(session_id)

    def create_chat_handoff(
        self,
        *,
        session_id: str,
        owner_user_id: str,
        chat_id: str,
        launch_message_id: str | None = None,
    ) -> ResearchChatHandoffRow:
        now = _utc_now()
        with self._transaction() as conn:
            self._require_session_owner(conn, session_id, owner_user_id)
            conn.execute(
                """
                INSERT INTO research_chat_handoffs (
                    session_id, owner_user_id, chat_id, launch_message_id,
                    handoff_status, delivered_chat_message_id, delivered_notification_id,
                    last_error, created_at, updated_at, delivered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    str(owner_user_id),
                    chat_id,
                    launch_message_id,
                    "pending",
                    None,
                    None,
                    None,
                    now,
                    now,
                    None,
                ),
            )
        handoff = self.get_chat_handoff(session_id)
        if handoff is None:
            raise RuntimeError("failed_to_create_research_chat_handoff")
        return handoff

    def get_chat_handoff(self, session_id: str) -> ResearchChatHandoffRow | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT h.* FROM research_chat_handoffs h JOIN research_sessions s "
                "ON s.id = h.session_id AND s.owner_user_id = h.owner_user_id WHERE h.session_id = ?",
                (session_id,),
            ).fetchone()
        return self._chat_handoff_from_row(row)

    def list_chat_linked_runs(
        self,
        *,
        owner_user_id: str,
        chat_id: str,
        terminal_limit: int = 10,
    ) -> list[ResearchChatLinkedRunRow]:
        bounded_terminal_limit = max(0, int(terminal_limit))
        with self._transaction() as conn:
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

    def reserve_chat_handoff(self, handoff: ResearchChatHandoffRow, *, chat_available: bool) -> str:
        """Pin one channel before a cross-database write, including across worker restarts."""
        with self._transaction() as conn:
            row = conn.execute(
                """
                UPDATE research_chat_handoffs
                SET handoff_status = ?, updated_at = ?
                WHERE session_id = ? AND owner_user_id = ? AND chat_id = ? AND handoff_status = 'pending'
                RETURNING handoff_status
                """,
                (
                    "pending_chat" if chat_available else "pending_notification",
                    _utc_now(),
                    handoff.session_id,
                    handoff.owner_user_id,
                    handoff.chat_id,
                ),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT handoff_status FROM research_chat_handoffs
                    WHERE session_id = ? AND owner_user_id = ? AND chat_id = ?
                    """,
                    (handoff.session_id, handoff.owner_user_id, handoff.chat_id),
                ).fetchone()
            if row is None:
                raise KeyError(handoff.session_id)
            return str(row["handoff_status"])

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
                WHERE session_id = ? AND handoff_status = 'pending_chat'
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
                WHERE session_id = ? AND handoff_status = 'pending_notification'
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
                WHERE session_id = ? AND handoff_status = 'pending'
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
        dispatch = json.dumps(phase_dispatch_json, sort_keys=True, allow_nan=False)
        previous_dispatch = json.dumps(expected.phase_dispatch_json, sort_keys=True, allow_nan=False)
        self._assert_phase_writer(conn)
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
            if current_checkpoint != checkpoint:
                raise ResearchCheckpointConflict("checkpoint_approval_not_allowed")
            checkpoint.require_active_pending(expected)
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
        """Record a decision without dispatching work. Never replace a committed decision."""
        patch = user_patch_payload or {}
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            checkpoint = self._checkpoint_from_row(
                conn.execute("SELECT * FROM research_checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
            )
            if checkpoint is None:
                raise KeyError(checkpoint_id)
            if checkpoint.status == "resolved":
                checkpoint.require_same_decision(resolution, patch)
                return checkpoint
            session = self._session_from_row(
                conn.execute("SELECT * FROM research_sessions WHERE id = ?", (checkpoint.session_id,)).fetchone()
            )
            if session is None:
                raise KeyError(checkpoint.session_id)
            checkpoint.require_active_pending(session)
            now = _utc_now()
            conn.execute(
                """UPDATE research_checkpoints
                   SET status = 'resolved', resolution = ?, user_patch_payload = ?, resolved_at = ?
                   WHERE id = ? AND status = 'pending'""",
                (resolution, json.dumps(patch, sort_keys=True), now, checkpoint_id),
            )
            resolved = self._checkpoint_from_row(
                conn.execute("SELECT * FROM research_checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
            )
            if resolved is None:
                raise KeyError(checkpoint_id)
            return resolved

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
        self._require_session_owner(conn, session_id, owner_user_id)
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

    def get_latest_artifact(self, session_id: str, artifact_name: str) -> ResearchArtifactRow | None:
        """Read one named manifest row, breaking legacy ties by creation time and insertion order."""
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM research_artifacts
                WHERE session_id = ? AND artifact_name = ?
                ORDER BY artifact_version DESC, created_at DESC, rowid ASC
                LIMIT 1
                """,
                (session_id, artifact_name),
            ).fetchone()
        return self._artifact_from_row(row)

    def list_artifacts(self, session_id: str) -> list[ResearchArtifactRow]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM research_artifacts
                WHERE session_id = ?
                ORDER BY artifact_name ASC, artifact_version DESC, created_at DESC, rowid ASC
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
