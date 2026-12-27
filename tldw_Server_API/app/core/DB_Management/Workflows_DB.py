"""
Workflows database adapter (SQLite by default).

Provides minimal persistence for workflow definitions, runs and events
to support v0.1 engine scaffolding.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.config_sections.database import workflow_artifact_retention_days
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Utils.backoff import capped_exponential_delay
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

from .backends.base import (
    BackendType,
    DatabaseBackend,
    QueryResult,
)
from .backends.base import (
    DatabaseError as BackendDatabaseError,
)
from .backends.query_utils import (
    prepare_backend_many_statement,
    prepare_backend_statement,
)
from .sqlite_policy import configure_sqlite_connection

if TYPE_CHECKING:
    from .backends.postgresql_backend import PostgreSQLConnectionPool

_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    sqlite3.Error,
    BackendDatabaseError,
)


class WorkflowsSchemaError(RuntimeError):
    """Raised when workflow schema initialization or migration fails."""

    pass


DEFAULT_DB_PATH = DatabasePaths.get_workflows_db_path(DatabasePaths.get_single_user_id())


_INSERT_STEP_ATTEMPT = """
    INSERT INTO workflow_step_attempts(
        attempt_id, tenant_id, run_id, step_run_id, step_id, attempt_number, status, metadata_json, started_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


WORKFLOWS_POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    id SERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    owner_id TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'private',
    description TEXT,
    tags TEXT,
    definition_json TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    UNIQUE (tenant_id, name, version)
);

    CREATE TABLE IF NOT EXISTS workflow_runs (
        run_id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        workflow_id INTEGER,
        status TEXT NOT NULL,
        status_reason TEXT,
        user_id TEXT NOT NULL,
        inputs_json TEXT NOT NULL,
        outputs_json TEXT,
        error TEXT,
        duration_ms INTEGER,
        created_at TIMESTAMPTZ NOT NULL,
        started_at TIMESTAMPTZ,
        ended_at TIMESTAMPTZ,
        definition_version INTEGER,
        definition_snapshot_json TEXT,
        idempotency_key TEXT,
        session_id TEXT,
        validation_mode TEXT DEFAULT 'block',
        metadata_json TEXT,
        tokens_input INTEGER,
        tokens_output INTEGER,
        cost_usd DOUBLE PRECISION,
        cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
        FOREIGN KEY (workflow_id) REFERENCES workflows(id)
    );

CREATE TABLE IF NOT EXISTS workflow_step_runs (
    step_run_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    name TEXT,
    type TEXT,
    status TEXT,
    attempt INTEGER DEFAULT 0,
    started_at TIMESTAMPTZ,
    ended_at TIMESTAMPTZ,
    inputs_json TEXT,
    outputs_json TEXT,
    error TEXT,
    decision TEXT,
    assigned_to TEXT,
    approved_by TEXT,
    approved_at TIMESTAMPTZ,
    review_comment TEXT,
    locked_by TEXT,
    locked_at TIMESTAMPTZ,
    lock_expires_at TIMESTAMPTZ,
    heartbeat_at TIMESTAMPTZ,
    pid INTEGER,
    pgid INTEGER,
    workdir TEXT,
    stdout_path TEXT,
    stderr_path TEXT,
    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workflow_step_attempts (
    attempt_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step_run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    reason_code_core TEXT,
    reason_code_detail TEXT,
    retryable BOOLEAN,
    error_summary TEXT,
    metadata_json JSONB,
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    UNIQUE (step_run_id, attempt_number),
    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (step_run_id) REFERENCES workflow_step_runs(step_run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workflow_events (
    event_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step_run_id TEXT,
    event_seq INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload_json JSONB,
    created_at TIMESTAMPTZ NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workflow_artifacts (
    artifact_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step_run_id TEXT,
    type TEXT,
    uri TEXT,
    size_bytes BIGINT,
    mime_type TEXT,
    checksum_sha256 TEXT,
    encryption TEXT,
    owned_by TEXT,
    metadata_json TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workflow_research_waits (
    wait_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    workflow_run_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    research_run_id TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    checkpoint_type TEXT NOT NULL,
    wait_status TEXT NOT NULL,
    wait_payload_json TEXT NOT NULL,
    active_poll_seconds DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    resumed_at TIMESTAMPTZ,
    FOREIGN KEY (workflow_run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_workflows_owner ON workflows(owner_id);
CREATE INDEX IF NOT EXISTS idx_runs_status ON workflow_runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_idempotency_lookup ON workflow_runs(tenant_id, user_id, idempotency_key, created_at);
CREATE INDEX IF NOT EXISTS idx_step_attempts_run_attempts ON workflow_step_attempts(run_id, attempt_number, started_at);
CREATE INDEX IF NOT EXISTS idx_step_attempts_run_step_attempts ON workflow_step_attempts(run_id, step_id, attempt_number, started_at);
CREATE INDEX IF NOT EXISTS idx_step_attempts_step_run_attempts ON workflow_step_attempts(step_run_id, attempt_number, started_at);
    CREATE INDEX IF NOT EXISTS idx_events_run_seq ON workflow_events(run_id, event_seq);
CREATE UNIQUE INDEX IF NOT EXISTS ux_workflow_research_wait_run_step ON workflow_research_waits(workflow_run_id, step_id);
CREATE INDEX IF NOT EXISTS idx_workflow_research_wait_lookup ON workflow_research_waits(research_run_id, checkpoint_id, wait_status);

-- Ensure uniqueness of per-run event sequence
    CREATE UNIQUE INDEX IF NOT EXISTS ux_events_run_seq ON workflow_events(run_id, event_seq);

-- Partial indexes on hot statuses for faster lookups
    CREATE INDEX IF NOT EXISTS idx_runs_status_running ON workflow_runs(status) WHERE status = 'running';
    CREATE INDEX IF NOT EXISTS idx_runs_status_queued ON workflow_runs(status) WHERE status = 'queued';
    CREATE INDEX IF NOT EXISTS idx_runs_status_succeeded ON workflow_runs(status) WHERE status = 'succeeded';
    CREATE INDEX IF NOT EXISTS idx_runs_status_failed ON workflow_runs(status) WHERE status = 'failed';

-- Per-run event sequence counters (optional optimization)
    CREATE TABLE IF NOT EXISTS workflow_event_counters (
        run_id TEXT PRIMARY KEY,
        next_seq INTEGER NOT NULL
    );

    -- Dead-letter queue for webhook deliveries (optional retry worker)
    CREATE TABLE IF NOT EXISTS workflow_webhook_dlq (
        id BIGSERIAL PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        url TEXT NOT NULL,
        body_json TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at TIMESTAMPTZ,
        lease_token TEXT,
        last_error TEXT,
        created_at TIMESTAMPTZ NOT NULL
    );
"""


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sqlite_workflow_utc(value: str | None) -> str | None:
    """Normalize historical SQLite retry timestamps without losing their microseconds."""
    try:
        instant = parse_iso_utc(value)
    except OverflowError:
        return None
    return instant.isoformat(timespec="microseconds") if instant is not None else None


def _json_default(value: Any) -> str:
    """Store a date or datetime as ISO text: PostgreSQL rows carry them where SQLite rows carry text."""
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _workflows_idempotency_ttl_hours() -> int:
    """Return idempotency TTL in hours for workflow runs."""
    raw = os.getenv("WORKFLOWS_IDEMPOTENCY_TTL_HOURS", "24")
    try:
        ttl = int(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid WORKFLOWS_IDEMPOTENCY_TTL_HOURS={}; defaulting to 24", raw)
        ttl = 24
    return max(1, ttl)


class WorkflowRowAdapter:
    """Row wrapper that mimics sqlite3.Row semantics for backend results."""

    __slots__ = ("_mapping", "_columns")

    def __init__(self, mapping: dict[str, Any], columns: tuple[str, ...]):
        self._mapping = mapping
        self._columns = columns

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            column = self._columns[key]
            return self._mapping.get(column)
        return self._mapping.get(key)

    def __iter__(self):
        return iter(self.items())

    def items(self):
        for column in self._columns:
            yield column, self._mapping.get(column)

    def keys(self) -> tuple[str, ...]:
        return self._columns

    def get(self, key: str, default: Any = None) -> Any:
        return self._mapping.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._mapping)


class WorkflowsBackendCursorAdapter:
    """Adapter that provides sqlite-like fetch methods for backend QueryResult."""

    def __init__(self, result: QueryResult):
        self._result = result
        self._rows = self._build_rows(result)
        self._index = 0
        self.description = result.description or []

    def _build_rows(self, result: QueryResult) -> list[WorkflowRowAdapter]:
        rows: list[WorkflowRowAdapter] = []
        columns: tuple[str, ...] = ()
        if result.description:
            columns = tuple(desc[0] for desc in result.description if desc)
        for mapping in result.rows:
            mapping_dict = dict(mapping)
            if not columns:
                columns = tuple(mapping_dict.keys())
            rows.append(WorkflowRowAdapter(mapping_dict, columns))
        return rows

    def fetchone(self) -> WorkflowRowAdapter | None:
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self) -> list[WorkflowRowAdapter]:
        if self._index >= len(self._rows):
            return []
        rows = self._rows[self._index :]
        self._index = len(self._rows)
        return rows

    def fetchmany(self, size: int | None = None) -> list[WorkflowRowAdapter]:
        if size is None or size <= 0:
            size = len(self._rows) - self._index
        rows = self._rows[self._index : self._index + size]
        self._index += len(rows)
        return rows

    def close(self) -> None:
        self._rows = []
        self._index = 0


class WorkflowsBackendCursor:
    """Cursor wrapper that routes SQL through a DatabaseBackend."""

    def __init__(self, db: WorkflowsDatabase):
        self._db = db
        self._adapter: WorkflowsBackendCursorAdapter | None = None
        self.rowcount: int = -1
        self.lastrowid: int | None = None
        self.description: Sequence[Sequence[Any]] | None = None

    def _requires_returning(self, query: str) -> bool:
        stripped = query.lstrip().upper()
        return stripped.startswith("INSERT")

    def execute(self, query: str, params: Any | None = None):
        backend = self._db.backend
        if backend is None:
            raise RuntimeError("Backend cursor cannot execute without a backend instance")

        ensure_returning = self._requires_returning(query)
        prepared_query, prepared_params = prepare_backend_statement(
            backend.backend_type,
            query,
            params,
            apply_default_transform=True,
            ensure_returning=ensure_returning,
        )

        conn = None
        try:
            conn = backend.get_pool().get_connection()
            result = backend.execute(prepared_query, prepared_params, connection=conn)
        finally:
            if conn is not None:
                backend.get_pool().return_connection(conn)

        self._adapter = WorkflowsBackendCursorAdapter(result)
        self.rowcount = result.rowcount
        self.lastrowid = result.lastrowid
        self.description = result.description
        return self

    def executemany(self, query: str, params_list: list[Any]):
        backend = self._db.backend
        if backend is None:
            raise RuntimeError("Backend cursor cannot execute without a backend instance")

        prepared_query, prepared_params_list = prepare_backend_many_statement(
            backend.backend_type,
            query,
            params_list,
            apply_default_transform=True,
        )

        conn = None
        try:
            conn = backend.get_pool().get_connection()
            result = backend.execute_many(prepared_query, prepared_params_list, connection=conn)
        finally:
            if conn is not None:
                backend.get_pool().return_connection(conn)

        self._adapter = WorkflowsBackendCursorAdapter(result)
        self.rowcount = result.rowcount
        self.lastrowid = result.lastrowid
        self.description = result.description
        return self

    def fetchone(self):
        if not self._adapter:
            return None
        return self._adapter.fetchone()

    def fetchall(self):
        if not self._adapter:
            return []
        return self._adapter.fetchall()

    def fetchmany(self, size: int | None = None):
        if not self._adapter:
            return []
        return self._adapter.fetchmany(size)

    def close(self) -> None:
        if self._adapter:
            self._adapter.close()
        self._adapter = None
        self.rowcount = -1
        self.lastrowid = None
        self.description = None


class WorkflowsBackendConnection:
    """Connection shim exposing sqlite-style helpers for backend usage."""

    def __init__(self, db: WorkflowsDatabase) -> None:
        self._db = db

    def cursor(self) -> WorkflowsBackendCursor:
        return WorkflowsBackendCursor(self._db)

    def execute(self, query: str, params: Any | None = None):
        cursor = self.cursor()
        return cursor.execute(query, params)

    def executemany(self, query: str, params_list: list[Any]):
        cursor = self.cursor()
        return cursor.executemany(query, params_list)

    def commit(self) -> None:  # pragma: no cover - compatibility
        return None

    def rollback(self) -> None:  # pragma: no cover - compatibility
        return None

    def close(self) -> None:  # pragma: no cover - compatibility
        return None


@dataclass
class WorkflowEventSummary:
    """Run-wide totals and the last five event types in replay order."""

    event_count: int
    latest_event_seq: int
    webhook_delivery_count: int
    latest_event_types: list[str]


@dataclass
class WorkflowDefinition:
    id: int
    tenant_id: str
    name: str
    version: int
    owner_id: str
    visibility: str
    description: str | None
    tags: str | None
    definition_json: str
    created_at: str
    updated_at: str
    is_active: int


@dataclass
class WorkflowRun:
    run_id: str
    tenant_id: str
    workflow_id: int | None
    status: str
    status_reason: str | None
    user_id: str
    inputs_json: str
    outputs_json: str | None
    error: str | None
    duration_ms: int | None
    created_at: str
    started_at: str | None
    ended_at: str | None
    definition_version: int | None
    definition_snapshot_json: str | None
    idempotency_key: str | None
    session_id: str | None
    metadata_json: str | None = None
    cancel_requested: int | None = 0
    # Accounting fields (nullable)
    tokens_input: int | None = None
    tokens_output: int | None = None
    cost_usd: float | None = None
    validation_mode: str | None = "block"


@dataclass(frozen=True)
class WorkflowSubmissionReservation:
    """A recoverable quota operation and its current scheduler-handoff owner."""

    tenant_id: str
    user_id: str
    run_id: str
    created_at: datetime
    owner_token: str
    published: WorkflowRun | None = None


_WORKFLOW_SUBMISSION_SCHEMA = """
    CREATE TABLE IF NOT EXISTS workflow_submission_reservations (
        tenant_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        run_id TEXT NOT NULL PRIMARY KEY,
        created_at TEXT NOT NULL,
        owner_token TEXT NOT NULL,
        lease_until TEXT NOT NULL,
        CONSTRAINT ux_workflow_submission_scope UNIQUE (tenant_id, user_id, idempotency_key)
    )
"""


class WorkflowsDatabase:
    _CURRENT_SCHEMA_VERSION = 11
    # A partial restore can leave a current marker without the tables it describes.
    _REQUIRED_TABLES = frozenset(
        {
            "workflows",
            "workflow_runs",
            "workflow_step_runs",
            "workflow_step_attempts",
            "workflow_events",
            "workflow_artifacts",
            "workflow_research_waits",
            "workflow_event_counters",
            "workflow_webhook_dlq",
            "workflow_submission_reservations",
        }
    )
    SUBMISSION_LEASE_SECONDS = 30
    """Workflow persistence adapter supporting SQLite and DatabaseBackend instances."""

    def __init__(
        self,
        db_path: str | None = None,
        *,
        backend: DatabaseBackend | None = None,
        schema_connection: Any | None = None,
    ) -> None:
        self.backend: DatabaseBackend | None = None
        self.backend_type: BackendType = BackendType.SQLITE
        self._conn: sqlite3.Connection | WorkflowsBackendConnection | None
        self._conn_lock = threading.RLock()

        if backend and backend.backend_type == BackendType.POSTGRESQL:
            self.backend = backend
            self.backend_type = backend.backend_type
            self.db_path = str(db_path or DEFAULT_DB_PATH)
            self._conn = WorkflowsBackendConnection(self)
            self._initialize_schema_backend(schema_connection)
            logger.debug("Workflows DB initialized using {} backend", self.backend_type.value)
            return

        # Fallback to SQLite path (default behaviour)
        url = os.getenv("DATABASE_URL_WORKFLOWS", "").strip()
        if not db_path and url:
            if url.startswith("sqlite://"):
                path = url.split("sqlite://", 1)[1]
                resolved = path if path.startswith("/") and not path.startswith("//") else path.lstrip("/")
                db_path = resolved or str(DEFAULT_DB_PATH)
            else:
                logger.warning(
                    'DATABASE_URL_WORKFLOWS={} is not a supported SQLite URI; falling back to default path',
                    url,
                )

        self.db_path = str(db_path or DEFAULT_DB_PATH)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Shared statement caches can return another thread's row (CPython #118172).
        primary = sqlite3.connect(self.db_path, check_same_thread=False, cached_statements=0)
        self._conn = primary
        self._sqlite_pool: list[sqlite3.Connection] = []
        # Scheduled engines retain their adapter beyond the request. Close handles
        # when its last owner releases it, even if sqlite3 still has reference cycles.
        self._close_sqlite = weakref.finalize(self, self._close_handles, primary, self._sqlite_pool)
        try:
            self._configure_sqlite()
        except BaseException:
            self.close()
            raise
        logger.debug(f"Workflows DB initialized at {self.db_path}")

    def _configure_sqlite(self) -> None:
        conn = self._conn
        if not isinstance(conn, sqlite3.Connection):
            raise RuntimeError("SQLite connection is not initialized")
        conn.row_factory = sqlite3.Row
        conn.create_function("workflow_utc", 1, _sqlite_workflow_utc, deterministic=True)
        current = self._get_sqlite_schema_version()
        self._enable_wal()
        if current < self._CURRENT_SCHEMA_VERSION:
            self._create_schema()
        # Optional lightweight SQLite connection pool for high-churn operations
        try:
            pool_size = int(os.getenv("WORKFLOWS_SQLITE_POOL_SIZE", "0"))
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pool_size = 0
        if pool_size and pool_size > 0:
            for _ in range(max(0, pool_size - 1)):
                c = sqlite3.connect(self.db_path, check_same_thread=False, cached_statements=0)
                self._sqlite_pool.append(c)
                c.row_factory = sqlite3.Row
                try:
                    configure_sqlite_connection(c)
                    c.execute("PRAGMA wal_autocheckpoint=1000;")
                except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                    pass

    # ------------------------------------------------------------------
    # Backend helpers
    # ------------------------------------------------------------------

    def _using_backend(self) -> bool:
        return self.backend is not None and self.backend_type == BackendType.POSTGRESQL

    def _execute_backend(
        self,
        query: str,
        params: Any | None = None,
        *,
        connection: Any = None,
        ensure_returning: bool = False,
    ) -> QueryResult:
        if not self.backend:
            raise RuntimeError("Backend execution requested without configured backend")

        prepared_query, prepared_params = prepare_backend_statement(
            self.backend.backend_type,
            query,
            params,
            apply_default_transform=True,
            ensure_returning=ensure_returning,
        )
        return self._postgres_backend.execute(
            prepared_query,
            prepared_params,
            connection=connection,
        )

    def _execute_backend_many(
        self,
        query: str,
        params_list: Sequence[Any],
        *,
        connection: Any = None,
    ) -> QueryResult:
        if not self.backend:
            raise RuntimeError("Backend execution requested without configured backend")

        prepared_query, prepared_params_list = prepare_backend_many_statement(
            self.backend.backend_type,
            query,
            params_list,
            apply_default_transform=True,
        )
        return self.backend.execute_many(
            prepared_query,
            prepared_params_list,
            connection=connection,
        )

    @staticmethod
    def _rows_from_result(result: QueryResult) -> list[WorkflowRowAdapter]:
        adapter = WorkflowsBackendCursorAdapter(result)
        rows = adapter.fetchall()
        adapter.close()
        return rows

    @staticmethod
    def _row_from_result(result: QueryResult) -> WorkflowRowAdapter | None:
        adapter = WorkflowsBackendCursorAdapter(result)
        row = adapter.fetchone()
        adapter.close()
        return row

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        if isinstance(row, WorkflowRowAdapter):
            return row.to_dict()
        return dict(row)

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _close_handles(primary: sqlite3.Connection, pool: list[sqlite3.Connection]) -> None:
        """Release all owned SQLite connections exactly once."""
        for connection in pool:
            with contextlib.suppress(sqlite3.Error):
                connection.close()
        pool.clear()
        primary.close()

    def close(self) -> None:
        """Release owned SQLite handles. The injected PostgreSQL pool belongs to its caller."""
        if not self._using_backend():
            self._close_sqlite()
            self._conn = None

    def close_connection(self) -> None:
        """Backward-compatible alias expected by older callers/tests."""
        self.close()

    @property
    def _sqlite_connection(self) -> sqlite3.Connection:
        conn = self._conn
        if conn is None or isinstance(conn, WorkflowsBackendConnection):
            raise RuntimeError("An open SQLite connection is required")
        return conn

    @property
    def _postgres_backend(self) -> DatabaseBackend:
        if self.backend is None:
            raise RuntimeError("A PostgreSQL backend is required")
        return self.backend

    def _enable_wal(self) -> None:
        try:
            configure_sqlite_connection(self._sqlite_connection)
            self._sqlite_connection.execute("PRAGMA wal_autocheckpoint=1000;")
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to enable WAL on workflows DB: {e}")

    @classmethod
    def probe_schema(
        cls, *, db_path: str | Path, backend: DatabaseBackend | None
    ) -> dict[str, int | None]:
        """Read readiness without creating an adapter, opening a writer or running migrations."""
        if backend is None or backend.backend_type != BackendType.POSTGRESQL:
            path = Path(db_path)
            # SQLite is provisioned lazily. Keep the existing optional metadata contract.
            if path.exists():
                uri = path.resolve().as_uri() + "?mode=ro"
                with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as reader:
                    cls._read_sqlite_schema_version(reader)
            return {"schema_version": None, "expected_version": None}

        pool = cast("PostgreSQLConnectionPool", backend.get_pool())
        with pool.connection(timeout=1.0) as reader:
            with backend.transaction(connection=reader) as conn:
                backend.execute("SET TRANSACTION READ ONLY", connection=conn)
                backend.execute("SET LOCAL statement_timeout = '1s'", connection=conn)
                if cls._can_migrate_backend(backend, conn):
                    version = cls._read_backend_schema_version(backend, conn)
                else:
                    cls._validate_serving_schema_backend(backend, conn)
                    version = cls._CURRENT_SCHEMA_VERSION
                return {"schema_version": version, "expected_version": cls._CURRENT_SCHEMA_VERSION}

    def health_probe(self) -> dict[str, int | None]:
        """Run a trivial query; report schema/expected versions (backend deployments only).

        Raises on connectivity failure. A failure to read the version is not fatal.
        """
        if not self._using_backend():
            self._sqlite_connection.cursor().execute("SELECT 1").fetchone()
            return {"schema_version": None, "expected_version": None}
        with self._postgres_backend.transaction() as conn:
            self._execute_backend("SELECT 1", None, connection=conn)
            try:
                return {
                    "schema_version": self._read_backend_schema_version(self._postgres_backend, conn),
                    "expected_version": int(self._CURRENT_SCHEMA_VERSION),
                }
            except Exception:  # noqa: BLE001 - version is informational
                return {"schema_version": None, "expected_version": None}

    @classmethod
    def _read_backend_schema_version(
        cls, backend: DatabaseBackend, conn: Any, *, allow_uninitialized: bool = False
    ) -> int:
        """Read the owner-provisioned migration row without creating or updating it."""
        result = backend.execute(
            "SELECT version, (SELECT count(*) FROM pg_class "
            "WHERE relnamespace='public'::regnamespace AND relkind IN ('r', 'p') "
            "AND relname=ANY(%s)) AS table_count FROM public.workflow_schema_version LIMIT 2",
            (sorted(cls._REQUIRED_TABLES),),
            connection=conn,
        )
        if allow_uninitialized and not result.rows:
            return 0
        if len(result.rows) != 1:
            raise WorkflowsSchemaError("Workflows migration version requires owner initialization")
        value = result.one["version"]
        if type(value) is not int:
            raise WorkflowsSchemaError("Workflows migration version must be an integer")
        if value == cls._CURRENT_SCHEMA_VERSION and result.one["table_count"] != len(cls._REQUIRED_TABLES):
            raise WorkflowsSchemaError("Workflows schema is incomplete")
        return value

    @classmethod
    def _validate_serving_schema_backend(cls, backend: DatabaseBackend, conn: Any) -> None:
        """Require owner-migrated tables before an ordinary role serves data."""
        try:
            if cls._read_backend_schema_version(backend, conn) != cls._CURRENT_SCHEMA_VERSION:
                raise WorkflowsSchemaError("Workflows schema requires owner migration")
            if backend.execute(
                "SELECT has_table_privilege(current_user, 'public.workflow_schema_version', "
                "'INSERT,UPDATE,DELETE,TRUNCATE') OR "
                "has_any_column_privilege(current_user,'public.workflow_schema_version','INSERT,UPDATE')",
                connection=conn,
            ).scalar:
                raise WorkflowsSchemaError("Workflows runtime migration-version authority is unsafe")
            if not backend.execute(
                "SELECT relrowsecurity AND relforcerowsecurity AND EXISTS "
                "(SELECT 1 FROM pg_policy WHERE polrelid = c.oid AND polname = 'submission_owner') "
                "FROM pg_class c WHERE oid = to_regclass('public.workflow_submission_reservations')",
                connection=conn,
            ).scalar:
                raise WorkflowsSchemaError("Workflow submission isolation requires owner migration")
            for query in (
                "SELECT id,tenant_id,name,version,owner_id,visibility,description,tags,definition_json,"
                "created_at,updated_at,is_active FROM public.workflows LIMIT 0",
                "SELECT run_id,tenant_id,workflow_id,status,status_reason,user_id,inputs_json,outputs_json,error,"
                "duration_ms,created_at,started_at,ended_at,definition_version,definition_snapshot_json,"
                "idempotency_key,session_id,validation_mode,metadata_json,tokens_input,tokens_output,cost_usd,"
                "cancel_requested FROM public.workflow_runs LIMIT 0",
                "SELECT tenant_id,user_id,idempotency_key,run_id,created_at,owner_token,lease_until "
                "FROM public.workflow_submission_reservations LIMIT 0",
                "SELECT step_run_id,tenant_id,run_id,step_id,name,type,status,attempt,started_at,ended_at,"
                "inputs_json,outputs_json,error,decision,assigned_to,approved_by,approved_at,review_comment,"
                "locked_by,locked_at,lock_expires_at,heartbeat_at,pid,pgid,workdir,stdout_path,stderr_path "
                "FROM public.workflow_step_runs LIMIT 0",
                "SELECT attempt_id,tenant_id,run_id,step_run_id,step_id,attempt_number,status,reason_code_core,"
                "reason_code_detail,retryable,error_summary,metadata_json,started_at,ended_at "
                "FROM public.workflow_step_attempts LIMIT 0",
                "SELECT event_id,tenant_id,run_id,step_run_id,event_seq,event_type,payload_json,created_at "
                "FROM public.workflow_events LIMIT 0",
                "SELECT artifact_id,tenant_id,run_id,step_run_id,type,uri,size_bytes,mime_type,checksum_sha256,"
                "encryption,owned_by,metadata_json,created_at FROM public.workflow_artifacts LIMIT 0",
                "SELECT wait_id,tenant_id,workflow_run_id,step_id,research_run_id,checkpoint_id,checkpoint_type,"
                "wait_status,wait_payload_json,active_poll_seconds,created_at,updated_at,resumed_at "
                "FROM public.workflow_research_waits LIMIT 0",
                "SELECT run_id,next_seq FROM public.workflow_event_counters LIMIT 0",
                "SELECT id,tenant_id,run_id,url,body_json,attempts,next_attempt_at,last_error,created_at,lease_token "
                "FROM public.workflow_webhook_dlq LIMIT 0",
            ):
                backend.execute(query, connection=conn)
            indexes = {
                row["name"]: row
                for row in backend.execute(
                    "SELECT i.relname AS name,t.relname AS table_name,x.indisvalid AND x.indisready AS ready,"
                    "x.indisunique AS is_unique, x.indimmediate AS immediate, pg_get_expr(x.indpred,x.indrelid) AS predicate, "
                    "pg_get_expr(x.indexprs,x.indrelid) AS expressions, "
                    "ARRAY(SELECT a.attname FROM unnest(x.indkey) WITH ORDINALITY AS k(number,position) "
                    "LEFT JOIN pg_attribute a ON a.attrelid=t.oid AND a.attnum=k.number "
                    "WHERE k.position<=x.indnkeyatts ORDER BY k.position) AS columns "
                    "FROM pg_index x JOIN pg_class i ON i.oid=x.indexrelid "
                    "JOIN pg_class t ON t.oid=x.indrelid JOIN pg_namespace n ON n.oid=t.relnamespace "
                    "WHERE n.nspname='public'",
                    connection=conn,
                ).rows
            }
            required = {
                "ux_workflow_submission_scope": "workflow_submission_reservations",
                "idx_workflows_owner": "workflows",
                "idx_runs_status": "workflow_runs",
                "idx_runs_idempotency_lookup": "workflow_runs",
                "idx_step_attempts_run_attempts": "workflow_step_attempts",
                "idx_step_attempts_run_step_attempts": "workflow_step_attempts",
                "idx_step_attempts_step_run_attempts": "workflow_step_attempts",
                "idx_events_run_seq": "workflow_events",
                "ux_workflow_research_wait_run_step": "workflow_research_waits",
                "idx_workflow_research_wait_lookup": "workflow_research_waits",
                "ux_events_run_seq": "workflow_events",
                "idx_runs_status_running": "workflow_runs",
                "idx_runs_status_queued": "workflow_runs",
                "idx_runs_status_succeeded": "workflow_runs",
                "idx_runs_status_failed": "workflow_runs",
            }
            for name, table in required.items():
                row = indexes.get(name)
                if (
                    not row
                    or not row["ready"]
                    or row["table_name"] != table
                    or (name.startswith("ux_") and not row["is_unique"])
                ):
                    raise WorkflowsSchemaError("Workflows indexes require owner migration")
            for name, keys in (
                ("ux_workflow_submission_scope", ("tenant_id", "user_id", "idempotency_key")),
                ("ux_events_run_seq", ("run_id", "event_seq")),
                ("ux_workflow_research_wait_run_step", ("workflow_run_id", "step_id")),
            ):
                row = indexes[name]
                if (
                    not row["immediate"]
                    or tuple(row["columns"]) != keys
                    or row["predicate"] is not None
                    or row["expressions"] is not None
                ):
                    raise WorkflowsSchemaError("Workflows uniqueness requires owner migration")
        except BackendDatabaseError as exc:
            raise WorkflowsSchemaError("Workflows schema requires owner migration or runtime access") from exc

    def _set_backend_schema_version(self, conn, version: int) -> None:
        if not self.backend:
            return

        backend = self.backend
        ident = backend.escape_identifier
        result = backend.execute(
            f"UPDATE {ident('workflow_schema_version')} SET version = %s",  # nosec B608
            (int(version),),
            connection=conn,
        )
        if result.rowcount == 0:
            backend.execute(
                f"INSERT INTO {ident('workflow_schema_version')} (version) VALUES (%s)",  # nosec B608
                (int(version),),
                connection=conn,
            )

    def _run_backend_migrations(self, conn, current_version: int, target_version: int) -> int:
        if not self.backend:
            return current_version

        migrations = self._get_backend_migrations()
        applied_version = current_version

        for version in sorted(migrations.keys()):
            if applied_version < version <= target_version:
                migrations[version](conn)
                self._set_backend_schema_version(conn, version)
                applied_version = version

        if applied_version < target_version:
            raise WorkflowsSchemaError(
                f"Incomplete migration path for workflows backend schema (reached {applied_version}, expected {target_version})."
            )

        return applied_version

    @staticmethod
    def _step_attempt_migration_score(row: dict[str, Any]) -> tuple[bool, str, str, str]:
        return (
            row.get("ended_at") is not None,
            str(row.get("ended_at") or row.get("started_at") or ""),
            str(row.get("started_at") or ""),
            str(row.get("attempt_id") or ""),
        )

    def _normalize_step_attempt_migration_rows(
        self,
        rows: Sequence[Any],
        *,
        valid_run_ids: set[str] | None = None,
        valid_step_run_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        canonical_rows: dict[tuple[str, int], dict[str, Any]] = {}
        for row in rows:
            data = self._row_to_dict(row)
            run_id = str(data.get("run_id") or "").strip()
            if not run_id:
                continue
            if valid_run_ids is not None and run_id not in valid_run_ids:
                continue
            step_run_id = str(data.get("step_run_id") or "").strip()
            if not step_run_id:
                continue
            if valid_step_run_ids is not None and step_run_id not in valid_step_run_ids:
                continue
            try:
                attempt_number = int(data.get("attempt_number") or 0)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                continue
            if attempt_number <= 0:
                continue
            logical_key = (step_run_id, attempt_number)
            existing = canonical_rows.get(logical_key)
            if existing is None or self._step_attempt_migration_score(data) > self._step_attempt_migration_score(existing):
                canonical_rows[logical_key] = data
        return [
            canonical_rows[key]
            for key in sorted(canonical_rows.keys(), key=lambda item: (item[0], item[1]))
        ]

    def _get_backend_migrations(self):
        return {
            1: self._backend_migrate_to_v1,
            2: self._backend_migrate_to_v2,
            3: self._backend_migrate_to_v3,
            4: self._backend_migrate_to_v4,
            5: self._backend_migrate_to_v5,
            6: self._backend_migrate_to_v6,
            7: self._backend_migrate_to_v7,
            8: self._backend_migrate_to_v8,
            9: self._backend_migrate_to_v9,
            10: self._backend_migrate_to_v10,
            11: self._backend_migrate_to_v11,
        }

    def _backend_migrate_to_v1(self, conn) -> None:
        if not self.backend:
            return

        backend = self.backend
        ident = backend.escape_identifier

        column_additions = [
            ("workflow_runs", "cancel_requested", "BOOLEAN NOT NULL DEFAULT FALSE"),
            ("workflow_runs", "tokens_input", "INTEGER"),
            ("workflow_runs", "tokens_output", "INTEGER"),
            ("workflow_runs", "cost_usd", "DOUBLE PRECISION"),
            ("workflow_step_runs", "pid", "INTEGER"),
            ("workflow_step_runs", "pgid", "INTEGER"),
            ("workflow_step_runs", "workdir", "TEXT"),
            ("workflow_step_runs", "stdout_path", "TEXT"),
            ("workflow_step_runs", "stderr_path", "TEXT"),
        ]

        for table, column, column_type in column_additions:
            backend.execute(
                f"ALTER TABLE {ident(table)} ADD COLUMN IF NOT EXISTS {ident(column)} {column_type}",
                connection=conn,
            )

        backend.execute(
            f"CREATE TABLE IF NOT EXISTS {ident('workflow_artifacts')} ("
            f"artifact_id TEXT PRIMARY KEY,"
            f"tenant_id TEXT NOT NULL,"
            f"run_id TEXT NOT NULL,"
            f"step_run_id TEXT,"
            f"type TEXT,"
            f"uri TEXT,"
            f"size_bytes BIGINT,"
            f"mime_type TEXT,"
            f"checksum_sha256 TEXT,"
            f"encryption TEXT,"
            f"owned_by TEXT,"
            f"metadata_json TEXT,"
            f"created_at TIMESTAMPTZ NOT NULL,"
            f"FOREIGN KEY ({ident('run_id')}) REFERENCES {ident('workflow_runs')}({ident('run_id')})"
            ")",
            connection=conn,
        )

        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_workflows_owner')} ON {ident('workflows')} ({ident('owner_id')})",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_status')} ON {ident('workflow_runs')} ({ident('status')})",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_events_run_seq')} ON {ident('workflow_events')} ({ident('run_id')}, {ident('event_seq')})",
            connection=conn,
        )

        # Ensure uniqueness of per-run event sequence (idempotent via unique index)
        backend.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS {ident('ux_events_run_seq')} ON {ident('workflow_events')} ({ident('run_id')}, {ident('event_seq')})",
            connection=conn,
        )

        # Event counters table (idempotent)
        backend.execute(
            f"CREATE TABLE IF NOT EXISTS {ident('workflow_event_counters')} ("
            f"run_id TEXT PRIMARY KEY,"
            f"next_seq INTEGER NOT NULL"
            ")",
            connection=conn,
        )

    def _backend_migrate_to_v2(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        # Add validation_mode to workflow_runs
        backend.execute(
            f"ALTER TABLE {ident('workflow_runs')} ADD COLUMN IF NOT EXISTS {ident('validation_mode')} TEXT DEFAULT 'block'",
            connection=conn,
        )

    def _backend_migrate_to_v3(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier

        # Convert payload_json to JSONB if needed
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backend.execute(
                f"ALTER TABLE {ident('workflow_events')} "
                f"ALTER COLUMN {ident('payload_json')} TYPE JSONB USING {ident('payload_json')}::jsonb",
                connection=conn,
            )

        # Add GIN index on JSONB payloads
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_events_payload_json_gin')} "
                f"ON {ident('workflow_events')} USING GIN ({ident('payload_json')})",
                connection=conn,
            )

        # Recreate FK constraints to cascade on run delete
        for table in ("workflow_events", "workflow_step_runs", "workflow_artifacts"):
            with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
                backend.execute(
                    f"ALTER TABLE {ident(table)} DROP CONSTRAINT IF EXISTS {ident(f'{table}_run_id_fkey')}",
                    connection=conn,
                )
            with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
                backend.execute(
                    f"ALTER TABLE {ident(table)} ADD CONSTRAINT {ident(f'{table}_run_id_fkey')} "
                    f"FOREIGN KEY ({ident('run_id')}) REFERENCES {ident('workflow_runs')}({ident('run_id')}) ON DELETE CASCADE",
                    connection=conn,
                )

        # Partial indexes for hot statuses
        try:
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_status_running')} ON {ident('workflow_runs')}({ident('status')}) WHERE {ident('status')} = 'running'",
                connection=conn,
            )
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_status_queued')} ON {ident('workflow_runs')}({ident('status')}) WHERE {ident('status')} = 'queued'",
                connection=conn,
            )
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pass
        # Dead-letter queue table for webhooks
        backend.execute(
            f"CREATE TABLE IF NOT EXISTS {ident('workflow_webhook_dlq')} ("
            f"id BIGSERIAL PRIMARY KEY,"
            f"tenant_id TEXT NOT NULL,"
            f"run_id TEXT NOT NULL,"
            f"url TEXT NOT NULL,"
            f"body_json TEXT,"
            f"attempts INTEGER NOT NULL DEFAULT 0,"
            f"next_attempt_at TIMESTAMPTZ,"
            f"last_error TEXT,"
            f"created_at TIMESTAMPTZ NOT NULL"
            ")",
            connection=conn,
        )

    def _backend_migrate_to_v4(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        # Add additional partial indexes for common terminal statuses
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_status_succeeded')} ON {ident('workflow_runs')}({ident('status')}) WHERE {ident('status')} = 'succeeded'",
                connection=conn,
            )
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_status_failed')} ON {ident('workflow_runs')}({ident('status')}) WHERE {ident('status')} = 'failed'",
                connection=conn,
            )

    def _backend_migrate_to_v5(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier

        # Add tenant/assignee columns to workflow_step_runs
        backend.execute(
            f"ALTER TABLE {ident('workflow_step_runs')} ADD COLUMN IF NOT EXISTS {ident('tenant_id')} TEXT",
            connection=conn,
        )
        backend.execute(
            f"ALTER TABLE {ident('workflow_step_runs')} ADD COLUMN IF NOT EXISTS {ident('assigned_to')} TEXT",
            connection=conn,
        )

        # Best-effort backfill tenant_id from workflow_runs
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backfill_tenant_sql_template = (
                "UPDATE {step_runs_table} AS s "
                "SET {tenant_column} = r.{tenant_column} "
                "FROM {runs_table} AS r "
                "WHERE s.{run_id_column} = r.{run_id_column} "
                "AND (s.{tenant_column} IS NULL OR s.{tenant_column} = '')"
            )
            step_runs_table = ident("workflow_step_runs")
            runs_table = ident("workflow_runs")
            tenant_column = ident("tenant_id")
            run_id_column = ident("run_id")
            backfill_tenant_sql = backfill_tenant_sql_template.format_map(locals())  # nosec B608
            backend.execute(
                backfill_tenant_sql,
                connection=conn,
            )

    def _backend_migrate_to_v6(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
            backend.execute(
                f"CREATE INDEX IF NOT EXISTS {ident('idx_runs_idempotency_lookup')} "
                f"ON {ident('workflow_runs')} ({ident('tenant_id')}, {ident('user_id')}, "
                f"{ident('idempotency_key')}, {ident('created_at')})",
                connection=conn,
            )

    def _backend_migrate_to_v7(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        backend.execute(
            f"CREATE TABLE IF NOT EXISTS {ident('workflow_research_waits')} ("
            f"{ident('wait_id')} TEXT PRIMARY KEY,"
            f"{ident('tenant_id')} TEXT NOT NULL,"
            f"{ident('workflow_run_id')} TEXT NOT NULL,"
            f"{ident('step_id')} TEXT NOT NULL,"
            f"{ident('research_run_id')} TEXT NOT NULL,"
            f"{ident('checkpoint_id')} TEXT NOT NULL,"
            f"{ident('checkpoint_type')} TEXT NOT NULL,"
            f"{ident('wait_status')} TEXT NOT NULL,"
            f"{ident('wait_payload_json')} TEXT NOT NULL,"
            f"{ident('active_poll_seconds')} DOUBLE PRECISION NOT NULL DEFAULT 0,"
            f"{ident('created_at')} TIMESTAMPTZ NOT NULL,"
            f"{ident('updated_at')} TIMESTAMPTZ NOT NULL,"
            f"{ident('resumed_at')} TIMESTAMPTZ,"
            f"FOREIGN KEY ({ident('workflow_run_id')}) REFERENCES {ident('workflow_runs')}({ident('run_id')}) ON DELETE CASCADE"
            ")",
            connection=conn,
        )
        backend.execute(
            f"CREATE UNIQUE INDEX IF NOT EXISTS {ident('ux_workflow_research_wait_run_step')} "
            f"ON {ident('workflow_research_waits')} ({ident('workflow_run_id')}, {ident('step_id')})",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_workflow_research_wait_lookup')} "
            f"ON {ident('workflow_research_waits')} ({ident('research_run_id')}, {ident('checkpoint_id')}, {ident('wait_status')})",
            connection=conn,
        )

    def _backend_migrate_to_v8(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        legacy_rows: list[Any] = []
        valid_run_ids: set[str] = set()
        valid_step_run_ids: set[str] = set()

        run_result = backend.execute(
            f"SELECT {ident('run_id')} FROM {ident('workflow_runs')}",  # nosec B608
            connection=conn,
        )
        for row in self._rows_from_result(run_result):
            data = self._row_to_dict(row)
            run_id = str(data.get("run_id") or "").strip()
            if run_id:
                valid_run_ids.add(run_id)

        step_run_result = backend.execute(
            f"SELECT {ident('step_run_id')} FROM {ident('workflow_step_runs')}",  # nosec B608
            connection=conn,
        )
        for row in self._rows_from_result(step_run_result):
            data = self._row_to_dict(row)
            step_run_id = str(data.get("step_run_id") or "").strip()
            if step_run_id:
                valid_step_run_ids.add(step_run_id)

        if backend.table_exists("workflow_step_attempts", connection=conn):
            backend.execute(
                f"ALTER TABLE {ident('workflow_step_attempts')} RENAME TO {ident('workflow_step_attempts_legacy_v8')}",
                connection=conn,
            )
            result = backend.execute(
                f"SELECT * FROM {ident('workflow_step_attempts_legacy_v8')}",  # nosec B608
                connection=conn,
            )
            legacy_rows = self._rows_from_result(result)

        backend.execute(
            f"DROP TABLE IF EXISTS {ident('workflow_step_attempts')}",
            connection=conn,
        )
        backend.execute(
            f"CREATE TABLE {ident('workflow_step_attempts')} ("
            f"{ident('attempt_id')} TEXT PRIMARY KEY,"
            f"{ident('tenant_id')} TEXT NOT NULL,"
            f"{ident('run_id')} TEXT NOT NULL,"
            f"{ident('step_run_id')} TEXT NOT NULL,"
            f"{ident('step_id')} TEXT NOT NULL,"
            f"{ident('attempt_number')} INTEGER NOT NULL,"
            f"{ident('status')} TEXT NOT NULL,"
            f"{ident('reason_code_core')} TEXT,"
            f"{ident('reason_code_detail')} TEXT,"
            f"{ident('retryable')} BOOLEAN,"
            f"{ident('error_summary')} TEXT,"
            f"{ident('metadata_json')} JSONB,"
            f"{ident('started_at')} TIMESTAMPTZ NOT NULL,"
            f"{ident('ended_at')} TIMESTAMPTZ,"
            f"UNIQUE ({ident('step_run_id')}, {ident('attempt_number')}),"
            f"FOREIGN KEY ({ident('run_id')}) REFERENCES {ident('workflow_runs')}({ident('run_id')}) ON DELETE CASCADE,"
            f"FOREIGN KEY ({ident('step_run_id')}) REFERENCES {ident('workflow_step_runs')}({ident('step_run_id')}) ON DELETE CASCADE"
            ")",
            connection=conn,
        )
        for row in self._normalize_step_attempt_migration_rows(
            legacy_rows,
            valid_run_ids=valid_run_ids,
            valid_step_run_ids=valid_step_run_ids,
        ):
            metadata_raw = row.get("metadata_json")
            if isinstance(metadata_raw, (dict, list)):
                metadata_value = json.dumps(metadata_raw)
            else:
                metadata_value = metadata_raw
            backend.execute(
                f"INSERT INTO {ident('workflow_step_attempts')} ("  # nosec B608
                f"{ident('attempt_id')}, {ident('tenant_id')}, {ident('run_id')}, {ident('step_run_id')}, "
                f"{ident('step_id')}, {ident('attempt_number')}, {ident('status')}, {ident('reason_code_core')}, "
                f"{ident('reason_code_detail')}, {ident('retryable')}, {ident('error_summary')}, "
                f"{ident('metadata_json')}, {ident('started_at')}, {ident('ended_at')}"
                f") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    str(row.get("attempt_id") or uuid4()),
                    str(row.get("tenant_id") or ""),
                    str(row.get("run_id") or ""),
                    str(row.get("step_run_id") or ""),
                    str(row.get("step_id") or ""),
                    int(row.get("attempt_number") or 0),
                    str(row.get("status") or "running"),
                    row.get("reason_code_core"),
                    row.get("reason_code_detail"),
                    row.get("retryable"),
                    row.get("error_summary"),
                    metadata_value,
                    str(row.get("started_at") or _utcnow_iso()),
                    row.get("ended_at"),
                ),
                connection=conn,
            )
        backend.execute(
            f"DROP TABLE IF EXISTS {ident('workflow_step_attempts_legacy_v8')}",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_step_attempts_run_attempts')} "
            f"ON {ident('workflow_step_attempts')} ({ident('run_id')}, {ident('attempt_number')}, {ident('started_at')})",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_step_attempts_run_step_attempts')} "
            f"ON {ident('workflow_step_attempts')} ({ident('run_id')}, {ident('step_id')}, {ident('attempt_number')}, {ident('started_at')})",
            connection=conn,
        )
        backend.execute(
            f"CREATE INDEX IF NOT EXISTS {ident('idx_step_attempts_step_run_attempts')} "
            f"ON {ident('workflow_step_attempts')} ({ident('step_run_id')}, {ident('attempt_number')}, {ident('started_at')})",
            connection=conn,
        )

    def _backend_migrate_to_v9(self, conn) -> None:
        if not self.backend:
            return
        backend = self.backend
        ident = backend.escape_identifier
        backend.execute(
            f"ALTER TABLE {ident('workflow_runs')} ADD COLUMN IF NOT EXISTS {ident('metadata_json')} TEXT",
            connection=conn,
        )

    def _backend_migrate_to_v10(self, conn) -> None:
        self._execute_backend(
            "ALTER TABLE workflow_webhook_dlq ADD COLUMN IF NOT EXISTS lease_token TEXT", connection=conn,
        )

    def _backend_migrate_to_v11(self, conn) -> None:
        self._execute_backend(_WORKFLOW_SUBMISSION_SCHEMA, connection=conn)
        self._execute_backend("ALTER TABLE workflow_submission_reservations ENABLE ROW LEVEL SECURITY", connection=conn)
        self._execute_backend("ALTER TABLE workflow_submission_reservations FORCE ROW LEVEL SECURITY", connection=conn)
        self._execute_backend(
            "DROP POLICY IF EXISTS submission_owner ON workflow_submission_reservations", connection=conn
        )
        self._execute_backend(
            "DROP POLICY IF EXISTS submission_restore ON workflow_submission_reservations", connection=conn
        )
        self._execute_backend(
            """
            CREATE POLICY submission_owner ON workflow_submission_reservations
            USING (tenant_id = current_setting('app.workflow_tenant', true)
                   AND user_id = current_setting('app.workflow_user', true))
        """,
            connection=conn,
        )
        # The owner-only full-database restore replaces rows across all owners
        # in one transaction. Ordinary serving roles are outside this policy.
        self._execute_backend(
            """
            CREATE POLICY submission_restore ON workflow_submission_reservations TO CURRENT_USER
            USING (current_setting('app.workflow_restore', true) = 'on')
        """,
            connection=conn,
        )

    @staticmethod
    def _can_migrate_backend(backend: DatabaseBackend, conn: Any) -> bool:
        """Only a schema creator or existing workflow table owner may migrate."""
        result = backend.execute(
            "SELECT CASE WHEN to_regclass('public.workflows') IS NULL "
            "THEN has_schema_privilege(current_user,'public','CREATE') "
            "ELSE pg_has_role(current_user,(SELECT relowner FROM pg_class "
            "WHERE oid=to_regclass('public.workflows')),'USAGE') END",
            connection=conn,
        )
        return bool(result.scalar)

    @classmethod
    def _owner_schema_version(cls, backend: DatabaseBackend, conn: Any) -> int:
        """Check compatibility before issuing any schema statements."""
        if not backend.execute(
            "SELECT to_regclass('public.workflow_schema_version') IS NOT NULL", connection=conn
        ).scalar:
            return 0
        return cls._check_version(cls._read_backend_schema_version(backend, conn, allow_uninitialized=True))

    @classmethod
    def _check_version(cls, version: int) -> int:
        if version > cls._CURRENT_SCHEMA_VERSION:
            raise WorkflowsSchemaError("Workflows schema version is newer than supported by this release.")
        return version

    def _initialize_schema_backend(self, connection: Any | None = None) -> None:
        """Initialize the schema inside the caller's transaction when one is supplied."""
        if not self.backend:
            return

        backend = self.backend
        target_version = self._CURRENT_SCHEMA_VERSION

        try:
            transaction = backend.transaction() if connection is None else contextlib.nullcontext(connection)
            with transaction as conn:
                if not self._can_migrate_backend(backend, conn):
                    self._validate_serving_schema_backend(backend, conn)
                    return
                observed_version = self._owner_schema_version(backend, conn)
                if observed_version == target_version:
                    return
                backend.execute(
                    "SELECT pg_advisory_xact_lock(hashtext('tldw.workflow_schema'))", connection=conn,
                )
                if observed_version == 0:
                    backend.execute(
                        "CREATE TABLE IF NOT EXISTS public.workflow_schema_version (version INTEGER NOT NULL)",
                        connection=conn,
                    )
                # Another opener may have committed while we waited. Read its
                # marker directly, even if the catalog lookup missed the table.
                current_version = self._check_version(
                    self._read_backend_schema_version(backend, conn, allow_uninitialized=True)
                )
                if current_version == target_version:
                    return
                backend.create_tables(WORKFLOWS_POSTGRES_SCHEMA, connection=conn)
                self._run_backend_migrations(conn, current_version, target_version)
        except WorkflowsSchemaError:
            raise
        except BackendDatabaseError as exc:
            logger.error("Failed to initialise workflows schema on backend: {}", exc)
            raise
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS as exc:
            logger.error("Unexpected error while initialising workflows schema: {}", exc)
            raise

    @classmethod
    def _read_sqlite_schema_version(cls, conn: sqlite3.Connection) -> int:
        """An absent version table denotes an uninitialized or legacy database."""

        def table_names() -> set[str]:
            return {
                row[0].lower()
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'workflow%'")
            }

        tables = table_names()
        if "workflow_schema_version" not in tables:
            return 0
        rows = conn.execute("SELECT version FROM workflow_schema_version LIMIT 2").fetchall()
        if not rows:
            return 0
        if len(rows) != 1 or type(rows[0][0]) is not int:
            raise WorkflowsSchemaError("Workflows schema requires a single integer version")
        version = cls._check_version(rows[0][0])
        if version == cls._CURRENT_SCHEMA_VERSION and not cls._REQUIRED_TABLES.issubset(tables):
            # A concurrent upgrader may have committed between the catalog and version reads.
            if not cls._REQUIRED_TABLES.issubset(table_names()):
                raise WorkflowsSchemaError("Workflows schema is incomplete")
        return version

    def _get_sqlite_schema_version(self) -> int:
        return self._read_sqlite_schema_version(self._sqlite_connection)

    def _set_sqlite_schema_version(self, version: int) -> None:
        cur = self._sqlite_connection.execute(
            "UPDATE workflow_schema_version SET version = ?",
            (int(version),),
        )
        if cur.rowcount == 0:
            self._sqlite_connection.execute(
                "INSERT INTO workflow_schema_version (version) VALUES (?)",
                (int(version),),
            )

    def _sqlite_migrate_to_v8(self) -> None:
        cur = self._sqlite_connection.cursor()
        legacy_rows: list[Any] = []
        valid_run_ids = {
            str(row[0]).strip()
            for row in cur.execute("SELECT run_id FROM workflow_runs").fetchall()
            if str(row[0]).strip()
        }
        valid_step_run_ids = {
            str(row[0]).strip()
            for row in cur.execute("SELECT step_run_id FROM workflow_step_runs").fetchall()
            if str(row[0]).strip()
        }
        existing = cur.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'workflow_step_attempts'"
        ).fetchone()
        if existing:
            cur.execute("ALTER TABLE workflow_step_attempts RENAME TO workflow_step_attempts_legacy_v8")
            legacy_rows = cur.execute(
                "SELECT * FROM workflow_step_attempts_legacy_v8"
            ).fetchall()

        cur.execute("DROP TABLE IF EXISTS workflow_step_attempts")
        cur.execute(
            """
            CREATE TABLE workflow_step_attempts (
                attempt_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                step_run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason_code_core TEXT,
                reason_code_detail TEXT,
                retryable INTEGER,
                error_summary TEXT,
                metadata_json TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                UNIQUE(step_run_id, attempt_number),
                FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY(step_run_id) REFERENCES workflow_step_runs(step_run_id) ON DELETE CASCADE
            );
            """
        )
        for row in self._normalize_step_attempt_migration_rows(
            legacy_rows,
            valid_run_ids=valid_run_ids,
            valid_step_run_ids=valid_step_run_ids,
        ):
            metadata_raw = row.get("metadata_json")
            if isinstance(metadata_raw, (dict, list)):
                metadata_value = json.dumps(metadata_raw)
            else:
                metadata_value = metadata_raw
            cur.execute(
                """
                INSERT INTO workflow_step_attempts(
                    attempt_id, tenant_id, run_id, step_run_id, step_id, attempt_number, status, reason_code_core,
                    reason_code_detail, retryable, error_summary, metadata_json, started_at, ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(row.get("attempt_id") or uuid4()),
                    str(row.get("tenant_id") or ""),
                    str(row.get("run_id") or ""),
                    str(row.get("step_run_id") or ""),
                    str(row.get("step_id") or ""),
                    int(row.get("attempt_number") or 0),
                    str(row.get("status") or "running"),
                    row.get("reason_code_core"),
                    row.get("reason_code_detail"),
                    row.get("retryable"),
                    row.get("error_summary"),
                    metadata_value,
                    str(row.get("started_at") or _utcnow_iso()),
                    row.get("ended_at"),
                ),
            )
        cur.execute("DROP TABLE IF EXISTS workflow_step_attempts_legacy_v8")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_run_attempts "
            "ON workflow_step_attempts(run_id, attempt_number, started_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_run_step_attempts "
            "ON workflow_step_attempts(run_id, step_id, attempt_number, started_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_step_run_attempts "
            "ON workflow_step_attempts(step_run_id, attempt_number, started_at)"
        )

    def _run_sqlite_migrations(self, current_version: int, target_version: int) -> int:
        applied_version = current_version
        if applied_version < 8 <= target_version:
            self._sqlite_migrate_to_v8()
            self._set_sqlite_schema_version(8)
            applied_version = 8
        if applied_version < 9 <= target_version:
            self._sqlite_migrate_to_v9()
            self._set_sqlite_schema_version(9)
            applied_version = 9
        if applied_version < 10 <= target_version:
            lease_column = self._sqlite_connection.execute(
                "SELECT 1 FROM pragma_table_info('workflow_webhook_dlq') WHERE name = 'lease_token'"
            ).fetchone()
            if not lease_column:
                self._sqlite_connection.execute("ALTER TABLE workflow_webhook_dlq ADD COLUMN lease_token TEXT")
            self._set_sqlite_schema_version(10)
            applied_version = 10
        if applied_version < 11 <= target_version:
            self._sqlite_connection.execute(_WORKFLOW_SUBMISSION_SCHEMA)
            self._set_sqlite_schema_version(11)
            applied_version = 11
        return applied_version

    def _sqlite_migrate_to_v9(self) -> None:
        cur = self._sqlite_connection.cursor()
        try:
            cur.execute("ALTER TABLE workflow_runs ADD COLUMN metadata_json TEXT")
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "duplicate column name" in message or "already exists" in message:
                return
            with contextlib.suppress(sqlite3.Error):
                self._sqlite_connection.rollback()
            raise
        except sqlite3.Error:
            with contextlib.suppress(sqlite3.Error):
                self._sqlite_connection.rollback()
            raise

    def _create_schema(self) -> None:
        """Serialize initialization and commit DDL, backfills and version atomically."""
        with self._sqlite_connection as conn:
            conn.execute("BEGIN IMMEDIATE")
            current_version = self._read_sqlite_schema_version(conn)
            if current_version == self._CURRENT_SCHEMA_VERSION:
                return
            conn.execute("CREATE TABLE IF NOT EXISTS workflow_schema_version (version INTEGER NOT NULL)")
            self._apply_sqlite_schema(current_version)

    def _apply_sqlite_schema(self, current_version: int) -> None:
        cur = self._sqlite_connection.cursor()
        # Definitions
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                version INTEGER NOT NULL,
                owner_id TEXT NOT NULL,
                visibility TEXT NOT NULL DEFAULT 'private',
                description TEXT,
                tags TEXT,
                definition_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(tenant_id, name, version)
            );
            """
        )

        # Runs
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_runs (
                run_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                workflow_id INTEGER,
                status TEXT NOT NULL,
                status_reason TEXT,
                user_id TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                outputs_json TEXT,
                error TEXT,
                duration_ms INTEGER,
                created_at TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT,
                definition_version INTEGER,
                definition_snapshot_json TEXT,
                idempotency_key TEXT,
                session_id TEXT,
                validation_mode TEXT DEFAULT 'block',
                metadata_json TEXT,
                tokens_input INTEGER,
                tokens_output INTEGER,
                cost_usd REAL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(workflow_id) REFERENCES workflows(id)
            );
            """
        )

        # Step runs (minimal, for human decisions later)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_step_runs (
                step_run_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                name TEXT,
                type TEXT,
                status TEXT,
                attempt INTEGER DEFAULT 0,
                started_at TEXT,
                ended_at TEXT,
                inputs_json TEXT,
                outputs_json TEXT,
                error TEXT,
                decision TEXT,
                assigned_to TEXT,
                approved_by TEXT,
                approved_at TEXT,
                review_comment TEXT,
                locked_by TEXT,
                locked_at TEXT,
                lock_expires_at TEXT,
                heartbeat_at TEXT,
                pid INTEGER,
                pgid INTEGER,
                workdir TEXT,
                stdout_path TEXT,
                stderr_path TEXT,
                FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_step_attempts (
                attempt_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                step_run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason_code_core TEXT,
                reason_code_detail TEXT,
                retryable INTEGER,
                error_summary TEXT,
                metadata_json TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                UNIQUE(step_run_id, attempt_number),
                FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY(step_run_id) REFERENCES workflow_step_runs(step_run_id) ON DELETE CASCADE
            );
            """
        )

        # Events
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                step_run_id TEXT,
                event_seq INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
            );
            """
        )

        # Indices
        cur.execute("CREATE INDEX IF NOT EXISTS idx_workflows_owner ON workflows(owner_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_status ON workflow_runs(status)")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_runs_idempotency_lookup ON workflow_runs(tenant_id, user_id, idempotency_key, created_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_run_attempts "
            "ON workflow_step_attempts(run_id, attempt_number, started_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_run_step_attempts "
            "ON workflow_step_attempts(run_id, step_id, attempt_number, started_at)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_step_attempts_step_run_attempts "
            "ON workflow_step_attempts(step_run_id, attempt_number, started_at)"
        )
        # Partial indexes for frequently accessed statuses (supported on modern SQLite)
        try:
            cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_status_running ON workflow_runs(status) WHERE status = 'running'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_status_queued ON workflow_runs(status) WHERE status = 'queued'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_status_succeeded ON workflow_runs(status) WHERE status = 'succeeded'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_status_failed ON workflow_runs(status) WHERE status = 'failed'")
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_events_run_seq ON workflow_events(run_id, event_seq)")
        # Ensure uniqueness of per-run event sequence
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_events_run_seq ON workflow_events(run_id, event_seq)")

        # Optional per-run event counters for SQLite
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_event_counters (
                run_id TEXT PRIMARY KEY,
                next_seq INTEGER NOT NULL
            );
            """
        )

        # Dead-letter queue for webhooks
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_webhook_dlq (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                url TEXT NOT NULL,
                body_json TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TEXT,
                lease_token TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL
            );
            """
        )

        # Attempt to add newly introduced columns if missing (SQLite tolerant pattern)
        for alter in [
            "ALTER TABLE workflow_runs ADD COLUMN tokens_input INTEGER",
            "ALTER TABLE workflow_runs ADD COLUMN tokens_output INTEGER",
            "ALTER TABLE workflow_runs ADD COLUMN cost_usd REAL",
            "ALTER TABLE workflow_step_runs ADD COLUMN tenant_id TEXT",
            "ALTER TABLE workflow_step_runs ADD COLUMN assigned_to TEXT",
            "ALTER TABLE workflow_step_runs ADD COLUMN pid INTEGER",
            "ALTER TABLE workflow_step_runs ADD COLUMN pgid INTEGER",
            "ALTER TABLE workflow_step_runs ADD COLUMN workdir TEXT",
            "ALTER TABLE workflow_step_runs ADD COLUMN stdout_path TEXT",
            "ALTER TABLE workflow_step_runs ADD COLUMN stderr_path TEXT",
        ]:
            try:
                cur.execute(alter)
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise

        cur.execute(
            """
            UPDATE workflow_step_runs
            SET tenant_id = (
                SELECT tenant_id FROM workflow_runs WHERE workflow_runs.run_id = workflow_step_runs.run_id
            )
            WHERE tenant_id IS NULL OR tenant_id = ''
            """
        )

        # Artifacts table (v0.2)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_artifacts (
                artifact_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                step_run_id TEXT,
                type TEXT,
                uri TEXT,
                size_bytes INTEGER,
                mime_type TEXT,
                checksum_sha256 TEXT,
                encryption TEXT,
                owned_by TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_research_waits (
                wait_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                workflow_run_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                research_run_id TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL,
                checkpoint_type TEXT NOT NULL,
                wait_status TEXT NOT NULL,
                wait_payload_json TEXT NOT NULL,
                active_poll_seconds REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resumed_at TEXT,
                FOREIGN KEY(workflow_run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
            );
            """
        )
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS ux_workflow_research_wait_run_step "
            "ON workflow_research_waits(workflow_run_id, step_id)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_workflow_research_wait_lookup "
            "ON workflow_research_waits(research_run_id, checkpoint_id, wait_status)"
        )

        applied_version = self._run_sqlite_migrations(
            current_version,
            self._CURRENT_SCHEMA_VERSION,
        )
        if applied_version < self._CURRENT_SCHEMA_VERSION:
            self._set_sqlite_schema_version(self._CURRENT_SCHEMA_VERSION)

    # ---------- Definitions ----------

    # SQLite write helpers with backoff to mitigate 'database is locked' under bursts
    @contextlib.contextmanager
    def _sqlite_conn_guard(self, conn: Any) -> Iterator[None]:
        """Serialize access when an operation uses the shared primary SQLite connection."""
        lock = getattr(self, "_conn_lock", None)
        if conn is self._conn and lock is not None:
            with lock:
                yield
        else:
            yield

    def _sqlite_retry_execute(self, query: str, params: Any | None = None, *, max_tries: int = 5) -> sqlite3.Cursor:
        import time as _time
        tries = 0
        with self._sqlite_conn_guard(self._sqlite_connection):
            while True:
                try:
                    return self._sqlite_connection.execute(query, params or ())
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower() and tries < max_tries - 1:
                        # Shared schedule; jitter=False preserves existing timing.
                        _time.sleep(capped_exponential_delay(tries, base_s=0.05, jitter=False))
                        tries += 1
                        continue
                    raise

    def _sqlite_retry_commit(self, *, max_tries: int = 5) -> None:
        import time as _time

        tries = 0
        with self._sqlite_conn_guard(self._sqlite_connection):
            while True:
                try:
                    self._sqlite_connection.commit()
                    return
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower() and tries < max_tries - 1:
                        # Shared schedule; jitter=False preserves existing timing.
                        _time.sleep(capped_exponential_delay(tries, base_s=0.05, jitter=False))
                        tries += 1
                        continue
                    raise

    def _acquire_sqlite(self) -> sqlite3.Connection:
        """Acquire a SQLite connection from pool if enabled, else return primary connection."""
        pool = getattr(self, "_sqlite_pool", None)
        if pool:
            lock = getattr(self, "_conn_lock", None)
            try:
                if lock is not None:
                    with lock:
                        return pool.pop() if pool else self._sqlite_connection
                return pool.pop() if pool else self._sqlite_connection
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return self._sqlite_connection
        return self._sqlite_connection

    def _release_sqlite(self, conn: sqlite3.Connection) -> None:
        if conn is not self._conn:
            lock = getattr(self, "_conn_lock", None)
            try:
                if lock is not None:
                    with lock:
                        self._sqlite_pool.append(conn)
                else:
                    self._sqlite_pool.append(conn)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
                    conn.close()
    def create_definition(
        self,
        tenant_id: str,
        name: str,
        version: int,
        owner_id: str,
        visibility: str,
        description: str | None,
        tags: list[str] | None,
        definition: dict[str, Any],
        is_active: bool = True,
    ) -> int:
        now = _utcnow_iso()
        # For PostgreSQL backend, pass actual booleans for boolean columns;
        # SQLite accepts ints, but psycopg will map Python bool to BOOL.
        is_active_param = bool(is_active)
        params = (
            tenant_id,
            name,
            version,
            owner_id,
            visibility,
            description,
            json.dumps(tags or []),
            json.dumps(definition),
            now,
            now,
            is_active_param,
        )

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(
                    """
                    INSERT INTO workflows(tenant_id, name, version, owner_id, visibility, description, tags, definition_json, created_at, updated_at, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                    connection=conn,
                    ensure_returning=True,
                )
            row = self._row_from_result(result)
            if row:
                return int(row["id"])
            if result.lastrowid is not None:
                return int(result.lastrowid)
            raise WorkflowsSchemaError("Failed to retrieve workflow id after insert")

        cur = self._sqlite_connection.cursor()
        cur.execute(
            """
            INSERT INTO workflows(tenant_id, name, version, owner_id, visibility, description, tags, definition_json, created_at, updated_at, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        if cur.lastrowid is None:
            raise WorkflowsSchemaError("Failed to retrieve workflow id after insert")
        self._sqlite_connection.commit()
        return cur.lastrowid

    def get_definition(self, workflow_id: int) -> WorkflowDefinition | None:
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(
                    "SELECT * FROM workflows WHERE id = ?",
                    (workflow_id,),
                    connection=conn,
                )
            row = self._row_from_result(result)
            if not row:
                return None
            return WorkflowDefinition(**row.to_dict())

        row = self._sqlite_connection.cursor().execute("SELECT * FROM workflows WHERE id = ?", (workflow_id,)).fetchone()
        if not row:
            return None
        return WorkflowDefinition(**dict(row))

    def list_definitions(
        self, tenant_id: str | None = None, owner_id: str | None = None, include_inactive: bool = False
    ) -> list[WorkflowDefinition]:
        sql = "SELECT * FROM workflows WHERE 1=1"
        params: list[Any] = []
        if tenant_id:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        if not include_inactive:
            sql += " AND is_active = 1"
        sql += " ORDER BY name, version DESC"
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            rows = self._rows_from_result(result)
            return [WorkflowDefinition(**row.to_dict()) for row in rows]

        rows = self._sqlite_connection.cursor().execute(sql, params).fetchall()
        return [WorkflowDefinition(**dict(r)) for r in rows]

    def soft_delete_definition(self, workflow_id: int) -> bool:
        params = (_utcnow_iso(), workflow_id)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(
                    "UPDATE workflows SET is_active = 0, updated_at = ? WHERE id = ?",
                    params,
                    connection=conn,
                )
            return result.rowcount > 0

        cur = self._sqlite_connection.cursor()
        cur.execute("UPDATE workflows SET is_active = 0, updated_at = ? WHERE id = ?", params)
        self._sqlite_connection.commit()
        return cur.rowcount > 0

    # ---------- Runs ----------
    def create_run(
        self,
        run_id: str,
        tenant_id: str,
        user_id: str,
        inputs: dict[str, Any],
        workflow_id: int | None = None,
        definition_version: int | None = None,
        definition_snapshot: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        session_id: str | None = None,
        validation_mode: str = "block",
        metadata: dict[str, Any] | None = None,
        *,
        reservation: WorkflowSubmissionReservation | None = None,
    ) -> bool | None:
        metadata_json = json.dumps(metadata or {})
        params = (
            run_id,
            tenant_id,
            workflow_id,
            user_id,
            json.dumps(inputs or {}),
            reservation.created_at.isoformat() if reservation else _utcnow_iso(),
            definition_version,
            json.dumps(definition_snapshot) if definition_snapshot else None,
            idempotency_key,
            session_id,
            validation_mode,
            metadata_json,
        )

        query = """
            INSERT INTO workflow_runs(
                run_id, tenant_id, workflow_id, status, status_reason, user_id, inputs_json, outputs_json,
                error, duration_ms, created_at, started_at, ended_at, definition_version, definition_snapshot_json,
                idempotency_key, session_id, validation_mode, metadata_json
            ) VALUES (?, ?, ?, 'queued', NULL, ?, ?, NULL, NULL, NULL, ?, NULL, NULL, ?, ?, ?, ?, ?, ?)
        """

        if reservation is not None:
            # A tentative quota receipt is private. Only its current owner can
            # exchange it for a public run and the right to dispatch.
            claim = """
                UPDATE workflow_submission_reservations SET lease_until = ?
                WHERE run_id = ? AND owner_token = ? AND tenant_id = ? AND user_id = ? AND idempotency_key = ?
                RETURNING run_id
            """
            deadline = (datetime.now(timezone.utc) + timedelta(seconds=self.SUBMISSION_LEASE_SECONDS)).isoformat()
            with self._submission_transaction(tenant_id, user_id) as execute:
                if not execute(claim, (deadline, run_id, reservation.owner_token, tenant_id, user_id, idempotency_key)):
                    return False
                execute(query, params)
            return True

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return None

        with self._sqlite_conn_guard(self._sqlite_connection):
            try:
                self._sqlite_connection.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    # Retry with backoff on lock contention
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise
        return None

    def get_run(self, run_id: str) -> WorkflowRun | None:
        # Defensive conversion to avoid sqlite binding errors when callers pass UUID/None
        run_id_param = "" if run_id is None else str(run_id)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(
                    "SELECT * FROM workflow_runs WHERE run_id = ?",
                    (run_id_param,),
                    connection=conn,
                )
            row = self._row_from_result(result)
            return WorkflowRun(**row.to_dict()) if row else None

        conn = self._acquire_sqlite()
        try:
            with self._sqlite_conn_guard(conn):
                row = conn.cursor().execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id_param,)).fetchone()
                row_data = dict(row) if row else None
            if row_data is None:
                row_data = self._get_run_via_independent_sqlite(run_id_param)
        except sqlite3.InterfaceError as exc:
            logger.debug(
                "Workflows DB get_run SQLite read failed for run_id={}: {}; retrying with independent read connection",
                run_id_param,
                exc,
            )
            row_data = self._get_run_via_independent_sqlite(run_id_param)
        finally:
            self._release_sqlite(conn)
        return WorkflowRun(**row_data) if row_data else None

    def _get_run_via_independent_sqlite(self, run_id_param: str) -> dict[str, Any] | None:
        """Read one workflow run through a short-lived connection after shared-connection contention."""
        with sqlite3.connect(self.db_path, check_same_thread=False) as read_conn:
            read_conn.row_factory = sqlite3.Row
            configure_sqlite_connection(
                read_conn,
                use_wal=False,
                synchronous=None,
                foreign_keys=True,
                busy_timeout_ms=5000,
                temp_store=None,
            )
            row = read_conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id_param,)).fetchone()
            return dict(row) if row else None

    def list_runs(
        self,
        *,
        tenant_id: str,
        user_id: str | None = None,
        statuses: list[str] | None = None,
        workflow_id: int | None = None,
        created_after: str | None = None,
        created_before: str | None = None,
        cursor_ts: str | None = None,
        cursor_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        order_by: str = "created_at",
        order_desc: bool = True,
    ) -> list[WorkflowRun]:
        sql = "SELECT * FROM workflow_runs WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        if user_id:
            sql += " AND user_id = ?"
            params.append(user_id)
        if statuses:
            placeholders = ",".join(["?"] * len(statuses))
            sql += f" AND status IN ({placeholders})"
            params.extend(list(statuses))
        if workflow_id is not None:
            sql += " AND workflow_id = ?"
            params.append(int(workflow_id))
        if created_after:
            sql += " AND created_at >= ?"
            params.append(created_after)
        if created_before:
            sql += " AND created_at <= ?"
            params.append(created_before)
        order_clauses = {
            ("created_at", True): (
                " AND ((created_at < ?) OR (created_at = ? AND run_id < ?))",
                " ORDER BY created_at DESC, run_id DESC LIMIT ?",
            ),
            ("created_at", False): (
                " AND ((created_at > ?) OR (created_at = ? AND run_id > ?))",
                " ORDER BY created_at ASC, run_id ASC LIMIT ?",
            ),
            ("started_at", True): (
                " AND ((started_at < ?) OR (started_at = ? AND run_id < ?))",
                " ORDER BY started_at DESC, run_id DESC LIMIT ?",
            ),
            ("started_at", False): (
                " AND ((started_at > ?) OR (started_at = ? AND run_id > ?))",
                " ORDER BY started_at ASC, run_id ASC LIMIT ?",
            ),
            ("ended_at", True): (
                " AND ((ended_at < ?) OR (ended_at = ? AND run_id < ?))",
                " ORDER BY ended_at DESC, run_id DESC LIMIT ?",
            ),
            ("ended_at", False): (
                " AND ((ended_at > ?) OR (ended_at = ? AND run_id > ?))",
                " ORDER BY ended_at ASC, run_id ASC LIMIT ?",
            ),
        }
        seek_clause, cursor_order_clause = order_clauses.get(
            (order_by, order_desc),
            order_clauses[("created_at", order_desc)],
        )
        offset_order_clause = cursor_order_clause.replace(" LIMIT ?", " LIMIT ? OFFSET ?")
        # Apply cursor seek if provided (seek pagination)
        if cursor_ts and cursor_id:
            sql += seek_clause
            params.extend([cursor_ts, cursor_ts, cursor_id])
            # When using cursor, ignore numeric offset to avoid skipping
            sql += cursor_order_clause
            params.extend([int(limit)])
        else:
            # Stable ordering with tie-breaker by run_id
            sql += offset_order_clause
            params.extend([int(limit), int(offset)])

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            rows = self._rows_from_result(result)
            return [WorkflowRun(**row.to_dict()) for row in rows]

        cur = self._sqlite_connection.cursor()
        rows = cur.execute(sql, params).fetchall()
        return [WorkflowRun(**dict(r)) for r in rows]

    # ---------- Quotas / Usage ----------
    def count_runs_for_user_window(
        self,
        *,
        tenant_id: str,
        user_id: str,
        window_start_iso: str,
        window_end_iso: str | None = None,
    ) -> int:
        """Count runs created by a user within an ISO time window [start, end]."""
        sql = "SELECT COUNT(*) AS c FROM workflow_runs WHERE tenant_id = ? AND user_id = ? AND created_at >= ?"
        params: list[Any] = [tenant_id, user_id, window_start_iso]
        if window_end_iso:
            sql += " AND created_at < ?"
            params.append(window_end_iso)

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            row = self._row_from_result(result)
            try:
                return int(row[0]) if row is not None else 0
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return int((row.get("c") if row else 0) or 0)

        cur = self._sqlite_connection.cursor()
        row = cur.execute(sql, params).fetchone()
        if not row:
            return 0
        try:
            return int(row[0])
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            try:
                return int(row.get("c") or 0)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return 0

    def count_runs_for_tenant_window(
        self,
        *,
        tenant_id: str,
        window_start_iso: str,
        window_end_iso: str | None = None,
    ) -> int:
        """Count runs created within a tenant over a time window."""
        sql = "SELECT COUNT(*) AS c FROM workflow_runs WHERE tenant_id = ? AND created_at >= ?"
        params: list[Any] = [tenant_id, window_start_iso]
        if window_end_iso:
            sql += " AND created_at < ?"
            params.append(window_end_iso)

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            row = self._row_from_result(result)
            try:
                return int(row[0]) if row is not None else 0
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return int((row.get("c") if row else 0) or 0)

        cur = self._sqlite_connection.cursor()
        row = cur.execute(sql, params).fetchone()
        if not row:
            return 0
        try:
            return int(row[0])
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            try:
                return int(row.get("c") or 0)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return 0

    def update_run_status(
        self,
        run_id: str,
        status: str,
        status_reason: str | None = None,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
        started_at: str | None = None,
        ended_at: str | None = None,
        duration_ms: int | None = None,
        tokens_input: int | None = None,
        tokens_output: int | None = None,
        cost_usd: float | None = None,
        *,
        connection: Any = None,
    ) -> None:
        params = (
            status,
            status_reason,
            json.dumps(outputs, default=_json_default) if outputs is not None else None,
            error,
            started_at,
            ended_at,
            duration_ms,
            tokens_input,
            tokens_output,
            cost_usd,
            run_id,
        )

        query = """
            UPDATE workflow_runs
            SET status = ?, status_reason = ?, outputs_json = ?, error = ?,
                started_at = COALESCE(?, started_at), ended_at = COALESCE(?, ended_at),
                duration_ms = COALESCE(?, duration_ms),
                tokens_input = COALESCE(?, tokens_input),
                tokens_output = COALESCE(?, tokens_output),
                cost_usd = COALESCE(?, cost_usd)
            WHERE run_id = ?
        """

        if self._using_backend():
            if connection is None:
                with self._postgres_backend.transaction() as conn:
                    self._execute_backend(query, params, connection=conn)
                    if status == "cancelled":
                        self._cancel_research_waits(run_id, conn)
            else:
                self._execute_backend(query, params, connection=connection)
                if status == "cancelled":
                    self._cancel_research_waits(run_id, connection)
        else:
            with self._sqlite_conn_guard(self._sqlite_connection):
                try:
                    self._sqlite_connection.execute(query, params)
                    if status == "cancelled":
                        self._cancel_research_waits(run_id, self._sqlite_connection)
                    self._sqlite_connection.commit()
                except sqlite3.OperationalError as e:
                    if "locked" in str(e).lower():
                        self._sqlite_retry_execute(query, params)
                        if status == "cancelled":
                            self._cancel_research_waits(run_id, self._sqlite_connection)
                        self._sqlite_retry_commit()
                    else:
                        raise
        try:
            from loguru import logger as _logger
            _logger.debug(f"WorkflowsDB: run {run_id} -> status={status}")
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pass

    def claim_failed_run_retry(self, run_id: str, ended_at: str) -> bool:
        """Claim exactly the observed failure; stale or cancelled retries do no work."""
        query = """
            UPDATE workflow_runs
            SET status = 'queued', status_reason = 'retry_requested',
                ended_at = NULL, outputs_json = NULL, error = NULL
            WHERE run_id = ? AND status = 'failed' AND ended_at = ?
                AND NOT cancel_requested
        """
        params = (run_id, ended_at)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, params, connection=conn)
            return result.rowcount == 1
        conn = self._acquire_sqlite()
        try:
            cursor = conn.execute(query, params)
            conn.commit()
            return cursor.rowcount == 1
        except sqlite3.Error:
            conn.rollback()
            raise
        finally:
            self._release_sqlite(conn)

    def update_run_metadata(self, run_id: str, metadata: dict[str, Any]) -> None:
        """Replace run metadata and mirror it into the definition snapshot."""
        run = self.get_run(run_id)
        if run is None:
            raise KeyError("workflow_run_not_found")
        try:
            definition = json.loads(run.definition_snapshot_json or "{}")
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            definition = {}
        if not isinstance(definition, dict):
            definition = {}
        definition["metadata"] = dict(metadata)
        params = (json.dumps(metadata), json.dumps(definition), str(run_id))
        query = "UPDATE workflow_runs SET metadata_json = ?, definition_snapshot_json = ? WHERE run_id = ?"
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
        else:
            with self._sqlite_conn_guard(self._sqlite_connection):
                try:
                    self._sqlite_connection.execute(query, params)
                    self._sqlite_connection.commit()
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower():
                        raise
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()

    # ---------- Run control ----------
    def set_cancel_requested(self, run_id: str, cancel: bool = True) -> None:
        run_id_param = "" if run_id is None else str(run_id)
        params = (bool(cancel), run_id_param)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(
                    "UPDATE workflow_runs SET cancel_requested = ? WHERE run_id = ?",
                    params,
                    connection=conn,
                )
            return

        conn = self._acquire_sqlite()
        try:
            with self._sqlite_conn_guard(conn):
                try:
                    conn.execute("UPDATE workflow_runs SET cancel_requested = ? WHERE run_id = ?", params)
                    conn.commit()
                except sqlite3.OperationalError as e:
                    with contextlib.suppress(sqlite3.Error):
                        conn.rollback()
                    if "locked" not in str(e).lower():
                        raise
                    import time as _time

                    tries = 0
                    while True:
                        try:
                            conn.execute("UPDATE workflow_runs SET cancel_requested = ? WHERE run_id = ?", params)
                            conn.commit()
                            break
                        except sqlite3.OperationalError as retry_error:
                            if "locked" in str(retry_error).lower() and tries < 4:
                                with contextlib.suppress(sqlite3.Error):
                                    conn.rollback()
                                # Shared schedule; jitter=False preserves existing timing.
                                _time.sleep(capped_exponential_delay(tries, base_s=0.05, jitter=False))
                                tries += 1
                                continue
                            with contextlib.suppress(sqlite3.Error):
                                conn.rollback()
                            raise
        finally:
            self._release_sqlite(conn)

    def is_cancel_requested(self, run_id: str) -> bool:
        run_id_param = "" if run_id is None else str(run_id)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(
                    "SELECT cancel_requested FROM workflow_runs WHERE run_id = ?",
                    (run_id_param,),
                    connection=conn,
                )
            row = self._row_from_result(result)
            return bool(row[0]) if row else False

        conn = self._acquire_sqlite()
        try:
            with self._sqlite_conn_guard(conn):
                row = conn.cursor().execute(
                    "SELECT cancel_requested FROM workflow_runs WHERE run_id = ?",
                    (run_id_param,),
                ).fetchone()
            return bool(row[0]) if row else False
        finally:
            self._release_sqlite(conn)

    # ---------- Events ----------
    def append_event(
        self,
        tenant_id: str,
        run_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        step_run_id: str | None = None,
        *,
        connection: Any = None,
    ) -> int:
        # Keep imported events and a concurrently advanced counter in order.
        if self._using_backend():
            def _append_with_connection(conn: Any) -> int:
                counter = self._execute_backend(
                    """
                    INSERT INTO workflow_event_counters(run_id, next_seq)
                    SELECT ?, COALESCE(MAX(event_seq), 0) + 1
                    FROM workflow_events WHERE run_id = ?
                    ON CONFLICT (run_id) DO UPDATE SET next_seq =
                        GREATEST(workflow_event_counters.next_seq + 1, EXCLUDED.next_seq)
                    RETURNING next_seq
                    """,
                    (run_id, run_id),
                    connection=conn,
                )
                row = self._row_from_result(counter)
                if row is None:
                    raise RuntimeError("Workflow event counter did not return a sequence")
                next_seq = int(row["next_seq"])
                self._execute_backend(
                    """
                    INSERT INTO workflow_events(tenant_id, run_id, step_run_id, event_seq, event_type, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        run_id,
                        step_run_id,
                        next_seq,
                        event_type,
                        json.dumps(payload or {}),
                        _utcnow_iso(),
                    ),
                    connection=conn,
                )
                return next_seq

            if connection is None:
                with self._postgres_backend.transaction() as conn:
                    return _append_with_connection(conn)
            return _append_with_connection(connection)

        # SQLite path
        conn = self._acquire_sqlite()
        try:
            with self._sqlite_conn_guard(conn):
                try:
                    tries = 0
                    while True:
                        try:
                            conn.execute("BEGIN IMMEDIATE")
                            break
                        except sqlite3.OperationalError as e:
                            if "locked" in str(e).lower() and tries < 4:
                                import time as _time

                                # Shared schedule; jitter=False preserves existing timing.
                                _time.sleep(capped_exponential_delay(tries, base_s=0.05, jitter=False))
                                tries += 1
                                continue
                            raise

                    cur = conn.cursor()
                    counter_sql = """
                        INSERT INTO workflow_event_counters(run_id, next_seq)
                        SELECT ?, COALESCE(MAX(event_seq), 0) + 1
                        FROM workflow_events WHERE run_id = ?
                        ON CONFLICT (run_id) DO UPDATE SET next_seq =
                            MAX(workflow_event_counters.next_seq + 1, excluded.next_seq)
                    """
                    if sqlite3.sqlite_version_info >= (3, 35, 0):
                        row = cur.execute(counter_sql + " RETURNING next_seq", (run_id, run_id)).fetchone()
                    else:
                        # Older SQLite builds read the counter within the same write transaction.
                        cur.execute(counter_sql, (run_id, run_id))
                        row = cur.execute(
                            "SELECT next_seq FROM workflow_event_counters WHERE run_id = ?", (run_id,),
                        ).fetchone()
                    if row is None:
                        raise RuntimeError("Workflow event counter did not return a sequence")
                    next_seq = int(row["next_seq"] if isinstance(row, dict) else row[0])

                    params_insert = (
                        tenant_id,
                        run_id,
                        step_run_id,
                        next_seq,
                        event_type,
                        json.dumps(payload or {}),
                        _utcnow_iso(),
                    )
                    cur.execute(
                        """
                        INSERT INTO workflow_events(tenant_id, run_id, step_run_id, event_seq, event_type, payload_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        params_insert,
                    )
                    conn.commit()
                    return next_seq
                except (sqlite3.Error, RuntimeError, TypeError, ValueError):
                    with contextlib.suppress(sqlite3.Error):
                        conn.rollback()
                    raise
        finally:
            self._release_sqlite(conn)

    def get_event_summary(self, run_id: str) -> WorkflowEventSummary:
        """Read totals and the five newest event types from the same database snapshot."""
        sql = """
            WITH totals AS (
                SELECT COUNT(*) AS event_count, COALESCE(MAX(event_seq), 0) AS latest_event_seq,
                       COUNT(CASE WHEN event_type = 'webhook_delivery' THEN 1 END) AS webhook_delivery_count
                FROM workflow_events WHERE run_id = ?
            ), recent AS (
                SELECT event_seq, event_id, event_type FROM workflow_events WHERE run_id = ?
                ORDER BY event_seq DESC, event_id DESC LIMIT 5
            )
            SELECT totals.*, recent.event_type FROM totals LEFT JOIN recent ON 1 = 1
            ORDER BY recent.event_seq, recent.event_id
            """
        params = (run_id, run_id)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                rows = self._rows_from_result(self._execute_backend(sql, params, connection=conn))
        else:
            conn = self._acquire_sqlite()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                self._release_sqlite(conn)
        totals = rows[0]
        return WorkflowEventSummary(
            event_count=totals["event_count"],
            latest_event_seq=totals["latest_event_seq"],
            webhook_delivery_count=totals["webhook_delivery_count"],
            latest_event_types=[row["event_type"] for row in rows if row["event_type"] is not None],
        )

    def get_events(self, run_id: str, since: int | None = None, limit: int = 500, types: list[str] | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM workflow_events WHERE run_id = ?"
        params: list[Any] = [run_id]
        if since is not None:
            sql += " AND event_seq > ?"
            params.append(int(since))
        if types:
            placeholders = ",".join(["?"] * len(types))
            sql += f" AND event_type IN ({placeholders})"
            params.extend(list(types))
        # Stable ordering: primary by event_seq (per-run unique), tie-breaker by event_id
        sql += " ORDER BY event_seq ASC, event_id ASC LIMIT ?"
        params.append(int(limit))
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            rows = self._rows_from_result(result)
        else:
            conn = self._acquire_sqlite()
            try:
                # One SQLite/Python transfer avoids concurrent per-row GIL handoffs.
                packed_sql = (
                    "SELECT json_group_array(json_object("  # nosec B608 - Internal SQL clauses only; values stay bound.
                    "'event_id', event_id, 'tenant_id', tenant_id, 'run_id', run_id, "
                    "'step_run_id', step_run_id, 'event_seq', event_seq, 'event_type', event_type, "
                    "'payload_json', json(COALESCE(NULLIF(payload_json, ''), '{}')), 'created_at', created_at)), "
                    "min(payload_json IS NULL OR payload_json = '' OR "
                    "(typeof(payload_json) = 'text' AND json_valid(payload_json))) FROM (" + sql + ")"
                )
                try:
                    packed, strict_json = conn.cursor().execute(packed_sql, params).fetchone()
                    if strict_json != 0:
                        # Aggregate nesting/digit limits must retain per-payload legacy decoding.
                        with contextlib.suppress(ValueError, RecursionError):
                            events: list[dict[str, Any]] = json.loads(packed)
                            return events
                except sqlite3.Error as exc:
                    # Legacy JSON/BLOBs, optional JSON1 and aggregate size limits retain the original reader.
                    if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_TOOBIG and str(exc) not in {
                        "malformed JSON",
                        "no such function: json_group_array",
                        "no such function: json_object",
                        "no such function: json_valid",
                        "no such function: json",
                    }:
                        raise
                rows = conn.cursor().execute(sql, params).fetchall()
            finally:
                self._release_sqlite(conn)

        out: list[dict[str, Any]] = []
        for r in rows:
            data = self._row_to_dict(r)
            with contextlib.suppress(*_WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS):
                data["payload_json"] = json.loads(data.get("payload_json") or "{}")
            out.append(data)
        return out

    # ---------- Step Runs ----------
    def create_step_run(
        self,
        *,
        step_run_id: str,
        tenant_id: str,
        run_id: str,
        step_id: str,
        name: str,
        step_type: str,
        status: str = "running",
        inputs: dict[str, Any] | None = None,
        assigned_to: str | None = None,
    ) -> None:
        params = (
            step_run_id,
            tenant_id,
            run_id,
            step_id,
            name,
            step_type,
            status,
            _utcnow_iso(),
            json.dumps(inputs or {}),
            assigned_to,
        )

        query = """
            INSERT INTO workflow_step_runs(
                step_run_id, tenant_id, run_id, step_id, name, type, status, started_at, inputs_json, assigned_to
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        with self._sqlite_conn_guard(self._sqlite_connection):
            try:
                self._sqlite_connection.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise

    def complete_step_run(
        self,
        *,
        step_run_id: str,
        status: str = "succeeded",
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        params = (
            status,
            _utcnow_iso(),
            json.dumps(outputs or {}, default=_json_default),
            error,
            step_run_id,
        )
        query = """
            UPDATE workflow_step_runs
            SET status = ?, ended_at = ?, outputs_json = ?, error = ?
            WHERE step_run_id = ?
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        with self._sqlite_conn_guard(self._sqlite_connection):
            try:
                self._sqlite_connection.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise

    def cancel_running_step_runs(self, *, run_id: str) -> None:
        """Complete the run's step runs still ``running`` as cancelled, in one conditional statement.

        A step that finished meanwhile, on another thread, keeps its own status, outputs and error.
        """
        params = ("cancelled", _utcnow_iso(), str(run_id), "running")
        query = """
            UPDATE workflow_step_runs
            SET status = ?, ended_at = ?
            WHERE run_id = ? AND status = ?
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        with self._sqlite_conn_guard(self._sqlite_connection):
            try:
                self._sqlite_connection.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise

    def get_latest_step_run(self, *, run_id: str, step_id: str) -> dict[str, Any] | None:
        """Return the most recent step run for a run/step_id pair."""
        query = """
            SELECT * FROM workflow_step_runs
            WHERE run_id = ? AND step_id = ?
            ORDER BY started_at DESC
            LIMIT 1
        """
        params = (str(run_id), str(step_id))
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, params, connection=conn)
            row = self._row_from_result(result)
            return row.to_dict() if row else None

        conn = self._acquire_sqlite()
        try:
            row = conn.cursor().execute(query, params).fetchone()
            return dict(row) if row else None
        finally:
            self._release_sqlite(conn)

    def list_step_runs(self, *, run_id: str) -> list[dict[str, Any]]:
        """Return step runs for a workflow run ordered by creation time."""
        query = """
            SELECT * FROM workflow_step_runs
            WHERE run_id = ?
            ORDER BY started_at ASC, step_run_id ASC
        """
        params = (str(run_id),)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, params, connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(query, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def update_step_attempt(self, *, step_run_id: str, attempt: int) -> None:
        """Persist the current attempt count for a step run."""
        params = (int(attempt), step_run_id)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(
                    "UPDATE workflow_step_runs SET attempt = ? WHERE step_run_id = ?",
                    params,
                    connection=conn,
                )
            return

        try:
            self._sqlite_connection.execute(
                "UPDATE workflow_step_runs SET attempt = ? WHERE step_run_id = ?",
                params,
            )
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute("UPDATE workflow_step_runs SET attempt = ? WHERE step_run_id = ?", params)
                self._sqlite_retry_commit()
            else:
                raise

    def create_step_attempt(
        self,
        *,
        tenant_id: str,
        run_id: str,
        step_run_id: str,
        step_id: str,
        attempt_number: int,
        status: str = "running",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        step_run_id_value = str(step_run_id or "").strip()
        if not step_run_id_value:
            raise ValueError("step_run_id is required for workflow step attempts")
        attempt_id = str(uuid4())
        params = (
            attempt_id,
            tenant_id,
            run_id,
            step_run_id_value,
            step_id,
            int(attempt_number),
            status,
            json.dumps(metadata or {}),
            _utcnow_iso(),
        )

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(_INSERT_STEP_ATTEMPT, params, connection=conn)
            return attempt_id

        try:
            self._sqlite_connection.execute(_INSERT_STEP_ATTEMPT, params)
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute(_INSERT_STEP_ATTEMPT, params)
                self._sqlite_retry_commit()
            else:
                raise
        return attempt_id

    def complete_step_attempt(
        self,
        *,
        attempt_id: str,
        status: str,
        reason_code_core: str | None = None,
        reason_code_detail: str | None = None,
        retryable: bool | None = None,
        error_summary: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        retryable_value = None if retryable is None else bool(retryable)
        metadata_json = None if metadata is None else json.dumps(metadata)
        params = (
            status,
            reason_code_core,
            reason_code_detail,
            retryable_value,
            error_summary,
            metadata_json,
            _utcnow_iso(),
            attempt_id,
        )
        query = """
            UPDATE workflow_step_attempts
            SET status = ?,
                reason_code_core = ?,
                reason_code_detail = ?,
                retryable = ?,
                error_summary = ?,
                metadata_json = COALESCE(?, metadata_json),
                ended_at = ?
            WHERE attempt_id = ?
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        try:
            self._sqlite_connection.execute(query, params)
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute(query, params)
                self._sqlite_retry_commit()
            else:
                raise

    def list_step_attempts(
        self,
        *,
        run_id: str,
        step_id: str | None = None,
        step_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM workflow_step_attempts WHERE run_id = ?"
        params: list[Any] = [str(run_id)]
        if step_id is not None:
            sql += " AND step_id = ?"
            params.append(str(step_id))
        if step_run_id is not None:
            sql += " AND step_run_id = ?"
            params.append(str(step_run_id))
        sql += " ORDER BY attempt_number ASC, started_at ASC, attempt_id ASC"

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, tuple(params), connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(sql, params).fetchall()

        attempts: list[dict[str, Any]] = []
        for row in rows:
            data = self._row_to_dict(row)
            metadata_raw = data.get("metadata_json")
            if isinstance(metadata_raw, (dict, list)):
                data["metadata_json"] = metadata_raw
            elif not metadata_raw:
                data["metadata_json"] = {}
            else:
                try:
                    data["metadata_json"] = json.loads(str(metadata_raw))
                except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS as exc:
                    logger.warning(
                        "Workflows DB: malformed step attempt metadata_json run_id={} attempt_id={}: {}",
                        run_id,
                        data.get("attempt_id"),
                        exc,
                    )
                    data["metadata_json"] = {}
            attempts.append(data)
        return attempts

    def get_last_failed_step_id(self, run_id: str) -> str | None:
        query = (
            "SELECT step_id FROM workflow_step_runs WHERE run_id = ? AND status = 'failed' "
            "ORDER BY ended_at DESC LIMIT 1"
        )
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, (run_id,), connection=conn)
            row = self._row_from_result(result)
            return row[0] if row else None

        row = self._sqlite_connection.cursor().execute(query, (run_id,)).fetchone()
        return row[0] if row else None

    def get_last_completed_step_run(
        self,
        *,
        run_id: str,
        before_ts: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the most recent succeeded step run, optionally before a timestamp."""
        query = "SELECT * FROM workflow_step_runs WHERE run_id = ? AND status = 'succeeded'"
        params: list[Any] = [str(run_id)]
        if before_ts:
            query += " AND ended_at IS NOT NULL AND ended_at < ?"
            params.append(str(before_ts))
        query += " ORDER BY ended_at DESC LIMIT 1"
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, tuple(params), connection=conn)
            row = self._row_from_result(result)
            return row.to_dict() if row else None

        row = self._sqlite_connection.cursor().execute(query, params).fetchone()
        return dict(row) if row else None

    def aggregate_run_token_usage(self, run_id: str) -> tuple[int | None, int | None, float | None]:
        """Aggregate token usage and cost across step outputs for a run."""
        query = "SELECT outputs_json FROM workflow_step_runs WHERE run_id = ? AND outputs_json IS NOT NULL"
        rows: list[Any]
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, (str(run_id),), connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(query, (str(run_id),)).fetchall()

        total_in = 0
        total_out = 0
        total_cost = 0.0
        have_tokens = False
        have_cost = False

        def _as_int(val: Any) -> int | None:
            try:
                if val is None:
                    return None
                return int(val)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return None

        def _as_float(val: Any) -> float | None:
            try:
                if val is None:
                    return None
                return float(val)
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                return None

        for row in rows:
            raw = None
            try:
                if isinstance(row, (WorkflowRowAdapter, dict)):
                    raw = row.get("outputs_json")
                else:
                    raw = row[0] if row else None
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                raw = None
            if raw is None:
                continue
            outputs: Any = raw
            if isinstance(raw, (bytes, bytearray)):
                try:
                    outputs = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    logger.debug("Skipping malformed outputs_json for run_id={}", run_id)
                    continue
            elif isinstance(raw, str):
                try:
                    outputs = json.loads(raw)
                except json.JSONDecodeError:
                    logger.debug("Skipping malformed outputs_json for run_id={}", run_id)
                    continue
            if not isinstance(outputs, dict):
                continue
            meta = outputs.get("metadata") if isinstance(outputs.get("metadata"), dict) else None
            usage = None
            if isinstance(meta, dict):
                usage = meta.get("token_usage") or meta.get("usage")
            if usage is None and isinstance(outputs.get("token_usage"), dict):
                usage = outputs.get("token_usage")
            if isinstance(usage, dict):
                in_val = _as_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
                out_val = _as_int(usage.get("completion_tokens") or usage.get("output_tokens"))
                if in_val is not None:
                    total_in += in_val
                    have_tokens = True
                if out_val is not None:
                    total_out += out_val
                    have_tokens = True
            cost_val = None
            if isinstance(meta, dict) and meta.get("cost_usd") is not None:
                cost_val = _as_float(meta.get("cost_usd"))
            elif outputs.get("cost_usd") is not None:
                cost_val = _as_float(outputs.get("cost_usd"))
            if cost_val is not None:
                total_cost += cost_val
                have_cost = True

        return (
            total_in if have_tokens else None,
            total_out if have_tokens else None,
            total_cost if have_cost else None,
        )

    @contextlib.contextmanager
    def _submission_transaction(
        self,
        tenant_id: str,
        user_id: str,
    ) -> Iterator[Callable[[str, tuple], dict[str, Any] | sqlite3.Row | None]]:
        """Serialize short reservation writes independently of quota I/O."""
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:

                def execute(query, params):
                    return self._execute_backend(query, params, connection=conn).first

                execute(
                    "SELECT set_config('app.workflow_tenant', ?, true), set_config('app.workflow_user', ?, true)",
                    (tenant_id, user_id),
                )
                yield execute
            return

        # The primary handle is shared with other workflow writers, some of
        # which commit independently. Give this transaction its own connection.
        private = self.db_path != ":memory:"
        manager = contextlib.closing(sqlite3.connect(self.db_path)) if private else self._sqlite_conn_guard(self._sqlite_connection)
        with manager as independent:
            conn = independent if independent is not None else self._sqlite_connection
            conn.row_factory = sqlite3.Row
            conn.create_function("workflow_utc", 1, _sqlite_workflow_utc, deterministic=True)
            with conn:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("BEGIN IMMEDIATE")
                yield lambda query, params: conn.execute(query, params).fetchone()

    def reserve_submission(
        self,
        tenant_id: str,
        user_id: str,
        idempotency_key: str,
    ) -> WorkflowRun | WorkflowSubmissionReservation | None:
        """Find a live run, claim admission, or let the caller wait for its peer."""
        now = datetime.now(timezone.utc)
        scope = (tenant_id, user_id, idempotency_key)
        cutoff = (now - timedelta(hours=_workflows_idempotency_ttl_hours())).isoformat()
        # The upsert locks this scope even across independent PostgreSQL workers.
        # After waiting on an earlier publisher the following SELECT has a fresh
        # snapshot, covering both new runs and pre-migration historical rows.
        token = str(uuid4())
        until = (now + timedelta(seconds=self.SUBMISSION_LEASE_SECONDS)).isoformat()
        claim = """
            INSERT INTO workflow_submission_reservations
                (tenant_id,user_id,idempotency_key,run_id,created_at,owner_token,lease_until)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant_id,user_id,idempotency_key) DO UPDATE SET
                owner_token = excluded.owner_token, lease_until = excluded.lease_until
            WHERE workflow_submission_reservations.lease_until <= ?
            RETURNING run_id,created_at
        """
        query = self._live_submission_query()
        with self._submission_transaction(tenant_id, user_id) as execute:
            existing = execute(query, (*scope, cutoff))
            if existing and not execute(
                "SELECT 1 FROM workflow_submission_reservations WHERE run_id = ?",
                (existing["run_id"],),
            ):
                return WorkflowRun(**dict(existing))
            execute(
                "DELETE FROM workflow_submission_reservations WHERE tenant_id = ? AND user_id = ? "
                "AND created_at < ? AND lease_until <= ?",
                (tenant_id, user_id, cutoff, now.isoformat()),
            )
            row = execute(claim, (*scope, str(uuid4()), now.isoformat(), token, until, now.isoformat()))
            if row is None:
                return None
            existing = execute(query, (*scope, cutoff))
            run = WorkflowRun(**dict(existing)) if existing else None
            receipt = WorkflowSubmissionReservation(
                tenant_id,
                user_id,
                row["run_id"],
                datetime.fromisoformat(row["created_at"]),
                token,
                run,
            )
            if run and (run.run_id != receipt.run_id or run.status != "queued"):
                execute(
                    "DELETE FROM workflow_submission_reservations WHERE run_id = ? AND owner_token = ?",
                    (receipt.run_id, token),
                )
                return run
            return receipt

    def renew_submission(self, reservation: WorkflowSubmissionReservation) -> bool:
        """Keep a live admission or scheduler call from being taken over."""
        deadline = (datetime.now(timezone.utc) + timedelta(seconds=self.SUBMISSION_LEASE_SECONDS)).isoformat()
        with self._submission_transaction(reservation.tenant_id, reservation.user_id) as execute:
            return bool(
                execute(
                    "UPDATE workflow_submission_reservations SET lease_until = ? "
                    "WHERE run_id = ? AND owner_token = ? RETURNING run_id",
                    (deadline, reservation.run_id, reservation.owner_token),
                )
            )

    def release_submission(self, reservation: WorkflowSubmissionReservation, *, finished: bool) -> bool:
        """Retire a handled receipt or allow immediate recovery of uncertain work."""
        with self._submission_transaction(reservation.tenant_id, reservation.user_id) as execute:
            if finished:
                query = (
                    "DELETE FROM workflow_submission_reservations WHERE run_id = ? AND owner_token = ? RETURNING run_id"
                )
            else:
                query = (
                    "UPDATE workflow_submission_reservations SET lease_until = '' "
                    "WHERE run_id = ? AND owner_token = ? RETURNING run_id"
                )
            return bool(execute(query, (reservation.run_id, reservation.owner_token)))

    _LIVE_SUBMISSION_QUERY = """
        SELECT * FROM workflow_runs
        WHERE tenant_id = ? AND user_id = ? AND idempotency_key = ? AND created_at >= ?
        ORDER BY created_at DESC, run_id DESC LIMIT 1
    """

    def _live_submission_query(self) -> str:
        if self._using_backend():
            return self._LIVE_SUBMISSION_QUERY
        # Some historical SQLite producers used a space or a local UTC offset.
        return self._LIVE_SUBMISSION_QUERY.replace("created_at", "workflow_utc(created_at)")

    def get_run_by_idempotency(self, tenant_id: str, user_id: str, idempotency_key: str) -> WorkflowRun | None:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=_workflows_idempotency_ttl_hours())
        params = (tenant_id, user_id, idempotency_key, cutoff.isoformat())
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                row = self._execute_backend(self._live_submission_query(), params, connection=conn).first
        else:
            with self._sqlite_conn_guard(self._sqlite_connection):
                row = self._sqlite_connection.execute(self._live_submission_query(), params).fetchone()
        return WorkflowRun(**dict(row)) if row else None

    def update_step_lock_and_heartbeat(
        self,
        *,
        step_run_id: str,
        locked_by: str | None = None,
        lock_ttl_seconds: int | None = None,
    ) -> None:
        now = datetime.utcnow().replace(tzinfo=timezone.utc)
        locked_at = now.isoformat()
        lock_expires_at = None
        if lock_ttl_seconds is not None:
            lock_expires_at = (now + __import__("datetime").timedelta(seconds=lock_ttl_seconds)).isoformat()
        params = (
            locked_by,
            locked_at,
            lock_expires_at,
            locked_at,
            step_run_id,
        )
        query = """
            UPDATE workflow_step_runs
            SET locked_by = COALESCE(?, locked_by), locked_at = ?, lock_expires_at = COALESCE(?, lock_expires_at), heartbeat_at = ?
            WHERE step_run_id = ?
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        with self._sqlite_conn_guard(self._sqlite_connection):
            try:
                self._sqlite_connection.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise
        try:
            from loguru import logger as _logger
            _logger.debug(f"WorkflowsDB: heartbeat step_run_id={step_run_id}")
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pass

    def find_orphan_step_runs(self, cutoff_iso: str) -> list[dict[str, Any]]:
        sql = (
            "SELECT * FROM workflow_step_runs WHERE status = 'running' AND (heartbeat_at IS NULL OR heartbeat_at < ?)"
        )
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, (cutoff_iso,), connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(sql, (cutoff_iso,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ---------- Subprocess tracking ----------
    def update_step_subprocess(
        self,
        *,
        step_run_id: str,
        pid: int | None = None,
        pgid: int | None = None,
        workdir: str | None = None,
        stdout_path: str | None = None,
        stderr_path: str | None = None,
    ) -> None:
        params = (
            pid,
            pgid,
            workdir,
            stdout_path,
            stderr_path,
            step_run_id,
        )
        query = """
            UPDATE workflow_step_runs
            SET pid = COALESCE(?, pid), pgid = COALESCE(?, pgid), workdir = COALESCE(?, workdir),
                stdout_path = COALESCE(?, stdout_path), stderr_path = COALESCE(?, stderr_path)
            WHERE step_run_id = ?
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        try:
            self._sqlite_connection.execute(query, params)
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute(query, params)
                self._sqlite_retry_commit()
            else:
                raise

    def find_running_subprocesses_for_run(self, run_id: str) -> list[dict[str, Any]]:
        sql = (
            "SELECT step_run_id, pid, pgid, workdir, stdout_path, stderr_path FROM workflow_step_runs "
            "WHERE run_id = ? AND status = 'running' AND (pid IS NOT NULL OR pgid IS NOT NULL)"
        )
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, (run_id,), connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(sql, (run_id,)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ---------- Artifacts ----------
    def add_artifact(
        self,
        *,
        artifact_id: str,
        tenant_id: str,
        run_id: str,
        step_run_id: str | None,
        type: str,
        uri: str,
        size_bytes: int | None = None,
        mime_type: str | None = None,
        checksum_sha256: str | None = None,
        encryption: str | None = None,
        owned_by: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        params = (
            artifact_id,
            tenant_id,
            run_id,
            step_run_id,
            type,
            uri,
            size_bytes,
            mime_type,
            checksum_sha256,
            encryption,
            owned_by,
            json.dumps(metadata or {}),
            _utcnow_iso(),
        )
        query = """
            INSERT INTO workflow_artifacts(
                artifact_id, tenant_id, run_id, step_run_id, type, uri, size_bytes, mime_type, checksum_sha256,
                encryption, owned_by, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return

        try:
            self._sqlite_connection.execute(query, params)
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute(query, params)
                self._sqlite_retry_commit()
            else:
                raise

    # ---------- Research wait links ----------
    def upsert_research_wait_link(
        self,
        *,
        wait_id: str,
        tenant_id: str,
        workflow_run_id: str,
        step_id: str,
        research_run_id: str,
        checkpoint_id: str,
        checkpoint_type: str,
        wait_status: str,
        wait_payload: dict[str, Any],
        active_poll_seconds: float,
    ) -> None:
        now = _utcnow_iso()
        params = (
            str(wait_id),
            str(tenant_id),
            str(workflow_run_id),
            str(step_id),
            str(research_run_id),
            str(checkpoint_id),
            str(checkpoint_type),
            str(wait_status),
            json.dumps(wait_payload or {}),
            float(active_poll_seconds),
            now,
            now,
        )
        query = """
            INSERT INTO workflow_research_waits(
                wait_id,
                tenant_id,
                workflow_run_id,
                step_id,
                research_run_id,
                checkpoint_id,
                checkpoint_type,
                wait_status,
                wait_payload_json,
                active_poll_seconds,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(workflow_run_id, step_id) DO UPDATE SET
                wait_id = excluded.wait_id,
                resumed_at = NULL,
                research_run_id = excluded.research_run_id,
                checkpoint_id = excluded.checkpoint_id,
                checkpoint_type = excluded.checkpoint_type,
                wait_status = excluded.wait_status,
                wait_payload_json = excluded.wait_payload_json,
                active_poll_seconds = excluded.active_poll_seconds,
                updated_at = excluded.updated_at
        """

        with self._research_wait_transaction() as execute:
            run = execute(
                self._lock_research_wait_row(
                    "SELECT status, cancel_requested FROM workflow_runs WHERE run_id=? AND tenant_id=?"
                ),
                (workflow_run_id, tenant_id),
            ).fetchone()
            if not run or run["status"] == "cancelled" or run["cancel_requested"]:
                return
            previous = execute(
                self._lock_research_wait_row(
                    "SELECT * FROM workflow_research_waits WHERE workflow_run_id=? AND step_id=?"
                ),
                (workflow_run_id, step_id),
            ).fetchone()
            if previous and previous["wait_status"] in {"resuming", "resumed"}:
                if (previous["wait_id"], previous["research_run_id"], previous["checkpoint_id"]) == (
                    wait_id,
                    research_run_id,
                    checkpoint_id,
                ) and wait_status == "waiting":
                    return
                execute(
                    "UPDATE workflow_step_runs SET status='cancelled', ended_at=? "
                    "WHERE tenant_id=? AND run_id=? AND step_id=? AND status='queued' AND locked_by=?",
                    (now, tenant_id, workflow_run_id, step_id, previous["wait_id"]),
                )
            execute(query, params)

    def get_research_wait_link(self, *, workflow_run_id: str, step_id: str) -> dict[str, Any] | None:
        query = """
            SELECT * FROM workflow_research_waits
            WHERE workflow_run_id = ? AND step_id = ?
            LIMIT 1
        """
        params = (str(workflow_run_id), str(step_id))
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, params, connection=conn)
            row = self._row_from_result(result)
            return row.to_dict() if row else None

        conn = self._acquire_sqlite()
        try:
            row = conn.cursor().execute(query, params).fetchone()
            return dict(row) if row else None
        finally:
            self._release_sqlite(conn)

    def _lock_research_wait_row(self, query: str) -> str:
        """SQLite already holds its write lock for the whole research wait transaction."""
        if self._using_backend():
            query += " FOR UPDATE"
        return query

    @contextlib.contextmanager
    def _research_wait_transaction(self):
        """Use a single checkout for the wait, its run and its continuation step."""
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:

                def execute(query, params=()):
                    return WorkflowsBackendCursorAdapter(self._execute_backend(query, params, connection=conn))

                yield execute
        else:
            with self._sqlite_conn_guard(self._sqlite_connection), self._sqlite_connection:
                self._sqlite_connection.execute("BEGIN IMMEDIATE")
                yield self._sqlite_connection.execute

    def claim_research_waits_for_resume(
        self,
        *,
        research_run_id: str,
        checkpoint_id: str,
        owner_user_id: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Record an authorized notification once. Resuming links are durable pending work."""
        query = """
            UPDATE workflow_research_waits SET wait_status = 'resuming', updated_at = ?
            WHERE research_run_id = ? AND checkpoint_id = ? AND wait_status = 'waiting'
              AND EXISTS (SELECT 1 FROM workflow_runs r WHERE r.run_id = workflow_research_waits.workflow_run_id
                AND r.tenant_id = workflow_research_waits.tenant_id AND NOT r.cancel_requested
                AND r.status <> 'cancelled' """
        params: tuple[str, ...] = (_utcnow_iso(), research_run_id, checkpoint_id)
        if owner_user_id is not None:
            query += " AND r.user_id = ?"
            params += (owner_user_id,)
        if tenant_id is not None:
            query += " AND r.tenant_id = ?"
            params += (tenant_id,)
        with self._research_wait_transaction() as execute:
            return [self._row_to_dict(row) for row in execute(query + ") RETURNING *", params).fetchall()]

    def list_pending_research_waits(
        self,
        *,
        research_run_id: str | None = None,
        checkpoint_id: str | None = None,
        owner_user_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
        after_wait_id: str | None = None,
        include_waiting: bool = False,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT w.*, r.user_id AS owner_user_id FROM workflow_research_waits w
            JOIN workflow_runs r ON r.run_id = w.workflow_run_id AND r.tenant_id = w.tenant_id
            JOIN workflow_step_runs s ON s.step_run_id = (
                SELECT step_run_id FROM workflow_step_runs WHERE run_id = w.workflow_run_id AND step_id = w.step_id
                ORDER BY started_at DESC, step_run_id DESC LIMIT 1)
            WHERE (w.wait_status = 'resuming' OR (w.wait_status = 'waiting' AND ?))
              AND r.status = 'waiting_human' AND NOT r.cancel_requested
              AND s.tenant_id = w.tenant_id
              AND (s.status = 'waiting_human' OR (s.status = 'queued' AND s.locked_by = w.wait_id))
        """
        params: tuple = (include_waiting,)
        if research_run_id is not None:
            query += " AND w.research_run_id = ? AND w.checkpoint_id = ?"
            params += (research_run_id, checkpoint_id)
        if owner_user_id is not None:
            query += " AND r.user_id = ?"
            params += (owner_user_id,)
        if tenant_id is not None:
            query += " AND w.tenant_id = ?"
            params += (tenant_id,)
        if after_wait_id is not None:
            query += " AND w.wait_id > ?"
            params += (after_wait_id,)
        query += " ORDER BY w.wait_id LIMIT ?"
        params += (max(0, limit),)
        if self._using_backend():
            rows = self._rows_from_result(self._execute_backend(query, params))
        else:
            with self._sqlite_conn_guard(self._sqlite_connection):
                rows = self._sqlite_connection.execute(query, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def _research_wait_step(self, execute, link, *, allow_waiting=False):
        """Lock in run-then-link order before checking the authoritative current step."""
        run = execute(
            self._lock_research_wait_row(
                "SELECT user_id FROM workflow_runs WHERE run_id=? AND tenant_id=? "
                "AND status='waiting_human' AND NOT cancel_requested"
            ),
            (link["workflow_run_id"], link["tenant_id"]),
        ).fetchone()
        if not run or ("owner_user_id" in link and run["user_id"] != link["owner_user_id"]):
            return None
        match = execute(
            self._lock_research_wait_row(
                "SELECT wait_id FROM workflow_research_waits WHERE wait_id=? AND tenant_id=? "
                "AND workflow_run_id=? AND step_id=? AND research_run_id=? AND checkpoint_id=? "
                "AND updated_at=? AND (wait_status='resuming' OR (wait_status='waiting' AND ?))"
            ),
            tuple(
                link[k]
                for k in (
                    "wait_id",
                    "tenant_id",
                    "workflow_run_id",
                    "step_id",
                    "research_run_id",
                    "checkpoint_id",
                    "updated_at",
                )
            )
            + (allow_waiting,),
        ).fetchone()
        if not match:
            return None
        step = execute(
            self._lock_research_wait_row(
                "SELECT * FROM workflow_step_runs WHERE tenant_id=? AND run_id=? AND step_id=? "
                "ORDER BY started_at DESC, step_run_id DESC LIMIT 1"
            ),
            (link["tenant_id"], link["workflow_run_id"], link["step_id"]),
        ).fetchone()
        if not step or step["status"] != "waiting_human" or step["step_run_id"] == link["wait_id"]:
            return step
        # New links name their parked step. Historical links have independent IDs.
        parked = execute(
            "SELECT step_run_id FROM workflow_step_runs WHERE step_run_id=? AND tenant_id=? AND run_id=? AND step_id=?",
            (link["wait_id"], link["tenant_id"], link["workflow_run_id"], link["step_id"]),
        ).fetchone()
        if parked:
            return None
        outputs = step["outputs_json"] or "{}"
        try:
            outputs = json.loads(outputs) if isinstance(outputs, str) else outputs
        except ValueError:
            return None
        if not isinstance(outputs, dict):
            return None
        for name, expected in (
            ("reason", "research_checkpoint"),
            ("run_id", link["research_run_id"]),
            ("research_checkpoint_id", link["checkpoint_id"]),
        ):
            if outputs.get(name) and outputs[name] != expected:
                return None
        return step

    def reserve_research_wait_step(self, link: dict[str, Any], *, source_approved: bool = False) -> str | None:
        """Persist the continuation before spawning it. A new process can deliver the same queued step."""
        with self._research_wait_transaction() as execute:
            step = self._research_wait_step(execute, link, allow_waiting=source_approved)
            if step is None:
                return None
            if source_approved and link["wait_status"] == "waiting":
                execute("UPDATE workflow_research_waits SET wait_status='resuming' WHERE wait_id=?", (link["wait_id"],))
            if step["status"] == "queued" and step["locked_by"] == link["wait_id"]:
                return str(step["step_run_id"])
            if step["status"] != "waiting_human":
                return None
            step_run_id = uuid4().hex
            execute(
                """
                INSERT INTO workflow_step_runs
                    (step_run_id,tenant_id,run_id,step_id,name,type,status,started_at,inputs_json,assigned_to,locked_by)
                VALUES (?,?,?,?,?,?,'queued',?,?,?,?)
            """,
                (
                    step_run_id,
                    step["tenant_id"],
                    step["run_id"],
                    step["step_id"],
                    step["name"],
                    step["type"],
                    _utcnow_iso(),
                    step["inputs_json"],
                    step["assigned_to"],
                    link["wait_id"],
                ),
            )
            return step_run_id

    def start_reserved_research_wait_step(
        self,
        link: dict[str, Any],
        step_run_id: str,
        *,
        attempt_metadata: dict | None = None,
    ) -> str | None:
        """Transfer one exact queued reservation to the engine, acknowledging its link atomically."""
        with self._research_wait_transaction() as execute:
            step = self._research_wait_step(execute, link)
            if (
                step is None
                or step["step_run_id"] != step_run_id
                or step["status"] != "queued"
                or step["locked_by"] != link["wait_id"]
            ):
                return None
            now = _utcnow_iso()
            execute(
                "UPDATE workflow_step_runs SET status='running', attempt=1, locked_by='engine', heartbeat_at=? "
                "WHERE step_run_id=?",
                (now, step_run_id),
            )
            execute(
                "UPDATE workflow_runs SET status='running', status_reason=NULL WHERE run_id=?",
                (link["workflow_run_id"],),
            )
            execute(
                "UPDATE workflow_research_waits SET wait_status='resumed', resumed_at=?, updated_at=? WHERE wait_id=?",
                (now, now, link["wait_id"]),
            )
            attempt_id = str(uuid4())
            execute(
                _INSERT_STEP_ATTEMPT,
                (
                    attempt_id,
                    link["tenant_id"],
                    link["workflow_run_id"],
                    step_run_id,
                    link["step_id"],
                    1,
                    "running",
                    json.dumps(attempt_metadata or {}),
                    now,
                ),
            )
            return attempt_id

    def _cancel_research_waits(self, run_id: str, conn) -> None:
        statements = (
            "UPDATE workflow_step_runs SET status='cancelled', ended_at=? WHERE run_id=? AND status='queued' "
            "AND EXISTS (SELECT 1 FROM workflow_research_waits w WHERE w.wait_id=workflow_step_runs.locked_by "
            "AND w.workflow_run_id=workflow_step_runs.run_id AND w.step_id=workflow_step_runs.step_id)",
            "UPDATE workflow_research_waits SET wait_status='cancelled', updated_at=? "
            "WHERE workflow_run_id=? AND wait_status IN ('waiting','resuming')",
        )
        for query in statements:
            if self._using_backend():
                self._execute_backend(query, (_utcnow_iso(), run_id), connection=conn)
            else:
                conn.execute(query, (_utcnow_iso(), run_id))

    def cancel_research_wait_links_for_run(self, *, workflow_run_id: str) -> None:
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(
                    "SELECT run_id FROM workflow_runs WHERE run_id=? FOR UPDATE", (workflow_run_id,), connection=conn
                )
                self._cancel_research_waits(workflow_run_id, conn)
        else:
            with self._sqlite_conn_guard(self._sqlite_connection), self._sqlite_connection:
                self._cancel_research_waits(workflow_run_id, self._sqlite_connection)

    @staticmethod
    def artifact_retention_cutoff(retention_days: int, now: datetime | None = None) -> str:
        """Earliest visible creation time under the active retention policy."""
        return ((now or datetime.now(timezone.utc)) - timedelta(days=retention_days)).isoformat()

    def _artifact_read_cutoff(self) -> str | None:
        days = workflow_artifact_retention_days()
        return self.artifact_retention_cutoff(days) if days is not None else None

    def list_artifacts_for_run(self, run_id: str) -> list[dict[str, Any]]:
        sql = "SELECT * FROM workflow_artifacts WHERE run_id = ?"
        cutoff = self._artifact_read_cutoff()
        params: tuple[str, ...] = (run_id,)
        if cutoff is not None:
            sql += " AND created_at >= ?"
            params += (cutoff,)
        sql += " ORDER BY created_at ASC"
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, params, connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(sql, params).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            data = self._row_to_dict(r)
            # Decode metadata_json; attempt to decrypt if envelope present and key available
            md: dict[str, Any] = {}
            try:
                md = json.loads(data.get("metadata_json") or "{}")
                if isinstance(md, dict) and "_encrypted" in md:
                    try:
                        from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob
                        dec = decrypt_json_blob(md.get("_encrypted") or {})
                        if isinstance(dec, dict):
                            md = dec
                        else:
                            # Hide encrypted content when key not available
                            md = {"_encrypted": True}
                    except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                        md = {"_encrypted": True}
            except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                pass
            data["metadata_json"] = md
            out.append(data)
        return out

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        query = "SELECT * FROM workflow_artifacts WHERE artifact_id = ?"
        cutoff = self._artifact_read_cutoff()
        params: tuple[str, ...] = (artifact_id,)
        if cutoff is not None:
            query += " AND created_at >= ?"
            params += (cutoff,)
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(query, params, connection=conn)
            row = self._row_from_result(result)
            if not row:
                return None
            data = row.to_dict()
        else:
            row = self._sqlite_connection.cursor().execute(query, params).fetchone()
            if not row:
                return None
            data = dict(row)

        try:
            md = json.loads(data.get("metadata_json") or "{}")
            if isinstance(md, dict) and "_encrypted" in md:
                try:
                    from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob
                    dec = decrypt_json_blob(md.get("_encrypted") or {})
                    md = dec if isinstance(dec, dict) else {"_encrypted": True}
                except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
                    md = {"_encrypted": True}
            data["metadata_json"] = md
        except _WORKFLOWS_DB_NONCRITICAL_EXCEPTIONS:
            pass
        return data

    def delete_artifact(self, artifact_id: str) -> None:
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend("DELETE FROM workflow_artifacts WHERE artifact_id = ?", (artifact_id,), connection=conn)
            return
        cur = self._sqlite_connection.cursor()
        try:
            cur.execute("DELETE FROM workflow_artifacts WHERE artifact_id = ?", (artifact_id,))
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute("DELETE FROM workflow_artifacts WHERE artifact_id = ?", (artifact_id,))
                self._sqlite_retry_commit()
            else:
                raise

    def _artifact_file_still_referenced(self, conn: Any, uri: str) -> bool:
        """Check remaining registrations in the transaction retiring the expired row."""
        # Any step can reference this file. Narrow by literal filename, then compare
        # paths so redundant separators and dot components cannot hide a live copy.
        path = Path(uri.removeprefix("file://"))
        name = path.name.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        query = "SELECT uri FROM workflow_artifacts WHERE uri = ? OR LOWER(uri) LIKE LOWER(?) ESCAPE '!'"
        params = (uri, f"file://%{name}%")
        if self._using_backend():
            rows = self._rows_from_result(self._execute_backend(query, params, connection=conn))
        else:
            rows = self._sqlite_retry_execute(query, params).fetchall()
        return any(
            other == uri or (other.startswith("file://") and Path(other[7:]) == path)
            for row in rows if (other := row["uri"])
        )

    def clean_expired_artifact(
        self,
        artifact_id: str,
        cutoff: str,
        uri: str,
        unlink: Callable[[], bool | None] | None,
        *,
        observed: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        """Hold the matching row until local removal succeeds or confirms absence."""
        sql = "DELETE FROM workflow_artifacts WHERE artifact_id = ? AND created_at < ? AND COALESCE(uri, '') = ?"
        params: tuple[Any, ...] = (artifact_id, cutoff, uri)
        if observed is not None:
            # A replacement at the same URI must not inherit a prior owner's cleanup.
            sql += """
                AND tenant_id = ? AND run_id = ? AND created_at = ?
                AND COALESCE(step_run_id, '') = ? AND COALESCE(type, '') = ?
            """
            params += (
                observed["tenant_id"], observed["run_id"], observed["created_at"],
                observed.get("step_run_id") or "", observed.get("type") or "",
            )
            if unlink is not None:
                sql += """
                    AND EXISTS (
                        SELECT 1 FROM workflow_step_runs s
                        JOIN workflow_runs r ON r.run_id = s.run_id AND r.tenant_id = s.tenant_id
                        WHERE s.step_run_id = workflow_artifacts.step_run_id
                          AND s.tenant_id = workflow_artifacts.tenant_id
                          AND s.run_id = workflow_artifacts.run_id
                          AND COALESCE(s.workdir, '') = ? AND COALESCE(s.type, '') = ?
                    )
                """
                params += (observed.get("gc_workdir") or "", observed.get("gc_step_type") or "")
        use_backend = self._using_backend()
        guard = contextlib.nullcontext() if use_backend else self._sqlite_conn_guard(self._sqlite_connection)
        with guard, (self._postgres_backend.transaction() if use_backend else self._sqlite_connection) as conn:
            if use_backend:
                removed = self._execute_backend(sql, params, connection=conn).rowcount
            else:
                removed = self._sqlite_retry_execute(sql, params).rowcount
            if not removed or unlink is None:
                return bool(removed), False
            if self._artifact_file_still_referenced(conn, uri):
                return True, False
            try:
                deleted = unlink()
            except FileNotFoundError:
                return True, False
            return True, deleted is not False

    def list_artifacts_older_than(self, cutoff_iso: str) -> list[dict[str, Any]]:
        """Load cleanup authority from the persisted step, never from artifact metadata."""
        sql = """
            SELECT a.*, s.step_run_id AS gc_step, s.workdir AS gc_workdir, s.type AS gc_step_type
            FROM workflow_artifacts a
            LEFT JOIN workflow_runs r ON r.run_id = a.run_id AND r.tenant_id = a.tenant_id
            LEFT JOIN workflow_step_runs s ON s.step_run_id = a.step_run_id
                AND s.run_id = r.run_id AND s.tenant_id = r.tenant_id
            WHERE a.created_at < ?
        """
        rows: list[Any]
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                result = self._execute_backend(sql, (cutoff_iso,), connection=conn)
            rows = self._rows_from_result(result)
        else:
            rows = self._sqlite_connection.cursor().execute(sql, (cutoff_iso,)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(self._row_to_dict(r))
        return out

    # ---------- Human-in-the-loop decisions ----------
    def approve_step_decision(
        self,
        *,
        run_id: str,
        step_id: str,
        approved_by: str,
        comment: str | None = None,
    ) -> None:
        """Mark step decision approved and set final status to succeeded for matching rows.

        For v0.1, we update all rows matching run_id and step_id.
        """
        params = ("approved", approved_by, _utcnow_iso(), comment or "", "succeeded", run_id, step_id)
        query = (
            "UPDATE workflow_step_runs SET decision = ?, approved_by = ?, approved_at = ?, review_comment = ?, status = ? "
            "WHERE run_id = ? AND step_id = ?"
        )
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return
        cur = self._sqlite_connection.cursor()
        try:
            cur.execute(query, params)
            self._sqlite_connection.commit()
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                self._sqlite_retry_execute(query, params)
                self._sqlite_retry_commit()
            else:
                raise

    # ---------- Webhook DLQ ----------
    def enqueue_webhook_dlq(self, *, tenant_id: str, run_id: str, url: str, body: dict[str, Any] | None = None, last_error: str | None = None) -> None:
        params = (
            tenant_id,
            run_id,
            url,
            json.dumps(body or {}),
            0,
            None,
            last_error or "",
            _utcnow_iso(),
        )
        query = """
            INSERT INTO workflow_webhook_dlq(
                tenant_id, run_id, url, body_json, attempts, next_attempt_at, last_error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                self._execute_backend(query, params, connection=conn)
            return
        with self._sqlite_conn_guard(self._sqlite_connection):
            cur = self._sqlite_connection.cursor()
            try:
                cur.execute(query, params)
                self._sqlite_connection.commit()
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    self._sqlite_retry_execute(query, params)
                    self._sqlite_retry_commit()
                else:
                    raise

    _DLQ_SELECT = (
        "SELECT id, tenant_id, run_id, url, body_json, attempts, next_attempt_at, last_error, created_at "
        "FROM workflow_webhook_dlq "
    )

    def _webhook_dlq_rows(self, query: str, params: tuple) -> list[dict[str, Any]]:
        # The backend adapter preserves the column names and native TIMESTAMPTZ values.
        if self._using_backend():
            rows = self._rows_from_result(self._execute_backend(query, params))
        else:
            with self._sqlite_conn_guard(self._sqlite_connection):
                rows = self._sqlite_connection.execute(query, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def _webhook_dlq_write(self, query: str, params: tuple) -> bool:
        """Commit one conditional mutation before releasing the claim or starting HTTP."""
        if self._using_backend():
            with self._postgres_backend.transaction() as conn:
                return self._execute_backend(query, params, connection=conn).rowcount == 1
        with self._sqlite_conn_guard(self._sqlite_connection):
            with self._sqlite_connection:
                return self._sqlite_connection.execute(query, params).rowcount == 1

    def _webhook_due_condition(self) -> tuple[str, tuple]:
        if self._using_backend():
            return "(next_attempt_at IS NULL OR next_attempt_at <= NOW())", ()
        return "(next_attempt_at IS NULL OR workflow_utc(next_attempt_at) <= workflow_utc(?))", (_utcnow_iso(),)

    def list_webhook_dlq_due(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """List ready rows by retry instant (creation instant for an unscheduled row), then ID."""
        due, params = self._webhook_due_condition()
        order = "COALESCE(next_attempt_at, created_at)"
        if not self._using_backend():
            order = "workflow_utc(COALESCE(next_attempt_at, created_at))"
        return self._webhook_dlq_rows(
            self._DLQ_SELECT + "WHERE " + due + " ORDER BY " + order + ", id LIMIT ?", (*params, limit),
        )

    def list_webhook_dlq_all(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """List all DLQ rows in stable creation order for the admin UI."""
        order = "created_at" if self._using_backend() else "workflow_utc(created_at)"
        return self._webhook_dlq_rows(
            self._DLQ_SELECT + "ORDER BY " + order + ", id LIMIT ? OFFSET ?", (limit, offset),
        )

    def get_webhook_dlq(self, *, dlq_id: int) -> dict[str, Any] | None:
        """Read the one row requested for an explicit admin replay."""
        rows = self._webhook_dlq_rows(self._DLQ_SELECT + "WHERE id = ?", (dlq_id,))
        return rows[0] if rows else None

    def claim_webhook_dlq(
        self, *, dlq_id: int, attempts: int, timeout: float, spend_attempt: bool = True, replay: bool = False,
    ) -> str | None:
        """Acquire a fresh lease only if the observed generation is still eligible.

        A manual replay may bypass backoff, but must wait for a live delivery. Claim
        only the row about to be sent so later items in a batch never wait out their lease.
        """
        due, params = self._webhook_due_condition()
        eligible = "(lease_token IS NULL OR " + due + ")" if replay else due
        token = uuid4().hex
        # HTTP has a total timeout. Leave room for the response and commit before
        # the next process recovers a claim after an uncertain acknowledgement.
        lease_seconds = max(30.0, timeout * 2)
        if self._using_backend():
            deadline = "NOW() + (? * INTERVAL '1 second')"
            lease: float | str = lease_seconds
        else:
            deadline = "?"
            lease = (datetime.fromisoformat(params[0]) + timedelta(seconds=lease_seconds)).isoformat()
        changed = self._webhook_dlq_write(
            "UPDATE workflow_webhook_dlq SET lease_token = ?, attempts = attempts + ?, next_attempt_at = "  # nosec B608
            + deadline + " WHERE id = ? AND attempts = ? AND " + eligible,
            (token, int(spend_attempt), lease, dlq_id, attempts, *params),
        )
        return token if changed else None

    def _webhook_lease_condition(self, token: str | None) -> tuple[str, tuple]:
        if token is None:
            return "lease_token IS NULL", ()
        due, params = self._webhook_due_condition()
        return "lease_token = ? AND NOT " + due, (token, *params)

    def delete_webhook_dlq(self, *, dlq_id: int, lease_token: str | None = None) -> bool:
        """Acknowledge a delivery only while its claim is live."""
        owned, params = self._webhook_lease_condition(lease_token)
        return self._webhook_dlq_write(
            "DELETE FROM workflow_webhook_dlq WHERE id = ? AND " + owned, (dlq_id, *params),  # nosec B608
        )

    def update_webhook_dlq_failure(
        self, *, dlq_id: int, last_error: str, next_attempt_at_iso: str | None,
        attempts: int | None = None, lease_token: str | None = None,
    ) -> bool:
        """Release an owned claim into backoff, or update an unclaimed legacy row."""
        owned, params = self._webhook_lease_condition(lease_token)
        return self._webhook_dlq_write(
            "UPDATE workflow_webhook_dlq SET attempts = COALESCE(?, attempts + 1), last_error = ?, "  # nosec B608
            "next_attempt_at = ?, lease_token = NULL WHERE id = ? AND " + owned,
            (attempts, last_error, next_attempt_at_iso, dlq_id, *params),
        )

    def reject_step_decision(
        self,
        *,
        run_id: str,
        step_id: str,
        approved_by: str,
        comment: str | None = None,
        connection: Any = None,
    ) -> None:
        """Mark step decision rejected and set status to failed for matching rows."""
        params = ("rejected", approved_by, _utcnow_iso(), comment or "", "failed", run_id, step_id)
        query = (
            "UPDATE workflow_step_runs SET decision = ?, approved_by = ?, approved_at = ?, review_comment = ?, status = ? "
            "WHERE run_id = ? AND step_id = ?"
        )
        if self._using_backend():
            if connection is None:
                with self._postgres_backend.transaction() as conn:
                    self._execute_backend(query, params, connection=conn)
            else:
                self._execute_backend(query, params, connection=connection)
            return
        cur = self._sqlite_connection.cursor()
        cur.execute(query, params)
        self._sqlite_connection.commit()


__all__ = ["WorkflowsDatabase", "WorkflowDefinition", "WorkflowRun", "DEFAULT_DB_PATH"]
