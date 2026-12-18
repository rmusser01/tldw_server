from __future__ import annotations

import asyncio
import contextlib
import os
import sqlite3
import threading
from collections.abc import Callable

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.DB_Manager import (
    create_workflows_database,
    get_content_backend_instance,
)
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.testing import is_truthy

_WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    BackendDatabaseError,
    *_PG_ERRORS,
    ConnectionError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    sqlite3.Error,
)


_POSTGRES_WORKFLOW_VACUUM_TABLES = (
    "workflows",
    "workflow_runs",
    "workflow_events",
    "workflow_event_counters",
    "workflow_step_runs",
    "workflow_step_attempts",
    "workflow_artifacts",
    "workflow_research_waits",
    "workflow_webhook_dlq",
)


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "")
    if not v:
        return default
    return is_truthy(v.lower())


async def run_housekeeping_cycle(
    stop_event: asyncio.Event,
    operation: Callable[[WorkflowsDatabase, Callable[[], bool]], None],
) -> None:
    """Run one synchronous sweep off-loop, with cooperative stop between operations."""
    cancelled = threading.Event()

    def stopping() -> bool:
        return cancelled.is_set() or stop_event.is_set()

    def run() -> None:
        if stopping():
            return
        db = create_workflows_database(backend=get_content_backend_instance())
        try:
            if not stopping():
                operation(db, stopping)
        finally:
            # SQLite handles belong to this sweep. The PostgreSQL pool is shared.
            if db.backend is None:
                db.close()

    try:
        await asyncio.to_thread(run)
    finally:
        # Cancelling the await cannot interrupt a running database statement.
        cancelled.set()


def _vacuum_postgres_workflow_tables(db: WorkflowsDatabase, stopping: Callable[[], bool]) -> None:
    """Run VACUUM ANALYZE only for tables owned by the Workflows module."""
    backend = db.backend
    if backend is None:
        return
    conn = backend.connect()
    try:
        if stopping():
            return
        # connect() applies session settings in a transaction on this dedicated
        # connection. VACUUM needs those settings committed before autocommit.
        old_autocommit = conn.autocommit
        if not old_autocommit:
            conn.commit()
            conn.autocommit = True
        try:
            cursor = conn.cursor()
            ident = backend.escape_identifier
            for table_name in _POSTGRES_WORKFLOW_VACUUM_TABLES:
                if stopping():
                    return
                cursor.execute(f"VACUUM ANALYZE {ident(table_name)}")
        finally:
            if not old_autocommit:
                conn.autocommit = False
    finally:
        backend.disconnect(conn)


def _maintain_database(db: WorkflowsDatabase, stopping: Callable[[], bool]) -> None:
    """Checkpoint or vacuum only the configured Workflow store."""
    if db.backend and db.backend_type == BackendType.POSTGRESQL:
        # Optional manual VACUUM ANALYZE - autovacuum normally covers this
        if _env_bool("WORKFLOWS_POSTGRES_VACUUM", False):
            try:
                _vacuum_postgres_workflow_tables(db, stopping)
                if not stopping():
                    logger.info("Workflows DB maintenance: VACUUM ANALYZE completed for workflow Postgres tables")
            except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).warning("Workflows DB maintenance: Postgres VACUUM failed")
    else:
        # SQLite: run a checkpoint and optional compact vacuum
        try:
            checkpoint_mode = os.getenv("WORKFLOWS_SQLITE_CHECKPOINT", "TRUNCATE").upper()
            if checkpoint_mode not in {"PASSIVE", "RESTART", "TRUNCATE"}:
                checkpoint_mode = "TRUNCATE"
            try:
                db._conn.execute(f"PRAGMA wal_checkpoint({checkpoint_mode});")  # type: ignore[attr-defined]
            except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as e:
                # Some environments may not be in WAL mode; ignore
                logger.bind(error_type=type(e).__name__).debug("Workflows DB maintenance: WAL checkpoint skipped")

            if stopping():
                return
            # PRAGMA optimize is a lightweight hint to SQLite
            try:
                db._conn.execute("PRAGMA optimize;")  # type: ignore[attr-defined]
            except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).debug("Workflows DB maintenance: PRAGMA optimize skipped")

            if not stopping() and _env_bool("WORKFLOWS_SQLITE_VACUUM", False):
                try:
                    db._conn.execute("VACUUM;")  # type: ignore[attr-defined]
                    logger.info("Workflows DB maintenance: SQLite VACUUM completed")
                except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as ve:
                    logger.bind(error_type=type(ve).__name__).warning("Workflows DB maintenance: SQLite VACUUM failed")
        except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__).warning("Workflows DB maintenance (SQLite) failed")


async def run_workflows_db_maintenance(stop_event: asyncio.Event) -> None:
    """Periodic DB maintenance for Workflows (checkpoint/VACUUM), gated by env.

    Env:
      WORKFLOWS_DB_MAINTENANCE_ENABLED=true|false  (caller decides to start)
      WORKFLOWS_DB_MAINTENANCE_INTERVAL_SEC=1800   (seconds between runs)

      For SQLite:
        WORKFLOWS_SQLITE_CHECKPOINT=TRUNCATE|RESTART|PASSIVE (default TRUNCATE)
        WORKFLOWS_SQLITE_VACUUM=true|false (default false)

      For Postgres:
        WORKFLOWS_POSTGRES_VACUUM=true|false (default false)
    """
    interval = int(os.getenv("WORKFLOWS_DB_MAINTENANCE_INTERVAL_SEC", "1800"))
    logger.info(f"Starting Workflows DB maintenance worker (interval={interval}s)")

    while not stop_event.is_set():
        try:
            await run_housekeeping_cycle(stop_event, _maintain_database)
        except _WORKFLOWS_DB_MAINTENANCE_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__).warning("Workflows DB maintenance loop error")

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=interval)

    logger.info("Workflows DB maintenance worker stopped")
