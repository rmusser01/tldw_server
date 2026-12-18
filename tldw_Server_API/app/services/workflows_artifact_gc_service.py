from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from sqlite3 import Error as SQLiteError

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.services import workflows_db_maintenance as maintenance

_PAGE_SIZE = 100

_GC_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    BackendDatabaseError,
    *_PG_ERRORS,
    AttributeError,
    OSError,
    RuntimeError,
    SQLiteError,
    TypeError,
    ValueError,
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _record_artifact_gc_event(
    db: WorkflowsDatabase,
    *,
    tenant_id: str,
    run_id: str,
    artifact_id: str,
    uri: str,
    artifact_type: str | None,
    file_deleted: bool,
    retention_days: int,
) -> None:
    payload: dict[str, object] = {
        "artifact_id": artifact_id,
        "uri": uri,
        "status": "deleted",
        "file_deleted": bool(file_deleted),
        "row_deleted": True,
        "retention_days": int(retention_days),
        "source": "artifact_gc",
    }
    if artifact_type:
        payload["artifact_type"] = artifact_type
    try:
        db.append_event(tenant_id, run_id, "artifact_gc", payload)
    except _GC_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).warning("Artifact GC: failed to append workflow evidence")


def _collect_expired(
    db: WorkflowsDatabase,
    stopping: Callable[[], bool],
    *,
    retention_days: int,
) -> None:
    """Keep one cutoff per sweep and revisit failed removals on the next sweep."""
    cutoff_iso = WorkflowsDatabase.artifact_retention_cutoff(retention_days, _now_utc())
    after_id = None
    deleted = 0
    while not stopping():
        rows = db.list_artifacts_older_than(cutoff_iso, after_id=after_id, limit=_PAGE_SIZE)
        for r in rows:
            if stopping():
                return
            try:
                artifact_id = str(r.get("artifact_id") or "")
                run_id = str(r.get("run_id") or "")
                artifact_type = r.get("type")
                uri = str(r.get("uri") or "")
                unlink = Path(uri[7:]).unlink if uri.startswith("file://") else None
                try:
                    removed, file_deleted = db.clean_expired_artifact(artifact_id, cutoff_iso, uri, unlink)
                except OSError as exc:
                    logger.bind(error_type=type(exc).__name__).warning("Artifact GC: failed to delete artifact file")
                    continue
                if not removed:
                    continue
                _record_artifact_gc_event(
                    db,
                    tenant_id=str(r.get("tenant_id") or "default"),
                    run_id=run_id,
                    artifact_id=artifact_id,
                    uri=uri,
                    artifact_type=str(artifact_type) if artifact_type is not None else None,
                    file_deleted=file_deleted,
                    retention_days=retention_days,
                )
                deleted += 1
            except _GC_NONCRITICAL_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).warning("Artifact GC: error deleting artifact")
        if len(rows) < _PAGE_SIZE:
            break
        after_id = rows[-1]["artifact_id"]
    if deleted:
        logger.info(f"Artifact GC: deleted {deleted} artifacts older than {retention_days} days")


async def run_workflows_artifact_gc_worker(stop_event: asyncio.Event) -> None:
    """Background loop to enforce artifact retention by deleting old files and DB rows.

    Env:
      WORKFLOWS_ARTIFACT_GC_ENABLED=true|false (caller controls start)
      WORKFLOWS_ARTIFACT_RETENTION_DAYS=30
      WORKFLOWS_ARTIFACT_GC_INTERVAL_SEC=3600
    Policy:
      - For local artifacts, keep the ledger until unlink succeeds or confirms absence.
      - Runs are not checked; age is by artifact.created_at timestamp.
    """
    interval = int(os.getenv("WORKFLOWS_ARTIFACT_GC_INTERVAL_SEC", "3600"))
    retention_days = int(os.getenv("WORKFLOWS_ARTIFACT_RETENTION_DAYS", "30"))
    logger.info(f"Starting Workflows artifact GC worker (interval={interval}s, retention_days={retention_days})")

    while not stop_event.is_set():
        try:
            await maintenance.run_housekeeping_cycle(
                stop_event,
                partial(_collect_expired, retention_days=retention_days),
            )
        except _GC_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__).warning("Artifact GC loop error")

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=interval)

    logger.info("Workflows artifact GC worker stopped")
