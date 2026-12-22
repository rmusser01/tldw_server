from __future__ import annotations

import asyncio
import contextlib
import os
import re
import stat
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from sqlite3 import Error as SQLiteError
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows.adapters._common import artifacts_base_dir, sanitize_path_component
from tldw_Server_API.app.core.Workflows.adapters.media.ingest import workflow_ingest_root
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


def _owned_file(row: dict[str, Any], uri: str) -> Path | None:
    """Accept only the writer's raw file paths under this persisted step's directory."""
    step = row.get("gc_step")
    if not step or not uri.startswith("file://"):
        return None
    raw = uri[7:]
    path = Path(raw)
    if not raw or "\x00" in raw or ".." in path.parts:
        return None
    # The writer sanitizes step IDs before joining. Do not resolve the resulting
    # subdirectory here, since a substituted link must never become a trusted root.
    component = sanitize_path_component(step, "")
    if component and path.is_absolute():
        root = artifacts_base_dir() / component
        if path != root and path.is_relative_to(root):
            return path
    # Ingest records its subprocess directory independently of the artifact.
    if row.get("gc_step_type") == "media_ingest" and row.get("type") == "download" and row.get("gc_workdir"):
        directory = Path(row["gc_workdir"])
        if (
            directory.parent == workflow_ingest_root()
            and re.fullmatch(r"ingest_[0-9]+_[0-9]+", directory.name)
            and path.parent == directory
        ):
            return directory.parent.parent.resolve() / "workflows" / directory.name / path.name
    return None


def _unlink_regular_file(path: Path) -> bool:
    """Pin parent directories until unlink. A link or special file is only a reference."""
    if os.name != "posix":
        if path.resolve(strict=False) != path or not stat.S_ISREG(path.lstat().st_mode):
            return False
        path.unlink()
        return True
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with contextlib.ExitStack() as stack:
        parent = os.open(path.anchor, flags)
        stack.callback(os.close, parent)
        for part in path.parts[1:-1]:
            if not stat.S_ISDIR(os.stat(part, dir_fd=parent, follow_symlinks=False).st_mode):
                return False
            parent = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        if not stat.S_ISREG(os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode):
            return False
        os.unlink(path.name, dir_fd=parent)
        return True


def _retire_artifact(db: WorkflowsDatabase, row: dict[str, Any], cutoff: str) -> str | None:
    """Classify the actual removal under the row claim, without a second path lookup."""
    uri = str(row.get("uri") or "")
    path = _owned_file(row, uri)
    outcome = "unverified" if uri.startswith("file://") else "reference_only"

    def unlink() -> bool:
        nonlocal outcome
        if path is None:
            return False
        try:
            if _unlink_regular_file(path):
                outcome = "deleted"
                return True
        except FileNotFoundError:
            outcome = "missing"
        return False

    removed, _ = db.clean_expired_artifact(
        str(row["artifact_id"]), cutoff, uri, unlink if path is not None else None, observed=row,
    )
    return outcome if removed else None


def _record_artifact_gc_event(
    db: WorkflowsDatabase,
    *,
    tenant_id: str,
    run_id: str,
    artifact_id: str,
    file_outcome: str,
    artifact_type: str | None,
    file_deleted: bool,
    retention_days: int,
) -> None:
    payload: dict[str, object] = {
        "artifact_id": artifact_id,
        "file_outcome": file_outcome,
        "status": "deleted" if file_outcome in {"deleted", "missing"} else "reference_retired",
        "file_deleted": bool(file_deleted),
        "row_deleted": True,
        "retention_days": int(retention_days),
        "source": "artifact_gc",
    }
    if artifact_type and re.fullmatch(r"[A-Za-z0-9_-]+", artifact_type):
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
                try:
                    outcome = _retire_artifact(db, r, cutoff_iso)
                except OSError as exc:
                    logger.bind(error_type=type(exc).__name__).warning("Artifact GC: failed to delete artifact file")
                    continue
                if outcome is None:
                    continue
                _record_artifact_gc_event(
                    db,
                    tenant_id=str(r.get("tenant_id") or "default"),
                    run_id=run_id,
                    artifact_id=artifact_id,
                    file_outcome=outcome,
                    artifact_type=str(artifact_type) if artifact_type is not None else None,
                    file_deleted=outcome == "deleted",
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
      - Preserve retryable local failures. Retire unverified references without deleting files.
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
