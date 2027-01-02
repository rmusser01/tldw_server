"""Bounded optional Jobs enrichment for workspace source status reads."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Workspaces.source_jobs import (
    WORKSPACE_SOURCE_JOB_DOMAIN,
    WORKSPACE_SOURCE_JOB_QUEUE,
    WORKSPACE_SOURCE_JOB_TYPE,
)


def _dedupe_jobs_by_identity(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for job in jobs:
        key = job.get("id") or job.get("uuid")
        if key is None:
            key = (
                job.get("domain"),
                job.get("queue"),
                job.get("job_type"),
                job.get("created_at"),
                str(job.get("payload") or ""),
            )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(job)
    return deduped


@dataclass(frozen=True)
class WorkspaceIngestSnapshot:
    """A bounded lookup can have positive matches even if another query failed."""

    jobs: list[dict[str, Any]]
    complete: bool


def _safe_list_jobs(job_manager: JobManager, **kwargs: Any) -> list[dict[str, Any]] | None:
    try:
        return job_manager.list_jobs(**kwargs)
    except Exception as exc:  # noqa: BLE001 - optional enrichment must fail open
        logger.warning("Workspace job list failed: {}", type(exc).__name__)
        return None


def list_recent_workspace_source_ingest_jobs(
    job_manager: JobManager | None,
    *,
    owner_user_id: int | str,
) -> list[dict[str, Any]]:
    """Return both current and legacy source-ingest Jobs, failing open."""
    return read_workspace_ingest_snapshot(job_manager, owner_user_id=owner_user_id).jobs


def read_workspace_ingest_snapshot(
    job_manager: JobManager | None,
    *,
    owner_user_id: int | str,
) -> WorkspaceIngestSnapshot:
    """Retain uncertainty when Jobs is unavailable or the bounded result is full."""
    if job_manager is None:
        return WorkspaceIngestSnapshot([], complete=False)
    workspace_source_jobs = _safe_list_jobs(
        job_manager,
        domain=WORKSPACE_SOURCE_JOB_DOMAIN,
        queue=WORKSPACE_SOURCE_JOB_QUEUE,
        owner_user_id=str(owner_user_id),
        job_type=WORKSPACE_SOURCE_JOB_TYPE,
        limit=500,
        sort_by="created_at",
        sort_order="desc",
    )
    legacy_media_jobs = _safe_list_jobs(
        job_manager,
        domain=WORKSPACE_SOURCE_JOB_DOMAIN,
        owner_user_id=str(owner_user_id),
        limit=500,
        sort_by="created_at",
        sort_order="desc",
    )
    rows = (workspace_source_jobs or []) + (legacy_media_jobs or [])
    return WorkspaceIngestSnapshot(
        jobs=_dedupe_jobs_by_identity([
            job for job in rows
            if str(job.get("owner_user_id", owner_user_id)) == str(owner_user_id)
            and str(job.get("job_type") or "").strip().lower() != "workspace_source_reindex"
        ]),
        complete=all(group is not None and len(group) < 500 for group in (workspace_source_jobs, legacy_media_jobs)),
    )
