from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ExportStatus, ImportStatus
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import JOB_DATABASE_ERRORS
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.testing import is_truthy


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return is_truthy(str(raw).strip().lower())


def _warn_legacy_flag(key: str) -> None:
    if _env_bool(key, False):
        logger.warning(
            "Chatbooks jobs deprecated compatibility flag {} is ignored; core Jobs is the only backend.",
            key,
        )


def _jobs_manager() -> JobManager:
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if not db_url:
        return JobManager()
    backend = "postgres" if db_url.startswith("postgres") else None
    return JobManager(backend=backend, db_url=db_url)


def _map_export_status(status: str | None) -> ExportStatus | None:
    status = str(status or "").lower()
    if status == "queued":
        return ExportStatus.PENDING
    if status == "processing":
        return ExportStatus.IN_PROGRESS
    if status == "completed":
        return ExportStatus.COMPLETED
    if status == "failed":
        return ExportStatus.FAILED
    if status == "cancelled":
        return ExportStatus.CANCELLED
    if status == "quarantined":
        return ExportStatus.FAILED
    return None


def _map_import_status(status: str | None) -> ImportStatus | None:
    status = str(status or "").lower()
    if status == "queued":
        return ImportStatus.PENDING
    if status == "processing":
        return ImportStatus.IN_PROGRESS
    if status == "completed":
        return ImportStatus.COMPLETED
    if status == "failed":
        return ImportStatus.FAILED
    if status == "cancelled":
        return ImportStatus.CANCELLED
    if status == "quarantined":
        return ImportStatus.FAILED
    return None


class ChatbooksJobsAdapter:
    def __init__(
        self,
        *,
        owner_user_id: str | None,
    ) -> None:
        self._owner_user_id = str(owner_user_id) if owner_user_id is not None else None
        _warn_legacy_flag("JOBS_ADAPTER_READ_LEGACY_CHATBOOKS")
        self._jm = _jobs_manager()

    def apply_export_status(self, job, job_row: dict[str, Any] | None = None) -> None:
        if getattr(job, "status", None) in {ExportStatus.CANCELLED, ExportStatus.EXPIRED}:
            return
        if job_row is None:
            job_row = self._get_job(job.job_id, job_type="export")
        if job_row is None:
            return
        mapped = _map_export_status(job_row.get("status"))
        if mapped and job.status not in {ExportStatus.COMPLETED, ExportStatus.FAILED, ExportStatus.CANCELLED}:
            job.status = mapped

    def apply_import_status(self, job, job_row: dict[str, Any] | None = None) -> None:
        if getattr(job, "status", None) == ImportStatus.CANCELLED:
            return
        if job_row is None:
            job_row = self._get_job(job.job_id, job_type="import")
        if job_row is None:
            return
        mapped = _map_import_status(job_row.get("status"))
        if mapped and job.status not in {ImportStatus.COMPLETED, ImportStatus.FAILED, ImportStatus.CANCELLED}:
            job.status = mapped

    def map_jobs(
        self,
        *,
        job_ids: Iterable[str],
        job_type: str,
        limit: int,
    ) -> dict[str, dict[str, Any]]:
        wanted = {str(job_id) for job_id in job_ids if job_id}
        # The input IDs already define the page. A second queue limit can hide matches.
        if not wanted or not self._owner_user_id:
            return {}
        try:
            jobs = self._jm.chatbook_jobs(owner=self._owner_user_id, job_type=job_type, business_ids=wanted)
        except JOB_DATABASE_ERRORS:
            logger.warning("Queue status unavailable for Chatbook {} jobs", job_type)
            return {}
        mapping: dict[str, dict[str, Any]] = {}
        for job in jobs:
            mapping.setdefault(job["chatbooks_job_id"], job)
        return mapping

    def _get_job(self, job_id: str, job_type: str) -> dict[str, Any] | None:
        return self.map_jobs(job_ids=[job_id], job_type=job_type, limit=1).get(job_id)


__all__ = ["ChatbooksJobsAdapter"]
