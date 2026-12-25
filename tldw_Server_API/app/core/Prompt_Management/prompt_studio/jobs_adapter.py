from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from datetime import datetime
from typing import Any, TypedDict
from uuid import NAMESPACE_URL, UUID, uuid5

from loguru import logger

from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config import (
    apply_prompt_studio_quota_defaults,
)

_PROMPT_STUDIO_DOMAIN = "prompt_studio"
_ENTITY_LOOKUP_PAGE_SIZE = 100


class _JobCursor(TypedDict, total=False):
    created_after: datetime | str | None
    after_id: int | None
    created_before: datetime | str | None
    before_id: int | None


class _JobOptions(TypedDict, total=False):
    idempotency_key: str
    job_uuid: UUID


def _jobs_backend() -> str:
    backend = (os.getenv("PROMPT_STUDIO_JOBS_BACKEND") or os.getenv("TLDW_JOBS_BACKEND") or "").strip().lower()
    if backend and backend != "core":
        logger.warning("Prompt Studio jobs backend override ignored; only core Jobs is supported now.")
    return "core"


def _jobs_queue() -> str:
    queue = (os.getenv("PROMPT_STUDIO_JOBS_QUEUE") or "default").strip()
    return queue or "default"


def _jobs_manager() -> JobManager:
    apply_prompt_studio_quota_defaults()
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if not db_url:
        return JobManager()
    backend = "postgres" if db_url.startswith("postgres") else None
    return JobManager(backend=backend, db_url=db_url)


def _map_status(raw_status: str | None) -> str:
    status = str(raw_status or "").lower()
    if status == "quarantined":
        return "failed"
    if status in {"queued", "processing", "completed", "failed", "cancelled"}:
        return status
    return "queued"


def _normalize_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _require_user_id(user_id: str | None) -> str:
    """Return one explicit tenant owner or fail before querying core Jobs."""

    owner_id = str(user_id).strip() if user_id is not None else ""
    if not owner_id:
        raise ValueError("Prompt Studio job owner is required")
    return owner_id


def _format_datetime(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _cursor_timestamp(value: Any) -> datetime | str:
    """Return a Jobs cursor timestamp or fail instead of truncating the lookup."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            return value
        except ValueError as exc:
            raise RuntimeError("Prompt Studio job lookup returned an invalid cursor") from exc
    raise RuntimeError("Prompt Studio job lookup returned an invalid cursor")


def _entity_id_from_payload(payload: dict[str, Any]) -> int | None:
    for key in ("optimization_id", "evaluation_id", "generation_id", "entity_id"):
        value = payload.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


class PromptStudioJobsAdapter:
    """Bridge Prompt Studio job views to the core Jobs table when enabled."""

    def __init__(
        self,
        *,
        backend: str | None = None,
    ) -> None:
        if backend and backend != "core":
            logger.warning("Prompt Studio jobs adapter forced to core backend; legacy backend removed.")
        self._backend = "core"
        self._jm = _jobs_manager()

    @property
    def backend(self) -> str:
        return self._backend

    def get_job(
        self,
        job_id: str,
        *,
        db,
        user_id: str | None,
        job_type: str | None = None,
    ) -> dict[str, Any] | None:
        owner_id = _require_user_id(user_id)
        if self._backend == "core":
            job = self._lookup_core_job(
                job_id,
                user_id=owner_id,
                job_type=job_type,
            )
            if job is not None:
                return self._format_job(job)
        return None

    def list_jobs(
        self,
        *,
        db,
        user_id: str | None,
        job_type: str | None = None,
        limit: int = 100,
        project_id: int | None = None,
    ) -> list[dict[str, Any]]:
        owner_id = _require_user_id(user_id)
        if project_id is not None:
            return self._list_matching_jobs(
                owner_id=owner_id, job_type=job_type, project_id=project_id, limit=limit, ascending=False
            )
        if self._backend == "core":
            jobs = self._jm.list_jobs(
                domain=_PROMPT_STUDIO_DOMAIN,
                queue=None,
                status=None,
                owner_user_id=owner_id,
                job_type=job_type,
                limit=max(1, int(limit)),
            )
            return [
                self._format_job(job)
                for job in jobs
                if self._matches(
                    job,
                    user_id=owner_id,
                    job_type=job_type,
                )
            ]
        return []

    def get_latest_job_for_entity(
        self,
        *,
        db,
        user_id: str | None,
        job_type: str,
        entity_id: int,
    ) -> dict[str, Any] | None:
        jobs = self.list_jobs_for_entity(
            db=db,
            user_id=user_id,
            job_type=job_type,
            entity_id=entity_id,
            limit=1,
            ascending=False,
        )
        return jobs[0] if jobs else None

    def list_jobs_for_entity(
        self,
        *,
        db,
        user_id: str | None,
        job_type: str,
        entity_id: int,
        limit: int = 50,
        ascending: bool = True,
    ) -> list[dict[str, Any]]:
        return self._list_matching_jobs(
            owner_id=_require_user_id(user_id), job_type=job_type, entity_id=entity_id, limit=limit, ascending=ascending
        )

    def _list_matching_jobs(
        self,
        *,
        owner_id: str,
        job_type: str | None,
        limit: int,
        ascending: bool,
        project_id: int | None = None,
        entity_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Apply project or entity filters across stable owner pages before limiting."""
        if self._backend == "core":
            requested_limit = max(0, int(limit))
            if requested_limit == 0:
                return []

            matched: list[dict[str, Any]] = []
            cursor_time: datetime | str | None = None
            cursor_id: int | None = None
            while len(matched) < requested_limit:
                cursor: _JobCursor = (
                    {"created_after": cursor_time, "after_id": cursor_id}
                    if ascending
                    else {"created_before": cursor_time, "before_id": cursor_id}
                )
                raw_jobs = self._jm.list_jobs(
                    domain=_PROMPT_STUDIO_DOMAIN,
                    queue=None,
                    status=None,
                    owner_user_id=owner_id,
                    job_type=job_type,
                    **cursor,
                    limit=_ENTITY_LOOKUP_PAGE_SIZE,
                    sort_by="created_at",
                    sort_order="asc" if ascending else "desc",
                )
                for job in raw_jobs:
                    if not self._matches(
                        job,
                        user_id=owner_id,
                        job_type=job_type,
                    ):
                        continue
                    payload = _normalize_payload(job.get("payload"))
                    if project_id is not None:
                        # Older jobs may only carry a project in the payload.
                        stored_project = job.get("project_id")
                        if stored_project is None:
                            stored_project = payload.get("project_id")
                        if str(stored_project) != str(project_id):
                            continue
                        if payload.get("project_id") is not None and str(payload["project_id"]) != str(project_id):
                            continue
                    if entity_id is not None and _entity_id_from_payload(payload) != int(entity_id):
                        continue
                    matched.append(job)
                    if len(matched) == requested_limit:
                        break

                if len(matched) == requested_limit or len(raw_jobs) < _ENTITY_LOOKUP_PAGE_SIZE:
                    break

                cursor_job = raw_jobs[-1]
                try:
                    next_id = int(cursor_job["id"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError("Prompt Studio job lookup returned an invalid cursor") from exc
                next_time = _cursor_timestamp(cursor_job.get("created_at"))
                if (next_time, next_id) == (cursor_time, cursor_id):
                    raise RuntimeError("Prompt Studio job lookup did not advance")
                cursor_time, cursor_id = next_time, next_id

            return [self._format_job(job) for job in matched]
        return []

    def create_job(
        self,
        *,
        user_id: str | None,
        job_type: str,
        entity_id: int | None,
        payload: dict[str, Any] | None,
        project_id: int | None = None,
        priority: int = 5,
        max_retries: int = 3,
        request_id: str | None = None,
        trace_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        owner_id = _require_user_id(user_id)
        payload_dict: dict[str, Any] = dict(payload or {})
        normalized_job_type = str(job_type).strip().lower()
        if normalized_job_type == "optimization":
            optimization_uuid = payload_dict.get("optimization_uuid")
            if not isinstance(optimization_uuid, str) or not optimization_uuid.strip():
                raise ValueError(
                    "Prompt Studio optimization_uuid is required for durable jobs"
                )
            payload_dict["optimization_uuid"] = optimization_uuid.strip()
        if entity_id is not None:
            try:
                payload_dict.setdefault("entity_id", int(entity_id))
            except (TypeError, ValueError):
                payload_dict.setdefault("entity_id", entity_id)
        options: _JobOptions = {}
        queue = _jobs_queue()

        def submit() -> dict[str, Any]:
            return self._jm.create_job(
                domain=_PROMPT_STUDIO_DOMAIN, queue=queue, job_type=str(job_type), payload=payload_dict,
                owner_user_id=owner_id, project_id=project_id, priority=priority, max_retries=max_retries,
                request_id=request_id, trace_id=trace_id, **options,
            )

        if idempotency_key is not None:
            options["idempotency_key"] = idempotency_key
        if (
            normalized_job_type != "optimization"
            or not idempotency_key
            or not idempotency_key.startswith(("studio-bootstrap:", "studio-optimization:"))
        ):
            return submit()

        if idempotency_key.partition(":")[2] != payload_dict["optimization_uuid"]:
            raise ValueError("Optimization dispatch identity conflict")

        def validate(row: dict[str, Any]) -> dict[str, Any]:
            stored = _normalize_payload(row.get("payload"))
            if (
                not self._matches(row, user_id=owner_id, job_type=normalized_job_type)
                or row.get("idempotency_key") != idempotency_key
                or str(row.get("project_id")) != str(project_id)
                or stored.get("optimization_id") != entity_id
                or stored.get("optimization_uuid") != payload_dict["optimization_uuid"]
            ):
                raise ValueError("Optimization dispatch identity conflict")
            return row

        def recover() -> dict[str, Any] | None:
            # Search across queues and archives before running mutable admission policy.
            return self._jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=idempotency_key, domain=_PROMPT_STUDIO_DOMAIN, queue=None,
                job_type=normalized_job_type, owner_user_id=owner_id,
            )

        existing = recover()
        if existing is not None:
            return validate(existing)
        # The normal Jobs key is queue-scoped. A stable UUID also fences simultaneous dispatchers
        # configured for different queues, even when both find an empty receipt.
        options["job_uuid"] = uuid5(NAMESPACE_URL, json.dumps([_PROMPT_STUDIO_DOMAIN, owner_id, idempotency_key]))
        try:
            job = submit()
        except ((RuntimeError, ValueError, sqlite3.Error) + _PG_ERRORS):
            existing = recover()
            if existing is None:
                raise
            job = existing
        return validate(job)

    def cancel_job(
        self,
        job_id: str,
        *,
        user_id: str | None,
        reason: str | None = None,
        job_type: str | None = None,
    ) -> bool:
        owner_id = _require_user_id(user_id)
        job = self._lookup_core_job(
            job_id,
            user_id=owner_id,
            job_type=job_type,
        )
        if not job:
            return False
        job_uuid = str(job.get("uuid") or "").strip()
        resolved_job_type = str(job.get("job_type") or "").strip()
        if not job_uuid or not resolved_job_type:
            return False
        return bool(
            self._jm.cancel_job(
                int(job["id"]),
                reason=reason,
                expected_uuid=job_uuid,
                expected_domain=_PROMPT_STUDIO_DOMAIN,
                expected_job_type=resolved_job_type,
            )
        )

    def _lookup_core_job(
        self,
        job_id: str,
        *,
        user_id: str | None,
        job_type: str | None,
    ) -> dict[str, Any] | None:
        owner_id = _require_user_id(user_id)
        if not job_id:
            return None
        job = self._jm.get_job_by_uuid(str(job_id))
        if job is None and str(job_id).isdigit():
            job = self._jm.get_job(int(job_id))
        if job and self._matches(job, user_id=owner_id, job_type=job_type):
            return job
        return None

    def _matches(self, job: dict[str, Any], *, user_id: str | None, job_type: str | None) -> bool:
        owner_id = _require_user_id(user_id)
        if not job:
            return False
        if str(job.get("domain")) != _PROMPT_STUDIO_DOMAIN:
            return False
        if job_type and str(job.get("job_type")) != str(job_type):
            return False
        owner = job.get("owner_user_id")
        return owner is not None and str(owner) == owner_id

    def _format_job(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = _normalize_payload(job.get("payload"))
        result = _normalize_payload(job.get("result"))
        progress = job.get("progress_percent")
        formatted: dict[str, Any] = {
            "id": str(job.get("uuid") or job.get("id")),
            "uuid": job.get("uuid"),
            "job_type": job.get("job_type"),
            "status": _map_status(job.get("status")),
            "entity_id": _entity_id_from_payload(payload),
            "project_id": payload.get("project_id") or job.get("project_id"),
            "priority": job.get("priority"),
            "payload": json.dumps(payload),
            "result": json.dumps(result),
            "error_message": job.get("error_message") or job.get("last_error"),
            "created_at": _format_datetime(job.get("created_at")),
            "updated_at": _format_datetime(job.get("updated_at")),
            "started_at": _format_datetime(job.get("started_at") or job.get("acquired_at")),
            "completed_at": _format_datetime(job.get("completed_at")),
        }
        if progress is not None:
            with contextlib.suppress(TypeError, ValueError):
                formatted["progress"] = float(progress) / 100.0
        return formatted

__all__ = ["PromptStudioJobsAdapter"]
