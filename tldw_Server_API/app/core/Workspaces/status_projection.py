"""Read-computed status projection for Research Workspace sources."""

from __future__ import annotations

import json
import os
from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db import api as media_db_api
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Workspaces.context import build_workspace_core_context
from tldw_Server_API.app.core.Workspaces.job_status import WorkspaceIngestSnapshot

_ACTIVE_JOB_STATUSES = frozenset({"queued", "processing", "running", "retrying"})
_FAILED_JOB_STATUSES = frozenset({"failed", "cancelled", "quarantined"})

_WORKSPACE_SOURCE_JOB_TYPE = "workspace_source_ingest"
_ERROR_CODE_ALLOWED_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
)


def build_source_status_projection(
    *,
    workspace_id: str,
    sources: list[dict[str, Any]],
    media_db: Any | None = None,
    jobs: WorkspaceIngestSnapshot | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the source status response payload for a workspace.

    The projection is intentionally computed on read for this first contract:
    workspace membership is stored in ChaChaNotes, text/indexing readiness lives
    in the Media DB, and in-flight ingestion progress belongs to Jobs.
    """
    snapshot = jobs if isinstance(jobs, WorkspaceIngestSnapshot) else WorkspaceIngestSnapshot(
        jobs or [], complete=jobs is not None,
    )
    job_index = _build_job_index(workspace_id, sources, snapshot.jobs)
    statuses = []
    active_jobs = {}
    for source in sources:
        status = _build_source_status(source, media_db=media_db, job_index=job_index)
        if not snapshot.complete:
            status["vector_index"].update(activity="unknown", reason="jobs_unavailable")
        job = status["job"]
        if job and _is_active_job(job):
            active_jobs[job["uuid"] or job["id"]] = job
        statuses.append(status)
    summary = _summarize_sources(statuses)
    if not _indexing_enabled():
        del summary["vector_search"]
        for status in statuses:
            del status["vector_index"]
    return {
        "workspace_id": workspace_id,
        "sources": statuses,
        "summary": summary,
        "active_jobs": list(active_jobs.values()),
    }


def derive_workspace_source_media_status(
    media: dict[str, Any],
    *,
    media_db: Any | None = None,
    media_id: int | None = None,
) -> dict[str, Any]:
    """Derive source lifecycle state from an already-ingested media row."""
    resolved_media_id = media_id if media_id is not None else _coerce_int(media.get("id"))
    source = {
        "id": str(media.get("uuid") or resolved_media_id or ""),
        "workspace_id": "",
        "media_id": resolved_media_id,
        "title": str(media.get("title") or ""),
        "source_type": str(media.get("type") or media.get("media_type") or ""),
        "url": media.get("url"),
        "selected": True,
        "added_at": "",
    }
    return _status_from_media(source, media)


def build_workspace_capability_projection(
    *,
    workspace: dict[str, Any],
    status_projection: dict[str, Any],
    service_capabilities: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build conservative capability gates for Research Workspace clients."""
    summary = dict(status_projection.get("summary") or {})
    has_retrieval_capable_sources = _has_retrieval_capable_selected_sources(
        status_projection
    )
    workspace_services = {
        "migration": {
            "state": "available",
            "reason_code": None,
            "management_surface": "research_workspace_import",
        },
        "sharing": {
            "state": "private",
            "reason_code": None,
            "management_surface": "shared_workspaces",
        },
        "mcp": {
            "state": "not_configured",
            "reason_code": "no_workspace_mcp_binding",
            "management_surface": "mcp_hub",
        },
        "acp": {
            "state": "not_configured",
            "reason_code": "no_workspace_acp_binding",
            "management_surface": "acp_workspace",
        },
        "sandbox": {
            "state": "not_configured",
            "reason_code": "no_workspace_sandbox_binding",
            "management_surface": "sandbox_settings",
        },
        "provider": {
            "state": "unknown",
            "reason_code": "provider_not_evaluated",
            "management_surface": "model_settings",
        },
    }
    service_actions: dict[str, dict[str, Any]] = {}
    if isinstance(service_capabilities, dict):
        dynamic_services = service_capabilities.get("workspace_services")
        if isinstance(dynamic_services, dict):
            workspace_services.update(
                {
                    key: value
                    for key, value in dynamic_services.items()
                    if isinstance(value, dict)
                }
            )
        dynamic_actions = service_capabilities.get("allowed_actions")
        if isinstance(dynamic_actions, dict):
            service_actions = {
                key: value
                for key, value in dynamic_actions.items()
                if isinstance(value, dict)
            }
    ask_action = _grounded_question_action(
        has_queryable_sources=has_retrieval_capable_sources,
        provider_service=workspace_services.get("provider") or {},
    )
    allowed_actions = {
        "add_sources": _allowed(True),
        "inspect_sources": _allowed(
            int(summary.get("total") or 0) > 0,
            "no_sources",
        ),
        "ask_grounded_questions": ask_action,
        "export_workspace": _allowed(True),
        "manage_tools": _allowed(True),
        "run_mcp_tools": _allowed(False, "mcp_not_configured"),
        "use_acp_agents": _allowed(False, "acp_not_configured"),
        "use_sandbox": _allowed(False, "sandbox_not_configured"),
    }
    allowed_actions.update(service_actions)
    allowed_actions["ask_grounded_questions"] = ask_action
    core_context = build_workspace_core_context(
        workspace=workspace,
        primary_root=workspace.get("primary_root") or workspace.get("project_root"),
        source_summary=summary,
        service_capabilities={
            "workspace_services": workspace_services,
            "allowed_actions": allowed_actions,
        },
        partial_errors=(
            service_capabilities.get("partial_errors")
            if isinstance(service_capabilities, dict)
            else []
        ),
    )

    return {
        "workspace_id": core_context["workspace_id"],
        "workspace_profile": core_context["workspace_profile"],
        "workspace_kind": core_context["workspace_kind"],
        "access_level": core_context["access_level"],
        "resolution": core_context["resolution"],
        "project_root": core_context["project_root"],
        "source_summary": core_context["source_summary"],
        "workspace_services": core_context["workspace_services"],
        "allowed_actions": core_context["allowed_actions"],
    }


def _has_retrieval_capable_selected_sources(status_projection: dict[str, Any]) -> bool:
    """Return whether selected sources can support a grounded retrieval path."""
    statuses = status_projection.get("sources")
    if isinstance(statuses, list):
        return any(
            isinstance(status, dict)
            and bool(status.get("selected"))
            and (
                str(status.get("state") or "").strip().lower() == "queryable"
                or _supports_text_search(status)
            )
            for status in statuses
        )

    summary = dict(status_projection.get("summary") or {})
    # Summary-only payloads cannot express the text_extracted/FTS/tool gates.
    # Treat partial queryability as a conservative fallback only when per-source
    # records are unavailable.
    return (
        int(summary.get("queryable") or 0) > 0
        or int(summary.get("partially_queryable") or 0) > 0
    )


def _build_source_status(
    source: dict[str, Any],
    *,
    media_db: Any | None,
    job_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    matched_job = job_index.get(str(source["id"]))
    media_id = _coerce_int(source.get("media_id"))
    media = _get_media(media_db, media_id) if media_id is not None and media_id > 0 else None
    media_status = (
        _status_from_media(source, media)
        if media is not None and media_id is not None
        else None
    )
    if matched_job and _is_active_job(matched_job) and media_status and media_status["state"] == "queryable":
        return {**media_status, "job": _job_payload(matched_job), "stale": True}
    if matched_job and (_is_active_job(matched_job) or _is_failed_job(matched_job)):
        # Without workspace indexing a failed import keeps its failed state and its retry.
        text_first = _is_active_job(matched_job) or _indexing_enabled()
        if text_first and media_status and _supports_text_search(media_status):
            # Ingest and inspection can run (or fail) after text becomes usable.
            media_status["job"] = _job_payload(matched_job)
            if _is_active_job(matched_job):
                media_status["progress_percent"] = _coerce_float(matched_job.get("progress_percent"))
                media_status["progress_message"] = matched_job.get("progress_message") or "Ingestion in progress."
            return media_status
        if _is_active_job(matched_job):
            return _status_from_active_job(source, matched_job)
        return _status_from_failed_job(source, matched_job)

    if media_id is None or media_id <= 0:
        return _base_status(
            source,
            state="missing_media",
            reason="media_id_missing",
            progress_percent=0.0,
            progress_message="Workspace source does not have a media item yet.",
        )

    if media is None:
        return _base_status(
            source,
            state="missing_media",
            reason="media_not_found",
            progress_percent=0.0,
            progress_message="Media item is missing or unavailable.",
        )

    return media_status or _status_from_media(source, media)


def _indexing_enabled() -> bool:
    """Without workspace indexing, ordinary embeddings decide readiness as they always have."""
    return is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED"))


def _status_from_media(source: dict[str, Any], media: dict[str, Any]) -> dict[str, Any]:
    indexing = _indexing_enabled()
    source = {**source, "catalog_item_version": media.get("version")}
    text_ready = _media_has_text(media)
    chunking_status = str(media.get("chunking_status") or "").strip().lower()
    vector_processing = media.get("vector_processing")
    vector_failed = _is_vector_failed(vector_processing) or (not indexing and _is_failure_status(chunking_status))

    readiness = {
        "metadata_ready": True,
        "text_extracted": text_ready,
        "fts_ready": text_ready,
        # A Media flag alone cannot verify a published, compatible workspace generation.
        "vector_ready": not indexing and _is_vector_ready(vector_processing),
        "citation_ready": text_ready,
        "summary_ready": bool(media.get("summary") or media.get("analysis") or media.get("analysis_content")),
        "tool_accessible": True,
    }

    if not text_ready:
        return _base_status(
            source,
            state="extracting",
            reason="extraction_pending",
            readiness=readiness,
            progress_message="Text extraction has not completed.",
        )

    if readiness["vector_ready"] and not vector_failed:
        return _base_status(
            source,
            state="queryable",
            reason="source_queryable",
            readiness=readiness,
            progress_percent=100.0,
            progress_message="Ready for grounded questions.",
        )

    reason = "text_ready"
    message = "Text search is available."
    if vector_failed:
        reason = "vector_index_failed"
        message = "Text search is available, but vector indexing failed."
    elif _is_failure_status(chunking_status):
        reason = "chunking_failed"
        message = "Text search is available, but chunking failed."
    elif chunking_status and chunking_status not in {"completed", "complete", "done"}:
        reason = "chunking_pending"
        message = "Text search is available; chunking has not completed."

    status = _base_status(
        source,
        state="partially_queryable",
        reason=reason,
        readiness=readiness,
        progress_message=message,
    )
    if vector_failed:
        status["vector_index"].update(availability="unknown", activity="failed", reason=reason)
        if not indexing:
            status.update(next_action="retry_vector_indexing", retry_eligible=True)
    elif _is_vector_ready(vector_processing):
        status["vector_index"].update(availability="unknown", reason="publication_unverified")
    return status


def _status_from_active_job(source: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    state = _state_from_job(job)
    return _base_status(
        source,
        state=state,
        reason=f"job_{state}",
        progress_percent=_coerce_float(job.get("progress_percent")),
        progress_message=job.get("progress_message") or "Ingestion job is running.",
        job=_job_payload(job),
    )


def _status_from_failed_job(source: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    return _base_status(
        source,
        state="failed",
        reason=_failed_job_reason(job),
        progress_percent=_coerce_float(job.get("progress_percent")),
        progress_message=job.get("error_message") or _job_result_error(job) or "Ingestion job failed.",
        job=_job_payload(job),
    )


def _base_status(
    source: dict[str, Any],
    *,
    state: str,
    reason: str,
    readiness: dict[str, bool] | None = None,
    progress_percent: float | None = None,
    progress_message: str | None = None,
    job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_readiness = readiness or _empty_readiness()
    return {
        "id": source["id"],
        "workspace_id": source["workspace_id"],
        "media_id": source.get("media_id"),
        "catalog_item_version": source.get("catalog_item_version"),
        "title": source.get("title") or "",
        "source_type": source.get("source_type") or "",
        "url": source.get("url"),
        "selected": bool(source.get("selected", True)),
        "review_state": source.get("review_state") or "unset",
        "review_state_updated_at": source.get("review_state_updated_at"),
        "reviewed_at": source.get("reviewed_at"),
        "reviewed_by_user_id": source.get("reviewed_by_user_id"),
        "state": state,
        "status_reason": reason,
        "readiness": resolved_readiness,
        "vector_index": {
            "availability": "unsupported" if state == "missing_media" else "not_configured",
            "activity": "idle",
            "reason": reason if state == "missing_media" else "workspace_indexing_disabled",
            "verified_at": None,
        },
        "progress_percent": progress_percent,
        "progress_message": progress_message,
        "job": job,
        "next_action": _next_action_for_status(
            state=state,
            reason=reason,
            readiness=resolved_readiness,
        ),
        "retry_eligible": _retry_eligible_for_status(state=state, reason=reason),
        "stale": False,
        "updated_at": str(source.get("added_at", "")),
    }


def _empty_readiness() -> dict[str, bool]:
    return {
        "metadata_ready": False,
        "text_extracted": False,
        "fts_ready": False,
        "vector_ready": False,
        "citation_ready": False,
        "summary_ready": False,
        "tool_accessible": False,
    }


def _supports_text_search(status: dict[str, Any]) -> bool:
    """Return whether a partial source still has enough text readiness for FTS."""
    readiness = status.get("readiness") or {}
    return (
        str(status.get("state") or "").strip().lower() == "partially_queryable"
        and bool(readiness.get("text_extracted"))
        and bool(readiness.get("fts_ready"))
        and bool(readiness.get("tool_accessible"))
    )


def _next_action_for_status(
    *,
    state: str,
    reason: str,
    readiness: dict[str, bool],
) -> str:
    """Map source state and readiness into the next user-facing recovery action."""
    if state == "queryable":
        return "ask_grounded_questions"
    if state == "partially_queryable":
        if _supports_text_search({"state": state, "readiness": readiness}):
            return "ask_grounded_questions"
        return "refresh_source_status"
    if state == "queued":
        return "wait_for_ingestion_start"
    if state == "ingesting":
        return "wait_for_ingestion"
    if state == "extracting":
        return "refresh_source_status" if reason == "extraction_pending" else "wait_for_text_extraction"
    if state == "chunking":
        return "wait_for_chunking"
    if state == "indexing":
        return "wait_for_indexing"
    if state == "retrying":
        return "wait_for_retry"
    if state == "failed":
        return "retry_ingestion_or_readd_source"
    if state == "missing_media":
        return "restore_or_readd_media"
    if state == "blocked_by_permissions":
        return "check_source_permissions"
    return "refresh_source_status"


def _retry_eligible_for_status(*, state: str, reason: str) -> bool:
    """Return whether the UI should expose retry for a projected source status."""
    return state in {"failed", "missing_media", "blocked_by_permissions"}


def _summarize_sources(statuses: list[dict[str, Any]], *, compatible: bool = True) -> dict[str, Any]:
    summary = {
        "total": len(statuses),
        "selected": 0,
        "queryable": 0,
        "partially_queryable": 0,
        "processing": 0,
        "failed": 0,
        "missing": 0,
    }
    for status in statuses:
        state = str(status.get("state") or "")
        job = status.get("job")
        if status.get("selected"):
            summary["selected"] += 1
        if state == "queryable":
            summary["queryable"] += 1
        if state == "partially_queryable":
            summary["partially_queryable"] += 1
        if job and _is_active_job(job) and not status.get("stale"):
            summary["processing"] += 1
        if state in {"failed", "blocked_by_permissions"}:
            summary["failed"] += 1
        if state == "missing_media":
            summary["missing"] += 1
    selected = [row["vector_index"]["availability"] for row in statuses if row["selected"]]
    availability = "unknown"
    if "unsupported" in selected:
        availability = "unsupported"
    elif selected and all(state == "not_configured" for state in selected):
        availability = "not_configured"
    elif selected and not {"unknown", "not_configured"}.intersection(selected):
        availability = next(
            (state for state in ("repair_required", "needs_indexing") if state in selected),
            "ready" if compatible else "unknown",
        )
    return {
        **summary,
        "vector_search": {
            "availability": availability, "selected": summary["selected"], "verified": selected.count("ready"),
        },
    }


def _get_media(media_db: Any | None, media_id: int) -> dict[str, Any] | None:
    if media_db is None:
        return None
    try:
        return media_db_api.get_media_status_by_id(media_db, media_id)
    except (AttributeError, DatabaseError, RuntimeError, TypeError, ValueError):
        return None


def _media_has_text(media: dict[str, Any]) -> bool:
    if "has_content" in media:
        return _coerce_bool(media.get("has_content"))
    if "content_length" in media:
        return (_coerce_int(media.get("content_length")) or 0) > 0
    return bool(str(media.get("content") or "").strip())


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return int(value) != 0
    normalized = str(value or "").strip().lower()
    return normalized in {"1", "true", "yes", "y", "ready", "completed", "complete", "done"}


def _is_vector_ready(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return int(value) == 1
    normalized = str(value or "").strip().lower()
    return normalized in {"1", "true", "ready", "completed", "complete", "done"}


def _is_vector_failed(value: Any) -> bool:
    if isinstance(value, int | float):
        return int(value) < 0
    normalized = str(value or "").strip().lower()
    return any(token in normalized for token in ("error", "failed", "failure"))


def _is_failure_status(value: str) -> bool:
    return any(token in value for token in ("error", "failed", "failure"))


def _allowed(allowed: bool, reason_code: str | None = None) -> dict[str, Any]:
    return {
        "allowed": allowed,
        "reason_code": None if allowed else reason_code,
    }


def _grounded_question_action(
    *,
    has_queryable_sources: bool,
    provider_service: dict[str, Any],
) -> dict[str, Any]:
    if not has_queryable_sources:
        return _allowed(False, "no_queryable_sources")
    provider_state = str(provider_service.get("state") or "").strip().lower()
    if provider_state in {"not_configured", "unknown", "blocked"}:
        return _allowed(
            False,
            str(provider_service.get("reason_code") or "provider_not_available"),
        )
    return _allowed(True)


def _build_job_index(
    workspace_id: str,
    sources: list[dict[str, Any]],
    jobs: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Resolve each ingest to one source without matching titles or overriding stronger IDs."""
    by_id = {str(row["id"]): row for row in sources}
    by_media: dict[int, list[str]] = {}
    by_url: dict[str, list[str]] = {}
    for source_id, row in by_id.items():
        media_id = _coerce_int(row.get("media_id"))
        if media_id and media_id > 0:
            by_media.setdefault(media_id, []).append(source_id)
            # A later ingest can reuse this URL without targeting the same Media.
            continue
        url = str(row.get("url") or "").strip()
        if url:
            by_url.setdefault(url, []).append(source_id)

    index: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if not _is_workspace_source_job(job) and job.get("job_type") != "media_ingest_item":
            continue
        records = (_normalize_mapping(job.get("payload")), _normalize_mapping(job.get("result")))
        scopes = {str(record["workspace_id"]) for record in records if record.get("workspace_id")}
        if (scopes or _is_workspace_source_job(job)) and scopes != {workspace_id}:
            continue
        ids = {
            str(record[field]) for record in records
            for field in ("workspace_source_id", "source_id") if record.get(field)
        }
        media_ids = {
            _coerce_int(record["media_id"]) for record in records if record.get("media_id") is not None
        }
        if len(ids) > 1 or len(media_ids) > 1 or None in media_ids:
            continue
        if ids:
            source_id = next(iter(ids))
            if source_id not in by_id:
                continue
            if media_ids and _coerce_int(by_id[source_id].get("media_id")) not in media_ids:
                continue
        else:
            media_id = next(iter(media_ids), None)
            if media_id is not None:
                matches = by_media.get(media_id, [])
            elif not _is_workspace_source_job(job):
                # Pre-Media legacy ingest rows may carry only an input URL.
                matches = list({
                    sid for record in records for field in ("source", "url", "input_ref")
                    for sid in by_url.get(str(record.get(field) or "").strip(), [])
                })
            else:
                continue
            if len(matches) != 1:
                continue
            source_id = matches[0]
        existing = index.get(source_id)
        if existing is None or _job_sort_value(job) > _job_sort_value(existing):
            index[source_id] = job
    return index


def _normalize_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _is_active_job(job: dict[str, Any]) -> bool:
    return str(job.get("status") or "").strip().lower() in _ACTIVE_JOB_STATUSES


def _is_failed_job(job: dict[str, Any]) -> bool:
    return str(job.get("status") or "").strip().lower() in _FAILED_JOB_STATUSES


def _is_workspace_source_job(job: dict[str, Any] | None) -> bool:
    return str((job or {}).get("job_type") or "").strip().lower() == _WORKSPACE_SOURCE_JOB_TYPE


def _state_from_job(job: dict[str, Any]) -> str:
    status = str(job.get("status") or "").strip().lower()
    if status == "queued":
        return "queued"
    if status == "retrying":
        return "retrying"
    message = str(job.get("progress_message") or "").strip().lower()
    if "index" in message or "embedding" in message or "vector" in message:
        return "indexing"
    if "chunk" in message:
        return "chunking"
    if "extract" in message or "transcrib" in message:
        return "extracting"
    return "ingesting"


def _job_payload(job: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "id": job.get("id"),
        "uuid": job.get("uuid"),
        "status": job.get("status"),
        "job_type": job.get("job_type"),
        "progress_percent": _coerce_float(job.get("progress_percent")),
        "progress_message": job.get("progress_message"),
        "error_message": job.get("error_message") or _job_result_error(job),
    }
    error_code = _job_error_code(job)
    if error_code is not None:
        payload["error_code"] = error_code
    return payload


def _job_result_error(job: dict[str, Any]) -> str | None:
    result = _normalize_mapping(job.get("result"))
    raw = result.get("error") or result.get("message")
    return str(raw) if raw else None


def _failed_job_reason(job: dict[str, Any]) -> str:
    """Return the public source-status reason for a failed Jobs row.

    Workspace-source jobs can expose their sanitized persisted error code.
    Other job types stay collapsed to the generic `job_failed` reason.
    """
    if _is_workspace_source_job(job):
        return _job_error_code(job) or "job_failed"
    return "job_failed"


def _job_error_code(job: dict[str, Any]) -> str | None:
    """Return a safe, identifier-like Jobs error code for API projection.

    Only non-empty `[A-Za-z0-9_.-]` values are exposed, capped to 128
    characters, so free-form worker errors cannot become public reason codes.
    """
    raw = str(job.get("error_code") or "").strip()
    if not raw:
        return None
    if any(char not in _ERROR_CODE_ALLOWED_CHARS for char in raw):
        return None
    return raw[:128]


def _job_sort_value(job: dict[str, Any]) -> tuple[str, int]:
    created_at = str(job.get("created_at") or "")
    return created_at, _coerce_int(job.get("id")) or 0


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
