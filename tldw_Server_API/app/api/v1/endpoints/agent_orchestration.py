"""Agent Orchestration API endpoints.

Provides project/task management, run dispatch, reviewer gate,
and workspace CRUD with discovery and health monitoring.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger
from pydantic import BaseModel, Field, field_validator

import tldw_Server_API.app.core.Agent_Orchestration.artifact_promotion as _artifact_promotion
import tldw_Server_API.app.core.Agent_Orchestration.db_factory as _db_factory
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import TokenScopeGuard, User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.Agent_Orchestration.artifact_promotion import (
    ACPArtifactPromotionResult,
)
from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
    CompletionSignalValidationError,
    ReviewDecisionValidationError,
    validate_review_decision_signal,
    validate_task_completion_signal,
)
from tldw_Server_API.app.core.Agent_Orchestration.models import ACPWorkspace, AgentTask, TaskStatus
from tldw_Server_API.app.core.Agent_Orchestration.orchestration_service import (
    CycleDependencyError,
)
from tldw_Server_API.app.core.DB_Management import Orchestration_DB as _orchestration_db_module
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import (
    CANONICAL_WORKSPACE_ID_METADATA_KEY,
    CANONICAL_WORKSPACE_LINK_STATUS_METADATA_KEY,
    CANONICAL_WORKSPACE_LINKED_STATUS,
    CANONICAL_WORKSPACE_SOURCE_METADATA_KEY,
    CanonicalWorkspaceBridgeConflictError,
    InvalidTransitionError,
    OrchestrationConflictError,
    OrchestrationDB,
    OrchestrationNotFoundError,
)

router = APIRouter(prefix="/agent-orchestration", tags=["agent-orchestration"])

SESSION_CREATE_FAILED = "session_create_failed"
SESSION_CREATE_CANCELLED = "session_create_cancelled"
PROMPT_FAILED = "prompt_failed"
PROMPT_CANCELLED = "prompt_cancelled"
COMPLETION_SIGNAL_INVALID = "completion_signal_invalid"
REVIEW_DECISION_INVALID = "review_decision_invalid"
REVIEWER_FAILED = "reviewer_failed"
REVIEWER_CANCELLED = "reviewer_cancelled"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _user_id_int(user: User) -> int:
    """Safely extract integer user ID, raising 400 for non-numeric IDs."""
    uid: int | None = getattr(user, "id_int", None)
    if uid is not None:
        return uid
    try:
        return int(user.id)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Non-numeric user ID not supported for orchestration",
        ) from exc


if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore


async def _run_sync(fn: Any) -> Any:
    """Run a synchronous callable in a threadpool to avoid blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, fn)


async def _close_acp_session_safely(
    client: Any, session_id: str | None, *, registered: bool = True,
) -> None:
    """Best-effort cleanup for sessions created before orchestration failure."""
    if not session_id:
        return
    close_session = getattr(client, "close_session", None)
    if close_session is None:
        return
    try:
        result = close_session(session_id)
        if inspect.isawaitable(result):
            await result
    except Exception:
        logger.warning("Failed to close orchestration ACP session after dispatch failure")
        return
    if not registered:
        return
    try:
        from tldw_Server_API.app.services.admin_acp_sessions_service import get_acp_session_store

        store = await get_acp_session_store()
        await store.close_session(session_id)
    except Exception:
        logger.warning("Failed to retire persisted orchestration ACP session after dispatch failure")


_TASK_COMPLETION_SIGNAL_INSTRUCTIONS = """\
Completion signal required:
When the task is actually complete, include exactly one structured marker in
your final response:
<acp-task-completion>{"status":"completed","summary":"short outcome","artifacts":[]}</acp-task-completion>
Do not emit this marker until the success criteria are satisfied. If the task
cannot be completed, explain the blocker without emitting the marker.
"""

_REVIEW_DECISION_SIGNAL_INSTRUCTIONS = """\
Review decision required:
After evaluating the task output against the success criteria, include exactly
one structured marker in your final response:
<acp-review-decision>{"approved":true,"feedback":"short rationale"}</acp-review-decision>
Set approved to false when the output does not satisfy the success criteria.
"""


def _build_dispatch_prompt(task: Any) -> str:
    """Build the task prompt with the required ACP completion marker contract."""
    prompt_text = f"Task: {task.title}\n\n{task.description}"
    if task.success_criteria:
        prompt_text += f"\n\nSuccess Criteria: {task.success_criteria}"
    prompt_text += f"\n\n{_TASK_COMPLETION_SIGNAL_INSTRUCTIONS}"
    return prompt_text


async def _prompt_with_history(
    client: Any,
    session_id: str,
    prompt: list[dict[str, Any]],
) -> dict[str, Any]:
    """Retain a settled ACP turn and expose native-only text to validation."""
    from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _record_acp_prompt

    native_text: list[str] = []
    result: dict[str, Any] = await client.prompt(session_id, prompt, on_native_text=native_text.append)
    assistant_text = "".join(native_text) or None
    await _record_acp_prompt(
        session_id=session_id,
        prompt=prompt,
        result=result,
        assistant_text=assistant_text,
    )
    # Preserve legacy/direct result precedence and the original wire response.
    if assistant_text and not any(result.get(key) for key in ("content", "message", "output", "text")):
        return {**result, "content": assistant_text}
    return result


def _build_review_prompt(task: Any, completion_summary: str) -> str:
    """Build a reviewer prompt that requires exactly one review decision marker."""
    prompt_text = (
        f"Review task: {task.title}\n\n"
        f"Task description:\n{task.description}\n\n"
        f"Completion summary:\n{completion_summary}"
    )
    if task.success_criteria:
        prompt_text += f"\n\nSuccess Criteria:\n{task.success_criteria}"
    prompt_text += f"\n\n{_REVIEW_DECISION_SIGNAL_INSTRUCTIONS}"
    return prompt_text


def _record_orchestration_audit_event(
    *,
    action: str,
    user: User,
    task: Any,
    session_id: str | None = None,
    run_id: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    try:
        from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _acp_record_audit_event

        base_metadata: dict[str, Any] = {
            "task_id": int(task.id),
            "project_id": int(task.project_id),
            "task_status": getattr(task.status, "value", str(task.status)),
            "agent_type": task.agent_type,
            "reviewer_agent_type": task.reviewer_agent_type,
            "review_count": int(getattr(task, "review_count", 0) or 0),
            "max_review_attempts": int(getattr(task, "max_review_attempts", 0) or 0),
        }
        if run_id is not None:
            base_metadata["run_id"] = int(run_id)
        base_metadata.update(metadata or {})
        _acp_record_audit_event(
            action=action,
            user_id=int(user.id),
            session_id=session_id or f"orchestration-task:{task.id}",
            metadata=base_metadata,
        )
    except Exception:
        logger.warning("Failed to record ACP orchestration audit event {}", action)


@asynccontextmanager
async def _dispatch_heartbeat(db: OrchestrationDB, run_id: int) -> AsyncIterator[None]:
    """Keep a live request's claim across slow ACP calls, including session creation."""

    async def renew() -> None:
        while True:
            await asyncio.sleep(_orchestration_db_module.DISPATCH_HEARTBEAT_SECONDS)
            try:
                if not await _run_sync(lambda: db.renew_dispatch(run_id)):
                    return
            except Exception:
                # An unavailable DB may recover before the next heartbeat. The
                # terminal transaction still requires a live lease in all cases.
                logger.warning("Could not renew orchestration run {}", run_id)

    heartbeat = asyncio.create_task(renew())
    try:
        yield
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)


async def _finish_failed_dispatch(
    db: OrchestrationDB, user: User, run_id: int, session_id: str | None, reason: str,
    *, completion_signal_reason: str | None = None,
) -> None:
    """Settle a failed production attempt before reporting its task state."""
    try:
        task = await _run_sync(lambda: db.finish_dispatch(run_id, error=reason, discard_unbound=session_id is None))
    except OrchestrationConflictError as exc:
        if reason in (SESSION_CREATE_CANCELLED, PROMPT_CANCELLED):
            return  # Preserve cancellation after another worker reclaimed this attempt.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    details = {"reason_code": reason}
    if completion_signal_reason is not None:
        details["completion_signal_reason"] = completion_signal_reason
    _record_orchestration_audit_event(
        action="orchestration_task_triaged",
        user=user,
        task=task,
        session_id=session_id,
        run_id=run_id if session_id is not None else None,
        metadata=details,
    )


async def _apply_review_attempt(
    db: OrchestrationDB,
    task: AgentTask,
    approved: bool,
    feedback: str,
    reviewer: str | None,
    *,
    client: Any = None,
    session_id: str | None = None,
    run_id: int | None = None,
    run_error: str | None = None,
    token_usage: dict[str, Any] | None = None,
) -> AgentTask:
    """Commit a decision to the review generation observed by the route."""
    try:
        reviewed: AgentTask = await _run_sync(
            lambda: db.submit_review(
                task.id,
                approved,
                feedback,
                reviewer=reviewer,
                expected_review_count=task.review_count,
                run_id=run_id,
                run_error=run_error,
                token_usage=token_usage,
            )
        )
        return reviewed
    except OrchestrationConflictError as exc:
        # A stale reviewer owns only its own runtime. Keep the producer and any retry alive.
        await _close_acp_session_safely(client, session_id)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


_RUN_HISTORY_PREVIEW_LIMIT = 500
RunSummaryMode = Literal["full", "redacted"]
_RUN_SUMMARY_MODE_FULL = "full"
_RUN_SUMMARY_MODE_REDACTED = "redacted"
_RUN_SUMMARY_REDACTED_VALUE = "[redacted]"
_RUN_HISTORY_REDACTED_FIELDS = (
    "history.prompt.preview",
    "history.result.preview",
    "history.diagnostics.message",
    "history.diagnostics.diagnostic_uri",
    "result_summary",
    "error",
    "failure_context.message",
    "failure_context.diagnostic_uri",
    "review_decision.feedback_preview",
    "reviews.feedback",
)


def _acp_session_links(session_id: str, *, redacted: bool = False) -> dict[str, str]:
    base = f"/api/v1/acp/sessions/{session_id}"
    redacted_query = "?redacted=true" if redacted else ""
    return {
        "detail": f"{base}/detail{redacted_query}",
        "events": f"{base}/events{redacted_query}",
        "events_stream": f"{base}/events/stream",
        "artifacts": f"{base}/artifacts{redacted_query}",
        "diagnostics": f"{base}/diagnostics",
        "audit": f"{base}/audit",
        "updates": f"{base}/updates",
        "usage": f"{base}/usage",
    }


def _coerce_preview_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("content", "text", "message", "output", "detail", "error", "value"):
            text = _coerce_preview_text(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, (list, tuple)):
        parts = [_coerce_preview_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return str(value).strip()


def _preview_message(message: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return None
    raw = _message_raw_data(message)
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        content = raw.get("content") if isinstance(raw, dict) else content
    text = _coerce_preview_text(content)
    if not text:
        return None
    if len(text) > _RUN_HISTORY_PREVIEW_LIMIT:
        text = f"{text[:_RUN_HISTORY_PREVIEW_LIMIT]}..."
    return {
        "role": message.get("role"),
        "timestamp": message.get("timestamp"),
        "preview": text,
    }


def _message_raw_data(message: dict[str, Any]) -> dict[str, Any]:
    raw = message.get("raw_result") or message.get("raw_prompt") or message.get("raw_data") or {}
    return raw if isinstance(raw, dict) else {}


def _assistant_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [msg for msg in messages if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "assistant"]


def _first_user_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for msg in messages:
        if isinstance(msg, dict) and str(msg.get("role") or "").lower() == "user":
            return msg
    return None


def _last_assistant_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    assistant = _assistant_messages(messages)
    return assistant[-1] if assistant else None


def _extract_stop_reason(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    for key in ("stopReason", "stop_reason", "finish_reason"):
        if value.get(key):
            return str(value[key])
    nested = value.get("content")
    if isinstance(nested, dict):
        return _extract_stop_reason(nested)
    return None


def _extract_tool_calls(value: Any) -> list[Any]:
    if not isinstance(value, dict):
        return []
    for key in ("tool_calls", "toolCalls"):
        calls = value.get(key)
        if isinstance(calls, list):
            return list(calls)
    nested = value.get("content")
    if isinstance(nested, dict):
        return _extract_tool_calls(nested)
    return []


def _extract_artifact_summaries(value: Any, *, session_id: str | None = None) -> list[dict[str, Any]]:
    """Return slim artifact summaries without copying raw artifact payloads."""
    if not isinstance(value, dict):
        return []
    artifact_count = 0
    listed = value.get("artifacts")
    if isinstance(listed, list):
        artifact_count += sum(1 for item in listed if isinstance(item, dict))
    single = value.get("artifact")
    if isinstance(single, dict):
        artifact_count += 1
    summaries: list[dict[str, Any]] = []
    if artifact_count > 0:
        summary: dict[str, Any] = {"artifact_count": artifact_count}
        if session_id:
            summary["session_id"] = session_id
        summaries.append(summary)
    nested = value.get("content")
    if isinstance(nested, dict):
        summaries.extend(_extract_artifact_summaries(nested, session_id=session_id))
    return summaries


def _diagnostic_messages_for_session(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diagnostic_messages: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        raw = _message_raw_data(msg)
        if not isinstance(content, dict):
            raw_content = raw.get("content")
            content = raw_content if isinstance(raw_content, dict) else raw
        if isinstance(content, dict):
            diagnostic_msg = dict(msg)
            diagnostic_msg["content"] = content
            diagnostic_messages.append(diagnostic_msg)
    return diagnostic_messages


def _session_usage_dict(session_record: Any) -> dict[str, Any]:
    usage = getattr(session_record, "usage", None)
    if usage is not None and hasattr(usage, "to_dict"):
        data: dict[str, Any] = usage.to_dict()
        return data
    if isinstance(usage, dict):
        return dict(usage)
    return {}


def _session_info(
    session_id: str,
    session_record: Any | None,
    *,
    redacted: bool = False,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "session_id": session_id,
        "available": session_record is not None,
        "links": _acp_session_links(session_id, redacted=redacted),
    }
    if session_record is None:
        return info
    info.update(
        {
            "status": getattr(session_record, "status", None),
            "agent_type": getattr(session_record, "agent_type", None),
            "name": getattr(session_record, "name", ""),
            "created_at": getattr(session_record, "created_at", ""),
            "last_activity_at": getattr(session_record, "last_activity_at", None),
            "message_count": int(getattr(session_record, "message_count", 0) or 0),
            "usage": _session_usage_dict(session_record),
        }
    )
    return info


def _run_failure_context(
    *,
    run: Any,
    diagnostics: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if diagnostics:
        first = diagnostics[0]
        return {
            "reason_code": first.get("reason_code"),
            "message": first.get("message"),
            "diagnostic_uri": first.get("diagnostic_uri"),
            "source": "session_diagnostic",
        }
    if getattr(run, "error", None):
        error_text = str(run.error)
        stable_reason_codes = {
            SESSION_CREATE_FAILED,
            PROMPT_FAILED,
            COMPLETION_SIGNAL_INVALID,
            REVIEW_DECISION_INVALID,
            REVIEWER_FAILED,
        }
        try:
            from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _normalize_reason_code

            reason_code = error_text if error_text in stable_reason_codes else _normalize_reason_code(None, error_text)
        except Exception:
            reason_code = "failed_runtime"
        return {
            "reason_code": reason_code,
            "message": error_text,
            "diagnostic_uri": None,
            "source": "orchestration_run",
        }
    return None


def _review_decision_for_run(run: Any, reviews: list[dict[str, Any]]) -> dict[str, Any] | None:
    agent_type = getattr(run, "agent_type", None)
    if not agent_type:
        return None
    matching = [review for review in reviews if str(review.get("reviewer") or "") == str(agent_type)]
    if not matching:
        return None
    review = matching[-1]
    feedback = _coerce_preview_text(review.get("feedback"))
    if len(feedback) > _RUN_HISTORY_PREVIEW_LIMIT:
        feedback = f"{feedback[:_RUN_HISTORY_PREVIEW_LIMIT]}..."
    return {
        "available": True,
        "approved": bool(review.get("approved")),
        "reviewer": review.get("reviewer"),
        "created_at": review.get("created_at"),
        "feedback_preview": feedback,
    }


def _run_history_summary(
    *,
    run: Any,
    session_record: Any | None,
    audit_event_count: int,
) -> dict[str, Any]:
    messages = list(getattr(session_record, "messages", []) or []) if session_record else []
    prompt_message = _first_user_message(messages)
    result_message = _last_assistant_message(messages)
    assistant_raw_values = [_message_raw_data(msg) for msg in _assistant_messages(messages)]
    artifacts: list[dict[str, Any]] = []
    tool_call_count = 0
    stop_reason: str | None = None
    session_id = str(getattr(run, "session_id", "") or "")
    for raw_value in assistant_raw_values:
        artifacts.extend(_extract_artifact_summaries(raw_value, session_id=session_id))
        tool_call_count += len(_extract_tool_calls(raw_value))
        if stop_reason is None:
            stop_reason = _extract_stop_reason(raw_value)

    try:
        from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _extract_session_diagnostics

        diagnostics = _extract_session_diagnostics(
            session_id,
            _diagnostic_messages_for_session(messages),
        )
    except Exception:
        diagnostics = []

    return {
        "event_count": len(messages),
        "audit_event_count": int(audit_event_count),
        "artifact_count": len(artifacts),
        "diagnostic_count": len(diagnostics),
        "tool_call_count": int(tool_call_count),
        "stop_reason": stop_reason,
        "prompt": _preview_message(prompt_message),
        "result": _preview_message(result_message),
        "artifacts": artifacts,
        "diagnostics": diagnostics,
    }


def _redact_preview_payload(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    redacted: dict[str, Any] = {
        "role": value.get("role"),
        "timestamp": value.get("timestamp"),
    }
    if value.get("preview") is not None:
        redacted["preview"] = _RUN_SUMMARY_REDACTED_VALUE
    return redacted


def _redact_diagnostic_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {
            "reason_code": "failed_runtime",
            "message": _RUN_SUMMARY_REDACTED_VALUE,
            "diagnostic_uri": None,
        }
    redacted: dict[str, Any] = {
        "session_id": value.get("session_id"),
        "index": value.get("index"),
        "timestamp": value.get("timestamp"),
        "role": value.get("role"),
        "reason_code": value.get("reason_code"),
        "message": (_RUN_SUMMARY_REDACTED_VALUE if value.get("message") is not None else value.get("message")),
        "diagnostic_uri": (_RUN_SUMMARY_REDACTED_VALUE if value.get("diagnostic_uri") else value.get("diagnostic_uri")),
    }
    return redacted


def _redact_run_history_summary(history: dict[str, Any]) -> dict[str, Any]:
    redacted = dict(history)
    redacted["support_safe"] = True
    redacted["redacted_fields"] = list(_RUN_HISTORY_REDACTED_FIELDS)
    redacted["prompt"] = _redact_preview_payload(history.get("prompt"))
    redacted["result"] = _redact_preview_payload(history.get("result"))
    redacted["diagnostics"] = [_redact_diagnostic_payload(item) for item in (history.get("diagnostics") or [])]
    return redacted


def _redact_run_summary_payload(run_dict: dict[str, Any]) -> dict[str, Any]:
    if run_dict.get("result_summary") is not None:
        run_dict["result_summary"] = _RUN_SUMMARY_REDACTED_VALUE
    if run_dict.get("error") is not None:
        run_dict["error"] = _RUN_SUMMARY_REDACTED_VALUE

    failure_context = run_dict.get("failure_context")
    if isinstance(failure_context, dict):
        redacted_failure = dict(failure_context)
        if redacted_failure.get("message") is not None:
            redacted_failure["message"] = _RUN_SUMMARY_REDACTED_VALUE
        if redacted_failure.get("diagnostic_uri"):
            redacted_failure["diagnostic_uri"] = _RUN_SUMMARY_REDACTED_VALUE
        run_dict["failure_context"] = redacted_failure

    review_decision = run_dict.get("review_decision")
    if isinstance(review_decision, dict):
        redacted_review = dict(review_decision)
        if redacted_review.get("feedback_preview") is not None:
            redacted_review["feedback_preview"] = _RUN_SUMMARY_REDACTED_VALUE
        run_dict["review_decision"] = redacted_review

    return run_dict


def _coerce_task_review_payload(review: Any) -> dict[str, Any]:
    """Return a JSON-style review payload from dict, model, row, or ORM-like values."""
    if isinstance(review, dict):
        return dict(review)

    mapping = getattr(review, "_mapping", None)
    if isinstance(mapping, Mapping):
        return dict(mapping)

    model_dump = getattr(review, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(mode="json")
        except TypeError:
            dumped = model_dump()
        if isinstance(dumped, dict):
            return dict(dumped)

    dict_method = getattr(review, "dict", None)
    if callable(dict_method):
        dumped = dict_method()
        if isinstance(dumped, dict):
            return dict(dumped)

    try:
        return dict(review)
    except (TypeError, ValueError):
        pass

    known_fields = (
        "id",
        "task_id",
        "approved",
        "feedback",
        "reviewer",
        "created_at",
    )
    coerced: dict[str, Any] = {}
    for field in known_fields:
        try:
            coerced[field] = getattr(review, field)
        except AttributeError:
            continue
    if coerced:
        return coerced

    try:
        instance_attrs = vars(review)
    except TypeError:
        instance_attrs = {}
    filtered_attrs = {key: value for key, value in instance_attrs.items() if not key.startswith("_")}
    if filtered_attrs:
        return filtered_attrs

    logger.warning(
        "Skipping unsupported orchestration review payload type {} during redaction",
        type(review).__name__,
    )
    return {}


def _redact_task_review_payloads(reviews: list[Any]) -> list[dict[str, Any]]:
    redacted_reviews: list[dict[str, Any]] = []
    for review in reviews:
        redacted_review = _coerce_task_review_payload(review)
        if not redacted_review:
            continue
        if redacted_review.get("feedback") is not None:
            redacted_review["feedback"] = _RUN_SUMMARY_REDACTED_VALUE
        redacted_reviews.append(redacted_review)
    return redacted_reviews


async def _enrich_task_runs(
    runs: list[Any],
    reviews: list[dict[str, Any]],
    *,
    user_id: int,
    run_summary_mode: RunSummaryMode = _RUN_SUMMARY_MODE_FULL,
) -> list[dict[str, Any]]:
    use_redacted_summaries = run_summary_mode == _RUN_SUMMARY_MODE_REDACTED
    session_ids = [str(run.session_id) for run in runs if getattr(run, "session_id", None)]
    session_store: Any | None = None
    if session_ids:
        try:
            from tldw_Server_API.app.services.admin_acp_sessions_service import get_acp_session_store

            session_store = await get_acp_session_store()
        except Exception:
            logger.warning("Failed to load ACP session store for orchestration run history")

    enriched: list[dict[str, Any]] = []
    for run in runs:
        run_dict = run.to_dict()
        session_id = str(run.session_id) if getattr(run, "session_id", None) else None
        session_record = None
        audit_event_count = 0
        if session_id:
            if session_store is not None and hasattr(session_store, "get_session"):
                try:
                    candidate = await session_store.get_session(session_id)
                    if candidate is not None and int(getattr(candidate, "user_id", user_id)) == int(user_id):
                        session_record = candidate
                except Exception:
                    logger.warning("Failed to load ACP session {} for run history", session_id)
            try:
                from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import _acp_list_audit_events

                audit_event_count = len(_acp_list_audit_events(session_id=session_id))
            except Exception:
                audit_event_count = 0
            run_dict["session"] = _session_info(
                session_id,
                session_record,
                redacted=use_redacted_summaries,
            )
            history = _run_history_summary(
                run=run,
                session_record=session_record,
                audit_event_count=audit_event_count,
            )
        else:
            run_dict["session"] = None
            history = {
                "event_count": 0,
                "audit_event_count": 0,
                "artifact_count": 0,
                "diagnostic_count": 0,
                "tool_call_count": 0,
                "stop_reason": None,
                "prompt": None,
                "result": None,
                "artifacts": [],
                "diagnostics": [],
            }
        if use_redacted_summaries:
            history = _redact_run_history_summary(history)
        run_dict["history"] = history
        run_dict["failure_context"] = _run_failure_context(
            run=run,
            diagnostics=history.get("diagnostics", []),
        )
        run_dict["review_decision"] = _review_decision_for_run(run, reviews)
        if use_redacted_summaries:
            run_dict = _redact_run_summary_payload(run_dict)
        enriched.append(run_dict)
    return enriched


def _allowed_workspace_roots() -> tuple[Path, ...]:
    """Return the configured ACP workspace allowlist."""
    from tldw_Server_API.app.core.config import get_config_value

    raw_values: list[str] = []
    raw_values.extend(
        entry.strip()
        for entry in str(get_config_value("ACP-WORKSPACE", "allowed_base_paths", "") or "")
        .replace(
            os.pathsep,
            ",",
        )
        .split(",")
        if entry.strip()
    )
    raw_values.extend(
        entry.strip()
        for entry in str(os.getenv("ACP_WORKSPACE_ALLOWED_BASE_PATHS", "") or "")
        .replace(
            os.pathsep,
            ",",
        )
        .split(",")
        if entry.strip()
    )

    roots: list[Path] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        candidate = Path(raw_value).expanduser()
        if not candidate.is_absolute():
            logger.warning("Ignoring non-absolute ACP workspace allowlist entry: {}", raw_value)
            continue
        resolved = candidate.resolve()
        marker = str(resolved)
        if marker in seen:
            continue
        seen.add(marker)
        roots.append(resolved)
    return tuple(roots)


def _validate_workspace_root(root_path: str) -> str:
    """Validate and normalize root_path within configured ACP workspace roots."""
    # lgtm[py/path-injection] candidate is accepted only after absolute and configured-root allowlist checks.
    candidate = Path(root_path).expanduser()
    if not candidate.is_absolute():
        raise HTTPException(
            status_code=400,
            detail={
                "code": "workspace_root_not_absolute",
                "message": "root_path must be absolute.",
                "configure": (
                    "Use an absolute path under ACP-WORKSPACE.allowed_base_paths "
                    "or ACP_WORKSPACE_ALLOWED_BASE_PATHS."
                ),
            },
        )
    path = candidate.resolve()

    bases = _allowed_workspace_roots()
    if not bases:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "workspace_roots_not_configured",
                "message": "ACP workspace roots are not configured.",
                "configure": (
                    "Set ACP-WORKSPACE.allowed_base_paths or "
                    "ACP_WORKSPACE_ALLOWED_BASE_PATHS to one or more absolute base paths."
                ),
            },
        )
    if not any(path == b or path.is_relative_to(b) for b in bases):
        logger.warning(
            "Rejected ACP workspace root outside allowlist root_path={} allowed_base_paths={}",
            path,
            [str(b) for b in bases],
        )
        raise HTTPException(
            status_code=403,
            detail={
                "code": "workspace_root_not_allowed",
                "message": (
                    "root_path must be under ACP-WORKSPACE.allowed_base_paths " "or ACP_WORKSPACE_ALLOWED_BASE_PATHS."
                ),
            },
        )
    return str(path)


def _resolve_dispatch_cwd(raw_cwd: str, *, workspace_root: str | None = None) -> str:
    """Resolve a run cwd, confining workspace-relative paths to the workspace root."""
    candidate = (raw_cwd or ".").strip() or "."
    if not workspace_root:
        if candidate == ".":
            return "."
        return _validate_workspace_root(candidate)

    workspace_root_text = _validate_workspace_root(workspace_root)
    if candidate == ".":
        return workspace_root_text

    expanded_candidate = os.path.expanduser(candidate)
    if os.path.isabs(expanded_candidate):
        raise HTTPException(403, "cwd must be relative to the workspace root")

    resolved_path = os.path.realpath(os.path.join(workspace_root_text, expanded_candidate))
    if os.path.commonpath([workspace_root_text, resolved_path]) != workspace_root_text:
        raise HTTPException(403, "cwd must stay within the workspace root")
    return resolved_path


# ---------------------------------------------------------------------------
# Schemas — Workspaces
# ---------------------------------------------------------------------------


_VALID_WORKSPACE_TYPES = {"manual", "discovered", "monorepo_child"}
CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE = "research_workspace"
_LEGACY_CANONICAL_WORKSPACE_SOURCES = {"workspace_playground"}
_VALID_CANONICAL_WORKSPACE_SOURCES = {CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE}


def _normalize_canonical_workspace_source(value: Any) -> str:
    """Return the active public canonical workspace source label."""
    if value in _LEGACY_CANONICAL_WORKSPACE_SOURCES:
        return CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE
    source = str(value or "").strip()
    if source in _VALID_CANONICAL_WORKSPACE_SOURCES:
        return source
    return CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE


class ACPWorkspaceCreateRequest(BaseModel):
    name: str = Field(..., description="Workspace name")
    root_path: str = Field(..., description="Absolute filesystem path")
    description: str = Field(default="", description="Workspace description")
    workspace_type: str = Field(default="manual", description="manual | discovered | monorepo_child")
    parent_workspace_id: int | None = Field(default=None, description="Parent workspace ID for monorepo children")
    env_vars: dict[str, str] = Field(
        default_factory=dict, description="Environment variables for sessions (stored as plaintext)"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("workspace_type")
    @classmethod
    def check_workspace_type(cls, v: str) -> str:
        if v not in _VALID_WORKSPACE_TYPES:
            raise ValueError(f"workspace_type must be one of {_VALID_WORKSPACE_TYPES}")
        return v


class ACPWorkspaceUpdateRequest(BaseModel):
    name: str | None = None
    root_path: str | None = None
    description: str | None = None
    env_vars: dict[str, str] | None = None
    metadata: dict[str, Any] | None = None


class CanonicalWorkspaceBridgeRequest(BaseModel):
    canonical_workspace_id: str = Field(..., min_length=1)
    root_path: str = Field(..., description="Absolute filesystem path for ACP execution")
    name: str | None = Field(
        default=None,
        description="Optional ACP execution workspace name",
    )
    description: str = Field(
        default="",
        description="Optional ACP execution workspace description",
    )
    canonical_workspace_source: str = Field(default=CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE)
    env_vars: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("canonical_workspace_id")
    @classmethod
    def clean_canonical_workspace_id(cls, value: str) -> str:
        canonical_id = value.strip()
        if not canonical_id:
            raise ValueError("canonical_workspace_id must not be empty")
        return canonical_id

    @field_validator("canonical_workspace_source")
    @classmethod
    def check_canonical_workspace_source(cls, value: str) -> str:
        if value not in _VALID_CANONICAL_WORKSPACE_SOURCES:
            raise ValueError(f"canonical_workspace_source must be one of {_VALID_CANONICAL_WORKSPACE_SOURCES}")
        return value


class CanonicalWorkspaceLinkResponse(BaseModel):
    acp_workspace_id: int
    canonical_workspace_id: str
    canonical_workspace_source: str = CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE
    link_status: str = CANONICAL_WORKSPACE_LINKED_STATUS


class ACPWorkspaceResponse(BaseModel):
    id: int
    name: str
    root_path: str
    description: str = ""
    workspace_type: str = "manual"
    parent_workspace_id: int | None = None
    env_vars: dict[str, str] = Field(default_factory=dict)
    git_remote_url: str | None = None
    git_default_branch: str | None = None
    git_current_branch: str | None = None
    git_is_dirty: bool | None = None
    last_health_check: str | None = None
    health_status: str = "unknown"
    user_id: int = 0
    created_at: str = ""
    updated_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    canonical_workspace: CanonicalWorkspaceLinkResponse | None = None
    children: list[ACPWorkspaceResponse] | None = None
    mcp_servers: list[dict[str, Any]] | None = None


class ACPWorkspaceMCPServerCreateRequest(BaseModel):
    server_name: str = Field(..., description="Unique server name within workspace")
    server_type: str = Field(default="stdio", description="stdio | sse")
    command: str | None = Field(default=None, description="Command to run (stdio type)")
    args: list[str] = Field(default_factory=list, description="Command arguments")
    env: dict[str, str] = Field(default_factory=dict, description="Environment variables")
    url: str | None = Field(default=None, description="Server URL (sse type)")
    enabled: bool = Field(default=True)


class WorkspaceDiscoverRequest(BaseModel):
    base_path: str = Field(..., description="Absolute path to scan")
    max_depth: int = Field(default=3, ge=1, le=10, description="Max directory depth")
    patterns: list[str] | None = Field(default=None, description="Marker files to look for")


# ---------------------------------------------------------------------------
# Schemas — Projects
# ---------------------------------------------------------------------------


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., description="Project name")
    description: str = Field(default="", description="Project description")
    workspace_id: int | None = Field(default=None, description="Bind project to a workspace")
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectResponse(BaseModel):
    id: int
    name: str
    description: str = ""
    workspace_id: int | None = None
    user_id: int = 0
    created_at: str = ""
    updated_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    task_summary: dict[str, Any] | None = None
    workspace: ACPWorkspaceResponse | None = None
    canonical_workspace: CanonicalWorkspaceLinkResponse | None = None


# ---------------------------------------------------------------------------
# Schemas — Tasks
# ---------------------------------------------------------------------------


class TaskCreateRequest(BaseModel):
    title: str = Field(..., description="Task title")
    description: str = Field(default="", description="Task description")
    agent_type: str | None = Field(default=None, description="Agent type to use for this task")
    dependency_id: int | None = Field(default=None, description="Task ID this depends on")
    reviewer_agent_type: str | None = Field(default=None, description="Agent type for review gate")
    max_review_attempts: int = Field(default=3, ge=1, le=10, description="Max review attempts before triage")
    success_criteria: str = Field(default="", description="Success criteria for the task")
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskResponse(BaseModel):
    id: int
    project_id: int
    title: str
    description: str = ""
    status: str = "todo"
    agent_type: str | None = None
    dependency_id: int | None = None
    reviewer_agent_type: str | None = None
    max_review_attempts: int = 3
    review_count: int = 0
    success_criteria: str = ""
    user_id: int = 0
    created_at: str = ""
    updated_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    canonical_workspace: CanonicalWorkspaceLinkResponse | None = None
    runs: list[dict[str, Any]] | None = None
    reviews: list[dict[str, Any]] | None = None


class RunDispatchRequest(BaseModel):
    agent_type: str | None = Field(default=None, description="Override agent type for this run")
    cwd: str = Field(default=".", description="Working directory for the ACP session")


class ReviewRequest(BaseModel):
    approved: bool = Field(..., description="Whether the review is approved")
    feedback: str = Field(default="", description="Review feedback")


def _canonical_workspace_link_from_workspace(workspace: Any | None) -> dict[str, Any] | None:
    """Build the public canonical workspace link payload from an ACP workspace."""
    if workspace is None:
        return None

    if isinstance(workspace, dict):
        metadata = workspace.get("metadata") or {}
        workspace_id = workspace.get("id")
    else:
        metadata = getattr(workspace, "metadata", {}) or {}
        workspace_id = getattr(workspace, "id", None)

    if not isinstance(metadata, dict) or workspace_id is None:
        return None

    canonical_workspace_id = metadata.get(CANONICAL_WORKSPACE_ID_METADATA_KEY)
    if not canonical_workspace_id:
        return None

    return {
        "acp_workspace_id": int(workspace_id),
        "canonical_workspace_id": str(canonical_workspace_id),
        "canonical_workspace_source": _normalize_canonical_workspace_source(
            metadata.get(CANONICAL_WORKSPACE_SOURCE_METADATA_KEY)
        ),
        "link_status": str(
            metadata.get(CANONICAL_WORKSPACE_LINK_STATUS_METADATA_KEY) or CANONICAL_WORKSPACE_LINKED_STATUS
        ),
    }


def _workspace_response_payload(workspace: Any) -> dict[str, Any]:
    """Convert an ACP workspace to an API payload with bridge metadata included."""
    payload = workspace.to_dict() if hasattr(workspace, "to_dict") else dict(workspace)
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get(CANONICAL_WORKSPACE_ID_METADATA_KEY):
        payload["metadata"] = {
            **metadata,
            CANONICAL_WORKSPACE_SOURCE_METADATA_KEY: _normalize_canonical_workspace_source(
                metadata.get(CANONICAL_WORKSPACE_SOURCE_METADATA_KEY)
            ),
        }
    payload["canonical_workspace"] = _canonical_workspace_link_from_workspace(workspace)
    return payload


def _normalize_canonical_workspace_filter_source(value: Any) -> str:
    """Normalize a canonical workspace source for filtering without masking invalid labels."""
    source = str(value or "").strip()
    if source in _LEGACY_CANONICAL_WORKSPACE_SOURCES:
        return CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE
    if source:
        return source
    return CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE


def _canonical_workspace_source_matches(value: Any, expected_source: str) -> bool:
    """Return whether stored canonical source metadata matches the requested filter."""
    source = str(value or "").strip()
    if not source:
        return expected_source == CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE
    if source in _LEGACY_CANONICAL_WORKSPACE_SOURCES:
        source = CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE
    return source == expected_source


def _metadata_matches_canonical_workspace(
    metadata: Any,
    *,
    canonical_workspace_id: str,
    canonical_workspace_source: str,
) -> bool:
    """Return whether metadata links an object to the requested canonical workspace."""
    if not isinstance(metadata, dict):
        return False
    stored_id = str(metadata.get(CANONICAL_WORKSPACE_ID_METADATA_KEY) or "").strip()
    if stored_id != canonical_workspace_id:
        return False
    return _canonical_workspace_source_matches(
        metadata.get(CANONICAL_WORKSPACE_SOURCE_METADATA_KEY),
        canonical_workspace_source,
    )


def _project_matches_canonical_workspace_filter(
    project: Any,
    *,
    workspace: Any | None,
    canonical_workspace_id: str,
    canonical_workspace_source: str,
) -> bool:
    """Return whether a project belongs to the requested canonical workspace."""
    if not canonical_workspace_id:
        return True
    if _metadata_matches_canonical_workspace(
        getattr(workspace, "metadata", None),
        canonical_workspace_id=canonical_workspace_id,
        canonical_workspace_source=canonical_workspace_source,
    ):
        return True
    return _metadata_matches_canonical_workspace(
        getattr(project, "metadata", None),
        canonical_workspace_id=canonical_workspace_id,
        canonical_workspace_source=canonical_workspace_source,
    )


def _canonical_workspace_name(canonical_workspace: Any, fallback_id: str) -> str:
    """Return a display name from a canonical workspace row or fallback ID."""
    if isinstance(canonical_workspace, dict):
        name = canonical_workspace.get("name")
    else:
        name = getattr(canonical_workspace, "name", None)
    return str(name or fallback_id).strip() or fallback_id


def _canonical_workspace_bridge_conflict(message: str) -> HTTPException:
    """Return the stable 409 error shape for canonical bridge conflicts."""
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "canonical_workspace_bridge_conflict",
            "message": message,
        },
    )


def _ensure_canonical_workspace_bridge_sync(
    *,
    db: OrchestrationDB,
    payload: CanonicalWorkspaceBridgeRequest,
    canonical_workspace: Any,
    validated_path: str,
) -> ACPWorkspace:
    """Delegate canonical bridge creation to the DB atomic bridge helper."""
    canonical_name = _canonical_workspace_name(
        canonical_workspace,
        payload.canonical_workspace_id,
    )
    workspace_name = payload.name or f"ACP: {canonical_name} ({payload.canonical_workspace_id})"
    return db.find_or_create_canonical_workspace_bridge(
        canonical_workspace_id=payload.canonical_workspace_id,
        canonical_workspace_source=payload.canonical_workspace_source,
        name=workspace_name,
        root_path=validated_path,
        description=payload.description,
        env_vars=payload.env_vars,
        metadata=payload.metadata,
    )


# ---------------------------------------------------------------------------
# Workspace endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/workspaces",
    response_model=ACPWorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def create_workspace(
    payload: ACPWorkspaceCreateRequest,
    user: User = Depends(get_request_user),
) -> ACPWorkspaceResponse:
    """Create a new ACP workspace."""
    validated_path = _validate_workspace_root(payload.root_path)
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    try:
        ws = await _run_sync(
            lambda: db.create_workspace(
                name=payload.name,
                root_path=validated_path,
                description=payload.description,
                workspace_type=payload.workspace_type,
                parent_workspace_id=payload.parent_workspace_id,
                env_vars=payload.env_vars,
                metadata=payload.metadata,
            )
        )
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ACPWorkspaceResponse(**_workspace_response_payload(ws))


@router.get(
    "/workspaces",
    response_model=list[ACPWorkspaceResponse],
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.read"))
    ],
)
async def list_workspaces(
    workspace_type: str | None = Query(default=None, description="Filter by type"),
    health_status: str | None = Query(default=None, description="Filter by health"),
    user: User = Depends(get_request_user),
) -> list[ACPWorkspaceResponse]:
    """List all workspaces for the current user."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    workspaces = await _run_sync(
        lambda: db.list_workspaces(
            workspace_type=workspace_type,
            health_status=health_status,
        )
    )
    return [ACPWorkspaceResponse(**_workspace_response_payload(ws)) for ws in workspaces]


@router.post(
    "/workspaces/canonical-bridge",
    response_model=ACPWorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def ensure_canonical_workspace_bridge(
    payload: CanonicalWorkspaceBridgeRequest,
    user: User = Depends(get_request_user),
    canonical_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> ACPWorkspaceResponse:
    """Find or create an ACP execution workspace linked to a canonical workspace."""
    canonical_workspace = await _run_sync(lambda: canonical_db.workspace_store.get_workspace(payload.canonical_workspace_id))
    if not canonical_workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")

    validated_path = _validate_workspace_root(payload.root_path)
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    try:
        workspace = await _run_sync(
            lambda: _ensure_canonical_workspace_bridge_sync(
                db=db,
                payload=payload,
                canonical_workspace=canonical_workspace,
                validated_path=validated_path,
            )
        )
    except CanonicalWorkspaceBridgeConflictError as exc:
        raise _canonical_workspace_bridge_conflict(str(exc)) from exc
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ACPWorkspaceResponse(**_workspace_response_payload(workspace))


@router.get(
    "/workspaces/{workspace_id}",
    response_model=ACPWorkspaceResponse,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.read"))
    ],
)
async def get_workspace(
    workspace_id: int,
    user: User = Depends(get_request_user),
) -> ACPWorkspaceResponse:
    """Get a workspace with children and MCP servers."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    ws = await _run_sync(lambda: db.get_workspace(workspace_id))
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found")

    children = await _run_sync(lambda: db.list_workspace_children(workspace_id))
    mcp_servers = await _run_sync(lambda: db.list_workspace_mcp_servers(workspace_id))

    d = ws.to_dict()
    d["canonical_workspace"] = _canonical_workspace_link_from_workspace(ws)
    d["children"] = [ACPWorkspaceResponse(**_workspace_response_payload(c)).model_dump() for c in children]
    d["mcp_servers"] = mcp_servers
    return ACPWorkspaceResponse(**d)


@router.put(
    "/workspaces/{workspace_id}",
    response_model=ACPWorkspaceResponse,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def update_workspace(
    workspace_id: int,
    payload: ACPWorkspaceUpdateRequest,
    user: User = Depends(get_request_user),
) -> ACPWorkspaceResponse:
    """Update a workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    update_fields = payload.model_dump(exclude_unset=True)

    # Validate new root_path if provided
    if "root_path" in update_fields and update_fields["root_path"] is not None:
        update_fields["root_path"] = _validate_workspace_root(update_fields["root_path"])

    try:
        ws = await _run_sync(lambda: db.update_workspace(workspace_id, **update_fields))
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ACPWorkspaceResponse(**_workspace_response_payload(ws))


@router.delete(
    "/workspaces/{workspace_id}",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def delete_workspace(
    workspace_id: int,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Delete a workspace. Projects are unbound (SET NULL), not deleted."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    deleted = await _run_sync(lambda: db.delete_workspace(workspace_id))
    if not deleted:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return {"deleted": True, "workspace_id": workspace_id}


# ---------------------------------------------------------------------------
# Workspace health
# ---------------------------------------------------------------------------


@router.get(
    "/workspaces/{workspace_id}/health",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.read"))
    ],
)
async def check_workspace_health(
    workspace_id: int,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """On-demand health check for a single workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    ws = await _run_sync(lambda: db.get_workspace(workspace_id))
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found")

    from tldw_Server_API.app.services.workspace_health_service import WorkspaceHealthService

    svc = WorkspaceHealthService()
    result = await svc.check_health(ws)

    # Persist health update
    await _run_sync(
        lambda: db.update_workspace_health(
            workspace_id=ws.id,
            health_status=result.health_status,
            git_remote_url=result.git_remote_url,
            git_default_branch=result.git_default_branch,
            git_current_branch=result.git_current_branch,
            git_is_dirty=result.git_is_dirty,
            last_health_check=result.checked_at,
        )
    )

    return result.to_dict()


@router.post(
    "/workspaces/health/refresh-all",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def refresh_all_workspace_health(
    user: User = Depends(get_request_user),
) -> list[dict[str, Any]]:
    """Refresh health status for all workspaces of the current user."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))

    from tldw_Server_API.app.services.workspace_health_service import WorkspaceHealthService

    svc = WorkspaceHealthService()
    results = await svc.refresh_all(db)
    return [r.to_dict() for r in results]


# ---------------------------------------------------------------------------
# Workspace MCP servers
# ---------------------------------------------------------------------------


@router.get(
    "/workspaces/{workspace_id}/mcp-servers",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.read"))
    ],
)
async def list_workspace_mcp_servers(
    workspace_id: int,
    user: User = Depends(get_request_user),
) -> list[dict[str, Any]]:
    """List MCP servers configured for a workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    ws = await _run_sync(lambda: db.get_workspace(workspace_id))
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found")
    servers = await _run_sync(lambda: db.list_workspace_mcp_servers(workspace_id))
    return servers


@router.post(
    "/workspaces/{workspace_id}/mcp-servers",
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def create_workspace_mcp_server(
    workspace_id: int,
    payload: ACPWorkspaceMCPServerCreateRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Add an MCP server configuration to a workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    try:
        server = await _run_sync(
            lambda: db.create_workspace_mcp_server(
                workspace_id=workspace_id,
                server_name=payload.server_name,
                server_type=payload.server_type,
                command=payload.command,
                args=payload.args,
                env=payload.env,
                url=payload.url,
                enabled=payload.enabled,
            )
        )
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return server


@router.delete(
    "/workspaces/{workspace_id}/mcp-servers/{server_id}",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def delete_workspace_mcp_server(
    workspace_id: int,
    server_id: int,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Remove an MCP server from a workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    # Single atomic delete that verifies workspace ownership
    deleted = await _run_sync(lambda: db.delete_workspace_mcp_server(workspace_id, server_id))
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="MCP server not found in this workspace, or workspace not found",
        )
    return {"deleted": True, "server_id": server_id}


# ---------------------------------------------------------------------------
# Workspace discovery
# ---------------------------------------------------------------------------


@router.post(
    "/workspaces/discover",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.workspaces.manage"))
    ],
)
async def discover_workspaces(
    payload: WorkspaceDiscoverRequest,
    user: User = Depends(get_request_user),
) -> list[dict[str, Any]]:
    """Scan a directory tree to discover candidate workspaces."""
    validated_path = _validate_workspace_root(payload.base_path)

    db = _db_factory.get_orchestration_db(_user_id_int(user))

    # Gather existing registered paths for already_registered tagging
    existing = await _run_sync(lambda: db.list_workspaces())
    registered_paths = {ws.root_path for ws in existing}

    # Read config defaults for discovery
    from tldw_Server_API.app.core.config import get_config_value as _gcv

    max_depth = payload.max_depth
    patterns = payload.patterns
    if patterns is None:
        config_patterns = _gcv("ACP-WORKSPACE", "discovery_patterns", "")
        if config_patterns:
            patterns = [p.strip() for p in config_patterns.split(",") if p.strip()]

    from tldw_Server_API.app.services.workspace_discovery_service import WorkspaceDiscoveryService

    svc = WorkspaceDiscoveryService()
    candidates = await svc.discover(
        base_path=validated_path,
        max_depth=max_depth,
        patterns=patterns,
        registered_paths=registered_paths,
    )
    return [c.to_dict() for c in candidates]


# ---------------------------------------------------------------------------
# Project endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/projects",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.projects.manage"))
    ],
)
async def create_project(
    payload: ProjectCreateRequest,
    user: User = Depends(get_request_user),
) -> ProjectResponse:
    """Create a new agent project."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    try:
        project = await _run_sync(
            lambda: db.create_project(
                name=payload.name,
                description=payload.description,
                workspace_id=payload.workspace_id,
                metadata=payload.metadata,
            )
        )
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    d = project.to_dict()
    if project.workspace_id:
        ws = await _run_sync(lambda: db.get_workspace(project.workspace_id))
        if ws:
            workspace_payload = _workspace_response_payload(ws)
            d["workspace"] = workspace_payload
            d["canonical_workspace"] = workspace_payload.get("canonical_workspace")
    return ProjectResponse(**d)


@router.get(
    "/projects",
    response_model=list[ProjectResponse],
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.projects.read"))
    ],
)
async def list_projects(
    workspace_id: int | None = Query(default=None, description="Filter by workspace ID (omit for all)"),
    unbound: bool = Query(default=False, description="If true, list only projects without a workspace"),
    canonical_workspace_id: str | None = Query(
        default=None,
        description="Filter by canonical product workspace ID",
    ),
    canonical_workspace_source: str = Query(
        default=CANONICAL_WORKSPACE_SOURCE_RESEARCH_WORKSPACE,
        description="Filter by canonical workspace source label",
    ),
    user: User = Depends(get_request_user),
) -> list[ProjectResponse]:
    """List projects for the current user, optionally filtered by workspace."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    canonical_filter_id = str(canonical_workspace_id or "").strip()
    canonical_filter_source = _normalize_canonical_workspace_filter_source(canonical_workspace_source)

    def _list() -> list[dict[str, Any]]:
        if workspace_id is not None:
            projects = db.list_projects(workspace_id=workspace_id)
        elif unbound:
            projects = db.list_projects(workspace_id=None)
        else:
            projects = db.list_projects()
        workspaces_by_id = db.get_workspaces_by_ids([p.workspace_id for p in projects if p.workspace_id])
        results = []
        for p in projects:
            d = p.to_dict()
            # Include workspace info if bound
            ws = None
            if p.workspace_id:
                ws = workspaces_by_id.get(p.workspace_id)
                if ws:
                    workspace_payload = _workspace_response_payload(ws)
                    d["workspace"] = workspace_payload
                    d["canonical_workspace"] = workspace_payload.get("canonical_workspace")
            if not _project_matches_canonical_workspace_filter(
                p,
                workspace=ws,
                canonical_workspace_id=canonical_filter_id,
                canonical_workspace_source=canonical_filter_source,
            ):
                continue
            d["task_summary"] = db.get_project_summary(p.id)
            results.append(d)
        return results

    rows = await _run_sync(_list)
    return [ProjectResponse(**d) for d in rows]


@router.get(
    "/projects/{project_id}",
    response_model=ProjectResponse,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.projects.read"))
    ],
)
async def get_project(
    project_id: int,
    user: User = Depends(get_request_user),
) -> ProjectResponse:
    """Get a project by ID."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    project = await _run_sync(lambda: db.get_project(project_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    summary = await _run_sync(lambda: db.get_project_summary(project_id))
    d = project.to_dict()
    d["task_summary"] = summary
    if project.workspace_id:
        ws = await _run_sync(lambda: db.get_workspace(project.workspace_id))
        if ws:
            workspace_payload = _workspace_response_payload(ws)
            d["workspace"] = workspace_payload
            d["canonical_workspace"] = workspace_payload.get("canonical_workspace")
    return ProjectResponse(**d)


@router.delete(
    "/projects/{project_id}",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.projects.manage"))
    ],
)
async def delete_project(
    project_id: int,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Delete a project and all associated tasks/runs."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    project = await _run_sync(lambda: db.get_project(project_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    await _run_sync(lambda: db.delete_project(project_id))
    return {"deleted": True, "project_id": project_id}


# ---------------------------------------------------------------------------
# Task endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/tasks",
    response_model=TaskResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def create_task(
    project_id: int,
    payload: TaskCreateRequest,
    user: User = Depends(get_request_user),
) -> TaskResponse:
    """Create a new task in a project."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    project = await _run_sync(lambda: db.get_project(project_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        task = await _run_sync(
            lambda: db.create_task(
                project_id=project_id,
                title=payload.title,
                description=payload.description,
                agent_type=payload.agent_type,
                dependency_id=payload.dependency_id,
                reviewer_agent_type=payload.reviewer_agent_type,
                max_review_attempts=payload.max_review_attempts,
                success_criteria=payload.success_criteria,
                metadata=payload.metadata,
            )
        )
    except CycleDependencyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TaskResponse(**task.to_dict())


@router.get(
    "/projects/{project_id}/tasks",
    response_model=list[TaskResponse],
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.read"))
    ],
)
async def list_tasks(
    project_id: int,
    status_filter: str | None = Query(default=None, alias="status"),
    user: User = Depends(get_request_user),
) -> list[TaskResponse]:
    """List tasks in a project with optional status filter."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    project = await _run_sync(lambda: db.get_project(project_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    task_status = None
    if status_filter:
        try:
            task_status = TaskStatus(status_filter)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status: {status_filter}",
            ) from exc
    tasks = await _run_sync(lambda: db.list_tasks(project_id, status=task_status))
    return [TaskResponse(**t.to_dict()) for t in tasks]


@router.get(
    "/tasks/{task_id}",
    response_model=TaskResponse,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.read"))
    ],
)
async def get_task(
    task_id: int,
    run_summary_mode: Annotated[
        RunSummaryMode,
        Query(
            description=(
                "Controls whether enriched task run summaries include full "
                "diagnostic previews or support-safe redacted fields."
            ),
        ),
    ] = _RUN_SUMMARY_MODE_FULL,
    user: User = Depends(get_request_user),
) -> TaskResponse:
    """Get task detail including run history."""
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    task = await _run_sync(lambda: db.get_task(task_id))
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    runs = await _run_sync(lambda: db.list_runs(task_id))
    reviews = await _run_sync(lambda: db.list_reviews(task_id))
    d = task.to_dict()
    project = await _run_sync(lambda: db.get_project(task.project_id))
    if project and project.workspace_id:
        workspace = await _run_sync(lambda: db.get_workspace(project.workspace_id))
        d["canonical_workspace"] = _canonical_workspace_link_from_workspace(workspace)
    d["reviews"] = _redact_task_review_payloads(reviews) if run_summary_mode == _RUN_SUMMARY_MODE_REDACTED else reviews
    d["runs"] = await _enrich_task_runs(
        runs,
        reviews,
        user_id=_user_id_int(user),
        run_summary_mode=run_summary_mode,
    )
    return TaskResponse(**d)


# ---------------------------------------------------------------------------
# Run dispatch (with CWD inheritance from workspace)
# ---------------------------------------------------------------------------


async def _run_automated_review(
    *,
    db: OrchestrationDB,
    user: User,
    task: AgentTask,
    task_id: int,
    session_id: str,
    review_run: Any,
    client: Any,
    store: Any,
    effective_cwd: str,
    mcp_servers_param: list[dict[str, Any]] | None,
    session_env_param: dict[str, str] | None,
    completion_summary: str,
) -> tuple[AgentTask, Any, Any]:
    """Execute the automated reviewer session and apply its decision."""
    review_decision_for_promotion = None
    review_run_for_promotion = None
    review_session_id: str | None = None
    reviewer = task.reviewer_agent_type
    try:
        async with _dispatch_heartbeat(db, review_run.id):
            review_session_id = await client.create_session(
                effective_cwd,
                mcp_servers=mcp_servers_param,
                agent_type=reviewer,
                user_id=user.id,
                session_env=session_env_param,
            )
            review_run = await _run_sync(lambda: db.update_run_session_id(review_run.id, review_session_id))
            try:
                await store.register_session(
                    session_id=review_session_id,
                    user_id=_user_id_int(user),
                    agent_type=task.reviewer_agent_type,
                    name=f"orchestration-task-{task_id}-review",
                    cwd=effective_cwd,
                )
            except Exception:
                logger.warning("Failed to register orchestration ACP review session")

            _record_orchestration_audit_event(
                action="orchestration_review_started",
                user=user,
                task=task,
                session_id=review_session_id,
                run_id=review_run.id,
                metadata={"reviewer": task.reviewer_agent_type},
            )
            review_result = await _prompt_with_history(
                client,
                review_session_id,
                [{"role": "user", "content": _build_review_prompt(task, completion_summary)}],
            )
            review_decision = validate_review_decision_signal(review_result)
    except asyncio.CancelledError:
        try:
            await _run_sync(lambda: db.fail_run(review_run.id, error=REVIEWER_CANCELLED))
        except (OrchestrationNotFoundError, InvalidTransitionError):
            pass
        finally:
            await _close_acp_session_safely(client, review_session_id)
        raise
    except OrchestrationConflictError as exc:
        await _close_acp_session_safely(client, review_session_id)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ReviewDecisionValidationError as exc:
        if review_run is None:
            raise
        review_error = REVIEW_DECISION_INVALID
        logger.warning("ACP review decision invalid for task {}: {}", task_id, exc)
        task = await _apply_review_attempt(
            db,
            task,
            False,
            review_error,
            reviewer,
            client=client,
            session_id=review_session_id,
            run_id=review_run.id,
            run_error=review_error,
        )
        _record_orchestration_audit_event(
            action="orchestration_review_decision",
            user=user,
            task=task,
            session_id=review_session_id,
            run_id=review_run.id,
            metadata={
                "approved": False,
                "reviewer": task.reviewer_agent_type,
                "reason_code": REVIEW_DECISION_INVALID,
                "review_decision_reason": exc.reason,
                "feedback_present": True,
            },
        )
    except Exception:
        review_error = REVIEWER_FAILED
        logger.exception("ACP reviewer failed")
        task = await _apply_review_attempt(
            db,
            task,
            False,
            review_error,
            reviewer,
            client=client,
            session_id=review_session_id,
            run_id=review_run.id,
            run_error=review_error,
        )
        _record_orchestration_audit_event(
            action="orchestration_review_decision",
            user=user,
            task=task,
            session_id=review_session_id,
            run_id=review_run.id,
            metadata={
                "approved": False,
                "reviewer": task.reviewer_agent_type,
                "reason_code": REVIEWER_FAILED,
                "feedback_present": True,
            },
        )
    else:
        review_decision_for_promotion = review_decision
        review_run_for_promotion = review_run
        task = await _apply_review_attempt(
            db,
            task,
            review_decision.approved,
            review_decision.feedback,
            reviewer,
            client=client,
            session_id=review_session_id,
            run_id=review_run.id,
            token_usage=review_result.get("usage", {}),
        )
        _record_orchestration_audit_event(
            action="orchestration_review_decision",
            user=user,
            task=task,
            session_id=review_session_id,
            run_id=review_run.id,
            metadata={
                "approved": review_decision.approved,
                "reviewer": task.reviewer_agent_type,
                "reason_code": "reviewer_approved" if review_decision.approved else "reviewer_rejected",
                "feedback_present": bool(review_decision.feedback),
            },
        )
    if task.status == TaskStatus.COMPLETE:
        _record_orchestration_audit_event(
            action="orchestration_task_finalized",
            user=user,
            task=task,
            session_id=review_session_id or session_id,
            metadata={"reason_code": "review_approved"},
        )
    elif task.status == TaskStatus.IN_PROGRESS:
        _record_orchestration_audit_event(
            action="orchestration_task_requeued",
            user=user,
            task=task,
            session_id=review_session_id or session_id,
            metadata={"reason_code": "review_rejected_retry"},
        )
    elif task.status == TaskStatus.TRIAGE:
        _record_orchestration_audit_event(
            action="orchestration_task_triaged",
            user=user,
            task=task,
            session_id=review_session_id or session_id,
            metadata={"reason_code": "review_rejected_max_attempts"},
        )
    return task, review_decision_for_promotion, review_run_for_promotion


@router.post(
    "/tasks/{task_id}/run",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def dispatch_run(
    task_id: int,
    payload: RunDispatchRequest,
    user: User = Depends(get_request_user),
    canonical_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Dispatch a task run to an ACP agent.

    CWD resolution: explicit cwd > workspace root_path > "."
    Workspace MCP servers and env_vars are merged into the session.
    """
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    task = await _run_sync(lambda: db.get_task(task_id))
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    # Check dependency
    dep_ready = await _run_sync(lambda: db.check_dependency_ready(task_id))
    if not dep_ready:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Task dependency {task.dependency_id} is not complete",
        )

    if await _run_sync(lambda: db.has_running_run(task_id)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Task already has a running run",
        )

    # --- CWD resolution: explicit > workspace root > "." ---
    project = await _run_sync(lambda: db.get_project(task.project_id))
    workspace = None
    if project and project.workspace_id:
        workspace = await _run_sync(lambda: db.get_workspace(project.workspace_id))

    effective_cwd = _resolve_dispatch_cwd(
        payload.cwd,
        workspace_root=workspace.root_path if workspace else None,
    )

    # Gather workspace MCP servers for injection
    workspace_mcp_servers: list[dict[str, Any]] = []
    if workspace:
        workspace_mcp_servers = await _run_sync(lambda: db.list_workspace_mcp_servers(workspace.id))

    # Convert workspace MCP servers to create_session format
    mcp_servers_param: list[dict[str, Any]] | None = None
    if workspace_mcp_servers:
        mcp_servers_param = [
            {
                "name": s["server_name"],
                "type": s["server_type"],
                **({"command": s["command"]} if s.get("command") else {}),
                **({"args": s["args"]} if s.get("args") else {}),
                **({"env": s["env"]} if s.get("env") else {}),
                **({"url": s["url"]} if s.get("url") else {}),
            }
            for s in workspace_mcp_servers
            if s.get("enabled", True)
        ]
    session_env_param = dict(workspace.env_vars) if workspace and workspace.env_vars else None

    # Create ACP session
    session_id: str | None = None
    run = None
    client = None
    admission = None
    previous = task
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import get_runner_client
        from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import SessionQuotaExceeded
        from tldw_Server_API.app.services.admin_acp_sessions_service import get_acp_session_store

        # Quota check
        store = await get_acp_session_store()
        quota_error = await store.check_session_quota(_user_id_int(user))
        if quota_error:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=quota_error,
            )

        admission = asyncio.create_task(
            _run_sync(lambda: db.begin_dispatch(task_id, agent_type=payload.agent_type, expected_task=previous))
        )
        task, run = await asyncio.shield(admission)
        agent_type = run.agent_type

        async with _dispatch_heartbeat(db, run.id):
            client = await get_runner_client()
            session_id = await client.create_session(
                effective_cwd,
                mcp_servers=mcp_servers_param,
                agent_type=agent_type,
                user_id=user.id,
                session_env=session_env_param,
            )
            # Keep the run provisional until the active-session slot is granted.
            try:
                await store.register_session(
                    session_id=session_id,
                    user_id=_user_id_int(user),
                    agent_type=agent_type or "custom",
                    name=f"orchestration-task-{task_id}",
                    cwd=effective_cwd,
                    enforce_quota=True,
                )
            except SessionQuotaExceeded as exc:
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail=exc.detail) from exc
            except HTTPException:
                raise
            except Exception:
                logger.warning("Failed to register orchestration ACP session")

            try:
                run = await _run_sync(lambda: db.update_run_session_id(run.id, session_id))
            except (InvalidTransitionError, OrchestrationNotFoundError):
                await _close_acp_session_safely(client, session_id)
                raise

    except asyncio.CancelledError:
        # The SQLite write may have committed while the awaiting request was cancelled.
        try:
            if admission is not None and run is None:
                _, run = await admission
            if run is not None:
                await _finish_failed_dispatch(db, user, run.id, session_id, SESSION_CREATE_CANCELLED)
        except (OrchestrationNotFoundError, InvalidTransitionError):
            pass
        finally:
            await _close_acp_session_safely(client, session_id)
        raise
    except HTTPException as exc:
        if run is not None and exc.status_code in (status.HTTP_403_FORBIDDEN, status.HTTP_429_TOO_MANY_REQUESTS):
            try:
                await _close_acp_session_safely(client, session_id, registered=False)
            finally:
                await _run_sync(lambda: db.release_dispatch_claim(run.id, previous))
        elif run is not None:
            await _close_acp_session_safely(client, session_id)
            await _finish_failed_dispatch(db, user, run.id, session_id, SESSION_CREATE_FAILED)
        raise
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OrchestrationConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        status_code = status.HTTP_409_CONFLICT if "running run" in str(exc) else status.HTTP_400_BAD_REQUEST
        detail = "Task already has a running run" if status_code == status.HTTP_409_CONFLICT else str(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except Exception as exc:
        logger.exception("Failed to create ACP session")
        await _close_acp_session_safely(client, session_id)
        if run is not None:
            await _finish_failed_dispatch(db, user, run.id, session_id, SESSION_CREATE_FAILED)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to create ACP session",
        ) from exc
    _record_orchestration_audit_event(
        action="orchestration_dispatch_started",
        user=user,
        task=task,
        session_id=session_id,
        run_id=run.id,
    )

    # Send initial prompt with task description and required completion contract
    prompt_text = _build_dispatch_prompt(task)
    try:
        async with _dispatch_heartbeat(db, run.id):
            result = await _prompt_with_history(
                client,
                session_id,
                [{"role": "user", "content": prompt_text}],
            )

    except asyncio.CancelledError:
        try:
            await _finish_failed_dispatch(db, user, run.id, session_id, PROMPT_CANCELLED)
        finally:
            await _close_acp_session_safely(client, session_id)
        raise
    except Exception as exc:
        logger.exception("ACP prompt failed")
        try:
            await _finish_failed_dispatch(db, user, run.id, session_id, PROMPT_FAILED)
        finally:
            await _close_acp_session_safely(client, session_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ACP prompt failed",
        ) from exc

    try:
        completion_signal = validate_task_completion_signal(result)
    except CompletionSignalValidationError as exc:
        logger.warning("ACP completion signal invalid for task {} run {}: {}", task_id, run.id, exc)
        try:
            await _finish_failed_dispatch(
                db, user, run.id, session_id, COMPLETION_SIGNAL_INVALID, completion_signal_reason=exc.reason
            )
        finally:
            await _close_acp_session_safely(client, session_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ACP completion signal invalid",
        ) from exc

    handoff = asyncio.create_task(
        _run_sync(
            lambda: db.advance_dispatch(
                run.id, result_summary=completion_signal.summary, token_usage=result.get("usage", {})
            )
        )
    )
    try:
        task, review_run = await asyncio.shield(handoff)
    except asyncio.CancelledError:
        # The executor may already have committed the next claim.
        try:
            _, reserved = await handoff
            if reserved is not None:
                await _run_sync(lambda: db.fail_run(reserved.id, error=REVIEWER_CANCELLED))
        except (OrchestrationNotFoundError, InvalidTransitionError):
            pass
        raise
    except OrchestrationConflictError as exc:
        await _close_acp_session_safely(client, session_id)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    _record_orchestration_audit_event(
        action="orchestration_task_completed",
        user=user,
        task=task,
        session_id=session_id,
        run_id=run.id,
        metadata={
            "completion_status": completion_signal.status,
            "artifact_count": len(completion_signal.artifacts),
        },
    )
    artifact_promotion_result: ACPArtifactPromotionResult | None = None
    review_decision_for_promotion = None
    review_run_for_promotion = None
    if review_run is not None:
        task, review_decision_for_promotion, review_run_for_promotion = await _run_automated_review(
            db=db,
            user=user,
            task=task,
            task_id=task_id,
            session_id=session_id,
            review_run=review_run,
            client=client,
            store=store,
            effective_cwd=effective_cwd,
            mcp_servers_param=mcp_servers_param,
            session_env_param=session_env_param,
            completion_summary=completion_signal.summary,
        )
    else:
        _record_orchestration_audit_event(
            action="orchestration_task_finalized",
            user=user,
            task=task,
            session_id=session_id,
            metadata={"reason_code": "no_reviewer"},
        )

    if completion_signal.artifacts:
        if not isinstance(canonical_db, CharactersRAGDB):
            logger.warning(
                "Skipping ACP artifact promotion for task {} because the workspace artifact DB is unavailable",
                task_id,
            )
        else:
            try:
                artifact_promotion_result = await _run_sync(
                    lambda: _artifact_promotion.promote_acp_completion_artifacts(
                        canonical_db,
                        task=task,
                        project=project,
                        workspace=workspace,
                        run=run,
                        completion_signal=completion_signal,
                        final_status=task.status,
                        review_decision=review_decision_for_promotion,
                        review_run=review_run_for_promotion,
                    )
                )
            except Exception:
                logger.exception("ACP artifact promotion failed for task {}", task_id)
                artifact_promotion_result = ACPArtifactPromotionResult(
                    errors=[{"artifact_id": "all", "reason": "promotion_failed"}]
                )
            if any(
                (
                    artifact_promotion_result.created_artifact_ids,
                    artifact_promotion_result.updated_artifact_ids,
                    artifact_promotion_result.skipped,
                    artifact_promotion_result.errors,
                )
            ):
                _record_orchestration_audit_event(
                    action="orchestration_artifact_promotion",
                    user=user,
                    task=task,
                    session_id=session_id,
                    run_id=run.id,
                    metadata=artifact_promotion_result.to_dict(),
                )

    # Refetch task to get post-transition status
    updated_task = await _run_sync(lambda: db.get_task(task_id))
    return {
        "task_id": task_id,
        "run_id": run.id,
        "session_id": session_id,
        "status": updated_task.status.value if updated_task else "unknown",
        "effective_cwd": effective_cwd,
        "artifact_promotion": artifact_promotion_result.to_dict() if artifact_promotion_result else None,
    }


# ---------------------------------------------------------------------------
# Review gate
# ---------------------------------------------------------------------------


@router.post(
    "/tasks/{task_id}/review",
    response_model=TaskResponse,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def submit_review(
    task_id: int,
    payload: ReviewRequest,
    user: User = Depends(get_request_user),
) -> TaskResponse:
    """Submit a review result for a task.

    Approved -> complete. Rejected -> back to in_progress or triage (after max attempts).
    """
    db = _db_factory.get_orchestration_db(_user_id_int(user))
    task = await _run_sync(lambda: db.get_task(task_id))
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status != TaskStatus.REVIEW:
        raise HTTPException(status_code=400, detail=f"Task {task_id} is not in review status")
    try:
        updated = await _apply_review_attempt(db, task, payload.approved, payload.feedback, "manual")
        _record_orchestration_audit_event(
            action="orchestration_review_decision",
            user=user,
            task=updated,
            metadata={
                "approved": payload.approved,
                "reviewer": "manual",
                "reason_code": "manual_review",
                "feedback_present": bool(payload.feedback),
            },
        )
        if updated.status == TaskStatus.COMPLETE:
            _record_orchestration_audit_event(
                action="orchestration_task_finalized",
                user=user,
                task=updated,
                metadata={"reason_code": "manual_review_approved"},
            )
        elif updated.status == TaskStatus.IN_PROGRESS:
            _record_orchestration_audit_event(
                action="orchestration_task_requeued",
                user=user,
                task=updated,
                metadata={"reason_code": "manual_review_rejected_retry"},
            )
        elif updated.status == TaskStatus.TRIAGE:
            _record_orchestration_audit_event(
                action="orchestration_task_triaged",
                user=user,
                task=updated,
                metadata={"reason_code": "manual_review_rejected_max_attempts"},
            )
    except OrchestrationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (InvalidTransitionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reviews = await _run_sync(lambda: db.list_reviews(task_id))
    d = updated.to_dict()
    d["reviews"] = reviews
    return TaskResponse(**d)


# ---------------------------------------------------------------------------
# Horizon 3: Async Subagent Fleets & Supervisor Mailbox (A12-A14)
# ---------------------------------------------------------------------------

from tldw_Server_API.app.core.Agent_Orchestration.fleet_supervisor_service import (
    FleetPolicyError,
    FleetSupervisorService,
)
from tldw_Server_API.app.core.Workspaces.subagent_worktree_service import (
    SubagentWorktreeService,
    WorktreeConflictError,
)


class FleetSpawnChildRequest(BaseModel):
    label: str = Field(default="", max_length=200)
    child_session_id: str | None = None
    parent_child_id: str | None = None
    workspace_id: str | None = None
    use_worktree: bool = False
    budget_tokens: int | None = Field(default=None, ge=1)
    max_concurrent_children: int = Field(default=4, ge=1, le=32)
    shared_fleet_budget: int | None = Field(default=None, ge=1)


class FleetChildCancelRequest(BaseModel):
    reason: str = Field(default="cancelled_by_user", max_length=500)


class FleetChildDirectiveRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=16000)


class FleetChildCompleteRequest(BaseModel):
    status: Literal["completed", "failed", "cancelled"] = "completed"
    result_summary: str = Field(default="", max_length=8000)
    used_tokens: int | None = Field(default=None, ge=0)


@router.post(
    "/fleets/{parent_session_id}/children",
    status_code=201,
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def spawn_fleet_child(
    parent_session_id: str,
    payload: FleetSpawnChildRequest,
    user: User = Depends(get_request_user),
    canonical_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Spawn an isolated child subagent run with optional survivor Git worktree."""
    uid = _user_id_int(user)
    db = _db_factory.get_orchestration_db(uid)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=db)
    worktree_info: dict[str, Any] | None = None
    worktree_root_raw: str | None = None
    resolved_child_session = payload.child_session_id

    if payload.use_worktree:
        if not payload.workspace_id:
            raise HTTPException(
                status_code=400,
                detail={"code": "workspace_id_required", "message": "workspace_id is required when use_worktree is true."},
            )
        # Some adapters already expose the store interface directly.
        ws_store = cast("WorkspaceStore", getattr(canonical_db, "workspace_store", canonical_db))
        ws = ws_store.get_workspace(payload.workspace_id)
        if not ws:
            raise HTTPException(status_code=404, detail="Workspace not found")
        if bool(ws.get("native_chat_admission_closed")) or bool(ws.get("deleted")):
            raise HTTPException(
                status_code=409,
                detail={"code": "workspace_closing", "message": "Workspace is closing."},
            )
        root = ws_store.get_workspace_primary_root(payload.workspace_id)
        root_raw = str((root or {}).get("absolute_root") or (root or {}).get("host_path") or "").strip()
        if not root_raw:
            raise HTTPException(
                status_code=409,
                detail={"code": "workspace_no_root", "message": "Workspace has no primary root for worktree creation."},
            )
        import uuid as _uuid

        resolved_child_session = resolved_child_session or f"acp_child_{_uuid.uuid4().hex[:14]}"
        wt_svc = SubagentWorktreeService(user_id=uid, orchestration_db=db)
        try:
            worktree_info = await _run_sync(
                lambda: wt_svc.create_worktree(
                    workspace_id=payload.workspace_id,
                    repo_root=root_raw,
                    parent_session_id=parent_session_id,
                    child_session_id=resolved_child_session,
                )
            )
            worktree_root_raw = root_raw
        except WorktreeConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": exc.code, "message": exc.message},
            ) from exc

    async def _cleanup_orphan_worktree() -> None:
        if not worktree_info or not worktree_root_raw or not payload.workspace_id:
            return
        wt_id = str(worktree_info.get("worktree_id") or "").strip()
        if not wt_id:
            return
        cleanup_svc = SubagentWorktreeService(user_id=uid, orchestration_db=db)
        try:
            await _run_sync(
                lambda: cleanup_svc.discard_worktree(
                    worktree_id=wt_id,
                    repo_root=worktree_root_raw,
                    workspace_id=payload.workspace_id,
                )
            )
        except Exception as cleanup_exc:
            logger.warning("Failed to clean up orphaned fleet worktree {}: {}", wt_id, cleanup_exc)

    try:
        child = await _run_sync(
            lambda: svc.spawn_child(
                parent_session_id=parent_session_id,
                label=payload.label,
                child_session_id=resolved_child_session,
                worktree_id=(worktree_info or {}).get("worktree_id"),
                parent_child_id=payload.parent_child_id,
                budget_tokens=payload.budget_tokens,
                max_concurrent_children=payload.max_concurrent_children,
                shared_fleet_budget=payload.shared_fleet_budget,
            )
        )
    except FleetPolicyError as exc:
        await _cleanup_orphan_worktree()
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
    except Exception:
        await _cleanup_orphan_worktree()
        raise
    return {"child": child, "worktree": worktree_info}


@router.get(
    "/fleets/{parent_session_id}/children",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.read"))
    ],
)
async def list_fleet_children(
    parent_session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    return await _run_sync(lambda: svc.list_children(parent_session_id=parent_session_id))


@router.post(
    "/fleets/{parent_session_id}/children/{child_id}/cancel",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def cancel_fleet_child(
    parent_session_id: str,
    child_id: str,
    payload: FleetChildCancelRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    try:
        child, mailbox_entry, created = await _run_sync(
            lambda: svc.cancel_child(
                parent_session_id=parent_session_id,
                child_id=child_id,
                reason=payload.reason,
            )
        )
    except FleetPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
    if created:
        await svc.publish_supervisor_wake(parent_session_id=parent_session_id, mailbox_entry=mailbox_entry)
    return {"child": child, "mailbox_entry": mailbox_entry, "wake_created": created}


@router.post(
    "/fleets/{parent_session_id}/children/{child_id}/steer",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def steer_fleet_child(
    parent_session_id: str,
    child_id: str,
    payload: FleetChildDirectiveRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    try:
        return await _run_sync(
            lambda: svc.steer_child(
                parent_session_id=parent_session_id,
                child_id=child_id,
                content=payload.content,
                mode="steer",
            )
        )
    except FleetPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc


@router.post(
    "/fleets/{parent_session_id}/children/{child_id}/follow-up",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def follow_up_fleet_child(
    parent_session_id: str,
    child_id: str,
    payload: FleetChildDirectiveRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    try:
        return await _run_sync(
            lambda: svc.steer_child(
                parent_session_id=parent_session_id,
                child_id=child_id,
                content=payload.content,
                mode="redirect",
            )
        )
    except FleetPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc


@router.post(
    "/fleets/{parent_session_id}/children/{child_id}/complete",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def complete_fleet_child(
    parent_session_id: str,
    child_id: str,
    payload: FleetChildCompleteRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    try:
        child, mailbox_entry, created = await _run_sync(
            lambda: svc.complete_child(
                parent_session_id=parent_session_id,
                child_id=child_id,
                status=payload.status,
                result_summary=payload.result_summary,
                used_tokens=payload.used_tokens,
            )
        )
    except FleetPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
    if created:
        await svc.publish_supervisor_wake(parent_session_id=parent_session_id, mailbox_entry=mailbox_entry)
    return {"child": child, "mailbox_entry": mailbox_entry, "wake_created": created}


@router.get(
    "/fleets/{parent_session_id}/mailbox",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.read"))
    ],
)
async def list_fleet_mailbox(
    parent_session_id: str,
    include_acked: bool = Query(default=False),
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    items = await _run_sync(
        lambda: svc.list_mailbox(parent_session_id=parent_session_id, include_acked=include_acked)
    )
    return {"parent_session_id": parent_session_id, "messages": items}


@router.post(
    "/fleets/{parent_session_id}/mailbox/{message_id}/ack",
    dependencies=[
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="agent_orchestration.tasks.manage"))
    ],
)
async def ack_fleet_mailbox_message(
    parent_session_id: str,
    message_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    uid = _user_id_int(user)
    svc = FleetSupervisorService(user_id=uid, orchestration_db=_db_factory.get_orchestration_db(uid))
    try:
        return await _run_sync(
            lambda: svc.ack_mailbox(parent_session_id=parent_session_id, message_id=message_id)
        )
    except FleetPolicyError as exc:
        raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
