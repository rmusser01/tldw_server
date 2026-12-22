"""Slash-command macro dispatch and completion responses."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi.responses import JSONResponse, StreamingResponse

from tldw_Server_API.app.core.Chat import command_router
from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core.Chat_Macros.acp_adapter import (
    capture_source_cut_for_admission,
    normalize_admission_acp_session_id,
)
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import build_macro_context_snapshot
from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroStorageError
from tldw_Server_API.app.core.Chat_Macros.jobs import enqueue_chat_macro_run_job
from tldw_Server_API.app.core.Chat_Macros.parser import (
    enforce_background_execution,
    parse_macro_args_with_presence,
)
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.Chat_Macros.service import ChatMacroCatalogItem, ChatMacrosService
from tldw_Server_API.app.core.Chat_Macros.settings import resolve_retention_intent
from tldw_Server_API.app.core.Chat_Macros.storage import ChatMacroStorage
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.LLM_Calls.sse import sse_done, sse_text


class _ChatMacroJobsUnavailableError(RuntimeError):
    """Raised when a macro run cannot be dispatched because Jobs is unavailable."""


def _find_enabled_chat_macro(
    service: ChatMacrosService,
    command: str,
) -> ChatMacroCatalogItem | None:
    """Return the enabled macro bound to a slash command, if one exists."""
    normalized = str(command or "").strip().lower()
    if not normalized:
        return None
    return next(
        (item for item in service.list_macros() if item.enabled and item.command == normalized),
        None,
    )


def _build_chat_macro_service(
    *,
    user_id: int | str | None,
    chat_db: CharactersRAGDB,
    user_base_dir: Any,
) -> ChatMacrosService | None:
    """Build the current user's macro service when durable context is available."""
    if user_id is None or user_base_dir is None:
        return None
    repository = ChatMacroRepository(chat_db)
    repository.ensure_ready()
    return ChatMacrosService(
        user_id=str(user_id),
        storage=ChatMacroStorage(user_base_dir),
        repository=repository,
        core_commands=command_router.reserved_core_command_names(),
    )


def _chat_macro_completion_payload(
    *,
    request_data: ChatCompletionRequest,
    model: str | None,
    content: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-compatible completion carrying chat macro metadata."""
    return {
        "id": f"chatmacro-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model or request_data.model or "chat-macro",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "metadata": {"chat_macro": metadata},
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "tldw_conversation_id": request_data.conversation_id,
    }


def _chat_macro_completion_response(
    request_data: ChatCompletionRequest,
    payload: dict[str, Any],
) -> JSONResponse | StreamingResponse:
    """Return JSON or OpenAI-compatible SSE according to the request stream flag."""
    if not request_data.stream:
        return JSONResponse(content=payload)
    message = payload["choices"][0]["message"]
    first_chunk = {
        "id": payload["id"],
        "object": "chat.completion.chunk",
        "created": payload["created"],
        "model": payload["model"],
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": message["content"],
                    "metadata": message["metadata"],
                },
                "finish_reason": None,
            }
        ],
    }
    final_chunk = {
        "id": payload["id"],
        "object": "chat.completion.chunk",
        "created": payload["created"],
        "model": payload["model"],
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    frames = [
        sse_text(json.dumps(first_chunk, separators=(",", ":"))),
        sse_text(json.dumps(final_chunk, separators=(",", ":"))),
        sse_done(),
    ]
    return StreamingResponse(
        iter(frames),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


def _chat_macro_error_payload(
    *,
    request_data: ChatCompletionRequest,
    model: str | None,
    command: str,
    error_code: str,
    public_error: str,
) -> dict[str, Any]:
    """Build a bounded chat-visible failure for a positively identified macro."""
    return _chat_macro_completion_payload(
        request_data=request_data,
        model=model,
        content=f"Could not run /{command}: {public_error}",
        metadata={
            "command": command,
            "status": "error",
            "error_code": error_code,
            "error": public_error,
        },
    )


def _create_chat_macro_run_payload(
    *,
    request_data: ChatCompletionRequest,
    service: ChatMacrosService,
    item: ChatMacroCatalogItem,
    raw_args: str | None,
    selected_provider: str | None,
    selected_model: str | None,
    job_manager: Any | None,
    acp_linked_store: Any | None = None,
    acp_retention_days: int | None = None,
) -> dict[str, Any]:
    """Create and enqueue a durable macro run, returning its status completion."""
    normalized_args, supplied_args = parse_macro_args_with_presence(
        raw_args,
        item.definition.args,
        max_repeated_values=item.definition.execution.max_branches,
    )
    enforce_background_execution(normalized_args)
    normalized_args["mode"] = str(
        normalized_args.get("mode") or item.definition.execution.mode_default
    )
    output_profile = str(normalized_args.get("output_profile") or item.definition.output_profile)
    resolved_profile = service.resolve_output_profile(output_profile)
    normalized_args["output_profile"] = resolved_profile.name
    if job_manager is None:
        raise _ChatMacroJobsUnavailableError("Jobs manager unavailable.")

    user_settings = service.get_settings()
    retention_intent, retention_source = resolve_retention_intent(
        normalized_args,
        supplied_args,
        item.definition,
        bool(user_settings.get("retain_scratch_branches", False)),
    )
    request_metadata = dict(request_data.__pydantic_extra__ or {})
    acp_session_id = normalize_admission_acp_session_id(request_metadata.get("acp_session_id"))
    source_cut, source_cut_error = capture_source_cut_for_admission(
        user_id=service.user_id,
        acp_session_id=acp_session_id,
        acp_linked_store=acp_linked_store,
        retention_days=acp_retention_days,
    )
    snapshot = build_macro_context_snapshot(
        chat_db=None,
        conversation_id=request_data.conversation_id,
        workspace_id=request_metadata.get("workspace_id"),
        acp_session_id=acp_session_id,
        request_messages=request_data.messages,
        model_selection={
            "api_provider": selected_provider or request_data.api_provider,
            "model": selected_model,
        },
        output_profile=resolved_profile.name,
        request_metadata=request_metadata,
        supplied_args=supplied_args,
        retention_intent=retention_intent,
        retention_source=retention_source,
        source_cut=source_cut,
        source_cut_error=source_cut_error,
    )
    run = service.repository.create_run(
        user_id=service.user_id,
        macro_name=item.name,
        macro_command=item.command,
        macro_source=item.source,
        macro_version=item.builtin_version,
        macro_digest=item.digest,
        normalized_args=normalized_args,
        status="pending",
        surface="chat",
        conversation_id=request_data.conversation_id,
        output_profile=resolved_profile.name,
        workspace_id=snapshot.workspace_id,
        acp_session_id=snapshot.acp_session_id,
        context_snapshot=snapshot.model_dump(mode="json"),
        model_selection=snapshot.model_selection,
    )
    try:
        enqueue_chat_macro_run_job(
            macro_run_id=run.run_id,
            user_id=service.user_id,
            macro_digest=item.digest,
            normalized_args=normalized_args,
            job_manager=job_manager,
        )
    except (MacroStorageError, TypeError, ValueError, RuntimeError) as exc:
        service.repository.update_run_status(
            run.run_id,
            status="failed",
            error_code="job_enqueue_failed",
            error_message="Failed to enqueue macro run.",
        )
        raise MacroStorageError("Failed to enqueue macro run.") from exc

    metadata = {
        "run_id": run.run_id,
        "name": item.name,
        "command": item.command,
        "status": run.status,
        "detail_url": f"/api/v1/chat/macros/runs/{run.run_id}",
        "output_profile": run.output_profile,
    }
    return _chat_macro_completion_payload(
        request_data=request_data,
        model=selected_model,
        content=f"Started /{item.command}. Macro run {run.run_id} is pending.",
        metadata=metadata,
    )
