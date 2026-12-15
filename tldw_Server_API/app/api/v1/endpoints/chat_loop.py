"""Chat loop endpoints for run start, replay, and approval/cancel actions."""

from __future__ import annotations

import asyncio
import inspect
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.schemas.chat_loop_schemas import (
    ChatLoopActionResponse,
    ChatLoopApprovalDecision,
    ChatLoopApprovalDecisionRequest,
    ChatLoopEventsResponse,
    ChatLoopStartRequest,
    ChatLoopStartResponse,
)
from tldw_Server_API.app.core.Chat.chat_loop_store import InMemoryChatLoopStore

router = APIRouter()
_store = InMemoryChatLoopStore()
_run_owners: dict[str, str] = {}


def _assert_run_owner(run_id: str, user_id: str) -> None:
    owner = _run_owners.get(run_id)
    if owner is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="run not found")
    if owner != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="run not found")


_TextRunner = Callable[[ChatLoopStartRequest, User], Awaitable[str]]
_CONFLICT: dict[int | str, dict[str, Any]] = {
    409: {"description": "Action conflicts with the requested decision or current run state."}
}


async def _run_text_completion(
    runner: _TextRunner,
    run_id: str,
    payload: ChatLoopStartRequest,
    user: User,
) -> None:
    """Translate the configured completion outcome into terminal replay events."""
    try:
        text = await runner(payload, user)
    except asyncio.CancelledError:
        _store.cancel(run_id)
        raise
    except Exception as exc:  # noqa: BLE001 - a runner can raise arbitrary provider errors after the response
        logger.warning("Chat loop {} failed ({})", run_id, type(exc).__name__)
        _store.finish(run_id, None)
    else:
        _store.finish(run_id, text if isinstance(text, str) else None)


@router.post(
    "/chat/loop/start",
    response_model=ChatLoopStartResponse,
    responses={503: {"description": "No asynchronous chat loop runner is configured."}},
)
async def start_chat_loop_run(
    payload: ChatLoopStartRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_request_user),
) -> ChatLoopStartResponse:
    runner = getattr(request.app.state, "chat_loop_runner", None)
    if not callable(runner) or not (
        inspect.iscoroutinefunction(runner) or inspect.iscoroutinefunction(runner.__call__)
    ):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="chat loop runner unavailable")
    user_id = str(current_user.id)
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    _run_owners[run_id] = user_id
    _store.append(
        run_id,
        "run_started",
        {
            "user_id": user_id,
            "messages_count": len(payload.messages),
        },
    )
    background_tasks.add_task(_run_text_completion, runner, run_id, payload, current_user)
    return ChatLoopStartResponse(run_id=run_id)


@router.get("/chat/loop/{run_id}/events", response_model=ChatLoopEventsResponse)
async def list_chat_loop_events(
    run_id: str,
    after_seq: int = Query(0, ge=0),
    _current_user: User = Depends(get_request_user),
) -> ChatLoopEventsResponse:
    _assert_run_owner(run_id, str(_current_user.id))
    events = _store.list_after(run_id, after_seq)
    return ChatLoopEventsResponse(run_id=run_id, events=events)


def _resolve_approval(
    run_id: str,
    payload: ChatLoopApprovalDecisionRequest,
    decision: ChatLoopApprovalDecision,
) -> ChatLoopActionResponse:
    """Reject mismatched intent, unknown proposals and conflicting retries."""
    if payload.decision != decision or not _store.resolve_approval(run_id, payload.approval_id, decision):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="approval conflicts with run state or action")
    return ChatLoopActionResponse(ok=True)


@router.post("/chat/loop/{run_id}/approve", response_model=ChatLoopActionResponse, responses=_CONFLICT)
async def approve_chat_loop_call(
    run_id: str,
    payload: ChatLoopApprovalDecisionRequest,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    _assert_run_owner(run_id, str(_current_user.id))
    return _resolve_approval(run_id, payload, "approve")


@router.post("/chat/loop/{run_id}/reject", response_model=ChatLoopActionResponse, responses=_CONFLICT)
async def reject_chat_loop_call(
    run_id: str,
    payload: ChatLoopApprovalDecisionRequest,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    _assert_run_owner(run_id, str(_current_user.id))
    return _resolve_approval(run_id, payload, "reject")


@router.post("/chat/loop/{run_id}/cancel", response_model=ChatLoopActionResponse, responses=_CONFLICT)
async def cancel_chat_loop_run(
    run_id: str,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    _assert_run_owner(run_id, str(_current_user.id))
    if not _store.cancel(run_id):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="run already ended")
    return ChatLoopActionResponse(ok=True)
