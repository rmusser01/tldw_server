"""Chat loop endpoints for run start, replay, and approval/cancel actions."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.schemas.chat_loop_schemas import (
    ChatLoopActionResponse,
    ChatLoopApprovalDecisionRequest,
    ChatLoopEventsResponse,
    ChatLoopStartRequest,
    ChatLoopStartResponse,
)
from tldw_Server_API.app.core.DB_Management.chat_loop_db import ChatLoopStore

router = APIRouter()


def _not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="run not found")


@router.post("/chat/loop/start", response_model=ChatLoopStartResponse)
def start_chat_loop_run(
    payload: ChatLoopStartRequest,
    current_user: User = Depends(get_request_user),
) -> ChatLoopStartResponse:
    user_id = str(current_user.id)
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    ChatLoopStore(user_id).append(
        run_id,
        "run_started",
        {
            "user_id": user_id,
            "messages_count": len(payload.messages),
        },
    )
    return ChatLoopStartResponse(run_id=run_id)


@router.get("/chat/loop/{run_id}/events", response_model=ChatLoopEventsResponse)
def list_chat_loop_events(
    run_id: str,
    after_seq: int = Query(0, ge=0),
    _current_user: User = Depends(get_request_user),
) -> ChatLoopEventsResponse:
    """Return up to 200 retained events. Continue with the last sequence as after_seq."""
    events = ChatLoopStore(str(_current_user.id)).list_after(run_id, after_seq)
    if events is None:
        raise _not_found()
    return ChatLoopEventsResponse(run_id=run_id, events=events)


@router.post("/chat/loop/{run_id}/approve", response_model=ChatLoopActionResponse)
def approve_chat_loop_call(
    run_id: str,
    payload: ChatLoopApprovalDecisionRequest,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    record = ChatLoopStore(str(_current_user.id)).append(
        run_id,
        "approval_resolved",
        {"approval_id": payload.approval_id, "decision": "approve"},
    )
    if record is None:
        raise _not_found()
    return ChatLoopActionResponse(ok=True)


@router.post("/chat/loop/{run_id}/reject", response_model=ChatLoopActionResponse)
def reject_chat_loop_call(
    run_id: str,
    payload: ChatLoopApprovalDecisionRequest,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    record = ChatLoopStore(str(_current_user.id)).append(
        run_id,
        "approval_resolved",
        {"approval_id": payload.approval_id, "decision": "reject"},
    )
    if record is None:
        raise _not_found()
    return ChatLoopActionResponse(ok=True)


@router.post("/chat/loop/{run_id}/cancel", response_model=ChatLoopActionResponse)
def cancel_chat_loop_run(
    run_id: str,
    _current_user: User = Depends(get_request_user),
) -> ChatLoopActionResponse:
    record = ChatLoopStore(str(_current_user.id)).append(run_id, "run_cancelled", {})
    if record is None:
        raise _not_found()
    return ChatLoopActionResponse(ok=True)
