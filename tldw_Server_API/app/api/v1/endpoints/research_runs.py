"""API routes for deep research session lifecycle management."""

from __future__ import annotations

import asyncio
import contextlib
import os

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query
from fastapi.responses import StreamingResponse
from loguru import logger

import tldw_Server_API.app.core.Workflows.research_wait_bridge as _research_wait_bridge
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user, require_expected_user_if_present
from tldw_Server_API.app.api.v1.API_Deps.research_deps import get_research_service
from tldw_Server_API.app.api.v1.schemas.research_runs_schemas import (
    ResearchArtifactResponse,
    ResearchCheckpointPatchApproveRequest,
    ResearchRunCreateRequest,
    ResearchRunDeleteResponse,
    ResearchRunListItemResponse,
    ResearchRunResponse,
    ResearchWorkspaceRunResponse,
)
from tldw_Server_API.app.core.config_sections.server import stream_queue_maxsize
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchCheckpointConflict
from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError
from tldw_Server_API.app.core.Research.artifact_store import ResearchCleanupPending
from tldw_Server_API.app.core.Research.service import ResearchService
from tldw_Server_API.app.core.Research.streaming import (
    diff_stream_events,
    initial_stream_events,
    load_research_stream_state,
    persisted_event_to_stream_event,
    synthetic_terminal_payload,
)
from tldw_Server_API.app.core.Streaming.streams import SSEStream
from tldw_Server_API.app.core.testing import is_test_mode

router = APIRouter(prefix="/research", tags=["research-runs"])
_RESEARCH_STREAM_PAGE_SIZE = 64
_RESEARCH_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _raise_research_http_error(exc: Exception) -> None:
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if isinstance(exc, KeyError):
        raise HTTPException(status_code=404, detail=f"research_not_found:{exc.args[0]}") from None
    raise exc


def _job_manager_for_stream(service: ResearchService) -> object | None:
    factory = getattr(service, "get_job_manager", None)
    if not callable(factory):
        return None
    try:
        return factory()
    except Exception:
        return None


@router.post("/runs", response_model=ResearchRunResponse, summary="Create a deep research run")
async def create_research_run(
    payload: ResearchRunCreateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunResponse:
    try:
        session = await asyncio.to_thread(
            service.create_session,
            owner_user_id=str(current_user.id),
            query=payload.query,
            source_policy=payload.source_policy,
            autonomy_mode=payload.autonomy_mode,
            limits_json=payload.limits_json,
            provider_overrides=payload.provider_overrides,
            chat_handoff=payload.chat_handoff.model_dump() if payload.chat_handoff is not None else None,
            follow_up=payload.follow_up.model_dump() if payload.follow_up is not None else None,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchRunResponse.model_validate(session)


@router.get("/runs", response_model=list[ResearchRunListItemResponse], summary="List deep research runs")
async def list_research_runs(
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, min_length=1),
    session_id: str | None = Query(None, min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> list[ResearchRunListItemResponse]:
    sessions = await asyncio.to_thread(
        service.list_sessions,
        owner_user_id=str(current_user.id),
        limit=limit,
        offset=offset,
        status=status,
        session_id=session_id,
    )
    return [ResearchRunListItemResponse.model_validate(session) for session in sessions]


@router.get(
    "/runs/{session_id}",
    response_model=ResearchWorkspaceRunResponse,
    summary="Get a deep research run",
    dependencies=[Depends(require_expected_user_if_present)],
)
async def get_research_run(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchWorkspaceRunResponse:
    try:
        session = await asyncio.to_thread(
            service.get_session,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchWorkspaceRunResponse.model_validate(session)


@router.delete("/runs/{session_id}", response_model=ResearchRunDeleteResponse, summary="Delete a deep research run")
async def delete_research_run(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunDeleteResponse:
    try:
        deleted = await asyncio.to_thread(
            service.delete_run,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except ResearchCleanupPending:
        raise HTTPException(status_code=503, detail="research_output_cleanup_pending") from None
    except LockAcquisitionError:
        raise HTTPException(status_code=503, detail="research_artifact_store_busy") from None
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchRunDeleteResponse(deleted=bool(deleted))


@router.get(
    "/runs/{session_id}/events/stream",
    summary="Stream live deep research run events",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Server-sent events stream of research run updates",
            "content": {"text/event-stream": {}},
        },
    },
)
async def stream_research_run_events(
    session_id: str = Path(..., min_length=1),
    after_id: int = Query(0, ge=0),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> StreamingResponse:
    owner = str(current_user.id)
    job_manager = await asyncio.to_thread(_job_manager_for_stream, service)
    try:
        initial_state = await asyncio.to_thread(
            load_research_stream_state, service=service, owner_user_id=owner,
            session_id=session_id,
            job_manager=job_manager,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)

    poll_interval = float(os.getenv("RESEARCH_RUNS_SSE_POLL_INTERVAL", "1.0") or "1.0")
    max_duration_s: float | None = None
    try:
        if is_test_mode():
            max_duration_s = float(os.getenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "1.0") or "1.0")
    except (OSError, ValueError, TypeError):
        max_duration_s = 1.0

    stream = SSEStream(
        heartbeat_interval_s=poll_interval,
        heartbeat_mode="data",
        queue_maxsize=stream_queue_maxsize(),
        max_duration_s=max_duration_s,
        labels={"component": "research", "endpoint": "research_run_events_sse"},
    )

    async def _produce_events() -> None:
        state = initial_state
        list_run_events_after = getattr(service, "list_run_events_after", None)
        if not callable(list_run_events_after):
            for event in initial_stream_events(state):
                await stream.send_event(event.event, event.data, event_id=event.event_id)
            if state.snapshot.run.status in _RESEARCH_TERMINAL_STATUSES:
                return

            while True:
                await asyncio.sleep(poll_interval)
                current = await asyncio.to_thread(
                    load_research_stream_state, service=service, owner_user_id=owner,
                    session_id=session_id, job_manager=job_manager,
                )

                for event in diff_stream_events(previous=state, current=current):
                    await stream.send_event(event.event, event.data, event_id=event.event_id)
                state = current
                if state.snapshot.run.status in _RESEARCH_TERMINAL_STATUSES:
                    return

        snapshot_event = initial_stream_events(state)[0]
        await stream.send_event(
            snapshot_event.event,
            snapshot_event.data,
            event_id=snapshot_event.event_id,
        )

        cursor = int(after_id)
        replay_through = state.snapshot.latest_event_id
        sent_terminal = False

        while True:
            rows = await asyncio.to_thread(
                list_run_events_after, owner_user_id=owner, session_id=session_id,
                after_id=cursor, limit=_RESEARCH_STREAM_PAGE_SIZE,
            )
            # Reuse the snapshot while draining known history. At the live boundary
            # refresh status, or bind checkpoints to their latest committed proposals.
            if not rows or rows[-1].id >= state.snapshot.latest_event_id or any(
                row.event_type == "checkpoint" for row in rows
            ):
                state = await asyncio.to_thread(
                    load_research_stream_state, service=service, owner_user_id=owner,
                    session_id=session_id, job_manager=job_manager,
                )
            for row in rows:
                replayed = row.id <= replay_through
                event = persisted_event_to_stream_event(
                    row, replayed=replayed, checkpoint=state.snapshot.checkpoint,
                )
                await stream.send_event(event.event, event.data, event_id=event.event_id)
                cursor = row.id
                if row.event_type == "terminal":
                    sent_terminal = True
                    if not replayed:
                        return

            snapshot = state.snapshot
            if snapshot.run.status in _RESEARCH_TERMINAL_STATUSES and snapshot.latest_event_id <= cursor:
                if not sent_terminal:
                    await stream.send_event(
                        "terminal", synthetic_terminal_payload(snapshot),
                        event_id=str(snapshot.latest_event_id) if snapshot.latest_event_id > 0 else None,
                    )
                return
            # A full page has more history to drain. Waiting on the bounded SSE queue
            # above carries transport backpressure through to the next SQLite read.
            if len(rows) < _RESEARCH_STREAM_PAGE_SIZE:
                await asyncio.sleep(poll_interval)

    async def _producer() -> None:
        try:
            await _produce_events()
        except Exception as exc:
            # This task owns the open HTTP stream. Keep storage and Jobs details off the wire.
            logger.warning("Research run stream producer failed ({})", type(exc).__name__)
            await stream.error("research_stream_error", "Research run updates could not be read.", close=True)
        else:
            await stream.done()

    async def _gen():
        producer = asyncio.create_task(_producer(), name="research_run_events_producer")
        try:
            async for line in stream.iter_sse():
                yield line
        finally:
            if not producer.done():
                producer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await producer

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/runs/{session_id}/pause", response_model=ResearchRunResponse, summary="Pause a deep research run")
async def pause_research_run(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunResponse:
    try:
        session = await asyncio.to_thread(
            service.pause_run,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchRunResponse.model_validate(session)


@router.post("/runs/{session_id}/resume", response_model=ResearchRunResponse, summary="Resume a deep research run")
async def resume_research_run(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunResponse:
    try:
        session = await asyncio.to_thread(
            service.resume_run,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchRunResponse.model_validate(session)


@router.post("/runs/{session_id}/cancel", response_model=ResearchRunResponse, summary="Cancel a deep research run")
async def cancel_research_run(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunResponse:
    try:
        session = await asyncio.to_thread(
            service.cancel_run,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchRunResponse.model_validate(session)


@router.get(
    "/runs/{session_id}/bundle",
    summary="Get the final deep research bundle",
    dependencies=[Depends(require_expected_user_if_present)],
)
async def get_research_bundle(
    session_id: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> dict:
    try:
        return await asyncio.to_thread(
            service.get_bundle,
            owner_user_id=str(current_user.id),
            session_id=session_id,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)


@router.get(
    "/runs/{session_id}/artifacts/{artifact_name}",
    response_model=ResearchArtifactResponse,
    summary="Get an allowlisted deep research artifact",
)
async def get_research_artifact(
    session_id: str = Path(..., min_length=1),
    artifact_name: str = Path(..., min_length=1),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchArtifactResponse:
    try:
        artifact = await asyncio.to_thread(
            service.get_artifact,
            owner_user_id=str(current_user.id),
            session_id=session_id,
            artifact_name=artifact_name,
        )
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    return ResearchArtifactResponse.model_validate(artifact)


@router.post(
    "/runs/{session_id}/checkpoints/{checkpoint_id}/patch-and-approve",
    response_model=ResearchRunResponse,
    summary="Patch and approve a deep research checkpoint",
    description=(
        "Repeat the same approval to recover its phase job while that decision remains current. "
        "A different patch or an obsolete decision returns a conflict."
    ),
    responses={409: {"description": "The checkpoint is no longer current or already has a different decision."}},
)
async def patch_and_approve_research_checkpoint(
    session_id: str = Path(..., min_length=1),
    checkpoint_id: str = Path(..., min_length=1),
    payload: ResearchCheckpointPatchApproveRequest = Body(default_factory=ResearchCheckpointPatchApproveRequest),
    current_user: User = Depends(get_request_user),
    service: ResearchService = Depends(get_research_service),
) -> ResearchRunResponse:
    try:
        session = await asyncio.to_thread(
            service.approve_checkpoint,
            owner_user_id=str(current_user.id),
            session_id=session_id,
            checkpoint_id=checkpoint_id,
            patch_payload=payload.patch_payload,
        )
    except LockAcquisitionError:
        raise HTTPException(status_code=503, detail="research_artifact_store_busy") from None
    except ResearchCheckpointConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except (KeyError, ValueError) as exc:
        _raise_research_http_error(exc)
    with contextlib.suppress(Exception):
        await _research_wait_bridge.resume_workflows_waiting_on_research_checkpoint(
            research_run_id=session_id, checkpoint_id=checkpoint_id, owner_user_id=str(current_user.id),
            tenant_id=str(getattr(current_user, "tenant_id", None) or "").strip() or "default",
        )
    return ResearchRunResponse.model_validate(session)
