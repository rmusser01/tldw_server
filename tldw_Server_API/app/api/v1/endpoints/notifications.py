from __future__ import annotations

"""Notifications REST and SSE endpoints for the in-app inbox."""

import asyncio
import contextlib
import os
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Request, status
from fastapi.responses import StreamingResponse
from loguru import logger

import tldw_Server_API.app.core.Reminders.reminders_service as _reminders_service
import tldw_Server_API.app.core.Streaming.streams as _streams
import tldw_Server_API.app.services.reminders_scheduler as _reminders_scheduler
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequirePermission, rbac_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user, open_collections_db
from tldw_Server_API.app.api.v1.schemas.reminders_schemas import (
    NotificationCancelSnoozeResponse,
    NotificationDismissResponse,
    NotificationKind,
    NotificationPreferencesResponse,
    NotificationPreferencesUpdateRequest,
    NotificationResponse,
    NotificationsListResponse,
    NotificationsMarkReadRequest,
    NotificationsMarkReadResponse,
    NotificationSnoozeRequest,
    NotificationSnoozeResponse,
    NotificationsUnreadCountResponse,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.AuthNZ import interactive_session
from tldw_Server_API.app.core.AuthNZ.permissions import NOTIFICATIONS_CONTROL, NOTIFICATIONS_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.sign_in_alert import (
    NEW_SIGN_IN_KIND,
    caller_may_silence,
    new_sign_in_protected_http_exception,
    split_silenceable,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    ConstraintViolationError,
    DatabaseError,
    NotSupportedError,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, UserNotificationRow
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Reminders.reminders_service import (
    NotificationSnoozeMatch,
)

router = APIRouter(prefix="/notifications", tags=["notifications"])

_NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    ImportError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


async def _reconcile_snooze_task_best_effort(*, task_id: str, user_id: int) -> None:
    try:
        await _reminders_scheduler.get_reminders_scheduler().reconcile_task(task_id=task_id, user_id=user_id)
    except _NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS:
        logger.warning("notifications snooze reconcile_task failed")


async def _unschedule_snooze_task_best_effort(*, task_id: str) -> None:
    try:
        await _reminders_scheduler.get_reminders_scheduler().unschedule_task(task_id=task_id)
    except _NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS:
        logger.warning("notifications snooze unschedule_task failed")


def _notification_to_response(
    row: UserNotificationRow,
    *,
    snooze_until: str | None = None,
) -> NotificationResponse:
    return NotificationResponse(
        id=row.id,
        user_id=row.user_id,
        kind=row.kind,  # type: ignore[arg-type]
        title=row.title,
        message=row.message,
        severity=row.severity,
        source_task_id=row.source_task_id,
        source_task_run_id=row.source_task_run_id,
        source_job_id=row.source_job_id,
        source_domain=row.source_domain,
        source_job_type=row.source_job_type,
        link_type=row.link_type,
        link_id=row.link_id,
        link_url=row.link_url,
        dedupe_key=row.dedupe_key,
        retention_until=row.retention_until,
        archived_at=row.archived_at,
        created_at=row.created_at,
        read_at=row.read_at,
        dismissed_at=row.dismissed_at,
        snooze_until=snooze_until,
    )


_NOTIFICATIONS_STREAM_MAX_CONSECUTIVE_ERRORS = 3


def _stream_int_env(key: str, default: int, *, min_value: int, max_value: int) -> int:
    raw = os.getenv(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(min_value, min(max_value, value))


def _stream_float_env(key: str, default: float, *, min_value: float) -> float:
    raw = os.getenv(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return max(min_value, value)


def _resolve_stream_cursor(*, after: int, last_event_id: str | None) -> int:
    raw = (last_event_id or "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="invalid_last_event_id",
            ) from exc
    return max(0, int(after))


def _notification_stream_payload(row: UserNotificationRow) -> dict:
    return {
        "event_id": row.id,
        "notification_id": row.id,
        "kind": row.kind,
        "created_at": row.created_at,
        "title": row.title,
        "message": row.message,
        "severity": row.severity,
        "link_type": row.link_type,
        "link_id": row.link_id,
        "link_url": row.link_url,
        "source_job_id": row.source_job_id,
        "source_domain": row.source_domain,
        "source_job_type": row.source_job_type,
    }


async def _require_may_silence(
    request: Request, principal: AuthPrincipal, db: CollectionsDatabase, notification_id: int
) -> None:
    """403 unless the caller may silence this notification (only new-sign-in alerts are restricted)."""
    alerts = db.list_user_notifications_of_kind(NEW_SIGN_IN_KIND, [notification_id])
    if alerts:
        caller = await interactive_session.resolve_current_session_id(request, principal)
        if not caller_may_silence(alerts[0], caller):
            raise new_sign_in_protected_http_exception()


@router.get(
    "",
    response_model=NotificationsListResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.read"))],
)
async def list_notifications(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    include_archived: bool = Query(False),
    only_snoozed: bool = Query(False),
    kind: NotificationKind | None = Query(None),
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal=Depends(RequirePermission(NOTIFICATIONS_READ)),  # noqa: B008
) -> NotificationsListResponse:
    """List notifications for the authenticated user."""

    rows: list[UserNotificationRow]
    total: int
    snooze_matches: dict[int, NotificationSnoozeMatch] = {}
    service = _reminders_service.RemindersService(user_id=db.user_id, collections_db=db)
    if only_snoozed:
        rows, snooze_matches, total = await asyncio.to_thread(
            service.list_snoozed_notifications, limit=limit, offset=offset
        )
    else:
        rows = await asyncio.to_thread(
            db.list_user_notifications, include_archived=include_archived, limit=limit, offset=offset, kind=kind
        )
        total = await asyncio.to_thread(db.count_user_notifications, include_archived=include_archived, kind=kind)
        if include_archived and rows:
            snooze_matches = await asyncio.to_thread(service.list_notification_snoozes, notifications=rows)
    pagination = build_offset_pagination_meta(total=total, limit=limit, offset=offset, count=len(rows))
    return NotificationsListResponse(
        items=[
            _notification_to_response(
                row,
                snooze_until=snooze_matches.get(row.id).run_at if row.id in snooze_matches else None,
            )
            for row in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
        pagination=pagination,
    )


@router.get(
    "/unread-count",
    response_model=NotificationsUnreadCountResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.read"))],
)
async def unread_count(
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal=Depends(RequirePermission(NOTIFICATIONS_READ)),  # noqa: B008
) -> NotificationsUnreadCountResponse:
    """Return unread notification count for the authenticated user."""

    return NotificationsUnreadCountResponse(unread_count=await asyncio.to_thread(db.count_unread_user_notifications))


@router.post(
    "/mark-read",
    response_model=NotificationsMarkReadResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.control"))],
)
async def mark_read(
    payload: NotificationsMarkReadRequest,
    request: Request,
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    principal: AuthPrincipal = Depends(RequirePermission(NOTIFICATIONS_CONTROL)),
) -> NotificationsMarkReadResponse:
    """Mark one or more notifications as read (a new-sign-in alert only from an older browser session)."""

    ids = list(payload.ids)
    refused: list[int] = []
    alerts = db.list_user_notifications_of_kind(NEW_SIGN_IN_KIND, ids)
    if alerts:
        caller = await interactive_session.resolve_current_session_id(request, principal)
        _allowed, refused = split_silenceable(alerts, caller)
        if refused:
            blocked = set(refused)
            ids = [i for i in ids if i not in blocked]
        if not ids:
            raise new_sign_in_protected_http_exception()
    return NotificationsMarkReadResponse(updated=db.mark_user_notifications_read(ids), refused_ids=refused)


@router.post(
    "/{notification_id}/dismiss",
    response_model=NotificationDismissResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.control"))],
)
async def dismiss_notification(
    request: Request,
    notification_id: int = Path(..., ge=1),
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    principal: AuthPrincipal = Depends(RequirePermission(NOTIFICATIONS_CONTROL)),
) -> NotificationDismissResponse:
    """Dismiss a notification from the active inbox view."""

    await _require_may_silence(request, principal, db, notification_id)
    return NotificationDismissResponse(dismissed=db.dismiss_user_notification(notification_id))


@router.post(
    "/{notification_id}/snooze",
    response_model=NotificationSnoozeResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.control"))],
)
async def snooze_notification(
    payload: NotificationSnoozeRequest,
    request: Request,
    notification_id: int = Path(..., ge=1),
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    principal: AuthPrincipal = Depends(RequirePermission(NOTIFICATIONS_CONTROL)),
) -> NotificationSnoozeResponse:
    """Create a one-time reminder derived from an existing notification."""

    await _require_may_silence(request, principal, db, notification_id)
    service = _reminders_service.RemindersService(user_id=db.user_id, collections_db=db)
    try:
        task, retired_ids = await asyncio.to_thread(
            service.replace_notification_snooze, notification_id=notification_id, minutes=payload.minutes
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="notification_not_found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    for retired_id in retired_ids:
        await _unschedule_snooze_task_best_effort(task_id=retired_id)
    await _reconcile_snooze_task_best_effort(task_id=task.id, user_id=int(db.user_id))
    if not task.run_at:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="snooze_task_invalid")
    return NotificationSnoozeResponse(task_id=task.id, run_at=task.run_at)


@router.delete(
    "/{notification_id}/snooze",
    response_model=NotificationCancelSnoozeResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.control"))],
)
async def cancel_notification_snooze(
    notification_id: int = Path(..., ge=1),
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal: AuthPrincipal = Depends(RequirePermission(NOTIFICATIONS_CONTROL)),
) -> NotificationCancelSnoozeResponse:
    """Cancel any active snooze reminder derived from an existing notification."""

    service = _reminders_service.RemindersService(user_id=db.user_id, collections_db=db)
    try:
        deleted_task_ids = await asyncio.to_thread(service.cancel_notification_snooze, notification_id=notification_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="notification_not_found") from exc

    for task_id in deleted_task_ids:
        await _unschedule_snooze_task_best_effort(task_id=task_id)

    return NotificationCancelSnoozeResponse(
        cancelled=bool(deleted_task_ids),
        deleted_tasks=len(deleted_task_ids),
    )


@router.get(
    "/preferences",
    response_model=NotificationPreferencesResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.read"))],
)
async def get_preferences(
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal=Depends(RequirePermission(NOTIFICATIONS_READ)),  # noqa: B008
) -> NotificationPreferencesResponse:
    """Fetch notification preference flags for the current user."""

    row = await asyncio.to_thread(db.get_notification_preferences)
    return NotificationPreferencesResponse(
        user_id=row.user_id,
        reminder_enabled=row.reminder_enabled,
        job_completed_enabled=row.job_completed_enabled,
        job_failed_enabled=row.job_failed_enabled,
        updated_at=row.updated_at,
    )


@router.patch(
    "/preferences",
    response_model=NotificationPreferencesResponse,
    dependencies=[Depends(rbac_rate_limit("notifications.control"))],
)
async def patch_preferences(
    payload: NotificationPreferencesUpdateRequest,
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal: AuthPrincipal = Depends(RequirePermission(NOTIFICATIONS_CONTROL)),
) -> NotificationPreferencesResponse:
    """Update notification preference flags for the current user."""

    updated = db.update_notification_preferences(
        reminder_enabled=payload.reminder_enabled,
        job_completed_enabled=payload.job_completed_enabled,
        job_failed_enabled=payload.job_failed_enabled,
    )
    return NotificationPreferencesResponse(
        user_id=updated.user_id,
        reminder_enabled=updated.reminder_enabled,
        job_completed_enabled=updated.job_completed_enabled,
        job_failed_enabled=updated.job_failed_enabled,
        updated_at=updated.updated_at,
    )


@router.get(
    "/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Notification event stream.",
            "content": {
                "text/event-stream": {},
            },
        },
    },
    dependencies=[Depends(rbac_rate_limit("notifications.read"))],
)
async def stream_notifications(
    after: int = Query(0, ge=0),
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
    db: CollectionsDatabase = Depends(get_collections_db_for_user),
    _principal=Depends(RequirePermission(NOTIFICATIONS_READ)),  # noqa: B008
) -> StreamingResponse:
    """Stream live notification events via Server-Sent Events."""

    cursor = _resolve_stream_cursor(after=after, last_event_id=last_event_id)
    user_id = int(db.user_id)
    replay_window = _stream_int_env("NOTIFICATIONS_STREAM_REPLAY_WINDOW", 500, min_value=1, max_value=5000)
    batch_size = _stream_int_env("NOTIFICATIONS_STREAM_BATCH_SIZE", 200, min_value=1, max_value=1000)
    burst_threshold = _stream_int_env("NOTIFICATIONS_STREAM_BURST_THRESHOLD", 50, min_value=1, max_value=1000)
    floor_check_every = _stream_int_env("NOTIFICATIONS_STREAM_FLOOR_CHECK_EVERY_POLLS", 15, min_value=1, max_value=3600)
    poll_interval_s = _stream_float_env("NOTIFICATIONS_STREAM_POLL_SEC", 1.0, min_value=0.01)
    send_timeout_s = _stream_float_env("NOTIFICATIONS_STREAM_SEND_TIMEOUT_SEC", 1.0, min_value=0.05)
    heartbeat_interval_s = _stream_float_env("NOTIFICATIONS_STREAM_HEARTBEAT_SEC", 10.0, min_value=0.05)
    max_consecutive_errors = _NOTIFICATIONS_STREAM_MAX_CONSECUTIVE_ERRORS
    max_duration_s = _stream_float_env("NOTIFICATIONS_STREAM_MAX_DURATION_SEC", 0.0, min_value=0.0)
    if max_duration_s <= 0:
        max_duration_s = None
    stream = _streams.SSEStream(
        heartbeat_interval_s=heartbeat_interval_s,
        heartbeat_mode="data",
        max_duration_s=max_duration_s,
        labels={"component": "notifications", "endpoint": "notifications_stream"},
    )
    stream_interrupted = False

    async def _send_with_timeout(event: str, payload: dict, *, event_id: str | None = None) -> bool:
        nonlocal stream_interrupted
        try:
            await asyncio.wait_for(stream.send_event(event, payload, event_id=event_id), timeout=send_timeout_s)
            return True
        except asyncio.TimeoutError:
            stream_interrupted = True
            logger.warning("notifications stream send timeout")
            return False

    @contextlib.asynccontextmanager
    async def _stream_database() -> AsyncGenerator[CollectionsDatabase, None]:
        """Do not close the stream's handle while a worker is using it."""
        user_db = await open_collections_db(user_id)
        try:
            yield user_db
        finally:
            await await_owned_worker(asyncio.to_thread(user_db.close))

    async def _poll() -> None:
        nonlocal cursor, stream_interrupted
        if not await _send_with_timeout("heartbeat", {}):
            return
        poll_count = 0
        consecutive_errors = 0
        while True:
            try:
                if getattr(stream, "_closed", False):
                    break
            except _NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS:
                pass
            try:
                async with _stream_database() as user_db:
                    while True:
                        try:
                            if getattr(stream, "_closed", False):
                                return
                        except _NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS:
                            pass

                        if cursor > 0 and (poll_count % floor_check_every == 0):
                            floor_id = await await_owned_worker(
                                asyncio.to_thread(
                                    user_db.get_user_notifications_window_floor_id, window_size=replay_window
                                )
                            )
                            if floor_id is not None and cursor < (floor_id - 1):
                                latest_id = await await_owned_worker(
                                    asyncio.to_thread(user_db.get_user_notifications_latest_id)
                                )
                                if not await _send_with_timeout(
                                    "reset_required",
                                    {
                                        "reason": "cursor_too_old",
                                        "min_event_id": floor_id - 1,
                                        "latest_event_id": latest_id,
                                    },
                                    event_id=str(latest_id or floor_id - 1),
                                ):
                                    return
                                cursor = floor_id - 1

                        rows = await await_owned_worker(
                            asyncio.to_thread(
                                user_db.list_user_notifications_after_id, after_id=cursor, limit=batch_size
                            )
                        )
                        if rows:
                            if len(rows) > burst_threshold:
                                first_id = rows[0].id
                                last_id = rows[-1].id
                                if not await _send_with_timeout(
                                    "notifications_coalesced",
                                    {
                                        "count": len(rows),
                                        "from_event_id": first_id,
                                        "to_event_id": last_id,
                                    },
                                    event_id=str(last_id),
                                ):
                                    return
                                cursor = last_id
                            else:
                                for row in rows:
                                    if not await _send_with_timeout(
                                        "notification",
                                        _notification_stream_payload(row),
                                        event_id=str(row.id),
                                    ):
                                        return
                                    cursor = row.id
                        poll_count += 1
                        consecutive_errors = 0
                        await asyncio.sleep(poll_interval_s)
            except (AuthorizationDeniedError, NotSupportedError, ConstraintViolationError):
                stream_interrupted = True
                raise
            except (DatabaseError, *_NOTIFICATIONS_STREAM_NONCRITICAL_EXCEPTIONS):
                consecutive_errors += 1
                logger.warning("notifications stream loop error")
                if consecutive_errors >= max_consecutive_errors:
                    stream_interrupted = True
                    return
                backoff_s = min(poll_interval_s * (2 ** (consecutive_errors - 1)), 30.0)
                await asyncio.sleep(backoff_s)

    async def _producer() -> None:
        nonlocal stream_interrupted
        try:
            await _poll()
        except Exception:  # noqa: BLE001 - end the response without exposing backend diagnostics
            stream_interrupted = True
            logger.warning("notifications stream producer stopped")
        finally:
            # Flush any partially enqueued frame cleanly on timeout/error instead of fusing id: with [DONE].
            if stream_interrupted:
                await stream.error("stream_interrupted", "notification stream interrupted", close=True, force=True)
            else:
                await stream.done(force=True)

    async def _gen() -> AsyncGenerator[str, None]:
        producer_task = asyncio.create_task(_producer(), name="notifications_stream_producer")
        try:
            async for line in stream.iter_sse():
                yield line
        finally:
            if not producer_task.done():
                producer_task.cancel()
            # Retrieve completed failures too, including races with disconnect.
            with contextlib.suppress(asyncio.CancelledError):
                await producer_task

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
