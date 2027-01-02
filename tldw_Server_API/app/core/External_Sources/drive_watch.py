"""Order Drive channel replacement, durable publication and retryable retirement."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from . import connectors_service as service
from .sync_adapter import FileSyncWebhookSubscription

_RETIRE = "_drive_retire"
_JOB = "_drive_renewal_job"


async def handoff_drive_watch(
    pool: Any,
    *,
    source_id: int,
    job_id: str,
    current: FileSyncWebhookSubscription,
    register: Callable[[FileSyncWebhookSubscription], Awaitable[FileSyncWebhookSubscription | None]],
    stop: Callable[[FileSyncWebhookSubscription], Awaitable[bool]],
    check_lease: Callable[[], None],
) -> FileSyncWebhookSubscription:
    """Switch the local route before stopping its predecessor. Never hold a transaction over HTTP."""

    async def publish(expected: str, watch: FileSyncWebhookSubscription) -> None:
        check_lease()
        async with pool.transaction() as db:
            await service.save_drive_watch(
                db,
                source_id=source_id,
                job_id=job_id,
                expected=expected,
                channel_id=watch.subscription_id,
                expires_at=watch.expires_at,
                metadata=watch.metadata,
            )

    check_lease()
    active = current
    previous = current.metadata.get(_RETIRE)
    if previous is None:
        if current.metadata.get(_JOB) == job_id:
            return current
        old_id = current.subscription_id
        resource_id = str(current.metadata.get("resourceId") or "").strip()
        client_state = str(current.metadata.get("clientState") or current.metadata.get("token") or "").strip()
        if not old_id or not resource_id or not client_state:
            raise ValueError("Incomplete Drive watch registration")
        candidate = await register(current)
        if not candidate or not candidate.subscription_id or candidate.subscription_id.strip() in {"", old_id}:
            raise ValueError("Drive returned no distinct replacement channel")
        try:
            if not candidate.expires_at or not str(candidate.metadata.get("resourceId") or "").strip():
                raise ValueError("Incomplete Drive watch replacement")
            expiry = datetime.fromisoformat(candidate.expires_at)
            if expiry.tzinfo is None or expiry <= datetime.now(UTC):
                raise ValueError("Drive watch replacement has no usable expiry")
            if candidate.metadata.get("clientState", client_state) != client_state:
                raise ValueError("Drive watch validation state changed")
            previous = {"id": old_id, "resourceId": resource_id}
            active = replace(
                candidate,
                metadata={
                    **candidate.metadata,
                    "clientState": client_state,
                    _JOB: job_id,
                    _RETIRE: previous,
                    "_drive_sync_pending": True,
                },
            )
            await publish(old_id, active)
        except (Exception, asyncio.CancelledError):
            # A failed commit acknowledgement is ambiguous. Only dispose of an
            # uncommitted candidate after confirming the previous route is live.
            try:
                async with pool.transaction() as db:
                    row = await service.get_source_sync_state(db, source_id=source_id)
                if row and row.get("webhook_subscription_id") == old_id:
                    if not await stop(candidate):
                        logger.warning("Unpublished Drive watch will expire for source {}", source_id)
            except Exception as exc:  # noqa: BLE001 - preserve the original publication failure
                logger.warning(
                    "Drive candidate cleanup deferred to expiry for source {} ({})", source_id, type(exc).__name__
                )
            raise

    channel = active.subscription_id
    if (
        not channel
        or not isinstance(previous, dict)
        or not previous.get("id")
        or not previous.get("resourceId")
        or previous["id"] == channel
    ):
        raise ValueError("Invalid pending Drive watch retirement")
    check_lease()
    retired = FileSyncWebhookSubscription(
        subscription_id=previous["id"], metadata={"resourceId": previous["resourceId"]}
    )
    if not await stop(retired):
        raise RuntimeError("Drive watch retirement is pending")
    clean = dict(active.metadata)
    del clean[_RETIRE]
    clean[_JOB] = job_id
    active = replace(active, metadata=clean)
    await publish(channel, active)
    return active
