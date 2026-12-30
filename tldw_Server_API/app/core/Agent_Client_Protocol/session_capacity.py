"""Durable ACP session admission for HTTP, Workflows and Scheduler workers."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

import anyio
from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import (
    SESSION_LEASE_SECONDS,
    ACPSessionsDB,
    SessionQuotaExceeded,
)

__all__ = [
    "SessionAdmissionUnavailable",
    "SessionQuotaExceeded",
    "reserve_session_slots",
    "scheduled_session_slot",
]


class SessionAdmissionUnavailable(RuntimeError):
    """Session capacity could not be verified."""


@asynccontextmanager
async def reserve_session_slots(
    db: ACPSessionsDB, user_id: int, slots: int = 1, *, ephemeral: bool = False,
) -> AsyncIterator[str]:
    """Reserve before allocation and keep delayed reviews and one-shot runs counted."""
    token = uuid4().hex
    claim = asyncio.create_task(asyncio.to_thread(db.reserve_session_slots, user_id, token, slots))
    try:
        denied = await asyncio.shield(claim)
    except asyncio.CancelledError:
        # A thread already waiting on the SQLite writer can still commit.
        with anyio.CancelScope(shield=True):
            try:
                if await claim is None:
                    await asyncio.to_thread(db.release_session_slots, user_id, token)
            except (OSError, RuntimeError, sqlite3.Error):
                logger.exception("Cancelled ACP reservation cleanup failed")
        raise
    except Exception as exc:
        raise SessionAdmissionUnavailable("Cannot verify ACP capacity") from exc
    if denied:
        raise SessionQuotaExceeded(denied)

    owner = asyncio.current_task()
    done = asyncio.Event()
    lost = False

    async def renew() -> None:
        nonlocal lost
        while not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=SESSION_LEASE_SECONDS / 3)
            except asyncio.TimeoutError:
                try:
                    renewed = await asyncio.to_thread(db.renew_session_slots, user_id, token)
                except (OSError, RuntimeError, sqlite3.Error):
                    logger.exception("Failed to renew ACP session reservation")
                    if not ephemeral:
                        continue
                    renewed = False
                if not renewed:
                    # Registered sessions now count via their active row. A one-shot
                    # runner has no such row, so stop the prompt and close the runner.
                    if ephemeral and not done.is_set() and owner is not None:
                        lost = True
                        owner.cancel()
                    return

    async def release() -> None:
        await heartbeat
        try:
            await asyncio.to_thread(db.release_session_slots, user_id, token)
        except (OSError, RuntimeError, sqlite3.Error):
            logger.exception("Failed to release ACP reservation, waiting for expiry")

    heartbeat = asyncio.create_task(renew())
    uncancelled = False
    try:
        yield token
    except asyncio.CancelledError as exc:
        if lost:
            remaining = owner.uncancel() if owner is not None else 0
            uncancelled = True
            if remaining == 0:
                raise SessionAdmissionUnavailable("ACP session reservation expired") from exc
        raise
    finally:
        done.set()
        with anyio.CancelScope(shield=True):
            await release()
        if lost and not uncancelled and owner is not None and owner.cancelling() > 0:
            owner.uncancel()


@asynccontextmanager
async def scheduled_session_slot(user_id: int) -> AsyncIterator[None]:
    """Use the same configured ACP DB and owner limit in standalone Scheduler workers."""
    config = await asyncio.to_thread(load_acp_sandbox_config)
    db = ACPSessionsDB()
    db.configure_quotas(max_concurrent_per_user=config.max_concurrent_sessions_per_user)
    try:
        async with reserve_session_slots(db, user_id, ephemeral=True):
            yield
    finally:
        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(db.close_all)
