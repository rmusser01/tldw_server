"""One delivery's lease across connector I/O and bounded publication operations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError


class ConnectorLeaseLost(TransactionPassthroughError):
    """A stale delivery must stop without recording either success or failure."""


@dataclass
class ConnectorAttempt:
    """A source reservation can outlive a delivery, including same-job retries."""

    jm: Any
    jid: int
    lease_id: str
    previous_source: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    lost: bool = False
    _lease_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @asynccontextmanager
    async def renewable(self, interval: float) -> AsyncIterator[None]:
        """Interrupt a blocked provider on revocation, preserving external cancellation."""
        owner = asyncio.current_task()
        stopping = asyncio.Event()
        interrupted = False

        async def renew() -> None:
            nonlocal interrupted
            while not stopping.is_set():
                try:
                    await asyncio.wait_for(stopping.wait(), timeout=interval)
                    return
                except TimeoutError:
                    pass
                async with self._lease_lock:
                    if stopping.is_set() or self.lost:
                        return
                    try:
                        if await asyncio.to_thread(self.jm.renew_live_lease, self.jid, self.lease_id, seconds=120):
                            continue
                    except Exception as exc:  # noqa: BLE001 - storage failure revokes publication
                        logger.warning("Connector job {} renewal failed ({})", self.jid, type(exc).__name__)
                    self.lost = True
                    if not stopping.is_set() and owner is not None:
                        interrupted = owner.cancel()
                    return

        token = current_attempt.set(self)
        heartbeat = asyncio.create_task(renew(), name=f"connector-lease-{self.jid}")
        try:
            try:
                yield
            finally:
                current_attempt.reset(token)
                stopping.set()
                await await_cancellation_safe_cleanup(heartbeat)
        finally:
            # A provider may catch cancellation and return a successful response.
            if interrupted and owner is not None and owner.uncancel() == 0:
                raise ConnectorLeaseLost() from None
        if self.lost:
            raise ConnectorLeaseLost()


current_attempt: ContextVar[ConnectorAttempt | None] = ContextVar("connector_attempt", default=None)


@asynccontextmanager
async def publication() -> AsyncIterator[None]:
    """Keep the exact Jobs delivery locked through a local commit, never provider I/O."""
    attempt = current_attempt.get()
    if attempt is None:  # Standalone imports have no Jobs delivery.
        yield
        return
    if attempt.lost:
        raise ConnectorLeaseLost()
    async with attempt._lease_lock:
        if attempt.lost:
            raise ConnectorLeaseLost()
        locks = ExitStack()
        try:
            try:
                guard = attempt.jm.lock_live_lease(attempt.jid, attempt.lease_id)
                owned = await await_cancellation_safe_cleanup(asyncio.to_thread(locks.enter_context, guard))
            except Exception as exc:  # noqa: BLE001 - fail closed on driver-specific lock failures
                logger.warning("Connector job {} admission failed ({})", attempt.jid, type(exc).__name__)
                raise ConnectorLeaseLost() from exc
            if not owned or attempt.lost:
                raise ConnectorLeaseLost()
            yield
        finally:
            await await_cancellation_safe_cleanup(asyncio.to_thread(locks.close))
