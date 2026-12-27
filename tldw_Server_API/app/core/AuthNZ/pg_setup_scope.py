"""Limit completed PostgreSQL prerequisites to one coordinated bootstrap."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class _Setup:
    """A child task inherits context variables but must run its own migrations."""

    owner: asyncio.Task | None
    ready_pool: object | None = None


_current: ContextVar[_Setup | None] = ContextVar("authnz_pg_setup", default=None)


@asynccontextmanager
async def coordinated_pg_setup() -> AsyncIterator[None]:
    """Forget readiness on every exit, including exceptions and cancellation."""
    setup = _Setup(asyncio.current_task())
    token = _current.set(setup)
    try:
        yield
    finally:
        _current.reset(token)
        # Background tasks may retain a copy of this context.
        setup.owner = None
        setup.ready_pool = None


def current_pg_setup() -> _Setup | None:
    """Return the caller's setup, never one inherited from a parent task."""
    setup = _current.get()
    return setup if setup is not None and setup.owner is asyncio.current_task() else None
