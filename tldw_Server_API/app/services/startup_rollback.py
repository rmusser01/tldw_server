"""Own resources acquired by this startup until the lifespan can serve.

Register a closer when acquiring a resource. Register an initializer task
before its first yield if it can create more owned resources. Successful
startup transfers those resources to the application's normal shutdown.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker


@dataclass
class _StartupResources:
    cleanup: AsyncExitStack = field(default_factory=AsyncExitStack)
    initializers: list[asyncio.Task[Any]] = field(default_factory=list)
    accepting: bool = True


# Deferred startup inherits this scope. After handoff its registrations are
# ignored, since the regular shutdown sequence owns the application.
_current: ContextVar[_StartupResources | None] = ContextVar("startup_resources", default=None)


def on_startup_failure(close: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Register a release at acquisition; standalone service calls keep their owner."""
    resources = _current.get()
    if resources is not None and resources.accepting:
        resources.cleanup.push_async_callback(_release, close, *args, **kwargs)
        return True
    return False


async def _cancel_task(task: asyncio.Task[Any]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def own_startup_task(task: asyncio.Task[Any] | None, *, initializes_resources: bool = False) -> None:
    """Cancel an owned task at its acquisition point, or first if it can publish more handles."""
    resources = _current.get()
    if resources is not None and resources.accepting and task is not None:
        if initializes_resources:
            resources.initializers.append(task)
        else:
            on_startup_failure(_cancel_task, task)


@asynccontextmanager
async def acquiring_startup_resource(close: Callable[..., Any], *args: Any) -> AsyncIterator[None]:
    """Own a newly constructed resource while its initializer can still fail."""
    try:
        yield
    except BaseException:
        await _release(close, *args)
        raise
    else:
        on_startup_failure(close, *args)


async def _release(close: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    try:
        result = close(*args, **kwargs)
        if isawaitable(result):
            await result
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - preserve the startup failure and earlier owners.
        logger.warning("Startup cleanup {} failed ({})", getattr(close, "__name__", "release"), type(exc).__name__)


@asynccontextmanager
async def rollback_failed_startup(drain: Callable[[], None]) -> AsyncIterator[None]:
    """Drain before rollback, preserving the startup failure or cancellation."""
    resources = _StartupResources()
    token = _current.set(resources)
    try:
        yield
    except BaseException:
        await _release(drain)

        async def unwind() -> None:
            # Stop producers first, so a deferred initializer cannot publish a
            # new handle while an earlier acquisition is being released.
            for task in resources.initializers:
                task.cancel()
            if resources.initializers:
                await asyncio.gather(*resources.initializers, return_exceptions=True)
            await resources.cleanup.aclose()

        try:
            await await_owned_worker(unwind())
        except asyncio.CancelledError:
            # A second cancellation was delivered after the rollback finished.
            pass
        raise
    finally:
        resources.accepting = False
        resources.cleanup.pop_all()
        resources.initializers.clear()
        _current.reset(token)
