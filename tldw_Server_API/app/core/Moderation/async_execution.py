"""Bounded cancellable transport with a mandatory metadata reporting boundary."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import os
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Moderation.execution_models import ExecutionScope, FailureMetadata, execution_scope
from tldw_Server_API.app.core.Moderation.execution_runner import _scope_is_owned

T = TypeVar("T")
# Reentrant: a dropped waiter is cleaned up by the garbage collector, maybe while this thread holds it.
_lock = threading.RLock()
_active = 0
_closed = False
# Checks waiting for one of the four slots, oldest first, each with its own event loop.
_waiting: dict[concurrent.futures.Future[bool], asyncio.AbstractEventLoop] = {}
# Time kept for the check itself. A slot that arrives at the deadline is wasted, and under
# steady overload that happens to nearly every slot.
_CHECK_TIME_S = 0.5
_IN_MODERATION_OFFLOAD: contextvars.ContextVar[bool] = contextvars.ContextVar("moderation_in_offload", default=False)


def is_in_moderation_offload() -> bool:
    """Return True while running inside a moderation offload worker thread."""
    return _IN_MODERATION_OFFLOAD.get()


async def run_moderation_async(call: Callable[[], T], *, metadata: FailureMetadata) -> T:
    """Establish the shared reporting boundary before size/offload admission."""
    from tldw_Server_API.app.core.Moderation.execution_incidents import report_execution_failure_async

    if type(metadata) is not FailureMetadata:
        raise ValueError("invalid moderation failure metadata")
    metadata = FailureMetadata(metadata.operation, metadata.phase, metadata.input_chars)
    with execution_scope() as scope:
        try:
            if metadata.input_chars > 1_000_000:
                raise ModerationExecutionError("size_exceeded")
            return await _run_moderation_offload(call, scope=scope)
        except ModerationExecutionError as error:
            await report_execution_failure_async(error, metadata=metadata, scope=scope)
            raise


def _after_fork() -> None:
    global _lock, _active, _closed, _waiting
    _lock, _active, _closed, _waiting = threading.RLock(), 0, False, {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def close_moderation_offloads() -> None:
    """Stop new orchestration admission without forgetting running owners."""
    global _closed
    with _lock:
        _closed = True
        while _waiting:
            _waiting.popitem()[0].set_result(False)


def prepare_moderation_execution() -> bool:
    """Reopen settled admission at trusted startup without resetting ownership."""
    from tldw_Server_API.app.core.Moderation.execution_runner import get_execution_runner

    global _closed
    with _lock:
        if _active or not get_execution_runner()._prepare_lifecycle():
            return False
        _closed = False
        return True


async def _acquire_slot(scope: ExecutionScope) -> None:
    """Take one of the four slots, waiting in arrival order while time for the check remains."""
    global _active
    with _lock:
        if _closed:
            raise ModerationExecutionError("worker_unavailable")
        if _active < 4:
            _active += 1
            return
        # Only accepted requests wait here, and none longer than the deadline.
        slot: concurrent.futures.Future[bool] = concurrent.futures.Future()
        _waiting[slot] = asyncio.get_running_loop()
    try:
        patience = max(0, scope.deadline - _CHECK_TIME_S - time.monotonic())
        await asyncio.wait({asyncio.wrap_future(slot)}, timeout=patience)
    except BaseException:  # Cancelled, or collected after its event loop died.
        if not _stop_waiting(slot) and slot.done() and slot.result():
            _release_slot()
        raise
    if _stop_waiting(slot):
        raise ModerationExecutionError("capacity_exhausted")
    if not slot.result():
        raise ModerationExecutionError("worker_unavailable")


def _stop_waiting(slot: concurrent.futures.Future[bool]) -> bool:
    """Leave the queue; False means the slot was answered, or dropped because its loop closed."""
    with _lock:
        return _waiting.pop(slot, None) is not None


def _release_slot() -> None:
    """Hand the slot to the oldest waiting check, or free it."""
    global _active
    with _lock:
        while _waiting:
            slot = next(iter(_waiting))
            loop = _waiting.pop(slot, None)
            if loop is not None and not loop.is_closed():
                slot.set_result(True)
                return
        _active -= 1


async def _run_moderation_offload(call: Callable[[], T], *, scope: ExecutionScope) -> T:
    """Copy context into one admitted thread; cancellation signals its scope."""
    if scope.cancelled.is_set():
        raise asyncio.CancelledError
    if time.monotonic() >= scope.deadline:
        raise ModerationExecutionError("deadline_exceeded")
    await _acquire_slot(scope)
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()
    context = contextvars.copy_context()

    def deliver(complete: Callable[[], None]) -> None:
        if not future.done():
            complete()

    def invoke() -> T:
        token = _IN_MODERATION_OFFLOAD.set(True)
        try:
            return call()
        finally:
            _IN_MODERATION_OFFLOAD.reset(token)

    def run() -> None:
        complete: Callable[[], None]
        try:
            if scope.cancelled.is_set():
                raise asyncio.CancelledError
            if time.monotonic() >= scope.deadline:
                raise ModerationExecutionError("deadline_exceeded")
            value = context.run(invoke)
        except BaseException as caught:  # noqa: BLE001 - transport preserves cancellation too.
            complete = functools.partial(future.set_exception, caught)
        else:
            complete = functools.partial(future.set_result, value)
        finally:
            # A failed execution can have returned with quarantined pipe/PID
            # ownership. Its orchestration slot cannot be recycled yet.
            while _scope_is_owned(scope):
                time.sleep(0.01)
            _release_slot()
            try:
                loop.call_soon_threadsafe(deliver, complete)
            except RuntimeError:
                # The event loop is gone, but resource ownership was completed.
                pass

    try:
        thread = threading.Thread(target=run, name="moderation-offload", daemon=False)
        thread.start()
    except (RuntimeError, OSError):
        _release_slot()
        raise ModerationExecutionError("worker_unavailable") from None
    try:
        done, _ = await asyncio.wait({future}, timeout=max(0, scope.deadline - time.monotonic()))
        if done:
            return future.result()
        scope.cancelled.set()
        future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        raise ModerationExecutionError("deadline_exceeded")
    except asyncio.CancelledError:
        scope.cancelled.set()
        # Consume eventual exceptions even after the awaiting client disappears.
        future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        raise
