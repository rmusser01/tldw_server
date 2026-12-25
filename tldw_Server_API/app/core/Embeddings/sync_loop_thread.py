"""One shared event-loop thread through which synchronous code reaches the async embeddings runtime (TASK-13950.222).

A synchronous caller submits ``provider_runtime.create_embeddings_batch_async`` to the ``embeddings-sync-loop``
thread and blocks on the result, so it gets the cache, circuit breaker, admin policy and adapters every async caller
gets. The thread starts on the first call, never at import. ``stop`` ends it and the next call starts a new one; only
the ``atexit`` handler, ``shutdown``, closes the bridge for good.

``provider_runtime`` registers ``shutdown`` with ``atexit`` after its own ``cleanup_on_exit``, so at exit (last
registered, first run) the bridge latches and stops before the runtime closes the bridge loop's clients. The
``AsyncEmbeddingService`` exit hook is registered lazily, on the first service in the process, so it can run before
``shutdown`` and shut the bridge loop's service down first; ``stop`` tolerates that.

What a synchronous caller should know:

- It does not coalesce with app-loop requests: the bridge loop has its own batcher and ``AsyncEmbeddingService``.
- A per-loop ``AsyncEmbeddingService`` may hold a second copy of a locally loaded model.
- Per-user token budgets do not apply: the blocking functions drop ``metadata["user_id"]``, so neither the batcher's
  rate limiter nor the Resource Governor runs on the bridge loop.
- Request context (the loguru request id, ``llm_call_context``) reaches the bridge only from a thread that carries it.
  Agentic runs embed in ``BoundedDaemonPool`` threads that re-enter only the DB scope
  (``core/RAG/rag_service/agentic_execution.py``; ``core/LLM_Calls/bounded_daemon.py`` copies no context), so their
  bridge logs may lack the request id.

This module imports nothing from the runtime at import time: the runtime, batcher, service and override-store modules
are imported inside functions, and the fork hook touches only modules already in ``sys.modules``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import os
import sys
import threading
import time
import traceback
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.config_sections.embeddings import load_embeddings_config

THREAD_NAME = "embeddings-sync-loop"
REFUSED_METRIC = "embeddings_sync_bridge_refused_total"
_START_TIMEOUT_SECONDS = 5.0
_RETRYABLE_CODES = frozenset({"shutdown", "unavailable", "timeout"})
_RT = "tldw_Server_API.app.core.Embeddings.provider_runtime"
_AE = "tldw_Server_API.app.core.Embeddings.async_embeddings"
_RB = "tldw_Server_API.app.core.Embeddings.request_batching"


class EmbeddingsBridgeError(RuntimeError):
    """A synchronous embeddings call failed in the bridge, or upstream (``code="upstream"``). Never a refusal.

    ``code`` is one of ``timeout``, ``cancelled``, ``shutdown``, ``unavailable``, ``on_event_loop``, ``reentrant``,
    ``config_mismatch`` or ``upstream``; ``retryable`` defaults to True for ``shutdown``, ``unavailable`` and ``timeout``.
    """

    def __init__(
        self,
        code: str,
        status_code: int | None = None,
        detail: Any = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(code if detail is None else f"{code}: {detail}")
        self.code = code
        self.status_code = status_code
        self.detail = detail
        self.retryable = code in _RETRYABLE_CODES if retryable is None else retryable


class EmbeddingsBridgeTimeout(EmbeddingsBridgeError, TimeoutError):
    """The call passed its deadline; the bridge cancelled it."""


_thread_state = threading.local()


class _ModuleState:
    """The process's bridge, its ``atexit`` latch and the start lock (one object, so no module global is rebound)."""

    def __init__(self) -> None:
        self.start_lock = threading.Lock()
        self.bridge: _Bridge | None = None
        self.closed = False
        self.metric_registered = False


_state = _ModuleState()


def _mark_bridge_executor_thread() -> None:
    _thread_state.in_bridge_executor = True


def _count_refusal(code: str) -> None:
    from tldw_Server_API.app.core.Metrics.metrics_manager import (
        MetricDefinition,
        MetricType,
        get_metrics_registry,
        increment_counter,
    )

    if not _state.metric_registered:
        get_metrics_registry().register_metric(
            MetricDefinition(
                name=REFUSED_METRIC,
                type=MetricType.COUNTER,
                description="Synchronous embeddings calls the bridge refused",
                labels=["code"],
            )
        )
        _state.metric_registered = True
    increment_counter(REFUSED_METRIC, labels={"code": code})


def refuse(code: str, message: str) -> EmbeddingsBridgeError:
    """Log a programming error at ERROR with the calling stack and count it; return the error to raise.

    Callers' broad handlers would otherwise swallow it, so it is recorded before anything is raised.
    """
    stack = "".join(traceback.format_stack()[:-1])
    logger.error("Embeddings bridge refused a call: code={} {}\n{}", code, message, stack)
    _count_refusal(code)
    return EmbeddingsBridgeError(code, detail=message)


def refuse_if_on_event_loop() -> None:
    """Raise ``on_event_loop`` on a thread with a running loop, ``reentrant`` on the bridge's own executor."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise refuse(
            "on_event_loop",
            "a blocking embeddings call ran on a thread with a running event loop; await the async function instead",
        )
    if getattr(_thread_state, "in_bridge_executor", False):
        raise refuse("reentrant", "a blocking embeddings call ran on the embeddings bridge's own executor")


class _Bridge:
    """One loop thread with its own default executor, and the calls in flight on it."""

    # Built by ``start``, inside its guarded block.
    loop: asyncio.AbstractEventLoop
    timeout: int
    _max_inflight: int

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.stopping = False
        self.futures: set[concurrent.futures.Future] = set()
        self.tasks: set[asyncio.Task] = set()
        self.semaphore: asyncio.Semaphore | None = None
        self._ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.call_soon(self._ready.set)
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def start(self) -> None:
        """Build and start the loop thread; any failure is a retryable ``unavailable`` that leaves nothing running."""
        loop: asyncio.AbstractEventLoop | None = None
        executor: concurrent.futures.ThreadPoolExecutor | None = None
        try:
            settings = load_embeddings_config(load_comprehensive_config())
            self.timeout = max(1, settings.sync_bridge_timeout_seconds)
            self._max_inflight = max(1, settings.sync_bridge_max_inflight)
            self.loop = loop = asyncio.new_event_loop()
            executor = concurrent.futures.ThreadPoolExecutor(
                max(1, settings.sync_bridge_workers),
                thread_name_prefix="embeddings-bridge",
                initializer=_mark_bridge_executor_thread,
            )
            loop.set_default_executor(executor)
            from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides

            # The bridge never refreshes the override store: the AuthNZ pool would bind to a loop that dies with it.
            llm_provider_overrides.exclude_loop_from_recovery(loop)
            self.thread.start()
            if not self._ready.wait(_START_TIMEOUT_SECONDS):
                raise TimeoutError("the embeddings loop thread did not become ready")
            asyncio.run_coroutine_threadsafe(self._setup(), loop).result(_START_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - any start failure must leave no thread, open loop or executor behind
            # This bridge is never published, so nothing else would stop it.
            if loop is not None:
                if self.thread.is_alive():
                    loop.call_soon_threadsafe(loop.stop)  # the thread closes its loop once stopped
                else:
                    loop.close()
            if executor is not None:
                executor.shutdown(wait=False)
            raise EmbeddingsBridgeError("unavailable", detail="the embeddings loop thread did not start") from exc

    async def _setup(self) -> None:
        from tldw_Server_API.app.core.Embeddings import provider_runtime

        self.semaphore = asyncio.Semaphore(self._max_inflight)
        cache = provider_runtime.embedding_cache
        # Thread mode only: a cleanup task on this loop would die with it while the app's start saw it set.
        if cache._use_thread:
            await cache.start_cleanup_task()

    def submit(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> concurrent.futures.Future:
        with self.lock:
            if self.stopping:
                raise EmbeddingsBridgeError("shutdown")
            future = contextvars.copy_context().run(
                asyncio.run_coroutine_threadsafe, self._call(args, kwargs), self.loop
            )
            self.futures.add(future)
        future.add_done_callback(self._forget)
        return future

    def _forget(self, future: concurrent.futures.Future) -> None:
        with self.lock:
            self.futures.discard(future)

    async def _call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        # Registered before the semaphore, so stop cancels a call still waiting for a slot.
        task = asyncio.current_task()
        if task is None or self.semaphore is None:
            raise RuntimeError("Embedding bridge is not running")
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        async with self.semaphore:
            from tldw_Server_API.app.core.Embeddings import provider_runtime

            # Looked up at call time, so a test that patches the runtime reaches the bridge.
            return await provider_runtime.create_embeddings_batch_async(*args, **kwargs)

    async def _close_on_loop(self) -> None:
        from tldw_Server_API.app.core.Embeddings import provider_runtime

        try:
            tasks = list(self.tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await provider_runtime.connection_manager.close_all()
            await _shut_down_loop_services(self.loop, provider_runtime._EMBEDDINGS_NONCRITICAL_EXCEPTIONS)
        finally:
            # Stopped from here, so the cleanup always runs first, even when ``stop`` stopped waiting for it. Scheduled,
            # not called: the stop then lands in the same batch as the callback that hands ``stop`` this result.
            self.loop.call_soon(self.loop.stop)

    def stop(self, timeout: float) -> None:
        """Stop this bridge; its pending callers get a retryable ``shutdown``. It does not latch the module."""
        with self.lock:
            if self.stopping:
                return
            self.stopping = True
        deadline = time.monotonic() + timeout
        live = self.pid == os.getpid() and self.thread.is_alive()
        if live:
            try:
                asyncio.run_coroutine_threadsafe(self._close_on_loop(), self.loop).result(timeout)
            except Exception as exc:  # noqa: BLE001 - stop never raises: pending callers are released below
                # The type only: a message could carry a provider's error text.
                logger.warning("Embeddings bridge cleanup did not finish: {}", type(exc).__name__)
        with self.lock:
            pending = list(self.futures)
        for future in pending:
            # Its caller gets the retryable "shutdown" now, before the join. A cancel (not set_exception) is the state a
            # future still chained to a running task accepts: the task is cancelled too, and nothing logs "unexpected".
            future.cancel()
        if live:
            # One deadline covers the cleanup wait and the join. The thread closes its loop when the loop stops.
            self.thread.join(max(0.0, deadline - time.monotonic()))
        if self.thread.is_alive():
            logger.warning("Embeddings bridge thread did not stop within {} s; leaving the daemon thread", timeout)
        _drop_singleton(self)


async def _shut_down_loop_services(loop: asyncio.AbstractEventLoop, noncritical: tuple[type[BaseException], ...]) -> None:
    """Pop and shut down ``loop``'s batcher and AsyncEmbeddingService; never create one."""
    async_embeddings = sys.modules.get(_AE)
    if async_embeddings is not None:
        with async_embeddings._service_lock:
            service = async_embeddings._async_services.pop(loop, None)
        if service is not None:
            try:
                await async_embeddings._shutdown_service(service)
            except noncritical as exc:  # AE's own atexit hook may have shut it down already
                logger.debug("Embeddings bridge service shutdown: {}", type(exc).__name__)
    request_batching = sys.modules.get(_RB)
    if request_batching is not None:
        with request_batching._batchers_lock:
            batcher = request_batching._batchers_by_loop.pop(loop, None)
        if batcher is not None:
            try:
                await batcher.shutdown()
            except noncritical as exc:
                logger.debug("Embeddings bridge batcher shutdown: {}", type(exc).__name__)


def _drop_singleton(bridge: _Bridge) -> None:
    with _state.start_lock:
        # A bridge a caller started while this one was stopping stays the singleton.
        if _state.bridge is bridge:
            _state.bridge = None


def get_bridge() -> _Bridge:
    """Return the live bridge, starting one if there is none or it is stopping, dead or another process's."""
    with _state.start_lock:
        if _state.closed:
            raise EmbeddingsBridgeError("shutdown")
        bridge = _state.bridge
        if bridge is None or bridge.stopping or bridge.pid != os.getpid() or not bridge.thread.is_alive():
            bridge = _Bridge()
            bridge.start()
            _state.bridge = bridge
        return bridge


def run(args: tuple[Any, ...], kwargs: dict[str, Any], timeout: float | None) -> Any:
    """Run ``provider_runtime.create_embeddings_batch_async(*args, **kwargs)`` on the bridge and wait for it.

    The deadline (``timeout``, else ``EMBEDDINGS_SYNC_BRIDGE_TIMEOUT_SECONDS``) counts from submit, so a wait for an
    in-flight slot counts too. On expiry the call is cancelled and ``EmbeddingsBridgeTimeout`` is raised.
    """
    bridge = get_bridge()
    deadline = bridge.timeout if timeout is None else timeout
    future = bridge.submit(args, kwargs)
    try:
        return future.result(deadline)
    except TimeoutError:
        if future.cancelled():
            # A stop cancelled it between the wait and this check.
            raise EmbeddingsBridgeError("shutdown" if bridge.stopping else "cancelled") from None
        if future.done():
            # It landed between the wait and this check, or the runtime raised its own TimeoutError: hand that over.
            return future.result()
        future.cancel()
        raise EmbeddingsBridgeTimeout("timeout", detail=f"no result within {deadline} s") from None
    except (asyncio.CancelledError, concurrent.futures.CancelledError):
        raise EmbeddingsBridgeError("shutdown" if bridge.stopping else "cancelled") from None


def stop(timeout: float = 10) -> None:
    """Stop the current bridge without latching: the next call starts a new one (the router lifespan's hook)."""
    with _state.start_lock:
        bridge = _state.bridge
    if bridge is not None:
        bridge.stop(timeout)


def shutdown(timeout: float = 10) -> None:
    """The ``atexit`` handler: latch the bridge closed, so late callers get ``shutdown``, then stop it."""
    with _state.start_lock:
        _state.closed = True
    stop(timeout)


def reset_for_tests() -> None:
    """Stop any bridge, clear the latch and forget the singleton."""
    stop(timeout=5)
    with _state.start_lock:
        _state.closed = False
        _state.bridge = None


def _after_fork_in_child() -> None:
    """The child has none of the parent's threads: forget every loop-bound object it copied.

    Without this, the exit hooks of the runtime and AsyncEmbeddingService would wait on each copied "running" loop.
    """
    _state.start_lock = threading.Lock()
    _state.bridge = None
    _state.closed = False
    # A fork from a bridge executor thread must not leave the child's only thread marked as one.
    _thread_state.in_bridge_executor = False
    provider_runtime = sys.modules.get(_RT)
    if provider_runtime is not None:
        provider_runtime.embedding_cache._lock = threading.RLock()
        provider_runtime.connection_manager.reset_after_fork()
    async_embeddings = sys.modules.get(_AE)
    if async_embeddings is not None:
        async_embeddings._async_services.clear()
        vars(async_embeddings)["_async_service_fallback"] = None
        async_embeddings._health_check_tasks.clear()
        vars(async_embeddings)["_service_lock"] = threading.Lock()
    request_batching = sys.modules.get(_RB)
    if request_batching is not None:
        request_batching._batchers_by_loop.clear()
        vars(request_batching)["_batcher_fallback"] = None
        vars(request_batching)["_batchers_lock"] = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
