# streaming_utils.py
# Description: Utilities for handling streaming responses safely
#
# Imports
import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import math
import os
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Any, Optional, Union

from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    SanitizedProviderStreamError,
)
from tldw_Server_API.app.core.Chat.generation_metadata import (
    GENERATION_STATUS_COMPLETE,
    GENERATION_STATUS_INTERRUPTED,
    GENERATION_STATUS_LENGTH,
    GENERATION_STATUS_STOPPED,
    MOONSHOT_REASONING_EVENT,
    sanitize_usage,
)
from tldw_Server_API.app.core.Chat.retained_thinking import (
    PROVIDER_CONTINUATION_KEY,
    RETAINED_THINKING_KEY,
    compute_thinking_blocks_digest,
    sanitize_retained_thinking,
)
from tldw_Server_API.app.core.Chat.visual_state_tool import MODE_FIELD, STATE_FIELD, VisualCalls, stream_tool_index
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.LLM_Calls import bounded_daemon as bounded_daemon_module
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    DaemonCapacityError,
    await_bounded_daemon_with_timeout,
    daemon_capacity_from_env,
    start_bounded_stream_cleanup_daemon,
    start_bounded_stream_daemon,
)
from tldw_Server_API.app.core.LLM_Calls.provider_results import (  # noqa: F401 - re-exported
    _ALWAYS_SSE_CONTROL_PREFIXES,
    _FRAMED_ONLY_SSE_CONTROL_PREFIXES,
    MAX_MOONSHOT_REASONING_LENGTH,
    PROVIDER_STREAM_ERROR_MESSAGES,
    _extract_text_from_upstream_sse,
    _normalize_unframed_provider_stream_error,
    normalize_provider_stream_error,
    provider_result_contains_error,
    provider_stream_error_payload,
    sanitized_provider_stream_exception,
)
from tldw_Server_API.app.core.LLM_Calls.sse import ProviderStreamDecoder, is_done_line, sse_data, sse_done, sse_event
from tldw_Server_API.app.core.LLM_Calls.usage_accounting import _StreamUsage
from tldw_Server_API.app.core.testing import is_truthy

#######################################################################################################################
#
# Constants:
# Load configuration values

_STREAMING_NONCRITICAL_EXCEPTIONS = (
    ChatAPIError,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    asyncio.TimeoutError,
    json.JSONDecodeError,
)

_OPENAI_STREAM_FINISH_REASONS = {
    "stop",
    "length",
    "tool_calls",
    "function_call",
    "content_filter",
}
STREAM_TASK_CANCEL_DRAIN_SECONDS = 0.05
STREAM_CLEANUP_TIMEOUT_SECONDS = 0.05
STREAM_TASK_MAX_ACTIVE = daemon_capacity_from_env(
    "CHAT_STREAM_ASYNC_MAX_TASKS",
    default=256,
)
STREAM_CLEANUP_TASK_MAX_ACTIVE = daemon_capacity_from_env(
    "CHAT_STREAM_ASYNC_CLEANUP_MAX_TASKS",
    default=32,
)

_STREAM_TASK_CAPACITY_LOCK = threading.Lock()
_STREAM_TASK_ACTIVE_COUNT = 0
_STREAM_CLEANUP_TASK_ACTIVE_COUNT = 0


class StreamTaskCapacityError(RuntimeError):
    """Raised before async stream work can exceed its process-wide bound."""


_TRUSTED_LOCAL_STREAM_FRAME_PROVENANCE = object()
_TRUSTED_LOCAL_STREAM_ERROR_MESSAGES = {
    "unsupported_multi_choice_tool_autoexec": (
        "Local tool auto-execution supports one assistant choice per request."
    ),
}


class _TrustedLocalStreamFrame(str):
    """Service-created SSE control frame carrying private provenance."""


def _trusted_local_stream_frame(value: str) -> str:
    frame = _TrustedLocalStreamFrame(value)
    frame._tldw_local_stream_provenance = _TRUSTED_LOCAL_STREAM_FRAME_PROVENANCE
    return frame


def trusted_local_stream_error_frame(code: str) -> str:
    """Build an allowlisted local SSE error frame with private provenance."""

    message = _TRUSTED_LOCAL_STREAM_ERROR_MESSAGES.get(code)
    if message is None:
        raise ValueError("Unsupported local stream error code")
    return _trusted_local_stream_frame(
        sse_data({'error': {'code': code, 'type': code, 'message': message}})
    )


def is_trusted_local_stream_frame(value: Any) -> bool:
    """Return whether a frame was created by the local stream controller."""

    return (
        isinstance(value, _TrustedLocalStreamFrame)
        and getattr(value, "_tldw_local_stream_provenance", None)
        is _TRUSTED_LOCAL_STREAM_FRAME_PROVENANCE
    )


def _release_stream_task_capacity(
    _task: asyncio.Future[Any] | None = None,
    *,
    cleanup: bool = False,
) -> None:
    """Release one async stream-task lease after the task actually exits."""

    global _STREAM_CLEANUP_TASK_ACTIVE_COUNT, _STREAM_TASK_ACTIVE_COUNT
    with _STREAM_TASK_CAPACITY_LOCK:
        if cleanup:
            _STREAM_CLEANUP_TASK_ACTIVE_COUNT -= 1
        else:
            _STREAM_TASK_ACTIVE_COUNT -= 1


def create_bounded_stream_task(
    awaitable: Any,
    *,
    cleanup: bool = False,
) -> asyncio.Future[Any]:
    """Schedule stream work only while process-wide async capacity is available."""

    global _STREAM_CLEANUP_TASK_ACTIVE_COUNT, _STREAM_TASK_ACTIVE_COUNT
    with _STREAM_TASK_CAPACITY_LOCK:
        if cleanup:
            if _STREAM_CLEANUP_TASK_ACTIVE_COUNT >= STREAM_CLEANUP_TASK_MAX_ACTIVE:
                admitted = False
            else:
                _STREAM_CLEANUP_TASK_ACTIVE_COUNT += 1
                admitted = True
        elif _STREAM_TASK_ACTIVE_COUNT >= STREAM_TASK_MAX_ACTIVE:
            admitted = False
        else:
            _STREAM_TASK_ACTIVE_COUNT += 1
            admitted = True
    if not admitted:
        _discard_unawaited_close_result(awaitable)
        raise StreamTaskCapacityError("Async streaming task capacity is exhausted")

    try:
        task = asyncio.ensure_future(awaitable)
    except BaseException:
        _release_stream_task_capacity(cleanup=cleanup)
        _discard_unawaited_close_result(awaitable)
        raise
    task.add_done_callback(
        lambda completed: _release_stream_task_capacity(
            completed,
            cleanup=cleanup,
        )
    )
    return task


async def await_bounded_owned_operation(
    awaitable: Any,
    *,
    timeout_seconds: float,
    timeout_message: str,
    on_abandoned: Callable[[], Any],
    released_event: threading.Event | None = None,
    cleanup_claimed: threading.Event | None = None,
    on_cancel_success: Callable[[], Any] | None = None,
    on_cancel_result: Callable[[Any], Any] | None = None,
    on_abandoned_success: Callable[[], Any] | None = None,
) -> Any:
    """Apply a hard deadline while retaining late work and its resources.

    Cleanup capacity is reserved before the operation starts.  Timeout and
    caller cancellation transfer cleanup to a detached bounded task without
    cancelling the operation; the callback runs only after the operation and
    any associated daemon worker have really exited.
    """

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        _discard_unawaited_close_result(awaitable)
        raise ValueError("Owned operation timeout must be a positive finite number")

    loop = asyncio.get_running_loop()
    operation_ready: asyncio.Future[asyncio.Future[Any]] = loop.create_future()
    cleanup_decision: asyncio.Future[str | None] = loop.create_future()

    async def cleanup_late_operation() -> None:
        operation = await operation_ready
        abandonment_reason = await cleanup_decision
        if abandonment_reason is None:
            return

        operation_succeeded = False
        operation_result: Any = None
        try:
            operation_result = await operation
        except BaseException:  # noqa: BLE001 - late provider outcomes are consumed
            pass
        else:
            operation_succeeded = True

        while released_event is not None and not released_event.is_set():
            await asyncio.sleep(0.01)

        if operation_succeeded and on_abandoned_success is not None:
            try:
                late_success_result = on_abandoned_success()
                if inspect.isawaitable(late_success_result):
                    await late_success_result
            except BaseException as exc:  # noqa: BLE001 - usage marking is best effort
                logger.warning(
                    "Late owned-operation success callback failed (type={})",
                    type(exc).__name__,
                )

        if (
            abandonment_reason == "caller_cancel"
            and operation_succeeded
            and on_cancel_result is not None
        ):
            try:
                cancel_result = on_cancel_result(operation_result)
                if inspect.isawaitable(cancel_result):
                    await cancel_result
            except BaseException as exc:  # noqa: BLE001 - usage marking is best effort
                logger.warning(
                    "Late owned-operation result callback failed (type={})",
                    type(exc).__name__,
                )

        if (
            abandonment_reason == "caller_cancel"
            and operation_succeeded
            and on_cancel_success is not None
        ):
            try:
                cancel_result = on_cancel_success()
                if inspect.isawaitable(cancel_result):
                    await cancel_result
            except BaseException as exc:  # noqa: BLE001 - usage marking is best effort
                logger.warning(
                    "Late owned-operation success callback failed (type={})",
                    type(exc).__name__,
                )

        try:
            cleanup_result = on_abandoned()
            if inspect.isawaitable(cleanup_result):
                await cleanup_result
        except BaseException as exc:  # noqa: BLE001 - cleanup is best effort and detached
            logger.warning(
                "Late owned-operation cleanup failed (type={})",
                type(exc).__name__,
            )

    cleanup_task: asyncio.Future[Any]
    try:
        cleanup_task = create_bounded_stream_task(
            cleanup_late_operation(),
            cleanup=True,
        )
    except BaseException:
        _discard_unawaited_close_result(awaitable)
        raise
    cleanup_task.add_done_callback(_observe_stream_task)

    try:
        operation_task = create_bounded_stream_task(awaitable)
    except BaseException:
        completed: asyncio.Future[Any] = loop.create_future()
        completed.set_result(None)
        operation_ready.set_result(completed)
        cleanup_decision.set_result(None)
        await asyncio.shield(cleanup_task)
        raise
    operation_ready.set_result(operation_task)

    def abandon(reason: str) -> None:
        if cleanup_claimed is not None:
            cleanup_claimed.set()
        if not cleanup_decision.done():
            cleanup_decision.set_result(reason)

    try:
        done, _pending = await asyncio.wait(
            {operation_task},
            timeout=float(timeout_seconds),
        )
    except asyncio.CancelledError:
        abandon("caller_cancel")
        raise

    if operation_task not in done:
        abandon("timeout")
        raise TimeoutError(timeout_message)

    if operation_task.cancelled():
        cleanup_decision.set_result(None)
        await asyncio.shield(cleanup_task)
        return operation_task.result()

    if (
        released_event is not None
        and not released_event.is_set()
        and isinstance(operation_task.exception(), TimeoutError)
    ):
        abandon("timeout")
    else:
        cleanup_decision.set_result(None)
        await asyncio.shield(cleanup_task)
    return operation_task.result()


def provider_payload_structural_error_code(value: Any) -> str | None:
    """Return a bounded error code from protocol-owned response envelopes."""

    seen: set[int] = set()

    def visit(item: Any) -> str | None:
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in seen:
                return None
            seen.add(identity)
            for nested in item:
                code = visit(nested)
                if code is not None:
                    return code
            return None
        if not isinstance(item, dict):
            return None

        identity = id(item)
        if identity in seen:
            return None
        seen.add(identity)
        normalized = normalize_provider_stream_error(item)
        if normalized is not None:
            return normalized.code

        for field in ("choices", "message", "delta"):
            if field in item:
                code = visit(item[field])
                if code is not None:
                    return code

        content = item.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    code = visit(block)
                    if code is not None:
                        return code
        return None

    return visit(value)


def provider_payload_has_structural_error(value: Any) -> bool:
    """Inspect protocol-owned response envelopes without classifying output text."""

    return provider_payload_structural_error_code(value) is not None


def provider_stream_error_allows_replay(value: Any) -> bool:
    """Return True only for a literal trusted pre-dispatch certificate."""
    normalized = normalize_provider_stream_error(value)
    return normalized is not None and normalized.replay_certified is True


def _observe_stream_task(task: asyncio.Future[Any]) -> None:
    """Consume a detached task result so late completion stays silent."""

    try:
        task.exception()
    except asyncio.CancelledError:
        return


async def cancel_stream_tasks_bounded(
    tasks: list[asyncio.Future[Any]] | tuple[asyncio.Future[Any], ...],
    timeout: float | None = None,
) -> None:
    """Cancel and briefly drain tasks without trusting cooperative cancellation."""

    pending = [task for task in tasks if task is not None and not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        done: set[asyncio.Future[Any]] = set()
        still_pending = set(pending)
        try:
            done, still_pending = await asyncio.wait(
                still_pending,
                timeout=max(
                    0.0,
                    STREAM_TASK_CANCEL_DRAIN_SECONDS if timeout is None else timeout,
                ),
            )
        finally:
            for task in done:
                _observe_stream_task(task)
            for task in still_pending:
                task.add_done_callback(_observe_stream_task)
    for task in tasks:
        if task is not None and task.done():
            _observe_stream_task(task)


async def await_stream_operation_bounded(
    awaitable: Any,
    timeout: float | None = None,
    *,
    cleanup: bool = False,
) -> Any:
    """Await an operation with a hard wall-clock bound, then detach if resistant."""

    budget = STREAM_CLEANUP_TIMEOUT_SECONDS if timeout is None else max(0.0, timeout)
    if budget <= 0:
        _discard_unawaited_close_result(awaitable)
        raise asyncio.TimeoutError
    task = create_bounded_stream_task(awaitable, cleanup=cleanup)
    try:
        done, _ = await asyncio.wait(
            {task},
            timeout=max(
                0.0,
                budget,
            ),
        )
    except asyncio.CancelledError:
        await cancel_stream_tasks_bounded([task])
        raise
    if task not in done:
        await cancel_stream_tasks_bounded([task])
        raise asyncio.TimeoutError
    return task.result()


def _discard_unawaited_close_result(value: Any) -> None:
    """Dispose of a late close awaitable without executing it on the wrong loop."""

    if inspect.iscoroutine(value):
        value.close()
    elif isinstance(value, asyncio.Future):
        value.cancel()


async def _invoke_sync_close_bounded(close: Callable[[], Any], timeout: float) -> Any:
    """Invoke a regular-def close off-loop and wait for its daemon lease release."""

    if timeout <= 0:
        raise asyncio.TimeoutError
    deadline = time.monotonic() + timeout
    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[Any] = loop.create_future()
    abandoned = threading.Event()
    delivered = threading.Event()
    worker_released = threading.Event()

    def deliver(value: Any = None, error: BaseException | None = None) -> None:
        try:
            if abandoned.is_set() or result_future.done():
                if error is None:
                    _discard_unawaited_close_result(value)
                return
            if error is not None:
                result_future.set_exception(error)
            else:
                result_future.set_result(value)
        finally:
            delivered.set()

    def worker() -> None:
        try:
            value = close()
        except BaseException as error:
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            try:
                loop.call_soon_threadsafe(deliver, None, error)
            except RuntimeError:
                return
        else:
            try:
                loop.call_soon_threadsafe(deliver, value, None)
            except RuntimeError:
                _discard_unawaited_close_result(value)
                return
        while not delivered.wait(0.05):
            if loop.is_closed():
                if "value" in locals():
                    _discard_unawaited_close_result(value)
                return

    start_bounded_stream_cleanup_daemon(
        worker,
        name="async-stream-close-invocation",
        released_event=worker_released,
    )
    value: Any = None
    value_delivered = False
    try:
        value = await await_stream_operation_bounded(
            result_future,
            max(0.0, deadline - time.monotonic()),
            cleanup=True,
        )
        value_delivered = True
        while not worker_released.is_set():
            if time.monotonic() >= deadline:
                abandoned.set()
                raise asyncio.TimeoutError
            await asyncio.sleep(0)
        return value
    except (asyncio.TimeoutError, asyncio.CancelledError):
        abandoned.set()
        if value_delivered:
            _discard_unawaited_close_result(value)
        raise
    except BaseException:
        while not worker_released.is_set():
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0)
        raise


async def invoke_stream_close_bounded(
    close: Callable[[], Any],
    timeout: float | None = None,
) -> Any:
    """Invoke and await a stream close without blocking the event-loop thread."""

    budget = STREAM_CLEANUP_TIMEOUT_SECONDS if timeout is None else max(0.0, timeout)
    if budget <= 0:
        raise asyncio.TimeoutError
    deadline = time.monotonic() + budget
    close_owner = getattr(close, "__self__", None)
    if inspect.iscoroutinefunction(close) or inspect.isasyncgen(close_owner):
        result = close()
    else:
        result = await _invoke_sync_close_bounded(close, budget)
    if not inspect.isawaitable(result):
        return result
    return await await_stream_operation_bounded(
        result,
        max(0.0, deadline - time.monotonic()),
        cleanup=True,
    )


async def invoke_owned_stream_close(
    close: Callable[[], Any],
    timeout: float | None = None,
) -> Any:
    """Close a late-owned stream without abandoning a resistant close worker.

    The caller must already hold bounded detached-cleanup capacity.  A sync
    close still receives a diagnostic deadline, but this helper retains that
    existing lease until its daemon really exits instead of nesting another
    cleanup-task reservation.
    """

    async def finish_close() -> Any:
        budget = STREAM_CLEANUP_TIMEOUT_SECONDS if timeout is None else timeout
        close_owner = getattr(close, "__self__", None)
        if inspect.iscoroutinefunction(close) or inspect.isasyncgen(close_owner):
            result = close()
        else:
            result = await await_bounded_daemon_with_timeout(
                close,
                pool=bounded_daemon_module.STREAM_CLEANUP_DAEMON_POOL,
                name="owned-stream-close",
                timeout_seconds=budget,
                timeout_message="owned-stream-close timed out",
                retain_result_after_timeout=True,
            )
        if inspect.isawaitable(result):
            return await result
        return result

    close_task = asyncio.create_task(finish_close())
    try:
        return await asyncio.shield(close_task)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if close_task.cancelled() or current is None or current.cancelling() == 0:
            raise
        while True:
            try:
                await asyncio.shield(close_task)
            except asyncio.CancelledError:
                if close_task.cancelled():
                    break
                continue
            except BaseException as exc:  # noqa: BLE001 - cancellation remains authoritative
                logger.debug(
                    "Cancelled owned stream close failed error_type={}",
                    type(exc).__name__,
                )
            break
        raise

_config = load_comprehensive_config()
# ConfigParser uses sections, check if Chat-Module section exists
_chat_config = {}
if _config and _config.has_section('Chat-Module'):
    _chat_config = dict(_config.items('Chat-Module'))


def _parse_int(value: Any, default: int, *, min_value: Optional[int] = None) -> int:
    try:
        if value is None:
            return default
        parsed = int(str(value).strip())
    except _STREAMING_NONCRITICAL_EXCEPTIONS:
        return default
    if min_value is not None and parsed < min_value:
        return min_value
    return parsed

# Timeout for idle connections (seconds)
STREAMING_IDLE_TIMEOUT = _parse_int(
    os.getenv('STREAMING_IDLE_TIMEOUT_SECONDS') or
    _chat_config.get('streaming_idle_timeout_seconds', 300),
    300,
    min_value=1,
)  # Default 5 minutes

# Heartbeat interval for long-running streams (seconds)
HEARTBEAT_INTERVAL = _parse_int(
    os.getenv('STREAMING_HEARTBEAT_INTERVAL_SECONDS') or
    _chat_config.get('streaming_heartbeat_interval_seconds', 30),
    30,
    min_value=0,
)

# Maximum response size in bytes (default 10MB) - configurable via env or config
MAX_RESPONSE_SIZE_BYTES = _parse_int(
    os.getenv('STREAMING_MAX_RESPONSE_SIZE_BYTES') or
    _chat_config.get('streaming_max_response_size_bytes', 10 * 1024 * 1024),
    10 * 1024 * 1024,
    min_value=1,
)

# Tool call accumulator max index to prevent memory exhaustion - configurable
MAX_TOOL_CALL_INDEX = _parse_int(
    os.getenv('STREAMING_MAX_TOOL_CALL_INDEX') or
    _chat_config.get('streaming_max_tool_call_index', 1000),
    1000,
    min_value=0,
)

# Maximum length for accumulated tool call arguments (in characters)
# This prevents OOM attacks from malicious streams with unbounded arguments
MAX_TOOL_ARGUMENT_LENGTH = _parse_int(
    os.getenv('STREAMING_MAX_TOOL_ARGUMENT_LENGTH') or
    _chat_config.get('streaming_max_tool_argument_length', 50_000),
    50_000,
    min_value=0,
)

# Thought signatures are opaque and independent of the configurable argument limit.
MAX_GOOGLE_THOUGHT_SIGNATURE_LENGTH = 100_000

# Maximum number of items in the full_response list to prevent unbounded growth
MAX_RESPONSE_LIST_LENGTH = _parse_int(
    os.getenv('STREAMING_MAX_RESPONSE_LIST_LENGTH') or
    _chat_config.get('streaming_max_response_list_length', 100_000),
    100_000,
    min_value=1,
)

# Offload sync iterators to a background thread to avoid blocking the event loop
try:
    STREAMING_SYNC_BRIDGE_ENABLED = is_truthy(str(
        os.getenv('STREAMING_SYNC_BRIDGE_ENABLED') or
        _chat_config.get('streaming_sync_bridge_enabled', 'true')
    ).lower())
except (ValueError, TypeError) as exc:
    logger.debug(f"Failed to parse STREAMING_SYNC_BRIDGE_ENABLED, using default: {exc}")
    STREAMING_SYNC_BRIDGE_ENABLED = True

try:
    STREAMING_SYNC_BRIDGE_MAX_QUEUE = int(
        os.getenv('STREAMING_SYNC_BRIDGE_MAX_QUEUE') or
        _chat_config.get('streaming_sync_bridge_max_queue', 32)
    )
except (ValueError, TypeError) as exc:
    logger.debug(f"Failed to parse STREAMING_SYNC_BRIDGE_MAX_QUEUE, using default: {exc}")
    STREAMING_SYNC_BRIDGE_MAX_QUEUE = 32
if STREAMING_SYNC_BRIDGE_MAX_QUEUE <= 0:
    STREAMING_SYNC_BRIDGE_MAX_QUEUE = 32

try:
    _include_meta_raw = (
        os.getenv("CHAT_STREAM_INCLUDE_METADATA")
        or _chat_config.get("chat_stream_include_metadata")
        or "true"
    )
    CHAT_STREAM_INCLUDE_METADATA = is_truthy(_include_meta_raw)
except (ValueError, TypeError) as exc:
    logger.debug(f"Failed to parse CHAT_STREAM_INCLUDE_METADATA, using default: {exc}")
    CHAT_STREAM_INCLUDE_METADATA = True

#######################################################################################################################
#
# Functions:

async def _async_iter_sync_stream(
    stream: Iterator[Any],
    *,
    queue_maxsize: int = STREAMING_SYNC_BRIDGE_MAX_QUEUE,
    admission_event: threading.Event | None = None,
    cleanup_claimed: threading.Event | None = None,
) -> AsyncIterator[Any]:
    """Bridge a sync iterator onto the event loop without blocking it.

    Spawns a daemon thread to consume the sync iterator, passing chunks
    through an asyncio.Queue for non-blocking async consumption.

    Args:
        stream: A synchronous iterator to bridge.
        queue_maxsize: Maximum queue depth for backpressure (default: 32).

    Yields:
        Items from the sync iterator, now available asynchronously.

    Raises:
        Exception: Re-raises any exception that occurred in the sync iterator.
    """
    loop = asyncio.get_running_loop()
    maxsize = max(int(queue_maxsize or 0), 1)
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=maxsize)
    stop_event = threading.Event()
    worker_released = threading.Event()

    state_lock = threading.Lock()
    pending_put: concurrent.futures.Future[None] | None = None
    close_claimed = False
    close_in_progress = False
    close_deferred = False

    def _queue_put(item: tuple[str, Any]) -> None:
        nonlocal pending_put
        with state_lock:
            if loop.is_closed():
                stop_event.set()
            if stop_event.is_set():
                return
            put = queue.put(item)
            try:
                pending_put = fut = asyncio.run_coroutine_threadsafe(put, loop)
            except RuntimeError as exc:
                put.close()
                stop_event.set()
                logger.debug("Stream queue unavailable error_type={}", type(exc).__name__)
                return
        try:
            while not loop.is_closed():
                try:
                    fut.result(timeout=1.0)
                    return
                except concurrent.futures.TimeoutError:
                    continue
        except concurrent.futures.CancelledError:
            return
        finally:
            with state_lock:
                pending_put = None

    def _safe_stream_failure(error: BaseException) -> SanitizedProviderStreamError:
        try:
            return sanitized_provider_stream_exception(error)
        except BaseException as sanitize_error:  # noqa: BLE001 - untrusted exception metadata
            logger.debug(
                "Sync stream failure normalization failed error_type={}",
                type(sanitize_error).__name__,
            )
            return sanitized_provider_stream_exception("provider_unavailable")

    def _close_once(*, from_worker: bool = False) -> SanitizedProviderStreamError | None:
        nonlocal close_claimed, close_in_progress, close_deferred
        while True:
            with state_lock:
                if close_claimed:
                    if from_worker and close_in_progress:
                        close_deferred = True
                    return None
                close_claimed = True
                close_in_progress = True
            try:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            except ValueError as exc:
                if "generator already executing" in str(exc).lower():
                    retry_now = False
                    with state_lock:
                        close_in_progress = False
                        if close_deferred:
                            close_deferred = False
                            close_claimed = False
                            retry_now = True
                        else:
                            close_claimed = False
                    if retry_now:
                        continue
                    return None
                with state_lock:
                    close_in_progress = False
                    close_deferred = False
                logger.debug(
                    "Exception while closing bridged sync stream stream_type={} error_type={}",
                    type(stream).__name__,
                    type(exc).__name__,
                )
                return _safe_stream_failure(exc)
            except BaseException as exc:  # noqa: BLE001 - close is an adapter boundary
                with state_lock:
                    close_in_progress = False
                    close_deferred = False
                logger.debug(
                    "Exception while closing bridged sync stream stream_type={} error_type={}",
                    type(stream).__name__,
                    type(exc).__name__,
                )
                return _safe_stream_failure(exc)
            with state_lock:
                close_in_progress = False
                close_deferred = False
            return None

    def _consume_stream() -> None:
        failure: SanitizedProviderStreamError | None = None
        try:
            iterator = iter(stream)
            while not stop_event.is_set():
                try:
                    chunk = next(iterator)
                except StopIteration:
                    break
                _queue_put(("data", chunk))
        except BaseException as exc:  # noqa: BLE001 - arbitrary adapters are untrusted
            failure = _safe_stream_failure(exc)

        close_failure = _close_once(from_worker=True)
        if failure is None:
            failure = close_failure

        try:
            if failure is not None:
                _queue_put(("error", failure))
            _queue_put(("done", None))
        except BaseException as exc:  # noqa: BLE001 - daemon exceptions must be consumed
            logger.debug(
                "Sync stream bridge finalization failed error_type={}",
                type(exc).__name__,
            )

    def _worker() -> None:
        try:
            _consume_stream()
        except BaseException as exc:  # noqa: BLE001 - never leak daemon failures
            logger.debug(
                "Sync stream bridge worker failed error_type={}",
                type(exc).__name__,
            )
            with contextlib.suppress(BaseException):
                _queue_put(
                    (
                        "error",
                        sanitized_provider_stream_exception("provider_unavailable"),
                    )
                )
                _queue_put(("done", None))

    try:
        start_bounded_stream_daemon(
            _worker,
            name="sync-stream-bridge",
            released_event=worker_released,
        )
    except DaemonCapacityError:
        if cleanup_claimed is not None:
            cleanup_claimed.set()
        await _close_unstarted_sync_stream_bounded(stream)
        raise
    if admission_event is not None:
        admission_event.set()

    try:
        while True:
            kind, payload = await queue.get()
            if kind == "data":
                yield payload
            elif kind == "error":
                # The worker queues a terminal error only after provider
                # iteration and close have finished. Preserve that ownership
                # boundary through the pool's lease-release epilogue so an
                # immediate retry cannot fail admission on the prior attempt.
                while not worker_released.is_set():
                    await asyncio.sleep(0)
                raise payload
            elif kind == "done":
                break
    finally:
        # Interrupt a full queue immediately. Only a blocked reader needs a
        # separate closer. A running Python generator must close on its own thread.
        with state_lock:
            stop_event.set()
            put = pending_put
            interrupt_read = put is None and not close_claimed and not inspect.isgenerator(stream)
        if put is not None:
            put.cancel()
        close_released = None
        if interrupt_read:
            close_released = threading.Event()
            try:
                start_bounded_stream_cleanup_daemon(
                    _close_once, name="sync-stream-interrupt", released_event=close_released
                )
            except DaemonCapacityError:
                logger.debug("No cleanup slot available to interrupt sync stream read")
                close_released = None
        deadline = time.monotonic() + STREAM_CLEANUP_TIMEOUT_SECONDS
        while not worker_released.is_set() or (close_released is not None and not close_released.is_set()):
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.001)


async def _close_unstarted_sync_stream_bounded(stream: Any) -> None:
    """Close an unstarted sync stream off-loop when bounded capacity is available."""

    close_fn = getattr(stream, "close", None)
    if not callable(close_fn):
        return
    deadline = time.monotonic() + STREAM_CLEANUP_TIMEOUT_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning(
                "Unstarted sync stream close skipped: daemon capacity remained exhausted"
            )
            return
        try:
            await invoke_stream_close_bounded(close_fn, remaining)
            return
        except DaemonCapacityError:
            await asyncio.sleep(0)
            continue
        except asyncio.TimeoutError:
            logger.debug("Unstarted sync stream close exceeded bounded timeout")
            return
        except _STREAMING_NONCRITICAL_EXCEPTIONS as close_error:
            logger.debug(
                "Unstarted sync stream close failed stream_type={} error_type={}",
                type(stream).__name__,
                type(close_error).__name__,
            )
            return


# Settlement writes that may outlive the stream which started them. The set holds
# strong references so the event loop cannot garbage-collect a pending write.
_DETACHED_SETTLEMENTS: set[asyncio.Future[Any]] = set()
STREAM_SETTLEMENT_TASK_MAX_ACTIVE = daemon_capacity_from_env(
    "CHAT_STREAM_SETTLEMENT_MAX_TASKS",
    default=256,
)


def is_empty_choices_usage_chunk(chunk: Any) -> bool:
    """Whether ``chunk`` is OpenAI's stream usage chunk: empty ``choices`` and a usage block (TASK-13951).

    OpenAI sends it only to a client that asks (``stream_options.include_usage``), so a stream forwarder sends
    it on only then. ``chunk`` is a parsed payload, or the text of one SSE line (``data: {...}``) or bare JSON.
    Anything else, malformed or non-JSON text included, is not one. Never raises.
    """
    if isinstance(chunk, (str, bytes, bytearray)):
        try:
            text = (chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else chunk).strip()
            if text[:5].lower() == "data:":
                text = text[5:]
            chunk = json.loads(text)
        except (ValueError, RecursionError):
            return False
    return isinstance(chunk, dict) and chunk.get("choices") == [] and chunk.get("usage") is not None


def _accepts_keyword(callback: Any, name: str) -> bool:
    """Return whether ``callback`` can take ``name`` as a keyword argument."""

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == name and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


async def _invoke_partial_save(
    callback: Callable[..., Any],
    text: str,
    generation: dict[str, Any],
) -> Any:
    result = callback(text, generation=generation)
    if inspect.isawaitable(result):
        result = await result
    return result


def start_detached_settlement(operation: Callable[[], Any]) -> asyncio.Future[Any] | None:
    """Start a settlement write in its own task that no stream cancellation reaches.

    A client disconnect reaches the stream through Starlette's anyio task
    group. anyio cancellation is level-triggered: every ``await`` inside the
    cancelled scope is cancelled again, so a write awaited from a ``finally``
    there never finishes. Stream cleanup also runs under 50 ms deadlines that
    cancel the closing task, and callers reuse or close the generator as soon as
    its task was cancelled.

    The write therefore runs in a separate task that is not part of any cancel
    scope and that nothing cancels. A module-level set holds a strong reference
    until it finishes. Callers that still have a connected client may wait for
    it through ``asyncio.shield``; a cancelled stream must not wait at all.

    Args:
        operation: Zero-argument callable returning the coroutine to run. It
            must handle its own errors.

    Returns:
        The running task, or None when too many settlements are already pending.
    """

    if len(_DETACHED_SETTLEMENTS) >= STREAM_SETTLEMENT_TASK_MAX_ACTIVE:
        return None
    task = asyncio.ensure_future(operation())
    _DETACHED_SETTLEMENTS.add(task)
    task.add_done_callback(_DETACHED_SETTLEMENTS.discard)
    task.add_done_callback(_observe_stream_task)
    return task


def _stream_structural_error_code(value: Any) -> str | None:
    nested_code = provider_payload_structural_error_code(value)
    if nested_code is not None:
        return nested_code
    if not isinstance(value, (str, bytes)):
        normalized = normalize_provider_stream_error(value)
        return normalized.code if normalized is not None else None
    raw_value = (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else value
    )
    for raw_line in raw_value.splitlines():
        candidate = raw_line.lstrip("\ufeff\u200b\u200c\u200d\u2060").strip()
        if not candidate.startswith("data:"):
            continue
        try:
            data = json.loads(candidate[len("data:") :].strip())
        except _STREAMING_NONCRITICAL_EXCEPTIONS:
            continue
        nested_code = provider_payload_structural_error_code(data)
        if nested_code is not None:
            return nested_code
    return None


class _TextTransformStopped(Exception):
    """Carry a synchronous clean-stop signal across a coroutine boundary."""


async def _decoded_stream(source: AsyncIterable[Any], *, strict_utf8: bool) -> AsyncIterator[tuple[Any, bool]]:
    """Keep trusted local frames and structured adapter objects out of the wire decoder."""
    decoder = ProviderStreamDecoder(strict_utf8=strict_utf8)
    async for chunk in source:
        if is_trusted_local_stream_frame(chunk) or not isinstance(chunk, (str, bytes, bytearray)):
            for line in decoder.feed(b"", final=True):
                yield line
            yield chunk, False
        else:
            for line in decoder.feed(chunk):
                yield line
    for line in decoder.feed(b"", final=True):
        yield line


async def _apply_text_transform(transform: Callable[[str], str | Awaitable[str]], text: str) -> str:
    """Support synchronous transforms and callables returning actual awaitables."""
    try:
        result = transform(text)
    except StopIteration:
        raise _TextTransformStopped from None
    if inspect.isawaitable(result):
        result = await result
    return result


async def _flush_text_transform(transform: object) -> str:
    """Await a transform's optional flush with the same contract as a delta."""
    flush = getattr(transform, "flush", None)
    if not callable(flush):
        return ""
    result = flush()
    if inspect.isawaitable(result):
        result = await result
    if not isinstance(result, str):
        raise TypeError("Text transform flush must return a string")
    return result


def _complete_indexed_text_choices(choices: list[Any]) -> bool:
    """Recognize a completed generation sent as one indexed SSE frame."""
    return len(choices) > 1 and all(
        isinstance(choice, dict)
        and type(choice.get("index")) is int
        and choice["index"] == index
        and choice.get("finish_reason") == "stop"
        and isinstance(delta := choice.get("delta"), dict)
        and delta.keys() == {"content"}
        and isinstance(delta["content"], str)
        for index, choice in enumerate(choices)
    )


class StreamingResponseHandler:
    """
    Handles streaming responses with proper error handling, cleanup, and timeouts.

    This class is designed to be thread-safe for concurrent state access through
    the use of an asyncio.Lock for state modifications.
    """

    def __init__(
        self,
        conversation_id: str,
        model_name: str,
        idle_timeout: int = STREAMING_IDLE_TIMEOUT,
        heartbeat_interval: int = HEARTBEAT_INTERVAL,
        max_response_size: int = MAX_RESPONSE_SIZE_BYTES,
        text_transform: Callable[[str], str | Awaitable[str]] | None = None,
    ):
        """
        Initialize the streaming response handler.

        Args:
            conversation_id: ID of the conversation
            model_name: Name of the model being used
            idle_timeout: Timeout for idle connections in seconds
            heartbeat_interval: Interval for sending heartbeat messages
            max_response_size: Maximum response size in bytes
        """
        self.conversation_id = conversation_id
        self.model_name = model_name
        self.idle_timeout = idle_timeout
        self.heartbeat_interval = heartbeat_interval
        self.max_response_size = max_response_size
        self.last_activity = time.monotonic()
        self._idle_expired = False
        self._upstream_finished = False
        self.is_cancelled = False
        self.full_response: list[str] = []
        self.provider_reasoning: list[str] | None = None
        self.provider_reasoning_length = 0
        self.reasoning_open = False
        self.retain_reasoning = False
        self.response_size = 0
        self.error_occurred = False
        self._moderation_failed = False
        self._moderation_error_emitted = False
        # Optional transform to apply to textual deltas before emission (e.g., moderation redaction)
        self.text_transform = text_transform
        # Track whether a terminal [DONE] was already sent (directly or via transform-combined payload)
        self.done_sent = False
        # Track upstream DONE so we can defer the terminal sentinel until after metadata.
        self.upstream_done_received = False
        # OpenAI-compatible SSE is successful only after semantic output and a
        # valid finish reason. These fields are request-local by construction.
        self.openai_sse_seen = False
        self.semantic_output_seen = False
        self.valid_finish_received = False
        self.defer_provider_finish = False
        self._deferred_frames: list[str] = []
        self._deferred_bytes = 0
        # Accumulate tool/function call deltas for persistence once the stream completes
        self.tool_call_accumulator: dict[int, dict[str, Any]] = {}
        self.tool_call_order: list[int] = []
        self.function_call_accumulator: Optional[dict[str, Any]] = None
        self.visual_calls = VisualCalls(None)
        self.saved_message_id: Optional[str] = None
        self.history_persistence_ack = False
        self.selected_text_event_is_supported: Callable[[Any], bool] | None = None
        self.system_message_id: Optional[str] = None
        self.user_message_id: Optional[str] = None
        self.continuation_metadata: Optional[dict[str, Any]] = None
        # Settlement metadata (D7 P2). finish_reason/usage come from the provider;
        # stop_requested distinguishes a deliberate stop from a dropped client;
        # provider_interrupted marks a provider failure after the stream started,
        # as opposed to a local policy, size or transform failure.
        self.finish_reason: Optional[str] = None
        self.usage: Optional[dict[str, int]] = None
        # Structured retained thinking & run-bound provider continuation (D03 / ADR-138).
        self.retained_thinking_blocks: list[dict[str, Any]] = []
        self.retained_thinking_size = 0
        self.provider_continuation: Optional[dict[str, Any]] = None
        # The provider's whole usage block (tier, cache counts, cost), read as the
        # provider-level recorder reads it; it goes to the usage record, not to metadata.
        self.stream_usage = _StreamUsage()
        # OpenAI sends a usage chunk with empty choices only to a client that asks
        # (stream_options.include_usage); the chat pipeline sets False when its client did not.
        self.forward_usage_chunk = True
        self.stop_requested = False
        self.provider_interrupted = False
        self._settlement_started = False
        # Lock for thread-safe state modifications
        self._state_lock = asyncio.Lock()

    def _attach_stream_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return payload
        payload.pop(MODE_FIELD, None)
        payload.pop(STATE_FIELD, None)
        if self.history_persistence_ack:
            # These fields are owned by admission/settlement, never by the provider.
            payload.pop("tldw_history_admission_v1", None)
            payload.pop("tldw_message_id", None)
            payload.pop("tldw_user_message_id", None)
            payload.pop("tldw_conversation_id", None)
            if self.user_message_id:
                payload["tldw_user_message_id"] = self.user_message_id
            if self.conversation_id:
                payload["tldw_conversation_id"] = self.conversation_id
            if self.saved_message_id:
                payload["tldw_message_id"] = self.saved_message_id
                payload["tldw_conversation_id"] = self.conversation_id
        elif self.user_message_id:
            # Discard the provider's value and its position. With metadata enabled
            # the server receipt follows the conversation and system IDs below.
            payload.pop("tldw_user_message_id", None)
        if not CHAT_STREAM_INCLUDE_METADATA:
            if self.user_message_id:
                payload["tldw_user_message_id"] = self.user_message_id
            return payload
        if self.conversation_id:
            payload.setdefault("conversation_id", self.conversation_id)
            payload.setdefault("tldw_conversation_id", self.conversation_id)
        if self.system_message_id:
            payload.setdefault("tldw_system_message_id", self.system_message_id)
        if self.user_message_id:
            payload["tldw_user_message_id"] = self.user_message_id
        if self.saved_message_id:
            payload.setdefault("tldw_message_id", self.saved_message_id)
        if self.continuation_metadata:
            payload.setdefault("tldw_continuation", self.continuation_metadata)
        return payload

    def _parse_save_callback_result(self, save_result: Any) -> tuple[Optional[str], list[dict[str, Any]]]:
        """Normalize save-callback return payload.

        Supported return values:
        - `"message_id"` string (legacy)
        - `{"saved_message_id": "...", "events": [{"event": "...", "data": {...}}]}`
        """
        saved_message_id: Optional[str] = None
        extra_events: list[dict[str, Any]] = []

        if isinstance(save_result, str):
            normalized = save_result.strip()
            if normalized:
                saved_message_id = normalized
            return saved_message_id, extra_events

        if not isinstance(save_result, dict):
            return saved_message_id, extra_events

        raw_id = save_result.get("saved_message_id")
        if raw_id is None:
            raw_id = save_result.get("message_id")
        if isinstance(raw_id, str):
            normalized = raw_id.strip()
            if normalized:
                saved_message_id = normalized

        raw_events = save_result.get("events")
        if raw_events is None:
            raw_events = save_result.get("extra_events")
        if raw_events is None:
            raw_events = save_result.get("loop_events")
        if not isinstance(raw_events, list):
            return saved_message_id, extra_events

        for raw_event in raw_events:
            if not isinstance(raw_event, dict):
                continue
            raw_name = raw_event.get("event")
            event_name = raw_name.strip() if isinstance(raw_name, str) else ""
            if not event_name:
                continue
            if "data" not in raw_event:
                continue
            extra_events.append({"event": event_name, "data": raw_event.get("data")})

        return saved_message_id, extra_events

    def update_activity(self):
        """Update the last activity timestamp."""
        self.last_activity = time.monotonic()

    def idle_remaining(self) -> float:
        """Seconds to the next idle deadline, independent of wall-clock corrections."""
        return max(0.0, self.last_activity + self.idle_timeout - time.monotonic())

    def is_timed_out(self) -> bool:
        """Check if the stream has timed out due to inactivity."""
        return self.idle_remaining() == 0

    def cancel(self):
        """Mark the stream as cancelled."""
        self.is_cancelled = True
        logger.info(f"Stream cancelled for conversation {self.conversation_id}")

    def request_stop(self) -> None:
        """Stop generation on purpose; the partial reply settles as ``stopped``.

        The stream notices the request before it processes the next provider
        chunk. Dropped connections call ``cancel`` instead and settle as
        ``interrupted``.
        """
        self.stop_requested = True
        self.cancel()

    def _record_usage(self, value: Any) -> None:
        usage = sanitize_usage(value)
        if usage:
            self.usage = usage

    def generation_status(self) -> str:
        """Return how generation ended, using the ``generation_metadata`` vocabulary."""
        if self.finish_reason == "length":
            return GENERATION_STATUS_LENGTH
        if self.stop_requested:
            return GENERATION_STATUS_STOPPED
        if self.is_cancelled or self.error_occurred:
            return GENERATION_STATUS_INTERRUPTED
        return GENERATION_STATUS_COMPLETE

    @staticmethod
    def _has_thinking_or_signature_delta(
        delta: Mapping[str, Any],
        *,
        extra_reasoning: Any = None,
    ) -> bool:
        """Return True if a stream delta carries any thinking, redacted thinking, or signature field."""
        if isinstance(extra_reasoning, str) and extra_reasoning:
            return True
        return any(
            delta.get(field) not in (None, "", [], {})
            for field in (
                "reasoning_content",
                "reasoning",
                "reasoning_details",
                "thinking",
                "analysis",
                "signature",
                "thinking_signature",
                "redacted_thinking",
            )
        )

    def _attach_signature_to_open_thinking_block(self, sig: str) -> bool:
        """Attach a trailing/standalone signature to the most recent open unsigned thinking block."""
        for blk in reversed(self.retained_thinking_blocks):
            if blk.get("type") != "redacted_thinking" and not blk.get("signature"):
                blk["signature"] = sig
                self.retained_thinking_size += len(sig)
                return True
        return False

    def _append_thinking_piece(self, blk_type: str, text: str, sig: str | None) -> None:
        """Append thinking text to the open unsigned block of matching type or start a new block."""
        if (
            self.retained_thinking_blocks
            and self.retained_thinking_blocks[-1].get("type") == blk_type
            and not self.retained_thinking_blocks[-1].get("signature")
        ):
            self.retained_thinking_blocks[-1]["text"] = (
                self.retained_thinking_blocks[-1].get("text", "") + text
            )
            if sig:
                self.retained_thinking_blocks[-1]["signature"] = sig
                self.retained_thinking_size += len(sig)
        else:
            blk: dict[str, Any] = {"type": blk_type, "text": text}
            if sig:
                blk["signature"] = sig
                self.retained_thinking_size += len(sig)
            self.retained_thinking_blocks.append(blk)
        self.retained_thinking_size += len(text)

    def _accumulate_thinking_delta(
        self,
        delta: Mapping[str, Any],
        *,
        extra_reasoning: Any = None,
    ) -> None:
        """Accumulate structured reasoning/thinking & signature deltas within bounded memory (D03)."""
        max_budget = min(int(self.max_response_size or 131_072), 131_072)
        if self.retained_thinking_size >= max_budget:
            return
        raw_redacted = delta.get("redacted_thinking")
        if raw_redacted not in (None, "", {}):
            data = (
                raw_redacted.get("data")
                if isinstance(raw_redacted, Mapping)
                else raw_redacted
            )
            if isinstance(data, str) and data:
                self.retained_thinking_blocks.append({"type": "redacted_thinking", "data": data})
                self.retained_thinking_size += len(data)
        raw_details = delta.get("reasoning_details")
        if isinstance(raw_details, list):
            for item in raw_details:
                if not isinstance(item, Mapping):
                    continue
                detail_type = str(item.get("type") or "reasoning").strip().lower()
                if detail_type in {"reasoning.encrypted", "redacted_thinking"}:
                    data = item.get("data") or item.get("encrypted") or item.get("text")
                    if isinstance(data, str) and data:
                        self.retained_thinking_blocks.append({"type": "redacted_thinking", "data": data})
                        self.retained_thinking_size += len(data)
                else:
                    text = item.get("text") or item.get("thinking") or item.get("summary")
                    sig = item.get("signature") if isinstance(item.get("signature"), str) and item.get("signature") else None
                    if isinstance(text, str) and text:
                        blk_type = "thinking" if detail_type == "thinking" else "reasoning"
                        self._append_thinking_piece(blk_type, text, sig)
                    elif sig:
                        self._attach_signature_to_open_thinking_block(sig)
            return
        raw_sig = delta.get("thinking_signature") or delta.get("signature")
        sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
        matched_scalar = False
        for field_name, blk_type in (
            ("thinking", "thinking"),
            ("reasoning_content", "reasoning"),
            ("reasoning", "reasoning"),
            ("analysis", "reasoning"),
        ):
            piece = delta.get(field_name)
            if isinstance(piece, str) and piece:
                self._append_thinking_piece(blk_type, piece, sig)
                matched_scalar = True
                break
        if not matched_scalar and isinstance(extra_reasoning, str) and extra_reasoning:
            self._append_thinking_piece("reasoning", extra_reasoning, sig)
            matched_scalar = True
        if not matched_scalar and sig:
            self._attach_signature_to_open_thinking_block(sig)

    def _record_provider_continuation(self, payload: Mapping[str, Any]) -> None:
        """Capture optional run-bound continuation handles from provider SSE payloads."""
        if not isinstance(payload, Mapping):
            return
        explicit = payload.get(PROVIDER_CONTINUATION_KEY)
        if isinstance(explicit, Mapping):
            self.provider_continuation = dict(explicit)
            return
        updates: dict[str, Any] = {}
        for key in ("response_id", "previous_response_id", "thread_id", "state_token"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                updates[key] = val.strip()
        resp_id = payload.get("id")
        if "response_id" not in updates and isinstance(resp_id, str) and resp_id.startswith("resp_"):
            updates["response_id"] = resp_id
        if updates:
            current = dict(self.provider_continuation or {})
            current.update(updates)
            current["run_scoped"] = True
            self.provider_continuation = current

    def generation_snapshot(self) -> dict[str, Any]:
        """Return the generation metadata the stream itself observed."""
        snapshot: dict[str, Any] = {"generation_status": self.generation_status()}
        if self.finish_reason:
            snapshot["finish_reason"] = self.finish_reason
        if self.usage:
            snapshot["usage"] = dict(self.usage)
        if self.retained_thinking_blocks:
            all_signed = all(
                (blk.get("type") == "redacted_thinking" and bool(blk.get("data")))
                or bool(blk.get("signature"))
                for blk in self.retained_thinking_blocks
            )
            cleaned_thinking = sanitize_retained_thinking(
                {
                    "blocks": self.retained_thinking_blocks,
                    "model_id": self.model_name,
                    "signature_intact": all_signed,
                    "integrity_digest": compute_thinking_blocks_digest(self.retained_thinking_blocks),
                }
            )
            if cleaned_thinking is not None:
                snapshot[RETAINED_THINKING_KEY] = cleaned_thinking
        if self.provider_continuation:
            snapshot[PROVIDER_CONTINUATION_KEY] = dict(self.provider_continuation)
        return snapshot

    def _save_callback_kwargs(self, save_callback: Callable[..., Any]) -> dict[str, Any]:
        """The keywords ``save_callback`` accepts: the generation snapshot and what the stream received."""
        kwargs: dict[str, Any] = {}
        if _accepts_keyword(save_callback, "generation"):
            kwargs["generation"] = self.generation_snapshot()
        if _accepts_keyword(save_callback, "stream_usage"):
            kwargs["stream_usage"] = self.stream_usage
        if self.provider_reasoning and _accepts_keyword(save_callback, "provider_reasoning"):
            kwargs["provider_reasoning"] = "".join(self.provider_reasoning)
        return kwargs

    def _partial_settlement_eligible(self) -> bool:
        """Whether an unfinished reply should be kept.

        Kept: the client went away or a stop was requested, or the provider
        failed after the stream started. Not kept: local failures such as a
        moderation block, a transform failure or the response size limit.
        """
        if self._moderation_failed:
            return False
        if self.provider_interrupted:
            return True
        return self.is_cancelled and not self.error_occurred

    def _append_response_content(self, text: str, *, reasoning: bool = False, retain: bool = True) -> bool:
        """Append one text delta and account for a pending closing delimiter."""
        if not text:
            return True
        if reasoning:
            text = text.replace("&", "&#x000026;").replace("<", "&#x00003c;")
        if retain and reasoning != self.reasoning_open:
            text = ("<think>" if reasoning else "</think>") + text
        size = len(text.encode("utf-8"))
        closing_size = len("</think>") if reasoning else 0
        if self.response_size + size + closing_size > self.max_response_size:
            return False
        if len(self.full_response) >= MAX_RESPONSE_LIST_LENGTH:
            logger.warning(
                f"Response list length exceeded max ({MAX_RESPONSE_LIST_LENGTH}) for {self.conversation_id}"
            )
            return False
        if retain:
            self.full_response.append(text)
            self.reasoning_open = reasoning
        self.response_size += size
        return True

    def _response_text(self) -> str:
        """Close a trailing thinking block without changing the forwarded SSE."""
        return "".join(self.full_response) + ("</think>" if self.reasoning_open else "")

    def _response_size_error(self) -> str:
        payload = {"error": {"message": "Response size limit exceeded"}}
        self._attach_stream_metadata(payload)
        self.error_occurred = True
        return sse_data(payload)

    def _alternative_tails(self, choices: list[dict[str, Any]] | None = None) -> list[str]:
        """Release buffered alternatives before their finish frames or a bare DONE."""
        pending = getattr(self.text_transform, "alternatives", None)
        if not isinstance(pending, dict) or not pending:
            return []
        indexes = (
            list(pending)
            if choices is None
            else [
                choice.get("index", pos)
                for pos, choice in enumerate(choices)
                if choice.get("finish_reason") is not None
            ]
        )
        frames = []
        for index in indexes:
            tail = pending.pop(index, "")
            if tail:
                payload = {"choices": [{"index": index, "delta": {"content": tail}}]}
                self._attach_stream_metadata(payload)
                frames.append(sse_data(payload))
        return frames

    def _append_provider_frame(self, data: Any, outputs: list[str]) -> bool:
        """Keep deltas live and stage terminal frames for the local settlement verdict."""
        if not self.defer_provider_finish or not self.valid_finish_received or not isinstance(data, dict):
            outputs.append(sse_data(data))
            return False

        choices = data.get("choices")
        finished = (
            [choice for choice in choices if choice.get("finish_reason") is not None]
            if isinstance(choices, list) else []
        )
        if finished and isinstance(choices, list):
            live = [
                choice if choice.get("finish_reason") is None else {**choice, "finish_reason": None}
                for choice in choices
                if choice.get("finish_reason") is None or choice.get("delta")
            ]
            if live:
                live_data = {**data, "choices": live}
                live_data.pop("usage", None)
                outputs.append(sse_data(live_data))
                data = {**data, "choices": [{**choice, "delta": {}} for choice in finished]}
                data.pop("additional_kwargs", None)
        elif not is_empty_choices_usage_chunk(data):
            outputs.append(sse_data(data))
            return False

        frame = sse_data(data)
        self._deferred_bytes += len(frame.encode("utf-8"))
        if self._deferred_bytes > self.max_response_size:
            outputs.append(self._response_size_error())
            return True
        self._deferred_frames.append(frame)
        return False

    def _save_event_frames(self, events: list[dict[str, Any]]) -> Iterator[str]:
        for event_entry in events:
            event_name = str(event_entry.get("event") or "").strip()
            payload_obj = event_entry.get("data")
            if not event_name or payload_obj is None:
                continue
            try:
                if isinstance(payload_obj, dict):
                    payload = dict(payload_obj)
                    self._attach_stream_metadata(payload)
                    payload_json = json.dumps(payload)
                else:
                    payload_json = json.dumps(payload_obj, default=str)
                yield f"event: {event_name}\ndata: {payload_json}\n\n"
            except _STREAMING_NONCRITICAL_EXCEPTIONS as event_err:
                logger.debug(
                    "Skipping extra stream event {} for {} error_type={}",
                    event_name,
                    self.conversation_id,
                    type(event_err).__name__,
                )

    def _stop_for_moderation_failure(self) -> None:
        """Latch before any flush or settlement can observe a successful state."""
        self._moderation_failed = True
        self.error_occurred = True
        self.provider_interrupted = False
        self.text_transform = None
        self._deferred_frames.clear()

    def _moderation_error_frame(self) -> str:
        self._stop_for_moderation_failure()
        self._moderation_error_emitted = True
        payload = {
            "error": {
                "message": "Moderation is currently unavailable",
                "type": "moderation_unavailable",
                "code": "moderation_unavailable",
            }
        }
        self._attach_stream_metadata(payload)
        return _trusted_local_stream_frame(sse_data(payload))

    async def _absorb_transform_tail(self) -> bool:
        """Fold text a transform still holds back into the partial reply.

        The moderation transform holds back the end of the reply so it can
        check patterns that span chunks. That text was already checked as part
        of the chunk that produced it, so it belongs to the partial reply.

        Returns:
            False when the transform refuses the tail on policy grounds, in
            which case no partial reply may be saved.
        """
        flush_fn = getattr(self.text_transform, "flush", None)
        if not callable(flush_fn):
            return True
        try:
            tail = await _flush_text_transform(self.text_transform)
        except ModerationExecutionError:
            self._stop_for_moderation_failure()
            return False
        except StopStreamWithError:
            return False
        except _STREAMING_NONCRITICAL_EXCEPTIONS as flush_err:
            logger.debug(
                "text_transform flush before partial settlement failed error_type={}",
                type(flush_err).__name__,
            )
            return True
        if tail:
            self._append_response_content(str(tail))
        return True

    async def _start_partial_settlement(
        self,
        partial_save_callback: Callable[..., Any],
    ) -> asyncio.Future[Any] | None:
        """Hand the reply produced so far to a write that cancellation cannot abort.

        First await the transform tail. Only after that succeeds can a detached
        write start; cancellation or a failed flush cannot publish an unchecked
        tail. It starts at most one write per stream.

        Returns:
            The detached write, or None when there is nothing to keep, the
            write was already started, or the reply may not be saved.
        """
        if self._settlement_started:
            return None
        if not self._partial_settlement_eligible() or not self.has_accumulated_output():
            return None
        self._settlement_started = True
        if not await self._absorb_transform_tail():
            return None
        partial_text = self._response_text()
        if not partial_text.strip():
            return None
        generation = self.generation_snapshot()
        conversation_id = self.conversation_id

        async def settle() -> Any:
            try:
                result = await _invoke_partial_save(partial_save_callback, partial_text, generation)
            except ModerationExecutionError:
                self._stop_for_moderation_failure()
                return None
            except Exception as partial_err:  # noqa: BLE001 - persistence must not break stream cleanup
                logger.error(
                    "Failed to save partial streaming response for {} error_type={}",
                    conversation_id,
                    type(partial_err).__name__,
                )
                return None
            logger.info(
                "Saved partial streaming response for {} (status={}, text_len={})",
                conversation_id,
                generation["generation_status"],
                len(partial_text),
            )
            return result

        settlement = start_detached_settlement(settle)
        if settlement is None:
            logger.warning(
                "Partial streaming response for {} not saved: too many settlements pending",
                conversation_id,
            )
        return settlement

    def _charge_strings(self, *values: str | None) -> bool:
        """Reserve UTF-8 payload bytes, including space to close retained reasoning."""
        size = sum(len(value.encode("utf-8")) for value in values if value)
        closing = len("</think>") if self.reasoning_open else 0
        if self.response_size + size + closing > self.max_response_size:
            return False
        self.response_size += size
        return True

    def _charge_tool(self, entry: dict[str, Any]) -> bool:
        """Count each transmitted field before retaining it, including repeated metadata."""
        function = entry.get("function") or {}
        extra = entry.get("extra_content")
        google = extra.get("google") if isinstance(extra, dict) else None
        return self._charge_strings(
            entry.get("id"), entry.get("type"), function.get("name"), function.get("arguments"),
            google.get("thought_signature") if isinstance(google, dict) else None,
        )

    def _charge_alternative(self, choice: dict[str, Any]) -> bool:
        """Forward alternate choices within the same budget without storing their deltas."""
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return not isinstance(delta, str) or self._charge_strings(delta)
        legacy = delta.get("function_call")
        return (
            self._charge_strings(delta.get("content"))
            and (not legacy or self._charge_tool({"function": legacy}))
            and all(self._charge_tool(entry) for entry in delta.get("tool_calls") or [])
        )

    def _accumulate_tool_calls(self, tool_calls: list[dict[str, Any]]) -> bool:
        """Merge incremental tool call deltas into a final structure.

        This method includes bounds checking to prevent memory exhaustion from
        malformed tool call indices.
        """
        if not isinstance(tool_calls, list):
            return True
        for idx, entry in enumerate(tool_calls):
            if not isinstance(entry, dict):
                continue
            call_index = stream_tool_index(entry, idx)

            # Bounds check to prevent memory exhaustion
            if call_index < 0 or call_index > MAX_TOOL_CALL_INDEX:
                logger.warning(
                    f"Tool call index {call_index} out of bounds (0-{MAX_TOOL_CALL_INDEX}), skipping"
                )
                continue

            if not self._charge_tool(entry):
                return False
            if call_index not in self.tool_call_accumulator:
                self.tool_call_accumulator[call_index] = {
                    "id": None,
                    "type": None,
                    # Arguments accumulate as list parts + running length counter
                    # (avoids quadratic string concatenation per delta); readers
                    # join the parts into the final `arguments` string.
                    "function": {"name": None, "arguments_parts": [], "arguments_len": 0},
                }
                self.tool_call_order.append(call_index)
            accumulator = self.tool_call_accumulator[call_index]
            if entry.get("id"):
                accumulator["id"] = entry["id"]
            if entry.get("type"):
                accumulator["type"] = entry["type"]
            extra = entry.get("extra_content")
            google = extra.get("google") if isinstance(extra, dict) else None
            signature = google.get("thought_signature") if isinstance(google, dict) else None
            if isinstance(signature, str) and 0 < len(signature) <= MAX_GOOGLE_THOUGHT_SIGNATURE_LENGTH:
                accumulator["extra_content"] = {"google": {"thought_signature": signature}}
            function_delta = entry.get("function") or {}
            if function_delta.get("name"):
                accumulator["function"]["name"] = function_delta["name"]
            if function_delta.get("arguments"):
                new_args = function_delta["arguments"]
                fn_block = accumulator["function"]
                current_len = fn_block["arguments_len"]
                if current_len + len(new_args) > MAX_TOOL_ARGUMENT_LENGTH:
                    return False
                fn_block["arguments_parts"].append(new_args)
                fn_block["arguments_len"] = current_len + len(new_args)
        return True

    def _accumulate_function_call(self, function_delta: dict[str, Any]) -> bool:
        """Merge incremental function call deltas into a final structure."""
        if not isinstance(function_delta, dict):
            return True
        if not self._charge_tool({"function": function_delta}):
            return False
        if self.function_call_accumulator is None:
            # Same list-buffer + running-counter scheme as tool call arguments.
            self.function_call_accumulator = {"name": None, "arguments_parts": [], "arguments_len": 0}
        if function_delta.get("name"):
            self.function_call_accumulator["name"] = function_delta["name"]
        if function_delta.get("arguments"):
            new_args = function_delta["arguments"]
            current_len = self.function_call_accumulator["arguments_len"]
            if current_len + len(new_args) > MAX_TOOL_ARGUMENT_LENGTH:
                return False
            self.function_call_accumulator["arguments_parts"].append(new_args)
            self.function_call_accumulator["arguments_len"] = current_len + len(new_args)
        return True

    def get_accumulated_tool_calls(self) -> Optional[list[dict[str, Any]]]:
        """Return the finalized list of tool calls, if any were streamed."""
        if not self.tool_call_accumulator:
            return None
        ordered_indices = sorted(set(self.tool_call_order))
        results: list[dict[str, Any]] = []
        for index in ordered_indices:
            data = self.tool_call_accumulator.get(index)
            if not data:
                continue
            function_block = data.get("function") or {}
            result = {
                "id": data.get("id"),
                "type": data.get("type"),
                "function": {
                    "name": function_block.get("name"),
                    "arguments": "".join(function_block.get("arguments_parts", [])),
                },
            }
            if "extra_content" in data:
                result["extra_content"] = data["extra_content"]
            results.append(result)
        return results or None

    def get_accumulated_function_call(self) -> Optional[dict[str, Any]]:
        """Return the finalized function call payload, if one was streamed."""
        if not self.function_call_accumulator:
            return None
        name = self.function_call_accumulator.get("name")
        arguments = "".join(self.function_call_accumulator.get("arguments_parts", []))
        if not name and not arguments:
            return None
        return {"name": name, "arguments": arguments}

    def has_accumulated_output(self) -> bool:
        """Return True when any provider-owned semantic output was gathered."""
        return bool(
            self.semantic_output_seen
            or self.full_response
            or self.tool_call_accumulator
            or self.function_call_accumulator
        )

    async def heartbeat_generator(self, *, enforce_timeout: bool = True) -> AsyncIterator[str]:
        """
        Generate heartbeat messages to keep the connection alive.

        Yields:
            SSE heartbeat messages
        """
        while not self.is_cancelled and not self.error_occurred:
            await asyncio.sleep(self.heartbeat_interval)
            if enforce_timeout and self.is_timed_out():
                self.error_occurred = True
                self.provider_interrupted = True
                logger.warning(f"Stream timeout for conversation {self.conversation_id}")
                self.cancel()
                payload = provider_stream_error_payload("provider_unavailable")
                self._attach_stream_metadata(payload)
                yield sse_data(payload)
                break
            yield _trusted_local_stream_frame(f": heartbeat {datetime.now(timezone.utc).isoformat()}\n\n")

    async def _flush_buffered_prefix_on_provider_error(self) -> tuple[str | None, bool]:
        """Keep the already moderated prefix, even when a later provider frame is rejected."""
        self.error_occurred = True
        self.provider_interrupted = True
        flush = getattr(self.text_transform, "flush", None)
        if not callable(flush):
            return None, False
        try:
            text = await _flush_text_transform(self.text_transform)
            text = str(text) if text else ""
        except ModerationExecutionError:
            # Cleanup closes the provider before emitting the latched failure.
            self._stop_for_moderation_failure()
            return None, True
        except _STREAMING_NONCRITICAL_EXCEPTIONS as error:
            logger.debug("text_transform flush on error ignored error_type={}", type(error).__name__)
            return None, False
        if not text:
            return None, False
        if not self._append_response_content(text):
            self.provider_interrupted = False
            return self._response_size_error(), True
        self.update_activity()
        payload = {"choices": [{"delta": {"content": text}}]}
        return sse_data(self._attach_stream_metadata(payload)), False

    def _stream_end_frame(self) -> str:
        """Report the final status and any saved reply ID."""
        payload = {
            "conversation_id": self.conversation_id,
            "success": not self.error_occurred,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._attach_stream_metadata(payload)
        return sse_event("stream_end", payload)

    def _build_done_payload(self) -> dict[str, Any]:
        """Build the owner acknowledgement after local settlement."""
        finish_reason: str | None = "stop"
        if self.valid_finish_received:
            # Selected receipts strip provider finish reasons without an owner save acknowledgement.
            finish_reason = self.finish_reason if self.selected_text_event_is_supported is not None else None
        done_payload = {
            "id": f"chatcmpl-{datetime.now(timezone.utc).timestamp()}",
            "object": "chat.completion.chunk",
            "created": int(datetime.now(timezone.utc).timestamp()),
            "model": self.model_name,
            "choices": [{
                "delta": {},
                "finish_reason": finish_reason,
                "index": 0,
            }],
        }
        self._attach_stream_metadata(done_payload)
        return done_payload

    async def safe_stream_generator(
        self,
        stream: Union[Iterator, AsyncIterator],
        save_callback: Optional[callable] = None,
        finalize_callback: Optional[callable] = None,
        before_success_callback: Optional[Callable[[], Any]] = None,
        on_first_output: Optional[Callable[[], Any]] = None,
        partial_save_callback: Optional[Callable[..., Any]] = None,
    ) -> AsyncIterator[str]:
        """
        Safely generate streaming responses with error handling and cleanup.

        Args:
            stream: The stream to process (sync or async iterator)
            save_callback: Optional callback to save the full response. When it
                accepts a ``generation`` keyword it also receives
                ``generation_snapshot()``. When it accepts ``stream_usage`` it
                receives the provider's usage block and the characters received.
            finalize_callback: Optional callback invoked on error/cancel to finalize state
            on_first_output: Optional callback invoked once after the first valid provider output
            partial_save_callback: Optional ``callback(text, *, generation)`` that
                saves an unfinished reply after a disconnect, a stop request or a
                provider failure mid-stream. It is never called for an empty reply
                or after a local policy failure. It runs in a detached task that
                cancelling the stream cannot abort.

        Yields:
            SSE formatted messages
        """
        bridged_stream: AsyncIterator[Any] | None = None
        sync_bridge_started = False
        sync_bridge_admitted = threading.Event()
        sync_bridge_cleanup_claimed = threading.Event()
        upstream_closed = False
        deferred_frames = self._deferred_frames
        response_size_error = self._response_size_error

        async def close_upstream() -> None:
            nonlocal upstream_closed
            if upstream_closed:
                return
            try:
                cleanup_stream = bridged_stream if sync_bridge_started else stream
                if hasattr(cleanup_stream, "aclose") and callable(cleanup_stream.aclose):
                    await invoke_stream_close_bounded(cleanup_stream.aclose)
                if (
                    not hasattr(stream, "__aiter__")
                    and not sync_bridge_admitted.is_set()
                    and not sync_bridge_cleanup_claimed.is_set()
                ):
                    sync_bridge_cleanup_claimed.set()
                    await _close_unstarted_sync_stream_bounded(stream)
            except asyncio.TimeoutError:
                logger.debug("Stream cleanup exceeded bounded timeout for {}", self.conversation_id)
            except _STREAMING_NONCRITICAL_EXCEPTIONS as cleanup_err:
                logger.debug(
                    "Stream cleanup warning for {} error_type={}", self.conversation_id, type(cleanup_err).__name__
                )
            upstream_closed = True

        try:
            # Send initial metadata
            start_payload = {
                "conversation_id": self.conversation_id,
                "model": self.model_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            self._attach_stream_metadata(start_payload)
            yield sse_event("stream_start", start_payload)
            self.update_activity()

            async def canonical_provider_error(value: Any) -> str:
                err_payload = provider_stream_error_payload(value)
                self._attach_stream_metadata(err_payload)
                self.error_occurred = True
                self.provider_interrupted = True
                await close_upstream()
                return sse_data(err_payload)

            async def rejected_selected_output() -> tuple[list[str], bool]:
                prefix, terminal = await self._flush_buffered_prefix_on_provider_error()
                frames = [prefix] if prefix is not None else []
                if terminal:
                    await close_upstream()
                else:
                    frames.append(await canonical_provider_error("provider_unavailable"))
                return frames, True

            first_output_pending = False
            first_output_notified = False

            async def notify_first_output() -> None:
                nonlocal first_output_pending, first_output_notified
                if (
                    not first_output_pending
                    or not self.semantic_output_seen
                    or first_output_notified
                ):
                    return
                first_output_pending = False
                first_output_notified = True
                if not callable(on_first_output):
                    return
                try:
                    maybe_result = on_first_output()
                    if hasattr(maybe_result, "__await__"):
                        await maybe_result
                except _STREAMING_NONCRITICAL_EXCEPTIONS as callback_error:
                    logger.debug(
                        "First-output callback failed for {} error_type={}",
                        self.conversation_id,
                        type(callback_error).__name__,
                    )

            async def process_plain_text(text_piece: str) -> tuple[list[str], bool]:
                nonlocal first_output_pending
                outputs: list[str] = []
                if text_piece:
                    self.semantic_output_seen = True
                    first_output_pending = True
                    self.stream_usage.chars += len(text_piece)  # counted for the usage row, like a content delta
                try:
                    if self.text_transform:
                        text_piece = await _apply_text_transform(self.text_transform, text_piece)
                except ModerationExecutionError:
                    outputs.append(self._moderation_error_frame())
                    return outputs, True
                except StopStreamWithError as stopper:
                    err_payload = {
                        "error": {
                            "message": str(stopper) or "Stream blocked by policy",
                            "type": stopper.error_type,
                        }
                    }
                    self._attach_stream_metadata(err_payload)
                    outputs.append(
                        _trusted_local_stream_frame(
                            sse_data(err_payload)
                        )
                    )
                    self.error_occurred = True
                    return outputs, True
                except _TextTransformStopped:
                    return outputs, True
                except _STREAMING_NONCRITICAL_EXCEPTIONS as transform_err:
                    logger.error(
                        "text_transform failed for {} error_type={}",
                        self.conversation_id,
                        type(transform_err).__name__,
                    )
                    err_payload = {
                        "error": {
                            "message": "Stream transform failed",
                            "type": "stream_transform_error",
                        }
                    }
                    self._attach_stream_metadata(err_payload)
                    outputs.append(sse_data(err_payload))
                    self.error_occurred = True
                    return outputs, True
                if not self._append_response_content(text_piece):
                    return [response_size_error()], True
                if text_piece:
                    content_payload = {"choices": [{"delta": {"content": text_piece}}]}
                    self._attach_stream_metadata(content_payload)
                    outputs.append(sse_data(content_payload))
                    self.update_activity()
                return outputs, False

            async def process_line(raw_line: str, *, sse_framed: bool) -> tuple[list[str], bool]:
                nonlocal first_output_pending
                outputs: list[str] = []
                stripped_leading = raw_line.lstrip("\ufeff\u200b\u200c\u200d\u2060")
                candidate = stripped_leading.strip()
                if not candidate and not stripped_leading:
                    return outputs, False
                if candidate.startswith(_ALWAYS_SSE_CONTROL_PREFIXES) or (
                    sse_framed and candidate.startswith(_FRAMED_ONLY_SSE_CONTROL_PREFIXES)
                ):
                    return outputs, False
                if candidate.startswith("data:"):
                    payload_str = candidate[len("data:") :].strip()
                    if is_done_line(candidate):
                        # Defer terminal DONE until after stream_end metadata is emitted.
                        self.upstream_done_received = True
                        self.update_activity()
                        return outputs, True
                    try:
                        data = json.loads(payload_str)
                    except _STREAMING_NONCRITICAL_EXCEPTIONS:
                        if self.selected_text_event_is_supported is not None:
                            return await rejected_selected_output()
                        return await process_plain_text(payload_str)
                    if isinstance(data, dict) and data.get("event") == MOONSHOT_REASONING_EVENT:
                        return outputs, False
                    error_code = _stream_structural_error_code(data)
                    if error_code is not None:
                        outputs.append(await canonical_provider_error(error_code))
                        return outputs, True
                    if not self.upstream_done_received:
                        if isinstance(data, dict) and data.get("usage") is not None:
                            self._record_usage(data.get("usage"))
                        self.stream_usage.feed_event(data)
                    if self.selected_text_event_is_supported is not None and not self.selected_text_event_is_supported(data):
                        return await rejected_selected_output()
                    if self.upstream_done_received:
                        return outputs, False
                    if isinstance(data, dict):
                        choices = data.get("choices")
                        additional = data.get("additional_kwargs")
                        extra_reasoning = additional.get("reasoning_content") if isinstance(additional, dict) else None
                        if isinstance(choices, list) and choices:
                            if self.visual_calls.turn and self.visual_calls.turn.scope and self.valid_finish_received:
                                # A later choice cannot reopen the attempt. Usage was recorded above.
                                return outputs, False
                            complete_choices = (
                                not self.openai_sse_seen and not self.semantic_output_seen
                                and _complete_indexed_text_choices(choices)
                            )
                            self.openai_sse_seen = True
                            for position, choice in enumerate(choices):
                                if not isinstance(choice, dict):
                                    outputs.append(
                                        await canonical_provider_error("provider_unavailable")
                                    )
                                    return outputs, True
                                index = choice.get("index", position)
                                primary = index == 0
                                if not primary and not self._charge_alternative(choice):
                                    return [response_size_error()], True
                                finish_reason = choice.get("finish_reason")
                                if finish_reason is not None:
                                    if (
                                        not isinstance(finish_reason, str)
                                        or finish_reason not in _OPENAI_STREAM_FINISH_REASONS
                                    ):
                                        outputs.append(
                                            await canonical_provider_error("provider_unavailable")
                                        )
                                        return outputs, True
                                    if primary:
                                        self.finish_reason = finish_reason
                                    if finish_reason == "content_filter":
                                        self.semantic_output_seen = True
                                        first_output_pending = True
                                delta = choice.get("delta")
                                # Be tolerant: providers/tests may send a plain string delta
                                if isinstance(delta, str):
                                    delta = {"content": delta}
                                # Guard against unexpected delta types
                                if not isinstance(delta, dict):
                                    delta = {}

                                has_thinking = self._has_thinking_or_signature_delta(
                                    delta, extra_reasoning=extra_reasoning
                                )
                                if delta.get("tool_calls") or delta.get("function_call"):
                                    self.semantic_output_seen = True
                                    first_output_pending = True
                                    index = choice.get("index", 0)
                                    self.visual_calls.filter_delta(
                                        delta, assistant=(
                                            len(choices) == 1 and type(index) is int and index == 0
                                            and "event" not in data and not extra_reasoning and not has_thinking
                                        ),
                                    )
                                tool_calls_delta = delta.get("tool_calls")
                                if tool_calls_delta:
                                    if primary and not self._accumulate_tool_calls(tool_calls_delta):
                                        return [response_size_error()], True
                                elif (
                                    primary and finish_reason == "tool_calls"
                                    and self.visual_calls.calls and not self.tool_call_accumulator
                                ):
                                    self.finish_reason = choice["finish_reason"] = "stop"
                                function_call_delta = delta.get("function_call")
                                if primary and function_call_delta and not self._accumulate_function_call(function_call_delta):
                                    return [response_size_error()], True
                                if has_thinking:
                                    self.semantic_output_seen = True
                                    first_output_pending = True
                                    if primary:
                                        self._accumulate_thinking_delta(delta, extra_reasoning=extra_reasoning)
                                if primary:
                                    self._record_provider_continuation(data)
                                reasoning = delta.get("reasoning_content")
                                if reasoning is None:
                                    reasoning = extra_reasoning
                                if (
                                    self.provider_reasoning is not None
                                    and primary
                                    and isinstance(reasoning, str)
                                    and reasoning
                                ):
                                    self.provider_reasoning_length += len(reasoning)
                                    if self.provider_reasoning_length <= MAX_MOONSHOT_REASONING_LENGTH:
                                        self.provider_reasoning.append(reasoning)
                                    else:
                                        self.provider_reasoning = None
                                if (
                                    self.retain_reasoning
                                    and primary
                                    and isinstance(reasoning, str)
                                    and not self._append_response_content(reasoning, reasoning=True)
                                ):
                                    return [response_size_error()], True
                                refusal = delta.get("refusal")
                                if isinstance(refusal, str) and refusal:
                                    self.semantic_output_seen = True
                                    first_output_pending = True
                                if "content" in delta and delta["content"] is not None:
                                    text_piece = str(delta["content"])
                                    if text_piece:
                                        self.semantic_output_seen = True
                                        first_output_pending = True
                                    try:
                                        alternative = getattr(self.text_transform, "alternative", None)
                                        if not primary and callable(alternative):
                                            text_piece = await alternative(index, text_piece)
                                            if finish_reason is not None:
                                                # Keep the held tail after the final content in this same frame.
                                                pending = getattr(self.text_transform, "alternatives", None)
                                                if isinstance(pending, dict):
                                                    text_piece += pending.pop(index, "")
                                        elif self.text_transform:
                                            text_piece = await _apply_text_transform(self.text_transform, text_piece)
                                            if complete_choices:
                                                # The whole candidate has been moderated. Never combine its
                                                # held-back tail with the next independent response.
                                                text_piece += await _flush_text_transform(self.text_transform) or ""
                                    except ModerationExecutionError:
                                        outputs.append(self._moderation_error_frame())
                                        return outputs, True
                                    except StopStreamWithError as stopper:
                                        err_payload = {
                                            "error": {
                                                "message": str(stopper) or "Stream blocked by policy",
                                                "type": stopper.error_type,
                                            }
                                        }
                                        self._attach_stream_metadata(err_payload)
                                        outputs.append(
                                            _trusted_local_stream_frame(
                                                sse_data(err_payload)
                                            )
                                        )
                                        self.error_occurred = True
                                        return outputs, True
                                    except _TextTransformStopped:
                                        return outputs, True
                                    except _STREAMING_NONCRITICAL_EXCEPTIONS as transform_err:
                                        logger.error(
                                            "text_transform failed for {} error_type={}",
                                            self.conversation_id,
                                            type(transform_err).__name__,
                                        )
                                        err_payload = {
                                            "error": {
                                                "message": "Stream transform failed",
                                                "type": "stream_transform_error",
                                            }
                                        }
                                        self._attach_stream_metadata(err_payload)
                                        outputs.append(sse_data(err_payload))
                                        self.error_occurred = True
                                        return outputs, True
                                    if primary and not self._append_response_content(text_piece):
                                        return [response_size_error()], True
                                    if isinstance(choice.get("delta"), str):
                                        choice["delta"] = text_piece
                                    else:
                                        delta["content"] = text_piece
                            # A transform can stop above without forwarding the choice.
                            self.valid_finish_received = self.finish_reason is not None
                            outputs.extend(self._alternative_tails(choices))
                            self._attach_stream_metadata(data)
                            self.update_activity()
                            should_stop = self._append_provider_frame(data, outputs)
                            return outputs, should_stop
                    if isinstance(data, dict):
                        if self.retain_reasoning and isinstance(extra_reasoning, str) and extra_reasoning:
                            if not self._append_response_content(extra_reasoning, reasoning=True):
                                return [response_size_error()], True
                            self.semantic_output_seen = True
                            first_output_pending = True
                        if not self.forward_usage_chunk and is_empty_choices_usage_chunk(data):
                            # A usage chunk the client did not ask for: read above for the usage record, not sent.
                            self.update_activity()
                            return outputs, False
                        self._attach_stream_metadata(data)
                    elif data not in (None, "", [], {}):
                        self.semantic_output_seen = True
                        first_output_pending = True
                    self.update_activity()
                    should_stop = self._append_provider_frame(data, outputs)
                    return outputs, should_stop
                if self.upstream_done_received:
                    return outputs, False
                if not sse_framed:
                    normalized_error = _normalize_unframed_provider_stream_error(raw_line)
                    if normalized_error is not None:
                        outputs.append(await canonical_provider_error(normalized_error.code))
                        return outputs, True
                return await process_plain_text(stripped_leading)

            # Process the stream
            # Hard timeouts require every synchronous provider iterator to stay
            # off the event loop. The legacy flag is retained for configuration
            # compatibility but can no longer disable this safety invariant.
            if isinstance(stream, AsyncIterable):
                async_stream = stream
            else:
                bridged_stream = _async_iter_sync_stream(
                    stream,
                    admission_event=sync_bridge_admitted,
                    cleanup_claimed=sync_bridge_cleanup_claimed,
                )
                async_stream = bridged_stream
                sync_bridge_started = True

            if async_stream is not None:
                # Async iterator (native or bridged from sync)
                async for chunk, sse_framed in _decoded_stream(
                    async_stream, strict_utf8=self.selected_text_event_is_supported is not None
                ):
                    if self.is_cancelled:
                        logger.info(f"Stream processing cancelled for {self.conversation_id}")
                        break

                    if self.is_timed_out():
                        logger.warning(f"Stream timeout during processing for {self.conversation_id}")
                        yield await canonical_provider_error("provider_unavailable")
                        break

                    if is_trusted_local_stream_frame(chunk):
                        self.error_occurred = True
                        await close_upstream()
                        yield chunk
                        break

                    if self.upstream_done_received and self.selected_text_event_is_supported is None:
                        error_code = _stream_structural_error_code(chunk)
                        if error_code is not None:
                            yield await canonical_provider_error(error_code)
                            break
                        continue

                    try:
                        if not isinstance(chunk, (str, bytes)):
                            error_code = _stream_structural_error_code(chunk)
                            if self.selected_text_event_is_supported is not None:
                                frames, _ = await rejected_selected_output()
                                for frame in frames:
                                    yield frame
                                break
                            if error_code is not None:
                                yield await canonical_provider_error(error_code)
                                break
                            chunk = json.dumps(chunk, default=str)
                        outputs, should_stop = await process_line(chunk, sse_framed=sse_framed)
                        # Charge the first validated output before a later frame can fail.
                        if first_output_pending and not self.error_occurred:
                            await notify_first_output()
                        if self.error_occurred or self._moderation_failed:
                            await close_upstream()
                        for out in outputs:
                            yield out
                        if should_stop and (self.error_occurred or not self.upstream_done_received):
                            break
                    except _STREAMING_NONCRITICAL_EXCEPTIONS as e:
                        normalized_error = normalize_provider_stream_error(e)
                        logger.error(
                            "Provider stream chunk processing failed for {} code={} error_type={}",
                            self.conversation_id,
                            normalized_error.code if normalized_error else "provider_unavailable",
                            type(e).__name__,
                        )
                        if self.selected_text_event_is_supported is not None and isinstance(e, UnicodeDecodeError):
                            frames, _ = await rejected_selected_output()
                            for frame in frames:
                                yield frame
                        else:
                            yield await canonical_provider_error(e)
                        break
                else:
                    # Some providers translate cancellation to EOF.
                    incomplete = (
                        self.openai_sse_seen
                        and (
                            not self.semantic_output_seen
                            or not (self.valid_finish_received or self.upstream_done_received)
                        )
                    ) or (self.upstream_done_received and not self.semantic_output_seen)
                    if not self.is_cancelled and not self.error_occurred and (self.is_timed_out() or incomplete):
                        yield await canonical_provider_error("provider_unavailable")
        except ModerationExecutionError:
            await close_upstream()
            yield self._moderation_error_frame()
        except asyncio.CancelledError:
            if self._idle_expired and not self.is_cancelled:
                # The watchdog interrupted a read. Keep normal provider-failure
                # settlement, including the partial reply ID in stream_end.
                yield await canonical_provider_error("provider_unavailable")
            else:
                logger.info(f"Client disconnected from stream for {self.conversation_id}")
                self.cancel()
                raise
        except GeneratorExit:
            # Generator is being closed; do not yield anything here
            logger.info(f"Stream generator closed for {self.conversation_id}")
            self.cancel()
            # Re-raise to ensure proper generator closure semantics
            raise
        except _STREAMING_NONCRITICAL_EXCEPTIONS as e:
            # Unexpected error
            normalized_error = normalize_provider_stream_error(e)
            logger.error(
                "Provider stream failed for {} code={} error_type={}",
                self.conversation_id,
                normalized_error.code if normalized_error else "provider_unavailable",
                type(e).__name__,
            )
            try:
                prefix, terminal = await self._flush_buffered_prefix_on_provider_error()
                await close_upstream()
                if prefix is not None:
                    yield prefix
                if not terminal:
                    yield await canonical_provider_error(e)
            except (asyncio.CancelledError, GeneratorExit):
                self.cancel()
                raise

        finally:
            self._upstream_finished = True
            # Cleanup and final message
            try:
                # A cancelled stream (client disconnect or stop request) is torn
                # down inside a cancelled task and under short deadlines, so any
                # await below may be cut off. Validate its transform tail before
                # handing the partial reply to a detached write (D7 S3-1).
                try:
                    if self.is_cancelled and partial_save_callback is not None:
                        await self._start_partial_settlement(partial_save_callback)
                finally:
                    # Cancellation during an awaited tail cannot skip provider cleanup.
                    # Raw synchronous streams remain owned by the daemon bridge.
                    await close_upstream()

                # If cancelled (e.g., client disconnect or generator close), do not yield or await further
                if self.is_cancelled:
                    if finalize_callback and (self.is_cancelled or self.error_occurred):
                        try:
                            maybe_result = finalize_callback(
                                success=False,
                                cancelled=not self.provider_interrupted,
                                error=self.error_occurred,
                            )
                            if hasattr(maybe_result, "__await__"):
                                await maybe_result
                        except _STREAMING_NONCRITICAL_EXCEPTIONS as finalize_err:
                            logger.debug(
                                "Finalize callback error after cancel error_type={}",
                                type(finalize_err).__name__,
                            )

                deferred_success_error = flush_frame = None
                if not self.is_cancelled and not self.error_occurred and before_success_callback:
                    try:
                        maybe_before_success = before_success_callback()
                        if inspect.isawaitable(maybe_before_success):
                            await maybe_before_success
                    except ModerationExecutionError:
                        yield self._moderation_error_frame()
                    except StopStreamWithError as stopper:
                        err_payload = {
                            "error": {"message": str(stopper) or "Stream blocked by policy", "type": stopper.error_type}
                        }
                        self._attach_stream_metadata(err_payload)
                        deferred_success_error = _trusted_local_stream_frame(sse_data(err_payload))
                    except _STREAMING_NONCRITICAL_EXCEPTIONS as before_success_err:
                        logger.error(
                            "Before-success callback error for {} error_type={}",
                            self.conversation_id,
                            type(before_success_err).__name__,
                        )
                        err_payload = provider_stream_error_payload("provider_unavailable")
                        self._attach_stream_metadata(err_payload)
                        deferred_success_error = sse_data(err_payload)

                if not self.is_cancelled and not self.error_occurred and self.text_transform:
                    if deferred_success_error is None:
                        for tail in self._alternative_tails():
                            yield tail
                    flush_fn = getattr(self.text_transform, "flush", None)
                    if callable(flush_fn):
                        try:
                            flush_text: str | None = await _flush_text_transform(self.text_transform)
                        except ModerationExecutionError:
                            yield self._moderation_error_frame()
                            flush_text = None
                        except _STREAMING_NONCRITICAL_EXCEPTIONS as flush_err:
                            logger.debug(
                                "text_transform flush error ignored error_type={}",
                                type(flush_err).__name__,
                            )
                            flush_text = None
                        if flush_text:
                            try:
                                flush_text = str(flush_text)
                            except _STREAMING_NONCRITICAL_EXCEPTIONS:
                                flush_text = ""
                            if flush_text:
                                if not self._append_response_content(flush_text):
                                    yield response_size_error()
                                else:
                                    content_payload = {"choices": [{"delta": {"content": flush_text}}]}
                                    self._attach_stream_metadata(content_payload)
                                    flush_frame = sse_data(content_payload)
                                    if not self.defer_provider_finish:
                                        yield flush_frame
                                    self.update_activity()

                if deferred_success_error is not None and not self.error_occurred:
                    if self.defer_provider_finish and flush_frame is not None:
                        yield flush_frame
                    for frame in deferred_frames:
                        yield frame
                    deferred_frames.clear()
                    self.error_occurred = True
                    yield deferred_success_error

                # Save the full response/tool calls if callback provided (only when not cancelled)
                extra_events: list[dict[str, Any]] = []
                has_output = self.has_accumulated_output()
                if (
                    not self.is_cancelled
                    and save_callback
                    and not self.error_occurred
                    and has_output
                ):
                    # The complete reply is being settled; a stop or timeout that
                    # arrives during the save must not also save it as a partial.
                    self._settlement_started = True
                    full_text = self._response_text()
                    aggregated_tool_calls = self.get_accumulated_tool_calls()
                    aggregated_function_call = self.get_accumulated_function_call()
                    generation_kwargs = self._save_callback_kwargs(save_callback)
                    try:
                        # Support flexible callback signatures (text only or extended)
                        maybe_result = None
                        save_result = None
                        try:
                            maybe_result = save_callback(
                                full_text,
                                aggregated_tool_calls,
                                aggregated_function_call,
                                **generation_kwargs,
                            )
                        except TypeError:
                            maybe_result = save_callback(full_text)
                        if hasattr(maybe_result, "__await__"):
                            save_result = await maybe_result
                        else:
                            save_result = maybe_result
                        parsed_message_id, parsed_events = self._parse_save_callback_result(save_result)
                        if parsed_message_id:
                            self.saved_message_id = parsed_message_id
                        extra_events = parsed_events
                        logger.info(
                            'Saved streaming response for {} (text_len={}, tool_calls={}, function_call={}, events={})',
                            self.conversation_id,
                            len(full_text),
                            len(aggregated_tool_calls or []),
                            "yes" if aggregated_function_call else "no",
                            len(extra_events),
                        )
                    except StopStreamWithError as stopper:
                        self.error_occurred = True
                        err_payload = {"error": {"code": stopper.code, "type": stopper.error_type, "message": str(stopper)}}
                        self._attach_stream_metadata(err_payload)
                        yield _trusted_local_stream_frame(sse_data(err_payload))
                    except ModerationExecutionError:
                        yield self._moderation_error_frame()
                        extra_events = []
                    except Exception as e:
                        logger.error(
                            "Failed to save streaming response for {} error_type={}",
                            self.conversation_id,
                            type(e).__name__,
                        )
                        extra_events = []

                if not self.is_cancelled and not self.error_occurred:
                    if self.defer_provider_finish and flush_frame is not None:
                        yield flush_frame
                    if (self.visual_calls.settled and self.saved_message_id and self.finish_reason in ("stop", "tool_calls")
                            and self.upstream_done_received):
                        for event in self.visual_calls.events():
                            yield sse_data(event)
                    for frame in deferred_frames:
                        yield frame

                for frame in self._save_event_frames(extra_events):
                    yield frame

                # Keep an unfinished reply after a provider failure (D7 S3-1). The
                # client is still connected, so wait for the write and report the
                # saved message ID with stream_end. The shield keeps a late
                # disconnect from aborting the write.
                if partial_save_callback is not None:
                    settlement = await self._start_partial_settlement(partial_save_callback)
                    if settlement is not None and not self.is_cancelled:
                        partial_result = await asyncio.shield(settlement)
                        partial_message_id, _partial_events = self._parse_save_callback_result(partial_result)
                        if partial_message_id:
                            self.saved_message_id = partial_message_id

                if self._moderation_failed and not self._moderation_error_emitted and not self.is_cancelled:
                    yield self._moderation_error_frame()

                # Send completion marker(s) after save so metadata includes IDs.
                if not self.is_cancelled and not self.error_occurred:
                    yield sse_data(self._build_done_payload())

                if not self.is_cancelled and finalize_callback and self.error_occurred:
                    try:
                        maybe_result = finalize_callback(
                            success=False,
                            cancelled=False,
                            error=True,
                        )
                        if hasattr(maybe_result, "__await__"):
                            await maybe_result
                    except _STREAMING_NONCRITICAL_EXCEPTIONS as finalize_err:
                        logger.debug(
                            "Finalize callback error after stream error error_type={}",
                            type(finalize_err).__name__,
                        )

                # Send stream end event (only when not cancelled)
                if not self.is_cancelled:
                    yield self._stream_end_frame()
                # Ensure final [DONE] sentinel for client compatibility (unless already sent).
                # If upstream already sent [DONE], defer emission until after stream_end.
                if not self.is_cancelled:
                    if (self.upstream_done_received and not self.done_sent) or not self.done_sent:
                        self.done_sent = True
                        yield sse_done()
                    self.upstream_done_received = False

            except _STREAMING_NONCRITICAL_EXCEPTIONS as e:
                logger.error(
                    "Error in stream cleanup for {} error_type={}",
                    self.conversation_id,
                    type(e).__name__,
                )


async def _close_capacity_rejected_stream(
    stream: Any,
    finalize_failure: Callable[[], Awaitable[None]],
) -> None:
    close = getattr(stream, "aclose", None)
    if not callable(close):
        close = getattr(stream, "close", None)
    if callable(close):
        try:
            await invoke_stream_close_bounded(close)
        except _STREAMING_NONCRITICAL_EXCEPTIONS as close_error:
            logger.debug(
                "Capacity-rejected stream close failed error_type={}",
                type(close_error).__name__,
            )
    await finalize_failure()


async def _settle_resistant_stream_partial(
    handler: StreamingResponseHandler,
    partial_save_callback: Optional[Callable[..., Any]],
    *,
    default_error_frame: str,
) -> str:
    """Persist partial output for a resistant reader and return the SSE error frame."""
    if partial_save_callback is not None:
        try:
            settlement = await handler._start_partial_settlement(partial_save_callback)
            if settlement is not None:
                partial_result = await asyncio.shield(settlement)
                partial_message_id, _partial_events = handler._parse_save_callback_result(
                    partial_result
                )
                if partial_message_id:
                    handler.saved_message_id = partial_message_id
        except _STREAMING_NONCRITICAL_EXCEPTIONS as partial_error:
            logger.debug(
                "Resistant stream partial settlement failed error_type={}",
                type(partial_error).__name__,
            )
    if getattr(handler, "_moderation_failed", False):
        return handler._moderation_error_frame()
    return default_error_frame


async def create_streaming_response_with_timeout(
    stream: Union[Iterator, AsyncIterator],
    conversation_id: str,
    model_name: str,
    save_callback: Optional[callable] = None,
    finalize_callback: Optional[callable] = None,
    before_success_callback: Optional[Callable[[], Any]] = None,
    on_first_output: Optional[Callable[[], Any]] = None,
    idle_timeout: int = STREAMING_IDLE_TIMEOUT,
    heartbeat_interval: int = HEARTBEAT_INTERVAL,
    text_transform: Callable[[str], str | Awaitable[str]] | None = None,
    system_message_id: Optional[str] = None,
    continuation_metadata: Optional[dict[str, Any]] = None,
    history_persistence_ack: bool = False,
    user_message_id: Optional[str] = None,
    partial_save_callback: Optional[Callable[..., Any]] = None,
    forward_usage_chunk: bool = True,
    retain_reasoning: bool = False,
    capture_provider_reasoning: bool = False,
    selected_text_event_is_supported: Callable[[Any], bool] | None = None,
    defer_provider_finish: bool = False,
    visual_calls: VisualCalls | None = None,
) -> AsyncIterator[str]:
    """
    Create a streaming response with timeout and error handling.

    Args:
        stream: The stream to process
        conversation_id: ID of the conversation
        model_name: Name of the model
        save_callback: Optional callback to save the response
        finalize_callback: Optional callback invoked on error/cancel to finalize state; when it
            accepts ``stream_usage`` it receives what the stream received, for its usage row
        on_first_output: Optional callback invoked once after the first valid provider output
        idle_timeout: Timeout for idle connections
        heartbeat_interval: Interval for heartbeat messages
        user_message_id: Optional persisted user message acknowledgement
        system_message_id: Optional system message ID to echo in stream_end payload
        continuation_metadata: Optional continuation metadata to attach to stream payloads
        history_persistence_ack: Reserve native owner fields and emit saved IDs independently of optional metadata
        partial_save_callback: Optional ``callback(text, *, generation)`` that keeps an
            unfinished reply; see ``StreamingResponseHandler.safe_stream_generator``
        forward_usage_chunk: False keeps a usage chunk with empty ``choices`` from the client
            (it is still read for the usage record)
        retain_reasoning: Include typed thinking in the text passed to persistence callbacks.
        selected_text_event_is_supported: Validate provider events for selected durable text.
        defer_provider_finish: Wait for local settlement before forwarding provider finish markers.

    Yields:
        SSE formatted messages
    """
    handler = StreamingResponseHandler(
        conversation_id=conversation_id,
        model_name=model_name,
        idle_timeout=idle_timeout,
        heartbeat_interval=heartbeat_interval,
        text_transform=text_transform,
    )
    handler.system_message_id = system_message_id
    handler.history_persistence_ack = history_persistence_ack
    handler.user_message_id = user_message_id
    handler.forward_usage_chunk = forward_usage_chunk
    handler.retain_reasoning = retain_reasoning
    handler.selected_text_event_is_supported = selected_text_event_is_supported
    handler.defer_provider_finish = defer_provider_finish
    if visual_calls is not None:
        handler.visual_calls = visual_calls
    if capture_provider_reasoning:
        handler.provider_reasoning = []
    if isinstance(continuation_metadata, dict) and continuation_metadata:
        handler.continuation_metadata = dict(continuation_metadata)

    # Create tasks for streaming and optional heartbeat using persistent generator instances
    async def stream_with_heartbeat():
        finalize_invoked = False

        async def finalize_once(
            *,
            success: bool,
            cancelled: bool,
            error: bool,
        ) -> None:
            nonlocal finalize_invoked
            if finalize_invoked or not callable(finalize_callback):
                return
            finalize_invoked = True
            kwargs: dict[str, Any] = {"success": success, "cancelled": cancelled, "error": error}
            if _accepts_keyword(finalize_callback, "stream_usage"):
                kwargs["stream_usage"] = handler.stream_usage  # what the stream received, for its usage row
            maybe_result = finalize_callback(**kwargs)
            if inspect.isawaitable(maybe_result):
                await maybe_result

        guarded_finalize = finalize_once if callable(finalize_callback) else None
        stream_gen = handler.safe_stream_generator(
            stream,
            save_callback,
            guarded_finalize,
            before_success_callback,
            on_first_output,
            partial_save_callback=partial_save_callback,
        )
        heartbeats_enabled = isinstance(heartbeat_interval, (int, float)) and heartbeat_interval > 0
        heartbeat_gen = handler.heartbeat_generator(enforce_timeout=False) if heartbeats_enabled else None

        stream_task: Optional[asyncio.Future[Any]] = None
        heartbeat_task: Optional[asyncio.Task[Any]] = None

        def unavailable_error_frame() -> str:
            handler.error_occurred = True
            payload = provider_stream_error_payload("provider_unavailable")
            handler._attach_stream_metadata(payload)
            return sse_data(payload)

        async def close_and_finalize_initial_capacity_rejection() -> None:
            await _close_capacity_rejected_stream(stream, finalize_failure)

        async def finalize_failure() -> None:
            try:
                await finalize_once(success=False, cancelled=False, error=True)
            except _STREAMING_NONCRITICAL_EXCEPTIONS as finalize_error:
                logger.debug("Stream failure finalization failed error_type={}", type(finalize_error).__name__)

        try:
            stream_task = create_bounded_stream_task(stream_gen.__anext__())
            heartbeat_task = (
                asyncio.create_task(heartbeat_gen.__anext__())
                if heartbeats_enabled and heartbeat_gen is not None
                else None
            )
            while not handler.is_cancelled and (stream_task is not None or heartbeat_task is not None):
                if handler.error_occurred and heartbeat_task is not None:
                    if not heartbeat_task.done():
                        heartbeat_task.cancel()
                    heartbeat_task = None
                wait_set = {t for t in (stream_task, heartbeat_task) if t is not None}
                if not wait_set:
                    break
                # Heartbeats do not count as activity. Recheck the deadline
                # after the wait because some provider chunks emit no output.
                timeout = None if handler.error_occurred or handler._upstream_finished else handler.idle_remaining()
                done, _ = await asyncio.wait(wait_set, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if (
                    stream_task is not None
                    and not stream_task.done()
                    and not handler.error_occurred
                    and not handler._upstream_finished
                    and handler.is_timed_out()
                ):
                    handler._idle_expired = True
                    stream_task.cancel()
                    done, _ = await asyncio.wait(
                        {stream_task}, timeout=STREAM_TASK_CANCEL_DRAIN_SECONDS + (2 * STREAM_CLEANUP_TIMEOUT_SECONDS)
                    )
                    if not done or stream_task.cancelled():
                        # A resistant provider must not hold the response open.
                        handler.provider_interrupted = True
                        handler.cancel()
                        error_frame = await _settle_resistant_stream_partial(
                            handler,
                            partial_save_callback,
                            default_error_frame=unavailable_error_frame(),
                        )
                        await finalize_failure()
                        yield error_frame
                        yield handler._stream_end_frame()
                        yield sse_done()
                        break

                should_exit = False
                for task in done:
                    try:
                        result = task.result()
                        if task is stream_task:
                            # Stream chunk
                            if result is not None:
                                yield result
                            # Schedule next chunk
                            stream_task = create_bounded_stream_task(stream_gen.__anext__())
                        elif heartbeat_task is not None and task is heartbeat_task:
                            # Heartbeat
                            if result is not None:
                                yield result
                            # Schedule next heartbeat
                            if heartbeats_enabled and heartbeat_gen is not None:
                                heartbeat_task = asyncio.create_task(heartbeat_gen.__anext__())
                    except StopAsyncIteration:
                        # A generator ended naturally; exit the loop without flagging cancel
                        should_exit = True
                    except asyncio.CancelledError:
                        # Task was cancelled (likely due to shutdown); exit loop
                        should_exit = True
                    except StreamTaskCapacityError:
                        error_frame = unavailable_error_frame()
                        await finalize_failure()
                        yield error_frame
                        should_exit = True
                    except _STREAMING_NONCRITICAL_EXCEPTIONS as e:
                        normalized_error = normalize_provider_stream_error(e)
                        logger.error(
                            "Streaming task failed code={} error_type={}",
                            normalized_error.code if normalized_error else "provider_unavailable",
                            type(e).__name__,
                        )
                        handler.error_occurred = True
                        should_exit = True

                # Do not cancel pending tasks on normal loop progression; keep them running

                if should_exit:
                    gather_targets = tuple(filter(None, (stream_task, heartbeat_task)))
                    if gather_targets:
                        try:
                            await cancel_stream_tasks_bounded(gather_targets)
                        except _STREAMING_NONCRITICAL_EXCEPTIONS as gather_err:
                            logger.debug(
                                "Task gather cleanup error_type={}",
                                type(gather_err).__name__,
                            )
                    # As a safety net, emit a final [DONE] only if it hasn't been sent yet
                    try:
                        if not handler.done_sent and not handler.is_cancelled:
                            yield sse_done()
                            handler.done_sent = True
                    except _STREAMING_NONCRITICAL_EXCEPTIONS as done_err:
                        logger.debug(
                            "Final DONE emission error_type={}",
                            type(done_err).__name__,
                        )
                    break
        except StreamTaskCapacityError:
            if stream_task is None:
                await close_and_finalize_initial_capacity_rejection()
            yield unavailable_error_frame()
            if not handler.done_sent and not handler.is_cancelled:
                yield sse_done()
                handler.done_sent = True
        finally:
            if (
                selected_text_event_is_supported is not None
                and guarded_finalize is not None
                and not handler.done_sent
                and not finalize_invoked
            ):
                if handler.error_occurred:
                    # Claim usage before the endpoint can refund it, but cancel
                    # the shielded wait so accounting latency cannot delay close.
                    usage_waiter = asyncio.Task(
                        guarded_finalize(success=False, cancelled=False, error=True),
                        loop=asyncio.get_running_loop(),
                        eager_start=True,
                    )
                    usage_waiter.add_done_callback(_observe_stream_task)
                    usage_waiter.cancel()
                else:
                    await guarded_finalize(success=False, cancelled=True, error=False)
            # Provider iterators may ignore cancellation. Drain briefly, then
            # detach with result observers so one stream cannot pin this loop.
            remaining_tasks = [t for t in (stream_task, heartbeat_task) if t is not None]
            if remaining_tasks:
                try:
                    await cancel_stream_tasks_bounded(remaining_tasks)
                except _STREAMING_NONCRITICAL_EXCEPTIONS as final_gather_err:
                    logger.debug("Final task cleanup error_type={}", type(final_gather_err).__name__)
            # Ensure generators are properly closed; avoid yielding here
            try:
                await await_stream_operation_bounded(
                    stream_gen.aclose(),
                    cleanup=True,
                )
            except asyncio.TimeoutError:
                logger.debug("Stream generator close exceeded bounded timeout")
            except _STREAMING_NONCRITICAL_EXCEPTIONS as stream_close_err:
                logger.debug("Stream generator close error_type={}", type(stream_close_err).__name__)
            if heartbeat_gen is not None:
                try:
                    await await_stream_operation_bounded(
                        heartbeat_gen.aclose(),
                        cleanup=True,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Heartbeat generator close exceeded bounded timeout")
                except _STREAMING_NONCRITICAL_EXCEPTIONS as heartbeat_close_err:
                    logger.debug(
                        "Heartbeat generator close error_type={}",
                        type(heartbeat_close_err).__name__,
                    )

    # Closing the response must run bridge cleanup before returning to the
    # caller, even when the consumer stops at a yielded frame.
    async with contextlib.aclosing(stream_with_heartbeat()) as response:
        async for message in response:
            yield message


class StopStreamWithError(Exception):
    """Signal the streaming handler to stop after emitting an SSE error payload."""
    def __init__(
        self, message: str = "Stream blocked by policy", error_type: str = "stream_error", *, code: str | None = None
    ):
        super().__init__(message)
        self.error_type = error_type
        self.code = code or error_type


#
# End of streaming_utils.py
#######################################################################################################################
