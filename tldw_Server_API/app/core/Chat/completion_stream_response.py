"""Provider stream preflight, normalized errors, and credential lifetime."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from typing import Any, Callable

from anyio import CancelScope
from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import SanitizedProviderStreamError
from tldw_Server_API.app.core.Chat.streaming_utils import (
    StreamTaskCapacityError,
    create_bounded_stream_task,
    invoke_stream_close_bounded,
    is_trusted_local_stream_frame,
    normalize_provider_stream_error,
    provider_payload_structural_error_code,
    provider_stream_error_payload,
    sanitized_provider_stream_exception,
)
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, raise_detached_error
from tldw_Server_API.app.core.LLM_Calls.sse import is_done_line, sse_data
from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime


# Absolute limits shared across provider dispatch and stream preflight.
PROVIDER_STREAM_PRIME_MAX_ELAPSED_SECONDS = 60.0
PROVIDER_STREAM_PRIME_MAX_BUFFERED_BYTES = 1024 * 1024
PROVIDER_STREAM_PRIME_MAX_BUFFERED_CHUNKS = 1024
PROVIDER_STREAM_PRIME_CLEANUP_TIMEOUT_SECONDS = 0.05
PROVIDER_STREAM_TASK_CANCEL_DRAIN_SECONDS = 0.01


def _attach_credential_runtime_cleanup(
    response: Any,
    runtime: provider_credential_runtime.ProviderCredentialRuntime,
    initial_chunks: tuple[Any, ...] = (),
    stream_error_state: dict[str, Any] | None = None,
    *,
    sanitize_provider_errors: bool = True,
    decorate_body: Callable[[Any], Any] | None = None,
    on_close: Callable[[], Any] | None = None,
    initial_metadata: dict[str, Any] | None = None,
) -> Any:
    """Keep credentials alive through streaming and release them on termination."""
    body_iterator = response.body_iterator
    closed = False

    async def close_once():
        nonlocal closed
        if closed:
            return
        closed = True
        with CancelScope(shield=True):
            try:
                await _close_provider_stream_iterator(body_iterator)
            finally:
                try:
                    if on_close is not None:
                        await on_close()
                finally:
                    await runtime.close()

    async def replay():
        if initial_metadata is not None:
            yield sse_data(initial_metadata)
        if not sanitize_provider_errors:
            async for chunk in body_iterator:
                yield chunk
            return

        error_emitted = False

        async def emit(chunk: Any):
            nonlocal error_emitted
            if is_trusted_local_stream_frame(chunk):
                # Provenance is process-local only; strip the subclass before
                # handing the frame to Starlette/ASGI or any later consumer.
                yield str(chunk)
                return
            error_code, _, _ = _inspect_provider_stream_chunk(chunk)
            pending_code = (stream_error_state or {}).get("code")
            if (
                error_emitted
                and error_code is not None
                and error_code == pending_code
            ):
                return
            error_emitted = error_emitted or error_code is not None
            yield _provider_stream_error_frame_for_code(error_code) if error_code else chunk

        for chunk in initial_chunks:
            async for emitted_chunk in emit(chunk):
                yield emitted_chunk
        async for chunk in body_iterator:
            async for emitted_chunk in emit(chunk):
                yield emitted_chunk

    async def owned_body():
        replayed = replay()
        outgoing = decorate_body(replayed) if decorate_body is not None else replayed
        try:
            async for chunk in outgoing:
                yield chunk
        finally:
            try:
                await outgoing.aclose()
            finally:
                await close_once()

    response.body_iterator = owned_body()
    stream_response = response.stream_response

    async def stream_with_cleanup(send):
        try:
            await stream_response(send)
        finally:
            # Send can fail while the generator is suspended at its first yield.
            with CancelScope(shield=True):
                try:
                    await response.body_iterator.aclose()
                finally:
                    await close_once()

    response.stream_response = stream_with_cleanup
    return response


def _provider_stream_error_frame_for_code(code: str) -> str:
    """Build a canonical sanitized SSE error frame."""
    payload = provider_stream_error_payload(code)
    return sse_data(payload)


def _provider_stream_frame_count(chunk: Any) -> int:
    if not isinstance(chunk, (str, bytes)):
        return 1
    raw = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
    frames = [frame for frame in re.split(r"(?:\r?\n){2,}", raw) if frame.strip()]
    return max(1, len(frames))


def _provider_stream_frame_size(chunk: Any) -> int:
    if isinstance(chunk, bytes):
        return len(chunk)
    if isinstance(chunk, str):
        return len(chunk.encode("utf-8", errors="replace"))
    try:
        return len(json.dumps(chunk, default=str).encode("utf-8", errors="replace"))
    except (TypeError, ValueError, OverflowError):
        return PROVIDER_STREAM_PRIME_MAX_BUFFERED_BYTES + 1


def _provider_stream_monotonic() -> float:
    """Return monotonic time for provider-stream preflight accounting."""

    return time.monotonic()


def _provider_stream_prime_deadline(error_state: dict[str, Any]) -> float:
    """Return the execution-local absolute preflight deadline."""

    started_at = float(
        error_state.setdefault("prime_started_at", _provider_stream_monotonic())
    )
    return float(
        error_state.setdefault(
            "prime_deadline",
            started_at + PROVIDER_STREAM_PRIME_MAX_ELAPSED_SECONDS,
        )
    )


def _provider_stream_prime_remaining(error_state: dict[str, Any]) -> float:
    """Return remaining seconds in the shared provider-stream preflight budget."""

    return _provider_stream_prime_deadline(error_state) - _provider_stream_monotonic()


def _record_provider_stream_prime_frame(chunk: Any, error_state: dict[str, Any]) -> bool:
    """Count one raw provider frame against execution-local absolute budgets."""
    deadline = _provider_stream_prime_deadline(error_state)
    error_state["prime_buffered_chunks"] = int(error_state.get("prime_buffered_chunks", 0)) + (
        _provider_stream_frame_count(chunk)
    )
    error_state["prime_buffered_bytes"] = int(error_state.get("prime_buffered_bytes", 0)) + (
        _provider_stream_frame_size(chunk)
    )
    exceeded = bool(
        _provider_stream_monotonic() > deadline
        or error_state["prime_buffered_chunks"] > PROVIDER_STREAM_PRIME_MAX_BUFFERED_CHUNKS
        or error_state["prime_buffered_bytes"] > PROVIDER_STREAM_PRIME_MAX_BUFFERED_BYTES
    )
    if exceeded:
        error_state.update(
            code="provider_unavailable",
            replay_certified=False,
            prime_budget_exceeded=True,
        )
    return exceeded


def _record_provider_stream_error(
    error: SanitizedProviderStreamError,
    error_state: dict[str, Any],
) -> None:
    error_state["code"] = error.code
    error_state["replay_certified"] = bool(
        not error_state.get("raw_frame_observed")
        and error.upstream_dispatched is False
        and error.output_emitted is False
        and error.allow_non_stream_fallback is True
    )
    error_state["credential_refresh_retry_certified"] = bool(
        not error_state.get("raw_frame_observed")
        and error.output_emitted is False
        and getattr(error, "credential_refresh_retry_safe", None) is True
    )
    if error.code == "model_not_available":
        error_state["model_not_available_message"] = error.message


def _sanitize_provider_stream_call(
    call_func: Callable[[], Any],
    error_state: dict[str, Any],
) -> Callable[[], Any]:
    """Sanitize typed credential failures raised while creating or iterating a stream."""

    def sanitized_call():
        # This marks that the wrapper can count raw provider frames which may be
        # swallowed by the downstream SSE normalizer during preflight.
        error_state["prime_raw_counting"] = True
        try:
            stream = call_func()
        except LLMPolicyRefusal:
            raise
        except Exception as exc:  # noqa: BLE001 - adapters can raise arbitrary provider errors
            sanitized_error = sanitized_provider_stream_exception(exc)
            _record_provider_stream_error(sanitized_error, error_state)

            def eager_error_iterator():
                raise sanitized_error
                yield  # pragma: no cover - keeps this a lazy iterator

            return eager_error_iterator()

        if hasattr(stream, "__aiter__"):

            async def async_iterator():
                try:
                    async for chunk in stream:
                        error_state["raw_frame_observed"] = True
                        if _provider_stream_chunk_has_output(chunk):
                            error_state["output_started"] = True
                        chunk_error_code, _, _ = _inspect_provider_stream_chunk(chunk)
                        if chunk_error_code is not None:
                            error_state["code"] = chunk_error_code
                            error_state["replay_certified"] = False
                        if error_state.get("prime_active") and _record_provider_stream_prime_frame(
                            chunk,
                            error_state,
                        ):
                            raise sanitized_provider_stream_exception("provider_unavailable")
                        yield chunk
                except Exception as exc:  # noqa: BLE001 - sanitize any provider error before it leaves the iterator
                    sanitized_error = sanitized_provider_stream_exception(exc)
                    _record_provider_stream_error(sanitized_error, error_state)
                    raise_detached_error(sanitized_error)
                finally:
                    close = getattr(stream, "aclose", None)
                    if callable(close):
                        try:
                            await invoke_stream_close_bounded(
                                close,
                                PROVIDER_STREAM_PRIME_CLEANUP_TIMEOUT_SECONDS,
                            )
                        except asyncio.TimeoutError:
                            logger.debug(
                                "Provider async stream close exceeded bounded timeout"
                            )
                        except Exception as close_error:  # noqa: BLE001 - cleanup must not mask a stream error
                            logger.debug(
                                "Provider async stream close failed error_type={}",
                                type(close_error).__name__,
                            )

            return async_iterator()

        if not hasattr(stream, "__iter__"):
            # Preserve invalid return values so execute_streaming_call can reject
            # them before creating a 200 streaming response. Wrapping these in a
            # generator would defer the TypeError until after response start.
            return stream

        def sync_iterator():
            try:
                for chunk in stream:
                    error_state["raw_frame_observed"] = True
                    if _provider_stream_chunk_has_output(chunk):
                        error_state["output_started"] = True
                    chunk_error_code, _, _ = _inspect_provider_stream_chunk(chunk)
                    if chunk_error_code is not None:
                        error_state["code"] = chunk_error_code
                        error_state["replay_certified"] = False
                    if error_state.get("prime_active") and _record_provider_stream_prime_frame(
                        chunk,
                        error_state,
                    ):
                        raise sanitized_provider_stream_exception("provider_unavailable")
                    yield chunk
            except Exception as exc:  # noqa: BLE001 - sanitize any provider error before it leaves the iterator
                sanitized_error = sanitized_provider_stream_exception(exc)
                _record_provider_stream_error(sanitized_error, error_state)
                raise_detached_error(sanitized_error)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception as close_error:  # noqa: BLE001 - cleanup must not mask a stream error
                        logger.debug(
                            "Provider sync stream close failed error_type={}",
                            type(close_error).__name__,
                        )

        return sync_iterator()

    return sanitized_call


def _provider_stream_chunk_has_output(chunk: Any) -> bool:
    """Return whether a raw provider chunk contains visible content or tool output."""
    error_code, has_output, _ = _inspect_provider_stream_chunk(chunk)
    if has_output:
        return True
    if error_code is not None:
        return False
    raw_chunk = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else str(chunk)
    stripped_chunk = raw_chunk.lstrip("\ufeff\u200b\u200c\u200d\u2060")
    is_sse_framed = (
        "\n\n" in raw_chunk or "\r\n\r\n" in raw_chunk or stripped_chunk.startswith((":", "event:", "data:"))
    )
    for raw_line in raw_chunk.splitlines():
        line = raw_line.strip()
        if (
            not line
            or line.startswith(":")
            or line.startswith("event:")
            or (is_sse_framed and line.startswith(("id:", "retry:")))
        ):
            continue
        if not line.startswith("data:"):
            return True
    return False


def _inspect_provider_stream_chunk(chunk: Any) -> tuple[str | None, bool, bool]:
    """Inspect an SSE chunk for a typed error, provider output, or completion."""
    error_code: str | None = None
    has_output = False
    is_complete = False
    payloads: list[Any] = []
    if isinstance(chunk, dict):
        payloads.append(chunk)
    else:
        raw_chunk = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else str(chunk)
        for raw_line in raw_chunk.splitlines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_text = line[len("data:") :].strip()
            if is_done_line(line):
                is_complete = True
                continue
            try:
                payloads.append(json.loads(payload_text))
            except (TypeError, ValueError, json.JSONDecodeError):
                normalized_error = normalize_provider_stream_error(raw_line)
                if normalized_error is not None:
                    error_code = normalized_error.code
                elif payload_text:
                    has_output = True
        if (
            not payloads
            and error_code is None
            and not isinstance(chunk, (str, bytes))
        ):
            normalized_error = normalize_provider_stream_error(chunk)
            if normalized_error is not None:
                error_code = normalized_error.code

    for payload in payloads:
        if payload not in (None, "", [], {}) and not isinstance(payload, dict):
            has_output = True
        if not isinstance(payload, dict):
            continue
        structural_error_code = provider_payload_structural_error_code(payload)
        if structural_error_code is not None:
            error_code = structural_error_code
            continue
        choices = payload.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if (isinstance(delta, str) and delta) or (
                isinstance(delta, dict)
                and any(
                    delta.get(field) not in (None, "", [], {})
                    for field in (
                        "content",
                        "tool_calls",
                        "function_call",
                        "refusal",
                        "reasoning_content",
                        "reasoning",
                        "reasoning_details",
                        "thinking",
                        "analysis",
                    )
                )
            ):
                has_output = True
            if choice.get("finish_reason") == "content_filter":
                has_output = True
    return error_code, has_output, is_complete


def _observe_provider_stream_task(task: asyncio.Future[Any]) -> None:
    """Consume a detached task result so late completion cannot emit warnings."""
    try:
        task.exception()
    except asyncio.CancelledError:
        return


async def _cancel_provider_stream_task(task: asyncio.Future[Any]) -> None:
    """Cancel and briefly drain a task without letting cleanup extend forever."""
    if task.done():
        _observe_provider_stream_task(task)
        return
    task.cancel()
    done, _ = await asyncio.wait(
        {task},
        timeout=PROVIDER_STREAM_TASK_CANCEL_DRAIN_SECONDS,
    )
    if task in done:
        _observe_provider_stream_task(task)
    else:
        task.add_done_callback(_observe_provider_stream_task)


async def _await_provider_stream_operation(awaitable: Any, timeout: float) -> Any:
    """Await an operation with a hard bound that does not wait for cancellation."""
    if timeout <= 0:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        elif isinstance(awaitable, asyncio.Future):
            awaitable.cancel()
        raise asyncio.TimeoutError
    task = create_bounded_stream_task(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0.0, timeout))
    except asyncio.CancelledError:
        await _cancel_provider_stream_task(task)
        raise
    if task not in done:
        await _cancel_provider_stream_task(task)
        raise asyncio.TimeoutError
    return task.result()


async def _prime_provider_stream_response(
    response: Any,
    error_state: dict[str, Any],
) -> tuple[tuple[Any, ...], str | None, bool, bool]:
    """Read through stream metadata until provider output, a typed error, or completion."""
    buffered: list[Any] = []
    body_iterator = response.body_iterator
    _provider_stream_prime_deadline(error_state)
    error_state.setdefault("prime_active", True)

    async def budget_failure() -> tuple[tuple[Any, ...], str, bool, bool]:
        error_state.update(
            code="provider_unavailable",
            replay_certified=False,
            prime_budget_exceeded=True,
        )
        await _close_provider_stream_response(response)
        return (), "provider_unavailable", False, False

    try:
        while True:
            remaining = _provider_stream_prime_remaining(error_state)
            if remaining <= 0:
                return await budget_failure()
            try:
                chunk = await _await_provider_stream_operation(body_iterator.__anext__(), remaining)
            except (asyncio.TimeoutError, StreamTaskCapacityError):
                return await budget_failure()
            except asyncio.CancelledError:
                await _close_provider_stream_response(response)
                raise
            except StopAsyncIteration:
                return tuple(buffered), None, False, True
            if not error_state.get("prime_raw_counting"):
                if _record_provider_stream_prime_frame(chunk, error_state):
                    return await budget_failure()
            if error_state.get("prime_budget_exceeded"):
                return await budget_failure()
            buffered.append(chunk)
            if is_trusted_local_stream_frame(chunk):
                return tuple(buffered), None, True, False
            pending_code = error_state.get("code")
            if pending_code and not error_state.get("output_started"):
                return tuple(buffered), str(pending_code), False, False
            error_code, has_output, is_complete = _inspect_provider_stream_chunk(chunk)
            if error_code is not None or has_output or is_complete:
                return tuple(buffered), error_code, has_output, is_complete
    finally:
        # Budgets protect preflight only. Long or high-volume streams must not
        # inherit the priming limits once output or completion is observable.
        error_state["prime_active"] = False


async def _close_provider_stream_response(response: Any) -> None:
    """Close a primed response iterator before retrying or returning an HTTP error."""
    if getattr(response, "_tldw_provider_stream_closed", False):
        return
    response._tldw_provider_stream_closed = True
    await _close_provider_stream_iterator(response.body_iterator)


async def _close_provider_stream_iterator(iterator: Any) -> None:
    """Close one captured provider iterator within the cleanup deadline."""
    close = getattr(iterator, "aclose", None)
    if not callable(close):
        close = getattr(iterator, "close", None)
    try:
        if callable(close):
            await invoke_stream_close_bounded(
                close,
                PROVIDER_STREAM_PRIME_CLEANUP_TIMEOUT_SECONDS,
            )
    except asyncio.TimeoutError:
        logger.debug("Provider stream close exceeded bounded cleanup timeout")
    except Exception as close_error:  # noqa: BLE001 - cleanup must not mask a stream error
        logger.debug("Provider stream close failed error_type={}", type(close_error).__name__)
