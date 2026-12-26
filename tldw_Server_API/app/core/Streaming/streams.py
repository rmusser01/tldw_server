import asyncio
import contextlib
import os
import time
from collections.abc import AsyncIterator
from typing import Any, Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.sse import (
    ensure_sse_control_line,
    ensure_sse_line,
    normalize_provider_line,
    sse_data,
    sse_done,
    sse_text,
)
from tldw_Server_API.app.core.Metrics.metrics_manager import (
    MetricDefinition,
    MetricType,
    get_metrics_registry,
)

_STREAM_METRICS_REGISTERED = False

_STREAMING_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _ensure_stream_metrics_registered() -> None:
    global _STREAM_METRICS_REGISTERED
    if _STREAM_METRICS_REGISTERED:
        return
    reg = get_metrics_registry()
    try:
        reg.register_metric(
            MetricDefinition(
                name="sse_enqueue_to_yield_ms",
                type=MetricType.HISTOGRAM,
                description="Time from SSE enqueue to yield (ms)",
                unit="ms",
                labels=["component", "endpoint", "transport"],
                buckets=[0.1, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000],
            )
        )
        reg.register_metric(
            MetricDefinition(
                name="sse_queue_high_watermark",
                type=MetricType.GAUGE,
                description="Max SSE queue size observed",
                unit="items",
                labels=["component", "endpoint", "transport"],
            )
        )
        reg.register_metric(
            MetricDefinition(
                name="ws_send_latency_ms",
                type=MetricType.HISTOGRAM,
                description="WebSocket send_json latency (ms)",
                unit="ms",
                labels=["component", "endpoint", "transport", "kind"],
                buckets=[0.1, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000],
            )
        )
        reg.register_metric(
            MetricDefinition(
                name="ws_pings_total",
                type=MetricType.COUNTER,
                description="Total WS ping frames sent",
                labels=["component", "endpoint", "transport"],
            )
        )
        reg.register_metric(
            MetricDefinition(
                name="ws_ping_failures_total",
                type=MetricType.COUNTER,
                description="Total WS ping send failures",
                labels=["component", "endpoint", "transport"],
            )
        )
        reg.register_metric(
            MetricDefinition(
                name="ws_idle_timeouts_total",
                type=MetricType.COUNTER,
                description="Total WS idle timeouts",
                labels=["component", "endpoint", "transport"],
            )
        )
        _STREAM_METRICS_REGISTERED = True
    except _STREAMING_NONCRITICAL_EXCEPTIONS:
        logger.debug("Stream metrics registration failed or already registered")


def _is_already_accepted_websocket_error(exc: RuntimeError) -> bool:
    """Return True for Starlette's double-accept state error."""
    message = str(exc).lower()
    return (
        (
            "websocket.accept" in message
            and ("websocket.send" in message or "websocket.close" in message)
        )
        or "already accepted" in message
        or ('cannot call "accept"' in message and "connection is established" in message)
        or ("accept" in message and "already" in message and "connection" in message)
    )


class SSEStream:
    """
    SSE stream helper with queue, heartbeats, and optional idle/max enforcement.

    Features:
    - Bounded queue (default maxsize 256; block on full)
    - Heartbeats (comment or data mode)
    - Provider control pass-through toggle for upstream normalization flows
    - Idle timeout and max duration enforcement (idle tracks last emitted line for connection liveness)
    - Optional labels dict for metrics tagging (not enforced here)
    """

    def __init__(
        self,
        *,
        heartbeat_interval_s: Optional[float] = None,
        heartbeat_mode: Optional[str] = None,  # "comment" or "data"; env-driven by default
        queue_maxsize: Optional[int] = None,
        close_on_error: bool = True,
        idle_timeout_s: Optional[float] = None,
        max_duration_s: Optional[float] = None,
        provider_control_passthru: Optional[bool] = None,
        control_filter: Optional[Callable[[str, str], Optional[tuple[str, str]]]] = None,
        labels: Optional[dict[str, str]] = None,
    ) -> None:
        self.heartbeat_interval_s = (
            heartbeat_interval_s
            if heartbeat_interval_s is not None
            else float(os.getenv("STREAM_HEARTBEAT_INTERVAL_S", "10"))
        )
        self.heartbeat_mode = (
            heartbeat_mode if heartbeat_mode is not None else os.getenv("STREAM_HEARTBEAT_MODE", "comment")
        )
        self.queue_maxsize = (
            queue_maxsize if queue_maxsize is not None else int(os.getenv("STREAM_QUEUE_MAXSIZE", "256"))
        )
        self.close_on_error = close_on_error
        self.idle_timeout_s = (
            idle_timeout_s
            if idle_timeout_s is not None
            else _parse_float_env("STREAM_IDLE_TIMEOUT_S")
        )
        self.max_duration_s = (
            max_duration_s
            if max_duration_s is not None
            else _parse_float_env("STREAM_MAX_DURATION_S")
        )
        self.provider_control_passthru = (
            provider_control_passthru
            if provider_control_passthru is not None
            else (os.getenv("STREAM_PROVIDER_CONTROL_PASSTHRU", "0") == "1")
        )
        self.control_filter = control_filter
        self.labels = labels or {}

        _ensure_stream_metrics_registered()
        self._queue: asyncio.Queue[tuple[str, float]] = asyncio.Queue(maxsize=self.queue_maxsize)
        self._terminal: tuple[tuple[str, float], ...] = ()
        self._frame_open = False
        self._writable = asyncio.Event()
        self._closed = False
        self._done_enqueued = False
        self._high_watermark = 0
        self._labels = {"transport": "sse"}
        self._labels.update(self.labels)

    async def send_event(
        self,
        event: str,
        data: Any | None = None,
        *,
        event_id: Optional[str] = None,
        retry: Optional[int] = None,
    ) -> None:
        # Compose a single SSE frame: optional id/retry, event line, then data or a blank line.
        if event_id is not None:
            await self._enqueue(ensure_sse_control_line(f"id: {event_id}"))
        if retry is not None:
            await self._enqueue(ensure_sse_control_line(f"retry: {retry}"))
        await self._enqueue(ensure_sse_control_line(f"event: {event}"))
        if data is not None:
            await self.send_json(data)
        else:
            # SSE requires a blank line to dispatch event
            await self._enqueue("\n")

    async def send_json(self, payload: dict[str, Any], *, force: bool = False) -> None:
        await self._enqueue(sse_data(payload), force=force)

    async def send_text(self, text: str) -> None:
        """Send one application text event with its original whitespace."""
        await self._enqueue(sse_text(text))

    async def send_raw_sse_line(self, line: str) -> None:
        for raw_line in str(line).splitlines() or [str(line)]:
            normalized = normalize_provider_line(
                raw_line,
                provider_control_passthru=self.provider_control_passthru,
                control_filter=self.control_filter,
            )
            if normalized is not None:
                await self._enqueue(normalized)

    async def error(
        self,
        code: str,
        message: str,
        *,
        data: Optional[dict[str, Any]] = None,
        close: Optional[bool] = None,
        force: bool = False,
    ) -> None:
        payload: dict[str, Any] = {"error": {"code": code, "message": message}}
        if data is not None:
            payload["error"]["data"] = data
        should_close = self.close_on_error if close is None else bool(close)
        if force and should_close:
            self._finish_with_error(sse_data(payload))
            return
        await self.send_json(payload, force=force)
        if should_close:
            await self.done()

    def _finish_terminal(self, *lines: str) -> None:
        """Append bounded terminal frames without displacing queued events."""
        if self._closed:
            return
        now = time.monotonic()
        # End a control-only frame before terminal frames can inherit its event name.
        prefix = (("\n", now),) if self._frame_open else ()
        self._terminal = (*prefix, *((line, now) for line in lines))
        self._frame_open = False
        if self._queue.empty() and self._terminal:
            # Wake a subscriber blocked in get(). With data pending it will already
            # drain the queue before reading the terminal frames.
            self._queue.put_nowait(self._terminal[0])
            self._terminal = self._terminal[1:]
        self._done_enqueued = True
        self._close()

    def _finish_with_error(self, reason: str) -> None:
        """Append a bounded terminal pair without displacing a queued event's payload."""
        self._finish_terminal(reason, sse_done())

    async def done(self, *, force: bool = False) -> None:
        if self._closed or (self._done_enqueued and not force):
            return
        if force:
            self._finish_terminal(sse_done())
            return
        self._done_enqueued = True
        try:
            await self._enqueue(sse_done(), force=False)
        except asyncio.CancelledError:
            if not self._closed:
                self._done_enqueued = False
            raise
        self._close()

    def _close(self) -> None:
        """Release backpressured senders even when the subscriber disconnects."""
        self._closed = True
        self._writable.set()

    async def iter_sse(self) -> AsyncIterator[str]:
        """Emit individual SSE lines without recording their contents in diagnostics."""
        try:
            async for line, enq_ts in self._iter_lines():
                if enq_ts is not None:
                    dt_ms = max(0.0, (time.monotonic() - enq_ts) * 1000.0)
                    with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                        get_metrics_registry().observe("sse_enqueue_to_yield_ms", dt_ms, self._labels)
                    with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                        logger.debug("SSEStream yielding {} characters after {:.2f} ms", len(line), dt_ms)
                yield line
        finally:
            self._close()

    async def _iter_lines(self) -> AsyncIterator[tuple[str, float | None]]:
        """Schedule queued lines and out-of-band heartbeats against stream deadlines."""
        start_ts = time.monotonic()
        last_emit_ts = start_ts
        last_hb_ts = start_ts

        while not self._closed:
            now = time.monotonic()
            # Enforce max duration proactively even when data continues flowing
            if self.max_duration_s and self.max_duration_s > 0 and now >= start_ts + self.max_duration_s:
                await self.error(
                    "max_duration_exceeded",
                    "stream exceeded maximum duration",
                    close=True,
                    force=True,
                )
                break
            # Compute deadlines
            next_heartbeat_delta = None
            # A reliable DONE may still be waiting for a queue slot. An expired
            # heartbeat timer must yield to that writer once the frame drains.
            if (
                self.heartbeat_interval_s
                and self.heartbeat_interval_s > 0
                and not (self._frame_open or self._done_enqueued)
            ):
                hb_due_at = last_hb_ts + self.heartbeat_interval_s
                next_heartbeat_delta = max(0.0, hb_due_at - now)

            # Idle timeout is based on last emitted line (including heartbeats) for liveness tracking.
            idle_delta = None
            if self.idle_timeout_s and self.idle_timeout_s > 0:
                idle_due_at = last_emit_ts + self.idle_timeout_s
                idle_delta = max(0.0, idle_due_at - now)

            max_delta = None
            if self.max_duration_s and self.max_duration_s > 0:
                max_due_at = start_ts + self.max_duration_s
                max_delta = max(0.0, max_due_at - now)

            timeouts = [d for d in (next_heartbeat_delta, idle_delta, max_delta) if d is not None]
            timeout = min(timeouts) if timeouts else None

            try:
                if timeout is not None and timeout <= 0:
                    # Avoid wait_for(timeout=0) which can time out even with queued data.
                    try:
                        line, enq_ts = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        raise asyncio.TimeoutError from None
                elif timeout is not None:
                    line, enq_ts = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                else:
                    line, enq_ts = await self._queue.get()
                self._writable.set()
                last_emit_ts = time.monotonic()
                yield line, enq_ts
                continue
            except asyncio.TimeoutError:
                now = time.monotonic()

                # Check terminal conditions first
                if self.idle_timeout_s and self.idle_timeout_s > 0:
                    if now >= last_emit_ts + self.idle_timeout_s:
                        await self.error("idle_timeout", "idle timeout", close=True, force=True)
                        break
                # Max duration is also enforced above to cover active-stream cases

                # Heartbeat (suppressed once DONE is enqueued)
                if self.heartbeat_interval_s and self.heartbeat_interval_s > 0 and not self._done_enqueued:
                    if not self._frame_open and now >= last_hb_ts + self.heartbeat_interval_s:
                        # A producer can fill the final slot as the timed get expires.
                        # Drain it first. Only explicitly forced messages may evict data.
                        if not self._queue.empty():
                            continue
                        with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                            logger.debug(
                                f"SSEStream heartbeat emit mode={self.heartbeat_mode} interval_s={self.heartbeat_interval_s}"
                            )
                        last_emit_ts = last_hb_ts = time.monotonic()
                        heartbeat = (
                            sse_data({"heartbeat": True}) if self.heartbeat_mode == "data" else ensure_sse_line(":")
                        )
                        yield heartbeat, None
                        continue

        # Drain any remaining items (e.g., DONE) if the loop was closed by error/done
        while not self._queue.empty():
            yield self._queue.get_nowait()
        terminal, self._terminal = self._terminal, ()
        for item in terminal:
            yield item

    async def _enqueue(self, line: str, *, force: bool = False) -> None:
        """Block ordinary writers until a slot opens or the consumer goes away."""
        enq_ts = time.monotonic()
        while not self._closed and self._queue.full():
            if force:
                # Explicit force retains its lossy policy for ordinary frames.
                self._queue.get_nowait()
                break
            self._writable.clear()
            await self._writable.wait()
        if self._closed:
            return
        self._queue.put_nowait((line, enq_ts))
        # Track the queue tail, including controls yet to reach the subscriber.
        # Neither heartbeats nor forced errors should inherit a partial event.
        if line in ("\n", "\r\n") or line.endswith(("\n\n", "\r\n\r\n")):
            self._frame_open = False
        elif not line.startswith(":"):
            self._frame_open = True
        try:
            qsize = self._queue.qsize()
            if qsize > self._high_watermark:
                self._high_watermark = qsize
                get_metrics_registry().set_gauge("sse_queue_high_watermark", float(self._high_watermark), self._labels)
        except _STREAMING_NONCRITICAL_EXCEPTIONS:
            pass


class WebSocketStream:
    """
    WebSocket stream helper providing standardized lifecycle frames, optional ping loop,
    close code mapping, and metrics.
    """

    def __init__(
        self,
        websocket: Any,
        *,
        heartbeat_interval_s: Optional[float] = None,
        close_on_done: bool = True,
        compat_error_type: bool = False,
        idle_timeout_s: Optional[float] = None,
        labels: Optional[dict[str, str]] = None,
    ) -> None:
        _ensure_stream_metrics_registered()
        self.ws = websocket
        self.heartbeat_interval_s = heartbeat_interval_s if heartbeat_interval_s is not None else float(
            os.getenv("STREAM_HEARTBEAT_INTERVAL_S", "10")
        )
        self.close_on_done = close_on_done
        self.compat_error_type = compat_error_type
        self.idle_timeout_s = idle_timeout_s
        self.labels = labels or {}
        self._labels = {"transport": "ws"}
        self._labels.update(self.labels)

        self._running = False
        self._ping_task: Optional[asyncio.Task] = None
        self._idle_task: Optional[asyncio.Task] = None
        self._last_activity = time.monotonic()

    async def start(self) -> None:
        self._running = True
        # Accept the connection if not already accepted
        try:
            already_accepted = False
            try:
                # Starlette exposes application_state when available
                state = getattr(self.ws, "application_state", None)
                # Avoid importing starlette if not present in tests
                if state is not None:
                    # Compare string form to avoid importing WebSocketState enum
                    if str(state).upper().endswith("CONNECTED"):
                        already_accepted = True
            except _STREAMING_NONCRITICAL_EXCEPTIONS:
                already_accepted = False
            if hasattr(self.ws, "accept") and not already_accepted:
                try:
                    await maybe_await(self.ws.accept())
                except RuntimeError as exc:
                    if not _is_already_accepted_websocket_error(exc):
                        raise
        except asyncio.CancelledError:
            self._running = False
            raise
        except _STREAMING_NONCRITICAL_EXCEPTIONS:
            self._running = False
            raise
        if self.heartbeat_interval_s and self.heartbeat_interval_s > 0:
            self._ping_task = asyncio.create_task(self._ping_loop())
        if self.idle_timeout_s and self.idle_timeout_s > 0:
            self._idle_task = asyncio.create_task(self._idle_loop())

    async def stop(self) -> None:
        self._running = False
        current_task = asyncio.current_task()
        for attr in ("_ping_task", "_idle_task"):
            task = getattr(self, attr)
            if task:
                if task is current_task:
                    continue
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    # Python 3.11+ raises CancelledError as BaseException; ignore on shutdown
                    pass
                except _STREAMING_NONCRITICAL_EXCEPTIONS:
                    pass
                setattr(self, attr, None)

    def mark_activity(self) -> None:
        self._last_activity = time.monotonic()

    async def receive_text(self) -> str:
        """Receive a text frame and mark activity for idle tracking."""
        text = await maybe_await(self.ws.receive_text())
        with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
            self.mark_activity()
        return text

    async def receive_json(self) -> Any:
        """Receive a JSON frame and mark activity for idle tracking."""
        data = await maybe_await(self.ws.receive_json())
        with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
            self.mark_activity()
        return data

    async def send_event(self, event: str, data: Any | None = None) -> None:
        # Optional WS event frame
        payload = {"type": "event", "event": event}
        if data is not None:
            payload["data"] = data
        await self._send_json_with_metrics(payload, kind="event")

    async def send_json(self, payload: dict[str, Any]) -> None:
        await self._send_json_with_metrics(payload, kind="json")

    async def done(self, *, close_code: int = 1000) -> None:
        try:
            await self._send_json_with_metrics({"type": "done"}, kind="done")
            if self.close_on_done:
                with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                    await maybe_await(self.ws.close(code=close_code))
        finally:
            await self.stop()

    async def error(self, code: str, message: str, *, data: Optional[dict[str, Any]] = None) -> None:
        payload: dict[str, Any] = {"type": "error", "code": code, "message": message}
        if data is not None:
            payload["data"] = data
        if self.compat_error_type:
            payload["error_type"] = code
            # Compatibility shim: surface certain data fields at top-level
            try:
                if isinstance(data, dict) and "quota" in data:
                    payload["quota"] = data.get("quota")
            except _STREAMING_NONCRITICAL_EXCEPTIONS:
                pass
        close_code = self._map_close_code(code)
        try:
            await self._send_json_with_metrics(payload, kind="error")
            with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                await maybe_await(self.ws.close(code=close_code))
        finally:
            await self.stop()

    async def _send_json_with_metrics(self, payload: dict[str, Any], *, kind: str) -> None:
        t0 = time.monotonic()
        sent = False
        try:
            await maybe_await(self.ws.send_json(payload))
            sent = True
        except _STREAMING_NONCRITICAL_EXCEPTIONS:
            self._running = False
            raise
        finally:
            dt_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
            with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                get_metrics_registry().observe("ws_send_latency_ms", dt_ms, {**self._labels, "kind": kind})
            # A local keepalive does not acknowledge peer or application activity.
            if sent and kind != "ping":
                self.mark_activity()

    async def _ping_loop(self) -> None:
        reg = get_metrics_registry()
        try:
            while self._running:
                await asyncio.sleep(self.heartbeat_interval_s)
                if not self._running:
                    break
                try:
                    await self._send_json_with_metrics({"type": "ping"}, kind="ping")
                    reg.increment("ws_pings_total", 1, self._labels)
                except _STREAMING_NONCRITICAL_EXCEPTIONS:
                    reg.increment("ws_ping_failures_total", 1, self._labels)
                    self._running = False
                    break
        except asyncio.CancelledError:
            return

    async def _idle_loop(self) -> None:
        reg = get_metrics_registry()
        try:
            while self._running:
                await asyncio.sleep(max(0.05, min(self.idle_timeout_s or 60.0, 1.0)))
                if not self._running:
                    break
                now = time.monotonic()
                if self.idle_timeout_s and now - self._last_activity >= self.idle_timeout_s:
                    # Close with 1001 and increment counter
                    reg.increment("ws_idle_timeouts_total", 1, self._labels)
                    with contextlib.suppress(_STREAMING_NONCRITICAL_EXCEPTIONS):
                        await maybe_await(self.ws.close(code=1001))
                    self._running = False
                    break
        except asyncio.CancelledError:
            return

    @staticmethod
    def _map_close_code(code: str) -> int:
        lower = (code or "").lower()
        if lower == "quota_exceeded":
            return 1008
        if lower == "idle_timeout":
            return 1001
        if lower in ("internal_error", "transport_error", "provider_error"):
            return 1011
        return 1000


async def maybe_await(value: Any) -> Any:
    if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
        return await value
    return value


def _parse_float_env(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        return float(raw)
    except _STREAMING_NONCRITICAL_EXCEPTIONS:
        logger.debug("Invalid float in stream env")
        return None
