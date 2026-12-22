from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass

from loguru import logger

from tldw_Server_API.app.core.config_sections.redis import redis_url_env
from tldw_Server_API.app.core.Infrastructure.redis_factory import create_sync_redis_client
from tldw_Server_API.app.core.testing import is_truthy

try:
    import redis as _redis_lib
    _REDIS_EXCEPTIONS: tuple[type[Exception], ...] = (_redis_lib.RedisError,)
except ImportError:
    _REDIS_EXCEPTIONS = ()

_SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,
) + _REDIS_EXCEPTIONS


_HISTORY_SIZE = 100
_DISPATCH_BATCH = 64
_RECONNECT_SECONDS = 300


@dataclass
class _Delivery:
    """One bounded backlog owned by one subscriber, independent of run ID reuse."""

    loop: asyncio.AbstractEventLoop | None
    pending: deque[dict]
    replaying: bool = False
    dropped: int = 0


class RunStreamHub:
    """In-memory pub/sub for run log/event streaming with caps and backpressure."""

    def __init__(self) -> None:
        self._queues: dict[str, list[tuple[_Delivery, asyncio.Queue]]] = {}
        self._buffers: dict[str, deque[dict]] = {}
        self._log_bytes: dict[str, int] = {}
        self._truncated: set[str] = set()
        self._ended: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.RLock()
        self._max_queue = 1000
        self._max_log_bytes_default = 10 * 1024 * 1024
        self._seq: dict[str, int] = {}
        # Fixed retention keeps insertion order identical to deadline order.
        self._expires: OrderedDict[str, float] = OrderedDict()
        self._expiry_timer: threading.Timer | None = None
        # Interactive stdin caps and state per run
        self._stdin_cfg: dict[str, dict] = {}
        self._stdin_state: dict[str, dict] = {}
        # Inbound stdin data queues per run (producer: WS handler; consumer: runner)
        self._stdin_queues: dict[str, queue.Queue[bytes]] = {}
        self._stdin_consumers: dict[str, queue.Queue[bytes]] = {}
        # Optional Redis fan-out (cross-worker broadcast)
        self._redis_enabled: bool = False
        self._redis_stop = threading.Event()
        self._redis_ready = threading.Event()
        self._redis_client: _redis_lib.Redis | None = None
        self._redis_thread: threading.Thread | None = None
        self._redis_channel: str = str(os.getenv("SANDBOX_WS_REDIS_CHANNEL") or "tldw:sandbox:streams:v1")
        self._instance_id: str = uuid.uuid4().hex
        self._maybe_enable_redis_fanout()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach waiting synchronous subscribers without moving active queues."""
        with self._lock:
            self._loop = loop
            for subscribers in self._queues.values():
                for delivery, q in subscribers:
                    if delivery.loop is not None and not delivery.loop.is_closed():
                        continue
                    delivery.loop = loop
                    if delivery.pending and not delivery.replaying:
                        self._schedule_dispatch(delivery, q)

    def subscribe(self, run_id: str) -> asyncio.Queue:
        """Subscribe to live frames only."""
        return self._subscribe(run_id, None)

    def subscribe_with_buffer(self, run_id: str) -> asyncio.Queue:
        """Subscribe a new consumer and pre-fill its queue with buffered frames."""
        return self._subscribe(run_id, 0)

    def subscribe_with_buffer_from_seq(self, run_id: str, from_seq: int) -> asyncio.Queue:
        """Subscribe and pre-fill only buffered frames with seq >= from_seq.

        Live frames are delivered as usual.
        """
        return self._subscribe(run_id, max(0, int(from_seq or 0)))

    def _subscribe(self, run_id: str, from_seq: int | None) -> asyncio.Queue:
        """Atomically take a snapshot and register for subsequent publications.

        A synchronous caller can be on another thread than its delivery loop.
        Hold live dispatch until replay completes, without copying under the lock.
        """
        q = asyncio.Queue(self._max_queue)
        with self._lock:
            loop: asyncio.AbstractEventLoop | None
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = self._loop
            history = [
                frame for frame in self._buffers.get(run_id, ())
                if from_seq is not None and frame["seq"] >= from_seq
            ]
            delivery = _Delivery(loop, deque(maxlen=q.maxsize), replaying=bool(history))
            self._queues.setdefault(run_id, []).append((delivery, q))
        if history:
            self._deliver(q, history)
            with self._lock:
                delivery.replaying = False
                if delivery.pending:
                    self._schedule_dispatch(delivery, q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        """Remove a subscriber queue for a run.

        This is best-effort and safe to call multiple times.
        """
        with self._lock:
            subs = self._queues.get(run_id) or []
            if not subs:
                return
            remaining = []
            for delivery, queue in subs:
                if queue is q:
                    delivery.pending.clear()
                else:
                    remaining.append((delivery, queue))
            if remaining:
                self._queues[run_id] = remaining
            else:
                self._queues.pop(run_id, None)

    def _publish(self, run_id: str, frame: dict) -> None:
        # Local dispatch first
        self._publish_local(run_id, frame)
        # Redis relay for cross-worker subscribers if enabled
        try:
            client = self._redis_client
            if client is not None and not self._redis_stop.is_set():
                payload = {"origin": self._instance_id, "run_id": run_id, "frame": frame}
                data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                # fire-and-forget; swallow errors
                client.publish(self._redis_channel, data)
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS as e:
            logger.debug("Sandbox Redis publish failed ({})", type(e).__name__)

    def _publish_local(self, run_id: str, frame: dict) -> None:
        """Number frames in local publication order, including live-only heartbeats."""
        with self._lock:
            terminal = frame.get("type") == "event" and frame.get("event") == "end"
            if run_id in self._expires and (terminal or frame.get("type") == "heartbeat"):
                return
            seq = self._seq.get(run_id, 0) + 1
            self._seq[run_id] = seq
            frame = {**frame, "seq": seq}
            if frame.get("type") != "heartbeat":
                if run_id not in self._buffers:
                    self._buffers[run_id] = deque(maxlen=_HISTORY_SIZE)
                self._buffers[run_id].append(frame)
            for delivery, q in self._queues.get(run_id, ()):
                was_empty = not delivery.pending
                if len(delivery.pending) == delivery.pending.maxlen:
                    delivery.dropped += 1
                delivery.pending.append(frame)
                if was_empty and not delivery.replaying:
                    self._schedule_dispatch(delivery, q)
            if terminal:
                # Runs received through Redis need the same lifecycle as local runs.
                self._ended.add(run_id)
                self._expires[run_id] = time.monotonic() + _RECONNECT_SECONDS
                self._schedule_expiry_locked()

    def reset_loop(self) -> None:
        """Clear the fallback loop between test clients."""
        with self._lock:
            self._loop = None

    def _schedule_dispatch(self, delivery: _Delivery, q: asyncio.Queue) -> None:
        """Post one wakeup, or leave the bounded backlog for set_loop.

        An open loop that has not started yet runs its callback on startup.
        """
        loop = delivery.loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._do_dispatch, delivery, q)
        except RuntimeError as exc:
            delivery.loop = None
            logger.debug("Sandbox subscriber loop closed during dispatch: {}", exc)

    def _do_dispatch(self, delivery: _Delivery, q: asyncio.Queue) -> None:
        """Yield after one batch. A detached queue may finish without touching run maps."""
        with self._lock:
            pending = delivery.pending
            batch = [pending.popleft() for _ in range(min(_DISPATCH_BATCH, len(pending)))]
            if pending:
                asyncio.get_running_loop().call_soon(self._do_dispatch, delivery, q)
            dropped, delivery.dropped = delivery.dropped, 0
        if dropped:
            self._record_drops(dropped)
        self._deliver(q, batch)

    def _deliver(self, q: asyncio.Queue, frames: list[dict]) -> None:
        """Copy outside the lock so a slow subscriber cannot stall other runs."""
        for frame in frames:
            try:
                self._queue_put_nowait(q, copy.deepcopy(frame))
            except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Sandbox frame delivery failed: {}", exc)

    @staticmethod
    def _record_drops(count: int) -> None:
        """Count both dispatcher and subscriber queue overflows."""
        try:
            from tldw_Server_API.app.core.Metrics import increment_counter
            increment_counter(
                "sandbox_ws_queue_drops_total",
                value=count,
                labels={"component": "sandbox", "reason": "drop_oldest"},
            )
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
            pass

    @staticmethod
    def _queue_put_nowait(q: asyncio.Queue, item: dict) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            # Drop oldest by draining one, then put
            q.get_nowait()
            RunStreamHub._record_drops(1)
            q.put_nowait(item)

    def publish_event(self, run_id: str, event: str, data: dict | None = None) -> None:
        # Deduplicate final end event to avoid double-emission from runner and service
        if event == "end":
            with self._lock:
                # Protect _ended access with the lock and avoid duplicates
                if run_id in self._ended:
                    return
                self._ended.add(run_id)
        frame = {"type": "event", "event": event, "data": data or {}}
        self._publish(run_id, frame)

    def has_ended(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._ended

    def publish_heartbeat(self, run_id: str) -> bool:
        """Publish a heartbeat frame unless the run is already ended."""
        with self._lock:
            if run_id in self._ended:
                return False
        self._publish(run_id, {"type": "heartbeat"})
        return True

    def publish_truncated(self, run_id: str, reason: str) -> None:
        """Publish a truncated frame with a reason code."""
        self._publish(run_id, {"type": "truncated", "reason": str(reason)})

    def mark_log_truncated(self, run_id: str) -> None:
        """Mark a run as log-truncated when a runner caps file-backed output."""
        with self._lock:
            should_emit = self._mark_log_truncated_locked(run_id)
        if should_emit:
            self._emit_log_truncated(run_id)

    def publish_stdout(self, run_id: str, chunk: bytes, max_log_bytes: int | None = None) -> None:
        self._publish_stream(run_id, "stdout", chunk, max_log_bytes=max_log_bytes)

    def publish_stderr(self, run_id: str, chunk: bytes, max_log_bytes: int | None = None) -> None:
        self._publish_stream(run_id, "stderr", chunk, max_log_bytes=max_log_bytes)

    def _publish_stream(self, run_id: str, kind: str, chunk: bytes, *, max_log_bytes: int | None) -> None:
        cap = max_log_bytes or self._max_log_bytes_default
        with self._lock:
            used = self._log_bytes.get(run_id, 0)
            if used >= cap:
                should_emit = self._mark_log_truncated_locked(run_id)
                remaining = 0
            else:
                should_emit = False
                remaining = cap - used
        if used >= cap:
            if should_emit:
                self._emit_log_truncated(run_id)
            return
        data = chunk[:remaining]
        truncated_chunk = len(chunk) > len(data)
        try:
            text = data.decode("utf-8")
            frame = {"type": kind, "encoding": "utf8", "data": text}
        except UnicodeDecodeError:
            b64 = base64.b64encode(data).decode("ascii")
            frame = {"type": kind, "encoding": "base64", "data": b64}
        with self._lock:
            self._log_bytes[run_id] = self._log_bytes.get(run_id, 0) + len(data)
        self._publish(run_id, frame)
        if truncated_chunk:
            with self._lock:
                should_emit = self._mark_log_truncated_locked(run_id)
            if should_emit:
                self._emit_log_truncated(run_id)

    def _mark_log_truncated_locked(self, run_id: str) -> bool:
        if run_id in self._truncated:
            return False
        self._truncated.add(run_id)
        return True

    def _emit_log_truncated(self, run_id: str) -> None:
        self._publish(run_id, {"type": "truncated", "reason": "log_cap"})
        try:
            from tldw_Server_API.app.core.Metrics import increment_counter
            increment_counter(
                "sandbox_log_truncations_total",
                labels={"component": "sandbox", "reason": "log_cap"},
            )
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
            pass

    def drain_buffer(self, run_id: str, q: asyncio.Queue) -> None:
        """Replay the bounded history into a caller-provided queue."""
        with self._lock:
            history = list(self._buffers.get(run_id, ()))
        self._deliver(q, history)

    def get_buffer_snapshot(self, run_id: str) -> list[dict]:
        """Return the latest 100 numbered frames, excluding heartbeats."""
        with self._lock:
            history = list(self._buffers.get(run_id, ()))
        return [copy.deepcopy(frame) for frame in history]

    # -----------------
    # Interactive stdin
    # -----------------
    def configure_stdin(self, run_id: str, *, interactive: bool,
                         stdin_max_bytes: int | None = None,
                         stdin_max_frame_bytes: int | None = None,
                         stdin_bps: int | None = None,
                         stdin_idle_timeout_sec: int | None = None) -> None:
        """Configure stdin caps for a run. If interactive is False, clears any config."""
        with self._lock:
            if not interactive:
                self._stdin_cfg.pop(run_id, None)
                self._stdin_state.pop(run_id, None)
                return
            cfg = {
                "interactive": True,
                "stdin_max_bytes": int(stdin_max_bytes) if stdin_max_bytes is not None else None,
                "stdin_max_frame_bytes": int(stdin_max_frame_bytes) if stdin_max_frame_bytes is not None else None,
                "stdin_bps": int(stdin_bps) if stdin_bps is not None else None,
                "stdin_idle_timeout_sec": int(stdin_idle_timeout_sec) if stdin_idle_timeout_sec is not None else None,
            }
            self._stdin_cfg[run_id] = cfg
            st = self._stdin_state.get(run_id) or {}
            # Initialize token bucket and counters
            import time as _time
            st.setdefault("bytes_total", 0)
            st.setdefault("last_refill", float(_time.time()))
            # bucket capacity equals 1 second worth of tokens
            rate = cfg.get("stdin_bps") or 0
            st.setdefault("tokens", int(rate))
            st["rate"] = int(rate)
            st.setdefault("last_input", float(_time.time()))
            self._stdin_state[run_id] = st

    def get_stdin_config(self, run_id: str) -> dict | None:
        with self._lock:
            cfg = self._stdin_cfg.get(run_id)
            return dict(cfg) if cfg else None

    def _refill_tokens(self, st: dict) -> None:
        try:
            import time as _time
            now = float(_time.time())
            last = float(st.get("last_refill", now))
            rate = int(st.get("rate", 0))
            if rate <= 0:
                st["last_refill"] = now
                return
            delta = max(0.0, now - last)
            add = int(delta * rate)
            cap = rate  # 1s burst
            tokens = int(st.get("tokens", 0))
            tokens = min(cap, tokens + add)
            st["tokens"] = tokens
            st["last_refill"] = now
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
            return

    def consume_stdin(self, run_id: str, data_len: int) -> tuple[int, str | None]:
        """Consume stdin bytes for a run according to configured caps.

        Returns a tuple of (allowed_bytes, reason_if_truncated). If allowed_bytes is 0
        and a reason is provided, the caller may drop the frame or retry later.
        """
        with self._lock:
            cfg = self._stdin_cfg.get(run_id)
            if not cfg or not cfg.get("interactive"):
                return (0, None)
            st = self._stdin_state.setdefault(run_id, {})
            # refill tokens for rate limiting
            self._refill_tokens(st)
            allowed = int(data_len)
            reason: str | None = None
            # Per-frame cap
            if cfg.get("stdin_max_frame_bytes") is not None:
                mfb = int(cfg["stdin_max_frame_bytes"])
                if allowed > mfb:
                    allowed = mfb
                    reason = reason or "stdin_frame_cap"
            # Rate limit
            tokens = int(st.get("tokens", 0))
            if cfg.get("stdin_bps") is not None:
                if tokens <= 0:
                    allowed = 0
                    reason = reason or "stdin_rate"
                else:
                    if allowed > tokens:
                        allowed = tokens
                        reason = reason or "stdin_rate"
                    st["tokens"] = max(0, tokens - allowed)
            # Total cap
            if cfg.get("stdin_max_bytes") is not None and allowed > 0:
                used = int(st.get("bytes_total", 0))
                remain = max(0, int(cfg["stdin_max_bytes"]) - used)
                if remain <= 0:
                    allowed = 0
                    reason = reason or "stdin_cap"
                else:
                    if allowed > remain:
                        allowed = remain
                        reason = reason or "stdin_cap"
            # Update counters
            if allowed > 0:
                st["bytes_total"] = int(st.get("bytes_total", 0)) + int(allowed)
                import time as _time
                st["last_input"] = float(_time.time())
            return (int(allowed), reason)

    def get_stdin_idle_timeout(self, run_id: str) -> int | None:
        with self._lock:
            cfg = self._stdin_cfg.get(run_id) or {}
            val = cfg.get("stdin_idle_timeout_sec")
            return int(val) if val is not None else None

    def get_last_stdin_input_time(self, run_id: str) -> float | None:
        with self._lock:
            st = self._stdin_state.get(run_id) or {}
            return float(st.get("last_input")) if st.get("last_input") is not None else None

    # -----------------
    # Stdin data piping
    # -----------------
    def register_stdin_consumer(self, run_id: str) -> queue.Queue[bytes]:
        """Mark the runner-side pump as local, preserving input queued during startup."""
        with self._lock:
            if run_id in self._stdin_consumers:
                raise RuntimeError("Run already has a stdin pump")
            consumer = self.get_stdin_queue(run_id)
            self._stdin_consumers[run_id] = consumer
            return consumer

    def unregister_stdin_consumer(self, run_id: str, consumer: queue.Queue[bytes]) -> None:
        with self._lock:
            if self._stdin_consumers.get(run_id) is consumer:
                self._stdin_consumers.pop(run_id)
                self._stdin_queues.pop(run_id, None)

    def is_current_consumer(self, run_id: str, consumer: queue.Queue[bytes]) -> bool:
        with self._lock:
            return run_id not in self._ended and self._stdin_consumers.get(run_id) is consumer

    def subscribe_live_stdin(self, run_id: str) -> tuple[asyncio.Queue, queue.Queue[bytes]] | None:
        """Pair future output with this pump generation, excluding even pending frames."""
        with self._lock:
            consumer = self._stdin_consumers.get(run_id)
            if consumer is None or run_id in self._ended:
                return None
            return self.subscribe(run_id), consumer

    def push_stdin(
        self, run_id: str, data: bytes, *, required: bool = False, consumer: queue.Queue[bytes] | None = None,
    ) -> None:
        """Queue raw stdin bytes for a run.

        The WebSocket handler should call consume_stdin() to enforce caps before
        calling push_stdin(); this method simply enqueues the (possibly truncated)
        bytes for the runner-side pump to write to the process. RPC callers set
        required to propagate a failed enqueue to every waiting request.
        """
        if not data:
            return
        with self._lock:
            if consumer is not None and not self.is_current_consumer(run_id, consumer):
                raise ConnectionError("Sandbox stdin pump is no longer attached")
            try:
                self.get_stdin_queue(run_id).put_nowait(bytes(data))
            except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS as exc:
                if required:
                    raise ConnectionError("Sandbox stdin write failed") from exc

    def get_stdin_queue(self, run_id: str) -> queue.Queue[bytes]:
        """Return the thread-safe Queue for stdin bytes for a run (create if absent)."""
        with self._lock:
            q = self._stdin_queues.get(run_id)
            if q is None:
                q = queue.Queue()
                self._stdin_queues[run_id] = q
            return q

    def close(self, run_id: str) -> None:
        # Use publish_event so end-event deduplication applies
        self.publish_event(run_id, "end", {})
        # Cleanup all per-run state to prevent memory leaks
        self.cleanup_run(run_id)

    def get_log_bytes(self, run_id: str) -> int:
        """Return the total number of bytes published to stdout/stderr for a run."""
        with self._lock:
            return int(self._log_bytes.get(run_id, 0))

    def is_log_truncated(self, run_id: str) -> bool:
        """Return whether stdout/stderr streaming hit the configured byte cap."""
        with self._lock:
            return run_id in self._truncated

    def _schedule_expiry_locked(self) -> None:
        """Use a single wakeup for the earliest terminal deadline, even without a loop."""
        if self._expiry_timer is not None or not self._expires:
            return
        deadline = next(iter(self._expires.values()))
        delay = max(0.0, deadline - time.monotonic())
        timer = threading.Timer(delay, lambda: self._expire_runs(timer))
        timer.daemon = True
        self._expiry_timer = timer
        timer.start()

    def _expire_runs(self, timer: threading.Timer) -> None:
        """Recheck current deadlines so old wakeups cannot expire a reused run ID."""
        with self._lock:
            if timer is not self._expiry_timer:
                return
            self._expiry_timer = None
            now = time.monotonic()
            while self._expires:
                run_id, deadline = next(iter(self._expires.items()))
                if deadline > now:
                    break
                self.cleanup_run(run_id)
            self._schedule_expiry_locked()

    def cleanup_run(self, run_id: str) -> None:
        """Detach all run state. Pending terminal frames belong to the old queues."""
        with self._lock:
            subscribers = self._queues.pop(run_id, ())
            if run_id not in self._ended:
                for delivery, _ in subscribers:
                    delivery.pending.clear()
            self._buffers.pop(run_id, None)
            self._log_bytes.pop(run_id, None)
            self._truncated.discard(run_id)
            self._ended.discard(run_id)
            self._seq.pop(run_id, None)
            self._stdin_consumers.pop(run_id, None)
            self._stdin_queues.pop(run_id, None)
            self._stdin_cfg.pop(run_id, None)
            self._stdin_state.pop(run_id, None)
            self._expires.pop(run_id, None)
            if not self._expires and self._expiry_timer is not None:
                self._expiry_timer.cancel()
                self._expiry_timer = None

    # -----------------
    # Redis fan-out (optional)
    # -----------------
    def _maybe_enable_redis_fanout(self) -> None:
        """Keep fan-out opt-in even when the application uses Redis elsewhere."""
        self._redis_enabled = is_truthy(os.getenv("SANDBOX_WS_REDIS_FANOUT"))
        self.start_redis_fanout()

    def start_redis_fanout(self) -> None:
        """Start a single listener per enabled hub, including after a lifespan restart."""
        with self._lock:
            if not self._redis_enabled or (self._redis_thread and self._redis_thread.is_alive()):
                return
            self._redis_stop.clear()
            self._redis_thread = threading.Thread(
                target=self._redis_listen_loop, name="sandbox-redis-fanout", daemon=True
            )
            try:
                self._redis_thread.start()
            except RuntimeError:
                self._redis_thread = None
                logger.warning("Sandbox Redis listener could not start")

    def stop_redis_fanout(self) -> None:
        """Interrupt retry waits and let the listener close its own Redis resources."""
        with self._lock:
            self._redis_stop.set()
            self._redis_ready.clear()
            thread = self._redis_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning("Sandbox Redis listener is still stopping")

    @staticmethod
    def _connect_redis():
        """Set finite socket deadlines so failed connections can be retried."""
        url = os.getenv("SANDBOX_REDIS_URL") or redis_url_env()
        if not url:
            host = os.getenv("REDIS_HOST", "127.0.0.1")
            port = int(os.getenv("REDIS_PORT", "6379"))
            db = int(os.getenv("REDIS_DB", "0"))
            url = f"redis://{host}:{port}/{db}"
        return create_sync_redis_client(
            preferred_url=url,
            context="sandbox_streams",
            fallback_to_fake=False,
            decode_responses=True,
            redis_kwargs={"socket_connect_timeout": 1.0, "socket_timeout": 1.0},
        )

    def _redis_listen_loop(self) -> None:
        """Retry connection and subscription failures with interruptible capped backoff."""
        delay = 0.25
        try:
            while not self._redis_stop.is_set():
                started = time.monotonic()
                try:
                    if self._redis_client is None:
                        self._redis_client = self._connect_redis()
                    if self._redis_stop.is_set():
                        break
                    self._listen_to_subscription()
                except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug("Sandbox Redis fan-out unavailable ({})", type(exc).__name__)
                if time.monotonic() - started >= 10.0:
                    delay = 0.25
                if self._redis_stop.wait(delay):
                    break
                delay = min(10.0, delay * 2)
        finally:
            self._redis_ready.clear()
            client, self._redis_client = self._redis_client, None
            if client is not None:
                self._close_redis_resource(client)

    @staticmethod
    def _close_redis_resource(resource: object) -> None:
        """A cleanup error must not prevent another subscription attempt."""
        try:
            close = getattr(resource, "close", None)
            if close is not None:
                close()
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Sandbox Redis close failed ({})", type(exc).__name__)

    def _listen_to_subscription(self) -> None:
        """Only advertise readiness after the server confirms SUBSCRIBE."""
        client = self._redis_client
        if client is None:
            raise ConnectionError("Sandbox Redis client unavailable")
        pubsub = client.pubsub(ignore_subscribe_messages=False)
        try:
            pubsub.subscribe(self._redis_channel)
            ack = pubsub.get_message(timeout=1.0)
            channel = (ack or {}).get("channel")
            if isinstance(channel, bytes):
                channel = channel.decode("utf-8")
            if not ack or ack.get("type") != "subscribe" or channel != self._redis_channel:
                raise ConnectionError("Missing Redis subscription acknowledgement")
            self._redis_ready.set()
            while not self._redis_stop.is_set():
                msg = pubsub.get_message(timeout=0.25)
                if msg and msg.get("type") == "unsubscribe":
                    raise ConnectionError("Redis subscription ended")
                if msg and msg.get("type") == "message" and not self._redis_stop.is_set():
                    self._receive_redis_frame(msg)
        finally:
            self._redis_ready.clear()
            self._close_redis_resource(pubsub)

    def _receive_redis_frame(self, msg: dict) -> None:
        """Ignore echoes and malformed messages without restarting the listener."""
        try:
            payload = json.loads(msg["data"])
            if payload.get("origin") == self._instance_id:
                return
            run_id = payload.get("run_id")
            frame = payload.get("frame")
            if isinstance(run_id, str) and isinstance(frame, dict):
                self._publish_local(run_id, frame)
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
            logger.debug("Discarding invalid Sandbox Redis frame")

    def get_redis_status(self) -> dict:
        """Report listener readiness independently of the publishing client."""
        return {
            "enabled": self._redis_enabled,
            "channel": self._redis_channel,
            "connected": self._redis_ready.is_set() and not self._redis_stop.is_set(),
        }

    def ping_redis(self) -> dict:
        """Return the affirmative PING result and timing, without transport details."""
        client = self._redis_client
        if client is None or self._redis_stop.is_set():
            return {"ok": False, "ms": None, "error": None}
        try:
            t0 = time.perf_counter()
            ok = client.ping() is True
            dt = (time.perf_counter() - t0) * 1000.0
            return {"ok": ok, "ms": float(dt), "error": None}
        except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
            return {"ok": False, "ms": None, "error": "ping_failed"}


_HUB = RunStreamHub()


def get_hub() -> RunStreamHub:
    return _HUB


async def redis_fanout_health(timings: dict) -> tuple[dict, bool]:
    """Enabled fan-out requires both a confirmed listener and a successful ping."""
    status: dict[str, object] = {"enabled": True, "connected": False}
    try:
        hub = get_hub()
        status = hub.get_redis_status()
        if not status.get("enabled"):
            return status, True
        if not status.get("connected"):
            return status, False
        pong = await asyncio.to_thread(hub.ping_redis)
        status = hub.get_redis_status()
        status["ping_ms"] = timings["redis_ping_ms"] = pong.get("ms")
        status["ping_ok"] = pong.get("ok") is True
        return status, bool(status.get("connected") and status["ping_ok"])
    except _SANDBOX_STREAMS_NONCRITICAL_EXCEPTIONS:
        return status, False
