"""Shared lifetimes and ordered callback dispatch for newline-delimited ACP clients."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from loguru import logger

# A peer cannot make the reader retain unlimited callback frames or tasks.
MAX_PENDING_CALLBACKS = 64


class ACPResponseError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.error = error or {}


class ACPTransportError(ACPResponseError):
    """The connection cannot deliver a request or its reply."""


@dataclass
class ACPMessage:
    jsonrpc: str
    id: Any | None = None
    method: str | None = None
    params: Any | None = None
    result: Any | None = None
    error: dict[str, Any] | None = None


RequestHandler = Callable[[ACPMessage], Awaitable[ACPMessage]]
NotificationHandler = Callable[[ACPMessage], Awaitable[None]]


class ACPProtocolClient:
    """Own requests and callbacks for one reader and one serialized writer."""

    rpc_timeout_sec: float | None
    _request_handler: RequestHandler | None
    _notification_handler: NotificationHandler | None

    def _init_protocol(self) -> None:
        self._closed = False
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[ACPMessage]] = {}
        self._response_observers: dict[str, Callable[[], None]] = {}
        self._session_starts: dict[str, asyncio.Future[None]] = {}
        self._writes: set[asyncio.Task[None]] = set()
        self._callback_tasks: set[asyncio.Task[None]] = set()
        self._tails: dict[tuple[str, str], asyncio.Future[None]] = {}
        self._permission_sessions: set[str] | None = None
        self._active_requests: int = 0

    def set_request_handler(self, handler: RequestHandler) -> None:
        self._request_handler = handler

    def set_notification_handler(self, handler: NotificationHandler) -> None:
        self._notification_handler = handler

    @property
    def is_running(self) -> bool:
        return not self._closed

    async def _send(self, payload: dict[str, Any]) -> None:
        raise NotImplementedError

    def _start_write(self, payload: dict[str, Any]) -> asyncio.Task[None]:
        """Track every serialized send so shutdown joins it before reuse."""
        write = asyncio.create_task(self._send(payload))
        self._writes.add(write)
        write.add_done_callback(self._writes.discard)
        return write

    async def call(
        self, method: str, params: Any | None = None, *, timeout_sec: float | None = None,
        on_response_received: Callable[[], None] | None = None,
    ) -> ACPMessage:
        """Wait for a reply or reader shutdown, even while the write is blocked."""
        if not self.is_running:
            raise ACPTransportError("ACP connection closed")
        timeout = self.rpc_timeout_sec if timeout_sec is None else float(timeout_sec)
        request_id = self._next_id
        self._next_id += 1
        key = str(request_id)
        loop = asyncio.get_running_loop()
        reply: asyncio.Future[ACPMessage] = loop.create_future()
        self._pending[key] = reply
        if method == "session/new":
            self._session_starts[key] = loop.create_future()
        if on_response_received is not None:
            self._response_observers[key] = on_response_received
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        write = self._start_write(payload)
        try:
            async with asyncio.timeout(timeout if timeout is not None and timeout > 0 else None):
                await asyncio.wait((write, reply), return_when=asyncio.FIRST_COMPLETED)
                if not reply.done():
                    await write
                response = await reply
        except TimeoutError as exc:
            raise ACPTransportError(f"ACP call timed out waiting for {method}", code=-32000) from exc
        except OSError as exc:
            await self._end_connection("ACP connection closed after write failure")
            raise ACPTransportError("ACP connection closed after write failure") from exc
        finally:
            self._pending.pop(key, None)
            self._response_observers.pop(key, None)
            if reply.done() and not reply.cancelled():
                # Close and a broken write can both become ready in the same turn.
                reply.exception()
            else:
                reply.cancel()
            if not write.done():
                write.cancel()
            try:
                await asyncio.gather(write, return_exceptions=True)
            finally:
                ready = self._session_starts.pop(key, None)
                if ready is not None:
                    # The caller installs its session synchronously on return.
                    ready.set_result(None)
        if response.error:
            raise ACPResponseError(response.error.get("message", "ACP error"),
                                   code=response.error.get("code"), error=response.error)
        return response

    async def notify(self, method: str, params: Any | None = None) -> None:
        if not self.is_running:
            raise ACPTransportError("ACP connection closed")
        try:
            timeout = self.rpc_timeout_sec
            async with asyncio.timeout(timeout if timeout is not None and timeout > 0 else None):
                await self._start_write({"jsonrpc": "2.0", "method": method, "params": params})
        except asyncio.CancelledError:
            # A caller cancellation remains cancellation. A send cancelled by
            # shutdown belongs to the closed generation, even after restart.
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            raise ACPTransportError("ACP connection closed") from None
        except TimeoutError as exc:
            raise ACPTransportError(f"ACP send timed out for {method}", code=-32000) from exc
        except OSError as exc:
            await self._end_connection("ACP connection closed after write failure")
            raise ACPTransportError("ACP connection closed after write failure") from exc

    def _receive(self, payload: dict[str, Any]) -> None:
        """Correlate replies inline; run ordered callbacks up to their first wait."""
        msg = ACPMessage(jsonrpc=payload.get("jsonrpc", "2.0"), id=payload.get("id"),
                         method=payload.get("method"), params=payload.get("params"),
                         result=payload.get("result"), error=payload.get("error"))
        if self._closed:
            return
        if not msg.method:
            key = str(msg.id)
            reply = self._pending.get(key)
            if reply is not None and not reply.done():
                observer = self._response_observers.pop(key, None)
                if observer is not None:
                    observer()
                ready = self._session_starts.get(key)
                if ready is not None and not msg.error and isinstance(msg.result, dict):
                    session_id = msg.result.get("sessionId")
                    if isinstance(session_id, str) and session_id:
                        # Same-read updates must not overtake runner registration.
                        # Order only this session's callbacks, never the reader.
                        self._set_tail(("messages", session_id), ready)
                reply.set_result(msg)
            return

        params = msg.params if isinstance(msg.params, dict) else {}
        session = params.get("sessionId")
        session = session if isinstance(session, str) else ""
        if msg.id is None:
            self._dispatch(("messages", session), partial(self._handle_notification, msg))
            return

        max_requests = getattr(self, "max_concurrent_requests", None)
        if max_requests is not None and self._active_requests >= max(1, int(max_requests)):
            self._dispatch(("rejections", session), partial(self._send_error, msg.id, -32001, "runner overloaded"))
            return

        if msg.method == "session/request_permission":
            prior = self._tails.get(("permission", session))
            if self._permission_sessions is not None and session not in self._permission_sessions:
                reason = "unknown permission session"
            elif prior is not None and not prior.done():
                reason = "permission request already active"
            else:
                self._dispatch(("permission", session), partial(self._handle_request, msg))
                return
            self._dispatch(("rejections", session), partial(self._send_error, msg.id, -32600, reason))
        elif msg.method == "session/ask_user":
            if self._permission_sessions is not None and session not in self._permission_sessions:
                self._dispatch(("rejections", session), partial(self._send_error, msg.id, -32600, "unknown permission session"))
                return
            self._dispatch(("ask_user", session), partial(self._handle_request, msg))
        else:
            self._dispatch(("messages", session), partial(self._handle_request, msg))

    def _dispatch(self, key: tuple[str, str], callback: Callable[[], Awaitable[None]]) -> None:
        """Start callbacks in wire order and serialize dependent continuations."""
        if len(self._callback_tasks) >= MAX_PENDING_CALLBACKS:
            raise ACPResponseError("ACP callback backlog exceeded limit")
        previous = self._tails.get(key)

        async def deliver() -> None:
            if previous is not None and not previous.done():
                await asyncio.wait((previous,))
            try:
                await callback()
            except OSError:
                await self._end_connection("ACP connection closed after callback I/O failure")
            except Exception as exc:  # noqa: BLE001 - isolate application callbacks from other sessions
                logger.warning("ACP callback failed: {}", type(exc).__name__)

        # Native transcript capture observes bytes preceding the reply in the
        # same read. Start in wire order but never await an application callback
        # on the sole reader. Eager execution is available on Python 3.12+.
        task = asyncio.eager_task_factory(asyncio.get_running_loop(), deliver())
        if task.done():
            task.result()
            return
        self._callback_tasks.add(task)
        task.add_done_callback(self._callback_tasks.discard)
        self._set_tail(key, task)

    def _set_tail(self, key: tuple[str, str], tail: asyncio.Future[None]) -> None:
        """Serialize continuations without consuming callback slots for replies."""
        self._tails[key] = tail

        def finished(done: asyncio.Future[None]) -> None:
            if self._tails.get(key) is done:
                del self._tails[key]

        tail.add_done_callback(finished)

    async def _end_connection(self, reason: str) -> None:
        """Reject new work, settle waiters, and join owned callback tasks."""
        self._closed = True
        for reply in self._pending.values():
            if not reply.done():
                reply.set_exception(ACPTransportError(reason))
        self._pending.clear()
        self._response_observers.clear()
        if self._permission_sessions is not None:
            self._permission_sessions.clear()
        tasks = (self._callback_tasks | self._writes) - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _handle_request(self, msg: ACPMessage) -> None:
        if self._request_handler is None:
            await self._send_error(msg.id, -32601, "method not found")
            return
        self._active_requests += 1
        try:
            response = await self._request_handler(msg)
        except Exception as exc:  # noqa: BLE001 - translate application handler failures to JSON-RPC
            await self._send_error(msg.id, -32603, str(exc))
            return
        finally:
            self._active_requests = max(0, self._active_requests - 1)
        if response is None:
            await self._send_error(msg.id, -32603, "empty response")
            return
        payload = {
            "jsonrpc": "2.0",
            "id": msg.id,
            "result": response.result,
        }
        if response.error:
            payload["error"] = response.error
            payload.pop("result", None)
        await self._send(payload)

    async def _handle_notification(self, msg: ACPMessage) -> None:
        if self._notification_handler is None:
            return
        await self._notification_handler(msg)

    async def _send_error(self, request_id: Any, code: int, message: str) -> None:
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }
        await self._send(payload)
