from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Callable
from typing import Any

from loguru import logger

from .hardening import ACP_DEFAULT_RPC_TIMEOUT_SECONDS
from .rpc_client import (
    ACPMessage as ACPMessage,
)
from .rpc_client import (
    ACPProtocolClient,
    ACPResponseError,
    NotificationHandler,
    RequestHandler,
)


class ACPStdioClient(ACPProtocolClient):
    def __init__(
        self,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        rpc_timeout_sec: float | None = None,
        max_buffer_bytes: int = ACPProtocolClient.max_buffer_bytes,
    ) -> None:
        self.max_buffer_bytes = max_buffer_bytes
        self.command = command
        self.args = args
        self.env = env or {}
        self.cwd = cwd
        self.rpc_timeout_sec = ACP_DEFAULT_RPC_TIMEOUT_SECONDS if rpc_timeout_sec is None else float(rpc_timeout_sec)
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._init_protocol()
        self._permission_sessions: set[str] = set()
        self._request_handler: RequestHandler | None = None
        self._notification_handler: NotificationHandler | None = None
        self._stderr_handler: Callable[[str], None] | None = None

    def _register_permission_session(self, session_id: str) -> None:
        """Register only a successfully created, owner-bound runner session."""
        self._permission_sessions.add(session_id)

    async def _unregister_permission_session(self, session_id: str) -> None:
        """Retire the session before joining its permission handler."""
        self._permission_sessions.discard(session_id)
        tasks = [
            task
            for key in (("permission", session_id), ("ask_user", session_id))
            if (task := self._tails.pop(key, None)) is not None
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def set_notification_handler(self, handler: NotificationHandler | None) -> None:
        self._notification_handler = handler

    def set_stderr_handler(self, handler: Callable[[str], None] | None) -> None:
        """Observe decoded stderr lines within the stream limit, which may contain private text."""
        self._stderr_handler = handler

    @property
    def is_running(self) -> bool:
        return not self._closed and self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if not self.command:
                raise ValueError("ACP runner command is required")
            if self.is_running:
                return
            if self._proc is not None:
                await self._close_process()

            self._proc = await asyncio.create_subprocess_exec(
                self.command,
                *self.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.cwd,
                env={**os.environ, **self.env},
            )

            self._closed = False
            self._reader_task = asyncio.create_task(self._read_loop())
            self._stderr_task = asyncio.create_task(self._stderr_loop())

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._close_process()

    async def _close_process(self) -> None:
        """Retire this process and both readers before starting a replacement."""
        if self._proc is None:
            return
        await self._end_connection("ACP connection closed")
        if self._proc.returncode is None:
            try:
                self._proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._proc.kill()
                await self._proc.wait()
        tasks = [task for task in (self._reader_task, self._stderr_task) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._proc = None

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise ACPResponseError("ACP stdin not available")
        data = json.dumps(payload, separators=(",", ":"))
        if "\n" in data:
            raise ACPResponseError("ACP message contains newline")

        async with self._write_lock:
            self._proc.stdin.write((data + "\n").encode("utf-8"))
            await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            await self._end_connection("ACP stdout not available")
            return
        reader = proc.stdout
        try:
            while chunk := await reader.read(64 * 1024):
                await self._receive_bytes(chunk)
            await self._receive_bytes(b"", eof=True)
        except ACPResponseError as exc:
            await self._end_connection(f"ACP connection closed ({exc})")
            # A paused stdout pipe can otherwise keep process.wait() pending on close.
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
            try:
                async with asyncio.timeout(5):
                    while await reader.read(64 * 1024):
                        pass
            except TimeoutError:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
            except OSError:
                pass
        finally:
            if not self._closed:
                await self._end_connection("ACP connection closed")

    async def _stderr_loop(self) -> None:
        """Drain stderr while keeping runner content out of application logs."""
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        discarded = 0
        while True:
            try:
                line = await proc.stderr.readuntil(b"\n")
            except asyncio.LimitOverrunError as exc:
                # Discard through the next newline without buffering an unbounded line
                # or presenting its tail to the observer as a complete diagnostic.
                await proc.stderr.readexactly(exc.consumed)
                discarded += exc.consumed
                continue
            except asyncio.IncompleteReadError as exc:
                line = exc.partial
            if discarded:
                logger.debug("ACP runner stderr discarded oversized line bytes={}", discarded + len(line))
                discarded = 0
                continue
            if not line:
                break
            logger.debug("ACP runner stderr drained bytes={}", len(line))
            handler = self._stderr_handler
            if handler is not None:
                try:
                    handler(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                except Exception:  # noqa: BLE001 - stderr observer failures must not disrupt stderr draining
                    logger.warning("ACP stderr handler failed")
