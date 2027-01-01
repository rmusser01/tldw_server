"""Bounded, same-host command routing to one ACP runtime owner.

The filesystem checks assume the service UID controls its private directory.
Socket access does not replace the per-command verifier.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import stat
import struct
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Literal, SupportsIndex

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from .linked_models import LinkedACPError

OWNER_MAX_FRAME_BYTES = 64 * 1024
_MAX_CONNECTIONS = 16
_HEADER = struct.Struct("!I")
_DEFAULT_TIMEOUT = 5.0

OwnerMethod = Literal["create", "lookup", "prompt", "cancel", "close", "permission", "updates"]
_Identifier = Annotated[str, Field(min_length=1, max_length=256)]
_Counter = Annotated[int, Field(ge=1, le=(1 << 63) - 1)]


class OwnerCommand(BaseModel):
    """Exact command envelope; delegation is opaque to the transport."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)

    owner_id: _Identifier
    session_id: _Identifier
    generation: _Counter
    epoch: _Counter
    operation_id: _Identifier
    method: OwnerMethod
    params: dict[str, JsonValue] = Field(repr=False)
    delegation: str = Field(min_length=1, max_length=8192, repr=False)


OwnerVerifier = Callable[[OwnerCommand], Awaitable[bool]]
OwnerDispatcher = Callable[[OwnerCommand], Awaitable[dict[str, object]]]


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("owner timeout must be positive and finite")
    return timeout


def _check_directory(path: Path) -> None:
    if os.name != "posix" or not path.is_absolute() or ".." in path.parts or not path.name:
        raise LinkedACPError("inaccessible_owner")
    uid = os.geteuid()
    for directory in reversed(path.parents):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise LinkedACPError("inaccessible_owner")
        mode = stat.S_IMODE(info.st_mode)
        if directory == path.parent:
            if info.st_uid != uid or mode != 0o700:
                raise LinkedACPError("inaccessible_owner")
        elif info.st_uid not in {0, uid} or (mode & 0o022 and not mode & stat.S_ISVTX):
            raise LinkedACPError("inaccessible_owner")


def _check_socket(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600:
        raise LinkedACPError("inaccessible_owner")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


async def _read_frame(reader: asyncio.StreamReader) -> object:
    (size,) = _HEADER.unpack(await reader.readexactly(_HEADER.size))
    if size > OWNER_MAX_FRAME_BYTES:
        raise LinkedACPError("owner_frame_too_large")
    payload = await reader.readexactly(size)
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (ValueError, RecursionError):
        raise LinkedACPError("invalid_owner_command") from None


def _frame(message: dict[str, object], *, invalid_code: str) -> bytes:
    try:
        payload = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise LinkedACPError(invalid_code) from None
    if len(payload) > OWNER_MAX_FRAME_BYTES:
        raise LinkedACPError("owner_frame_too_large")
    return _HEADER.pack(len(payload)) + payload


def _error_frame(code: str) -> bytes:
    try:
        code = LinkedACPError(code).code
    except ValueError:
        code = "owner_command_failed"
    return _frame({"error": code}, invalid_code="owner_command_failed")


def _parse_command(payload: object) -> OwnerCommand:
    try:
        return OwnerCommand.model_validate(payload)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        if len(errors) == 1 and errors[0]["loc"] == ("method",) and errors[0]["type"] == "literal_error":
            raise LinkedACPError("unsupported_owner_command") from None
        raise LinkedACPError("invalid_owner_command") from None


class _RequestReader(asyncio.StreamReader):
    """Track ingress separately from at_eof(), which hides EOF until drained."""

    def __init__(self) -> None:
        super().__init__(limit=OWNER_MAX_FRAME_BYTES)
        self._unread_bytes = 0
        self._received_eof = False

    def feed_data(self, data: Iterable[SupportsIndex]) -> None:
        chunk = bytes(data)
        super().feed_data(chunk)
        self._unread_bytes += len(chunk)

    def feed_eof(self) -> None:
        super().feed_eof()
        self._received_eof = True

    async def readexactly(self, n: int) -> bytes:
        data = await super().readexactly(n)
        self._unread_bytes -= len(data)
        return data

    def check_peer_input(self) -> None:
        if self._unread_bytes:
            raise LinkedACPError("invalid_owner_command")
        if self._received_eof:
            raise LinkedACPError("inaccessible_owner")


class OwnerServer:
    """Serve a private Unix socket; verifier and dispatcher must cooperate with cancellation.

    The verifier must check current authority, scope and fencing on every
    command, including stop-only receipt authority. Only True admits dispatch.
    This server does not start or stop an ACP runtime itself.
    """

    def __init__(
        self,
        socket_path: Path,
        *,
        verify: OwnerVerifier,
        dispatch: OwnerDispatcher,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> None:
        if not callable(verify) or not callable(dispatch):
            raise TypeError("owner verifier and dispatcher are required")
        self._path = Path(socket_path)
        self._verify = verify
        self._dispatch = dispatch
        self._timeout = _validate_timeout(timeout)
        self._server: asyncio.Server | None = None
        self._bound: os.stat_result | None = None
        self._active: dict[asyncio.Task[None], asyncio.StreamWriter] = {}

    async def start(self) -> None:
        """Bind once in a provisioned private directory; never replace an endpoint."""
        if self._bound is not None:
            raise LinkedACPError("inaccessible_owner")
        try:
            _check_directory(self._path)
            # bind() can follow a dangling symlink on macOS.
            with suppress(FileNotFoundError):
                self._path.lstat()
                raise LinkedACPError("inaccessible_owner")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                # Passing a bound socket avoids asyncio's stale-socket unlink.
                sock.bind(os.fspath(self._path))
                self._bound = self._path.lstat()
                self._path.chmod(0o600, follow_symlinks=False)
                self._server = await asyncio.get_running_loop().create_unix_server(
                    self._new_protocol,
                    sock=sock,
                    backlog=_MAX_CONNECTIONS,
                    start_serving=False,
                )
                # Own the Server before listener registration can yield to cancellation.
                await self._server.start_serving()
            except BaseException:
                if self._server is None:
                    sock.close()
                    self._remove_socket()
                else:
                    await self.close()
                raise
        except (OSError, ValueError):
            raise LinkedACPError("inaccessible_owner") from None

    def _remove_socket(self) -> None:
        bound, self._bound = self._bound, None
        if bound is not None:
            with suppress(FileNotFoundError):
                current = self._path.lstat()
                if stat.S_ISSOCK(current.st_mode) and os.path.samestat(bound, current):
                    self._path.unlink()

    async def close(self) -> None:
        """Stop accepting, cancel exchanges and remove only this server's socket."""
        server, self._server = self._server, None
        if server is None:
            return
        server.close()
        try:
            active = tuple(self._active)
            for task in active:
                self._active[task].transport.abort()
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            await server.wait_closed()
        finally:
            self._remove_socket()

    def _new_protocol(self) -> asyncio.StreamReaderProtocol:
        return asyncio.StreamReaderProtocol(_RequestReader(), self._accept)

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if not isinstance(reader, _RequestReader) or self._server is None or len(self._active) >= _MAX_CONNECTIONS:
            writer.transport.abort()
            return
        task = asyncio.create_task(self._exchange(reader, writer))
        self._active[task] = writer
        task.add_done_callback(self._active.pop)

    async def _exchange(self, reader: _RequestReader, writer: asyncio.StreamWriter) -> None:
        reply_started = False
        flushed = False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout
        try:
            async with asyncio.timeout_at(deadline):
                try:
                    command = _parse_command(await _read_frame(reader))
                    reply = await self._run_command(command, deadline, reader, writer)
                except LinkedACPError as exc:
                    reply = _error_frame(exc.code)
                reply_started = True
                writer.write(reply)
                await writer.drain()
                # drain() can return while a below-high-water reply is still buffered.
                writer.close()
                await writer.wait_closed()
                flushed = True
        except TimeoutError:
            if not reply_started:
                # At expiry only an immediately writable error can still go out.
                with suppress(OSError):
                    writer.write(_error_frame("owner_timeout"))
        except (OSError, asyncio.IncompleteReadError):
            return
        finally:
            if not flushed:
                writer.transport.abort()

    async def _run_command(
        self,
        command: OwnerCommand,
        deadline: float,
        reader: _RequestReader,
        writer: asyncio.StreamWriter,
    ) -> bytes:
        loop = asyncio.get_running_loop()
        try:
            reader.check_peer_input()
            verified = await self._verify(command)
            if loop.time() >= deadline:
                raise TimeoutError
            reader.check_peer_input()
            if self._server is None or writer.is_closing() or verified is not True:
                raise LinkedACPError("inaccessible_owner")
            result = await self._dispatch(command)
            if loop.time() >= deadline:
                raise TimeoutError
            if not isinstance(result, dict):
                raise LinkedACPError("owner_command_failed")
            return _frame({"result": result}, invalid_code="owner_command_failed")
        except (LinkedACPError, TimeoutError):
            raise
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            raise LinkedACPError("owner_command_cancelled") from None
        except Exception:  # noqa: BLE001 - Never expose verifier or adapter exceptions on the wire.
            raise LinkedACPError("owner_command_failed") from None


class OwnerTransport:
    """Send one request per connection without launching or retrying anything."""

    def __init__(self, socket_path: Path, *, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self._path = Path(socket_path)
        self._timeout = _validate_timeout(timeout)

    async def request(self, command: OwnerCommand) -> dict[str, object]:
        """Return a JSON object or raise a stable error without dispatch inference."""
        if not isinstance(command, OwnerCommand):
            raise LinkedACPError("invalid_owner_command")
        writer = None
        try:
            async with asyncio.timeout(self._timeout):
                _check_directory(self._path)
                _check_socket(self._path)
                frame = _frame(command.model_dump(), invalid_code="invalid_owner_command")
                reader, writer = await asyncio.open_unix_connection(self._path, limit=OWNER_MAX_FRAME_BYTES)
                writer.write(frame)
                await writer.drain()
                reply = await _read_frame(reader)
                if isinstance(reply, dict):
                    if reply.keys() == {"result"} and isinstance(reply["result"], dict):
                        return reply["result"]
                    if reply.keys() == {"error"} and isinstance(reply["error"], str):
                        raise LinkedACPError(reply["error"])
                raise LinkedACPError("owner_command_failed")
        except TimeoutError:
            raise LinkedACPError("owner_timeout") from None
        except (OSError, asyncio.IncompleteReadError):
            raise LinkedACPError("inaccessible_owner") from None
        except ValueError:
            raise LinkedACPError("owner_command_failed") from None
        finally:
            if writer is not None:
                writer.transport.abort()
