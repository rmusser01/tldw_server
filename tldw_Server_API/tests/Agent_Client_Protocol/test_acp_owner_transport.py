"""Offline process routing and turn-capture regressions; no ACP runtime launch."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import socket
import stat
import struct
from contextlib import suppress
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_capture import OrderedTurnCapture
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import (
    OwnerCommand,
    OwnerServer,
    OwnerTransport,
)


def _command_fields(method: str = "prompt", **overrides: object) -> dict[str, object]:
    return {
        "owner_id": "owner-1",
        "session_id": "session-1",
        "generation": 2,
        "epoch": 5,
        "operation_id": "receipt-1",
        "method": method,
        "params": {},
        "delegation": "current",
        **overrides,
    }


def _command(method: str = "prompt", **overrides: object) -> OwnerCommand:
    return OwnerCommand.model_validate(_command_fields(method, **overrides))


def _owner_process(path: Path, control: Connection) -> None:
    async def run() -> None:
        dispatched: list[str] = []
        stopped = False
        cancelled = asyncio.Event()

        async def verify(command: OwnerCommand) -> bool:
            if command.delegation == "slow":
                await asyncio.Future()
            if command.delegation not in {"current", "stop-only"}:
                return False
            if command.delegation == "stop-only" and command.method not in {"close", "cancel"}:
                return False
            if (
                command.owner_id != "owner-1"
                or command.session_id != "session-1"
                or command.generation != 2
                or command.operation_id != "receipt-1"
            ):
                return False
            if command.epoch != 5:
                raise LinkedACPError("stale_owner_epoch")
            if stopped:
                raise LinkedACPError("runtime_unavailable")
            return True

        async def dispatch(command: OwnerCommand) -> dict[str, object]:
            nonlocal stopped
            dispatched.append(command.method)
            if command.method == "lookup":
                return {"pid": os.getpid(), "dispatched": list(dispatched)}
            if command.method == "cancel":
                cancelled.set()
            if command.method == "close":
                stopped = True
            if command.params.get("wait_for_cancel"):
                await cancelled.wait()
                raise asyncio.CancelledError
            if command.params.get("stall"):
                await asyncio.Future()
            if command.params.get("fail"):
                raise RuntimeError("private runtime details")
            if command.params.get("mutate_error"):
                error = LinkedACPError("runtime_unavailable")
                error.code = "private runtime details"
                raise error
            if command.params.get("large_result"):
                return {"oversized": "x" * (1024 * 1024)}
            return {"params": command.params, "pid": os.getpid()}

        server = OwnerServer(path, verify=verify, dispatch=dispatch, timeout=0.75)
        await server.start()
        try:
            control.send(os.getpid())
            await asyncio.to_thread(control.recv)
        finally:
            await server.close()

    with control:
        asyncio.run(run())


@pytest.fixture
def socket_path():
    if os.name != "posix":
        pytest.skip("Unix owner transport requires POSIX")
    # Use a short parent for AF_UNIX; TemporaryDirectory creates a private child.
    with TemporaryDirectory(dir=Path("/tmp").resolve(), prefix="acp-") as directory:  # nosec B108
        yield Path(directory) / "owner.sock"


@pytest.fixture
def owner(socket_path):
    ctx = multiprocessing.get_context("spawn")
    control, child = ctx.Pipe()
    with control, child:
        process = ctx.Process(target=_owner_process, args=(socket_path, child))
        process.start()
        child.close()
        try:
            assert control.poll(10), "owner process did not report readiness"
            assert control.recv() == process.pid
            yield process, control
        finally:
            if process.is_alive():
                with suppress(BrokenPipeError):
                    control.send("stop")
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
                pytest.fail("owner process did not exit on shutdown")


async def test_attach_routes_to_existing_owner_without_launch(owner, socket_path):
    process, _ = owner
    transport = OwnerTransport(socket_path)
    assert process.pid != os.getpid()
    assert stat.S_IMODE(socket_path.stat().st_mode) == 0o600
    assert await transport.request(_command("lookup")) == {
        "pid": process.pid,
        "dispatched": ["lookup"],
    }
    assert await transport.request(_command(params={"text": "ha"})) == {
        "pid": process.pid,
        "params": {"text": "ha"},
    }
    assert (await transport.request(_command("lookup")))["dispatched"] == [
        "lookup",
        "prompt",
        "lookup",
    ]


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"delegation": "forged"}, "inaccessible_owner"),
        ({"delegation": "expired"}, "inaccessible_owner"),
        ({"delegation": "stop-only"}, "inaccessible_owner"),
        ({"owner_id": "owner-2"}, "inaccessible_owner"),
        ({"session_id": "session-2"}, "inaccessible_owner"),
        ({"generation": 3}, "inaccessible_owner"),
        ({"operation_id": "receipt-2"}, "inaccessible_owner"),
        ({"epoch": 4}, "stale_owner_epoch"),
    ],
)
async def test_rejected_command_never_dispatches(owner, socket_path, overrides, code):
    transport = OwnerTransport(socket_path)
    with pytest.raises(LinkedACPError, match=f"^{code}$"):
        await transport.request(_command(**overrides))
    assert (await transport.request(_command("lookup")))["dispatched"] == ["lookup"]


async def _wait_for_prompt(transport: OwnerTransport) -> None:
    async with asyncio.timeout(2):
        while "prompt" not in (await transport.request(_command("lookup")))["dispatched"]:
            await asyncio.sleep(0.01)


async def test_cancelling_active_command_is_typed(owner, socket_path):
    transport = OwnerTransport(socket_path)
    prompt = asyncio.create_task(transport.request(_command(params={"wait_for_cancel": True})))
    try:
        await _wait_for_prompt(transport)
        await transport.request(_command("cancel", delegation="stop-only"))
        with pytest.raises(LinkedACPError, match="^owner_command_cancelled$"):
            await prompt
    finally:
        await asyncio.gather(prompt, return_exceptions=True)


async def test_stop_only_close_fences_later_commands(owner, socket_path):
    transport = OwnerTransport(socket_path)
    await transport.request(_command("close", delegation="stop-only"))
    with pytest.raises(LinkedACPError, match="^runtime_unavailable$"):
        await transport.request(_command())


async def test_deadline_covers_verification_and_dispatch(owner, socket_path):
    transport = OwnerTransport(socket_path)
    with pytest.raises(LinkedACPError, match="^owner_timeout$"):
        await transport.request(_command(delegation="slow"))
    assert (await transport.request(_command("lookup")))["dispatched"] == ["lookup"]
    with pytest.raises(LinkedACPError, match="^owner_timeout$"):
        await transport.request(_command(params={"stall": True}))


async def test_client_timeout_does_not_retry(owner, socket_path):
    with pytest.raises(LinkedACPError, match="^owner_timeout$"):
        await OwnerTransport(socket_path, timeout=0.1).request(_command(params={"stall": True}))
    transport = OwnerTransport(socket_path)
    assert (await transport.request(_command("lookup")))["dispatched"] == ["prompt", "lookup"]


async def test_client_task_cancellation_propagates(owner, socket_path):
    transport = OwnerTransport(socket_path)
    request = asyncio.create_task(transport.request(_command(params={"stall": True})))
    try:
        await _wait_for_prompt(transport)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    finally:
        await asyncio.gather(request, return_exceptions=True)


async def test_handler_failure_is_sanitized(owner, socket_path):
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await OwnerTransport(socket_path).request(_command(params={"fail": True}))


async def test_owner_close_does_not_leave_endpoint(owner, socket_path):
    process, control = owner
    control.send("stop")
    process.join(5)
    assert process.exitcode == 0
    assert not socket_path.exists()
    with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
        await OwnerTransport(socket_path).request(_command())


async def test_owner_loss_refuses_implicit_replacement(owner, socket_path):
    process, _ = owner
    process.terminate()
    process.join(5)
    assert process.exitcode is not None
    before = socket_path.lstat()
    with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
        await OwnerTransport(socket_path).request(_command())
    server = _unused_server(socket_path)
    try:
        with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
            await server.start()
    finally:
        await server.close()
    assert socket_path.lstat().st_ino == before.st_ino


def _unused_server(path: Path) -> OwnerServer:
    async def unused(command: OwnerCommand):
        pytest.fail(f"unsafe endpoint accepted {command.method}")

    return OwnerServer(path, verify=unused, dispatch=unused)


@pytest.mark.parametrize("kind", ["socket-link", "directory-link", "public-directory", "file"])
async def test_unsafe_endpoint_rejected_by_both_sides(socket_path, kind):
    if kind == "socket-link":
        socket_path.symlink_to(socket_path.with_name("missing.sock"))
    elif kind == "directory-link":
        target = socket_path.parent / "private"
        target.mkdir(mode=0o700)
        link = socket_path.parent / "alias"
        link.symlink_to(target, target_is_directory=True)
        socket_path = link / socket_path.name
    elif kind == "public-directory":
        socket_path.parent.chmod(0o755)
    else:
        socket_path.touch()
    server = _unused_server(socket_path)
    try:
        with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
            await server.start()
    finally:
        await server.close()
    with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
        await OwnerTransport(socket_path).request(_command())


async def test_live_socket_permissions_checked_before_connect(owner, socket_path):
    socket_path.chmod(0o666)
    with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
        await OwnerTransport(socket_path).request(_command())


@pytest.mark.parametrize(
    "overrides",
    [
        {"owner_id": 1},
        {"session_id": ""},
        {"generation": "2"},
        {"generation": 0},
        {"epoch": True},
        {"operation_id": ""},
        {"method": "initialize"},
        {"params": []},
        {"delegation": {}},
        {"extra": True},
    ],
)
def test_owner_command_is_strict(overrides):
    with pytest.raises(ValidationError):
        OwnerCommand.model_validate({**_command_fields(), **overrides})


def test_owner_command_requires_all_fields():
    fields = _command_fields()
    for field in fields:
        with pytest.raises(ValidationError):
            OwnerCommand.model_validate({key: value for key, value in fields.items() if key != field})


async def _raw_request(path: Path, wire: bytes) -> dict:
    async with asyncio.timeout(3):
        reader, writer = await asyncio.open_unix_connection(path)
        try:
            writer.write(wire)
            await writer.drain()
            return await _read_reply(reader)
        finally:
            writer.close()
            await writer.wait_closed()


async def _read_reply(reader: asyncio.StreamReader) -> dict:
    size = struct.unpack("!I", await reader.readexactly(4))[0]
    return json.loads(await reader.readexactly(size))


@pytest.mark.parametrize(
    ("trailing", "code"),
    [
        ("none", "inaccessible_owner"),
        ("partial", "invalid_owner_command"),
        ("frame", "invalid_owner_command"),
    ],
)
async def test_dispatch_skips_eof_received_during_verification(socket_path, monkeypatch, trailing, code):
    eof_seen = asyncio.Event()
    verifying = asyncio.Event()
    release_verifier = asyncio.Event()
    dispatched = False

    async def verify(command: OwnerCommand) -> bool:
        verifying.set()
        await release_verifier.wait()
        return True

    async def dispatch(command: OwnerCommand) -> dict[str, object]:
        nonlocal dispatched
        dispatched = True
        return {}

    server = OwnerServer(socket_path, verify=verify, dispatch=dispatch, timeout=2)
    accept = server._accept

    def observe_reader(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        feed_eof = reader.feed_eof

        def observe_eof() -> None:
            feed_eof()
            eof_seen.set()

        monkeypatch.setattr(reader, "feed_eof", observe_eof)
        accept(reader, writer)

    monkeypatch.setattr(server, "_accept", observe_reader)
    payload = _command().model_dump_json().encode()
    frame = struct.pack("!I", len(payload)) + payload
    await server.start()
    try:
        async with asyncio.timeout(3):
            reader, writer = await asyncio.open_unix_connection(socket_path)
            try:
                writer.write(frame)
                await verifying.wait()
                if trailing == "partial":
                    writer.write(b"\x00")
                elif trailing == "frame":
                    writer.write(frame)
                writer.write_eof()
                await eof_seen.wait()
                release_verifier.set()
                assert await _read_reply(reader) == {"error": code}
                assert not dispatched
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        await server.close()


async def test_pipelined_request_rejected_without_dispatch(owner, socket_path):
    payload = _command().model_dump_json().encode()
    frame = struct.pack("!I", len(payload)) + payload
    assert await _raw_request(socket_path, frame + frame) == {"error": "invalid_owner_command"}
    assert (await OwnerTransport(socket_path).request(_command("lookup")))["dispatched"] == ["lookup"]


async def test_startup_cancellation_unregisters_listener(socket_path, monkeypatch):
    loop = asyncio.get_running_loop()
    start_serving = loop._start_serving
    fd = None

    def cancel_after_registration(protocol_factory, sock, *args, **kwargs):
        nonlocal fd
        start_serving(protocol_factory, sock, *args, **kwargs)
        fd = sock.fileno()
        assert fd in loop._selector.get_map()
        asyncio.current_task().cancel()

    monkeypatch.setattr(loop, "_start_serving", cancel_after_registration)
    server = _unused_server(socket_path)
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(server.start())
        assert fd is not None
        assert not socket_path.exists()
        assert fd not in loop._selector.get_map()
    finally:
        await server.close()
        if fd is not None:
            loop.remove_reader(fd)


async def test_buffered_reply_survives_past_old_cleanup_timeout(socket_path, monkeypatch):
    loop = asyncio.get_running_loop()
    buffered_at_close = loop.create_future()
    result = {"text": "x" * (48 * 1024)}

    async def verify(command: OwnerCommand) -> bool:
        return True

    async def dispatch(command: OwnerCommand) -> dict[str, object]:
        return result

    server = OwnerServer(socket_path, verify=verify, dispatch=dispatch, timeout=2)
    accept = server._accept

    def constrain_send_buffer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        close = writer.close

        def observe_close() -> None:
            buffered_at_close.set_result(
                (writer.transport.get_write_buffer_size(), writer.transport.get_write_buffer_limits()[1])
            )
            close()

        monkeypatch.setattr(writer, "close", observe_close)
        accept(reader, writer)

    monkeypatch.setattr(server, "_accept", constrain_send_buffer)
    payload = _command().model_dump_json().encode()
    await server.start()
    try:
        async with asyncio.timeout(3):
            reader, writer = await asyncio.open_unix_connection(socket_path)
            try:
                writer.transport.pause_reading()
                writer.write(struct.pack("!I", len(payload)) + payload)
                buffered, high_water = await buffered_at_close
                assert 0 < buffered < high_water
                # Keep the reply stalled past the old 100ms grace, but within the exchange.
                await asyncio.sleep(0.2)
                writer.transport.resume_reading()
                assert await _read_reply(reader) == {"result": result}
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        await server.close()


async def test_oversized_header_rejected_without_waiting_for_payload(owner, socket_path):
    response = await _raw_request(socket_path, struct.pack("!I", 1024 * 1024))
    assert response == {"error": "owner_frame_too_large"}


async def test_unrecognized_handler_error_never_reaches_wire(owner, socket_path):
    payload = json.dumps(_command_fields(params={"mutate_error": True})).encode()
    response = await _raw_request(socket_path, struct.pack("!I", len(payload)) + payload)
    assert response == {"error": "owner_command_failed"}


async def test_partial_frame_cannot_hold_connection_open(owner, socket_path):
    assert await _raw_request(socket_path, struct.pack("!I", 32) + b"{") == {
        "error": "owner_timeout",
    }


async def test_oversized_request_and_result_fail_as_typed_errors(owner, socket_path):
    transport = OwnerTransport(socket_path)
    with pytest.raises(LinkedACPError, match="^owner_frame_too_large$"):
        await transport.request(_command(params={"text": "x" * (1024 * 1024)}))
    assert (await transport.request(_command("lookup")))["dispatched"] == ["lookup"]
    with pytest.raises(LinkedACPError, match="^owner_frame_too_large$"):
        await transport.request(_command(params={"large_result": True}))


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        (json.dumps(_command_fields("initialize")).encode(), "unsupported_owner_command"),
        (json.dumps(_command_fields(extra=True)).encode(), "invalid_owner_command"),
        (json.dumps(_command_fields(params={"value": float("inf")})).encode(), "invalid_owner_command"),
        (
            b'{"owner_id":"wrong",' + json.dumps(_command_fields()).encode()[1:],
            "invalid_owner_command",
        ),
    ],
)
async def test_wire_rejects_invalid_or_unsupported_commands(owner, socket_path, payload, code):
    response = await _raw_request(socket_path, struct.pack("!I", len(payload)) + payload)
    assert response == {"error": code}
    assert (await OwnerTransport(socket_path).request(_command("lookup")))["dispatched"] == ["lookup"]


def test_capture_deduplicates_identity_not_repeated_text():
    capture = OrderedTurnCapture(max_bytes=4, epoch=5, start_sequence=8)
    assert capture.accept((5, 8), "ha")
    assert capture.accept((5, 9), "ha")
    assert not capture.accept((5, 8), "ha")
    assert capture.finish(barrier_sequence=9) == "haha"


@pytest.mark.parametrize(
    ("identity", "text"),
    [
        ((5, 1), "conflict"),
        ((5, 3), "gap"),
        ((6, 2), "wrong epoch"),
        ((5, 2), "éé"),
        ((5, 2), "\ud800"),
    ],
)
def test_invalid_event_poisons_capture(identity, text):
    capture = OrderedTurnCapture(max_bytes=4, epoch=5)
    capture.accept((5, 1), "a")
    with pytest.raises(LinkedACPError, match="^capture_integrity_error$"):
        capture.accept(identity, text)
    with pytest.raises(LinkedACPError, match="^capture_integrity_error$"):
        capture.finish(barrier_sequence=1)


@pytest.mark.parametrize("barrier", [0, 2])
def test_capture_requires_exact_barrier(barrier):
    capture = OrderedTurnCapture(max_bytes=4)
    capture.accept((1, 1), "a")
    with pytest.raises(LinkedACPError, match="^capture_integrity_error$"):
        capture.finish(barrier_sequence=barrier)


def test_empty_capture_and_late_event():
    capture = OrderedTurnCapture(max_bytes=4, epoch=1, start_sequence=8)
    assert capture.finish(barrier_sequence=7) == ""
    with pytest.raises(LinkedACPError, match="^capture_integrity_error$"):
        capture.accept((1, 8), "late")


def test_capture_bounds_even_empty_events():
    capture = OrderedTurnCapture(max_bytes=4)
    for sequence in range(1, 4097):
        assert capture.accept((1, sequence), "")
    assert not capture.accept((1, 1), "")
    with pytest.raises(LinkedACPError, match="^capture_integrity_error$"):
        capture.accept((1, 4097), "")
