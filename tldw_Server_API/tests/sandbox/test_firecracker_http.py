"""Exercise Firecracker control messages without starting a VM or a server."""

from __future__ import annotations

import io
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Sandbox.runners import firecracker_runner as runner


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Keep socket creation local to this runner and expose the wire data."""
    client = Mock(spec=socket.socket)
    factory = SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *_: client)
    monkeypatch.setattr(runner, "socket", factory)
    return client


@pytest.mark.parametrize(
    ("path", "payload", "reply"),
    [
        ("/machine-config", {"vcpu_count": 2}, b"HTTP/1.1 204 No Content\r\n\r\n"),
        ("/boot-source", {"kernel_image_path": "/café"}, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"),
        ("/drives/rootfs", {"is_root_device": True}, b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n"),
        ("/fs", {"mount_tag": "workspace"}, b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n"),
        (
            "/actions",
            {"action_type": "InstanceStart"},
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        ),
    ],
)
def test_setup_request_completes_before_peer_close(
    transport: Mock, path: str, payload: dict[str, object], reply: bytes
) -> None:
    transport.recv.side_effect = [reply[:6], reply[6:-1], reply[-1:], TimeoutError("waited for EOF")]

    runner._fc_api_request("control.sock", "PUT", path, payload)

    wire = transport.sendall.call_args.args[0]
    headers, body = wire.split(b"\r\n\r\n", 1)
    assert headers.startswith(f"PUT {path} HTTP/1.1\r\n".encode())
    assert b"Content-Type: application/json" in headers
    assert f"Content-Length: {len(body)}".encode() in headers
    assert json.loads(body) == payload
    transport.connect.assert_called_once_with("control.sock")
    transport.close.assert_called_once_with()


@pytest.mark.parametrize(
    "reply",
    [
        b"",
        b"HTTP/1.1\r\n",
        b"HTTP/1.1 204 No Content\r\n",
        b"HTTP/1.1 0200 OK\r\nContent-Length: 0\r\n\r\n",
        b"HTTP/1.x 204 No Content\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n{}",
        b"HTTP/1.1 200 OK\r\nContent-Length: invalid\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nContent-Length: 2\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n0\r\n\r\n",
        b"HTTP/1.1 101 Switching Protocols\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Length: 99999999\r\n\r\n",
    ],
)
def test_invalid_reply_fails_closed(transport: Mock, reply: bytes) -> None:
    transport.recv.side_effect = [reply, b""]

    with pytest.raises(RuntimeError, match=r"firecracker API.*PUT /actions"):
        runner._fc_api_request("control.sock", "PUT", "/actions")

    transport.close.assert_called_once_with()


def test_error_status_context_is_bounded_and_omits_peer_payload(transport: Mock) -> None:
    transport.recv.side_effect = [b"HTTP/1.1 400 " + b"private" * 500 + b"\r\nContent-Length: 6\r\n\r\nsecret", b""]

    with pytest.raises(RuntimeError, match=r"firecracker API.*PUT /actions.*400") as caught:
        runner._fc_api_request("control.sock", "PUT", "/actions")

    message = str(caught.value)
    assert len(message) < 200
    assert "private" not in message and "secret" not in message
    transport.close.assert_called_once_with()


def test_operation_deadline_covers_connect_send_and_fragmented_reply(
    transport: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 10.0

    def advance(*args: object) -> None:
        nonlocal now
        now += 0.75

    def receive(size: int) -> bytes:
        advance()
        if now > 13:
            pytest.fail("read after operation deadline")
        return b"HTTP/1.1 200 OK\r\n" if now < 13 else b"Content-Length: 0\r\n\r\n"

    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: now))
    transport.connect.side_effect = advance
    transport.sendall.side_effect = advance
    transport.recv.side_effect = receive

    with pytest.raises(TimeoutError):
        runner._fc_api_request("control.sock", "PUT", "/actions")

    assert [call.args[0] for call in transport.settimeout.call_args_list] == [3.0, 2.25, 1.5, 0.75]
    transport.close.assert_called_once_with()


@pytest.mark.parametrize("stage", ["connect", "sendall", "recv"])
def test_transport_failures_close_socket(transport: Mock, stage: str) -> None:
    getattr(transport, stage).side_effect = ConnectionResetError("transport failed")

    with pytest.raises(ConnectionResetError):
        runner._fc_api_request("control.sock", "PUT", "/actions")

    transport.close.assert_called_once_with()


def test_wire_budget_bounds_close_delimited_reply(transport: Mock) -> None:
    reply = io.BytesIO(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + b"x" * 100_000)
    transport.recv.side_effect = reply.read

    with pytest.raises(RuntimeError, match=r"firecracker API.*PUT /actions"):
        runner._fc_api_request("control.sock", "PUT", "/actions")

    assert reply.tell() == 64 * 1024 + 1
    transport.close.assert_called_once_with()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires Unix sockets")
@pytest.mark.parametrize(
    "reply", [b"HTTP/1.1 204 No Content\r\n\r\n", b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"]
)
def test_unix_peer_need_not_close_after_message(reply: bytes) -> None:
    client, peer = socket.socketpair(socket.AF_UNIX)
    with client, peer:
        peer.sendall(reply)
        runner._fc_read_response(client, "PUT", "/actions", time.monotonic() + 1)
        peer.sendall(b"open")
        assert client.recv(4) == b"open"


def test_reply_reads_into_a_writable_buffer_in_bytes(transport: Mock) -> None:
    from array import array

    buffer = array("I", [0, 0])
    data = b"x" * len(buffer.tobytes())
    transport.recv.side_effect = lambda size: data[:size]
    reply = runner._FirecrackerReply(transport, time.monotonic() + 3)
    assert reply.readinto(buffer) == len(data)  # nosec B101
    assert buffer.tobytes() == data  # nosec B101


def test_readonly_buffer_does_not_consume_reply(transport: Mock) -> None:
    reply = runner._FirecrackerReply(transport, time.monotonic() + 3)
    with pytest.raises(TypeError):
        reply.readinto(b"readonly")
    transport.recv.assert_not_called()


def test_empty_buffer_does_not_signal_an_incomplete_reply(transport: Mock) -> None:
    transport.recv.return_value = b""
    reply = runner._FirecrackerReply(transport, time.monotonic() + 3)
    assert reply.readinto(bytearray()) == 0  # nosec B101
    transport.recv.assert_not_called()
