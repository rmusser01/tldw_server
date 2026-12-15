"""Wire budget tests for the macOS virtualization helper."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import cast

import pytest

from tldw_Server_API.app.core.Sandbox.macos_virtualization.helper_client import (
    MacOSVirtualizationHelperClient,
    MacOSVirtualizationHelperProtocolError,
)

CONTROL = 1 << 20


class _Fragments:
    """A socket-like source that limits each delivery and records consumption."""

    def __init__(self, data: bytes, step: int) -> None:
        self.data = data
        self.step = step
        self.offset = 0

    def recv(self, size: int) -> bytes:
        start = self.offset
        self.offset = min(len(self.data), start + min(self.step, size))
        return self.data[start : self.offset]


@pytest.mark.parametrize("step", [1031, 4096])
@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_control_reply_budget(step: int, ending: bytes, delta: int) -> None:
    payload = b"{}" + b" " * (CONTROL - 2 + delta)
    source = cast(socket.socket, _Fragments(payload + ending, step))
    if delta <= 0:
        assert MacOSVirtualizationHelperClient._read_response(source) == {}
    else:
        with pytest.raises(MacOSVirtualizationHelperProtocolError, match="too_large"):
            MacOSVirtualizationHelperClient._read_response(source)


def test_unterminated_helper_response_stops_at_limit() -> None:
    source = _Fragments(b"a" * (CONTROL * 2), 4096)
    with pytest.raises(MacOSVirtualizationHelperProtocolError, match="too_large"):
        MacOSVirtualizationHelperClient._read_response(cast(socket.socket, source))
    assert source.offset <= CONTROL + 2


def test_helper_reads_first_line_only() -> None:
    source = _Fragments(b'{"ok":true}\n{"next":true}\n', 1024)
    assert MacOSVirtualizationHelperClient._read_response(cast(socket.socket, source)) == {"ok": True}


def test_helper_rejects_large_request_before_connecting(tmp_path: Path) -> None:
    client = MacOSVirtualizationHelperClient(socket_path=str(tmp_path / "unused-helper.sock"))
    with pytest.raises(MacOSVirtualizationHelperProtocolError, match="too_large"):
        client._request("ping", {"extra": "\n" * (CONTROL // 2)})


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_exec_reply_budget_includes_escaping_and_metadata(monkeypatch: pytest.MonkeyPatch, delta: int) -> None:
    """Exercise the request path using a CRLF after a real escaped reply."""
    cap = 200_000
    body = json.dumps({"protocol_version": "1", "stdout": "\x00" * cap}).encode()
    limit = CONTROL + 6 * cap
    wire = body.ljust(limit + delta) + b"\r\n"

    class Source(_Fragments):
        def __enter__(self) -> Source:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def connect(self, path: str) -> None:
            assert path == "unused"

        def settimeout(self, timeout: float) -> None:
            assert timeout > 0

        def sendall(self, data: bytes) -> None:
            assert json.loads(data)["request"]["max_output_bytes"] == cap

    source = Source(wire, 4096)
    monkeypatch.setattr(socket, "socket", lambda *args: source)
    client = MacOSVirtualizationHelperClient(socket_path="unused")
    if delta <= 0:
        assert client._request("exec_guest", {"max_output_bytes": cap})["stdout"] == "\x00" * cap
    else:
        with pytest.raises(MacOSVirtualizationHelperProtocolError, match="too_large"):
            client._request("exec_guest", {"max_output_bytes": cap})
