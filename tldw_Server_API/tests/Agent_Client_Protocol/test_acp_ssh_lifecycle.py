"""Exercise ACP terminal teardown with an ASGI WebSocket and isolated SSH peers."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import WebSocket

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp
from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.AuthNZ import websocket_principal
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def terminal(monkeypatch):
    """Use the normal runner lookup and quota machinery for a single sandbox."""
    client = SimpleNamespace(
        is_running=True,
        verify_session_access=AsyncMock(return_value=True),
        get_ssh_info=AsyncMock(return_value=("localhost", 22, "agent", "placeholder")),
    )
    monkeypatch.setattr(runner_client, "_sandbox_client", client)
    monkeypatch.setattr(runner_client, "_runner_client", client)
    monkeypatch.setattr(
        websocket_principal, "get_auth_principal", AsyncMock(return_value=AuthPrincipal(kind="user", user_id=42))
    )
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})
    outgoing = asyncio.Queue()
    socket = WebSocket(
        {"type": "websocket", "path": "/ssh", "headers": [(b"authorization", b"Bearer test")]},
        incoming.get,
        outgoing.put,
    )
    other, _ = acp._acp_ws_try_acquire_quota(user_id=58, session_id="other", persona_id=None)
    try:
        yield socket, incoming, outgoing
        assert acp._ACP_WS_ACTIVE_BY_SESSION.get("other") == 1
    finally:
        acp._acp_ws_release_quota(other)


@pytest.mark.parametrize("transport", ["asyncssh", "subprocess"])
@pytest.mark.parametrize("end", ["disconnect", "stdout", "stderr", "cancel"])
async def test_terminal_releases_only_its_own_resources(terminal, monkeypatch, transport, end):
    """A single EOF, idle disconnect or cancellation must join every pump."""
    socket, incoming, outgoing = terminal
    peer = MagicMock(returncode=None, stdin=MagicMock(drain=AsyncMock()))
    peer.stdout, peer.stderr = asyncio.StreamReader(), asyncio.StreamReader()

    async def close_connection():
        if end == "cancel":
            await asyncio.Future()

    connection = MagicMock(
        create_process=AsyncMock(return_value=peer), wait_closed=AsyncMock(side_effect=close_connection)
    )
    key_paths = []

    async def spawn(*args, **kwargs):
        key_paths.append(Path(args[args.index("-i") + 1]))
        return peer

    async def reap():
        if end == "cancel" and not peer.kill.called:
            await asyncio.Future()
        peer.returncode = -9 if peer.kill.called else 0
        return peer.returncode

    peer.wait = AsyncMock(side_effect=reap)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    class Connect:
        """AsyncSSH connect supports await and async with."""

        def __await__(self):
            return self.__aenter__().__await__()

        async def __aenter__(self):
            return connection

        async def __aexit__(self, *args):
            connection.close()
            await connection.wait_closed()

    ssh = SimpleNamespace(import_private_key=str, connect=lambda *args, **kwargs: Connect())
    monkeypatch.setitem(sys.modules, "asyncssh", ssh if transport == "asyncssh" else None)

    before = asyncio.all_tasks()
    active = acp._ACP_WS_ACTIVE_TOTAL
    session = asyncio.create_task(acp.acp_session_ssh(socket, "terminal"))
    try:
        async with asyncio.timeout(4):
            assert (await outgoing.get())["type"] == "websocket.accept"
            incoming.put_nowait({"type": "websocket.receive", "text": '{"type":"resize","cols":100,"rows":30}'})
            incoming.put_nowait({"type": "websocket.receive", "text": "hello"})
            incoming.put_nowait({"type": "websocket.receive", "bytes": b"!"})
            while peer.stdin.drain.await_count < 2 and not session.done():
                await asyncio.sleep(0)
            assert active + 1 == acp._ACP_WS_ACTIVE_TOTAL
            if end == "disconnect":
                incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
            elif end == "cancel":
                session.cancel()
            else:
                getattr(peer, end).feed_eof()
                # The other pipe may still have a final frame in flight.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                other = peer.stdout if end == "stderr" else peer.stderr
                other.feed_data(b"last frame")
            if end == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await session
            else:
                await session
            if end in {"stdout", "stderr"}:
                assert outgoing.get_nowait()["bytes"] == b"last frame"
                assert outgoing.get_nowait()["code"] == 1000
        assert active == acp._ACP_WS_ACTIVE_TOTAL
        assert "terminal" not in acp._ACP_WS_ACTIVE_BY_SESSION
        assert not asyncio.all_tasks() - before
        assert peer.stdin.write.call_args_list == [call(b"hello"), call(b"!")]
        if transport == "asyncssh":
            peer.change_terminal_size.assert_called_once_with(100, 30)
            peer.close.assert_called_once()
            connection.close.assert_called_once()
            connection.wait_closed.assert_awaited_once()
            if end == "cancel":
                connection.abort.assert_called_once()
        else:
            assert key_paths and not key_paths[0].exists()
            peer.terminate.assert_called_once()
            assert peer.returncode is not None
            if end == "cancel":
                peer.kill.assert_called_once()
    finally:
        session.cancel()
        await asyncio.gather(session, return_exceptions=True)


async def test_cancel_during_accept_releases_quota(terminal):
    """Cancellation during the handshake must undo the connection reservation."""
    socket, incoming, _ = terminal
    incoming.get_nowait()
    active = acp._ACP_WS_ACTIVE_TOTAL
    session = asyncio.create_task(acp.acp_session_ssh(socket, "handshake"))
    await asyncio.sleep(0)
    assert active + 1 == acp._ACP_WS_ACTIVE_TOTAL
    session.cancel()
    with pytest.raises(asyncio.CancelledError):
        await session
    assert active == acp._ACP_WS_ACTIVE_TOTAL


async def test_reap_drains_full_pipes_while_waiting_for_exit():
    """An asyncio child wait can block until both paused transports can deliver EOF."""
    child = MagicMock(returncode=None)
    child.stdout, child.stderr = asyncio.StreamReader(limit=64), asyncio.StreamReader(limit=64)
    for reader in (child.stdout, child.stderr):
        reader.feed_data(b"x" * 16384)
        reader.feed_eof()

    async def wait_for_pipes():
        while not (child.stdout.at_eof() and child.stderr.at_eof()):
            await asyncio.sleep(0)
        child.returncode = 0
        return child.returncode

    child.wait = wait_for_pipes
    await acp._reap_ssh_child(child)
    assert child.returncode == 0
    child.kill.assert_not_called()
