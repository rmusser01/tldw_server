"""Prompt Studio stream lifetimes from registration through teardown."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from starlette.websockets import WebSocket

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_websocket as ws
from tldw_Server_API.app.core.AuthNZ import websocket_principal
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Streaming import streams

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("project_route", [False, True])
@pytest.mark.parametrize(
    "exit_mode", ["early_disconnect", "startup", "cancel", "malformed", "array", "binary", "disconnect", "runtime"]
)
async def test_stream_always_releases_socket_and_metadata(monkeypatch, project_route, exit_mode):
    manager = ws.connection_manager
    before = manager.get_connection_count()
    metadata = set(manager.connection_metadata)
    monkeypatch.setattr(
        websocket_principal, "get_auth_principal", AsyncMock(return_value=AuthPrincipal(kind="user", user_id=7))
    )
    db = Mock()
    db.get_project.return_value = {"id": 15, "user_id": "7"}
    monkeypatch.setattr(prompt_studio_deps, "managed_prompt_studio_db", lambda _: nullcontext(db))
    events = asyncio.Queue()
    sent = []
    ready = asyncio.Event()

    async def send(event):
        sent.append(event)

    async def receive():
        if not events.empty():
            return events.get_nowait()
        ready.set()
        if exit_mode == "runtime":
            raise RuntimeError("interrupted")
        return await events.get()

    socket = WebSocket(
        {"type": "websocket", "app": FastAPI(), "path": "/ws", "headers": [(b"authorization", b"Bearer test")]},
        receive,
        send,
    )
    events.put_nowait({"type": "websocket.connect"})
    stream = streams.WebSocketStream(socket, heartbeat_interval_s=0, close_on_done=False)
    monkeypatch.setattr(streams, "WebSocketStream", lambda *a, **kw: stream)
    stopped = AsyncMock(wraps=stream.stop)
    monkeypatch.setattr(stream, "stop", stopped)
    if exit_mode == "early_disconnect":
        monkeypatch.setattr(stream, "start", AsyncMock(side_effect=ws.WebSocketDisconnect()))
    elif exit_mode == "startup":
        monkeypatch.setattr(stream, "start", AsyncMock(side_effect=RuntimeError("startup")))
    elif exit_mode not in ("cancel", "runtime"):
        events.put_nowait({"type": "websocket.receive", "text": "ping" if project_route else '{"type":"subscribe"}'})
        if exit_mode == "binary":
            events.put_nowait({"type": "websocket.receive", "bytes": b"not text"})
        elif exit_mode != "disconnect":
            events.put_nowait({"type": "websocket.receive", "text": "[" if exit_mode == "malformed" else "[]"})
        events.put_nowait({"type": "websocket.disconnect", "code": 1000})

    endpoint = ws.websocket_endpoint if project_route else ws.websocket_endpoint_base
    task = asyncio.create_task(endpoint(socket, 15))
    if exit_mode == "cancel":
        await asyncio.wait_for(ready.wait(), 2)
        assert manager.get_connection_count() == before + 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif exit_mode == "early_disconnect":
        with pytest.raises(ws.WebSocketDisconnect):
            await task
    elif exit_mode in ("runtime", "startup"):
        with pytest.raises(RuntimeError, match="interrupted|startup"):
            await task
    else:
        await task
        assert any(("pong" if project_route else "subscribed") in event.get("text", "") for event in sent)
        if exit_mode != "disconnect":
            assert sent[-1]["type"] == "websocket.close"
            assert sent[-1]["code"] == 4400
    assert manager.get_connection_count() == before
    assert set(manager.connection_metadata) == metadata
    stopped.assert_awaited_once()
