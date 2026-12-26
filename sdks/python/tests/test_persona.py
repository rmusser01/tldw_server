"""Persona companion: real loopback HTTP/WS, no credentials or audio hardware."""

import asyncio
import base64
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from tldw_voice_assistant import persona as live


@pytest.mark.parametrize(
    "origin",
    [
        "http://192.168.1.3",
        "http://localhost.example",
        "http://127.0.0.1@evil.test",
        "https://user:secret@example.test",
        "https://:secret@example.test",
        "https://example.test/?key=foo",
        "http://[::]",
        "http://127.0.0.1/path",
        "ws://example.org",
        "http://[::1%25evil]",
    ],
)
def test_reject_unsafe_origins(origin):
    with pytest.raises(ValueError):
        live.server_origin(origin)


def test_localhost_is_pinned_and_remote_tls_supported():
    assert str(live.server_origin("http://localhost:8000")) == "http://127.0.0.1:8000"
    assert str(live.server_origin("http://[::1]:8000")) == "http://[::1]:8000"
    assert str(live.server_origin("https://example.org/")) == "https://example.org"


def test_routes_are_unambiguous():
    with pytest.raises(ValueError):
        live.routes([{"phrase": "Hey, Alice", "persona_id": "a"}, {"phrase": "hey_alice!", "persona_id": "b"}])
    assert list(live.routes([{"phrase": "Hello, Sam!", "persona_id": "a"}])) == ["hello sam"]


@pytest_asyncio.fixture
async def server(unused_tcp_port):
    state = SimpleNamespace(mode="ok", events=[], stopped=False, leaked=False)
    app = web.Application()

    async def handle(request):
        assert request.headers["X-API-KEY"] == "test-secret"
        if request.path.endswith("/stop"):
            state.stopped = True
            return web.json_response({})
        if request.method == "GET":
            if state.mode == "bad_probe":
                return web.Response(text="{", content_type="application/json")
            if state.mode == "offline":
                raise web.HTTPServiceUnavailable()
            return web.json_response({"sessions": []})
        data = await request.json()
        assert data["persona_id"] == "second" and data["reuse_policy"] == "create_new"
        if state.mode == "bad_session":
            return web.json_response({"session": None})
        return web.json_response({"session": {"persona_id": "second", "session_id": "ours"}})

    async def redirect_target(request):
        state.leaked = True
        return web.Response()

    async def stream(request):
        assert request.headers["X-API-KEY"] == "test-secret"
        if state.mode == "redirect":
            raise web.HTTPFound("/sink")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"event": "session", "session_id": "offered"})
        async for msg in ws:
            frame = msg.json()
            state.events.append(frame["type"])
            assert frame["session_id"] == "ours"
            meta = {"session_id": "ours", "client_message_id": frame.get("client_message_id")}
            if frame["type"] == "voice_config":
                assert frame["voice"] == {"trigger_phrases": ["Lovely Child"], "wake_behavior": "one_shot"}
                await ws.send_json(dict(meta, event="notice", reason_code="VOICE_CONFIG_UPDATED"))
            elif frame["type"] == "voice_prepare":
                if state.mode == "unready":
                    await ws.send_json(
                        dict(meta, event="voice_readiness", ready=False, reason_code="VOICE_STT_UNAVAILABLE")
                    )
                    continue
                await ws.send_json(dict(meta, event="voice_readiness", ready=True, reason_code="VOICE_READY"))
            elif frame["type"] == "wake_activation":
                assert frame["detector_kind"] == "native_companion"
                assert frame["matched_phrase"] == "Lovely Child"
                if state.mode == "bad_event":
                    await ws.send_str("{")
                    break
                if state.mode == "not_notice":
                    await ws.send_json(dict(meta, event="assistant_delta", reason_code="WAKE_ACTIVATION_ACCEPTED"))
                    break
                code = "WAKE_ACTIVATION_REJECTED" if state.mode == "reject" else "WAKE_ACTIVATION_ACCEPTED"
                await ws.send_json(dict(meta, event="notice", reason_code=code))
            else:
                assert frame["type"] == "audio_chunk"
                assert base64.b64decode(frame["bytes_base64"]) == b"command only"
                if state.mode == "disconnect":
                    break
                if state.mode == "terminal":
                    await ws.send_json(dict(meta, event="notice", level="info", reason_code="SESSION_TERMINAL"))
                    await ws.receive()
                    break
                await ws.send_json(dict(meta, event="notice", reason_code="VOICE_TURN_COMMITTED"))
                if state.mode == "text":
                    await ws.send_json(dict(meta, event="notice", reason_code="TTS_UNAVAILABLE_TEXT_ONLY"))
                    await ws.receive()
                    break
                if state.mode == "turn_cancelled":
                    await ws.send_json(dict(meta, event="notice", level="info", reason_code="TURN_CANCELLED"))
                    await ws.receive()
                    break
                if state.mode == "tool_plan":
                    await ws.send_json(dict(meta, event="tool_plan", plan_id="p1"))
                    await ws.receive()
                    break
                for idx, part in enumerate([b"one", b"two"]):
                    header = dict(meta, event="tts_audio", audio_format="mp3", chunk_index=idx, chunk_count=2)
                    if state.mode == "foreign":
                        header["client_message_id"] = "different"
                    if state.mode == "gap":
                        header["chunk_index"] = 1
                    if state.mode == "mixed" and idx:
                        header["audio_format"] = "wav"
                    if state.mode == "bool_index":
                        header["chunk_index"] = bool(idx)
                    await ws.send_json(header)
                    await ws.send_bytes(part)
                break
        return ws

    app.router.add_get("/sink", redirect_target)
    app.router.add_get("/api/v1/persona/stream", stream)
    app.router.add_route("*", "/api/v1/persona/live/sessions{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    state.url = live.server_origin(f"http://127.0.0.1:{unused_tcp_port}")
    try:
        yield state
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "reject",
        "gap",
        "foreign",
        "redirect",
        "offline",
        "unready",
        "disconnect",
        "text",
        "turn_cancelled",
        "tool_plan",
        "terminal",
        "not_notice",
        "bad_event",
        "bad_session",
        "bad_probe",
        "mixed",
        "bool_index",
    ],
)
async def test_one_turn(server, mode):
    server.mode = mode
    opened = []
    played = []

    @contextmanager
    def mic():
        assert not any(opened)
        opened.append(True)
        index = len(opened)

        async def read():
            await asyncio.sleep(0.01)
            return b"private wake" if index == 1 else b"command only"

        try:
            yield read
        finally:
            opened[-1] = False

    def detector():
        def detect(data):
            assert data == b"private wake"
            return "lovely child"

        return detect

    def play(data):
        assert not any(opened)
        played.append(data)

    mapping = live.routes(
        [{"phrase": "Light Up", "persona_id": "first"}, {"phrase": "Lovely Child", "persona_id": "second"}]
    )
    async with live.client("test-secret") as http:
        turn = live.once(http, server.url, mapping, detector, mic, play)
        if mode == "ok":
            await asyncio.wait_for(turn, 3)
        else:
            with pytest.raises(live.CompanionError, match="SESSION_TERMINAL" if mode == "terminal" else None):
                await asyncio.wait_for(turn, 3)
    assert played == ([b"onetwo"] if mode == "ok" else [])
    assert not server.leaked
    assert server.stopped == (mode not in {"offline", "bad_probe", "bad_session"})
    if mode in {"offline", "bad_probe"}:
        assert not opened
    elif mode in {"reject", "unready", "redirect", "not_notice", "bad_event", "bad_session"}:
        assert len(opened) == 1
    else:
        assert len(opened) == 2
    if mode == "terminal":
        assert server.events.count("audio_chunk") == 1
    assert not any(opened)


@pytest.mark.asyncio
async def test_late_microphone_block_is_discarded_after_commit():
    reading = asyncio.Event()
    release = asyncio.Event()
    sent = []

    @contextmanager
    def mic():
        async def read():
            reading.set()
            await release.wait()
            return b"late audio"

        yield read

    async def send_json(payload):
        sent.append(payload)
        raise AssertionError("sent after commit")

    async def receive():
        await reading.wait()
        if not release.is_set():
            release.set()
            return SimpleNamespace(
                type=live.aiohttp.WSMsgType.TEXT,
                data=(
                    '{"event":"notice","reason_code":"VOICE_TURN_COMMITTED","session_id":"sid","client_message_id":"turn"}'
                ),
            )
        return SimpleNamespace(type=live.aiohttp.WSMsgType.CLOSE)

    ws = SimpleNamespace(receive=receive, send_json=send_json)
    with pytest.raises(live.CompanionError, match="interrupted"):
        await asyncio.wait_for(live._reply(ws, "sid", "turn", mic), 1)
    assert not sent


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", ["read", "upload"])
async def test_capture_deadline_closes_mic_before_manual_commit(monkeypatch, stall):
    monkeypatch.setattr(live, "CAPTURE_SECONDS", 0.05, raising=False)
    sent = []
    closed = asyncio.Event()

    @contextmanager
    def mic():
        async def read():
            if stall == "read" and sent:
                await asyncio.sleep(5)
            return b"pcm"

        try:
            yield read
        finally:
            closed.set()

    async def send_json(payload):
        sent.append(payload["type"])
        if payload["type"] == "voice_commit":
            assert closed.is_set()
        elif stall == "upload":
            await asyncio.sleep(5)

    command = live._send_command(SimpleNamespace(send_json=send_json), "sid", "turn", mic, lambda: False)
    if stall == "upload":
        with pytest.raises(live.CompanionError):
            await asyncio.wait_for(command, 1)
        assert sent == ["audio_chunk"]
    else:
        await asyncio.wait_for(command, 1)
        assert sent == ["audio_chunk", "voice_commit"]
    assert closed.is_set()


@pytest.mark.asyncio
async def test_disconnect_closes_idle_mic(server, monkeypatch):
    monkeypatch.setattr(live, "POLL_SECONDS", 0.03)
    closed = asyncio.Event()

    @contextmanager
    def mic():
        async def read():
            server.mode = "offline"
            await asyncio.sleep(10)

        try:
            yield read
        finally:
            closed.set()

    async with live.client("test-secret") as http:
        with pytest.raises(live.CompanionError):
            await asyncio.wait_for(live.listen(http, server.url, lambda: None, mic), 2)
    assert closed.is_set()
    assert not server.events
