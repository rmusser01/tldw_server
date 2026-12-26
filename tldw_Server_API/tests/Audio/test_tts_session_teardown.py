"""Controlled queue pressure and cancellation without contacting a TTS provider."""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Audio import streaming_service
from tldw_Server_API.app.core.TTS import realtime_session as realtime

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("disconnect", [True, False])
async def test_full_queue_joins_provider_and_stalled_sender(monkeypatch, disconnect):
    monkeypatch.setenv("AUDIO_TTS_WS_QUEUE_MAXSIZE", "2")
    sending = asyncio.Event()
    full = asyncio.Event()
    children = []
    closed = []
    metrics = []

    class Service:
        async def generate_speech(self, request, **kwargs):
            children.append(asyncio.current_task())
            try:
                yield b"first"
                await sending.wait()
                yield b"second"
                yield b"third"
                yield b"overflow"
                full.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.append("provider")

    class Socket:
        async def send_bytes(self, item):
            children.append(asyncio.current_task())
            sending.set()
            await full.wait()
            if disconnect:
                raise ConnectionResetError
            await asyncio.Event().wait()

        async def close(self, code):
            pass

    stream = asyncio.create_task(streaming_service._stream_tts_to_websocket(
        websocket=Socket(), speech_req=SimpleNamespace(model="fixture"), tts_service=Service(),
        provider=None, outer_stream=None, route="audio.stream.tts", component_label="audio_tts_ws",
        reg=SimpleNamespace(increment=lambda name, *args, **kwargs: metrics.append(name)),
    ))
    try:
        await asyncio.wait_for(full.wait(), 1)
        if not disconnect:
            stream.cancel("parent closed")
        done, _ = await asyncio.wait({stream}, timeout=0.5)
        assert done == {stream}
        assert stream.cancelled() is (not disconnect)
        if disconnect:
            await stream
        else:
            with pytest.raises(asyncio.CancelledError, match="parent closed"):
                await stream
        assert closed == ["provider"]
        assert len(children) == 2 and all(child.done() for child in children)
        assert metrics.count("audio_stream_underruns_total") == 1
    finally:
        for task in [stream, *children]:
            if not task.done():
                task.cancel()
        await asyncio.gather(stream, *children, return_exceptions=True)


def _session(service):
    return realtime.BufferedRealtimeSession(
        tts_service=service,
        config=realtime.RealtimeSessionConfig(model="tts-1", voice="alloy", response_format="pcm"),
    )


async def test_text_budget_counts_utf8_and_admitted_utterances():
    session = _session(SimpleNamespace())
    try:
        await session.push_text("🌊" * (65536 // 4))
        await session.commit()
        with pytest.raises(BufferError):
            await session.push_text("x")
    finally:
        await session.close()

    session = _session(SimpleNamespace())
    try:
        for _ in range(8):
            await session.push_text("x")
            await session.commit()
        with pytest.raises(BufferError):
            await session.push_text("y")
            await session.commit()
    finally:
        await session.close()


@pytest.mark.parametrize(("size", "limit"), [(64 * 1024, 8), (1, 32)])
async def test_audio_pressure_blocks_provider_and_close_discards_buffer(size, limit):
    produced = []
    closed = asyncio.Event()
    started = asyncio.Event()

    class Service:
        async def generate_speech(self, request, **kwargs):
            try:
                started.set()
                for index in range(40):
                    produced.append(index)
                    yield b"x" * size
            finally:
                closed.set()

    session = _session(Service())
    try:
        await session.push_text("first")
        await session.commit()
        await session.push_text("queued")
        await session.commit()
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.sleep(0)
        assert len(produced) == limit + 1  # Only the in-flight provider frame exceeds the queue limit.
    finally:
        await asyncio.wait_for(session.close(), 1)
    await asyncio.wait_for(session.close(), 1)
    assert closed.is_set() and session._worker_task.done()
    assert [part async for part in session.audio_stream()] == []


async def test_finish_preserves_oversized_frames_and_pending_text():
    audio = b"abcd" * 200_000

    class Service:
        async def generate_speech(self, request, **kwargs):
            yield request.input.encode() + audio

    session = _session(Service())
    await session.push_text("first")
    await session.commit()
    await session.push_text("last")

    async def read():
        return b"".join([chunk async for chunk in session.audio_stream()])

    delivered, _ = await asyncio.wait_for(asyncio.gather(read(), session.finish()), 2)
    assert delivered == b"first" + audio + b"last" + audio
    assert session._worker_task.done() and session.error is None


@pytest.mark.parametrize("action", ["abort", "final", "timeout"])
async def test_native_session_handles_unread_audio_and_final_frames(monkeypatch, action):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from tldw_Server_API.app.core.TTS.adapters import vibevoice_realtime_adapter as adapter

    outgoing = []
    started = asyncio.Event()
    closed = asyncio.Event()

    async def backend(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        try:
            async for message in ws:
                kind = message.json()["type"]
                outgoing.append(kind)
                if kind == "commit":
                    for _ in range(100):
                        await ws.send_bytes(b"audio")
                    started.set()
                elif kind == "final" and action != "timeout":
                    await ws.send_bytes(b"last")
                    await ws.send_json({"type": "done"})
        finally:
            closed.set()
        return ws

    app = web.Application()
    app.router.add_get("/", backend)
    async with TestServer(app) as server:
        monkeypatch.setattr(adapter, "_validate_websocket_egress", lambda url: SimpleNamespace(resolved_ips=()))
        session = adapter._VibeVoiceRealtimeWebSocketSession(
            ws_url=str(server.make_url("/").with_scheme("ws")), ws_headers=None, ws_timeout=0.2 if action == "timeout" else 1,
            config=realtime.RealtimeSessionConfig(model="fixture", voice="alloy", response_format="pcm"),
        )
        await session.start()
        reader = session._recv_task

        async def read():
            return [chunk async for chunk in session.audio_stream()]

        try:
            await session.push_text("hello")
            await session.commit()
            await asyncio.wait_for(started.wait(), 1)
            if action == "abort":
                await asyncio.wait_for(session.close(), 1)
                assert await read() == []
            elif action == "timeout":
                with pytest.raises(TimeoutError):
                    await asyncio.gather(read(), session.finish())
            else:
                audio, _ = await asyncio.wait_for(asyncio.gather(read(), session.finish()), 2)
                assert audio == [b"audio"] * 100 + [b"last"]
            await asyncio.wait_for(closed.wait(), 1)
            assert outgoing == ["config", "text", "commit"] + ([] if action == "abort" else ["final"])
            assert reader.done() and session.error is None
        finally:
            await session.close()


async def test_parent_cancellation_during_provider_close_joins_both_tasks():
    closing = asyncio.Event()
    release = asyncio.Event()
    sending = asyncio.Event()
    stopped = asyncio.Event()
    closed = []

    class Service:
        def generate_speech(self, request, **kwargs):
            return self

        async def __aiter__(self):
            yield b"first"
            await sending.wait()

        async def aclose(self):
            closing.set()
            await release.wait()
            closed.append(True)

    class Socket:
        async def send_bytes(self, item):
            sending.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    stream = asyncio.create_task(streaming_service._stream_tts_to_websocket(
        websocket=Socket(), speech_req=SimpleNamespace(model="fixture"), tts_service=Service(),
        provider=None, outer_stream=None, route="audio.stream.tts", component_label="audio_tts_ws",
        reg=SimpleNamespace(increment=lambda *args, **kwargs: None),
    ))
    try:
        await asyncio.wait_for(closing.wait(), 1)
        stream.cancel("host")
        await asyncio.wait_for(stopped.wait(), 1)
        assert not stream.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError, match="host"):
            await asyncio.wait_for(stream, 1)
    assert closed == [True]
