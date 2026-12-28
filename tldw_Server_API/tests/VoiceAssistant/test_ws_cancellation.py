"""Exercise voice controls while command and workflow producers are still running."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import WebSocket

from tldw_Server_API.app.api.v1.endpoints import voice_assistant
from tldw_Server_API.app.core.VoiceAssistant.workflow_handler import WorkflowProgressEvent
from tldw_Server_API.tests.VoiceAssistant.test_ws_integration import _stub_ws_services

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def router(monkeypatch):
    """Keep real socket handling but isolate storage and model services."""
    _, router = _stub_ws_services(monkeypatch)
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id",
        AsyncMock(side_effect=OSError("storage offline")),
    )
    return router


@asynccontextmanager
async def live_socket():
    """Exchange real ASGI frames without blocking the test loop on a stalled endpoint."""
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})
    writing = False

    async def write(event):
        nonlocal writing
        if event["type"] == "websocket.send":
            assert not writing, "overlapping writes"
            writing = True
            await asyncio.sleep(0)
            outgoing.put_nowait(json.loads(event["text"]))
            writing = False

    def send(kind, **data):
        incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": kind, **data})})

    socket = WebSocket({"type": "websocket"}, incoming.get, write)
    handler = asyncio.create_task(voice_assistant.websocket_voice_assistant(socket))
    try:
        async with asyncio.timeout(3):
            send("auth", token="valid-token")  # nosec B106 - DummyCommandRouter fixture credential only
            assert (await outgoing.get())["type"] == "auth_ok"
            send("config")
            assert (await outgoing.get())["type"] == "config_ack"
            yield send, outgoing.get
            incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
            await handler
    finally:
        if not handler.done():
            incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)


async def test_cancel_during_native_transcription_discards_the_late_result(monkeypatch, router):
    """A native call can finish after idle. Its abandoned turn must stay silent."""
    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()

    def transcribe(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5)
            return "late transcription"
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib.transcribe_audio",
        transcribe,
    )
    async with live_socket() as (send, receive):
        send("audio", data="AAAAAA==")
        send("commit")
        try:
            assert (await receive())["state"] == "listening"
            assert (await receive())["state"] == "processing"
            await started.wait()
            send("cancel")
            assert (await receive())["state"] == "idle"
            assert not finished.is_set()
        finally:
            release.set()
        await finished.wait()
        send("config")
        assert (await receive())["type"] == "config_ack"
        assert router.processed_commands == []


@pytest.mark.parametrize("phase", ["command", "speech"])
async def test_cancel_stops_turn_before_more_results_or_audio(monkeypatch, router, phase):
    started = asyncio.Event()
    stopped = asyncio.Event()
    original = router.process_command

    async def block():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # A provider may translate cancellation into a final result.
            stopped.set()

    async def process(**kwargs):
        await block()
        return await original(**kwargs)

    async def speak(**kwargs):
        yield b"first chunk"
        await block()
        yield b"late audio"

    if phase == "command":
        monkeypatch.setattr(router, "process_command", process)
    else:
        monkeypatch.setattr(
            "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2",
            AsyncMock(return_value=SimpleNamespace(generate_speech=speak)),
        )

    async with live_socket() as (send, receive):
        send("text", text="slow command")
        if phase == "speech":
            assert [(await receive())["type"] for _ in range(5)] == [
                "intent",
                "action_start",
                "action_result",
                "state_change",
                "tts_chunk",
            ]
        await started.wait()
        send("cancel")
        assert (await receive())["state"] == "idle"
        assert stopped.is_set()
        send("config")
        assert (await receive())["type"] == "config_ack"


@pytest.mark.parametrize("race", [False, True])
async def test_cancel_subscribed_run_once_then_disconnect_during_next_stream(monkeypatch, router, race):
    finished = asyncio.Event()
    finish_run = asyncio.Event()
    tasks = []

    async def progress(run_id, **kwargs):
        tasks.append(asyncio.current_task())
        try:
            yield WorkflowProgressEvent("running", run_id)
            await finish_run.wait()
            yield WorkflowProgressEvent("workflow_cancelled", run_id, is_terminal=True)
        finally:
            finished.set()

    async def cancel(run_id, user_id):
        assert (run_id, user_id) == ("first", 1)
        if race:
            finish_run.set()
            await finished.wait()
            finish_run.clear()
        return True

    monkeypatch.setattr(router, "stream_workflow_progress", progress)
    monkeypatch.setattr(router, "cancel_workflow", cancel)

    async with live_socket() as (send, receive):
        send("workflow_subscribe", run_id="first")
        assert (await receive())["type"] == "workflow_progress"
        send("workflow_cancel", run_id="first")
        terminal = await receive()
        assert (terminal["type"], terminal["run_id"], terminal["status"]) == ("workflow_complete", "first", "cancelled")
        send("workflow_subscribe", run_id="second")
        progress_frame = await receive()
        assert (progress_frame["type"], progress_frame["run_id"]) == ("workflow_progress", "second")
        assert tasks[0].done()
        assert not tasks[1].done()

    assert all(task.done() for task in tasks)


async def test_socket_bounds_work_and_does_not_drop_subscription_on_failed_cancel(monkeypatch, router):
    tasks = []

    async def progress(run_id, **kwargs):
        tasks.append(asyncio.current_task())
        yield WorkflowProgressEvent("running", run_id)
        await asyncio.Event().wait()

    async def process(**kwargs):
        tasks.append(asyncio.current_task())
        await asyncio.Event().wait()

    monkeypatch.setattr(router, "stream_workflow_progress", progress)
    monkeypatch.setattr(router, "process_command", process)
    async with live_socket() as (send, receive):
        send("workflow_subscribe", run_id="active")
        send("text", text="slow command")
        send("text", text="duplicate")
        send("workflow_subscribe", run_id="other")
        send("workflow_cancel", run_id="active")
        frames = [await receive() for _ in range(4)]
        assert sum(frame["type"] == "workflow_progress" for frame in frames) == 1
        assert sum(frame.get("recoverable", False) for frame in frames) == 3
        assert len(tasks) == 2 and all(not task.done() for task in tasks)
    assert all(task.done() for task in tasks)


async def test_subscription_closes_generator_when_disconnect_interrupts_write(monkeypatch, router):
    writing = asyncio.Event()
    closed = asyncio.Event()

    async def progress():
        try:
            yield WorkflowProgressEvent("running", "run")
        finally:
            closed.set()

    async def write(frame):
        writing.set()
        await asyncio.Event().wait()

    events = progress()
    monkeypatch.setattr(router, "stream_workflow_progress", lambda **kwargs: events)
    socket = voice_assistant._VoiceSocket(AsyncMock(send_json=write))
    socket.subscription = asyncio.create_task(voice_assistant._stream_workflow_progress(socket, "run", 1, router))
    try:
        await asyncio.wait_for(writing.wait(), timeout=2)
        await socket.cancel_tasks()
        assert closed.is_set()
    finally:
        await events.aclose()


async def test_workflow_cancel_acknowledges_after_subscription_timeout(monkeypatch, router):
    async def progress(**kwargs):
        yield WorkflowProgressEvent(
            "workflow_timeout",
            kwargs["run_id"],
            message="Progress subscription timed out",
            is_terminal=True,
        )

    monkeypatch.setattr(router, "stream_workflow_progress", progress)
    monkeypatch.setattr(router, "cancel_workflow", AsyncMock(return_value=True))
    async with live_socket() as (send, receive):
        send("workflow_subscribe", run_id="timed-out")
        timed_out = await receive()
        assert timed_out["type"] == "workflow_complete" and timed_out["status"] == "timeout"
        # Let the finished subscription task settle before cancelling the still-running workflow.
        await asyncio.sleep(0.05)
        send("workflow_cancel", run_id="timed-out")
        ack = await receive()
        assert ack["type"] == "workflow_complete"
        assert ack["run_id"] == "timed-out"
        assert ack["status"] == "cancelled"
