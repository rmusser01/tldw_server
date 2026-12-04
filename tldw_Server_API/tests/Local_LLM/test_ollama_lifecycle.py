"""Local server lifecycle contracts with controlled processes and HTTP responses."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Local_LLM import Ollama_Handler as ollama
from tldw_Server_API.app.core.Local_LLM import http_utils
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import InferenceError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Manager import LLMInferenceManager
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import OllamaConfig

pytestmark = pytest.mark.asyncio


async def test_readiness_deadline_cancels_first_probe_and_skips_the_rest(monkeypatch):
    calls = []
    cancelled = asyncio.Event()

    async def slow(**kwargs):
        calls.append(kwargs)
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(http_utils, "create_async_client", lambda **kwargs: AsyncMock())
    monkeypatch.setattr(http_utils, "afetch", slow)
    assert not await http_utils.wait_for_http_ready("http://localhost:1234", timeout_total=0.03)
    assert cancelled.is_set() and len(calls) == 1 and calls[0]["retry"].attempts == 1


@pytest.mark.parametrize("missing", [False, True])
async def test_selected_ollama_only_handles_generation_and_model_recovery(monkeypatch, missing):
    handler = ollama.OllamaHandler(OllamaConfig(), {})
    listing = AsyncMock(return_value=True)
    monkeypatch.setattr(handler, "is_model_available", listing)
    monkeypatch.setattr(handler, "pull_model", AsyncMock(side_effect=AssertionError("unexpected CLI pull")))
    calls = []

    async def request(client, method, url, **kwargs):
        calls.append((method, url, kwargs))
        if len(calls) == 1 and missing:
            return httpx.Response(404, json={"error": "model 'tiny' not found, try pulling it first"})
        return httpx.Response(200, json={"status": "success"} if url.endswith("/pull") else {"response": "ok"})

    monkeypatch.setattr(http_utils, "afetch", request)
    assert await handler.inference("tiny", "hello", host="::1", port=12345) == {"response": "ok"}
    listing.assert_not_awaited()
    paths = ["generate", "pull", "generate"] if missing else ["generate"]
    assert [(m, url) for m, url, _ in calls] == [("POST", f"http://[::1]:12345/api/{p}") for p in paths]
    assert calls[0][2]["timeout"] is None
    if missing:
        assert calls[1][2]["json"] == {"model": "tiny", "stream": False}
        assert calls[1][2]["retry"].attempts == 1 and calls[1][2]["allow_redirects"] is False
        assert calls[1][2]["timeout"] == 300


async def test_unrelated_404_does_not_start_model_recovery(monkeypatch):
    handler = ollama.OllamaHandler(OllamaConfig(), {})
    monkeypatch.setattr(handler, "is_model_available", AsyncMock(return_value=True))
    pull = AsyncMock()
    monkeypatch.setattr(handler, "pull_model", pull)
    request = AsyncMock(return_value=httpx.Response(404, json={"error": "route not found"}))
    monkeypatch.setattr(http_utils, "afetch", request)
    with pytest.raises(InferenceError, match="404"):
        await handler.inference("tiny", "hello")
    assert request.await_count == 1
    pull.assert_not_awaited()


class Pipe:
    def __init__(self):
        self.reading = asyncio.Event()
        self.closed = asyncio.Event()

    async def read(self, size):
        self.reading.set()
        await self.closed.wait()
        return b""


class Child:
    pid = 101

    def __init__(self):
        self.returncode = None
        self.stdout, self.stderr = Pipe(), Pipe()
        self.terminations = self.waits = 0

    def terminate(self):
        self.terminations += 1
        self.stdout.closed.set()
        self.stderr.closed.set()

    async def wait(self):
        self.waits += 1
        await self.stdout.closed.wait()
        self.returncode = 0
        return 0


@pytest.fixture
def process_setup(monkeypatch):
    handler = ollama.OllamaHandler(OllamaConfig(), {})
    child = Child()
    spawn = AsyncMock(return_value=child)
    monkeypatch.setattr(handler, "is_ollama_installed", AsyncMock(return_value=True))
    monkeypatch.setattr(ollama, "PSUTIL_AVAILABLE", False)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return handler, child, spawn


async def test_cancel_pull_reaps_child(process_setup):
    handler, child, _ = process_setup
    task = asyncio.create_task(handler.pull_model("tiny"))
    await asyncio.wait_for(child.stderr.reading.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (child.terminations, child.waits) == (1, 1)


async def test_cancel_readiness_reaps_child_and_drainers(process_setup, monkeypatch):
    handler, child, _ = process_setup
    entered = asyncio.Event()

    async def wait(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(ollama, "wait_for_http_ready", wait)
    task = asyncio.create_task(handler.serve_model("tiny"))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (child.terminations, child.waits) == (1, 1)
    assert handler._serve_process is None and not handler._serve_stream_tasks


async def test_chatty_server_is_drained_before_readiness_and_manager_reaps_once(process_setup, monkeypatch):
    handler, child, spawn = process_setup

    async def wait(*args, **kwargs):
        await asyncio.wait_for(asyncio.gather(child.stdout.reading.wait(), child.stderr.reading.wait()), 1)
        return True

    monkeypatch.setattr(ollama, "wait_for_http_ready", wait)
    first, second = await asyncio.gather(handler.serve_model("tiny"), handler.serve_model("tiny"))
    assert [first["status"], second["status"]] == ["started", "already_running"]
    spawn.assert_awaited_once()
    manager = LLMInferenceManager.__new__(LLMInferenceManager)
    manager.ollama = handler
    manager.llamafile = manager.llamacpp = manager.llamacpp_supervisor = None
    manager.logger = handler.logger
    await asyncio.to_thread(manager.cleanup_on_exit)
    await asyncio.to_thread(manager.cleanup_on_exit)
    assert (child.terminations, child.waits) == (1, 1)
    assert handler._serve_process is None and not handler._serve_stream_tasks


@pytest.mark.parametrize("operation", ["pull", "serve"])
async def test_cancel_during_spawn_adopts_and_reaps_late_child(process_setup, monkeypatch, operation):
    handler, child, _ = process_setup
    entered, release = asyncio.Event(), asyncio.Event()

    async def spawn(*args, **kwargs):
        entered.set()
        await release.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    start = handler.pull_model if operation == "pull" else handler.serve_model
    task = asyncio.create_task(start("tiny"))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (child.terminations, child.waits) == (1, 1)
    assert handler._serve_process is None and not handler._serve_stream_tasks


async def test_discovered_server_is_never_owned_or_stopped(process_setup, monkeypatch):
    handler, child, spawn = process_setup
    monkeypatch.setattr(ollama, "PSUTIL_AVAILABLE", True)
    listener = SimpleNamespace(status=ollama.psutil.CONN_LISTEN, laddr=SimpleNamespace(port=11434), pid=42)
    monkeypatch.setattr(ollama.psutil, "net_connections", lambda: [listener])
    monkeypatch.setattr(ollama.psutil, "Process", lambda pid: SimpleNamespace(name=lambda: "ollama"))
    assert (await handler.serve_model("tiny"))["status"] == "already_running"
    assert "No managed" in await handler.stop_server(pid=42)
    await asyncio.to_thread(handler.cleanup_on_exit)
    spawn.assert_not_awaited()
    assert child.terminations == 0


async def test_readiness_caller_cancellation_propagates(monkeypatch):
    entered = asyncio.Event()

    async def probe(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(http_utils, "afetch", probe)
    task = asyncio.create_task(ollama.wait_for_http_ready("http://localhost:11434"))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_real_child_drains_full_pipes_and_reaps_on_app_shutdown(tmp_path, monkeypatch):
    import sys

    from tldw_Server_API.app.services.shutdown_resource_cleanup import _shutdown_local_llm_manager

    handler = ollama.OllamaHandler(OllamaConfig(), {})
    monkeypatch.setattr(handler, "is_ollama_installed", AsyncMock(return_value=True))
    monkeypatch.setattr(ollama, "PSUTIL_AVAILABLE", False)
    ready = tmp_path / "ready"
    original_spawn = asyncio.create_subprocess_exec
    children = []

    async def spawn(*args, **kwargs):
        code = (
            "import sys, time; from pathlib import Path; "
            "sys.stdout.buffer.write(b'x' * 1048576); sys.stdout.flush(); "
            "sys.stderr.buffer.write(b'y' * 1048576); sys.stderr.flush(); "
            "Path(sys.argv[1]).touch(); time.sleep(30)"
        )
        child = await original_spawn(sys.executable, "-c", code, str(ready), **kwargs)
        children.append(child)
        return child

    async def probe(*args, **kwargs):
        async with asyncio.timeout(5):
            while not ready.exists():
                await asyncio.sleep(0.01)
        return True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(ollama, "wait_for_http_ready", probe)
    manager = LLMInferenceManager.__new__(LLMInferenceManager)
    manager.ollama = handler
    manager.llamafile = manager.llamacpp = manager.llamacpp_supervisor = None
    manager.logger = handler.logger
    app = SimpleNamespace(state=SimpleNamespace(llm_manager=manager))
    try:
        assert (await handler.serve_model("tiny"))["status"] == "started"
        assert len(handler._serve_stderr) <= 4096
        await _shutdown_local_llm_manager(app=app, guard_exceptions=(RuntimeError,), run_in_thread=asyncio.to_thread)
        assert children[0].returncode is not None
        assert handler._serve_process is None and not handler._serve_stream_tasks
    finally:
        for child in children:
            if child.returncode is None:
                child.kill()
                await child.communicate()


@pytest.mark.parametrize("reply", ["pull_error", "missing_twice", "redirect"])
async def test_mock_transport_keeps_recovery_bounded_on_selected_server(monkeypatch, reply):
    seen = []
    pull_timeouts = []

    def respond(request):
        seen.append(str(request.url))
        if request.url.path.endswith("/pull"):
            pull_timeouts.append(request.extensions.get("timeout"))
            if reply == "pull_error":
                return httpx.Response(200, json={"error": "failed"})
            if reply == "redirect":
                return httpx.Response(307, headers={"Location": "http://127.0.0.1:4444/other"})
            return httpx.Response(200, json={"status": "success"})
        return httpx.Response(404, json={"error": "model 'm' not found"})

    handler = ollama.OllamaHandler(OllamaConfig(), {})
    client = http_client.create_async_client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(ollama, "create_async_client", lambda: client)
    with pytest.raises(InferenceError) as exc_info:
        await handler.inference("m", "hello", host="example.com", port=12345)
    paths = ["generate", "pull", "generate"] if reply == "missing_twice" else ["generate", "pull"]
    assert seen == [f"http://example.com:12345/api/{path}" for path in paths]
    assert pull_timeouts and pull_timeouts[0]["read"] == 300
    if reply == "missing_twice":
        assert "Model not found" in str(exc_info.value)
        assert exc_info.value.__cause__ is None
    else:
        assert "Could not pull model 'm'" in str(exc_info.value)
        if reply == "redirect":
            assert "307" in str(exc_info.value.__cause__)
        else:
            assert "invalid or unsuccessful" in str(exc_info.value.__cause__)


async def test_shutdown_during_readiness_rejects_queued_start_and_reaps_once(process_setup, monkeypatch):
    handler, child, spawn = process_setup
    entered, ready = asyncio.Event(), asyncio.Event()

    async def probe(*args, **kwargs):
        entered.set()
        await ready.wait()
        return True

    monkeypatch.setattr(ollama, "wait_for_http_ready", probe)
    start = asyncio.create_task(handler.serve_model("tiny"))
    await asyncio.wait_for(entered.wait(), 1)
    queued = asyncio.create_task(handler.serve_model("tiny", port=4567))
    shutdown = handler.cleanup_on_exit()
    ready.set()
    await start
    with pytest.raises(ollama.ServerError, match="shutting down"):
        await queued
    await asyncio.wait_for(shutdown, 1)
    assert (child.terminations, child.waits) == (1, 1)
    spawn.assert_awaited_once()


async def test_pull_timeout_reaps_child(process_setup):
    handler, child, _ = process_setup
    with pytest.raises(ollama.ModelDownloadError, match="timed out"):
        await handler.pull_model("tiny", timeout=0.01)
    assert (child.terminations, child.waits) == (1, 1)


async def test_readiness_interval_cannot_outlast_deadline(monkeypatch):
    monkeypatch.setattr(http_utils, "create_async_client", lambda **kwargs: AsyncMock())
    probe = AsyncMock(return_value=httpx.Response(503))
    monkeypatch.setattr(http_utils, "afetch", probe)
    assert not await asyncio.wait_for(
        ollama.wait_for_http_ready("http://localhost:11434", timeout_total=0.06, interval=10), 0.5
    )
    assert [call.kwargs["url"] for call in probe.await_args_list] == [
        "http://localhost:11434/api/version", "http://localhost:11434/api/tags"
    ]
