"""Exercise startup ownership with real launcher logic and an offline child."""
import asyncio
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Local_LLM import http_utils
from tldw_Server_API.app.core.Local_LLM.LlamaCpp_Handler import LlamaCppHandler
from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import LlamaCppProcessRunner
from tldw_Server_API.app.core.Local_LLM.Llamafile_Handler import LlamafileHandler
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamafileConfig
from tldw_Server_API.tests.LLM_Local.test_llamacpp_process_runner import (
    FakeProcess,
    FakeStream,
    make_config,
    make_model,
    profile,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture(params=["managed", "llamacpp", "llamafile"])
def launcher(request, tmp_path, monkeypatch):
    monkeypatch.setattr(LlamaCppHandler, "_setup_signal_handlers", lambda self: None)
    monkeypatch.setattr(LlamafileHandler, "_setup_signal_handlers", lambda self: None)
    config = make_config(tmp_path)
    model = make_model(config)
    if request.param == "managed":
        owner = LlamaCppProcessRunner(config, "one")
        start = partial(owner.start, model, profile("one"))
        stop = owner.stop
    elif request.param == "llamacpp":
        owner = LlamaCppHandler(config, global_app_config={})
        start = partial(owner.start_server, model.name, server_args={"port": 8181})
        stop = owner.stop_server
    else:
        settings = LlamafileConfig(llamafile_dir=tmp_path, models_dir=config.models_dir)
        owner = LlamafileHandler(settings, global_app_config={})
        monkeypatch.setattr(owner, "download_latest_llamafile_executable", AsyncMock(return_value=config.executable_path))
        start = partial(owner.start_server, model.name, server_args={"port": 8181})
        stop = partial(owner.stop_server, port=8181)
    monkeypatch.setattr(owner, "_is_port_free", lambda *args: True)
    # Every signal targets our double. Never look up host process groups in a test.
    monkeypatch.setattr(owner, "_signal_managed_process_group", lambda proc, sig: proc.terminate())
    children = []
    spawn_entered = asyncio.Event()
    spawn_release = asyncio.Event()
    spawn_release.set()

    async def spawn(*args, **kwargs):
        child = FakeProcess(
            100 + len(children),
            # Emit more than a typical OS pipe can hold before the HTTP probe completes.
            stdout=FakeStream([b"o" * 1024] * 128) if kwargs["stdout"] == asyncio.subprocess.PIPE else None,
            stderr=FakeStream([b"e" * 1024] * 128 + [b"final diagnostic"])
            if kwargs["stderr"] == asyncio.subprocess.PIPE else None,
        )
        child.wait = AsyncMock(wraps=child.wait)
        children.append(child)
        spawn_entered.set()
        await spawn_release.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return SimpleNamespace(
        owner=owner, start=start, stop=stop, children=children,
        spawn_entered=spawn_entered, spawn_release=spawn_release,
    )


@pytest.mark.parametrize("outcome", ["cancel", "probe_error", "not_ready", "ready"])
async def test_launch_drains_before_probe_and_reaps_interrupted_children(launcher, monkeypatch, outcome):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def probe(*args, **kwargs):
        entered.set()
        await release.wait()
        if outcome == "probe_error":
            raise RuntimeError("injected readiness failure")
        return outcome != "not_ready"

    monkeypatch.setattr(http_utils, "wait_for_http_ready", probe)
    task = asyncio.create_task(launcher.start())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        child, = launcher.children
        # Give scheduled pipe readers a turn while the readiness probe is still blocked.
        await asyncio.sleep(0)
        drained_at_probe = not child.stdout.chunks and not child.stderr.chunks
        if outcome == "cancel":
            task.cancel()
        release.set()
        if outcome == "ready":
            await task
            assert child.returncode is None
            await launcher.stop()
        elif outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(ServerError) as exc:
                await task
            if outcome == "probe_error":
                assert "injected readiness failure" in str(exc.value)
            elif not isinstance(launcher.owner, LlamaCppProcessRunner):
                assert str(exc.value).endswith("final diagnostic")
                assert len(str(exc.value)) < 4200
        assert drained_at_probe
        assert child.returncode is not None
        if isinstance(launcher.owner, LlamaCppProcessRunner):
            runtime = launcher.owner.status()
            assert runtime.state.value == ("failed" if outcome in {"probe_error", "not_ready"} else "stopped")
            assert runtime.health == {"ready": False}
        child.wait.assert_awaited_once()
        monkeypatch.setattr(http_utils, "wait_for_http_ready", AsyncMock(return_value=True))
        await launcher.start()
        replacement = launcher.children[-1]
        assert replacement is not child and replacement.returncode is None
        await launcher.stop()
        replacement.wait.assert_awaited_once()
        child.wait.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await launcher.stop()


async def test_cancelled_spawn_reaps_child_once_after_creation_finishes(launcher, monkeypatch):
    launcher.spawn_release.clear()
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(http_utils, "wait_for_http_ready", probe)
    task = asyncio.create_task(launcher.start())
    try:
        await asyncio.wait_for(launcher.spawn_entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        launcher.spawn_release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        child, = launcher.children
        assert child.returncode is not None
        child.wait.assert_awaited_once()
        probe.assert_not_awaited()
    finally:
        launcher.spawn_release.set()
        await asyncio.gather(task, return_exceptions=True)
        await launcher.stop()


async def test_failed_start_remains_stoppable_if_termination_fails(launcher, monkeypatch):
    original_stop = launcher.owner._terminate_process
    monkeypatch.setattr(launcher.owner, "_terminate_process", AsyncMock(side_effect=OSError("cannot signal")))
    probe_failure = RuntimeError("readiness failed first")
    monkeypatch.setattr(http_utils, "wait_for_http_ready", AsyncMock(side_effect=probe_failure))
    try:
        with pytest.raises(ServerError, match="readiness failed first") as raised:
            await launcher.start()
        assert raised.value.__cause__ is probe_failure
        child, = launcher.children
        assert child.returncode is None
        if isinstance(launcher.owner, LlamaCppProcessRunner):
            runtime = launcher.owner.status()
            assert runtime.state.value == "failed" and runtime.pid == child.pid
            assert runtime.health == {"ready": False}
    finally:
        monkeypatch.setattr(launcher.owner, "_terminate_process", original_stop)
        await launcher.stop()
    child.wait.assert_awaited_once()


@pytest.mark.parametrize("launcher", ["managed"], indirect=True)
async def test_pause_retries_failed_start_before_hiding_runtime(launcher, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import JsonLlamaCppProfileStore
    from tldw_Server_API.app.core.Local_LLM.llamacpp_supervisor_service import LlamaCppSupervisor

    owner = launcher.owner
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Local_LLM.llamacpp_inventory_service._read_saved_config",
        lambda: {"models_dir": str(owner.models_dir), "allowed_paths": [str(owner.models_dir)]},
    )
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one").model_copy(update={"model_id": None, "model_path": str(owner.models_dir / "model.gguf")}))
    supervisor = LlamaCppSupervisor(config=owner.config, store=store, runner_factory=lambda *args: owner)
    monkeypatch.setattr(http_utils, "wait_for_http_ready", AsyncMock(side_effect=RuntimeError("probe failed")))
    original_stop = owner._terminate_process
    monkeypatch.setattr(owner, "_terminate_process", AsyncMock(side_effect=OSError("cannot signal")))
    try:
        with pytest.raises(ServerError, match="probe failed"):
            await supervisor.start_profile("one")
        child, = launcher.children
        with pytest.raises(OSError, match="cannot signal"):
            await supervisor.pause_profile("one")
        assert supervisor.get_runtime("one").pid == child.pid
        assert store.get("one").enabled
        monkeypatch.setattr(owner, "_terminate_process", original_stop)
        assert (await supervisor.pause_profile("one")).state.value == "paused"
        assert not store.get("one").enabled
        assert child.returncode is not None
        child.wait.assert_awaited_once()
    finally:
        monkeypatch.setattr(owner, "_terminate_process", original_stop)
        await launcher.stop()


async def test_explicit_stop_finishes_both_pipe_readers(launcher, monkeypatch):
    entered = set()
    finished = set()
    blocked = asyncio.Event()

    async def read(stream, size):
        entered.add(stream)
        try:
            await blocked.wait()
        finally:
            finished.add(stream)

    async def probe(*args, **kwargs):
        await asyncio.sleep(0)
        return len(entered) == 2

    monkeypatch.setattr(FakeStream, "read", read)
    monkeypatch.setattr(http_utils, "wait_for_http_ready", probe)
    await launcher.start()
    try:
        await launcher.stop()
        assert finished == entered
    finally:
        blocked.set()
        await launcher.stop()


@pytest.mark.parametrize("launcher", ["managed", "llamacpp"], indirect=True)
@pytest.mark.parametrize("outcome", ["cancel", "probe_error", "not_ready", "ready"])
async def test_startup_log_lifetime(launcher, monkeypatch, tmp_path, outcome):
    class CountedLog(BytesIO):
        closes = 0

        def close(self):
            self.closes += 1
            super().close()

    log = CountedLog()
    path = tmp_path / "server.log"
    if isinstance(launcher.owner, LlamaCppProcessRunner):
        monkeypatch.setattr(launcher.owner, "_open_log_targets", lambda: (log, log, log, path))
    else:
        launcher.owner.config.log_output_file = path
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Local_LLM.LlamaCpp_Handler.open", lambda *args: log, raising=False
        )

    async def probe(*args, **kwargs):
        assert not log.closed
        if outcome == "cancel":
            raise asyncio.CancelledError()
        if outcome == "probe_error":
            raise RuntimeError("readiness failed")
        return outcome == "ready"

    monkeypatch.setattr(http_utils, "wait_for_http_ready", probe)
    try:
        if outcome == "ready":
            await launcher.start()
            assert not log.closed
        elif outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await launcher.start()
            assert log.closed
        else:
            with pytest.raises(ServerError):
                await launcher.start()
            assert log.closed
    finally:
        await launcher.stop()
    assert log.closes == 1
