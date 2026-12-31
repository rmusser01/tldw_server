"""Managed process lifecycle, launch configuration and snapshot ownership tests."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import LlamaCppProcessRunner
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppPortPolicy,
    LlamaCppProfile,
    LlamaCppRuntimeState,
)
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig

pytestmark = pytest.mark.unit
requires_posix_snapshots = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW"), reason="secure snapshots require POSIX confinement"
)


class FakeProcess:
    def __init__(self, pid: int, *, stdout: Any = None, stderr: Any = None):
        self.pid = pid
        self.returncode: int | None = None
        self.stdout = stdout
        self.stderr = stderr
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


class FakeStream:
    def __init__(self, chunks: list[bytes]):
        self.chunks = list(chunks)
        self.read_count = 0
        self.read_sizes: list[int] = []

    async def read(self, size: int) -> bytes:
        self.read_count += 1
        self.read_sizes.append(size)
        if self.chunks:
            return self.chunks.pop(0)
        return b""


def make_config(tmp_path: Path, *, log_output_file: Path | None = None, port_autoselect: bool = True) -> LlamaCppConfig:
    executable = tmp_path / "bin" / "llama-server"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    return LlamaCppConfig(
        executable_path=executable,
        models_dir=models_dir,
        default_host="127.0.0.1",
        default_port=8080,
        default_n_gpu_layers=0,
        default_ctx_size=2048,
        default_threads=None,
        port_autoselect=port_autoselect,
        port_probe_max=3,
        allowed_paths=[models_dir],
        readiness_timeout=0.1,
        stderr_read_timeout=0.1,
        log_output_file=log_output_file,
    )


def make_model(config: LlamaCppConfig, name: str = "model.gguf") -> Path:
    model_path = config.models_dir / name
    model_path.write_text("not really gguf", encoding="utf-8")
    return model_path


def test_runner_uses_shared_server_arg_renderer() -> None:
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_server_args import format_server_args

    assert runner_module.format_server_args is format_server_args


def profile(
    profile_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8181,
    port_policy: LlamaCppPortPolicy = LlamaCppPortPolicy.EXPLICIT,
    server_args: dict[str, Any] | None = None,
) -> LlamaCppProfile:
    return LlamaCppProfile(
        profile_id=profile_id,
        name=f"Profile {profile_id}",
        model_id=f"gguf:{profile_id}",
        model_path=f"/models/{profile_id}.gguf",
        host=host,
        port=port,
        port_policy=port_policy,
        server_args=server_args or {"ctx_size": 4096, "n_gpu_layers": 1, "threads": 4},
    )


def test_runner_reports_defined_before_first_start(tmp_path: Path):
    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="defined")

    runtime = runner.status()

    assert runtime.state == LlamaCppRuntimeState.DEFINED
    assert runtime.pid is None
    assert runtime.restart_count == 0
    assert runtime.warnings == []


@pytest.mark.parametrize("configured_timeout", [None, 2.0])
async def test_runner_permits_observed_cold_start_and_retains_explicit_short_timeout(
    tmp_path, monkeypatch, configured_timeout
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module

    values = make_config(tmp_path).model_dump()
    values.pop("readiness_timeout")
    if configured_timeout is not None:
        values["readiness_timeout"] = configured_timeout
    config = LlamaCppConfig(**values)
    runner = LlamaCppProcessRunner(config, "cold-start")
    child = FakeProcess(77777)

    async def spawn(*args, **kwargs):
        return child

    async def observed_readiness(*args, timeout_total, **kwargs):
        # Real C10 model became ready in58.903s; retain at least15s of the120s cap for cleanup.
        return 58.903 <= timeout_total <= 105

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", observed_readiness)
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    monkeypatch.setattr(runner, "_signal_managed_process_group", lambda *args: child.terminate())
    try:
        if configured_timeout is None:
            runtime = await runner.start(make_model(config), profile("cold-start"))
            assert runtime.state == LlamaCppRuntimeState.RUNNING  # nosec B101 -- observed cold readiness must fit the default budget.
        else:
            with pytest.raises(ServerError, match="failed to start or become ready"):
                await runner.start(make_model(config), profile("cold-start"))
    finally:
        await runner.stop()


@requires_posix_snapshots
def test_full_cache_changes_snapshot_identity_but_false_matches_omitted(tmp_path):
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_compatibility import (
        build_fingerprint,
        compare_fingerprints,
    )

    config = make_config(tmp_path)
    model = make_model(config, "arbitrary-text-model.gguf")
    runner = LlamaCppProcessRunner(config, profile_id="cache-options")
    identities = []
    for args in ({}, {"swa_full": False}, {"swa_full": True}):
        command = runner._build_command(config.executable_path, model, "127.0.0.1", 8181, args)
        identities.append(
            build_fingerprint(
                model=model, executable=config.executable_path, effective_options=command[7:], adapters=[]
            )
        )
    assert compare_fingerprints(identities[0], identities[1]) == []
    assert compare_fingerprints(identities[0], identities[2]) == ["effective_options_sha256"]


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "[::1]"])
@requires_posix_snapshots
async def test_snapshot_launch_generations_and_private_working_path(tmp_path, monkeypatch, host):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import SnapshotStore

    config = make_config(tmp_path)
    model = make_model(config)
    commands = []

    async def spawn(*args, **kwargs):
        commands.append(list(args))
        return FakeProcess(5000 + len(commands))

    async def ready(*args, **kwargs):
        return True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", ready)
    runner = LlamaCppProcessRunner(config, "one")
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    with SnapshotStore(tmp_path / "snapshots") as store:
        runner.snapshot_store = store
        enabled = profile("one", host=host).model_copy(update={"snapshots_enabled": True})
        first = await runner.start(model, enabled)
        assert first.launch_generation
        first_path = runner.snapshot_working
        assert commands[0][-3:] == ["--slots", "--slot-save-path", str(first_path)]
        assert str(first_path) not in runner.status().resolved_args
        await runner.stop()
        second = await runner.start(model, enabled)
        assert second.launch_generation != first.launch_generation
        assert runner.snapshot_working != first_path
        await runner.stop()


@pytest.mark.parametrize("failure", ["fingerprint", "logs", "spawn"])
@requires_posix_snapshots
async def test_failed_snapshot_restart_removes_only_unspawned_launch(tmp_path, monkeypatch, failure):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import SnapshotStore

    config = make_config(tmp_path)
    model = make_model(config)
    runner = LlamaCppProcessRunner(config, "one")
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)

    async def spawn(*args, **kwargs):
        return FakeProcess(5000)

    async def ready(*args, **kwargs):
        return True

    def fail(*args, **kwargs):
        raise ServerError("injected startup failure")

    async def fail_spawn(*args, **kwargs):
        fail()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", ready)
    with SnapshotStore(tmp_path / "snapshots") as store:
        runner.snapshot_store = store
        enabled = profile("one").model_copy(update={"snapshots_enabled": True})
        await runner.start(model, enabled)
        prior_path = runner.snapshot_working
        await runner.stop()
        if failure == "fingerprint":
            monkeypatch.setattr(module, "build_fingerprint", fail)
        elif failure == "logs":
            monkeypatch.setattr(runner, "_open_log_targets", fail)
        else:
            monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_spawn)
        with pytest.raises(ServerError, match="injected startup failure"):
            await runner.start(model, enabled)
        assert list(prior_path.parent.iterdir()) == [prior_path]


@requires_posix_snapshots
@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_snapshot_cleanup_still_closes_startup_log(tmp_path, monkeypatch, cancel):
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import (
        SnapshotStorageUnavailableError,
        SnapshotStore,
    )

    config = make_config(tmp_path, log_output_file=tmp_path / "runtime.log")
    model = make_model(config)
    runner = LlamaCppProcessRunner(config, "one")
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    root = tmp_path / "snapshots"
    handles = []
    entered, release = asyncio.Event(), asyncio.Event()

    async def fail_spawn(*args, **kwargs):
        handles.append(kwargs["stdout"])
        root.rename(tmp_path / "original-snapshots")
        root.mkdir()
        if cancel:
            entered.set()
            await release.wait()
        raise ServerError("injected spawn failure")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_spawn)
    with SnapshotStore(root) as store:
        runner.snapshot_store = store
        enabled = profile("one").model_copy(update={"snapshots_enabled": True})
        if cancel:
            task = asyncio.create_task(runner.start(model, enabled))
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel("injected spawn cancellation")
            release.set()
            with pytest.raises(asyncio.CancelledError, match="injected spawn cancellation") as raised:
                await task
            assert isinstance(raised.value.__cause__, SnapshotStorageUnavailableError)
        else:
            with pytest.raises(SnapshotStorageUnavailableError):
                await runner.start(model, enabled)
        assert handles[0].closed
        assert runner.status().state != LlamaCppRuntimeState.STARTING


@pytest.mark.parametrize("phase", ["directory", "fingerprint", "spawn", "readiness"])
@requires_posix_snapshots
async def test_snapshot_start_cancellation_keeps_only_child_owned_directory(tmp_path, monkeypatch, phase):
    import threading

    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import SnapshotStore

    config = make_config(tmp_path)
    model = make_model(config)
    runner = LlamaCppProcessRunner(config, "one")
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    entered = asyncio.Event()
    release_thread = threading.Event()
    release_spawn = asyncio.Event()
    loop = asyncio.get_running_loop()
    child = FakeProcess(5000)

    async def spawn(*args, **kwargs):
        if phase == "spawn":
            entered.set()
            await release_spawn.wait()
        return child

    async def ready(*args, **kwargs):
        if phase == "readiness":
            entered.set()
            await asyncio.Event().wait()
        return True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", ready)
    with SnapshotStore(tmp_path / "snapshots") as store:
        runner.snapshot_store = store
        original_directory = store.launch_directory
        original_fingerprint = module.build_fingerprint
        directories = []

        def directory(*args, **kwargs):
            result = original_directory(*args, **kwargs)
            directories.append(result)
            if phase == "directory" and len(directories) == 1:
                loop.call_soon_threadsafe(entered.set)
                assert release_thread.wait(5)
            return result

        def fingerprint(*args, **kwargs):
            result = original_fingerprint(*args, **kwargs)
            if phase == "fingerprint":
                loop.call_soon_threadsafe(entered.set)
                assert release_thread.wait(5)
            return result

        monkeypatch.setattr(store, "launch_directory", directory)
        monkeypatch.setattr(module, "build_fingerprint", fingerprint)
        enabled = profile("one").model_copy(update={"snapshots_enabled": True})
        task = asyncio.create_task(runner.start(model, enabled))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            release_thread.set()
            release_spawn.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            if phase in {"spawn", "readiness"}:
                assert directories[0].exists()
                # Retain the generation directory and reaped child for supervisor cleanup.
                assert runner.snapshot_process is child
                assert runner.status().pid is None
                assert child.returncode is not None
                await runner.stop()
            else:
                assert not directories[0].exists()
        finally:
            release_thread.set()
            release_spawn.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "::", "[::]", "192.168.1.10", "8.8.8.8", "2001:db8::1", "localhost", "example.com"]
)
@requires_posix_snapshots
async def test_snapshot_launch_rejects_non_loopback_before_spawn(tmp_path, monkeypatch, host):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import SnapshotStore

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, "one")
    commands = []

    async def spawn(*args, **kwargs):
        commands.append(args)
        return FakeProcess(5000)

    async def ready(*args, **kwargs):
        return True

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", ready)
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    with SnapshotStore(tmp_path / "snapshots") as store:
        runner.snapshot_store = store
        with pytest.raises(ServerError, match="loopback"):
            await runner.start(
                make_model(config), profile("one", host=host).model_copy(update={"snapshots_enabled": True})
            )
        assert commands == []


async def test_runner_and_api_import_without_fcntl(tmp_path):
    # A fresh interpreter catches the transitive import regression even when
    # this pytest process has already imported the POSIX snapshot store.
    script = """
import os
import sys
sys.modules['fcntl'] = None
os.environ.pop('TLDW_RECOVERY_DIR', None)
from pathlib import Path
from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import LlamaCppProcessRunner
from tldw_Server_API.app.api.v1.endpoints.llamacpp import router
from tldw_Server_API.app.core.Local_LLM.llamacpp_snapshot_store import SnapshotStore, SnapshotStorageUnavailableError
try:
    SnapshotStore(Path(sys.argv[1]))
except SnapshotStorageUnavailableError:
    assert not Path(sys.argv[1]).exists()
else:
    raise AssertionError('snapshot storage must reject missing platform confinement')

from tldw_Server_API.app.core import recovery_fence

assert recovery_fence.start_worker() is None
root = Path(sys.argv[1]).with_name("recovery")
os.environ["TLDW_RECOVERY_DIR"] = str(root)
controller = recovery_fence.Controller(root)
for operation in (lambda: controller.initialize(1), recovery_fence.start_worker, controller.state):
    try:
        operation()
    except recovery_fence.Refused:
        pass
    else:
        raise AssertionError("offline recovery requires a working file lock")
assert not root.exists()
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        str(tmp_path / "unsupported"),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    assert process.returncode == 0, (stdout + stderr).decode()


@pytest.mark.parametrize("ready", [True, False])
async def test_loading_process_is_not_running_or_admitted_to_chat(tmp_path, monkeypatch, ready):
    from tldw_Server_API.app.api.v1.endpoints import llamacpp as endpoint
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module
    from tldw_Server_API.app.core.Local_LLM.llamacpp_provider_service import ManagedServerNotRunningError

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, "loading")
    child = FakeProcess(77776)
    entered, release = asyncio.Event(), asyncio.Event()

    async def spawn(*args, **kwargs):
        return child

    async def readiness(*args, **kwargs):
        entered.set()
        await release.wait()
        return ready

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", readiness)
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    monkeypatch.setattr(runner, "_signal_managed_process_group", lambda *args: child.terminate())
    task = asyncio.create_task(runner.start(make_model(config), profile("loading")))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        loading = runner.status()
        assert loading.state == LlamaCppRuntimeState.STARTING  # nosec B101 -- verifies readiness admission.
        assert loading.pid == child.pid  # nosec B101 -- unready child remains owned and stoppable.
        assert loading.health == {"ready": False}  # nosec B101 -- no readiness inferred from liveness.
        with pytest.raises(ManagedServerNotRunningError):
            endpoint._runtime_base_url(loading)
    finally:
        release.set()
        result = (await asyncio.gather(task, return_exceptions=True))[0]
        await runner.stop()

    if ready:
        assert result.state == LlamaCppRuntimeState.RUNNING  # nosec B101 -- readiness permits running.
        assert result.health == {"ready": True}  # nosec B101 -- observed ready contract retained.
        assert endpoint._runtime_base_url(result) == "http://127.0.0.1:8181"  # nosec B101 -- exact Chat target.
    else:
        assert isinstance(result, ServerError)  # nosec B101 -- failed readiness must not succeed.
        assert child.terminated  # nosec B101 -- failed child is cleaned up through the owned runner.


async def test_failed_readiness_keeps_owned_child_stoppable(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as module

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, "one")
    child = FakeProcess(77777)

    async def spawn(*args, **kwargs):
        return child

    async def readiness(*args, **kwargs):
        raise ConnectionError("readiness transport failed")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "wait_for_http_ready", readiness)
    monkeypatch.setattr(runner, "_is_port_free", lambda *args: True)
    monkeypatch.setattr(runner, "_signal_managed_process_group", lambda *args: child.terminate())
    with pytest.raises(ServerError):
        await runner.start(make_model(config), profile("one"))
    await runner.stop()
    assert child.returncode is not None


@pytest.mark.parametrize("key", ["slot_save_path", "slot-save-path", "--slot-save-path", "slots", "no_slots"])
def test_snapshot_launch_rejects_user_control_of_owned_flags(tmp_path, key):
    from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import validate_profile_server_args

    config = make_config(tmp_path).model_copy(update={"allow_unvalidated_args": True})
    with pytest.raises(ServerError):
        validate_profile_server_args(config, profile("one", server_args={key: "outside"}))


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
async def test_runner_starts_two_profiles_on_distinct_ports_without_stopping_each_other(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    host: str,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    processes = [FakeProcess(1001), FakeProcess(1002)]
    commands: list[list[str]] = []

    async def fake_create_subprocess_exec(*command: str, **_kwargs: Any) -> FakeProcess:
        commands.append(list(command))
        return processes[len(commands) - 1]

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path)
    model_path = make_model(config)
    first = LlamaCppProcessRunner(config, profile_id="one")
    second = LlamaCppProcessRunner(config, profile_id="two")
    monkeypatch.setattr(first, "_is_port_free", lambda _host, _port: True)
    monkeypatch.setattr(second, "_is_port_free", lambda _host, _port: True)

    first_runtime = await first.start(model_path, profile=profile("one", port=8181, host=host))
    second_runtime = await second.start(model_path, profile=profile("two", port=8182))

    assert first_runtime.state == LlamaCppRuntimeState.RUNNING
    assert first_runtime.port == 8181
    assert first_runtime.endpoint == "http://127.0.0.1:8181"
    assert first_runtime.last_health_at is not None
    assert first_runtime.log_tail_available is False
    assert first_runtime.resolved_args == first_runtime.command
    assert second_runtime.port == 8182
    assert commands[0][commands[0].index("--port") + 1] == "8181"
    assert commands[0][commands[0].index("--host") + 1] == host
    assert commands[1][commands[1].index("--port") + 1] == "8182"

    stopped = await first.stop()

    assert stopped.state == LlamaCppRuntimeState.STOPPED
    assert processes[0].terminated is True
    assert processes[1].terminated is False
    assert second.status().state == LlamaCppRuntimeState.RUNNING


@pytest.mark.asyncio
async def test_runner_rejects_occupied_explicit_port_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    spawned = False

    async def fake_create_subprocess_exec(*_command: str, **_kwargs: Any) -> FakeProcess:
        nonlocal spawned
        spawned = True
        return FakeProcess(1005)

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    config = make_config(tmp_path)
    model_path = make_model(config)
    runner = LlamaCppProcessRunner(config, profile_id="occupied")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: False)

    with pytest.raises(ServerError, match="port 8181 is not available"):
        await runner.start(model_path, profile=profile("occupied", port=8181))

    assert spawned is False


@pytest.mark.asyncio
async def test_runner_autoselects_port_when_profile_policy_requests_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    commands: list[list[str]] = []

    async def fake_create_subprocess_exec(*command: str, **_kwargs: Any) -> FakeProcess:
        commands.append(list(command))
        return FakeProcess(1003)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path, port_autoselect=False)
    model_path = make_model(config)
    runner = LlamaCppProcessRunner(config, profile_id="auto")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, port: port == 8183)

    runtime = await runner.start(
        model_path, profile=profile("auto", port=8181, port_policy=LlamaCppPortPolicy.AUTOSELECT)
    )

    assert runtime.port == 8183
    assert commands[0][commands[0].index("--port") + 1] == "8183"


@pytest.mark.asyncio
async def test_runner_autoselect_raises_when_no_probe_port_is_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    config = make_config(tmp_path)
    model_path = make_model(config)
    runner = LlamaCppProcessRunner(config, profile_id="auto-full")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: False)

    with pytest.raises(ServerError, match="No available llama.cpp port"):
        await runner.start(
            model_path,
            profile=profile("auto-full", port=8181, port_policy=LlamaCppPortPolicy.AUTOSELECT),
        )


@pytest.mark.asyncio
async def test_runner_retains_failed_runtime_details_after_start_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    async def fake_create_subprocess_exec(*_command: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess(1006)

    async def fake_not_ready(*_args: Any, **_kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_not_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path)
    model_path = make_model(config)
    runner = LlamaCppProcessRunner(config, profile_id="failed")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)

    with pytest.raises(ServerError, match="failed to start"):
        await runner.start(model_path, profile=profile("failed", port=8181))

    runtime = runner.status()

    assert runtime.state == LlamaCppRuntimeState.FAILED
    assert runtime.port == 8181
    assert runtime.endpoint == "http://127.0.0.1:8181"
    assert runtime.model_path == str(model_path.resolve())
    assert runtime.command
    assert runtime.resolved_args == runtime.command
    assert runtime.last_error == "Llama.cpp server failed to start or become ready."


@pytest.mark.asyncio
async def test_runner_rejects_model_path_outside_allowed_paths(tmp_path: Path):
    config = make_config(tmp_path)
    outside_model = tmp_path / "outside" / "model.gguf"
    outside_model.parent.mkdir()
    outside_model.write_text("not really gguf", encoding="utf-8")
    runner = LlamaCppProcessRunner(config, profile_id="outside")

    with pytest.raises(ServerError, match="allowed directories"):
        await runner.start(outside_model, profile=profile("outside"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_args", "match"),
    [
        ({"model_draft": "OUTSIDE"}, "model_draft"),
        ({"lora_scaled": ["OUTSIDE", 0.5]}, "LoRA path"),
    ],
)
async def test_runner_rejects_path_bearing_args_outside_allowed_paths(
    tmp_path: Path,
    server_args: dict[str, Any],
    match: str,
):
    config = make_config(tmp_path)
    outside_model = tmp_path / "outside" / "model.gguf"
    outside_model.parent.mkdir()
    outside_model.write_text("not really gguf", encoding="utf-8")
    resolved_args = {
        key: [str(outside_model) if item == "OUTSIDE" else item for item in value]
        if isinstance(value, list)
        else str(outside_model)
        if value == "OUTSIDE"
        else value
        for key, value in server_args.items()
    }
    runner = LlamaCppProcessRunner(config, profile_id="arg-path")
    runner._is_port_free = lambda _host, _port: True

    with pytest.raises(ServerError, match=match):
        await runner.start(make_model(config), profile=profile("arg-path", server_args=resolved_args))


@pytest.mark.asyncio
async def test_runner_rejects_non_path_values_for_path_bearing_args(tmp_path: Path):
    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="bad-path-type")
    runner._is_port_free = lambda _host, _port: True

    with pytest.raises(ServerError, match="model_draft"):
        await runner.start(
            make_model(config),
            profile=profile("bad-path-type", server_args={"model_draft": {"not": "a path"}}),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field_name", "server_args", "match"),
    [
        ("default_ctx_size", {"n_gpu_layers": 0}, "ctx_size"),
        ("default_n_gpu_layers", {"ctx_size": 2048}, "n_gpu_layers"),
    ],
)
async def test_runner_rejects_missing_numeric_defaults_before_command_build(
    tmp_path: Path,
    field_name: str,
    server_args: dict[str, Any],
    match: str,
):
    config = make_config(tmp_path)
    setattr(config, field_name, None)
    runner = LlamaCppProcessRunner(config, profile_id="missing-default")
    runner._is_port_free = lambda _host, _port: True

    with pytest.raises(ServerError, match=match):
        await runner.start(make_model(config), profile=profile("missing-default", server_args=server_args))


@pytest.mark.asyncio
async def test_runner_accepts_existing_handler_server_arg_aliases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    commands: list[list[str]] = []

    async def fake_create_subprocess_exec(*command: str, **_kwargs: Any) -> FakeProcess:
        commands.append(list(command))
        return FakeProcess(1007)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="aliases")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)
    existing_aliases = {
        "rope_scaling": "yarn",
        "typical": 0.95,
        "dry_multiplier": 1.0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "cnv": True,
        "no_cnv": True,
        "in_prefix_bos": True,
        "r": "User:",
        "j": '{"type":"object"}',
    }

    await runner.start(make_model(config), profile=profile("aliases", server_args=existing_aliases))

    command = commands[0]
    assert "--rope-scaling" in command
    assert "--typical" in command
    assert "--dry-multiplier" in command
    assert "--conversation" in command
    assert "--no-conversation" in command
    assert "--in-prefix-bos" in command
    assert "-j" in command


@pytest.mark.asyncio
async def test_runner_filters_blank_optional_args_like_existing_handler(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    commands: list[list[str]] = []

    async def fake_create_subprocess_exec(*command: str, **_kwargs: Any) -> FakeProcess:
        commands.append(list(command))
        return FakeProcess(1009)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="blank-args")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)

    await runner.start(
        make_model(config),
        profile=profile(
            "blank-args",
            server_args={
                "ctx_size": "",
                "n_gpu_layers": None,
                "threads": "",
                "log_file": "",
            },
        ),
    )

    command = commands[0]
    assert command[command.index("-c") + 1] == "2048"
    assert command[command.index("-ngl") + 1] == "0"
    assert "-t" not in command
    assert "--log-file" not in command


@pytest.mark.asyncio
async def test_runner_drains_pipe_streams_when_no_log_file_is_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    stdout = FakeStream([b"x" * 2048])
    stderr = FakeStream([b"y" * 2048])

    async def fake_create_subprocess_exec(*_command: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess(1008, stdout=stdout, stderr=stderr)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="drain")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)

    await runner.start(make_model(config), profile=profile("drain"))
    await asyncio.sleep(0)

    assert stdout.read_count >= 2
    assert stderr.read_count >= 2
    assert stdout.read_sizes
    assert stderr.read_sizes
    assert max(stdout.read_sizes) <= 1024
    assert max(stderr.read_sizes) <= 1024

    await runner.stop()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group ownership")
@pytest.mark.parametrize("loop_backend", ["asyncio", "uvloop"])
def test_runner_spawns_owned_process_group_on_runtime_event_loop(tmp_path: Path, loop_backend: str):
    factory = asyncio.new_event_loop if loop_backend == "asyncio" else pytest.importorskip("uvloop").new_event_loop
    runner = LlamaCppProcessRunner(make_config(tmp_path), profile_id="real-owned-child")

    async def check_child():
        process = await runner._spawn(
            [sys.executable, "-c", "import os; print(os.getpid(), os.getpgrp(), os.getppid(), flush=True)"],
            stdout_target=asyncio.subprocess.PIPE,
            stderr_target=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=5)
            observed = (process.returncode, list(map(int, stdout.split())))
            assert observed == (0, [process.pid, process.pid, os.getpid()])  # nosec B101 -- the real child must lead its own group under both runtime loops.
        finally:
            if process.returncode is None:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=5)

    loop = factory()
    try:
        loop.run_until_complete(check_child())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


@pytest.mark.asyncio
async def test_runner_uses_owned_session_on_posix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    spawn_kwargs: dict[str, Any] = {}

    async def fake_create_subprocess_exec(*_command: str, **kwargs: Any) -> FakeProcess:
        spawn_kwargs.update(kwargs)
        return FakeProcess(1010)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Linux")

    config = make_config(tmp_path)
    runner = LlamaCppProcessRunner(config, profile_id="process-group")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)

    await runner.start(make_model(config), profile=profile("process-group"))

    assert spawn_kwargs["start_new_session"] is True  # nosec B101 -- POSIX child must own its session and group.
    assert "process_group" not in spawn_kwargs  # nosec B101 -- uvloop rejects this keyword.
    assert "preexec_fn" not in spawn_kwargs


@pytest.mark.asyncio
async def test_runner_tails_only_owned_log_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    async def fake_create_subprocess_exec(*_command: str, **_kwargs: Any) -> FakeProcess:
        return FakeProcess(1004)

    async def fake_ready(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", fake_ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")

    log_path = tmp_path / "llamacpp.log"
    config = make_config(tmp_path, log_output_file=log_path)
    model_path = make_model(config)
    runner = LlamaCppProcessRunner(config, profile_id="default")
    monkeypatch.setattr(runner, "_is_port_free", lambda _host, _port: True)

    await runner.start(model_path, profile=profile("default"))
    log_path.write_text("one\napi_key=secret-value\ntwo\n", encoding="utf-8")

    result = runner.tail_logs(2)

    assert result["lines"] == ["api_key=[REDACTED]", "two"]
    assert result["truncated"] is True

    await runner.stop()

    log_path.write_bytes(b"x" * (300 * 1024))
    bounded = runner.tail_logs(1)
    assert bounded["truncated"] is True
    assert len(bounded["lines"][0]) == 256 * 1024
    log_path.write_bytes(b"line\n" * 1001)
    assert len(runner.tail_logs(2000)["lines"]) == 1000
    log_path.unlink()
    assert runner.tail_logs(1)["warnings"] == ["Managed llama.cpp log file is unavailable."]


@pytest.mark.asyncio
async def test_named_log_tails_survive_concurrent_restarts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM import llamacpp_process_runner as runner_module

    base = tmp_path / "server.log"
    base.write_text("default\n", encoding="utf-8")
    config = make_config(tmp_path, log_output_file=base)
    model = make_model(config)
    profiles = [profile("first", port=8181), profile("second", port=8182)]
    runners = [LlamaCppProcessRunner(config, profile_id=p.profile_id) for p in profiles]

    async def spawn(*command: str, **kwargs: Any) -> FakeProcess:
        port = command[command.index("--port") + 1]
        assert kwargs["stderr"] is kwargs["stdout"]
        kwargs["stdout"].write(f"process {port}\n".encode())
        kwargs["stdout"].flush()
        return FakeProcess(int(port))

    async def ready(*args: Any, **kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(runner_module.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(runner_module, "wait_for_http_ready", ready)
    monkeypatch.setattr(runner_module.platform, "system", lambda: "Windows")
    for runner in runners:
        monkeypatch.setattr(runner, "_is_port_free", lambda host, port: True)
    for count in (1, 2):
        try:
            await asyncio.gather(*(r.start(model, p) for r, p in zip(runners, profiles, strict=True)))
            for runner, p in zip(runners, profiles, strict=True):
                assert runner.tail_logs(10)["lines"] == [f"process {p.port}"] * count
        finally:
            await asyncio.gather(*(r.stop() for r in runners))
    assert base.read_text(encoding="utf-8") == "default\n"


@pytest.mark.asyncio
async def test_legacy_and_managed_server_args(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM import handler_utils
    from tldw_Server_API.app.core.Local_LLM.LlamaCpp_Handler import LlamaCppHandler
    from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import validate_profile_server_args
    from tldw_Server_API.app.core.Local_LLM.llamacpp_server_args import PATH_ARG_KEYS, server_arg_formatters

    config = make_config(tmp_path)
    model = make_model(config)
    adapter = make_model(config, "adapter.gguf")
    legacy = LlamaCppHandler(config, {})
    runner = LlamaCppProcessRunner(config, profile_id="managed")
    monkeypatch.setattr(legacy, "_pick_port", lambda host, port: port)
    launches: list[list[str]] = []

    async def capture(command: list[str], *args: Any) -> None:
        launches.append(command)
        raise ServerError("captured command")

    monkeypatch.setattr(handler_utils, "spawn_owned", capture)
    args: dict[str, Any] = dict.fromkeys(server_arg_formatters(), 1)
    args.update(dict.fromkeys(PATH_ARG_KEYS, str(model)))
    args.update(swa_full=True, lora=[str(model), str(adapter)], lora_scaled=[str(adapter), 0.5])
    host, port = "127.0.0.2", 9090
    for extra in ({}, {"custom_flag": True, "custom_key": 2, "omit_flag": False}):
        config.allow_unvalidated_args = bool(extra)
        flags = {**args, **extra}
        validate_profile_server_args(config, profile("managed", server_args=flags))
        expected = runner._build_command(config.executable_path, model, host, port, flags)
        with pytest.raises(ServerError, match="captured command"):
            await legacy.start_server(model.name, dict(flags, host=host, port=port))
        assert launches.pop() == expected
        assert expected[3:7] == ["--host", host, "--port", str(port)]
        offset = expected.index("--lora")
        assert expected[offset : offset + 4] == ["--lora", str(model), "--lora", str(adapter)]
        if extra:
            assert expected[-3:] == ["--custom-flag", "--custom-key", "2"]
        with pytest.raises(ServerError, match="Reserved"):
            validate_profile_server_args(config, profile("managed", server_args={"host": host, "port": port}))

    config.allow_unvalidated_args = False
    outside = str(tmp_path / "outside.gguf")
    for invalid in (
        {"model_draft": outside},
        {"lora_scaled": [outside, 1]},
        {"lora": [str(adapter), outside]},
        {"custom_flag": True},
        {"lora_scaled": [str(adapter)]},
        {"lora_scaled": [None, 1]},
        {"model_draft": 3},
        {"batch_size": "invalid"},
        {"threads": "invalid"},
    ):
        with pytest.raises(ServerError) as managed_error:
            validate_profile_server_args(config, profile("managed", server_args=invalid))
        with pytest.raises(ServerError) as legacy_error:
            await legacy.start_server(model.name, invalid)
        assert str(legacy_error.value) == str(managed_error.value)
    assert not launches
