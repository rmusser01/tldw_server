"""Shutdown ownership at the server, standalone worker, and process boundaries."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess  # nosec B404 - isolated Python fixtures
import sys
import threading
import time
from contextlib import nullcontext, suppress
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import runtime_support as runtime


@pytest.fixture(autouse=True)
def _isolated_registry():
    runtime.reset_managed_process_registry()
    yield
    runtime.reset_managed_process_registry()


class _Process:
    """A cooperative handle that records whether cleanup runs on the event loop."""

    def __init__(self):
        self.signals = []
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.signals.append(("term", threading.get_ident()))
        self.returncode = 0

    def wait(self, timeout):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("ocr", timeout)
        return self.returncode


@pytest.mark.asyncio
async def test_post_worker_shutdown_reaps_only_owned_children_once_off_loop(monkeypatch):
    from tldw_Server_API.app.services import shutdown_post_worker_services as services

    processes = [_Process(), _Process()]
    owner_thread = threading.get_ident()
    for name, process in zip(("llamacpp", "chatllm"), processes, strict=True):
        runtime.register_managed_process(name, process)

    async def no_overrides():
        return None

    monkeypatch.setattr(services, "_shutdown_llm_provider_override_recovery", no_overrides)
    monkeypatch.setattr(services, "_close_cached_optional_workflows_db", lambda: None)
    with socket.socket() as remote:
        remote.bind(("127.0.0.1", 0))
        remote.listen()
        monkeypatch.setenv("LLAMACPP_OCR_MODE", "remote")
        monkeypatch.setenv("LLAMACPP_OCR_HOST", "127.0.0.1")
        monkeypatch.setenv("LLAMACPP_OCR_PORT", str(remote.getsockname()[1]))
        for _ in range(2):
            await services.run_shutdown_post_worker_non_worker_cleanup(
                guard_exceptions=(RuntimeError,),
                personalization_lifecycle_owned=True,
            )
        remote.setblocking(False)
        with pytest.raises(BlockingIOError):
            remote.accept()
        assert remote.getsockname()[1] > 0
    for process in processes:
        assert [action for action, _ in process.signals] == ["term"]
        assert process.signals[0][1] != owner_thread
    assert runtime.get_managed_process("llamacpp") is None
    assert runtime.get_managed_process("chatllm") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("heavy", [False, True])
async def test_standalone_worker_owns_shutdown_even_on_cancellation(monkeypatch, heavy):
    from tldw_Server_API.app.core.Moderation import gateway_hooks
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    process = _Process()
    loop_thread = threading.get_ident()
    registrations = []

    def register(*, worker: bool) -> None:
        registrations.append((worker, threading.get_ident() != loop_thread))

    async def run():
        assert registrations == [(True, True)]
        runtime.register_managed_process("llamacpp", process)
        raise asyncio.CancelledError

    monkeypatch.setattr(gateway_hooks, "register_moderation_gateway_hooks", register)
    monkeypatch.setattr(llm_provider_overrides, "standalone_llm_provider_overrides", nullcontext)
    monkeypatch.setattr(worker, "run_media_ingest_heavy_jobs_worker" if heavy else "run_media_ingest_jobs_worker", run)
    with pytest.raises(asyncio.CancelledError):
        await worker.main(heavy=heavy)
    assert process.returncode == 0


def _configure_managed(monkeypatch, backend):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import chatllm_ocr, llamacpp_ocr

    module = llamacpp_ocr if backend == "llamacpp" else chatllm_ocr
    prefix = backend.upper() + "_OCR_"
    for key, value in {
        "MODE": "managed",
        "ALLOW_MANAGED_START": "true",
        "PORT": "18091",
        "HOST": "127.0.0.1",
        "ARGV": '["ocr"]',
        "SERVER_BINARY": "ocr",
        "SERVER_ARGS_JSON": '["serve"]',
    }.items():
        monkeypatch.setenv(prefix + key, value)

    return module


@pytest.mark.parametrize("backend", ["llamacpp", "chatllm"])
@pytest.mark.parametrize("readiness", ["shutdown", "error"])
def test_starting_child_cannot_escape_ownership(monkeypatch, backend, readiness):
    module = _configure_managed(monkeypatch, backend)
    process = _Process()

    def probe(*_args):
        if readiness == "error":
            raise RuntimeError("probe failed")
        runtime.shutdown_managed_processes(timeout=0.1)
        return True

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(
        module, "_wait_for_managed_http_ready" if backend == "llamacpp" else "_wait_for_healthcheck", probe
    )
    with pytest.raises(RuntimeError, match="probe failed|shut down"):
        module._ensure_managed_runtime()
    assert [action for action, _ in process.signals] == ["term"]
    assert runtime.get_managed_process(backend) is None


def test_failed_termination_does_not_prevent_other_cleanup_or_lose_retry():
    class Resistant(_Process):
        def terminate(self):
            raise PermissionError("cannot terminate")

        def kill(self):
            raise PermissionError("cannot kill")

    failed, other = Resistant(), _Process()
    runtime.register_managed_process("llamacpp", failed)
    runtime.register_managed_process("chatllm", other)
    assert not runtime.shutdown_managed_processes(timeout=0.02)
    assert other.returncode == 0
    failed.terminate = lambda: setattr(failed, "returncode", 0)
    assert runtime.shutdown_managed_processes(timeout=0.1)
    assert failed.returncode == 0


# The descendant owns the listening socket and ignores TERM. In one case even the
# session leader has already gone by the time the application starts shutdown.
_LISTENER = """
import json, os, signal, socket, sys, time
from pathlib import Path

mode, path = sys.argv[1:]
if mode != "alone":
    if os.fork():
        if mode == "gone":
            sys.exit(0)
        if mode == "stalled":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(20)
        sys.exit(0)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    Path(path).write_text(json.dumps(listener.getsockname()))
    time.sleep(20)
"""


def _address(path: Path) -> tuple[str, int]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.exists() and path.stat().st_size:
            return tuple(json.loads(path.read_text()))
        time.sleep(0.01)
    raise AssertionError("listener did not start")


@pytest.mark.skipif(os.name != "posix", reason="TASK-15721.2041 isolated POSIX sessions and forked descendants")
@pytest.mark.parametrize("mode", ["alone", "graceful", "stalled", "gone"])
def test_shutdown_releases_private_endpoint_even_when_group_leader_exits(tmp_path, mode):
    path = tmp_path / "socket.json"
    process = subprocess.Popen(  # nosec B603 - fixed Python test fixture
        [sys.executable, "-I", "-c", _LISTENER, mode, str(path)],
        start_new_session=True,
    )
    try:
        runtime.register_managed_process("llamacpp", process)
        address = _address(path)
        if mode == "gone":
            assert process.wait(timeout=2) == 0
            assert not runtime.managed_process_running("llamacpp")
        started = time.monotonic()
        assert runtime.shutdown_managed_processes(timeout=0.5)
        assert time.monotonic() - started < 1.5
        assert process.returncode is not None
        with socket.socket() as replacement:
            replacement.bind(address)
            replacement.listen()
            assert replacement.getsockname() == address
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3)


def test_unisolated_child_is_never_signalled_as_a_group(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "killpg", lambda *args: calls.append(args), raising=False)
    process = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(10)"])  # nosec B603
    try:
        runtime.register_managed_process("chatllm", process)
        assert runtime.shutdown_managed_processes(timeout=0.25)
        assert calls == []
        assert process.poll() is not None
    finally:
        process.kill()
        process.wait(timeout=3)


@pytest.mark.skipif(os.name != "posix", reason="TASK-15721.2041 isolated session fixture")
def test_normal_interpreter_exit_releases_listener(tmp_path):
    path = tmp_path / "address"
    pid_path = tmp_path / "pid"
    program = """
from pathlib import Path
import subprocess, sys, time
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import runtime_support as runtime
listener, path, pid_path = sys.argv[1:]
process = subprocess.Popen([sys.executable, "-I", "-c", listener, "alone", path],
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
Path(pid_path).write_text(str(process.pid))
runtime.register_managed_process("chatllm", process)
deadline = time.monotonic() + 5
while not Path(path).exists() and time.monotonic() < deadline:
    time.sleep(0.01)
"""
    try:
        subprocess.run(  # nosec B603 - fixed Python fixture, no shell
            [sys.executable, "-c", program, _LISTENER, str(path), str(pid_path)],
            timeout=25,
            check=True,
            capture_output=True,
        )
        with socket.socket() as replacement:
            replacement.bind(_address(path))
            replacement.listen()
    finally:
        if pid_path.exists():
            with suppress(ProcessLookupError):
                os.killpg(int(pid_path.read_text()), signal.SIGKILL)


def test_replacing_an_owned_process_does_not_drop_the_old_handle():
    old, new = _Process(), _Process()
    runtime.register_managed_process("llamacpp", old)
    runtime.register_managed_process("llamacpp", new)
    assert old.returncode == 0
    assert runtime.get_managed_process("llamacpp") is new
    assert runtime.shutdown_managed_processes(timeout=0.1)
    assert new.returncode == 0


def test_shutdown_uses_one_grace_period_for_both_providers():
    events = []

    class Stalled(_Process):
        def terminate(self):
            events.append("term")

        def kill(self):
            events.append("kill")
            self.returncode = -1

    for backend in ("llamacpp", "chatllm"):
        runtime.register_managed_process(backend, Stalled())
    assert runtime.shutdown_managed_processes(timeout=0.05)
    assert events == ["term", "term", "kill", "kill"]


def test_process_spawn_racing_shutdown_is_retired_before_readiness(monkeypatch):
    process = _Process()

    def spawn(*args, **kwargs):
        runtime.shutdown_managed_processes(timeout=0.05)
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)
    with pytest.raises(RuntimeError, match="shut down"):
        runtime.start_managed_process(
            "chatllm",
            ["ocr"],
            host="127.0.0.1",
            port=8089,
            generation=runtime.managed_process_generation(),
            ready=lambda: pytest.fail("late probe"),
        )
    assert process.returncode == 0


@pytest.mark.skipif(os.name != "posix", reason="TASK-15721.2041 POSIX worker signal")
def test_standalone_worker_sigterm_drains_before_interpreter_exit(tmp_path):
    marker = tmp_path / "stopped"
    program = """
import asyncio, contextlib, os, signal, sys
from pathlib import Path
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import runtime_support as runtime
from tldw_Server_API.app.core.Moderation import gateway_hooks
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

class Process:
    returncode = None
    def poll(self):
        return self.returncode
    def terminate(self):
        self.returncode = 0
process = Process()
async def run():
    runtime.register_managed_process("llamacpp", process)
    os.kill(os.getpid(), signal.SIGTERM)
    await asyncio.sleep(2)
    raise AssertionError("worker was not cancelled")
gateway_hooks.register_moderation_gateway_hooks = lambda *, worker: None
llm_provider_overrides.standalone_llm_provider_overrides = contextlib.nullcontext
worker.run_media_ingest_jobs_worker = run
with contextlib.suppress(asyncio.CancelledError):
    asyncio.run(worker._run_cli(False))
Path(sys.argv[1]).write_text(str(process.returncode))
"""
    result = subprocess.run(  # nosec B603 - fixed isolated worker, no shell
        [sys.executable, "-c", program, str(marker)],
        timeout=35,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr[-600:]
    assert marker.read_text() == "0"


@pytest.mark.parametrize("backend", ["llamacpp", "chatllm"])
def test_shutdown_during_stale_reuse_probe_does_not_respawn(monkeypatch, backend):
    module = _configure_managed(monkeypatch, backend)
    process = _Process()
    runtime.register_managed_process(backend, process, host="127.0.0.1", port=18091)

    def probe(*_args):
        runtime.shutdown_managed_processes(timeout=0.05)
        return False

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("spawned after shutdown"))
    monkeypatch.setattr(
        module, "_wait_for_managed_http_ready" if backend == "llamacpp" else "_wait_for_healthcheck", probe
    )
    with pytest.raises(RuntimeError, match="shut down"):
        module._ensure_managed_runtime()
    assert process.returncode == 0


def test_child_registry_reset_forgets_parent_handles_without_signalling_them():
    """A forked worker must replace the inherited lock and own no parent processes."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import managed_processes

    registry = managed_processes._ProcessRegistry()
    inherited_lock = registry.lock
    process = _Process()
    registry.records["llamacpp"] = managed_processes.ManagedProcessRecord(process)
    registry.draining = True
    registry.generation = 4

    registry.reset_after_fork()

    assert registry.lock is not inherited_lock
    assert not registry.records
    assert not registry.draining
    assert registry.generation == 0
    assert not process.signals
