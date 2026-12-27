"""Docker terminal states require confirmed removal of the owned container."""

import io
import json
import os
import subprocess
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners import docker_runner as module


@pytest.fixture
def docker_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", "0")
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.setattr(module.DockerRunner, "_active_cid", {})
    monkeypatch.setattr(module.DockerRunner, "_egress_net", {})
    monkeypatch.setattr(module.DockerRunner, "_egress_label", {})
    for method in (
        "_resolve_cgroup_cpu_file_by_cid",
        "_read_cgroup_cpu_time_sec_by_cid",
        "_read_cgroup_mem_peak_mb_by_cid",
    ):
        monkeypatch.setattr(module.DockerRunner, method, staticmethod(lambda *_: None))
    monkeypatch.setattr(module.DockerRunner, "_get_mem_usage_mb", staticmethod(lambda *_: 0))
    monkeypatch.setattr(module.DockerRunner, "_get_cpu_time_sec", staticmethod(lambda *_: 0))
    monkeypatch.setattr(module.DockerRunner, "_docker_version", staticmethod(lambda: "test"))
    monkeypatch.setattr(module, "delete_rules_by_label", lambda *_: None)
    hub = Mock()
    hub.get_log_bytes.return_value = 0
    monkeypatch.setattr(module, "get_hub", lambda: hub)
    monkeypatch.setattr(
        module.subprocess,
        "Popen",
        lambda *_, **__: SimpleNamespace(
            stdout=io.BytesIO(),
            stderr=io.BytesIO(),
            wait=lambda **_: 0,
        ),
    )
    monkeypatch.setattr(
        module.subprocess,
        "check_output",
        lambda args, **_: "container-owned" if args[:2] == ["docker", "create"] else "sha256:image",
    )

    def configure(outcome: str, *, removal_fails: bool = True) -> None:
        def check_call(args, **kwargs):
            if args[:2] == ["docker", "start"] and outcome == "startup_timeout":
                raise subprocess.TimeoutExpired(args, 1)
            if args[:2] == ["docker", "start"] and outcome == "startup_error":
                raise subprocess.CalledProcessError(1, args)
            if args[:3] == ["docker", "rm", "-f"] and removal_fails:
                raise subprocess.CalledProcessError(1, args)
            if args[:2] == ["docker", "kill"]:
                raise subprocess.CalledProcessError(1, args)
            return 0

        def run(args, **kwargs):
            if args[:2] == ["docker", "wait"]:
                if outcome == "execution_timeout":
                    raise subprocess.TimeoutExpired(args, 1)
                if outcome == "wait_error":
                    raise OSError("daemon unavailable")
                if outcome == "wait_failed":
                    return SimpleNamespace(returncode=1, stdout="0", stderr="daemon unavailable")
                return SimpleNamespace(returncode=0, stdout="0", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(module.subprocess, "check_call", check_call)
        monkeypatch.setattr(module.subprocess, "run", run)

    return configure, hub


@pytest.mark.parametrize(
    "outcome",
    [
        "startup_timeout",
        "startup_error",
        "execution_timeout",
        "wait_error",
        "wait_failed",
        "completed",
    ],
)
def test_unconfirmed_docker_removal_preserves_active_ownership(docker_backend, outcome: str) -> None:
    configure, hub = docker_backend
    configure(outcome)

    status = module.DockerRunner().start_run(
        "uncertain",
        RunSpec(None, RuntimeType.docker, "image", ["true"]),
    )

    assert status.phase == RunPhase.running
    assert status.message == "backend_termination_unconfirmed"
    assert status.finished_at is None
    assert status.exit_code is None
    assert module.DockerRunner._active_cid["uncertain"] == "container-owned"
    assert not any(call.args[1] == "end" for call in hub.publish_event.call_args_list)


@pytest.mark.parametrize(
    "outcome, phase",
    [
        ("completed", RunPhase.completed),
        ("execution_timeout", RunPhase.timed_out),
        ("startup_timeout", RunPhase.timed_out),
        ("wait_failed", RunPhase.failed),
    ],
)
def test_confirmed_docker_removal_allows_terminal_state(docker_backend, outcome: str, phase: RunPhase) -> None:
    configure, hub = docker_backend
    configure(outcome, removal_fails=False)

    status = module.DockerRunner().start_run(
        "confirmed",
        RunSpec(None, RuntimeType.docker, "image", ["true"]),
    )

    assert status.phase == phase
    assert "confirmed" not in module.DockerRunner._active_cid
    assert any(call.args[1] == "end" for call in hub.publish_event.call_args_list)


def test_docker_allowlist_rejects_ipv6_network_before_user_execution(docker_backend, monkeypatch) -> None:
    configure, _hub = docker_backend
    configure("completed", removal_fails=False)
    monkeypatch.setenv("SANDBOX_EGRESS_ENFORCEMENT", "true")
    monkeypatch.setenv("SANDBOX_EGRESS_GRANULAR_ENFORCEMENT", "true")
    monkeypatch.setattr(
        module.subprocess,
        "check_output",
        lambda args, **_: (
            "container-owned"
            if args[:2] == ["docker", "create"]
            else json.dumps(
                {
                    "tldw_sbx_ipv6-review": {"IPAddress": "172.18.0.2", "GlobalIPv6Address": "fd00::2"},
                }
            )
        ),
    )

    with pytest.raises(RuntimeError, match="IPv6 allowlist enforcement is unsupported"):
        module.DockerRunner().start_run(
            "ipv6-review",
            RunSpec(None, RuntimeType.docker, "image", ["true"], network_policy="allowlist"),
        )


def test_docker_empty_egress_rules_cleanup_preserves_original_failure(docker_backend, monkeypatch) -> None:
    configure, _hub = docker_backend
    configure("completed", removal_fails=False)
    monkeypatch.setenv("SANDBOX_EGRESS_ENFORCEMENT", "true")
    monkeypatch.setenv("SANDBOX_EGRESS_GRANULAR_ENFORCEMENT", "true")
    monkeypatch.setattr(
        module.subprocess,
        "check_output",
        lambda args, **_: (
            "container-owned"
            if args[:2] == ["docker", "create"]
            else json.dumps(
                {
                    "tldw_sbx_empty-rules": {"IPAddress": "172.18.0.2"},
                }
            )
        ),
    )
    monkeypatch.setattr(module, "apply_egress_rules_atomic", lambda *_: [])
    removed = False

    def check_call(args, **kwargs):
        nonlocal removed
        if args[:3] == ["docker", "rm", "-f"]:
            if removed:
                raise subprocess.CalledProcessError(1, args)
            removed = True
        return 0

    monkeypatch.setattr(module.subprocess, "check_call", check_call)

    with pytest.raises(RuntimeError, match="no rules were installed"):
        module.DockerRunner().start_run(
            "empty-rules",
            RunSpec(None, RuntimeType.docker, "image", ["true"], network_policy="allowlist"),
        )


class _LogProcess:
    """A fake Docker CLI with two real pipes and independently controlled exit."""

    def __init__(self) -> None:
        stdout, self.out = os.pipe()
        stderr, self.err = os.pipe()
        self.stdout = os.fdopen(stdout, "rb")
        self.stderr = os.fdopen(stderr, "rb")
        self.exited = threading.Event()
        self.reaped = threading.Event()
        self.terminated = False
        self.killed = False

    def finish(self) -> None:
        if not self.exited.is_set():
            os.write(self.out, b"out-tail")
            os.write(self.err, b"err-tail")
            os.close(self.out)
            os.close(self.err)
            self.exited.set()

    def terminate(self) -> None:
        # Simulate a CLI which ignores graceful termination.
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.finish()

    def wait(self, timeout: float | None = None) -> int:
        if not self.exited.wait(timeout):
            raise subprocess.TimeoutExpired("docker logs", timeout)
        self.reaped.set()
        return 0

    def poll(self) -> int | None:
        return 0 if self.exited.is_set() else None


@pytest.mark.parametrize("outcome", ["exit", "stuck", "timeout", "cancel", "wait_error"])
def test_log_follower_drains_and_reaps_before_return(
    docker_backend, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Neither a quiet stream nor a stuck follower may hold up output or survive the run."""
    configure, hub = docker_backend
    configure("completed", removal_fails=False)
    process = _LogProcess()
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(module.DockerRunner, "_is_container_running", staticmethod(lambda _: False))
    received: dict[str, list[bytes]] = {"stdout": [], "stderr": []}
    readers: set[threading.Thread] = set()
    progress = threading.Condition()

    def record(stream: str, data: bytes) -> None:
        with progress:
            readers.add(threading.current_thread())
            received[stream].append(data)
            progress.notify_all()

    hub.publish_stdout.side_effect = lambda _, data, limit: record("stdout", data)
    hub.publish_stderr.side_effect = lambda _, data, limit: record("stderr", data)
    hub.get_log_bytes.side_effect = lambda _: sum(len(chunk) for chunks in received.values() for chunk in chunks)
    run_id = f"logs-{outcome}"
    cancel_observed = []
    killed_before_close = []
    check_call = module.subprocess.check_call

    def track_kill(args: list[str], **kwargs: object) -> int:
        if args[:2] == ["docker", "kill"]:
            killed_before_close.append(not process.terminated)
        return check_call(args, **kwargs)

    monkeypatch.setattr(module.subprocess, "check_call", track_kill)
    delivered_live = []

    def run(args, **kwargs):
        if args[:2] != ["docker", "wait"]:
            return SimpleNamespace(returncode=0)
        for stream, fd in (("stderr", process.err), ("stdout", process.out)):
            for count in range(1, 3):
                os.write(fd, b"x" * 1024)
                with progress:
                    delivered_live.append(
                        progress.wait_for(
                            lambda chunks=received[stream], size=count * 1024: sum(map(len, chunks)) == size,
                            timeout=2,
                        )
                    )
        if outcome == "exit":
            process.finish()
        elif outcome == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        elif outcome == "wait_error":
            raise OSError("daemon unavailable")
        elif outcome == "cancel":
            cancel_observed.append(module.DockerRunner.cancel_run(run_id) and process.reaped.is_set())
        return SimpleNamespace(returncode=0, stdout="0")

    monkeypatch.setattr(module.subprocess, "run", run)
    try:
        runner = module.DockerRunner()
        spec = RunSpec(None, RuntimeType.docker, "image", ["true"])
        if outcome == "wait_error":
            with pytest.raises(RuntimeError, match="docker wait failed"):
                runner.start_run(run_id, spec)
        else:
            status = runner.start_run(run_id, spec)
            assert status.resource_usage["log_bytes"] == 4096 + len(b"out-tailerr-tail")
        assert delivered_live == [True] * 4
        assert process.reaped.is_set()
        assert process.stdout.closed and process.stderr.closed
        assert readers and not any(reader.is_alive() for reader in readers)
        assert b"".join(received["stdout"]) == b"x" * 2048 + b"out-tail"
        assert b"".join(received["stderr"]) == b"x" * 2048 + b"err-tail"
        if outcome == "cancel":
            assert cancel_observed == [True]
        if outcome == "timeout":
            assert killed_before_close == [True]
        if outcome != "exit":
            assert process.terminated and process.killed
    finally:
        process.finish()
