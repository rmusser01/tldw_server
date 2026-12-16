from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tldw_Server_API.app.core.Sandbox.runners.firecracker_runner as firecracker_module
import tldw_Server_API.app.core.Sandbox.runners.lima_runner as lima_module
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners.firecracker_runner import FirecrackerRunner
from tldw_Server_API.app.core.Sandbox.runners.lima_runner import LimaRunner

_requires_posix_shell = pytest.mark.skipif(
    os.name == "nt",
    reason="entry scripts run inside Linux VMs; the local contract runner requires a POSIX shell",
)


def _spec(runtime: RuntimeType, *, network_policy: str | None = "deny_all") -> RunSpec:
    return RunSpec(
        session_id=None,
        runtime=runtime,
        base_image=None,
        command=["/bin/echo", "unused"],
        network_policy=network_policy,
        timeout_sec=5,
    )


def _run_entry_script_with_local_workspace(workspace: Path) -> subprocess.CompletedProcess[str]:
    entry = workspace / "entry.sh"
    local_entry = workspace / "entry.local.sh"
    script = entry.read_text(encoding="utf-8").replace("/workspace", str(workspace))
    script = script.replace("date +%s%3N 2>/dev/null || date +%s", "date +%s")
    local_entry.write_text(script, encoding="utf-8")
    local_entry.chmod(0o700)
    return subprocess.run(
        ["/bin/sh", str(local_entry)],
        cwd=str(workspace),
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def _source_env_file(workspace: Path) -> str:
    probe = workspace / "source-env.sh"
    probe.write_text(
        "#!/bin/sh\n"
        "set -e\n"
        ". ./.env\n"
        "printf '%s' \"$SAFE_VALUE\" > sourced-value.txt\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["/bin/sh", str(probe)],
        cwd=str(workspace),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"env file failed to source: stdout={result.stdout!r} stderr={result.stderr!r}")
    return (workspace / "sourced-value.txt").read_text(encoding="utf-8")


@_requires_posix_shell
def test_lima_entry_script_writes_status_for_nonzero_user_command(tmp_path: Path) -> None:
    LimaRunner._write_entry_script(str(tmp_path), ["false"])

    result = _run_entry_script_with_local_workspace(tmp_path)

    assert result.returncode == 1
    status = json.loads((tmp_path / ".sandbox_status.json").read_text(encoding="utf-8"))
    assert status["exit_code"] == 1
    assert status["reason"] == "exit"


@_requires_posix_shell
def test_firecracker_entry_script_writes_status_for_nonzero_user_command(tmp_path: Path) -> None:
    firecracker_module._write_entry_script(str(tmp_path), ["false"])

    result = _run_entry_script_with_local_workspace(tmp_path)

    assert result.returncode == 1
    status = json.loads((tmp_path / ".sandbox_status.json").read_text(encoding="utf-8"))
    assert status["exit_code"] == 1
    assert status["reason"] == "exit"


@_requires_posix_shell
def test_lima_env_file_quotes_values_and_rejects_invalid_keys(tmp_path: Path) -> None:
    marker = tmp_path / "env-injection-created"
    raw_value = f"ok'; touch {marker}; echo '"
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        LimaRunner._write_env_file(str(tmp_path), {"SAFE_VALUE": "ok", "BAD-NAME": "bad"})
    assert not (tmp_path / ".env").exists()

    LimaRunner._write_env_file(str(tmp_path), {"SAFE_VALUE": raw_value})
    assert _source_env_file(tmp_path) == raw_value
    assert not marker.exists()


@_requires_posix_shell
def test_firecracker_env_file_quotes_values_and_rejects_invalid_keys(tmp_path: Path) -> None:
    marker = tmp_path / "env-injection-created"
    raw_value = f"ok'; touch {marker}; echo '"
    with pytest.raises(ValueError, match="Invalid environment variable name"):
        firecracker_module._write_env_file(str(tmp_path), {"SAFE_VALUE": "ok", "BAD-NAME": "bad"})
    assert not (tmp_path / ".env").exists()

    firecracker_module._write_env_file(str(tmp_path), {"SAFE_VALUE": raw_value})
    assert _source_env_file(tmp_path) == raw_value
    assert not marker.exists()


@_requires_posix_shell
@pytest.mark.parametrize("runtime", [RuntimeType.firecracker, RuntimeType.lima])
def test_guest_entry_preserves_argv_and_env(tmp_path: Path, runtime: RuntimeType) -> None:
    args = ["two words", "O'Brien", 'the "first" draft', "café 東京", "", "line one\nline two"]
    env = {"REPORT_TITLE": "O'Brien’s café 東京", "EMPTY": "", "NOTES": "line one\nline two", "start_ms": "early"}
    probe = (
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], [os.environ[k] for k in ('REPORT_TITLE', 'EMPTY', 'NOTES', 'start_ms')]]))\n"
        "sys.exit(7)"
    )
    command = [sys.executable, "-I", "-c", probe, *args]
    if runtime == RuntimeType.firecracker:
        firecracker_module._write_env_file(str(tmp_path), env)
        firecracker_module._write_entry_script(str(tmp_path), command)
    else:
        LimaRunner._write_env_file(str(tmp_path), env)
        LimaRunner._write_entry_script(str(tmp_path), command)

    result = _run_entry_script_with_local_workspace(tmp_path)

    assert result.returncode == 7
    assert json.loads((tmp_path / "run.log").read_text(encoding="utf-8")) == [
        args,
        [env["REPORT_TITLE"], "", "line one line two", "early"],
    ]
    status = json.loads((tmp_path / ".sandbox_status.json").read_text(encoding="utf-8"))
    assert status["exit_code"] == 7
    assert status["reason"] == "exit"


@pytest.mark.parametrize("runtime", [RuntimeType.firecracker, RuntimeType.lima])
@pytest.mark.parametrize("key", ["", " NAME ", "3NAME", "BAD-NAME"])
def test_guest_rejects_invalid_env_before_dispatch(
    monkeypatch: pytest.MonkeyPatch, runtime: RuntimeType, key: str
) -> None:
    spec = _spec(runtime)
    spec.env = {key: "unused"}
    monkeypatch.setenv(f"TLDW_SANDBOX_{runtime.value.upper()}_FAKE_EXEC", "1")
    runner = FirecrackerRunner() if runtime == RuntimeType.firecracker else LimaRunner()
    monkeypatch.setattr(runner, "_run_fake", lambda *_: pytest.fail("unexpected dispatch"))

    with pytest.raises(ValueError, match="Invalid environment variable name"):
        runner.start_run("invalid-env", spec)


@_requires_posix_shell
def test_firecracker_entry_script_exports_env_to_user_command(tmp_path: Path) -> None:
    firecracker_module._write_env_file(str(tmp_path), {"SAFE_VALUE": "visible-in-child"})
    firecracker_module._write_entry_script(str(tmp_path), ["/usr/bin/env"])

    result = _run_entry_script_with_local_workspace(tmp_path)

    assert result.returncode == 0
    assert "SAFE_VALUE=visible-in-child" in (tmp_path / "run.log").read_text(encoding="utf-8")


@_requires_posix_shell
def test_lima_entry_script_exports_env_to_user_command(tmp_path: Path) -> None:
    LimaRunner._write_env_file(str(tmp_path), {"SAFE_VALUE": "visible-in-child"})
    LimaRunner._write_entry_script(str(tmp_path), ["/usr/bin/env"])

    result = _run_entry_script_with_local_workspace(tmp_path)

    assert result.returncode == 0
    assert "SAFE_VALUE=visible-in-child" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_host_versions_use_resolved_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tools = tmp_path / "Host Tools"
    monkeypatch.delenv("TLDW_SANDBOX_FIRECRACKER_VERSION", raising=False)
    monkeypatch.delenv("TLDW_SANDBOX_LIMA_VERSION", raising=False)
    monkeypatch.setenv("SANDBOX_FC_BIN", "custom-fc")
    monkeypatch.setattr(lima_module.shutil, "which", lambda name: str(tools / name))

    def version(args: list[str], **kwargs: object) -> str:
        assert args == [str(tools / "custom-fc"), "--version"]
        assert kwargs["timeout"] == 2
        return "Firecracker v1.6.0\n"

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args == [str(tools / "limactl"), "version"]
        assert kwargs["timeout"] == 5
        assert kwargs["check"] is True
        return subprocess.CompletedProcess(args, 0, "limactl version 0.20.0\n", "")

    monkeypatch.setattr(subprocess, "check_output", version)
    monkeypatch.setattr(subprocess, "run", run)
    assert firecracker_module.firecracker_version() == "1.6.0"
    assert lima_module.lima_version() == "0.20.0"


def test_lima_guest_timeout_preserves_status(monkeypatch: pytest.MonkeyPatch) -> None:
    limactl = os.path.abspath("Host Tools/limactl")
    monkeypatch.setattr(lima_module.shutil, "which", lambda name: limactl if name == "limactl" else None)

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args[0] == limactl
        if args[1] == "shell":
            assert kwargs["timeout"] == 5
            raise subprocess.TimeoutExpired(args, 5)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setenv("TLDW_SANDBOX_LIMA_VERSION", "test-version")
    monkeypatch.setattr(lima_module.subprocess, "run", fake_run)
    status = LimaRunner()._run_real("run-lima-timeout", _spec(RuntimeType.lima))

    assert status.phase == RunPhase.timed_out
    assert status.exit_code is None
    assert status.message == "execution_timeout"


def test_lima_real_run_cleans_run_dir_when_setup_fails_after_workspace_create(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "lima-run"

    def _mkdtemp(prefix: str) -> str:
        if prefix != "tldw_lima_":
            pytest.fail(f"unexpected Lima temp prefix: {prefix}")
        run_dir.mkdir()
        return str(run_dir)

    monkeypatch.setattr(lima_module.tempfile, "mkdtemp", _mkdtemp)

    with pytest.raises(RuntimeError, match="strict_allowlist_not_supported"):
        LimaRunner()._run_real(
            "run-lima-cleanup",
            _spec(RuntimeType.lima, network_policy="allowlist"),
        )

    if run_dir.exists():
        pytest.fail("LimaRunner should remove the run directory on setup failure")


def test_lima_real_run_cleans_run_dir_when_setup_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "lima-interrupted-run"

    def _mkdtemp(prefix: str) -> str:
        if prefix != "tldw_lima_":
            pytest.fail(f"unexpected Lima temp prefix: {prefix}")
        run_dir.mkdir()
        return str(run_dir)

    def _interrupt_entry_script(workspace: str, command: list[str]) -> None:
        del workspace, command
        raise KeyboardInterrupt

    monkeypatch.setattr(lima_module.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(LimaRunner, "_write_entry_script", staticmethod(_interrupt_entry_script))

    with pytest.raises(KeyboardInterrupt):
        LimaRunner()._run_real("run-lima-interrupted", _spec(RuntimeType.lima))

    if run_dir.exists():
        pytest.fail("LimaRunner should remove the run directory on setup interruption")


def test_firecracker_real_run_cleans_run_dir_when_setup_fails_after_workspace_create(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "firecracker-run"
    kernel = tmp_path / "vmlinux"
    rootfs = tmp_path / "rootfs.ext4"
    kernel.write_bytes(b"kernel")
    rootfs.write_bytes(b"rootfs")

    def _mkdtemp(prefix: str) -> str:
        if prefix != "tldw_fc_":
            pytest.fail(f"unexpected Firecracker temp prefix: {prefix}")
        run_dir.mkdir()
        return str(run_dir)

    def _fail_write_env_file(workspace: str, env: dict[str, str]) -> None:
        del workspace, env
        raise RuntimeError("env write failed")

    monkeypatch.setenv("SANDBOX_FC_KERNEL_PATH", str(kernel))
    monkeypatch.setenv("SANDBOX_FC_ROOTFS_PATH", str(rootfs))
    monkeypatch.setattr(firecracker_module.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(firecracker_module, "_write_env_file", _fail_write_env_file)

    with pytest.raises(RuntimeError, match="env write failed"):
        FirecrackerRunner()._run_real(
            "run-firecracker-cleanup",
            _spec(RuntimeType.firecracker),
        )

    if run_dir.exists():
        pytest.fail("FirecrackerRunner should remove the run directory on setup failure")


def test_firecracker_real_run_waits_for_spawned_processes_on_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    kernel = tmp_path / "vmlinux"
    rootfs = tmp_path / "rootfs.ext4"
    kernel.write_bytes(b"kernel")
    rootfs.write_bytes(b"rootfs")
    processes: list[_FakeProcess] = []

    def _fake_popen(args: list[str], **kwargs: object) -> _FakeProcess:
        proc = _FakeProcess()
        processes.append(proc)
        if "--api-sock" in args:
            assert args[0] == str(tmp_path / "Host Tools" / "custom-fc")
            cwd = kwargs.get("cwd")
            if not isinstance(cwd, str):
                pytest.fail("Firecracker Popen should receive a string cwd")
            (Path(cwd) / "fc.sock").touch()
        return proc

    def _fail_api_request(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("api configure failed")

    monkeypatch.setenv("SANDBOX_FC_KERNEL_PATH", str(kernel))
    monkeypatch.setenv("SANDBOX_FC_ROOTFS_PATH", str(rootfs))
    monkeypatch.setattr(firecracker_module.shutil, "which", lambda name: str(tmp_path / "Host Tools" / name))
    monkeypatch.setenv("SANDBOX_FC_BIN", "custom-fc")
    monkeypatch.setenv("SANDBOX_FC_VIRTIOFSD", "custom-vfs")
    monkeypatch.setattr(firecracker_module.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(firecracker_module, "_fc_api_request", _fail_api_request)

    with pytest.raises(RuntimeError, match="api configure failed"):
        FirecrackerRunner()._run_real("run-firecracker-proc-cleanup", _spec(RuntimeType.firecracker))

    if len(processes) != 1:
        pytest.fail(f"expected one Firecracker process, got {len(processes)}")
    if processes[0].terminate_calls != 1:
        pytest.fail("Firecracker process should be terminated on setup failure")
    if processes[0].wait_calls == 0:
        pytest.fail("Firecracker process should be waited after terminate")


def test_firecracker_real_run_logs_status_parse_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    kernel = tmp_path / "vmlinux"
    rootfs = tmp_path / "rootfs.ext4"
    kernel.write_bytes(b"kernel")
    rootfs.write_bytes(b"rootfs")
    warnings: list[str] = []

    class _Logger:
        def warning(self, message: str, *args: object, **kwargs: object) -> None:
            del args, kwargs
            warnings.append(message)

    def _fake_popen(args: list[str], **kwargs: object) -> _FakeProcess:
        proc = _FakeProcess()
        if "--api-sock" in args:
            assert args[0] == str(tmp_path / "Host Tools" / "custom-fc")
            cwd = kwargs.get("cwd")
            if not isinstance(cwd, str):
                pytest.fail("Firecracker Popen should receive a string cwd")
            (Path(cwd) / "fc.sock").touch()
        if "--socket-path" in args:
            assert args[0] == str(tmp_path / "Host Tools" / "custom-vfs")
            source_arg = next((arg for arg in args if arg.startswith("source=")), None)
            if source_arg is None:
                pytest.fail("virtiofsd Popen should receive a source mount option")
            workspace = Path(source_arg.removeprefix("source="))
            (workspace / ".sandbox_status.json").write_text("{not-json", encoding="utf-8")
        return proc

    monkeypatch.setenv("SANDBOX_FC_KERNEL_PATH", str(kernel))
    monkeypatch.setenv("SANDBOX_FC_ROOTFS_PATH", str(rootfs))
    monkeypatch.setenv("TLDW_SANDBOX_FIRECRACKER_VERSION", "test-version")
    monkeypatch.setattr(firecracker_module.shutil, "which", lambda name: str(tmp_path / "Host Tools" / name))
    monkeypatch.setenv("SANDBOX_FC_BIN", "custom-fc")
    monkeypatch.setenv("SANDBOX_FC_VIRTIOFSD", "custom-vfs")
    monkeypatch.setattr(firecracker_module.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(firecracker_module, "_fc_api_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(firecracker_module, "logger", _Logger(), raising=False)

    status = FirecrackerRunner()._run_real("run-firecracker-status-parse", _spec(RuntimeType.firecracker))

    assert status.phase == RunPhase.timed_out
    assert status.exit_code is None
    assert status.message == "execution_timeout"

    if not warnings:
        pytest.fail("Firecracker status parse failures should be logged")
    if "status" not in warnings[0]:
        pytest.fail(f"expected status parse context in warning, got: {warnings[0]}")


class _FakeProcess:
    def __init__(self) -> None:
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.wait_calls += 1
        return 0
