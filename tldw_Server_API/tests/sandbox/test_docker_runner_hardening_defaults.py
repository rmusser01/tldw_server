from __future__ import annotations

import os
import stat
import subprocess
import traceback
from pathlib import Path

import pytest

import tldw_Server_API.app.core.Sandbox.runners.docker_runner as docker_module
from tldw_Server_API.app.core.Sandbox.models import RunSpec, RuntimeType, TrustLevel
from tldw_Server_API.app.core.Sandbox.runners.docker_runner import DockerRunner


class _StopAfterCreate(Exception):
    """Sentinel used to stop DockerRunner after docker create is assembled."""

    pass


class _FakeLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.debug_messages: list[str] = []

    def info(self, message: str, *args: object, **kwargs: object) -> None:
        self.info_messages.append(message.format(*args, **kwargs))

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        self.warning_messages.append(message.format(*args, **kwargs))

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        self.debug_messages.append(message.format(*args, **kwargs))


def _capture_docker_create_command(monkeypatch: pytest.MonkeyPatch, spec: RunSpec) -> list[str]:
    """Return the docker create command without starting a real container."""
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)
    recorded_cmds: list[list[str]] = []

    def _fake_check_output(cmd, text: bool = False, timeout: int | None = None, *, stderr: int | None = None) -> str:
        cmd_list = list(cmd)
        recorded_cmds.append(cmd_list)
        if cmd_list[:3] == ["docker", "version", "--format"]:
            return "24.0.0"
        if cmd_list[:2] == ["docker", "create"]:
            raise _StopAfterCreate()
        raise AssertionError(f"Unexpected check_output call before docker create: {cmd_list!r}")

    monkeypatch.setattr("subprocess.check_output", _fake_check_output)
    runner = DockerRunner()
    with pytest.raises(_StopAfterCreate):
        runner.start_run(run_id="rid-hardening-1234", spec=spec)
    create_cmd = next((cmd for cmd in recorded_cmds if cmd[:2] == ["docker", "create"]), [])
    if not create_cmd:
        pytest.fail(f"docker create command not captured: {recorded_cmds!r}")
    return create_cmd


@pytest.mark.parametrize(
    ("trust", "admin_pids", "admin_workspace", "admin_nofile", "pids", "workspace", "nofile"),
    [
        (TrustLevel.untrusted, 1000, 1000, 10000, 64, 64, 256),
        (TrustLevel.trusted, 32, 16, 128, 32, 16, 128),
        (TrustLevel.standard, -1, 0, -1, 256, 256, 1024),
    ],
)
def test_docker_create_clamps_resources_to_profile_and_positive_admin_limits(
    monkeypatch: pytest.MonkeyPatch,
    trust: TrustLevel,
    admin_pids: int,
    admin_workspace: int,
    admin_nofile: int,
    pids: int,
    workspace: int,
    nofile: int,
) -> None:
    monkeypatch.setattr(docker_module.app_settings, "SANDBOX_PIDS_LIMIT", admin_pids)
    monkeypatch.setattr(docker_module.app_settings, "SANDBOX_WORKSPACE_CAP_MB", admin_workspace)
    monkeypatch.setattr(docker_module.app_settings, "SANDBOX_ULIMIT_NOFILE", admin_nofile)
    spec = RunSpec(None, RuntimeType.docker, "image", ["true"], trust_level=trust)

    command = _capture_docker_create_command(monkeypatch, spec)

    assert command[command.index("--pids-limit") + 1] == str(pids)
    assert f"nofile={nofile}:{nofile}" in command
    assert any(value.startswith("/workspace:") and f"size={workspace}m" in value for value in command)


def test_docker_create_bounds_daemon_log_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_module.app_settings, "SANDBOX_MAX_LOG_BYTES", 12345)
    command = _capture_docker_create_command(
        monkeypatch, RunSpec(None, RuntimeType.docker, "image", ["true"])
    )

    assert command[command.index("--log-driver") + 1] == "local"
    assert "max-size=12345" in command
    assert "max-file=1" in command


def test_docker_rejects_mutable_workspace_bind_without_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)
    monkeypatch.setenv("SANDBOX_DOCKER_BIND_WORKSPACE", "true")

    with pytest.raises(RuntimeError, match="workspace_bind_quota_unsupported"):
        DockerRunner().start_run(
            "unbounded-workspace", RunSpec(None, RuntimeType.docker, "image", ["true"]), str(tmp_path)
        )


@pytest.mark.unit
def test_docker_runner_fails_closed_when_configured_security_opt_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured seccomp/AppArmor hardening should not be silently removed."""
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)
    monkeypatch.setenv("SANDBOX_DOCKER_SECCOMP", "/tmp/tldw-test-seccomp.json")
    create_attempts: list[list[str]] = []

    def _fake_check_output(cmd, text: bool = False, timeout: int | None = None, *, stderr: int | None = None) -> str:
        del text, timeout
        cmd_list = list(cmd)
        if cmd_list[:3] == ["docker", "version", "--format"]:
            return "24.0.0"
        if cmd_list[:2] == ["docker", "create"]:
            create_attempts.append(cmd_list)
            if len(create_attempts) == 1:
                raise subprocess.CalledProcessError(125, cmd_list)
            raise AssertionError("docker create retried without required security options")
        raise AssertionError(f"Unexpected check_output call: {cmd_list!r}")

    monkeypatch.setattr("subprocess.check_output", _fake_check_output)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
    )

    with pytest.raises(RuntimeError, match="docker create failed"):
        DockerRunner().start_run(run_id="rid-seccomp-fail", spec=spec)

    assert len(create_attempts) == 1
    assert "seccomp=/tmp/tldw-test-seccomp.json" in create_attempts[0]


@pytest.mark.unit
def test_docker_runner_redacts_env_values_from_logged_create_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Docker command logging should not expose user-provided environment values."""
    fake_logger = _FakeLogger()
    monkeypatch.setattr(docker_module, "logger", fake_logger)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        env={"API_TOKEN": "secret-token-value"},
    )

    _capture_docker_create_command(monkeypatch, spec)

    logged = "\n".join(fake_logger.info_messages)
    assert "secret-token-value" not in logged
    assert "API_TOKEN" not in logged
    assert "rid-hardening-1234" in logged


@pytest.mark.unit
def test_docker_runner_redacts_env_values_from_start_debug_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """The early RunSpec debug log should not print env values."""
    fake_logger = _FakeLogger()
    monkeypatch.setattr(docker_module, "logger", fake_logger)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        env={"API_TOKEN": "secret-token-value"},
    )

    _capture_docker_create_command(monkeypatch, spec)

    logged = "\n".join(fake_logger.debug_messages)
    assert "secret-token-value" not in logged


@pytest.mark.unit
def test_docker_runner_redacts_env_values_from_create_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Docker create failures should not leak env values through exception strings."""
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)
    create_attempts: list[list[str]] = []

    def _fake_check_output(cmd, text: bool = False, timeout: int | None = None, *, stderr: int | None = None) -> str:
        del text, timeout
        cmd_list = list(cmd)
        if cmd_list[:3] == ["docker", "version", "--format"]:
            return "24.0.0"
        if cmd_list[:2] == ["docker", "create"]:
            create_attempts.append(cmd_list)
            raise subprocess.CalledProcessError(125, cmd_list)
        raise AssertionError(f"Unexpected check_output call: {cmd_list!r}")

    monkeypatch.setattr("subprocess.check_output", _fake_check_output)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        env={"API_TOKEN": "secret-token-value"},
    )

    with pytest.raises(RuntimeError) as exc_info:
        DockerRunner().start_run(run_id="rid-create-failure-redaction", spec=spec)

    message = str(exc_info.value)
    assert create_attempts
    assert "secret-token-value" not in message
    assert "API_TOKEN" not in message
    assert "exit 125" in message
    assert "secret-token-value" not in "".join(traceback.format_exception(exc_info.value))


@pytest.mark.unit
def test_docker_create_keeps_private_inputs_out_of_service_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise staging, the actual create argv and a Docker failure with private inputs."""
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)
    monkeypatch.setenv("SANDBOX_DOCKER_BIND_WORKSPACE", "false")
    monkeypatch.setenv("SANDBOX_DOCKER_SECCOMP", "/private/profile-marker.json")
    log = _FakeLogger()
    monkeypatch.setattr(docker_module, "logger", log)
    source = tmp_path / "workspace-marker"
    source.mkdir()
    (source / "input-marker").symlink_to(source / "absent")
    spec = RunSpec(
        None,
        RuntimeType.docker,
        "registry-marker/image",
        ["printf", "%s", "argument-marker with spaces"],
        env={"KEY_MARKER": "value-marker"},
    )
    calls: list[list[str]] = []
    sinks: list[object] = []

    def fail_create(cmd: list[str], **options: object) -> str:
        if cmd[:2] == ["docker", "version"]:
            return "24.0.0"
        calls.append(cmd)
        sinks.append(options.get("stderr"))
        raise subprocess.CalledProcessError(125, cmd, stderr="stderr-marker")

    monkeypatch.setattr(subprocess, "check_output", fail_create)
    with pytest.raises(RuntimeError, match="docker create failed") as error:
        DockerRunner().start_run("job-123", spec, str(source))

    (argv,) = calls
    assert argv[:2] == ["docker", "create"]
    assert argv[argv.index("-e") + 1] == "KEY_MARKER=value-marker"
    assert argv[-4:-1] == ["registry-marker/image", "sh", "-lc"]
    assert argv[-1].endswith("exec printf %s 'argument-marker with spaces'")
    assert "seccomp=/private/profile-marker.json" in argv
    mount = _staged_mount_source(argv)
    assert mount and not Path(mount).exists()
    messages = "\n".join(log.debug_messages + log.info_messages + log.warning_messages)
    diagnostics = messages + "".join(traceback.format_exception(error.value))
    assert "stage=create run_id=job-123" in messages
    assert "image_ref_sha256=" in messages and "pids_limit=" in messages
    assert "Skipping symlinked" in messages
    assert "exit 125" in str(error.value)
    assert "KEY_MARKER" not in diagnostics and "-marker" not in diagnostics
    assert mount not in diagnostics
    assert sinks == [subprocess.DEVNULL]


def _staged_mount_source(create_cmd: list[str]) -> str:
    """Extract the host source path for the read-only staged input mount."""
    staged_mount = next(
        (
            create_cmd[idx + 1]
            for idx, token in enumerate(create_cmd[:-1])
            if token == "--mount" and "dst=/tldw-staged-workspace" in create_cmd[idx + 1]
        ),
        "",
    )
    if not staged_mount:
        pytest.fail(f"Expected staged input mount, got: {create_cmd!r}")
    src_part = next((part for part in staged_mount.split(",") if part.startswith("src=")), "")
    if not src_part:
        pytest.fail(f"Expected staged input mount src, got: {staged_mount!r}")
    return src_part.removeprefix("src=")


def _capture_staged_input_dir(monkeypatch, spec: RunSpec, session_workspace: str | None = None) -> str:
    """Return the staged input directory while DockerRunner is still preparing create."""
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.delenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", raising=False)

    def _fake_check_output(cmd, text: bool = False, timeout: int | None = None, *, stderr: int | None = None) -> str:
        cmd_list = list(cmd)
        if cmd_list[:3] == ["docker", "version", "--format"]:
            return "24.0.0"
        if cmd_list[:2] == ["docker", "create"]:
            staged_src = _staged_mount_source(cmd_list)
            raise _StopAfterCreate(staged_src)
        raise AssertionError(f"Unexpected check_output call before docker create: {cmd_list!r}")

    monkeypatch.setattr("subprocess.check_output", _fake_check_output)
    runner = DockerRunner()
    with pytest.raises(_StopAfterCreate) as exc_info:
        runner.start_run(run_id="rid-staged-inputs-1234", spec=spec, session_workspace=session_workspace)
    return str(exc_info.value)


@pytest.mark.unit
def test_docker_runner_defaults_to_non_root_uid_gid_and_read_only_rootfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default hardened Docker runs should use non-root uid/gid and read-only rootfs."""
    monkeypatch.delenv("SANDBOX_DOCKER_DEFAULT_UID", raising=False)
    monkeypatch.delenv("SANDBOX_DOCKER_DEFAULT_GID", raising=False)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
    )
    create_cmd = _capture_docker_create_command(monkeypatch, spec)
    if "--read-only" not in create_cmd:
        pytest.fail(f"Expected --read-only in docker create cmd: {create_cmd!r}")
    if "--user" not in create_cmd:
        pytest.fail(f"Expected --user in docker create cmd: {create_cmd!r}")
    user_idx = create_cmd.index("--user")
    if create_cmd[user_idx + 1] != "1000:1000":
        pytest.fail(f"Expected --user 1000:1000, got {create_cmd[user_idx + 1]!r}")


@pytest.mark.unit
def test_docker_runner_bind_mounts_staged_workspace_for_inline_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inline files should be staged via read-only mount while /workspace stays tmpfs."""
    monkeypatch.delenv("SANDBOX_DOCKER_BIND_WORKSPACE", raising=False)
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "/workspace/hello.py"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        files_inline=[("hello.py", b"print('ok')\n")],
    )

    create_cmd = _capture_docker_create_command(monkeypatch, spec)

    staged_mounts = [
        create_cmd[idx + 1]
        for idx, token in enumerate(create_cmd[:-1])
        if token == "--mount" and "dst=/tldw-staged-workspace" in create_cmd[idx + 1]
    ]
    workspace_tmpfs = [
        create_cmd[idx + 1]
        for idx, token in enumerate(create_cmd[:-1])
        if token == "--tmpfs" and create_cmd[idx + 1].startswith("/workspace:")
    ]
    if not staged_mounts:
        pytest.fail(f"Expected read-only staged input mount, got: {create_cmd!r}")
    if "readonly" not in staged_mounts[0]:
        pytest.fail(f"Expected staged input mount to be readonly, got: {staged_mounts[0]!r}")
    if not workspace_tmpfs:
        pytest.fail(f"Expected hardened /workspace tmpfs to remain, got: {create_cmd!r}")
    shell_cmd = create_cmd[-1]
    if "/tldw-staged-workspace/." not in shell_cmd:
        pytest.fail(f"Expected shell prelude to copy staged inputs, got: {shell_cmd!r}")
    if "cp -a" in shell_cmd:
        pytest.fail(f"Expected staged copy not to preserve host ownership, got: {shell_cmd!r}")


@pytest.mark.unit
def test_docker_runner_skips_symlinked_session_workspace_inputs(monkeypatch, tmp_path: Path) -> None:
    """Session workspace staging should not copy symlinked files outside the workspace."""
    outside_file = tmp_path.parent / "outside-workspace.txt"
    outside_file.write_text("outside\n", encoding="utf-8")
    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    (workspace_dir / "safe.txt").write_text("safe\n", encoding="utf-8")
    try:
        os.symlink(outside_file, workspace_dir / "escaped.txt")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
    )

    staged_src = _capture_staged_input_dir(monkeypatch, spec, session_workspace=str(workspace_dir))

    if not os.path.exists(os.path.join(staged_src, "safe.txt")):
        pytest.fail(f"Expected safe file to be staged under {staged_src!r}")
    if os.path.exists(os.path.join(staged_src, "escaped.txt")):
        pytest.fail(f"Expected symlinked file to be skipped under {staged_src!r}")


@pytest.mark.unit
def test_docker_runner_normalizes_staged_input_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inline staged files and parent directories should stay readable under restrictive umask."""
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "/workspace/nested/deep/hello.py"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        files_inline=[("nested/deep/hello.py", b"print('ok')\n")],
    )

    previous_umask = os.umask(0o077)
    try:
        staged_src = _capture_staged_input_dir(monkeypatch, spec)
    finally:
        os.umask(previous_umask)
    nested_dir_mode = stat.S_IMODE(os.stat(os.path.join(staged_src, "nested")).st_mode)
    deep_dir_mode = stat.S_IMODE(os.stat(os.path.join(staged_src, "nested", "deep")).st_mode)
    file_mode = stat.S_IMODE(os.stat(os.path.join(staged_src, "nested", "deep", "hello.py")).st_mode)

    if not nested_dir_mode & stat.S_IROTH or not nested_dir_mode & stat.S_IXOTH:
        pytest.fail(f"Expected staged dirs to be world-readable/executable, got {oct(nested_dir_mode)}")
    if not deep_dir_mode & stat.S_IROTH or not deep_dir_mode & stat.S_IXOTH:
        pytest.fail(f"Expected staged dirs to be world-readable/executable, got {oct(deep_dir_mode)}")
    if not file_mode & stat.S_IROTH:
        pytest.fail(f"Expected staged inline files to be world-readable, got {oct(file_mode)}")


@pytest.mark.unit
def test_docker_runner_uses_configured_non_root_uid_gid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configured Docker uid/gid should override hardened non-root defaults."""
    monkeypatch.setenv("SANDBOX_DOCKER_DEFAULT_UID", "2001")
    monkeypatch.setenv("SANDBOX_DOCKER_DEFAULT_GID", "3002")
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["python", "-c", "print('ok')"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
    )
    create_cmd = _capture_docker_create_command(monkeypatch, spec)
    if "--user" not in create_cmd:
        pytest.fail(f"Expected --user in docker create cmd: {create_cmd!r}")
    user_idx = create_cmd.index("--user")
    if create_cmd[user_idx + 1] != "2001:3002":
        pytest.fail(f"Expected --user 2001:3002, got {create_cmd[user_idx + 1]!r}")


@pytest.mark.unit
def test_docker_runner_adds_ssh_caps_for_acp_internal_ssh_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """ACP internal SSH mappings should receive the minimal OpenSSH capability set."""
    spec = RunSpec(
        session_id=None,
        runtime=RuntimeType.docker,
        base_image="python:3.11-slim",
        command=["/usr/local/bin/tldw-acp-entrypoint"],
        timeout_sec=5,
        network_policy="deny_all",
        run_as_root=False,
        read_only_root=True,
        env={"ACP_SSH_PORT": "2222"},
        port_mappings=[{"host_ip": "127.0.0.1", "host_port": 4567, "container_port": 2222}],
    )
    create_cmd = _capture_docker_create_command(monkeypatch, spec)
    if "-p" not in create_cmd:
        pytest.fail(f"Expected -p port mapping in docker create cmd: {create_cmd!r}")
    if "127.0.0.1:4567:2222" not in create_cmd:
        pytest.fail(f"Expected ACP SSH mapping 127.0.0.1:4567:2222, got: {create_cmd!r}")
    required_caps = {"SYS_CHROOT", "SETUID", "SETGID"}
    present_caps: set[str] = set()
    for idx, token in enumerate(create_cmd):
        if token.startswith("--cap") and token.endswith("add") and idx + 1 < len(create_cmd):
            present_caps.add(create_cmd[idx + 1])
    if not required_caps.issubset(present_caps):
        pytest.fail(f"Expected SSH cap-add set {required_caps!r}, got {present_caps!r}")
