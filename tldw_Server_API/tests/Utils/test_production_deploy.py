from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import Helper_Scripts.Deployment.production_artifacts as production_artifacts
import Helper_Scripts.Deployment.production_deploy as production_deploy
import pytest
from Helper_Scripts.Deployment.production_artifacts import (
    ArtifactRecord,
    DeploymentManifest,
    load_verified_manifest,
    sha256_file,
    verify_tar_archive,
    write_manifest,
)
from Helper_Scripts.Deployment.production_deploy import (
    CommandResult,
    DeploymentConfig,
    DeploymentError,
    deploy,
    rollback,
)
from Helper_Scripts.Deployment.production_preflight import PreflightIssue, PreflightReport

_RUNNING_CONTAINER_ID = "a" * 64
_native_posix_owner_only_supported = production_artifacts.posix_owner_only_supported


def _assert_owner_only_posix_mode(path: Path) -> None:
    """Check mode bits only where they represent the production contract."""

    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.fixture(autouse=True)
def _simulate_posix_artifact_permissions_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise orchestration on Windows without claiming its ACLs are POSIX modes."""

    if os.name != "posix":
        monkeypatch.setattr(production_artifacts, "posix_owner_only_supported", lambda: True)
        monkeypatch.setattr(os, "fchmod", lambda descriptor, mode: None, raising=False)
        # Embedded restore scripts execute in Linux containers, independently
        # of the orchestration host's ownership APIs.
        monkeypatch.setattr(os, "chown", lambda path, uid, gid, **kwargs: None, raising=False)


def test_native_artifact_capability_requires_posix_fchmod() -> None:
    assert _native_posix_owner_only_supported() is (
        os.name == "posix" and callable(getattr(os, "fchmod", None))
    )


def test_unsupported_host_rejects_deployment_before_runner_or_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    runner = RecordingRunner()
    monkeypatch.setattr(production_artifacts, "posix_owner_only_supported", lambda: False)

    with pytest.raises(DeploymentError, match="POSIX"):
        deploy(config, runner=runner)

    assert runner.calls == []
    assert not tuple(config.backup_dir.iterdir())


def test_unsupported_host_rejects_rollback_before_manifest_read_or_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    manifest_path = tmp_path / "missing-manifest.json"
    runner = RecordingRunner()
    monkeypatch.setattr(production_artifacts, "posix_owner_only_supported", lambda: False)

    with pytest.raises(DeploymentError, match="POSIX"):
        rollback(config, manifest_path, runner=runner)

    assert runner.calls == []
    assert not manifest_path.exists()


def test_unsupported_host_rejects_direct_private_artifact_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = tmp_path / "new" / "manifest.json"
    dump_path = tmp_path / "postgres.dump"
    runner_called = False

    def fake_run(*args, **kwargs):
        nonlocal runner_called
        runner_called = True
        raise AssertionError("command must not run")

    monkeypatch.setattr(production_artifacts, "posix_owner_only_supported", lambda: False)
    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)
    manifest = DeploymentManifest(
        created_at="2026-08-30T00:00:00Z",
        target_image="registry/tldw:sha-1234567",
        rollback_image="registry/tldw:sha-7654321",
        compose_file_sha256="a" * 64,
        artifacts=(),
    )

    with pytest.raises(ValueError, match="POSIX"):
        write_manifest(manifest_path, manifest)
    with pytest.raises(DeploymentError, match="POSIX"):
        production_deploy._write_private_bytes(dump_path, b"dump", "PostgreSQL backup")
    with pytest.raises(DeploymentError, match="POSIX"):
        production_deploy.default_streaming_command_runner(("docker",), None, dump_path)

    assert not manifest_path.parent.exists()
    assert not dump_path.exists()
    assert not runner_called


def test_unsupported_host_cli_returns_failure_before_deploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    monkeypatch.setattr(production_artifacts, "posix_owner_only_supported", lambda: False)
    monkeypatch.setattr(production_deploy, "_config_from_args", lambda args: config)

    assert production_deploy.main(("deploy", "--env-file", str(config.env_file))) == 1
    assert not tuple(config.backup_dir.iterdir())


def _write_tar(path: Path, *, member_name: str = "data/state.db") -> None:
    payload = b"application-data"
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))


def _tar_bytes(*, member_name: str = "state.db", payload: bytes = b"application-data") -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return stream.getvalue()


def _run_embedded_script(script: str, *args: Path | str) -> None:
    previous_argv = sys.argv
    sys.argv = ["deployment-helper", *(str(arg) for arg in args)]
    try:
        exec(compile(script, "<deployment-helper>", "exec"), {"__name__": "__main__"})
    finally:
        sys.argv = previous_argv


def _record(path: Path, kind: str) -> ArtifactRecord:
    return ArtifactRecord(
        kind=kind,
        path=path.name,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
    )


def _manifest(tmp_path: Path, *, compose_file: Path | None = None) -> tuple[DeploymentManifest, Path]:
    postgres = tmp_path / "postgres.dump"
    postgres.write_bytes(b"custom-dump-fixture")
    redis = tmp_path / "redis.rdb"
    redis.write_bytes(b"REDIS0011fixture")
    app_data = tmp_path / "app-data.tar"
    _write_tar(app_data)
    manifest = DeploymentManifest(
        created_at="2026-08-30T00:00:00Z",
        target_image="registry/tldw:sha-1234567",
        rollback_image="registry/tldw:sha-7654321",
        compose_file_sha256=(sha256_file(compose_file) if compose_file else "a" * 64),
        artifacts=(
            _record(postgres, "postgresql"),
            _record(redis, "redis"),
            _record(app_data, "app_data"),
        ),
    )
    path = tmp_path / "manifest.json"
    write_manifest(path, manifest)
    return manifest, path


def test_manifest_contains_checksums_but_no_secrets(tmp_path: Path) -> None:
    artifact = tmp_path / "postgres.dump"
    artifact.write_bytes(b"custom-dump-fixture")
    record = _record(artifact, "postgresql")
    manifest = DeploymentManifest(
        created_at="2026-08-30T00:00:00Z",
        target_image="registry/tldw:sha-1234567",
        rollback_image="registry/tldw:sha-7654321",
        compose_file_sha256="a" * 64,
        artifacts=(record,),
    )
    path = tmp_path / "manifest.json"

    write_manifest(path, manifest)

    text = path.read_text(encoding="utf-8")
    assert "password" not in text.lower()
    assert "database_url" not in text.lower()
    _assert_owner_only_posix_mode(path)
    assert load_verified_manifest(path) == manifest


@pytest.mark.parametrize(
    ("mutation", "expected"),
    (
        (lambda body: body["artifacts"][0].update(path="../postgres.dump"), "path"),
        (lambda body: body["artifacts"][0].update(sha256="0" * 64), "checksum"),
        (lambda body: body["artifacts"][0].update(size_bytes=0), "size"),
        (lambda body: body["artifacts"][0].update(kind="unknown"), "kind"),
        (lambda body: body["artifacts"].append(dict(body["artifacts"][0])), "duplicate"),
    ),
)
def test_manifest_rejects_unsafe_or_unverifiable_artifacts(tmp_path: Path, mutation, expected: str) -> None:
    _, path = _manifest(tmp_path)
    body = json.loads(path.read_text(encoding="utf-8"))
    mutation(body)
    path.write_text(json.dumps(body), encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        load_verified_manifest(path)


def test_manifest_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="manifest"):
        load_verified_manifest(path)


def test_manifest_and_artifacts_must_not_be_symbolic_links(tmp_path: Path) -> None:
    manifest, path = _manifest(tmp_path)
    artifact = tmp_path / manifest.artifacts[0].path
    real_artifact = tmp_path / "real-postgres.dump"
    artifact.rename(real_artifact)
    artifact.symlink_to(real_artifact)

    with pytest.raises(ValueError, match="symbolic link"):
        load_verified_manifest(path)

    real_manifest = tmp_path / "real-manifest.json"
    path.rename(real_manifest)
    path.symlink_to(real_manifest)
    with pytest.raises(ValueError, match="symbolic link"):
        load_verified_manifest(path)


@pytest.mark.parametrize("member_name", ("/etc/passwd", "../escape", "data/../../escape"))
def test_tar_verification_rejects_unsafe_member_paths(tmp_path: Path, member_name: str) -> None:
    path = tmp_path / "unsafe.tar"
    _write_tar(path, member_name=member_name)

    with pytest.raises(ValueError, match="unsafe"):
        verify_tar_archive(path)


def test_tar_verification_rejects_links_and_archives_without_regular_data(
    tmp_path: Path,
) -> None:
    link_path = tmp_path / "link.tar"
    with tarfile.open(link_path, "w") as archive:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        archive.addfile(info)
    with pytest.raises(ValueError, match="link"):
        verify_tar_archive(link_path)

    empty_path = tmp_path / "empty.tar"
    with tarfile.open(empty_path, "w") as archive:
        archive.addfile(tarfile.TarInfo("data/"))
    with pytest.raises(ValueError, match="regular"):
        verify_tar_archive(empty_path)


def test_tar_verification_rejects_unreadable_archive(tmp_path: Path) -> None:
    path = tmp_path / "broken.tar"
    path.write_bytes(b"not a tar archive")

    with pytest.raises(ValueError, match="archive"):
        verify_tar_archive(path)


def test_default_streaming_runner_writes_stdout_directly_to_private_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "postgres.dump"
    observed: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        observed.update(kwargs)
        kwargs["stdout"].write(b"custom-")
        kwargs["stdout"].write(b"postgres-dump")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)

    result = production_deploy.default_streaming_command_runner(
        ("docker", "compose", "exec", "postgres", "pg_dump"),
        {"PATH": "/usr/bin"},
        destination,
    )

    assert destination.read_bytes() == b"custom-postgres-dump"
    _assert_owner_only_posix_mode(destination)
    assert result == CommandResult(returncode=0, stdout=b"", stderr=b"")
    assert observed["shell"] is False
    assert observed["check"] is False
    assert "capture_output" not in observed


def test_default_streaming_runner_removes_partial_failed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "postgres.dump"

    def fake_run(argv, **kwargs):
        kwargs["stdout"].write(b"partial-secret-dump")
        return SimpleNamespace(returncode=19, stderr=b"raw-secret")

    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)

    result = production_deploy.default_streaming_command_runner(
        ("docker", "compose", "exec", "postgres", "pg_dump"),
        None,
        destination,
    )

    assert result.returncode == 19
    assert not destination.exists()


@pytest.mark.parametrize("failure", (ValueError, KeyboardInterrupt))
def test_default_streaming_runner_removes_partial_output_for_every_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
) -> None:
    destination = tmp_path / "postgres.dump"

    def fake_run(argv, **kwargs):
        kwargs["stdout"].write(b"partial-secret-dump")
        raise failure("raw-secret")

    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)

    with pytest.raises(failure):
        production_deploy.default_streaming_command_runner(
            ("docker", "compose", "exec", "postgres", "pg_dump"),
            None,
            destination,
        )

    assert not destination.exists()


def test_default_streaming_runner_cleans_up_when_result_capture_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "postgres.dump"

    class BrokenResult:
        returncode = 0

        @property
        def stderr(self):
            raise ValueError("raw-secret")

    def fake_run(argv, **kwargs):
        kwargs["stdout"].write(b"partial-secret-dump")
        return BrokenResult()

    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)

    with pytest.raises(ValueError, match="raw-secret"):
        production_deploy.default_streaming_command_runner(
            ("docker", "compose", "exec", "postgres", "pg_dump"),
            None,
            destination,
        )

    assert not destination.exists()


def test_default_streaming_runner_enforces_mode_under_restrictive_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "postgres.dump"

    def fake_run(argv, **kwargs):
        kwargs["stdout"].write(b"custom-postgres-dump")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(production_deploy.subprocess, "run", fake_run)
    previous_umask = os.umask(0o777)
    try:
        production_deploy.default_streaming_command_runner(
            ("docker", "compose", "exec", "postgres", "pg_dump"),
            None,
            destination,
        )
    finally:
        os.umask(previous_umask)

    _assert_owner_only_posix_mode(destination)


def test_default_streaming_runner_does_not_remove_preexisting_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "postgres.dump"
    destination.write_bytes(b"existing-artifact")

    with pytest.raises(FileExistsError):
        production_deploy.default_streaming_command_runner(
            ("docker", "compose", "exec", "postgres", "pg_dump"),
            None,
            destination,
        )

    assert destination.read_bytes() == b"existing-artifact"


def test_streaming_gate_preserves_preexisting_destination_without_running(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "postgres.dump"
    destination.write_bytes(b"existing-artifact")
    called = False

    def forbidden_runner(argv, env, output):
        nonlocal called
        called = True
        raise AssertionError("runner must not execute")

    with pytest.raises(DeploymentError, match="destination"):
        production_deploy._run_streaming_gate(
            forbidden_runner,
            "PostgreSQL backup",
            ("pg_dump",),
            env=None,
            destination=destination,
        )

    assert not called
    assert destination.read_bytes() == b"existing-artifact"
    assert not tuple(tmp_path.glob(".postgres.dump.partial-*"))


def test_streaming_gate_preserves_destination_created_during_promotion(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "postgres.dump"

    def racing_runner(argv, env, output):
        output.write_bytes(b"candidate-artifact")
        destination.write_bytes(b"raced-artifact")
        return CommandResult(0, b"", b"")

    with pytest.raises(DeploymentError, match="destination"):
        production_deploy._run_streaming_gate(
            racing_runner,
            "PostgreSQL backup",
            ("pg_dump",),
            env=None,
            destination=destination,
        )

    assert destination.read_bytes() == b"raced-artifact"
    assert not tuple(tmp_path.glob(".postgres.dump.partial-*"))


class RecordingRunner:
    def __init__(
        self,
        *,
        fail_when: str | None = None,
        running_container: str | None = None,
        running_image: str | None = None,
    ) -> None:
        self.calls: list[tuple[tuple[str, ...], Mapping[str, str] | None, bytes | None]] = []
        self.fail_when = fail_when
        self.running_container = running_container
        self.running_image = running_image

    def __call__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str] | None,
        input_bytes: bytes | None,
    ) -> CommandResult:
        args = tuple(argv)
        self.calls.append((args, env, input_bytes))
        joined = " ".join(args)
        if self.fail_when and self.fail_when in joined:
            return CommandResult(
                returncode=19,
                stdout=b"postgresql://operator:raw-secret@postgres/tldw",
                stderr=b"raw-secret",
            )
        if args[-3:] == ("config", "--format", "json"):
            return CommandResult(0, b"{}", b"")
        if "ps -q --status running app" in joined:
            existing = (env or {}).get("TLDW_EXISTING_INSTALLATION", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            container = self.running_container
            if container is None:
                container = _RUNNING_CONTAINER_ID if existing else ""
            return CommandResult(0, container.encode("utf-8"), b"")
        if args[:2] == ("docker", "inspect"):
            image = self.running_image or (env or {})["TLDW_ROLLBACK_IMAGE"]
            return CommandResult(0, image.encode("utf-8"), b"")
        if "pg_dump" in args:
            return CommandResult(0, b"custom-postgres-dump", b"")
        if "pg_restore" in args and args[-1] == "--list":
            return CommandResult(0, b"1; 1259 1 TABLE public ordinary_table owner\n", b"")
        if "psql" in args:
            return CommandResult(0, b"f\n", b"")
        if "cp" in args and "redis:/data/dump.rdb" in args:
            Path(args[-1]).write_bytes(b"REDIS0011fixture")
        if "production_app-data:/data:ro" in joined:
            return CommandResult(0, _tar_bytes(), b"")
        return CommandResult(0, b"", b"")


class RecordingStreamRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], Mapping[str, str] | None, Path]] = []

    def __call__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str] | None,
        destination: Path,
    ) -> CommandResult:
        self.calls.append((tuple(argv), env, destination))
        if "production_app-data:/data:ro" in " ".join(argv):
            destination.write_bytes(_tar_bytes())
        else:
            destination.write_bytes(b"custom-postgres-dump")
        return CommandResult(0, b"", b"")


def _config(tmp_path: Path) -> DeploymentConfig:
    env_file = tmp_path / "production.env"
    env_file.write_text("names-only-fixture=true\n", encoding="utf-8")
    env_file.chmod(0o600)
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    proxy_file = tmp_path / "Caddyfile"
    proxy_file.write_text("fixture\n", encoding="utf-8")
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    return DeploymentConfig(
        env_file=env_file,
        compose_file=compose_file,
        proxy_file=proxy_file,
        backup_dir=backup_dir,
        values={
            "TLDW_APP_IMAGE": "registry/tldw:sha-1234567",
            "TLDW_ROLLBACK_IMAGE": "registry/tldw:sha-7654321",
            "POSTGRES_IMAGE": "postgres:18.0-bookworm",
            "REDIS_IMAGE": "redis:7.4.1-alpine",
            "POSTGRES_USER": "tldw_app",
            "POSTGRES_DB": "tldw",
            "TLDW_EXISTING_INSTALLATION": "true",
        },
    )


@pytest.fixture
def passing_deployment_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "Helper_Scripts.Deployment.production_deploy.run_preflight",
        lambda *args, **kwargs: PreflightReport(()),
    )
    monkeypatch.setattr(
        "Helper_Scripts.Deployment.production_deploy.validate_rendered_compose",
        lambda *args, **kwargs: (),
    )
    monkeypatch.setattr(
        "Helper_Scripts.Deployment.production_deploy.run_preflight_from_environment",
        lambda *args, **kwargs: PreflightReport(()),
        raising=False,
    )


def _commands(runner: RecordingRunner) -> tuple[str, ...]:
    return tuple(" ".join(call[0]) for call in runner.calls)


def test_deploy_runs_every_gate_before_final_start(tmp_path: Path, passing_deployment_checks: None) -> None:
    config = _config(tmp_path)
    recorded_runner = RecordingRunner()
    manifest_present_at_final_start: list[bool] = []

    def runner(argv, env, input_bytes):
        if "up -d --remove-orphans" in " ".join(argv):
            manifest_present_at_final_start.append(bool(tuple(config.backup_dir.rglob("manifest.json"))))
        return recorded_runner(argv, env, input_bytes)

    manifest = deploy(config, runner=runner)

    commands = _commands(recorded_runner)
    dump_call = next(call[0] for call in recorded_runner.calls if "pg_dump" in call[0])
    assert dump_call[dump_call.index("--host") + 1] == "/var/run/postgresql"
    assert dump_call[dump_call.index("--port") + 1] == "5432"
    assert all(name in dump_call for name in ("PGHOSTADDR", "PGSERVICE", "PGOPTIONS"))
    markers = (
        "config --format json",
        "docker pull registry/tldw:sha-1234567",
        "docker pull registry/tldw:sha-7654321",
        "--network none --entrypoint python registry/tldw:sha-1234567",
        "--network none --entrypoint python registry/tldw:sha-7654321",
        "ps -q --status running app",
        f"docker inspect --format {{{{.Config.Image}}}} {_RUNNING_CONTAINER_ID}",
        "up -d --wait postgres redis",
        "stop app caddy",
        "pg_dump --format=custom",
        "--entrypoint pg_restore",
        "redis-cli SAVE",
        "redis:/data/dump.rdb",
        "--entrypoint redis-check-rdb",
        "tldw-production_app-data:/data:ro",
        "up -d --remove-orphans",
    )
    positions = [next(i for i, command in enumerate(commands) if marker in command) for marker in markers]
    assert positions == sorted(positions)
    data_start = next(command for command in commands if "up -d" in command and "postgres redis" in command)
    assert "--wait" in data_start
    assert {item.kind for item in manifest.artifacts} == {
        "postgresql",
        "redis",
        "app_data",
    }
    assert manifest_present_at_final_start == [True]
    manifest_path = next(config.backup_dir.rglob("manifest.json"))
    assert load_verified_manifest(manifest_path) == manifest


def test_deploy_uses_injected_streaming_runner_for_database_and_app_data(
    tmp_path: Path, passing_deployment_checks: None
) -> None:
    runner = RecordingRunner()
    stream_runner = RecordingStreamRunner()

    config = _config(tmp_path)

    deploy(config, runner=runner, stream_runner=stream_runner)

    assert len(stream_runner.calls) == 2
    assert "pg_dump --format=custom" in " ".join(stream_runner.calls[0][0])
    assert "production_app-data:/data:ro" in " ".join(stream_runner.calls[1][0])
    assert stream_runner.calls[1][0].count("-v") == 1
    assert not any(":/backup" in argument for argument in stream_runner.calls[1][0])
    assert not any("pg_dump" in command for command in _commands(runner))
    assert not any("production_app-data:/data:ro" in command for command in _commands(runner))
    artifacts = (
        next(config.backup_dir.rglob("postgres.dump")),
        next(config.backup_dir.rglob("app-data.tar")),
    )
    for path in artifacts:
        _assert_owner_only_posix_mode(path)
    assert all(not call[2].exists() for call in stream_runner.calls)


def test_deploy_preserves_postgres_destination_created_during_stream_promotion(
    tmp_path: Path, passing_deployment_checks: None
) -> None:
    config = _config(tmp_path)

    def racing_stream_runner(argv, env, output):
        if "pg_dump" in argv:
            output.write_bytes(b"candidate-postgres-dump")
            snapshot = next(parent for parent in output.parents if parent.parent == config.backup_dir)
            (snapshot / "postgres.dump").write_bytes(b"raced-postgres-dump")
        else:
            output.write_bytes(_tar_bytes())
        return CommandResult(0, b"", b"")

    with pytest.raises(DeploymentError, match="destination"):
        deploy(
            config,
            runner=RecordingRunner(),
            stream_runner=racing_stream_runner,
        )

    destination = next(config.backup_dir.rglob("postgres.dump"))
    assert destination.read_bytes() == b"raced-postgres-dump"
    assert not tuple(config.backup_dir.rglob(".postgres.dump.partial-*"))
    assert not tuple(config.backup_dir.rglob("manifest.json"))


@pytest.mark.parametrize("outcome", ("empty", "exception"))
def test_deploy_removes_unusable_injected_stream_output(
    tmp_path: Path,
    passing_deployment_checks: None,
    outcome: str,
) -> None:
    config = _config(tmp_path)

    def unusable_stream_runner(argv, env, destination):
        destination.write_bytes(b"partial" if outcome == "exception" else b"")
        if outcome == "exception":
            raise RuntimeError("raw-secret")
        return CommandResult(0, b"", b"")

    with pytest.raises(DeploymentError) as exc_info:
        deploy(
            config,
            runner=RecordingRunner(),
            stream_runner=unusable_stream_runner,
        )

    assert "raw-secret" not in str(exc_info.value)
    assert not tuple(config.backup_dir.rglob("postgres.dump"))
    assert not tuple(config.backup_dir.rglob("manifest.json"))


def test_deploy_propagates_interrupt_after_removing_partial_stream_output(
    tmp_path: Path,
    passing_deployment_checks: None,
) -> None:
    config = _config(tmp_path)

    def interrupted_stream_runner(argv, env, destination):
        destination.write_bytes(b"partial")
        raise KeyboardInterrupt("raw-secret")

    with pytest.raises(KeyboardInterrupt, match="raw-secret"):
        deploy(
            config,
            runner=RecordingRunner(),
            stream_runner=interrupted_stream_runner,
        )

    assert not tuple(config.backup_dir.rglob("postgres.dump"))
    assert not tuple(config.backup_dir.rglob("manifest.json"))


@pytest.mark.parametrize("outcome", ("empty", "nonzero", "exception", "malformed"))
def test_deploy_removes_unusable_streamed_app_archive(
    tmp_path: Path,
    passing_deployment_checks: None,
    outcome: str,
) -> None:
    config = _config(tmp_path)

    def app_failure_stream_runner(argv, env, destination):
        if "pg_dump" in argv:
            destination.write_bytes(b"custom-postgres-dump")
            return CommandResult(0, b"", b"")
        destination.write_bytes(b"" if outcome == "empty" else b"partial")
        if outcome == "exception":
            raise ValueError("raw-secret")
        return CommandResult(19 if outcome == "nonzero" else 0, b"", b"raw-secret")

    with pytest.raises(DeploymentError) as exc_info:
        deploy(
            config,
            runner=RecordingRunner(),
            stream_runner=app_failure_stream_runner,
        )

    assert "raw-secret" not in str(exc_info.value)
    assert not tuple(config.backup_dir.rglob("app-data.tar"))
    assert not tuple(config.backup_dir.rglob("manifest.json"))


def test_app_archive_and_restore_round_trip_keeps_volume_root_layout(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("root-value", encoding="utf-8")
    (source / "nested").mkdir()
    (source / "nested" / "child").write_text("child-value", encoding="utf-8")
    archive = tmp_path / "app-data.tar"
    with archive.open("xb") as output:
        completed = subprocess.run(
            [sys.executable, "-c", production_deploy._ARCHIVE_SCRIPT, str(source)],
            check=False,
            stdout=output,
            stderr=subprocess.PIPE,
        )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    with tarfile.open(archive, "r:*") as stored:
        assert "file" in stored.getnames()
        assert "data/file" not in stored.getnames()

    destination = tmp_path / "destination"
    destination.mkdir()
    (destination / "old").write_text("old-value", encoding="utf-8")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, archive, digest, destination)

    assert (destination / "file").read_text(encoding="utf-8") == "root-value"
    assert (destination / "nested" / "child").read_text(encoding="utf-8") == "child-value"
    assert not (destination / "data" / "file").exists()
    assert not (destination / "old").exists()


def test_app_restore_uses_one_open_source_when_artifact_path_is_swapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "app-data.tar"
    source.write_bytes(_tar_bytes(member_name="file", payload=b"verified"))
    replacement = tmp_path / "replacement.tar"
    replacement.write_bytes(_tar_bytes(member_name="file", payload=b"swapped"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "data"
    destination.mkdir()
    real_open = builtins.open
    swapped = False

    def swap_after_open(path, *args, **kwargs):
        nonlocal swapped
        handle = real_open(path, *args, **kwargs)
        if not swapped and Path(path) == source and args and args[0] == "rb":
            if os.name != "posix":
                # Windows denies renaming an open file; model the retained
                # POSIX stream while keeping native descriptor coverage on POSIX.
                content = handle.read()
                handle.close()
                handle = io.BytesIO(content)
            os.replace(replacement, source)
            swapped = True
        return handle

    monkeypatch.setattr(builtins, "open", swap_after_open)

    _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, source, digest, destination)

    assert (destination / "file").read_bytes() == b"verified"
    assert swapped
    assert source.read_bytes() == _tar_bytes(member_name="file", payload=b"swapped")


def test_app_restore_rejects_unsafe_archive_before_touching_live_data(tmp_path: Path) -> None:
    source = tmp_path / "unsafe.tar"
    source.write_bytes(_tar_bytes(member_name="../escape", payload=b"unsafe"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "data"
    destination.mkdir()
    (destination / "original").write_text("keep", encoding="utf-8")

    with pytest.raises((RuntimeError, ValueError, tarfile.TarError)):
        _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, source, digest, destination)

    assert (destination / "original").read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("protected", ["archive", "destination", "neither"])
def test_app_volume_restore_checks_sqlite_preference_state(tmp_path: Path, protected: str) -> None:
    source, destination = tmp_path / "source.db", tmp_path / "data"
    relative = Path("user_databases/101/ChaChaNotes.db")
    target = destination / relative
    target.parent.mkdir(parents=True)
    for label, path in (("archive", source), ("destination", target)):
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE sentinel (value TEXT)")
            conn.execute("INSERT INTO sentinel VALUES (?)", (label,))
            if protected == label:
                conn.execute("CREATE TABLE conversation_tool_preferences (placeholder TEXT)")
    archive = tmp_path / "app-data.tar"
    archive.write_bytes(_tar_bytes(member_name=relative.as_posix(), payload=source.read_bytes()))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    original = target.read_bytes()

    if protected == "neither":
        _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, archive, digest, destination)
        assert target.read_bytes() == source.read_bytes()
    else:
        with pytest.raises(RuntimeError, match="conversation_preference_restore_requires"):
            _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, archive, digest, destination)
        assert target.read_bytes() == original


def test_app_restore_rolls_back_live_entries_when_replacement_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "app-data.tar"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name in ("new-a", "new-b"):
            payload = name.encode("utf-8")
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    source.write_bytes(stream.getvalue())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "data"
    destination.mkdir()
    (destination / "original").write_text("keep", encoding="utf-8")
    real_replace = os.replace
    failed = False

    def fail_second_new_entry(source_path, destination_path):
        nonlocal failed
        path = Path(source_path)
        if not failed and path.parent.name == "new" and path.name == "new-b":
            failed = True
            raise OSError("injected replacement failure")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(os, "replace", fail_second_new_entry)

    with pytest.raises(OSError, match="injected replacement failure"):
        _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, source, digest, destination)

    assert (destination / "original").read_text(encoding="utf-8") == "keep"
    assert not (destination / "new-a").exists()
    assert not (destination / "new-b").exists()


def test_app_restore_partial_cleanup_failure_keeps_verified_new_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "app-data.tar"
    source.write_bytes(_tar_bytes(member_name="new", payload=b"new-value"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "data"
    destination.mkdir()
    original = destination / "original"
    original.mkdir()
    (original / "deleted-during-cleanup").write_text("lost", encoding="utf-8")
    (original / "remaining-recovery").write_text("keep", encoding="utf-8")
    real_rmtree = shutil.rmtree

    def fail_old_cleanup(path, *args, **kwargs):
        if Path(path).name == "old":
            (Path(path) / "original" / "deleted-during-cleanup").unlink()
            raise OSError("injected partial cleanup failure")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fail_old_cleanup)

    with pytest.raises(OSError, match="injected partial cleanup failure"):
        _run_embedded_script(production_deploy._RESTORE_APP_SCRIPT, source, digest, destination)

    assert (destination / "new").read_bytes() == b"new-value"
    assert not (destination / "original").exists()
    recovery = next(destination.glob(".tldw-app-restore-*")) / "old" / "original"
    assert (recovery / "remaining-recovery").read_text(encoding="utf-8") == "keep"
    assert not (recovery / "deleted-during-cleanup").exists()


def test_redis_restore_stages_one_open_source_before_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "redis.rdb"
    source.write_bytes(b"verified-rdb")
    replacement = tmp_path / "replacement.rdb"
    replacement.write_bytes(b"swapped-rdb")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "redis-data"
    destination.mkdir()
    (destination / "dump.rdb").write_bytes(b"old-rdb")
    real_open = builtins.open
    real_replace = os.replace
    swapped = False
    replacements: list[tuple[Path, Path]] = []

    def swap_after_open(path, *args, **kwargs):
        nonlocal swapped
        handle = real_open(path, *args, **kwargs)
        if not swapped and Path(path) == source and args and args[0] == "rb":
            if os.name != "posix":
                content = handle.read()
                handle.close()
                handle = io.BytesIO(content)
            real_replace(replacement, source)
            swapped = True
        return handle

    def record_replace(source_path, destination_path):
        replacements.append((Path(source_path), Path(destination_path)))
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(builtins, "open", swap_after_open)
    monkeypatch.setattr(os, "replace", record_replace)

    _run_embedded_script(production_deploy._RESTORE_REDIS_SCRIPT, source, digest, destination)

    assert (destination / "dump.rdb").read_bytes() == b"verified-rdb"
    assert swapped
    assert source.read_bytes() == b"swapped-rdb"
    assert replacements[-1][1] == destination / "dump.rdb"


def test_redis_restore_replaces_rdb_aof_and_other_live_entries(tmp_path: Path) -> None:
    source = tmp_path / "redis.rdb"
    source.write_bytes(b"verified-rdb")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "redis-data"
    destination.mkdir()
    (destination / "dump.rdb").write_bytes(b"old-rdb")
    appendonly = destination / "appendonlydir"
    appendonly.mkdir()
    (appendonly / "appendonly.aof.1.base.rdb").write_bytes(b"old-aof-base")
    (appendonly / "appendonly.aof.manifest").write_text("old-manifest", encoding="utf-8")
    (destination / "other.persistence").write_bytes(b"other-live-state")

    _run_embedded_script(production_deploy._RESTORE_REDIS_SCRIPT, source, digest, destination)

    assert (destination / "dump.rdb").read_bytes() == b"verified-rdb"
    assert {entry.name for entry in destination.iterdir()} == {"dump.rdb"}


def test_redis_restore_install_failure_restores_every_live_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "redis.rdb"
    source.write_bytes(b"verified-rdb")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "redis-data"
    destination.mkdir()
    (destination / "dump.rdb").write_bytes(b"old-rdb")
    appendonly = destination / "appendonlydir"
    appendonly.mkdir()
    (appendonly / "appendonly.aof.1.incr.aof").write_bytes(b"old-aof")
    (destination / "other.persistence").write_bytes(b"other-live-state")
    real_replace = os.replace

    def fail_new_rdb_install(source_path, destination_path):
        source_entry = Path(source_path)
        if source_entry.name == "dump.rdb" and source_entry.parent.name.startswith(".tldw-redis-restore-"):
            raise OSError("injected install failure")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(os, "replace", fail_new_rdb_install)

    with pytest.raises(OSError, match="injected install failure"):
        _run_embedded_script(production_deploy._RESTORE_REDIS_SCRIPT, source, digest, destination)

    assert (destination / "dump.rdb").read_bytes() == b"old-rdb"
    assert (appendonly / "appendonly.aof.1.incr.aof").read_bytes() == b"old-aof"
    assert (destination / "other.persistence").read_bytes() == b"other-live-state"
    assert not tuple(destination.glob(".tldw-redis-restore-*"))


def test_redis_restore_partial_cleanup_failure_keeps_verified_new_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "redis.rdb"
    source.write_bytes(b"verified-rdb")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "redis-data"
    destination.mkdir()
    (destination / "dump.rdb").write_bytes(b"old-rdb")
    appendonly = destination / "appendonlydir"
    appendonly.mkdir()
    (appendonly / "deleted-during-cleanup.aof").write_bytes(b"old-aof")
    (appendonly / "appendonly.aof.manifest").write_text("old-manifest", encoding="utf-8")
    real_rmtree = shutil.rmtree

    def fail_old_cleanup(path, *args, **kwargs):
        if Path(path).name == "old":
            (Path(path) / "appendonlydir" / "deleted-during-cleanup.aof").unlink()
            raise OSError("injected partial cleanup failure")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", fail_old_cleanup)

    with pytest.raises(OSError, match="injected partial cleanup failure"):
        _run_embedded_script(production_deploy._RESTORE_REDIS_SCRIPT, source, digest, destination)

    assert (destination / "dump.rdb").read_bytes() == b"verified-rdb"
    assert not appendonly.exists()
    recovery = next(destination.glob(".tldw-redis-restore-*")) / "old" / "appendonlydir"
    assert (recovery / "appendonly.aof.manifest").read_text(encoding="utf-8") == "old-manifest"
    assert not (recovery / "deleted-during-cleanup.aof").exists()


def test_redis_restore_checksum_failure_preserves_live_data(tmp_path: Path) -> None:
    source = tmp_path / "redis.rdb"
    source.write_bytes(b"unverified-rdb")
    destination = tmp_path / "redis-data"
    destination.mkdir()
    live = destination / "dump.rdb"
    live.write_bytes(b"old-rdb")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        _run_embedded_script(
            production_deploy._RESTORE_REDIS_SCRIPT,
            source,
            "0" * 64,
            destination,
        )

    assert live.read_bytes() == b"old-rdb"
    assert not tuple(destination.glob(".tldw-redis-restore-*"))


@pytest.mark.parametrize(
    "failed_gate",
    (
        "config --format json",
        "docker pull registry/tldw:sha-1234567",
        "docker pull registry/tldw:sha-7654321",
        "--entrypoint python registry/tldw:sha-1234567",
        "--entrypoint python registry/tldw:sha-7654321",
        "ps -q --status running app",
        "docker inspect --format {{.Config.Image}}",
        "up -d --wait postgres redis",
        "stop app caddy",
        "pg_dump --format=custom",
        "--entrypoint pg_restore",
        "redis-cli SAVE",
        "redis:/data/dump.rdb",
        "--entrypoint redis-check-rdb",
        "tldw-production_app-data:/data:ro",
        "up -d --remove-orphans",
    ),
)
def test_deploy_stops_at_each_failed_gate_without_leaking_output(
    tmp_path: Path, passing_deployment_checks: None, failed_gate: str
) -> None:
    runner = RecordingRunner(fail_when=failed_gate)

    with pytest.raises(DeploymentError) as exc_info:
        deploy(_config(tmp_path), runner=runner)

    assert "raw-secret" not in str(exc_info.value)
    assert "postgresql://" not in str(exc_info.value)
    commands = _commands(runner)
    assert failed_gate in commands[-1]
    final_starts = tuple(item for item in commands if "up -d --remove-orphans" in item)
    assert len(final_starts) == (1 if failed_gate == "up -d --remove-orphans" else 0)


@pytest.mark.parametrize(
    ("existing", "running_container", "running_image", "expected_gate"),
    (
        ("true", "", None, "running application"),
        ("true", _RUNNING_CONTAINER_ID, "registry/tldw:raw-secret", "rollback image"),
        ("false", "b" * 64, None, "initial installation"),
    ),
)
def test_deploy_rejects_running_application_state_that_does_not_match_mode(
    tmp_path: Path,
    passing_deployment_checks: None,
    existing: str,
    running_container: str,
    running_image: str | None,
    expected_gate: str,
) -> None:
    config = _config(tmp_path)
    config = DeploymentConfig(
        env_file=config.env_file,
        compose_file=config.compose_file,
        proxy_file=config.proxy_file,
        backup_dir=config.backup_dir,
        values={**config.values, "TLDW_EXISTING_INSTALLATION": existing},
    )
    runner = RecordingRunner(running_container=running_container, running_image=running_image)

    with pytest.raises(DeploymentError, match=expected_gate) as exc_info:
        deploy(config, runner=runner)

    assert "raw-secret" not in str(exc_info.value)
    assert not any("stop app caddy" in command for command in _commands(runner))


def test_initial_install_without_running_app_skips_image_inspection(
    tmp_path: Path, passing_deployment_checks: None
) -> None:
    config = _config(tmp_path)
    config = DeploymentConfig(
        env_file=config.env_file,
        compose_file=config.compose_file,
        proxy_file=config.proxy_file,
        backup_dir=config.backup_dir,
        values={**config.values, "TLDW_EXISTING_INSTALLATION": "false"},
    )
    runner = RecordingRunner()

    deploy(config, runner=runner)

    commands = _commands(runner)
    assert any("ps -q --status running app" in command for command in commands)
    assert not any("docker inspect" in command for command in commands)


def test_rollback_verifies_and_restores_all_artifacts_before_prior_image_start(
    tmp_path: Path, passing_deployment_checks: None
) -> None:
    config = _config(tmp_path)
    manifest, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    source_manifest = manifest_path.read_bytes()
    runner = RecordingRunner()

    rollback(config, manifest_path, runner=runner)

    commands = _commands(runner)
    markers = (
        "config --format json",
        "docker pull registry/tldw:sha-7654321",
        "--network none --entrypoint python registry/tldw:sha-7654321 -c import tldw_Server_API.app.main",
        "stop app caddy",
        "up -d --wait postgres",
        "pg_restore --clean --if-exists --no-owner",
        "stop redis",
        "tldw-production_redis_data:/data",
        "tldw-production_app-data:/data",
        "up -d --remove-orphans",
    )
    positions = [next(i for i, command in enumerate(commands) if marker in command) for marker in markers]
    assert positions == sorted(positions)
    final_env = runner.calls[-1][1]
    assert final_env is not None
    assert final_env["TLDW_APP_IMAGE"] == "registry/tldw:sha-7654321"
    assert manifest_path.read_bytes() == source_manifest
    assert tuple(config.backup_dir.glob("rollback-*.json"))
    restore_calls = tuple(call[0] for call in runner.calls)
    postgres_probe = next(call for call in restore_calls if "psql" in call)
    postgres_write = next(call for call in restore_calls if "pg_restore" in call and "--clean" in call)
    for call in (postgres_probe, postgres_write):
        assert call[call.index("--host") + 1] == "/var/run/postgresql"
        assert call[call.index("--port") + 1] == "5432"
        assert all(name in call for name in ("PGHOSTADDR", "PGSERVICE", "PGOPTIONS"))
    assert "BEGIN READ ONLY" in postgres_probe and "SET LOCAL search_path = pg_catalog" in postgres_probe
    assert manifest.artifacts[1].sha256 in next(
        " ".join(call) for call in restore_calls if "production_redis_data:/data" in " ".join(call)
    )
    assert manifest.artifacts[2].sha256 in next(
        " ".join(call) for call in restore_calls if "production_app-data:/data" in " ".join(call)
    )


@pytest.mark.parametrize("protected", ["archive", "destination", "unknown"])
def test_rollback_refuses_unverified_preference_state_before_postgres_restore(
    tmp_path: Path, passing_deployment_checks: None, protected: str,
) -> None:
    config = _config(tmp_path)
    manifest, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    archive = (manifest_path.parent / next(row.path for row in manifest.artifacts if row.kind == "postgresql")).read_bytes()
    recorder = RecordingRunner()

    def runner(argv, env, input_bytes):
        result = recorder(argv, env, input_bytes)
        if "pg_restore" in argv and "--list" in argv:
            assert input_bytes == archive
            table = b"conversation_tool_preferences" if protected == "archive" else b"unrelated_table"
            return CommandResult(0, b"1; 1259 1 TABLE public " + table + b" owner\n", b"")
        if "psql" in argv:
            state = {"destination": b"t\n", "archive": b"f\n", "unknown": b""}
            return CommandResult(0, state[protected], b"")
        return result

    reason = "could not be verified" if protected == "unknown" else "conversation_preference_restore_requires"
    with pytest.raises(DeploymentError, match=reason):
        rollback(config, manifest_path, runner=runner)
    assert not any("pg_restore --clean" in command for command in _commands(recorder))
    assert not any("stop redis" in command or "up -d --remove-orphans" in command for command in _commands(recorder))


@pytest.mark.unit
@pytest.mark.parametrize(
    "failed_image_gate",
    (
        "docker pull registry/tldw:sha-7654321",
        "--network none --entrypoint python registry/tldw:sha-7654321 -c import tldw_Server_API.app.main",
    ),
)
def test_rollback_proves_prior_image_before_quiescing_or_restoring(
    tmp_path: Path,
    passing_deployment_checks: None,
    failed_image_gate: str,
) -> None:
    """Fail before service or data mutation when the prior image is unusable."""

    config = _config(tmp_path)
    _, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    runner = RecordingRunner(fail_when=failed_image_gate)

    with pytest.raises(DeploymentError, match="gate failed"):
        rollback(config, manifest_path, runner=runner)

    commands = _commands(runner)
    assert failed_image_gate in commands[-1]
    assert not any("stop app caddy" in command for command in commands)
    assert not any("pg_restore" in command for command in commands)


def test_rollback_preflights_swapped_prior_image_values_before_restore(
    tmp_path: Path,
    passing_deployment_checks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    preflight_values: list[Mapping[str, str]] = []

    def record_preflight(values, compose_file, proxy_file, **kwargs):
        preflight_values.append(dict(values))
        return PreflightReport(())

    monkeypatch.setattr(
        production_deploy,
        "run_preflight_from_environment",
        record_preflight,
        raising=False,
    )
    runner = RecordingRunner()

    rollback(config, manifest_path, runner=runner)

    assert len(preflight_values) == 1
    assert preflight_values[0]["TLDW_APP_IMAGE"] == "registry/tldw:sha-7654321"
    assert preflight_values[0]["TLDW_ROLLBACK_IMAGE"] == "registry/tldw:sha-1234567"
    assert any("pg_restore --clean" in command for command in _commands(runner))


def test_rollback_stops_before_commands_when_swapped_preflight_fails(
    tmp_path: Path,
    passing_deployment_checks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    monkeypatch.setattr(
        production_deploy,
        "run_preflight_from_environment",
        lambda *args, **kwargs: PreflightReport(
            (
                PreflightIssue(
                    "mutable_image",
                    "TLDW_APP_IMAGE",
                    "raw-secret must not appear",
                ),
            )
        ),
        raising=False,
    )
    runner = RecordingRunner()

    with pytest.raises(DeploymentError) as exc_info:
        rollback(config, manifest_path, runner=runner)

    assert "raw-secret" not in str(exc_info.value)
    assert runner.calls == []


@pytest.mark.parametrize(
    "failed_restore",
    (
        "config --format json",
        "stop app caddy",
        "up -d --wait postgres",
        "pg_restore --clean",
        "stop redis",
        "production_redis_data:/data",
        "production_app-data:/data",
        "up -d --remove-orphans",
    ),
)
def test_rollback_stops_at_each_failed_gate_without_leaking_output(
    tmp_path: Path, passing_deployment_checks: None, failed_restore: str
) -> None:
    config = _config(tmp_path)
    _, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    runner = RecordingRunner(fail_when=failed_restore)

    with pytest.raises(DeploymentError) as exc_info:
        rollback(config, manifest_path, runner=runner)

    assert "raw-secret" not in str(exc_info.value)
    assert "postgresql://" not in str(exc_info.value)
    commands = _commands(runner)
    assert failed_restore in commands[-1]
    final_starts = tuple(item for item in commands if "up -d --remove-orphans" in item)
    assert len(final_starts) == (1 if failed_restore == "up -d --remove-orphans" else 0)


@pytest.mark.parametrize("breakage", ("missing", "checksum", "image"))
def test_rollback_rejects_unverified_or_mismatched_state_before_start(
    tmp_path: Path, passing_deployment_checks: None, breakage: str
) -> None:
    config = _config(tmp_path)
    manifest, manifest_path = _manifest(config.backup_dir, compose_file=config.compose_file)
    if breakage == "missing":
        (config.backup_dir / manifest.artifacts[0].path).unlink()
    elif breakage == "checksum":
        (config.backup_dir / manifest.artifacts[0].path).write_bytes(b"tampered")
    else:
        config = DeploymentConfig(
            env_file=config.env_file,
            compose_file=config.compose_file,
            proxy_file=config.proxy_file,
            backup_dir=config.backup_dir,
            values={**config.values, "TLDW_ROLLBACK_IMAGE": "registry/tldw:sha-deadbee"},
        )
    runner = RecordingRunner()

    with pytest.raises((DeploymentError, ValueError)):
        rollback(config, manifest_path, runner=runner)

    assert runner.calls == []


def test_rollback_cli_requires_explicit_restore_artifacts(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / "production.env"
    env_file.write_text(f"TLDW_BACKUP_DIR={tmp_path / 'backups'}\n", encoding="utf-8")
    env_file.chmod(0o600)

    # A fresh CLI process binds Loguru to its own stderr instead of pytest's
    # collection-time stream, which can bypass a later capfd fixture.
    result = subprocess.run(  # nosec B603 - fixed interpreter/CLI and test-owned paths.
        (
            sys.executable,
            "-m",
            "Helper_Scripts.Deployment.production_deploy",
            "rollback",
            "--env-file",
            str(env_file),
            "--manifest",
            str(tmp_path / "manifest.json"),
        ),
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "PATH": str(tmp_path)},  # No deployment tools are available.
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert (result.returncode, result.stdout) == (1, "")
    assert "requires --restore-artifacts" in result.stderr
    assert "TLDW_BACKUP_DIR" not in result.stderr
