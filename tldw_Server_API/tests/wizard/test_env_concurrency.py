"""Ensure concurrent setup writes publish one consistent .env generation."""

from __future__ import annotations

import json
import os
import stat
import subprocess  # nosec B404 - fixed local wizard command
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key
from tldw_Server_API.cli.wizard import cli
from tldw_Server_API.cli.wizard.utils import env


def _overlap(
    first: Callable[[], object], second: Callable[[], object], ready: Event, release: Event
) -> tuple[object, object]:
    """Pause a writer after reading while another tries to publish to the same path."""
    started = Event()

    def contender() -> object:
        started.set()
        return second()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(first)
        try:
            assert ready.wait(5)
            other = pool.submit(contender)
            assert started.wait(5)
            # An unlocked writer finishes here. A serialized one waits for release.
            wait([other], timeout=0.5)
        finally:
            release.set()
        return pending.result(timeout=5), other.result(timeout=5)


def test_disjoint_writes_preserve_comments_and_backup_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".env"
    original = "# keep this\nexport NAME=sample\n"
    path.write_text(original, encoding="utf-8")
    save = env.atomic_write
    ready, release = Event(), Event()

    def pause(path_to_write: Path, data: str) -> None:
        if path_to_write == path and not ready.is_set():
            ready.set()
            assert release.wait(5)
        save(path_to_write, data)

    monkeypatch.setattr(env, "atomic_write", pause)
    first, second = _overlap(
        lambda: env.ensure_env(path, updates={"FIRST": "1"}),
        lambda: env.ensure_env(path, updates={"SECOND": "2"}),
        ready,
        release,
    )
    assert path.read_text(encoding="utf-8") == original + "FIRST=1\nSECOND=2\n"
    assert isinstance(first, env.EnvUpdateResult) and isinstance(second, env.EnvUpdateResult)
    assert first.backup_path and second.backup_path
    assert first.backup_path != second.backup_path
    assert first.backup_path.read_text(encoding="utf-8") == original
    assert second.backup_path.read_text(encoding="utf-8") == original + "FIRST=1\n"
    if os.name != "nt":
        for file in (path, first.backup_path, second.backup_path):
            assert stat.S_IMODE(file.stat().st_mode) == 0o600


@pytest.mark.parametrize("command", ["init", "auth", "doctor"])
def test_overlapping_first_runs_generate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("AUTH_MODE", "SINGLE_USER_API_KEY", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli.detect_utils, "has_ffmpeg", lambda: True)
    monkeypatch.setattr(cli.detect_utils, "has_cuda", lambda: False)
    monkeypatch.setattr(cli.git_utils, "is_git_repo", lambda _: False)
    monkeypatch.setattr(cli, "_port_available", lambda _: True)
    monkeypatch.setattr(cli, "_emit", lambda *_: None)
    ready, release = Event(), Event()
    generated: list[str] = []

    def pause() -> str:
        value = format_api_key("abcdef123456", f"sample-{len(generated)}")
        generated.append(value)
        if not ready.is_set():
            ready.set()
            assert release.wait(5)
        return value

    monkeypatch.setattr(env, "generate_single_user_api_key", pause)

    def initialize() -> None:
        cli.init(
            default=True,
            install_dir=tmp_path,
            profile="local-single",
            env_file=tmp_path / ".env",
            admin_username=None,
            admin_password=None,
            admin_email=None,
            non_interactive=True,
            debug=False,
            dry_run=False,
            json_out=True,
            yes=False,
            no_format=True,
            no_color=True,
            quiet=True,
        )

    def run_command() -> None:
        if command == "auth":
            cli.auth(mode="single_user", env_file=tmp_path / ".env", yes=True, dry_run=False, json_out=True)
        elif command == "doctor":
            cli.doctor(env_file=tmp_path / ".env", yes=True, dry_run=False, json_out=True)
        else:
            initialize()

    _overlap(initialize, run_command, ready, release)
    assert len(generated) == 1
    assert env.load_env(tmp_path / ".env")["SINGLE_USER_API_KEY"] == generated[0]


def test_failed_replace_releases_writer_and_preserves_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".env"
    original = "NAME=old\n"
    path.write_text(original, encoding="utf-8")
    publish = os.replace

    def fail_once(source: str, dest: Path) -> None:
        if dest == path:
            raise OSError("replace failed")
        publish(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_once)
        with pytest.raises(OSError, match="replace failed"):
            env.ensure_env(path, updates={"NAME": "new"})
    assert path.read_text(encoding="utf-8") == original
    [backup] = tmp_path.glob(".env.*.bak")
    result = env.ensure_env(path, updates={"NAME": "new"})
    assert result.backup_path and result.backup_path != backup
    assert backup.read_text(encoding="utf-8") == result.backup_path.read_text(encoding="utf-8") == original
    assert env.load_env(path)["NAME"] == "new"


def test_dry_run_creates_neither_parent_nor_lock(tmp_path: Path) -> None:
    path = tmp_path / "absent" / ".env"
    result = env.ensure_env(path, updates={"A": "1"}, dry_run=True)
    assert result.changed and result.created
    assert not path.parent.exists()


def test_cli_preview_does_not_bootstrap_server_storage(tmp_path: Path) -> None:
    """Exercise startup in a new interpreter, with no server registry loaded."""
    root = Path(__file__).resolve().parents[3]
    environment = {
        "HOME": str(tmp_path),
        "PYTHONPATH": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": os.environ.get("PATH", ""),
    }
    if os.name == "nt":
        environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    result = subprocess.run(  # nosec B603 - fixed local module, temporary working directory
        [sys.executable, "-m", "tldw_Server_API.cli.wizard.cli", "init", "--default", "--dry-run", "--json"],
        check=True,
        capture_output=True,
        cwd=tmp_path,
        env=environment,
        text=True,
        timeout=30,
    )
    assert json.loads(result.stdout)["status"] == "ok"
    assert not (tmp_path / "Databases").exists()
    assert not list(tmp_path.glob(".env*"))
