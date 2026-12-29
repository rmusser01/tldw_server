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


@pytest.mark.parametrize("command", ["auth", "doctor", "providers"])
def test_checkout_overlapping_first_runs_share_config_files_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """In a checkout without --env-file, target resolution stays under lock so no stray root .env is created."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'tldw'\n", encoding="utf-8")
    config_dir = tmp_path / "tldw_Server_API" / "Config_Files"
    config_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    for name in ("AUTH_MODE", "SINGLE_USER_API_KEY", "API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli.detect_utils, "has_ffmpeg", lambda: True)
    monkeypatch.setattr(cli.detect_utils, "has_cuda", lambda: False)
    monkeypatch.setattr(cli.git_utils, "is_git_repo", lambda _: False)
    monkeypatch.setattr(cli, "_port_available", lambda _: True)
    monkeypatch.setattr(cli, "_emit", lambda *_: None)

    ready, release = Event(), Event()
    generated: list[str] = []

    def pause() -> str:
        value = format_api_key("abcdef123456", f"checkout-{len(generated)}")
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
            env_file=None,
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

    def contender() -> None:
        if command == "auth":
            cli.auth(mode="single_user", env_file=None, yes=True, dry_run=False, json_out=True)
        elif command == "doctor":
            cli.doctor(env_file=None, yes=True, dry_run=False, json_out=True)
        else:
            monkeypatch.setenv("OPENAI_API_KEY", "sk-checkout-test")
            cli.providers(env_file=None, json_out=True, dry_run=False, check_provider=False, write_config=False)

    _overlap(initialize, contender, ready, release)
    configured_env = config_dir / ".env"
    assert configured_env.exists()
    assert not (tmp_path / ".env").exists()
    assert len(generated) == 1
    loaded = env.load_env(configured_env)
    assert loaded["SINGLE_USER_API_KEY"] == generated[0]
    if command == "providers":
        assert loaded["OPENAI_API_KEY"] == "sk-checkout-test"


def test_windows_file_lock_seeks_and_retries_transient_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows msvcrt locking seeks to offset 0 and retries EDEADLK/EACCES before succeeding."""
    import errno
    import types

    seeks: list[tuple[int, int]] = []
    calls: list[int] = []
    orig_lseek = os.lseek

    def fake_lseek(fd: int, pos: int, how: int) -> int:
        seeks.append((pos, how))
        return orig_lseek(fd, pos, how)

    fake_msvcrt = types.ModuleType("msvcrt")
    setattr(fake_msvcrt, "LK_LOCK", 1)
    setattr(fake_msvcrt, "LK_UNLCK", 0)

    def fake_locking(_fd: int, mode: int, _nbytes: int) -> None:
        calls.append(mode)
        if mode == 1 and len(calls) == 1:
            raise OSError(errno.EDEADLK, "lock timeout")

    setattr(fake_msvcrt, "locking", fake_locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(env.sys, "platform", "win32")
    monkeypatch.setattr(env.os, "lseek", fake_lseek)
    monkeypatch.setattr(env.time, "sleep", lambda _: None)

    target = tmp_path / ".env"
    result = env.ensure_env(target, updates={"WIN": "1"})
    assert result.changed and result.created
    assert env.load_env(target) == {"WIN": "1"}
    assert (tmp_path / ".env.lock").exists()
    assert calls == [1, 1, 0]
    assert seeks == [(0, os.SEEK_SET), (0, os.SEEK_SET), (0, os.SEEK_SET)]


def test_authnz_confirm_prompt_does_not_hold_env_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interactive confirmation must not block other .env writers."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "AUTH_MODE=multi_user\nDATABASE_URL=postgresql://user:pass@localhost:5432/tldw\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_emit", lambda *_: None)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    confirmed = False

    def fake_confirm(_prompt: str, default: bool = False) -> bool:
        nonlocal confirmed
        # Another writer must be able to acquire .env.lock immediately during prompt.
        with env.env_writer(env_path, dry_run=False) as write:
            write(updates={"PROMPT_PROBE": "ok"})
        confirmed = True
        return default

    monkeypatch.setattr(cli.typer, "confirm", fake_confirm)
    cli.auth(mode="multi_user", env_file=env_path, yes=False, dry_run=False, json_out=True)
    assert confirmed is True
    assert env.load_env(env_path)["PROMPT_PROBE"] == "ok"
