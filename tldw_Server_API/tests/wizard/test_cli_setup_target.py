"""Deployment selection and subprocess outcomes through the setup CLI."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.cli.wizard import cli
from tldw_Server_API.cli.wizard.utils import env as env_utils
from tldw_Server_API.tests.wizard.cli_runner import CliRunner

runner = CliRunner()


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").touch()
    selected = tmp_path / "tldw_Server_API" / "Config_Files" / ".env"
    selected.parent.mkdir(parents=True)
    (tmp_path / ".env").write_text("AUTH_MODE=multi_user\nDATABASE_URL=postgresql://example.invalid/other\n")
    nested = tmp_path / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.setattr(cli, "_port_available", lambda port: True)
    return selected


def invoke(*args: str) -> dict:
    result = runner.invoke(cli.app, [*args, "--json"])
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.output)


@pytest.mark.parametrize("alternate", [False, True])
def test_profile_followups_use_the_same_file(checkout: Path, alternate: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    root = checkout.parents[2]
    old = (root / ".env").read_bytes()
    selected = checkout.with_name("alternate.env") if alternate else checkout
    args = ["--env-file", str(selected)] if alternate else []
    user_base = root / "selected-users"
    selected.write_text(
        "DATABASE_URL=sqlite:///./chosen.db\nSINGLE_USER_FIXED_ID=42\n"
        f"USER_DB_BASE_DIR={user_base}\nTLDW_SERVER_PORT=8133\n"
    )
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./wrong.db")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(root / "unrelated"))
    monkeypatch.setenv("OPENAI_API_KEY", "example-provider-value")
    expected = {"env": str(selected)}
    assert invoke("init", "--profile", "local-single", *args)["paths"] == expected
    first_key = env_utils.load_env(selected)["SINGLE_USER_API_KEY"]
    monkeypatch.setenv("SINGLE_USER_API_KEY", "different-shell-key")
    assert invoke("auth", "--mode", "single_user", *args)["paths"] == expected
    assert invoke("providers", *args)["paths"] == expected
    assert invoke("doctor", "--yes", *args)["paths"] == expected
    assert invoke("verify", "--profile", "local-single", "--dry-run", *args)["paths"] == expected
    standalone = invoke("verify", "--dry-run", *args)
    assert standalone["paths"] == expected and standalone["actions"][0]["server"]["port"] == 8133
    preview = invoke("db", "--dry-run", *args)
    assert preview["paths"] == expected and not (root / "chosen.db").exists()
    assert invoke("db", *args)["paths"] == expected
    assert (root / "chosen.db").is_file() and (user_base / "42" / "Media_DB_v2.db").is_file()
    assert not (root / "unrelated").exists() and not Path("wrong.db").exists()
    assert os.environ["USER_DB_BASE_DIR"] == str(root / "unrelated")
    assert (root / ".env").read_bytes() == old and not Path(".env").exists()
    values = env_utils.load_env(selected)
    assert values["SINGLE_USER_API_KEY"] == first_key
    assert values["OPENAI_API_KEY"] == "example-provider-value"


@pytest.mark.parametrize("command", ["auth", "init"])
@pytest.mark.parametrize("rc", [0, 9, None])
def test_initializer_receives_selected_file_and_reports_failure(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, command: str, rc: int | None
) -> None:
    url = "postgresql://wizard:example-credential@localhost/selected"
    original = f"AUTH_MODE={'single_user' if command == 'auth' else 'multi_user'}\nDATABASE_URL={url}\n"
    checkout.write_text(original)
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid/unrelated")
    seen = []

    def run(cmd, *, check, env=None, **kwargs):
        seen.append((cmd, env, env_utils.load_env(checkout), kwargs))
        if rc is None:
            raise OSError("example-credential")
        return SimpleNamespace(returncode=rc)

    monkeypatch.setattr(cli.subprocess, "run", run)
    extra = ["--mode", "multi_user"] if command == "auth" else []
    result = runner.invoke(cli.app, [command, *extra, "--env-file", str(checkout), "--yes", "--json"])
    assert len(seen) == 1, (result.output, result.exception)
    cmd, env, saved, options = seen[0]
    assert "--non-interactive" in cmd
    assert env["TLDW_ENV_FILE"] == str(checkout) and env["TLDW_ENV_FILE_EXCLUSIVE"] == "1"
    assert saved["AUTH_MODE"] == env["AUTH_MODE"] == "multi_user"
    assert saved["DATABASE_URL"] == env["DATABASE_URL"] == url
    assert options["stdout"] == options["stderr"] == cli.subprocess.DEVNULL
    assert "example-credential" not in result.output
    data = json.loads(result.output)
    action = next(a["authnz_initializer"] for a in data["actions"] if "authnz_initializer" in a)
    assert (result.exit_code == 0) == (rc == 0)
    assert data["status"] == ("ok" if rc == 0 else "error")
    assert action["status"] == ("completed" if rc == 0 else "failed")
    assert action.get("returncode") == rc
    if command == "auth":
        assert next(checkout.parent.glob(".env.*.bak")).read_text() == original


def test_structured_postgres_followups_do_not_import_another_database(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example.invalid/unrelated")
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected initializer"))
    invoke("init", "--profile", "docker-multi-postgres", "--yes")
    data = invoke("auth", "--mode", "multi_user", "--yes")
    assert any(a.get("authnz_initializer", {}).get("status") == "deferred_to_docker" for a in data["actions"])
    invoke("doctor", "--yes")
    assert "DATABASE_URL" not in env_utils.load_env(checkout)
    assert invoke("db", "--dry-run")["paths"] == {"env": str(checkout)}
    assert not Path(".env").exists()


def test_noninteractive_skip_is_explicit(checked_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(checked_file.parent)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected initializer"))
    data = invoke("auth", "--mode", "multi_user")
    assert any(a.get("authnz_initializer", {}).get("status") == "skipped_non_interactive" for a in data["actions"])


@pytest.fixture
def checked_file(tmp_path: Path) -> Path:
    path = tmp_path / ".env"
    path.write_text("DATABASE_URL=postgresql://localhost/example\n")
    return path


@pytest.mark.parametrize("unavailable", [True, False])
def test_db_checks_the_selected_postgres_instance_only(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, unavailable: bool
) -> None:
    import asyncpg

    url = "postgresql://wizard:example-credential@localhost/selected"
    checkout.write_text(f"AUTH_MODE=multi_user\nDATABASE_URL={url}\nUSER_DB_BASE_DIR={checkout.parent / 'users'}\n")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./other.db")
    calls = []

    async def close(**kwargs):
        calls.append("closed")

    async def connect(dsn, **kwargs):
        calls.append(dsn)
        if unavailable:
            raise asyncpg.PostgresError("example-credential")
        return SimpleNamespace(close=close)

    monkeypatch.setattr(asyncpg, "connect", connect)
    result = runner.invoke(cli.app, ["db", "--json"])
    assert calls == ([url] if unavailable else [url, "closed"])
    assert (result.exit_code == 0) != unavailable
    assert "example-credential" not in result.output
    assert json.loads(result.output)["status"] == ("error" if unavailable else "ok")


@pytest.mark.parametrize("invalid", ["SINGLE_USER_FIXED_ID=bad", "USER_DB_BASE_DIR=../outside"])
def test_bad_user_storage_settings_fail_before_creating_an_auth_database(checkout: Path, invalid: str) -> None:
    checkout.write_text(f"AUTH_MODE=single_user\nDATABASE_URL=sqlite:///./chosen.db\n{invalid}\n")
    result = runner.invoke(cli.app, ["db", "--json"])
    assert result.exit_code == 2
    data = json.loads(result.output)
    assert data["status"] == "error" and data["paths"]["env"] == str(checkout)
    assert not (checkout.parents[2] / "chosen.db").exists()
