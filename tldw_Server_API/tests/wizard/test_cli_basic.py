from __future__ import annotations

import os
import subprocess  # nosec B404 - runs this repository's own CLI
import sys
from types import SimpleNamespace

import pytest

from tldw_Server_API.cli.wizard import cli as wizard_cli
from tldw_Server_API.cli.wizard.cli import app
from tldw_Server_API.tests.wizard.cli_runner import CliRunner
from tldw_Server_API.tests.wizard.helpers import (
    assert_action_field,
    assert_action_fields,
    assert_wizard_error,
    assert_wizard_json,
)

runner = CliRunner()


def test_init_dry_run_json():
    result = runner.invoke(app, ["init", "--dry-run", "--json"])  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    data = assert_wizard_json(result.output, command="init", status="ok")
    assert "facts" in data
    assert "actions" in data


def test_init_dry_run_honors_env_file_without_profile(tmp_path):
    env_path = tmp_path / "custom.env"

    result = runner.invoke(app, ["init", "--env-file", str(env_path), "--dry-run", "--json"])  # type: ignore[arg-type]

    assert result.exit_code == 0, result.output
    data = assert_wizard_json(result.output, command="init", status="ok")
    assert data["paths"]["env"] == str(env_path)


def test_init_dry_run_env_file_preserves_single_user_key_over_shell(tmp_path):
    env_path = tmp_path / "custom.env"
    env_path.write_text("AUTH_MODE=single_user\nSINGLE_USER_API_KEY=file-key-1234567890\n", encoding="utf-8")

    result = runner.invoke(
        app,
        ["init", "--env-file", str(env_path), "--dry-run", "--json"],
        env={"SINGLE_USER_API_KEY": "shell-key-should-not-write"},
    )

    assert result.exit_code == 0, result.output
    assert "shell-key-should-not-write" not in result.output
    payload = assert_wizard_json(result.output, command="init", status="ok")
    actions = payload.get("actions") or []
    set_env = next(action["set_env"] for action in actions if "set_env" in action)
    assert set_env["SINGLE_USER_API_KEY"] == "***************7890"


def test_auth_single_user_json():
    result = runner.invoke(app, ["auth", "--mode", "single_user", "--json", "--dry-run"])  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    data = assert_wizard_json(result.output, command="auth", status="ok")
    assert data.get("mode") == "single_user"


def test_verify_json(monkeypatch):
    def probe(url: str, path: str, *, timeout: float = 2.0):
        return {"url": f"{url}{path}", "status_code": 200, "ok": True}

    monkeypatch.setattr(wizard_cli, "_probe_endpoint", probe)

    result = runner.invoke(app, ["verify", "--json"])  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    data = assert_wizard_json(result.output, command="verify", status="ok")
    assert "facts" in data


def test_verify_dry_run_json(monkeypatch):
    def probe(*_args, **_kwargs):
        raise AssertionError("unexpected probe in dry-run")

    def start_ephemeral(*_args, **_kwargs):
        raise AssertionError("unexpected server spawn in dry-run")

    monkeypatch.setattr(wizard_cli, "_probe_endpoint", probe)
    monkeypatch.setattr(wizard_cli, "_start_ephemeral_server", start_ephemeral)

    result = runner.invoke(app, ["verify", "--json", "--dry-run"])  # type: ignore[arg-type]
    assert result.exit_code == 0, result.output
    payload = assert_wizard_json(result.output, command="verify", status="ok")
    assert payload.get("dry_run") is True
    actions = payload.get("actions") or []
    assert_action_field(actions, "server", "mode", "dry_run")


def test_init_multi_user_missing_database_url_errors():
    with runner.isolated_filesystem():
        result = runner.invoke(
            app,
            ["init", "--dry-run", "--json"],
            env={"AUTH_MODE": "multi_user", "DATABASE_URL": ""},
        )
        assert result.exit_code == 2, result.output
        payload = assert_wizard_json(result.output, command="init", status="error")
        assert_wizard_error(payload, action_key="validate_database_url")
        actions = payload.get("actions") or []
        assert_action_fields(actions, "validate_database_url", {"present": False, "valid": False})


def test_init_local_initializer_uses_resolved_env_file_values(tmp_path, monkeypatch):
    env_path = tmp_path / "custom.env"
    env_path.write_text(
        "AUTH_MODE=multi_user\nDATABASE_URL=postgresql://custom_user:secret@localhost:5432/custom_db\n",
        encoding="utf-8",
    )
    seen: dict[str, str] = {}

    def fake_run(_cmd, *, check, env=None, stdout=None, stderr=None):
        assert check is False
        assert env is not None
        seen.update(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(wizard_cli.subprocess, "run", fake_run)

    result = runner.invoke(
        app,
        ["init", "--env-file", str(env_path), "--yes", "--no-format", "--json"],
    )

    assert result.exit_code == 0, result.output
    assert seen["AUTH_MODE"] == "multi_user"
    assert seen["DATABASE_URL"] == "postgresql://custom_user:secret@localhost:5432/custom_db"


@pytest.mark.parametrize(
    ("settings", "uses_postgres"),
    [
        ("DATABASE_URL=postgresql://unused.invalid/auth\n", False),
        ("DATABASE_URL=postgresql://unused.invalid/auth\nTLDW_USER_DB_BACKEND=postgresql\n", True),
        ("DATABASE_URL=mysql://unused.invalid/auth\n", False),
        ("POSTGRES_USER=u\nPOSTGRES_PASSWORD=unused\nPOSTGRES_DB=d\nTLDW_USER_DB_BACKEND=postgresql\n", False),
    ],
    ids=["ignored-postgres", "selected-postgres", "ignored-mysql", "multi-user-fields"],
)
def test_db_checks_the_database_the_single_user_server_uses(tmp_path, monkeypatch, settings, uses_postgres):
    """The server ignores another database's URL unless PostgreSQL is selected, so the command must too."""
    from tldw_Server_API.app.core.AuthNZ import database

    # Outside tests: the fallback keeps a PostgreSQL URL under pytest.
    monkeypatch.setattr(database, "is_test_mode", lambda: False)
    monkeypatch.setattr(database, "is_explicit_pytest_runtime", lambda: False)
    monkeypatch.delenv("TLDW_USER_DB_BACKEND", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env_path = tmp_path / "custom.env"
    env_path.write_text("AUTH_MODE=single_user\n" + settings, encoding="utf-8")

    result = runner.invoke(app, ["db", "--env-file", str(env_path), "--dry-run", "--json"])

    assert result.exit_code == 0, result.output
    actions = assert_wizard_json(result.output, command="db", status="ok")["actions"]
    assert any("postgres_check" in action for action in actions) is uses_postgres
    assert any("authnz_db" in action for action in actions) is not uses_postgres


def test_db_keeps_an_explicit_env_file_apart_from_the_default_one(tmp_path):
    """Importing server code loads the default env file, which must not redirect the selected deployment."""
    (tmp_path / "default.env").write_text(
        f"USER_DB_BASE_DIR={tmp_path / 'other-deployment'}\nSINGLE_USER_FIXED_ID=77\n", encoding="utf-8"
    )
    (tmp_path / "selected.env").write_text(
        "AUTH_MODE=single_user\nDATABASE_URL=sqlite:///./Databases/users.db\n", encoding="utf-8"
    )

    # A new process, because pytest has already imported the server's config.
    result = subprocess.run(
        [sys.executable, "-c", "from tldw_Server_API.cli.wizard.cli import app; app()"]
        + ["db", "--dry-run", "--json", "--env-file", str(tmp_path / "selected.env")],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TLDW_ENV_FILE": str(tmp_path / "default.env"),
            # Python needs it for sockets on Windows.
            **{key: os.environ[key] for key in ("SystemRoot",) if key in os.environ},
        },
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "Media_DB_v2.db" in result.stdout
    assert "other-deployment" not in result.stdout
