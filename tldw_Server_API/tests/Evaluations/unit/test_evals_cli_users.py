"""Verify the registered evaluation commands against separate accounting stores."""

import asyncio
import json
import sqlite3
import subprocess  # nosec B404 - exercise the CLI with the installed interpreter
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Evaluations import user_rate_limiter as accounting
from tldw_Server_API.cli.evals_cli import main

pytestmark = pytest.mark.unit


@pytest.fixture
def owners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "false")
    monkeypatch.setattr(accounting, "ResourceDailyLedger", None)
    for owner, tokens in (("12", 70), ("8", 30)):
        limiter = accounting.UserRateLimiter(str(DatabasePaths.get_evaluations_db_path(owner)))
        assert asyncio.run(limiter.upgrade_user_tier(owner, accounting.UserTier.BASIC))
        asyncio.run(limiter.record_actual_usage(owner, "test", tokens))
    # Importing the legacy global limiter can initialize an otherwise unused store.
    accounting.UserRateLimiter(str(DatabasePaths.get_evaluations_db_path(99)))
    return tmp_path


def _users(*args: str):
    return CliRunner().invoke(main, ["--quiet", "users", *args])


def test_tier_change_is_durable_and_scoped(owners: Path) -> None:
    result = _users("set-tier", "12", "premium")
    assert result.exit_code == 0, result.output
    child = subprocess.run(  # nosec B603 - fixed interpreter, module and arguments
        [sys.executable, "-m", "tldw_Server_API.cli.evals_cli", "--quiet", "users", "list", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    assert json.loads(child.stdout) == [
        {"user_id": "8", "tier": "basic"},
        {"user_id": "12", "tier": "premium"},
    ]
    for owner, tier, tokens in (("12", "premium", 70), ("8", "basic", 30)):
        result = _users("limits", owner, "--format", "json")
        assert result.exit_code == 0, result.output
        summary = json.loads(result.stdout)
        assert summary["user_id"] == owner
        assert summary["tier"] == tier
        assert summary["usage"]["today"]["tokens"] == tokens
        assert summary["remaining"]["daily_tokens"] is None


def test_reset_is_explicitly_unsupported_and_keeps_usage(owners: Path) -> None:
    result = _users("reset", "8")
    assert result.exit_code == 1
    assert "Reset is unsupported" in result.output
    result = _users("limits", "8", "--format", "json")
    assert result.exit_code == 0
    assert json.loads(result.stdout)["usage"]["today"]["tokens"] == 30


@pytest.mark.parametrize("args", [("limits", "0"), ("limits", "abc"), ("set-tier", "8", "platinum")])
def test_invalid_arguments_are_usage_errors(owners: Path, args: tuple[str, ...]) -> None:
    assert _users(*args).exit_code == 2


def test_missing_account_is_not_provisioned(owners: Path) -> None:
    assert _users("set-tier", "42", "basic").exit_code == 1
    assert not (owners / "42").exists()
    result = _users("limits", "99")
    assert result.exit_code == 1
    assert "No evaluation accounting" in result.output
    listed = _users("list")
    assert listed.exit_code == 0
    assert "basic" in listed.output and "99" not in listed.output


def test_list_reports_store_failure_instead_of_empty_success(owners: Path) -> None:
    DatabasePaths.get_evaluations_db_path(23).write_bytes(b"not a database")
    result = _users("list", "--format", "json")
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert result.stdout == ""


def test_failed_tier_write_is_not_success(owners: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(self, user_id, new_tier):
        return False

    monkeypatch.setattr(accounting.UserRateLimiter, "upgrade_user_tier", reject)
    result = _users("set-tier", "8", "enterprise")
    assert result.exit_code == 1
    assert "Failed to set tier" in result.output
    assert "tier set" not in result.output


def test_discovery_requires_matching_owner_and_accepts_usage_only(owners: Path) -> None:
    other = accounting.UserRateLimiter(str(DatabasePaths.get_evaluations_db_path(99)))
    assert asyncio.run(other.upgrade_user_tier("8", accounting.UserTier.ENTERPRISE))
    assert _users("limits", "99").exit_code == 1
    asyncio.run(other.record_actual_usage("99", "test", 55))
    result = _users("limits", "99", "--format", "json")
    assert result.exit_code == 0
    summary = json.loads(result.stdout)
    assert summary["user_id"] == "99"
    assert summary["tier"] == "free"
    assert summary["usage"]["today"]["tokens"] == 55


def test_selected_file_cannot_redirect_accounting(owners: Path) -> None:
    path = DatabasePaths.resolve_evaluations_db_path("8")
    result = CliRunner().invoke(main, ["--db-path", str(path), "users", "set-tier", "12", "free"])
    assert result.exit_code == 2
    assert "--db-path" in result.output
    assert "basic" in _users("limits", "12").output


@pytest.mark.parametrize("args", [("list",), ("limits", "99")])
def test_inspecting_usage_only_account_preserves_missing_grant(owners: Path, args: tuple[str, ...]) -> None:
    path = DatabasePaths.resolve_evaluations_db_path(99)
    limiter = accounting.UserRateLimiter(str(path))
    asyncio.run(limiter.record_actual_usage("99", "test", 55))
    result = _users(*args, "--format", "json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    if args == ("list",):
        assert {"user_id": "99", "tier": "free"} in data
    else:
        assert data["tier"] == "free"
        assert data["usage"]["today"]["tokens"] == 55
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT tier FROM user_rate_limits WHERE user_id = '99'").fetchone() is None


def test_limits_reports_effective_tier_without_overwriting_expired_grant(owners: Path) -> None:
    path = DatabasePaths.resolve_evaluations_db_path(8)
    limiter = accounting.UserRateLimiter(str(path))
    expired = datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert asyncio.run(limiter.upgrade_user_tier("8", accounting.UserTier.PREMIUM, expires_at=expired))
    result = _users("limits", "8", "--format", "json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["tier"] == "free"
    with closing(sqlite3.connect(path)) as conn:
        grant = conn.execute("SELECT tier, expires_at FROM user_rate_limits WHERE user_id = '8'").fetchone()
    assert grant == ("premium", expired.isoformat(sep=" "))
