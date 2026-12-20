"""Verify operator reset exit codes and early refusals without a database."""

import secrets
import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ import reset_admin_password as cli


@pytest.mark.parametrize(("success", "code"), [(True, 0), (False, 1)])
def test_cli_returns_operator_reset_status(success, code, monkeypatch, capsys):
    password = secrets.token_hex(16)
    monkeypatch.setattr(sys, "argv", ["reset", "--username", "owner", "--new-password", password, "--disable-mfa"])
    reset = AsyncMock(return_value=success)
    monkeypatch.setattr(cli, "reset_user_password", reset)
    with pytest.raises(SystemExit) as exit_status:
        cli.main()
    assert exit_status.value.code == code
    reset.assert_awaited_once_with(username="owner", new_password=password, disable_mfa=True)
    output = capsys.readouterr()
    assert password not in output.out + output.err


@pytest.mark.asyncio
async def test_operator_reset_refuses_single_user_mode(monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(AUTH_MODE="single_user"))
    lookup = AsyncMock()
    monkeypatch.setattr(cli, "get_users_db", lookup)
    assert not await cli.reset_user_password("owner", "configured-test-input")
    lookup.assert_not_awaited()
    output = capsys.readouterr()
    assert "multi_user" in output.out
    assert "configured-test-input" not in output.out + output.err


@pytest.mark.asyncio
async def test_operator_reset_refuses_an_account_removed_during_hashing(monkeypatch):
    """A zero-row password update cannot look successful or revoke unrelated sessions."""
    from tldw_Server_API.app.core.AuthNZ.password_service import replace_password_and_revoke_sessions

    connection = AsyncMock()
    connection.execute.return_value = "UPDATE 0"
    blacklist = AsyncMock()
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: blacklist)
    with pytest.raises(RuntimeError, match="did not update one account"):
        await replace_password_and_revoke_sessions(
            connection, user_id=12, new_password_hash=secrets.token_hex(16), now_utc=datetime.now(timezone.utc),
        )
    blacklist.revoke_all_user_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_operator_reset_requires_pool_before_hashing(monkeypatch):
    """Fail before processing a replacement password when no transaction can start."""
    from unittest.mock import Mock

    users = SimpleNamespace(db_pool=None, get_user_by_username=AsyncMock(return_value={"id": 12}))
    service = SimpleNamespace(min_length=10, hash_password=Mock())
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(AUTH_MODE="multi_user"))
    monkeypatch.setattr(cli, "get_users_db", AsyncMock(return_value=users))
    monkeypatch.setattr(cli, "PasswordService", lambda: service)
    assert not await cli.reset_user_password("owner", secrets.token_hex(16))
    service.hash_password.assert_not_called()
