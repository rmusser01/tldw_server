"""Lock and unlock helpers for the account-lock tests (TASK-15679; not a test module)."""

from __future__ import annotations

import re

import pyotp
import pytest

from tldw_Server_API.app.core.AuthNZ import email_service
from tldw_Server_API.app.core.AuthNZ.account_lock import ACCOUNT_LOCK_REVOKE_REASON, clear_lock, set_lock
from tldw_Server_API.app.core.AuthNZ.session_manager import SessionManager, get_session_manager
from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.DB_Management import DB_Manager


async def lock_user(user_id: int) -> None:
    """Lock the account and sign every session out, as the lock endpoint does."""
    assert await set_lock(user_id) is not None, "the account was already locked"
    await (await get_session_manager()).revoke_all_user_sessions(user_id, reason=ACCOUNT_LOCK_REVOKE_REASON)


async def unlock_user(user_id: int) -> None:
    """Unlock the account; returns once every token minted before it is older than credentials_valid_after."""
    assert await clear_lock(user_id) is not None, "the account was not locked"


async def enable_mfa_for(user_id: int, monkeypatch) -> str:
    """Turn TOTP on for the user, with the one backup code ``backup-code-1``; returns the TOTP secret.

    A test that signs in over HTTP turns it off again with ``disable_mfa_for``. Nothing resets the process's MFA
    service between tests: it stays bound to this test's database file, and the next test's password sign-in
    reads the user with the same id there. Left on, MFA would answer that sign-in with a challenge.
    """
    from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module

    monkeypatch.setattr(mfa_module, "_mfa_service", None)  # a previous test's would hold another database
    secret = pyotp.random_base32()
    service = mfa_module.get_mfa_service()
    await service.initialize()
    assert await service.enable_mfa(user_id, secret, ["backup-code-1"])
    return secret


async def disable_mfa_for(user_id: int) -> None:
    """Turn MFA off for the user, whatever state it is in."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo

    await AuthnzMfaRepo(await get_db_pool()).clear_mfa_config(user_id=user_id, updated_at=datetime.now(timezone.utc))


def take_back_before_the_next_session(monkeypatch, user_id: int, address: str) -> list:
    """Make the next session insert wait for a whole take-back to ``address``; the list gets its result.

    The sign-in has already read the account and verified its credential when the take-back runs.
    """
    real_create_session = SessionManager.create_session
    took_back: list = []

    async def _take_back_first(self, *args, **kwargs):
        if not took_back:
            took_back.append(await clear_lock(user_id, take_back=address))
        return await real_create_session(self, *args, **kwargs)

    monkeypatch.setattr(SessionManager, "create_session", _take_back_first)
    return took_back


def assert_locked(response) -> None:
    """The 423 a locked account gets, with its machine-readable code."""
    assert response.status_code == 423, response.text
    assert response.json()["detail"]["code"] == "account_locked"


@pytest.fixture
def lockable(monkeypatch):
    """SMTP mail with a public URL, delivery captured: the list of ``(to_address, plain_text_body)`` sent."""
    monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
    monkeypatch.setenv("PUBLIC_WEB_BASE_URL", "https://app.example.com")
    monkeypatch.setattr(email_service, "_email_service", None)
    outbox: list[tuple[str, str]] = []

    def _capture(self, message) -> None:
        plain = message.get_payload()[0].get_payload(decode=True).decode()
        outbox.append((message["To"], plain))

    monkeypatch.setattr(email_service.EmailService, "_deliver_smtp_message", _capture)
    yield outbox
    email_service._email_service = None


def unlock_token_from(outbox: list[tuple[str, str]], address: str) -> str:
    """The ``token=`` value of the unlock link mailed to ``address``."""
    body = next(text for to, text in outbox if to == address)
    return re.search(r"token=([\w.\-]+)", body).group(1)


@pytest.fixture(autouse=True)
def take_back_stores_in_tmp(tmp_path, monkeypatch):
    """Point every store a take-back sweep can open at ``tmp_path`` (TASK-15683).

    Without it a take-back in a test would open the developer's own ACP, Jobs and workflows databases. The content
    backend resolves to none, so the workflows store is a SQLite file here also on a machine whose environment
    names a PostgreSQL content database (the sweep cancels runs and deletes retry rows by user id).
    """
    monkeypatch.delenv("TLDW_CONTENT_DB_BACKEND", raising=False)  # the notification store reads it itself
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(DB_Manager, "_ensure_content_backend_loaded", lambda: None)
    base = tmp_path / "user_databases"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    monkeypatch.setitem(app_settings, "USER_DB_BASE_DIR", str(base))
    monkeypatch.setenv("ACP_SESSIONS_DB_PATH", str(tmp_path / "acp_sessions.db"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setattr(DB_Manager, "single_user_workflows_path", str(tmp_path / "workflows.db"))
