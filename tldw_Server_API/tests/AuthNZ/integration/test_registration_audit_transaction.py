"""Observe committed registration state independently of the writer's transaction."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.services.registration_service import RegistrationService

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _check_registration(pool: DatabasePool, observer: Any, root: Path, failure: str) -> None:
    """Only the audit write is optional. A lost transaction must never report success."""
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    creator = await users.create_user("invite-owner", "owner@example.org", "fixture-hash", role="admin")
    settings = SimpleNamespace(
        ENABLE_REGISTRATION=True,
        REQUIRE_REGISTRATION_CODE=True,
        DEFAULT_USER_ROLE="user",
        DEFAULT_STORAGE_QUOTA_MB=1024,
        ENABLE_ORG_SCOPED_REGISTRATION_CODES=False,
        REGISTRATION_CODE_DEFAULT_EXPIRY_DAYS=7,
        USER_DATA_BASE_PATH=root / "users",
        CHROMADB_BASE_PATH=root / "vectors",
    )
    passwords = SimpleNamespace(validate_password_strength=lambda *_: None, hash_password=lambda _: "fixture-hash")
    service = RegistrationService(db_pool=pool, password_service=passwords, settings=settings)
    invite = await service.create_registration_code(created_by=creator["id"])

    async def rows(query: str) -> list[tuple]:
        if pool.pool is not None:
            result = await observer.fetch(query)
        else:
            result = await observer.execute_fetchall(query)
        return [tuple(row) for row in result]

    registration = service.register_user(
        username="audit-member",
        email="member@example.org",
        password=secrets.token_urlsafe(),
        registration_code=invite["code"],
        source_request_id="signup-request",
    )
    account_query = "SELECT id FROM users WHERE username = 'audit-member'"
    uses_query = (
        "SELECT times_used FROM registration_codes "
        "WHERE created_by = (SELECT id FROM users WHERE username = 'invite-owner')"
    )
    if failure in ("transaction", "history"):
        # Password history is mandatory: a missing row would let the password be reused.
        with pytest.raises(TransactionError):
            await registration
        assert await rows(account_query) == []
        assert await rows(uses_query) == [(0,)]
        assert not list(settings.USER_DATA_BASE_PATH.glob("*"))
        assert not list(settings.CHROMADB_BASE_PATH.glob("*"))
        return

    account = await registration
    user_id = account["user_id"]
    assert await rows(account_query) == [(user_id,)]
    assert await rows(uses_query) == [(1,)]
    assert (settings.USER_DATA_BASE_PATH / str(user_id) / "media").is_dir()
    assert (settings.CHROMADB_BASE_PATH / str(user_id)).is_dir()
    assert await rows(
        "SELECT r.name FROM roles r JOIN user_roles ur ON ur.role_id = r.id "
        "JOIN users u ON u.id = ur.user_id WHERE u.username = 'audit-member'"
    ) == [("user",)]
    assert await rows(
        "SELECT h.user_id FROM password_history h JOIN users u ON u.id = h.user_id WHERE u.username = 'audit-member'"
    ) == [(user_id,)]
    events = await rows(
        "SELECT a.user_id, a.resource_type, a.resource_id, a.status, a.details "
        "FROM audit_logs a JOIN users u ON u.id = a.user_id "
        "WHERE u.username = 'audit-member' AND a.action = 'user_registered'"
    )
    if failure == "audit":
        assert events == []
        return
    assert len(events) == 1
    assert events[0][:4] == (user_id, "user", user_id, "success")
    details = json.loads(events[0][4])
    assert details["request_id"] == "signup-request"
    assert details["used_registration_code"] is True
    assert details["registration_code_id"] == invite["id"]
    assert invite["code"] not in events[0][4]


@pytest.mark.parametrize("failure", ["none", "audit", "history", "transaction"])
async def test_sqlite_registration_audit(tmp_path: Path, failure: str) -> None:
    """FAIL leaves the row inserted unless a savepoint explicitly rolls it back."""
    path = tmp_path / "auth.db"
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{path}"))
    await pool.initialize()
    try:
        async with aiosqlite.connect(path) as observer:
            if failure == "audit":
                await observer.execute(
                    "CREATE TRIGGER reject_audit AFTER INSERT ON audit_logs "
                    "BEGIN SELECT RAISE(FAIL, 'audit refused'); END"
                )
            elif failure == "history":
                await observer.execute(
                    "CREATE TRIGGER reject_history AFTER INSERT ON password_history "
                    "BEGIN SELECT RAISE(FAIL, 'history refused'); END"
                )
            elif failure == "transaction":
                await observer.execute(
                    "CREATE TRIGGER abort_signup AFTER INSERT ON audit_logs "
                    "BEGIN SELECT RAISE(ROLLBACK, 'transaction lost'); END"
                )
            await _check_registration(pool, observer, tmp_path, failure)
    finally:
        await pool.close()


@pytest.mark.parametrize("failure", ["none", "audit", "history"])
async def test_postgres_registration_audit(
    isolated_test_environment, fresh_services, tmp_path: Path, failure: str
) -> None:
    """A rejected statement must not silently roll back the outer PostgreSQL transaction."""
    _, database = isolated_test_environment
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT current_database()") == database
    observer = await asyncpg.connect(os.environ["TEST_DATABASE_URL"])
    try:
        assert await observer.fetchval("SELECT current_database()") == database
        if failure == "audit":
            await observer.execute(
                "ALTER TABLE audit_logs ADD CONSTRAINT reject_registration CHECK (action <> 'user_registered')"
            )
        elif failure == "history":
            await observer.execute(
                "ALTER TABLE password_history ADD CONSTRAINT reject_history "
                "CHECK (password_hash <> 'fixture-hash') NOT VALID"
            )
        await _check_registration(pool, observer, tmp_path, failure)
    finally:
        await observer.close()
