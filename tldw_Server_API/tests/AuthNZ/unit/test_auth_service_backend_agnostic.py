from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import (
    ProfileUserWriteRejected,
    _guard_sql,
)
from tldw_Server_API.app.services import auth_service


_DOLLAR_PARAM = re.compile(r"\$\d+")


def _profile_candidate(user_id: int) -> list[dict[str, Any]]:
    return [
        {
            "source_tag": "user",
            "source_id": user_id,
            "candidate_value": datetime(2026, 2, 9, 11, 0, tzinfo=timezone.utc),
        }
    ]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_auth_service_profile_writes_use_sqlite_pool_transaction(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    pool = DatabasePool(
        Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}")
    )
    await pool.initialize()
    try:
        users = UsersDB(pool)
        await users.initialize(ensure_schema=False)
        seed_hash = "hash"
        user = await users.create_user(
            username="sqlite-profile-service",
            email="sqlite-profile-service@example.com",
            password_hash=seed_hash,
        )
        user_id = int(user["id"])
        now = datetime(2026, 7, 5, 6, 25, 52, tzinfo=timezone.utc)

        changed = await auth_service.verify_user_email_once(
            pool,
            user_id=user_id,
            email="sqlite-profile-service@example.com",
            now_utc=now,
        )
        assert changed == 1
        await auth_service.mark_user_verified(pool, user_id=user_id, now_utc=now)
        await auth_service.update_user_last_login(pool, user_id=user_id, now=now)

        row = await pool.fetchone(
            "SELECT is_verified, last_login, profile_version FROM users WHERE id = ?",
            user_id,
        )
        assert bool(row["is_verified"]) is True
        assert row["last_login"] is not None
        assert row["profile_version"] is not None
    finally:
        await pool.close()


class _Cursor:
    def __init__(self, row: Any) -> None:
        self._row = row

    async def fetchone(self) -> Any:
        return self._row


class _SqliteAdapterConn:
    """Models the backend-specific SQLite adapter contract.

    Mirrors AuthNZ's guarded SQLite connection: variadic ``execute`` with
    ``$N`` -> ``?`` normalization performed inside the adapter, and cursors
    exposing ``fetchone`` for single-row reads.
    """

    def __init__(self, row: Any = None) -> None:
        self._row = row
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *params: Any) -> _Cursor:
        self.calls.append((_DOLLAR_PARAM.sub("?", query), params))
        return _Cursor(self._row)


@pytest.mark.unit
def test_versioned_user_gateway_prefers_explicit_sqlite_backend_marker() -> None:
    class _SqliteAdapterWithFetch:
        _authnz_profile_user_backend = "sqlite"

        async def fetch(self, query: str, *args: Any) -> list[Any]:
            del query, args
            return []

    gateway = auth_service._versioned_user_gateway(_SqliteAdapterWithFetch())

    assert gateway.backend == "sqlite"


@pytest.mark.unit
@pytest.mark.parametrize("marker", ["mysql", 1])
def test_versioned_user_gateway_rejects_invalid_backend_marker(marker: Any) -> None:
    class _InvalidBackendAdapter:
        _authnz_profile_user_backend = marker

    with pytest.raises(ProfileUserWriteRejected):
        auth_service._versioned_user_gateway(_InvalidBackendAdapter())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_fetch_user_by_login_identifier_prefers_fetchrow() -> None:
    db = AsyncMock()
    db.fetchrow = AsyncMock(return_value={"id": 7, "username": "alice"})

    result = await auth_service.fetch_user_by_login_identifier(db, "Alice@Example.com")

    assert result == {"id": 7, "username": "alice"}
    db.fetchrow.assert_awaited_once_with(
        "SELECT * FROM users WHERE lower(username) = $1 OR lower(email) = $2 ORDER BY id",
        "alice@example.com",
        "alice@example.com",
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_raw_sqlite_execute_signature_is_no_longer_shimmed() -> None:
    class _RawSqliteSignatureConn:
        async def execute(self, query: str, params: tuple[Any, ...]) -> _Cursor:  # noqa: ARG002
            raise AssertionError("compat shim must not retry execute(query, tuple(params))")

    with pytest.raises(TypeError):
        await auth_service.fetch_user_by_login_identifier(_RawSqliteSignatureConn(), "bob")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_fetch_user_by_login_identifier_sqlite_adapter_uses_fetchone() -> None:
    db = _SqliteAdapterConn(row={"id": 3, "username": "bob"})

    result = await auth_service.fetch_user_by_login_identifier(db, "BOB")

    assert result == {"id": 3, "username": "bob"}
    assert db.calls == [
        (
            "SELECT * FROM users WHERE lower(username) = ? OR lower(email) = ? ORDER BY id",
            ("bob", "bob"),
        )
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_user_password_hash_commits_sqlite_adapter_connection() -> None:
    class _CommittingSqliteAdapter(_SqliteAdapterConn):
        def __init__(self) -> None:
            super().__init__()
            self.commits = 0

        async def commit(self) -> None:
            self.commits += 1

    db = _CommittingSqliteAdapter()

    await auth_service.update_user_password_hash(db, 42, "new-hash", verified_hash="old-hash")

    assert db.calls == [("UPDATE users SET password_hash = ? WHERE id = ? AND password_hash = ?", ("new-hash", 42, "old-hash"))]
    assert db.commits == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_fetch_active_user_by_id_normalizes_sqlite_tuple_boolean() -> None:
    db = _SqliteAdapterConn(
        row=(
            9,
            "f7d8d7ac-2c08-4f50-92dd-111111111111",
            "carol",
            "carol@example.com",
            "hash",
            "user",
            1,
            0,
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00",
            "2026-01-01T00:00:00",
            1024,
            12.5,
        )
    )

    result = await auth_service.fetch_active_user_by_id(db, 9)

    assert result is not None
    assert result["id"] == 9
    assert result["is_active"] is True
    assert result["username"] == "carol"
    assert db.calls == [("SELECT * FROM users WHERE id = ? AND is_active = ?", (9, True))]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_user_last_login_uses_adapter_query_shape() -> None:
    now = datetime(2026, 2, 9, 12, 0, 0)
    expected_now = now.replace(tzinfo=timezone.utc)
    db = AsyncMock()
    identity = object()
    db._authnz_profile_user_backend = "postgres"
    db._authnz_profile_user_guard_identity = identity
    executed: list[tuple[str, tuple[Any, ...]]] = []

    async def _execute(statement: Any, *parameters: Any) -> str:
        executed.append(
            (
                _guard_sql(
                    statement,
                    backend="postgres",
                    connection_identity=identity,
                    operation="execute",
                ),
                parameters,
            )
        )
        return "UPDATE 1"

    db.execute = AsyncMock(side_effect=_execute)
    db.fetch = AsyncMock(return_value=_profile_candidate(17))
    db.commit = AsyncMock()

    await auth_service.update_user_last_login(db, 17, now)

    assert (
        "UPDATE public.users SET last_login = $1 WHERE id = $2",
        (expected_now, 17),
    ) in executed
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_managed_sqlite_service_does_not_commit_caller_transaction() -> None:
    class _ManagedSqliteAdapter(_SqliteAdapterConn):
        _authnz_profile_user_backend = "sqlite"
        _authnz_profile_user_guard_identity = object()

        def __init__(self) -> None:
            super().__init__()
            self.commits = 0

        async def commit(self) -> None:
            self.commits += 1

    db = _ManagedSqliteAdapter()

    await auth_service.update_user_password_hash(db, 42, "new-hash", verified_hash="old-hash")

    assert db.calls == [("UPDATE users SET password_hash = ? WHERE id = ? AND password_hash = ?", ("new-hash", 42, "old-hash"))]
    assert db.commits == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_store_password_reset_token_sqlite_adapter_normalizes_placeholders() -> None:
    class _CommittingSqliteAdapter(_SqliteAdapterConn):
        def __init__(self) -> None:
            super().__init__()
            self.commits = 0

        async def commit(self) -> None:
            self.commits += 1

    db = _CommittingSqliteAdapter()
    expires = datetime(2026, 2, 9, 12, 30, 0)

    await auth_service.store_password_reset_token(
        db,
        user_id=7,
        token_hash="tok-hash",
        expires_at=expires,
        ip_address="203.0.113.9",
    )

    assert len(db.calls) == 1
    query, params = db.calls[0]
    assert "INSERT INTO password_reset_tokens" in query
    assert "VALUES (?, ?, ?, ?)" in query
    assert params == (7, "tok-hash", expires, "203.0.113.9")
    assert db.commits == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_fetch_password_reset_token_record_sqlite_adapter_dynamic_in_clause() -> None:
    db = _SqliteAdapterConn(row=(55, None))

    token_id, used_at = await auth_service.fetch_password_reset_token_record(
        db,
        user_id=4,
        hash_candidates=["h1", "h2"],
    )

    assert token_id == 55
    assert used_at is None
    assert len(db.calls) == 1
    query, params = db.calls[0]
    assert "FROM password_reset_tokens" in query
    assert "token_hash IN (?, ?)" in query
    assert params == (4, "h1", "h2")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_verify_user_email_once_uses_postgres_update_count_when_available() -> None:
    db = AsyncMock()
    db.execute = AsyncMock(return_value="UPDATE 1")
    db.fetch = AsyncMock(return_value=_profile_candidate(9))
    db.fetchrow = AsyncMock()
    db.commit = AsyncMock()

    updated = await auth_service.verify_user_email_once(
        db,
        user_id=9,
        email="User@Example.com",
        now_utc=datetime(2026, 2, 9, 13, 0, 0),
    )

    assert updated == 1
    update_parameters = db.execute.await_args_list[0].args[1:]
    assert update_parameters[1] == datetime(
        2026,
        2,
        9,
        13,
        0,
        tzinfo=timezone.utc,
    )
    db.fetchrow.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mark_user_verified_normalizes_naive_postgres_timestamp_to_utc() -> None:
    db = AsyncMock()
    db._authnz_profile_user_backend = "postgres"
    db.execute = AsyncMock(return_value="UPDATE 1")
    db.fetch = AsyncMock(return_value=_profile_candidate(11))

    await auth_service.mark_user_verified(
        db,
        user_id=11,
        now_utc=datetime(2026, 2, 9, 14, 0, 0),
    )

    update_parameters = db.execute.await_args_list[0].args[1:]
    assert update_parameters[1] == datetime(
        2026,
        2,
        9,
        14,
        0,
        tzinfo=timezone.utc,
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_apply_password_reset_normalizes_naive_postgres_timestamps_to_utc(monkeypatch) -> None:
    calls = []

    async def execute(sql: str, *params: Any) -> str:
        calls.append((sql, params))
        return "UPDATE 1"

    async def revoke(user_id: int, reason: str, *, conn: Any) -> None:
        calls.append(("revoke", (user_id, reason, conn)))

    db = SimpleNamespace(_authnz_profile_user_backend="postgres", execute=execute)
    blacklist = SimpleNamespace(revoke_all_user_tokens=revoke)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: blacklist)

    applied = await auth_service.apply_password_reset(
        db,
        user_id=12,
        new_password_hash="hash",
        token_record_id=34,
        now_utc=datetime(2026, 2, 9, 15, 0, 0),
    )

    expected = datetime(2026, 2, 9, 15, 0, tzinfo=timezone.utc)
    claim, active, password, revoked, history, _prune = calls
    assert applied is True
    assert claim[1] == (expected, 34, 12)  # spent token's used_at, only for its owner
    assert "is_active = TRUE" in active[0]
    assert password[1][1] == expected  # account's updated_at
    assert revoked == ("revoke", (12, "Password reset", db))
    assert "INSERT INTO password_history" in history[0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_verify_user_email_once_preserves_zero_for_missing_user() -> None:
    db = AsyncMock()
    db.fetch = AsyncMock(return_value=[])
    db.execute = AsyncMock()
    db.commit = AsyncMock()

    updated = await auth_service.verify_user_email_once(
        db,
        user_id=404,
        email="missing@example.com",
        now_utc=datetime(2026, 2, 9, 13, 0, 0),
    )

    assert updated == 0
    db.execute.assert_not_awaited()
    db.commit.assert_awaited_once_with()
