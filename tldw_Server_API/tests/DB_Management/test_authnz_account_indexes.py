"""Account lookup index coverage across packaged and upgraded AuthNZ databases."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations, rollback_authnz_migrations
from tldw_Server_API.app.core.exceptions import SchemaReadinessError
from tldw_Server_API.app.services.auth_service import fetch_user_by_login_identifier

_SCHEMAS = Path(__file__).resolve().parents[2] / "Databases"
_SQLITE = _SCHEMAS / "SQLite/Schema/sqlite_users.sql"
_POSTGRES = _SCHEMAS / "Postgres/Schema/postgresql_users.sql"
_LOOKUPS = {"idx_users_username_lower", "idx_users_email_lower"}
_OLD_USERS = """
CREATE INDEX idx_users_username ON users(username);
CREATE INDEX idx_users_email ON users(email);
CREATE INDEX idx_users_uuid ON users(uuid);
"""
_HISTORY = """
INSERT INTO users(username, email, password_hash) VALUES
 ('Owner', 'shared@example.test', 'fixture'),
 ('SHARED@example.test', 'other@example.test', 'fixture'),
 ('owner', 'SHARED@example.test', 'fixture');
"""


def _sqlite_keys(conn: sqlite3.Connection, table: str, column: str) -> list[str]:
    names = []
    for name, in conn.execute("SELECT name FROM pragma_index_list(?)", (table,)):
        if conn.execute("SELECT name FROM pragma_index_info(?)", (name,)).fetchall() == [(column,)]:
            names.append(name)
    return names


def _assert_sqlite_keys(conn: sqlite3.Connection) -> None:
    for table, column in (
        ("users", "username"), ("users", "email"), ("users", "uuid"), ("api_keys", "key_hash"),
        ("password_reset_tokens", "token_hash"), ("email_verification_tokens", "token"),
    ):
        assert len(_sqlite_keys(conn, table, column)) == 1, (table, column)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO users(username,email,password_hash) VALUES ('Owner','new@example.test','fixture')")
    assert "SEARCH" in conn.execute("EXPLAIN QUERY PLAN SELECT * FROM users WHERE username = 'Owner'").fetchone()[3]


def test_packaged_sqlite_and_repeated_upgrade_remove_only_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "accounts.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(_SQLITE.read_text() + _HISTORY)
        _assert_sqlite_keys(conn)
        conn.executescript(_OLD_USERS + """
            CREATE INDEX idx_api_keys_key_hash ON api_keys(key_hash);
            CREATE INDEX idx_reset_tokens_hash ON password_reset_tokens(token_hash);
            CREATE INDEX idx_email_verification_tokens_token ON email_verification_tokens(token);
        """)
    for _ in range(2):
        apply_authnz_migrations(path)
        with sqlite3.connect(path) as conn:
            _assert_sqlite_keys(conn)
            assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 3


@pytest.mark.asyncio
async def test_migrated_sqlite_login_order_and_query_plan(tmp_path: Path) -> None:
    path = tmp_path / "accounts.db"
    apply_authnz_migrations(path, target_version=113)
    with sqlite3.connect(path) as conn:
        conn.executescript(_HISTORY)

    class Reader:
        async def fetchrow(self, query: str, *args: str) -> sqlite3.Row | None:
            self.query = query.replace("$1", "?").replace("$2", "?")
            return conn.execute(self.query, args).fetchone()

    reader = Reader()
    for version in (113, 114, 113, 114):
        if version == 113:
            rollback_authnz_migrations(path, target_version=113)
        else:
            apply_authnz_migrations(path)
        with sqlite3.connect(path) as conn:
            conn.row_factory = sqlite3.Row
            for key in (" Owner ", "Shared@EXAMPLE.test"):
                user = await fetch_user_by_login_identifier(reader, key)
                assert user and user["id"] == 1
            names = {row[1] for row in conn.execute("PRAGMA index_list(users)")}
            assert names & _LOOKUPS == (_LOOKUPS if version == 114 else set())
            if version == 113:
                continue
            for size in (500, 5000):
                conn.executemany(
                    "INSERT OR IGNORE INTO users(username,email,password_hash) VALUES (?,?,'fixture')",
                    ((f"name{i}", f"mail{i}@example.test") for i in range(size)),
                )
                conn.execute("ANALYZE")
                plan = list(conn.execute("EXPLAIN QUERY PLAN " + reader.query, ("owner", "owner")))
                details = [row[3] for row in plan]
                assert all(any(name in line for line in details) for name in _LOOKUPS), details
                assert not any("SCAN users" in line for line in details)
                # Bound VM work for two matches independently of table size.
                progress = 0

                def count_work() -> int:
                    nonlocal progress
                    progress += 1
                    return 0

                conn.set_progress_handler(count_work, 100)
                try:
                    assert len(conn.execute(reader.query, ("owner", "owner")).fetchall()) == 2
                finally:
                    conn.set_progress_handler(None, 0)
                assert progress < 6


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_postgres_login_plans_and_upgrade(pg_temp_db) -> None:
    import asyncpg

    conn = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await conn.execute(_POSTGRES.read_text())
        await conn.execute(_HISTORY)
        raw = "SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='users'"
        names = {row[0] for row in await conn.fetch(raw)}
        assert not names & {"idx_users_email", "idx_users_username", "idx_users_uuid"}
        assert _LOOKUPS <= names
        for name in _LOOKUPS:
            await conn.execute(f"DROP INDEX public.{name}")
        await conn.execute(_OLD_USERS)
        from tldw_Server_API.app.core.DB_Management.authnz_account_indexes import ensure_postgres_account_indexes

        for size in (500, 5000):
            await conn.execute(
                "INSERT INTO users(username,email,password_hash) SELECT 'u'||i,'m'||i,'fixture' "
                "FROM generate_series(1,$1::integer) i ON CONFLICT DO NOTHING", size
            )
            await conn.execute("ANALYZE users")
            for upgraded in (False, True):
                if upgraded:
                    async with conn.transaction():
                        await ensure_postgres_account_indexes(conn)
                exact = await conn.fetch("EXPLAIN SELECT * FROM users WHERE username = 'Owner'")
                assert any("Index" in line[0] for line in exact), exact
                with pytest.raises(asyncpg.UniqueViolationError):
                    await conn.execute("INSERT INTO users(username,email,password_hash) VALUES ('Owner','new','fixture')")
            names = {row[0] for row in await conn.fetch(raw)}
            assert not names & {"idx_users_email", "idx_users_username", "idx_users_uuid"}
            user = await fetch_user_by_login_identifier(conn, " Shared@example.test ")
            assert user and user["id"] == 1
            await conn.execute("ANALYZE users")
            plan = await conn.fetchval(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) SELECT * FROM users "
                "WHERE lower(username)=$1 OR lower(email)=$2 ORDER BY id", "owner", "owner",
            )
            assert all(name in plan for name in _LOOKUPS), plan
            root = json.loads(plan)[0]["Plan"]
            assert root["Actual Rows"] == 2
            assert root["Shared Hit Blocks"] + root["Shared Read Blocks"] < 32
    finally:
        await conn.close()


def test_preserves_custom_or_unbacked_sqlite_indexes() -> None:
    from tldw_Server_API.app.core.DB_Management.authnz_account_indexes import (
        migrate_sqlite_account_indexes,
        rollback_sqlite_account_indexes,
    )

    with sqlite3.connect(":memory:") as conn:
        conn.executescript("""
            CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, email TEXT UNIQUE, uuid TEXT);
            CREATE INDEX idx_users_username ON users(username COLLATE NOCASE);
            CREATE INDEX idx_users_email ON users(email) WHERE id > 1;
            CREATE UNIQUE INDEX idx_users_uuid ON users(uuid);
            CREATE TABLE api_keys(key_hash TEXT UNIQUE);
            CREATE INDEX idx_api_keys_key_hash ON api_keys(key_hash DESC);
            CREATE TABLE email_verification_tokens(token TEXT UNIQUE, other TEXT);
            CREATE INDEX idx_email_verification_tokens_token ON email_verification_tokens(token, other);
            CREATE TABLE password_reset_tokens(token TEXT);
            CREATE INDEX idx_password_reset_tokens_token ON password_reset_tokens(token);
        """)
        before = list(conn.execute("SELECT name, sql FROM sqlite_master WHERE type='index' ORDER BY name"))
        migrate_sqlite_account_indexes(conn)
        conn.execute("INSERT INTO users(uuid) VALUES ('legacy')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO users(uuid) VALUES ('legacy')")
        rollback_sqlite_account_indexes(conn)
        assert list(conn.execute("SELECT name, sql FROM sqlite_master WHERE type='index' ORDER BY name")) == before

        conn.execute("CREATE INDEX idx_users_email_lower ON users(id)")
        with pytest.raises(SchemaReadinessError, match="idx_users_email_lower"):
            migrate_sqlite_account_indexes(conn)
        rollback_sqlite_account_indexes(conn)
        assert _sqlite_keys(conn, "users", "id") == ["idx_users_email_lower"]


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_postgres_custom_indexes_and_managed_upgrade(pg_temp_db) -> None:
    import asyncpg

    from tldw_Server_API.app.core.AuthNZ.database import _GuardedAsyncpgConnection
    from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import ProfileUserWriteRejected
    from tldw_Server_API.app.core.DB_Management.authnz_account_indexes import ensure_postgres_account_indexes

    dsn = pg_temp_db["dsn"]
    setup = await asyncpg.connect(dsn)
    try:
        await setup.execute(_POSTGRES.read_text())
        await setup.execute("""
            ALTER TABLE public.users DROP CONSTRAINT users_uuid_key;
            CREATE INDEX idx_users_uuid ON public.users(uuid);
            CREATE INDEX idx_users_username ON public.users(username DESC);
            CREATE INDEX idx_users_email ON public.users(email);
        """)
    finally:
        await setup.close()

    conn = await asyncpg.connect(dsn, connection_class=_GuardedAsyncpgConnection)
    try:
        with pytest.raises(ProfileUserWriteRejected):
            await conn.execute("DROP INDEX public.idx_users_email")
        async with conn.transaction():
            await ensure_postgres_account_indexes(conn)
        assert await conn.fetchval("SELECT to_regclass('public.idx_users_email')") is None
        for name in ("idx_users_username", "idx_users_uuid"):
            assert await conn.fetchval("SELECT to_regclass($1)", name) is not None
        with pytest.raises(ProfileUserWriteRejected):
            await conn.execute("DROP INDEX public.idx_users_username")
    finally:
        await conn.close()

    setup = await asyncpg.connect(dsn)
    try:
        await setup.execute("""
            DROP INDEX public.idx_users_email_lower;
            CREATE INDEX idx_users_email_lower ON public.users(id);
        """)
        with pytest.raises(SchemaReadinessError, match="idx_users_email_lower"):
            await ensure_postgres_account_indexes(setup)
        assert await setup.fetchval("SELECT pg_get_indexdef('idx_users_email_lower'::regclass,1,true)") == "id"
    finally:
        await setup.close()
