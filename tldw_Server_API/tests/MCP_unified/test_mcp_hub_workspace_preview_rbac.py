"""Snapshot-bound Workspace preview permissions on isolated AuthNZ stores."""

import asyncio
import secrets
import traceback
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.MCP_unified.auth import authnz_rbac
from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import AuthNZRBAC
from tldw_Server_API.app.core.MCP_unified.auth.rbac import Action, Resource
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user, set_authnz_test_user_active

OWNER = "42"
MEDIA_GET = (Resource.TOOL, Action.EXECUTE, "media.get")
MEDIA_SEARCH = (Resource.TOOL, Action.EXECUTE, "media.search")
NOTES_GET = (Resource.TOOL, Action.EXECUTE, "notes.get")
NOTES_SEARCH = (Resource.TOOL, Action.EXECUTE, "notes.search")
MEDIA_MODULE = (Resource.MODULE, Action.READ, "media")
NOTES_MODULE = (Resource.MODULE, Action.READ, "notes")
PREVIEW_CHECKS = (MEDIA_GET, MEDIA_SEARCH, NOTES_GET, NOTES_SEARCH, MEDIA_MODULE, NOTES_MODULE)


def _read_permissions(hub: McpHubRepo, owner_id: str = OWNER):
    from tldw_Server_API.app.core.MCP_unified.auth.workspace_preview_rbac import read_workspace_preview_permissions

    return read_workspace_preview_permissions(hub, owner_id=owner_id)


def _pool(dsn: str) -> DatabasePool:
    return DatabasePool(Settings(
        _env_file=None, AUTH_MODE="single_user", DATABASE_URL=dsn, JWT_SECRET_KEY=secrets.token_urlsafe(32),
        DATABASE_POOL_MIN_SIZE=1, DATABASE_POOL_MAX_SIZE=5,
    ))


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def hub(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[McpHubRepo]:
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", request.param)
    is_postgres = request.param == "postgres"
    dsn = request.getfixturevalue("pg_temp_db")["dsn"] if is_postgres else f"sqlite:///{tmp_path / 'authnz.db'}"
    pool = _pool(dsn)
    try:
        await pool.initialize()
        if is_postgres and not await ensure_authnz_core_tables_pg(pool):
            pytest.fail("Could not provision RBAC tables in the PostgreSQL test database")
        # The legacy account flags must not by themselves confer MCP admin access.
        await create_authnz_test_user(
            pool, username="preview-owner", email="preview-owner@example.test",
            user_id=int(OWNER), role="admin", is_superuser=True,
        )
        yield McpHubRepo(pool)
    finally:
        await pool.close()


async def _assign_role(pool: DatabasePool, name: str, *permissions: str, user_id: int = int(OWNER)) -> None:
    await pool.execute("INSERT INTO roles (name) VALUES (?) ON CONFLICT (name) DO NOTHING", name)
    await pool.execute(
        "INSERT INTO user_roles (user_id, role_id) SELECT ?, id FROM roles WHERE name = ? ON CONFLICT DO NOTHING",
        user_id, name,
    )
    for permission in permissions:
        await pool.execute("INSERT INTO permissions (name) VALUES (?) ON CONFLICT (name) DO NOTHING", permission)
        await pool.execute(
            """
            INSERT INTO role_permissions (role_id, permission_id)
            SELECT r.id, p.id FROM roles r, permissions p WHERE r.name = ? AND p.name = ? ON CONFLICT DO NOTHING
            """,
            name, permission,
        )


async def _override(pool: DatabasePool, name: str, granted: bool, expires_at: datetime | str | None = None) -> None:
    is_postgres = pool.pool is not None
    if isinstance(expires_at, datetime):
        # The PG RBAC column is TIMESTAMP without time zone; SQLite admin writes ISO text.
        expires_at = expires_at.replace(tzinfo=None) if is_postgres else expires_at.isoformat()
    async with pool.transaction() as conn:
        permission = await rbac_admin_repo.ensure_permission(
            conn, is_postgres=is_postgres, name=name, description="Preview test", category="tools",
        )
        assert permission is not None
        await rbac_admin_repo.upsert_user_override(
            conn, is_postgres=is_postgres, user_id=int(OWNER), permission_id=permission["id"],
            granted=granted, expires_at=expires_at,
        )


async def _assert_permissions(hub: McpHubRepo, *expected: bool) -> None:
    async with _read_permissions(hub) as check:
        assert tuple([await check(OWNER, *permission) for permission in PREVIEW_CHECKS]) == expected
    live = AuthNZRBAC(hub.db_pool)
    assert tuple([await live.check_permission(OWNER, *permission) for permission in PREVIEW_CHECKS]) == expected


@pytest.mark.asyncio
async def test_workspace_preview_preserves_live_rbac_precedence(hub: McpHubRepo) -> None:
    pool = hub.db_pool
    await _assert_permissions(hub, False, False, False, False, False, False)
    await _assign_role(pool, "preview-reader", "tools.execute:media.get", "modules.read")
    await _assert_permissions(hub, True, False, False, False, True, True)
    await _assign_role(pool, "preview-reader", "tools.execute:*")
    await _assert_permissions(hub, True, True, True, True, True, True)

    await _override(pool, "tools.execute:*", False)
    await _override(pool, "tools.execute:notes.get", True)
    await _assert_permissions(hub, False, False, True, False, True, True)
    await _override(pool, "tools.execute:*", True)
    await _override(pool, "tools.execute:media.get", False)
    await _override(pool, "modules.read", False)
    await _assert_permissions(hub, False, True, True, True, False, False)
    await _assign_role(pool, "admin")
    await _assert_permissions(hub, True, True, True, True, True, True)


@pytest.mark.asyncio
async def test_fresh_snapshot_observes_committed_revocation(hub: McpHubRepo) -> None:
    await _override(hub.db_pool, "tools.execute:media.get", True)
    async with _read_permissions(hub) as old_check:
        assert await old_check(OWNER, *MEDIA_GET) is True
        await _override(hub.db_pool, "tools.execute:media.get", False)
        assert await old_check(OWNER, *MEDIA_GET) is True

    async with _read_permissions(hub) as fresh_check:
        assert await fresh_check(OWNER, *MEDIA_GET) is False
        with pytest.raises(RuntimeError, match="unavailable"):
            await old_check(OWNER, *MEDIA_GET)


@pytest.mark.asyncio
async def test_preview_denies_expired_selected_overrides_without_fallback(hub: McpHubRepo) -> None:
    pool = hub.db_pool
    now = datetime.now(timezone.utc)
    past, future = now - timedelta(days=1), now + timedelta(days=1)
    await _assign_role(pool, "preview-reader", "tools.execute:media.get", "tools.execute:notes.get")
    await _override(pool, "tools.execute:*", True, past)
    await _override(pool, "tools.execute:media.get", True, past)
    await _override(pool, "tools.execute:media.search", True, future)
    async with _read_permissions(hub) as check:
        assert [await check(OWNER, *item) for item in (MEDIA_GET, MEDIA_SEARCH, NOTES_GET)] == [False, True, False]
    live = AuthNZRBAC(pool)
    assert await live.check_permission(OWNER, *MEDIA_GET) is True
    assert await live.check_permission(OWNER, *NOTES_GET) is True

    await _override(pool, "tools.execute:*", True)
    await _override(pool, "tools.execute:media.get", False, past)
    async with _read_permissions(hub) as check:
        assert await check(OWNER, *MEDIA_GET) is False


@pytest.mark.asyncio
async def test_workspace_preview_scopes_even_database_admin_grants(hub: McpHubRepo, monkeypatch: pytest.MonkeyPatch) -> None:
    await _assign_role(hub.db_pool, "admin")
    await create_authnz_test_user(
        hub.db_pool, username="other-admin", email="other-admin@example.test", user_id=43,
    )
    await _assign_role(hub.db_pool, "admin", user_id=43)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Preview attempted to use the live pool or global RBAC instead of the guarded snapshot")

    monkeypatch.setattr(hub.db_pool, "initialize", unexpected)
    monkeypatch.setattr(hub.db_pool, "fetchone", unexpected)
    monkeypatch.setattr(hub.db_pool, "execute", unexpected)
    monkeypatch.setattr(hub, "ensure_tables", unexpected)
    monkeypatch.setattr(authnz_rbac, "get_db_pool", unexpected)
    monkeypatch.setattr(authnz_rbac, "get_rbac_policy", unexpected)

    async with _read_permissions(hub) as check:
        assert all([await check(OWNER, *permission) for permission in PREVIEW_CHECKS])
        for actor in (None, "43", "042", "42 ", 42):
            assert await check(actor, *MEDIA_GET) is False
        for permission in (
            (Resource.MODULE, Action.READ, "external"), (Resource.MODULE, Action.READ, None),
            (Resource.MODULE, Action.EXECUTE, "media"), (Resource.TOOL, Action.READ, "media.get"),
            (Resource.TOOL, Action.EXECUTE, "notes.create"), (Resource.TOOL, Action.EXECUTE, "search_media"),
            (Resource.TOOL, Action.EXECUTE, "media.*"), (Resource.TOOL, Action.EXECUTE, None),
            (Resource.TOOL, Action.EXECUTE, "media.get "), (Resource.MEDIA, Action.READ, "media"),
            ("tool", Action.EXECUTE, "media.get"), (Resource.TOOL, "execute", "media.get"),
        ):
            assert await check(OWNER, *permission) is False


@pytest.mark.asyncio
async def test_missing_and_inactive_accounts_make_preview_unavailable(hub: McpHubRepo) -> None:
    with pytest.raises(RuntimeError, match="unavailable"):
        async with _read_permissions(hub, "43"):
            pytest.fail("Missing accounts must not get a callback")

    await _assign_role(hub.db_pool, "admin")
    await set_authnz_test_user_active(hub.db_pool, int(OWNER), False)
    with pytest.raises(RuntimeError, match="unavailable"):
        async with _read_permissions(hub):
            pytest.fail("Inactive accounts must not get a callback")


@pytest.mark.asyncio
async def test_uninitialized_store_is_not_bootstrapped(tmp_path: Path) -> None:
    db = tmp_path / "uninitialized.db"
    with pytest.raises(RuntimeError, match="unavailable"):
        async with _read_permissions(McpHubRepo(_pool(f"sqlite:///{db}"))):
            pytest.fail("Uninitialized stores must not get a callback")
    assert not db.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, 42, "", "0", "042", "+42", "42 ", "\u0664\u0662", "2147483648", "9" * 30])
async def test_malformed_owner_is_rejected_before_opening_snapshot(owner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = McpHubRepo(_pool(f"sqlite:///{tmp_path / 'uninitialized.db'}"))

    def unexpected():
        pytest.fail("Malformed identity cannot open a read snapshot")

    monkeypatch.setattr(hub, "workspace_hub_read_snapshot", unexpected)
    with pytest.raises(RuntimeError, match="unavailable"):
        async with _read_permissions(hub, owner):
            pytest.fail("Malformed identity must not get a callback")


@pytest.mark.asyncio
async def test_failed_permission_read_is_redacted_at_callback(hub: McpHubRepo) -> None:
    await hub.db_pool.execute("ALTER TABLE user_permissions RENAME TO removed_test_permissions")
    async with _read_permissions(hub) as check:
        with pytest.raises(RuntimeError, match="unavailable") as failure:
            await check(OWNER, *MEDIA_GET)
    assert "user_permissions" not in "".join(traceback.format_exception(failure.value))


@pytest.mark.asyncio
async def test_permission_read_preserves_cancellation(hub: McpHubRepo, monkeypatch: pytest.MonkeyPatch) -> None:
    async def cancelled(*_args):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async with _read_permissions(hub) as check:
            monkeypatch.setattr(hub, "_conn_fetchone", cancelled)
            await check(OWNER, *MEDIA_GET)


@pytest.mark.asyncio
async def test_snapshot_does_not_replace_caller_errors(hub: McpHubRepo) -> None:
    with pytest.raises(LookupError, match="caller failure"):
        async with _read_permissions(hub):
            raise LookupError("caller failure")


@pytest.mark.asyncio
@pytest.mark.parametrize("hub", ["sqlite"], indirect=True)
async def test_malformed_selected_sqlite_overrides_make_preview_unavailable(hub: McpHubRepo) -> None:
    pool = hub.db_pool
    await _override(pool, "tools.execute:*", True)
    await _override(pool, "tools.execute:media.get", True, "malformed-expiry")
    async with _read_permissions(hub) as check:
        with pytest.raises(RuntimeError, match="unavailable"):
            await check(OWNER, *MEDIA_GET)

    await pool.execute("UPDATE user_permissions SET granted = 'malformed-grant', expires_at = NULL")
    async with _read_permissions(hub) as check:
        with pytest.raises(RuntimeError, match="unavailable"):
            await check(OWNER, *MEDIA_GET)
