"""Exercise JWT and API key permissions against real role and override records."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as users
from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo
from tldw_Server_API.app.core.AuthNZ.repos.rbac_repo import AuthnzRbacRepo
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def check_permission_resolution(
    pool: DatabasePool, auth_kind: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A role grant is available until explicitly removed, even when it is the only grant."""
    pg = pool.pool is not None
    username = "permission-reader"
    user_id = await ensure_test_user(pool, username, is_verified=True)
    role = "test-reader"
    await pool.execute("INSERT INTO roles (name, description) VALUES (?, ?)", role, role)
    role_id = (await pool.fetchone("SELECT id FROM roles WHERE name = ?", role))["id"]
    await pool.execute("DELETE FROM user_roles WHERE user_id = ?", user_id)
    async with pool.transaction() as conn:
        await rbac_admin_repo.add_user_role(conn, is_postgres=pg, user_id=user_id, role_id=role_id)
        first = await rbac_admin_repo.ensure_permission(
            conn, is_postgres=pg, name="test.read", description="Read", category="test",
        )
        await rbac_admin_repo.grant_permission(conn, is_postgres=pg, role_id=role_id, permission_id=first["id"])

    if auth_kind == "jwt":
        token = get_jwt_service().create_access_token(user_id, username, "user")
        key = None
    else:
        token = None
        manager = await get_api_key_manager()
        key = (await manager.create_api_key(user_id, name="test-reader", scope="read"))["key"]

    async def resolve() -> users.User:
        request = Request({"type": "http", "method": "GET", "path": "/test", "headers": [], "client": ("127.0.0.1", 0)})
        user = await users.get_request_user(request, token=token, api_key=key)
        assert user.id == user_id
        assert request.state.auth.principal.permissions == user.permissions
        return user

    # Role-only accounts need no direct grant or override row.
    original = await resolve()
    assert original.roles == [role]
    assert original.permissions == ["test.read"]
    async with pool.transaction() as conn:
        await rbac_admin_repo.upsert_user_override(
            conn, is_postgres=pg, user_id=user_id, permission_id=first["id"], granted=False, expires_at=None,
        )

    restricted = await resolve()
    assert restricted.roles == [role]
    assert restricted.permissions == []
    async with pool.transaction() as conn:
        second = await rbac_admin_repo.ensure_permission(
            conn, is_postgres=pg, name="test.list", description="List", category="test",
        )
        await rbac_admin_repo.grant_permission(conn, is_postgres=pg, role_id=role_id, permission_id=second["id"])
    assert (await resolve()).permissions == ["test.list"]

    def unavailable(*_args):
        raise DatabaseError("unavailable /private/authorization.db")

    for failure in (lambda *_args: None, unavailable):
        with monkeypatch.context() as scoped:
            scoped.setattr(AuthnzRbacRepo, "get_effective_permissions", failure)
            with pytest.raises(HTTPException) as error:
                await resolve()
            assert error.value.status_code == 503
            assert "authorization.db" not in error.value.detail
    assert (await resolve()).permissions == ["test.list"]

    # The default admin permission also respects direct overrides.
    _, legacy_permissions, _ = await asyncio.to_thread(
        users._enrich_user_with_rbac, user_id, {"is_superuser": True},
    )
    assert "system.configure" in legacy_permissions
    admin_id = await asyncio.to_thread(AuthnzRbacRepo().get_role_id_by_name, "admin")
    assert admin_id is not None
    async with pool.transaction() as conn:
        await rbac_admin_repo.add_user_role(conn, is_postgres=pg, user_id=user_id, role_id=admin_id)
        configure = await rbac_admin_repo.permission_id_by_name(conn, is_postgres=pg, name="system.configure")
    assert configure is not None
    assert "system.configure" in (await resolve()).permissions
    async with pool.transaction() as conn:
        await rbac_admin_repo.upsert_user_override(
            conn, is_postgres=pg, user_id=user_id, permission_id=configure, granted=False, expires_at=None,
        )
    admin = await resolve()
    assert admin.is_admin
    assert "system.configure" not in admin.permissions

    with monkeypatch.context() as scoped:
        scoped.setattr(AuthnzRbacRepo, "has_active_denial", unavailable)
        with pytest.raises(HTTPException) as error:
            await resolve()
        assert error.value.status_code == 503
        assert "authorization.db" not in error.value.detail
