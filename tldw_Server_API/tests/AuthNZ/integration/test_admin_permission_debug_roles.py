"""Check the admin role diagnostic against the migrated PostgreSQL schema."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


@pytest.mark.integration
@pytest.mark.asyncio
async def test_debug_roles_filter_expiry_without_a_second_permission_query(
    isolated_test_environment: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The diagnostic reads names once and delegates effective grants to RBAC."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo as repo
    from tldw_Server_API.app.services import admin_system_service as service

    pool = await get_db_pool()
    subject = await ensure_test_user(pool, "debug-role-subject")
    await pool.execute("INSERT INTO roles (name) VALUES ('diag-active'), ('diag-former'), ('diag-future')")
    await pool.execute(
        """INSERT INTO user_roles (user_id, role_id, expires_at)
           SELECT ?, id, CASE name WHEN 'diag-former' THEN CURRENT_TIMESTAMP - INTERVAL '1 day'
                                  WHEN 'diag-future' THEN CURRENT_TIMESTAMP + INTERVAL '1 day' END
           FROM roles WHERE name IN ('diag-active', 'diag-former', 'diag-future')""",
        subject,
    )
    for name, allowed in (("diag.allow", True), ("diag.deny", False)):
        perm = await repo.ensure_permission(pool, is_postgres=True, name=name, description=name, category="test")
        assert perm is not None
        if not allowed:
            role_id = await pool.fetchval("SELECT id FROM roles WHERE name = 'diag-active'")
            await repo.grant_permission(pool, is_postgres=True, role_id=role_id, permission_id=perm["id"])
        await repo.upsert_user_override(
            pool, is_postgres=True, user_id=subject, permission_id=perm["id"], granted=allowed, expires_at=None
        )

    fetch = AsyncMock(wraps=pool.fetch)
    monkeypatch.setattr(pool, "fetch", fetch)
    result = await service.debug_resolve_permissions(subject, pool)
    assert result["roles"] == ["diag-active", "diag-future"]
    assert "diag.allow" in result["effective_permissions"]
    assert "diag.deny" not in result["effective_permissions"]
    fetch.assert_awaited_once()
    assert fetch.await_args is not None
    assert "role_permissions" not in fetch.await_args.args[0].lower()
