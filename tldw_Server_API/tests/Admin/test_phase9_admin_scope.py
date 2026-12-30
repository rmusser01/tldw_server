"""Administrative grant and limit changes must check the target before writing."""

from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.admin import admin_rate_limits, admin_rbac
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_scope_service


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [{9: "member"}, {8: "owner"}], ids=["foreign", "higher"])
@pytest.mark.parametrize(
    ("handler", "arguments"),
    [
        (admin_rbac.add_role_to_user, {"role_id": 3}),
        (admin_rbac.remove_role_from_user, {"role_id": 3}),
        (admin_rbac.upsert_user_override, {"payload": Mock()}),
        (admin_rbac.delete_user_override, {"permission_id": 3}),
        (admin_rate_limits.upsert_user_rate_limit, {"payload": Mock()}),
    ],
)
async def test_admin_write_denies_out_of_scope_target(monkeypatch, target, handler, arguments):
    """A scoped actor cannot modify another org or a superior in their own."""
    principal = AuthPrincipal(kind="user", user_id=71, roles=["user"])
    scopes = AsyncMock(side_effect=[({8: "admin"}, {}), (target, {})])
    monkeypatch.setattr(admin_scope_service, "active_admin_scope_roles", scopes)
    db = Mock()
    with pytest.raises(HTTPException) as exc:
        await handler(user_id=72, principal=principal, db=db, **arguments)
    assert exc.value.status_code == 403
    assert db.mock_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [
        admin_rbac.get_user_roles_admin,
        admin_rbac.list_user_overrides,
        admin_rbac.get_effective_permissions_admin,
    ],
)
async def test_admin_read_denies_foreign_target(monkeypatch, handler):
    """Role and permission reads must preserve the scope denial."""
    principal = AuthPrincipal(kind="user", user_id=71, roles=["user"])
    scopes = AsyncMock(side_effect=[({8: "admin"}, {}), ({9: "member"}, {})])
    monkeypatch.setattr(admin_scope_service, "active_admin_scope_roles", scopes)
    with pytest.raises(HTTPException) as exc:
        await handler(user_id=72, principal=principal)
    assert exc.value.status_code == 403
