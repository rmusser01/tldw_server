"""Shared service checks using the backend's real sessions table."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.schemas.admin_schemas import AdminPrivilegedActionRequest
from tldw_Server_API.app.core.AuthNZ import session_manager
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.services import admin_sessions_mfa_service as service


async def check_admin_session_revocation(
    pool: DatabasePool, actor: int, owner: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an actual transition may invalidate tokens, clear cache or emit an audit."""
    manager = session_manager.SessionManager(db_pool=pool)
    manager._initialized = True
    manager.redis_client = Mock()
    clear = AsyncMock()
    audit = AsyncMock()
    blacklist = Mock(revoke_token=AsyncMock())

    async def scope_roles(user_id: int, **_kwargs: object) -> tuple[dict[int, str], dict[int, str]]:
        return ({12: "admin" if user_id == actor else "member"}, {})

    monkeypatch.setattr(manager, "_clear_session_cache", clear)
    monkeypatch.setattr(session_manager, "get_token_blacklist", lambda: blacklist)
    monkeypatch.setattr(service, "_emit_admin_account_audit_event", audit)
    monkeypatch.setattr(service, "verify_privileged_action", AsyncMock(return_value="support request"))
    monkeypatch.setattr(service.admin_scope_service, "active_admin_scope_roles", scope_roles)
    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"])
    assert not service.admin_scope_service.is_platform_admin(principal)
    repo = AuthnzSessionsRepo(pool)
    now = datetime.now(timezone.utc)
    sid = await repo.create_session_record(
        user_id=owner,
        token_hash=uuid4().hex,
        refresh_token_hash=uuid4().hex,
        encrypted_token=uuid4().hex,
        encrypted_refresh=uuid4().hex,
        expires_at=now - timedelta(minutes=5),
        refresh_expires_at=now + timedelta(hours=1),
        ip_address="127.0.0.1",
        user_agent="pytest",
        device_id="test-device",
        access_jti="test-access",
        refresh_jti="test-refresh",
    )

    async def revoke(target: int) -> None:
        await service.revoke_user_session(
            principal, target, sid, manager, db=pool, password_service=Mock(),
            request=AdminPrivilegedActionRequest(reason="support request"),
        )

    with pytest.raises(HTTPException) as mismatch:
        await revoke(actor)
    assert mismatch.value.status_code == 404
    assert [row["id"] for row in await repo.get_active_sessions_for_user(owner)] == [sid]
    clear.assert_not_awaited()
    blacklist.revoke_token.assert_not_awaited()
    audit.assert_not_awaited()

    assert await manager.has_live_session(owner, sid)
    assert not await manager.has_live_session(actor, sid)
    await asyncio.gather(revoke(owner), revoke(owner))
    assert not await manager.has_live_session(owner, sid)
    await revoke(owner)
    assert await repo.get_active_sessions_for_user(owner) == []
    await pool.execute("DELETE FROM sessions WHERE id = $1", sid)
    with pytest.raises(HTTPException) as deleted:
        await revoke(owner)
    assert (deleted.value.status_code, deleted.value.detail) == (404, mismatch.value.detail)
    clear.assert_awaited_once_with(sid, owner_id=owner)
    audit.assert_awaited_once()
    event = audit.await_args.kwargs
    assert (event["actor_id"], event["target_user_id"], event["resource_id"]) == (actor, owner, str(sid))
    assert [(call.kwargs["jti"], call.kwargs["user_id"]) for call in blacklist.revoke_token.await_args_list] == [
        ("test-access", owner), ("test-refresh", owner)
    ]
