"""Ordinary share imports charge one use per newly admitted recipient."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import sharing
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.shared_workspace_repo import SharedWorkspaceRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.Sharing.share_audit_service import ShareAuditService
from tldw_Server_API.app.core.Sharing.share_token_service import ShareTokenService
from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_sqlite_share_import_claim(tmp_path, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        await _exercise_imports(pool, tmp_path, monkeypatch)
    finally:
        await pool.close()


async def test_postgres_share_import_claim(isolated_test_environment, tmp_path, monkeypatch):
    await setup_database()
    await _exercise_imports(await get_db_pool(), tmp_path, monkeypatch)


def _recipient_app() -> FastAPI:
    def user(request: Request):
        return User(id=int(request.headers["recipient"]), username="recipient")

    def principal(request: Request):
        return AuthPrincipal(kind="user", user_id=user(request).id, permissions=["sharing.read"])

    app = FastAPI()
    app.include_router(sharing.router, prefix="/api/v1")
    app.dependency_overrides[auth_deps.get_request_user] = user
    app.dependency_overrides[auth_deps.get_auth_principal] = principal
    return app


async def _exercise_imports(pool, tmp_path, monkeypatch):
    users = UsersDB(pool)

    async def create_user(name: str) -> int:
        account = await users.create_user(username=name, email=f"{name}@example.test", password_hash=uuid4().hex)
        return int(account["id"])

    owner, alice, bob = [await create_user(name) for name in ("share-owner", "share-alice", "share-bob")]
    repo = SharedWorkspaceRepo(pool)
    tokens = ShareTokenService(repo)
    writer = UnifiedShareAuditWriter(db_path=str(tmp_path / "audit.db"))
    audit = ShareAuditService(writer=writer)
    monkeypatch.setattr(sharing, "_get_repo", lambda: repo)
    monkeypatch.setattr(sharing, "_get_audit_service", lambda: audit)
    monkeypatch.setattr(sharing, "_public_rate_buckets", defaultdict(list))
    app = _recipient_app()

    async def issue(max_uses: int | None = None):
        link = await tokens.generate_token(
            resource_type="workspace", resource_id="reading-room", owner_user_id=owner, max_uses=max_uses
        )
        return link["id"], "/api/v1/sharing/public/" + link["raw_token"]

    async def assert_claims(link_id, recipients):
        token = await repo.get_token(link_id)
        assert token is not None and token["use_count"] == len(recipients)
        receipts = await pool.fetchall(
            "SELECT recipient_user_id FROM share_token_recipients WHERE token_id = ?", (link_id,)
        )
        assert sorted(row["recipient_user_id"] for row in receipts) == sorted(recipients)
        handles = await pool.fetchall(
            "SELECT id FROM shared_workspaces WHERE share_scope_type = 'token' AND share_scope_id = ?", (link_id,)
        )
        assert len(handles) == (1 if recipients else 0)
        events = await audit.query(owner_user_id=owner)
        assert sorted(
            event["actor_user_id"]
            for event in events
            if event["event_type"] == "token.used" and event["token_id"] == link_id
        ) == sorted(recipients)

    # Both requests must finish validation while the last use is still available.
    ready = asyncio.Barrier(2)

    async def synchronize(_link):
        await asyncio.wait_for(ready.wait(), timeout=10)

    async def available(_link):
        return None

    try:
        await writer.initialize()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:

            async def redeem(url: str, recipient: int) -> int:
                response = await client.post(url + "/import", headers={"recipient": str(recipient)})
                return response.status_code

            link_id, url = await issue(max_uses=1)
            assert (await client.get(url)).status_code == 200
            await assert_claims(link_id, [])
            monkeypatch.setattr(sharing, "_require_live_import_source", synchronize)
            results = await asyncio.gather(redeem(url, alice), redeem(url, bob))
            assert sorted(results) == [200, 404]
            winner = (alice, bob)[results.index(200)]
            await assert_claims(link_id, [winner])

            monkeypatch.setattr(sharing, "_require_live_import_source", available)
            assert await redeem(url, winner) == 200
            assert await redeem(url, bob if winner == alice else alice) == 404
            await assert_claims(link_id, [winner])

            unlimited, url = await issue()
            assert await redeem(url, alice) == 200
            assert await redeem(url, bob) == 200
            await assert_claims(unlimited, [alice, bob])

            async def revoke(link):
                await repo.revoke_token(link["id"])

            async def expire(link):
                await pool.execute("UPDATE share_tokens SET expires_at = ? WHERE id = ?", ("2000-01-01", link["id"]))

            for invalidate in (revoke, expire):
                link_id, url = await issue(max_uses=1)
                monkeypatch.setattr(sharing, "_require_live_import_source", invalidate)
                assert await redeem(url, alice) == 404
                await assert_claims(link_id, [])
    finally:
        await writer.stop()
