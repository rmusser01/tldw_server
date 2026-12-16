"""Exercise live rate-policy reads through a mounted FastAPI dependency."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import Depends, FastAPI, Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos import rbac_rate_limits_repo as repo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def policy_pool(request: pytest.FixtureRequest, tmp_path: Path):
    """Use the application schema on each supported backend."""
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if request.param == "postgres"
        else f"sqlite:///{tmp_path / 'quotas.db'}"
    )
    pool = DatabasePool(get_settings().model_copy(update={"DATABASE_URL": url, "AUTH_MODE": "multi_user"}))
    await pool.initialize()
    try:
        if pool.pool is not None:
            assert await ensure_authnz_core_tables_pg(pool)
        users = UsersDB(pool)
        await users.initialize(ensure_schema=False)
        user = await users.create_user(
            username="limits", email="limits@example.test", password_hash=secrets.token_hex(32)
        )
        uid = int(user["id"])
        for role_id in (901, 902, 903):
            await pool.execute(
                "INSERT INTO roles(id, name, description) VALUES (?, ?, ?)", role_id, f"limit-{role_id}", "test"
            )
            await pool.execute("INSERT INTO user_roles(user_id, role_id) VALUES (?, ?)", uid, role_id)
        await pool.execute("UPDATE user_roles SET expires_at = '2000-01-01 00:00:00' WHERE role_id = 903")
        yield pool, uid
    finally:
        await pool.close()


class _MeasuredConnection:
    """Count actual driver statements across both pool and connection APIs."""

    def __init__(self, conn: Any, reads: list[str]):
        self.conn = conn
        self.reads = reads

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.conn, name)
        if name not in {"execute", "fetchrow", "fetch"}:
            return method

        async def counted(sql: str, *args: Any) -> Any:
            self.reads.append(sql)
            return await method(sql, *args)

        return counted


@pytest.mark.asyncio
@pytest.mark.integration
async def test_one_policy_statement_per_mounted_request(policy_pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope, role expiry and independent minima survive changes between requests."""
    pool, uid = policy_pool
    app = FastAPI()
    resource = "quota-fixture"
    dep = auth_deps.rbac_rate_limit(resource, per_user=True)
    assert getattr(dep, "_tldw_rate_limit_resource") == resource

    async def identify(request: Request) -> None:
        request.state.user_id = uid

    @app.get("/limited", dependencies=[Depends(identify), Depends(dep)])
    async def limited() -> bool:
        return True

    app.dependency_overrides[auth_deps.get_db_pool] = lambda: pool
    reads: list[str] = []
    acquire = pool.acquire

    @asynccontextmanager
    async def traced_acquire():
        async with acquire() as conn:
            yield _MeasuredConnection(conn, reads)

    observed: list[tuple[int, int]] = []

    def consume(*, limit: int, burst: int, **kwargs: Any) -> tuple[bool, int]:
        observed.append((limit, burst))
        return limit != 0, 15

    monkeypatch.setattr(auth_deps, "_consume_auth_deps_fallback_rate_token", consume)
    is_pg = pool.pool is not None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def check(expected: list[tuple[int, int]], status: int = 200) -> None:
            reads.clear()
            observed.clear()
            with monkeypatch.context() as patch:
                patch.setattr(pool, "acquire", traced_acquire)
                response = await client.get("/limited")
            assert response.status_code == status
            assert observed == expected
            assert len(reads) == 1

        async def role(role_id: int, rpm: int, burst: int) -> None:
            async with pool.transaction() as conn:
                await repo.upsert_role_limit(
                    conn, is_postgres=is_pg, role_id=role_id, resource=resource, limit_per_min=rpm, burst=burst
                )

        async def user(rpm: int, burst: int) -> None:
            async with pool.transaction() as conn:
                await repo.upsert_user_limit(
                    conn, is_postgres=is_pg, user_id=uid, resource=resource, limit_per_min=rpm, burst=burst
                )

        await role(903, 0, 0)  # expired membership
        await check([])
        await role(901, 20, 3)
        await role(902, 10, 5)
        await check([(10, 3)])
        await user(6, 4)
        await check([(6, 3)])
        async with pool.transaction() as conn:
            for rid in (901, 902):
                await repo.clear_role_limits(conn, is_postgres=is_pg, role_id=rid)
        await check([(6, 4)])
        await user(0, 2)
        await check([(0, 2)], 429)
