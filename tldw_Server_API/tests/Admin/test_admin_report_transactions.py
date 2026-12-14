"""Admin reports share WAL snapshots with other requests without reserving the writer."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints.admin import (
    admin_budgets,
    admin_router_analytics,
    admin_system,
    admin_usage,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import admin_budgets_service, admin_router_analytics_service, admin_usage_service


@pytest.mark.parametrize("module", [admin_usage, admin_router_analytics, admin_system])
def test_report_gets_only_request_snapshots(module: Any) -> None:
    """Include CSV exports and all analytics variants, excluding non-DB endpoints."""
    dependencies = {
        route.path: dep.call
        for route in module.router.routes
        if "GET" in route.methods
        for dep in route.dependant.dependencies
        if dep.name == "db"
    }
    assert dependencies
    assert all(dep is auth_deps.get_db_read_transaction for dep in dependencies.values()), dependencies


async def _value(db: Any) -> int:
    """Read the test counter through a request's live connection."""
    row = await (await db.execute("SELECT value FROM report_probe")).fetchone()
    return row[0]


@pytest.mark.asyncio
async def test_reports_overlap_wal_commit_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both reports retain their initial snapshot while an admin mutation commits."""
    monkeypatch.setenv("TEST_MODE", "0")
    pool = DatabasePool(settings=Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'reports.db'}"))
    await pool.initialize()
    app = FastAPI()
    for module in (admin_usage, admin_router_analytics, admin_budgets):
        app.include_router(module.router)
    principal = object()
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal
    readers_ready = asyncio.Barrier(3)
    writes_done = asyncio.Event()
    snapshots = []

    async def get_pool() -> DatabasePool:
        return pool

    async def report(*, db: Any, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["principal"] is principal
        assert (await (await db.execute("PRAGMA query_only")).fetchone())[0] == 1
        before = await _value(db)
        await readers_ready.wait()
        await writes_done.wait()
        snapshots.append((before, await _value(db)))
        return {"items": [], "generated_at": datetime.now(timezone.utc)}

    async def update(*, db: Any, payload: Any, **kwargs: Any) -> dict[str, Any]:
        await db.execute("UPDATE report_probe SET value = ?", (payload.org_id,))
        if payload.org_id == 3:
            raise HTTPException(status_code=409, detail="rollback")
        return {"org_id": 2, "org_name": "A", "plan_name": "a", "plan_display_name": "A"}

    monkeypatch.setattr(auth_deps, "get_db_pool", get_pool)
    monkeypatch.setattr(admin_usage_service, "get_usage_top", report)
    monkeypatch.setattr(admin_router_analytics_service, "get_router_analytics_meta", report)
    monkeypatch.setattr(admin_budgets_service, "upsert_budget", update)

    try:
        async with pool.transaction() as db:
            assert (await (await db.execute("PRAGMA journal_mode")).fetchone())[0] == "wal"
            await db.execute("CREATE TABLE report_probe (value INTEGER)")
            await db.execute("INSERT INTO report_probe VALUES (1)")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                usage = group.create_task(client.get("/usage/top"))
                analytics = group.create_task(client.get("/router-analytics/meta"))
                await readers_ready.wait()
                assert (await client.post("/budgets", json={"org_id": 2})).status_code == 200
                assert (await client.post("/budgets", json={"org_id": 3})).status_code == 409
                writes_done.set()
            assert usage.result().status_code == analytics.result().status_code == 200
        assert snapshots == [(1, 1), (1, 1)]
        async with pool.acquire() as check:
            assert await _value(check) == 2
    finally:
        await pool.close()
