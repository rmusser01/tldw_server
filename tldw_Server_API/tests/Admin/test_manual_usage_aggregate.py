"""Exercise both manual rollup routes with the production repository."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_usage
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("stream", ["usage", "llm-usage"])]


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """Mount the actual routes without the unrelated admin dependencies."""
    app = FastAPI()
    app.include_router(admin_usage.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session


@pytest.fixture
def write(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Substitute only storage, retaining date selection and error translation."""

    @asynccontextmanager
    async def transaction(self: DatabasePool, *, repeatable_read: bool) -> AsyncIterator[object]:
        yield object()

    monkeypatch.setattr(DatabasePool, "transaction", transaction)
    monkeypatch.setattr(AuthnzUsageRepo, "_ensure_rollup_boundary", AsyncMock())
    write = AsyncMock()
    monkeypatch.setattr(AuthnzUsageRepo, "_write_usage_rollups", write)
    return write


@pytest.mark.parametrize("day", ["", "2025-02-29", "20260401", "2026-04-01T12:00:00", "today"])
async def test_invalid_day_never_rebuilds_today(
    client: httpx.AsyncClient, write: AsyncMock, stream: str, day: str
) -> None:
    response = await client.post(f"/{stream}/aggregate", params={"day": day})
    assert response.status_code == 422
    write.assert_not_awaited()


@pytest.mark.parametrize("day", ["2024-02-29", None])
async def test_reports_the_completed_utc_day(
    client: httpx.AsyncClient, write: AsyncMock, stream: str, day: str | None
) -> None:
    before = datetime.now(timezone.utc).date()
    response = await client.post(f"/{stream}/aggregate", params={"day": day} if day else {})
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    completed = date.fromisoformat(response.json()["day"])
    if day is None:
        assert before <= completed <= datetime.now(timezone.utc).date()
    else:
        assert completed == date.fromisoformat(day)
    write.assert_awaited_once()
    assert write.await_args.args == (completed, completed)
    assert write.await_args.kwargs["llm"] == (stream == "llm-usage")


@pytest.mark.parametrize("message", ["internal write failure", "database disk image is malformed"])
async def test_failed_or_skipped_rebuild_never_reports_success(
    client: httpx.AsyncClient, write: AsyncMock, stream: str, message: str
) -> None:
    write.side_effect = RuntimeError(message)
    response = await client.post(f"/{stream}/aggregate", params={"day": "2026-04-01"})
    write.assert_awaited_once()
    assert response.status_code == 500
    assert message not in response.text
