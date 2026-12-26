"""ACP schedule pagination through the mounted routes and native scheduler stores."""

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import acp_schedules, scheduler_workflows
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.services import workflows_scheduler

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
ACP_URL = "/api/v1/acp/schedules"
WORKFLOW_URL = "/api/v1/scheduler/workflows"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def schedule_routes(request, monkeypatch, tmp_path):
    if request.param == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    else:
        url = f"sqlite:///{tmp_path / 'schedules.db'}"
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", url)
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    svc = workflows_scheduler._WFRecurringScheduler()
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    app = FastAPI()
    app.include_router(acp_schedules.router, prefix="/api/v1")
    app.include_router(scheduler_workflows.router)
    app.dependency_overrides[acp_schedules.get_request_user] = lambda: User(id=1, username="owner", is_active=True)
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=1)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client, svc
    finally:
        if request.param == "postgres":
            svc._db.backend.get_pool().close_all()


async def test_acp_pages_select_owned_nonempty_configs_before_slicing(schedule_routes):
    client, svc = schedule_routes
    db = svc._get_db(1)
    for sid, day, config, tenant, owner in [
        ("plain-newest", 5, None, "default", "1"),
        ("empty", 5, "", "default", "1"),
        ("other-tenant", 5, "{}", "different", "1"),
        ("other-owner", 5, "{}", "default", "2"),
        ("b", 4, '{"prompt":"second"}', "default", "1"),
        ("a", 4, "{}", "default", "1"),
        ("middle", 3, None, "default", "1"),
        ("c", 2, " ", "default", "1"),
        ("d", 1, '{"prompt":"oldest"}', "default", "1"),
    ]:
        db.create_schedule(
            id=sid, tenant_id=tenant, user_id=owner, workflow_id=42 if not config else None,
            name=sid, cron="0 9 * * *", timezone="UTC", inputs={}, enabled=False, acp_config_json=config,
        )
        db.backend.execute(
            "UPDATE workflow_schedules SET created_at = ? WHERE id = ?", (f"2026-04-0{day}T09:00:00+00:00", sid)
        )

    pages = []
    for offset in (0, 2, 4):
        reply = await client.get(ACP_URL, params={"limit": 2, "offset": offset})
        assert reply.status_code == 200, reply.text
        pages.append(reply.json())
    assert [[row["id"] for row in page] for page in pages] == [["a", "b"], ["c", "d"], []]
    assert [row["acp_config"] for page in pages for row in page] == [{}, {"prompt": "second"}, {}, {"prompt": "oldest"}]

    mixed = await client.get(WORKFLOW_URL)
    assert mixed.status_code == 200, mixed.text
    assert {row["id"] for row in mixed.json()} == {"a", "b", "c", "d", "plain-newest", "empty", "middle"}


async def test_acp_list_accepts_only_valid_page_ranges(schedule_routes):
    client, _ = schedule_routes
    for params in ({"limit": 1}, {"limit": 200}, {"offset": 2**63 - 1}, {"offset": 2**63}):
        assert (await client.get(ACP_URL, params=params)).status_code == 200
    for params in ({"limit": 0}, {"limit": -1}, {"limit": 201}, {"offset": -1}):
        reply = await client.get(ACP_URL, params=params)
        assert reply.status_code == 422, (params, reply.text)
