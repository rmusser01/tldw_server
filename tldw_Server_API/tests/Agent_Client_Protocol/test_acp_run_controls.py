"""Scheduler-backed ACP controls must survive admission, storage and dispatch."""

from __future__ import annotations

import json
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import acp_schedules, acp_triggers
from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import ACPSandboxRunnerManager
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.Scheduler.base.exceptions import PermanentTaskError
from tldw_Server_API.app.core.Scheduler.handlers.acp import _scheduled_acp_run, acp_run
from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler


_ZERO_BUDGET = 0
_REQUESTED_BUDGET = 100
_STORED_BUDGET = 123


@pytest.fixture(autouse=True)
def deployment(monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "false")
    monkeypatch.setenv("ACP_TRIGGER_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"model": "explicit"}, "unsupported_model"),
        ({"token_budget": _ZERO_BUDGET}, "unsupported_token_budget"),
        ({"sandbox_enabled": True}, "sandbox_unavailable"),
    ],
)
def test_mounted_submissions_reject_before_enqueue_or_save(client_user_only, monkeypatch, options, error):
    scheduler = AsyncMock()
    scheduler.submit.return_value = "queued"
    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", AsyncMock(return_value=scheduler))
    schedules = Mock()
    triggers = Mock()
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler.get_workflows_scheduler", lambda: schedules)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.triggers.ACPTriggerManager", lambda *_a, **_kw: triggers)
    for path, body in (
        ("sessions/prompt-async", {"prompt": "hello", **options}),
        ("schedules", {"name": "daily", "cron": "0 0 * * *", "prompt": "hello", **options}),
        ("triggers", {"name": "daily", "secret": secrets.token_hex(), "agent_config": options}),
    ):
        response = client_user_only.post("/api/v1/acp/" + path, json=body)
        assert response.status_code == 422, response.text
        assert response.json()["detail"] == error
    scheduler.submit.assert_not_awaited()
    schedules.create.assert_not_called()
    triggers.create_trigger.assert_not_called()


@pytest.mark.parametrize("requested", [True, False])
async def test_mounted_async_prompt_requires_sandbox_at_dispatch(client_user_only, monkeypatch, requested):
    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "true")
    scheduler = AsyncMock()
    scheduler.submit.return_value = "queued"
    monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", AsyncMock(return_value=scheduler))
    response = client_user_only.post(
        "/api/v1/acp/sessions/prompt-async", json={"prompt": "hello", "sandbox_enabled": requested}
    )
    assert response.status_code == 200, response.text
    payload = scheduler.submit.await_args.kwargs["payload"]
    assert payload["sandbox_enabled"] is True

    runner = AsyncMock(spec=ACPSandboxRunnerManager)
    runner.create_session.return_value = "sandbox-session"
    runner.prompt.return_value = {"content": "done"}
    monkeypatch.setattr(runner_client, "get_runner_client", AsyncMock(return_value=runner))
    result = await _scheduled_acp_run(payload)
    assert result["result"] == {"content": "done"}
    runner.prompt.assert_awaited_once_with("sandbox-session", [{"role": "user", "content": "hello"}])
    runner.close_session.assert_awaited_once_with("sandbox-session")

    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "false")
    with pytest.raises(PermanentTaskError, match="sandbox_unavailable"):
        await _scheduled_acp_run(payload)
    runner.create_session.assert_awaited_once()


@pytest.mark.parametrize("options", [{}, {"sandbox_enabled": True}, {"sandbox_enabled": False}])
async def test_deployment_never_runs_a_required_sandbox_on_local_client(monkeypatch, options):
    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "true")
    local = AsyncMock()
    monkeypatch.setattr(runner_client, "get_runner_client", AsyncMock(return_value=local))
    with pytest.raises(PermanentTaskError, match="sandbox_unavailable"):
        await _scheduled_acp_run({"user_id": 1, "prompt": "hello", **options})
    local.create_session.assert_not_called()


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"model": "explicit"}, "unsupported_model"),
        ({"token_budget": _REQUESTED_BUDGET}, "unsupported_token_budget"),
        ({"sandbox_enabled": True}, "sandbox_unavailable"),
        ({"sandbox_enabled": "false"}, "invalid_sandbox_enabled"),
    ],
)
async def test_legacy_settings_fail_before_runner_or_enqueue(monkeypatch, options, reason):
    get_runner = AsyncMock()
    monkeypatch.setattr(runner_client, "get_runner_client", get_runner)
    payload = {"user_id": 1, "prompt": "hello", **options}
    with pytest.raises(PermanentTaskError, match=reason):
        await _scheduled_acp_run(payload)
    assert (await acp_run(payload))["error"] == reason
    get_runner.assert_not_awaited()

    svc = _WFRecurringScheduler()
    svc._core_scheduler = AsyncMock(worker_pool=None)
    db = Mock()
    db.get_schedule.return_value = SimpleNamespace(
        id="daily", enabled=True, user_id="1", tenant_id="default", acp_config_json=json.dumps(payload)
    )
    monkeypatch.setattr(svc, "_get_db", lambda _: db)
    await svc._run_acp_schedule("daily", 1)
    svc._core_scheduler.submit.assert_not_awaited()
    assert db.set_history.call_args.kwargs["last_status"] == f"rejected_{reason}"


async def test_legacy_schedule_can_be_disabled_and_repaired(monkeypatch):
    svc = Mock()
    user = SimpleNamespace(id=1)
    schedule = SimpleNamespace(
        id="daily",
        name="daily",
        cron="0 0 * * *",
        enabled=True,
        timezone="UTC",
        last_run_at=None,
        next_run_at=None,
        last_status=None,
        misfire_grace_sec=300,
        coalesce=True,
        concurrency_mode="allow",
        created_at="2026-01-01T00:00:00Z",
        user_id="1",
        tenant_id="default",
        acp_config_json='{"model":"old","token_budget":123,"prompt":"hello"}',
    )
    svc.get.return_value = schedule
    svc.update_existing.return_value = schedule
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler.get_workflows_scheduler", lambda: svc)
    update = acp_schedules.ACPScheduleUpdate
    with pytest.raises(HTTPException, match="unsupported_model"):
        await acp_schedules.update_acp_schedule("daily", update(enabled=True), user)
    svc.update_existing.assert_not_called()
    await acp_schedules.update_acp_schedule("daily", update(enabled=False), user)
    svc.update_existing.assert_called_once_with(schedule, {"enabled": False})
    await acp_schedules.update_acp_schedule("daily", update(model=None, token_budget=None, enabled=True), user)
    changes = svc.update_existing.call_args.args[1]
    assert json.loads(changes["acp_config_json"]) == {"prompt": "hello"}
    assert changes["enabled"] is True


async def test_trigger_update_rejects_invalid_or_reenabled_legacy_controls(monkeypatch):
    manager = Mock()
    manager.get_trigger.return_value = {
        "owner_user_id": 1,
        "enabled": True,
        "agent_config": {"token_budget": _STORED_BUDGET},
    }
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.triggers.ACPTriggerManager",
        lambda *_a, **_kw: manager,
    )
    for changes in ({"enabled": True}, {"name": "renamed"}, {"agent_config": {"token_budget": _REQUESTED_BUDGET}}):
        with pytest.raises(HTTPException, match="unsupported_token_budget"):
            await acp_triggers.update_trigger(
                "daily", acp_triggers.TriggerUpdateRequest(**changes), SimpleNamespace(id=1)
            )
    manager.update_trigger.assert_not_called()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("[]", "rejected_invalid_acp_config"), ("{", "rejected_invalid_acp_config"),
     ('{"sandbox_enabled":false, "prompt":"scheduled"}', "queued")],
)
async def test_schedules_preserve_deployment_sandbox_and_reject_bad_configs(monkeypatch, raw, expected):
    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "true")
    svc = _WFRecurringScheduler()
    svc._core_scheduler = AsyncMock(worker_pool=None)
    db = Mock()
    db.get_schedule.return_value = SimpleNamespace(
        id="daily", enabled=True, user_id="1", tenant_id="default", concurrency_mode="skip", acp_config_json=raw
    )
    monkeypatch.setattr(svc, "_get_db", lambda _: db)
    await svc._run_acp_schedule("daily", 1)
    assert db.set_history.call_args.kwargs["last_status"] == expected
    if expected == "queued":
        payload = svc._core_scheduler.submit.await_args.kwargs["payload"]
        assert payload["sandbox_enabled"] is True
        assert payload["prompt"] == "scheduled"
    else:
        svc._core_scheduler.submit.assert_not_awaited()


async def test_workflow_schedule_patch_enforces_acp_run_controls(monkeypatch):
    """PATCH /api/v1/scheduler/workflows/{id} cannot bypass ACP run-control validation."""
    from tldw_Server_API.app.api.v1.endpoints import scheduler_workflows

    svc = Mock()
    user = SimpleNamespace(id=1, roles=[], permissions=[], tenant_id="default")
    schedule = SimpleNamespace(
        id="daily",
        name="daily",
        cron="0 0 * * *",
        enabled=False,
        timezone="UTC",
        workflow_id=None,
        managed_watchlist_job_id=None,
        tenant_id="default",
        user_id="1",
        acp_config_json='{"model":"old","prompt":"hello"}',
    )
    svc.get.return_value = schedule
    svc.update_existing.return_value = schedule
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler.get_workflows_scheduler", lambda: svc)

    with pytest.raises(HTTPException, match="unsupported_model"):
        await scheduler_workflows.update_schedule(
            "daily", scheduler_workflows.ScheduleUpdateRequest(enabled=True), user
        )
    svc.update_existing.assert_not_called()

    result = await scheduler_workflows.update_schedule(
        "daily", scheduler_workflows.ScheduleUpdateRequest(enabled=False), user
    )
    assert result == {"ok": True}
    svc.update_existing.assert_called_once_with(schedule, {"enabled": False})
