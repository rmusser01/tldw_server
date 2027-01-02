"""Session creation compatibility through the Scheduler and Workflow ACP adapters."""

from unittest.mock import AsyncMock, create_autospec

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import ACPSandboxRunnerManager
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.Scheduler.handlers.acp import acp_run
from tldw_Server_API.app.core.Workflows.adapters.integration import acp as stage


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["scheduler", "workflow"])
@pytest.mark.parametrize(
    "signature",
    [
        "internal",
        "legacy",
        "positional_option",
        "scoped",
        "sandbox",
        "partial",
        "no_owner",
        "positional_owner",
        "positional_cwd",
        "positional_scope",
        "kwargs_only",
    ],
)
async def test_adapter_selects_signature_once(monkeypatch, caller, signature, isolated_session_capacity):
    calls = []
    scope = {
        "workspace_id": "workspace",
        "workspace_group_id": "group",
        "scope_snapshot_id": "snapshot",
        "persona_id": "persona",
    }

    class Runner:
        prompt = AsyncMock(return_value={"content": "read"})
        close_session = AsyncMock()

    async def scoped(*, cwd, user_id, **kwargs):
        calls.append((cwd, user_id, kwargs))
        if signature == "internal":
            raise TypeError("failure inside scoped session creation")
        return "session"

    async def legacy(*, cwd, user_id):
        calls.append((cwd, user_id, {}))
        return "session"

    async def positional_option(agent_type=None, /, *, cwd, user_id, **extras):
        calls.append((cwd, user_id, extras))
        return "session"

    async def positional_owner(user_id=None, /, *, cwd, **extras):
        calls.append((cwd, user_id, extras))
        return "session"

    async def positional_cwd(cwd=None, /, *, user_id, **extras):
        calls.append((cwd, user_id, extras))
        return "session"

    async def positional_scope(workspace_id=None, /, *, cwd, user_id, **extras):
        calls.append((cwd, user_id, extras))
        return "session"

    async def kwargs_only(**kwargs):
        calls.append((kwargs.pop("cwd"), kwargs.pop("user_id"), kwargs))
        return "session"

    async def no_owner(*, cwd):
        calls.append((cwd, None, {}))
        return "session"

    runner = Runner()
    runner.create_session = {
        "legacy": legacy,
        "positional_owner": positional_owner,
        "positional_cwd": positional_cwd,
        "positional_scope": positional_scope,
        "kwargs_only": kwargs_only,
        "no_owner": no_owner,
        "partial": legacy,
        "positional_option": positional_option,
    }.get(signature, scoped)
    if signature == "sandbox":
        runner = create_autospec(ACPSandboxRunnerManager, instance=True)
        runner.create_session.side_effect = scoped
        runner.prompt.return_value = {"content": "read"}
    provider = AsyncMock(return_value=runner)
    monkeypatch.setattr(runner_client, "get_runner_client", provider)
    monkeypatch.setattr(stage, "get_runner_client", provider)
    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    monkeypatch.setattr(stage, "_register_workflow_session", AsyncMock())
    monkeypatch.setattr(stage, "_verify_session_access", AsyncMock(return_value=True))
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    monkeypatch.setattr(stage, "get_acp_session_store", AsyncMock(return_value=ACPSessionStore()))
    options = (
        scope
        if signature in ("internal", "scoped", "partial", "sandbox", "positional_scope", "kwargs_only")
        else {"persona_id": None, "agent_type": "demo"}
    )
    if caller == "scheduler":
        result = await acp_run({"user_id": 7, "prompt": "Summarize", **options})
        ok = result.get("error") is None
    else:
        result = await stage.run_acp_stage_adapter(
            {"stage": "impl", "prompt_template": "Summarize", **options}, {"user_id": "7", "inputs": {}}
        )
        ok = result.get("status") == "ok"
    assert ok is (signature in ("legacy", "scoped", "sandbox", "positional_option", "kwargs_only"))
    if signature in ("partial", "no_owner", "positional_owner", "positional_cwd", "positional_scope"):
        assert not calls
    else:
        assert calls == [("/workspace", 7, {} if signature in ("legacy", "positional_option") else scope)]
    if not ok:
        runner.prompt.assert_not_awaited()
