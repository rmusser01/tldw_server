"""Verify workspace probes overlap independently of executor and network timing."""

import asyncio
from typing import Any

import pytest

from tldw_Server_API.app.core.Workspaces import service_capabilities as services


@pytest.mark.asyncio
async def test_four_probes_start_before_release(monkeypatch: pytest.MonkeyPatch) -> None:
    answers: dict[str, Any] = {
        "mcp": {"enabled": True, "allowed_tools": ["search"], "approval_mode": "ask"},
        "acp_summary": {"agents": [{"is_configured": True}]},
        "sandbox_runtimes": [{"name": "docker", "available": True}],
        "provider_health": {"initialized": True, "providers": ["ollama"]},
    }
    started = {key: asyncio.Event() for key in answers}
    release = {key: asyncio.Event() for key in answers}

    async def probe(*args: Any, workspace_id: str, user_id: str, probe_name: str = "mcp") -> tuple[Any, None]:
        assert (workspace_id, user_id) == ("workspace", "owner")
        started[probe_name].set()
        await release[probe_name].wait()
        return answers[probe_name], None

    monkeypatch.setattr(services, "_collect_mcp_policy", probe)
    monkeypatch.setattr(services, "_to_thread_result", probe)
    collection = asyncio.create_task(
        services.collect_workspace_service_capabilities(workspace_id="workspace", user_id="owner")
    )
    try:
        async with asyncio.timeout(2):
            await asyncio.gather(*(event.wait() for event in started.values()))
    finally:
        for event in reversed(release.values()):
            event.set()
        projection = await collection

    result = projection["workspace_services"]
    assert result["mcp"]["reason_code"] == "mcp_approval_required"
    assert result["acp"]["reason_code"] == "acp_approval_required"
    assert result["sandbox"]["state"] == "available"
    assert result["provider"]["state"] == "available"
