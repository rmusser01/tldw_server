"""Regression coverage for request-scoped ACP registry reads."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoints
from tldw_Server_API.app.core.Agent_Client_Protocol import agent_registry as registry
from tldw_Server_API.app.core.Agent_Client_Protocol import config as acp_config
from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.services import admin_acp_sessions_service
from tldw_Server_API.app.services.admin_acp_sessions_service import SessionRecord

pytestmark = pytest.mark.unit


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Exercise the ACP HTTP contracts without launching a runner."""
    app = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[endpoints.get_request_user] = lambda: SimpleNamespace(id=7)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> registry.AgentRegistry:
    """Load 100 entries with one shadowed YAML default."""
    path = tmp_path / "agents.yaml"
    agents = [
        {
            "type": f"agent-{n}",
            "name": f"Entry {n}",
            "default": n == 0,
            "command": f"missing-{n}",
            "acp_command": f"missing-{n}",
            "entrypoint_strategy": "native_acp",
        }
        for n in range(100)
    ]
    path.write_text(json.dumps({"agents": agents}))
    result = registry.AgentRegistry(str(path))
    result.load()
    result.register_agent(type="agent-0", name="API", adapter_version="v1")
    monkeypatch.setattr(registry, "get_agent_registry", lambda: result)
    return result


def test_agent_list_reads_registry_and_classifies_once(
    client: TestClient,
    catalog: registry.AgentRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each type needs one classification, even when the YAML default is overridden."""
    reload_check = Mock(wraps=catalog._maybe_reload)
    monkeypatch.setattr(catalog, "_maybe_reload", reload_check)
    classify = Mock(wraps=registry.classify_agent_entrypoint)
    monkeypatch.setattr(registry, "classify_agent_entrypoint", classify)
    which = Mock(return_value=None)
    monkeypatch.setattr(registry.shutil, "which", which)
    response = client.get("/acp/agents")
    assert response.status_code == 200
    body = response.json()
    assert body["default_agent"] == "agent-0"
    assert [a["type"] for a in body["agents"]] == [f"agent-{n}" for n in range(1, 100)] + ["agent-0"]
    assert body["agents"][-1]["name"] == "API"
    assert body["agents"][0]["entrypoint"]["primary_blocker"] == "binary_missing"
    assert not body["agents"][0]["is_configured"]
    assert (reload_check.call_count, classify.call_count, which.call_count) == (1, 100, 99)

    catalog.update_agent("agent-0", name="Changed")
    assert client.get("/acp/agents").json()["agents"][-1]["name"] == "Changed"
    catalog.deregister_agent("agent-0")
    assert client.get("/acp/agents").json()["agents"][0]["name"] == "Entry 0"


def test_sessions_share_one_stable_index_without_probes(
    client: TestClient,
    catalog: registry.AgentRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent update must not split a page between old and new metadata."""
    records = [SessionRecord(session_id=str(i), user_id=7, agent_type=f"agent-{i % 100}") for i in range(1000)]
    store = SimpleNamespace(list_sessions=AsyncMock(return_value=(records, len(records))))
    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    monkeypatch.setenv("ACP_CONTROL_RATE_LIMIT_PER_MINUTE", "10000")

    async def verify_access(session_id: str, user_id: int) -> bool:
        if session_id == "1":
            catalog.update_agent("agent-0", adapter_version="v2")
        return False

    monkeypatch.setattr(
        runner_client,
        "get_existing_runner_client",
        lambda: SimpleNamespace(verify_session_access=verify_access),
    )
    reload_check = Mock(wraps=catalog._maybe_reload)
    monkeypatch.setattr(catalog, "_maybe_reload", reload_check)
    classify = Mock(wraps=registry.classify_agent_entrypoint)
    monkeypatch.setattr(registry, "classify_agent_entrypoint", classify)
    which = Mock(return_value=None)
    monkeypatch.setattr(registry.shutil, "which", which)
    response = client.get("/acp/sessions?limit=1000")
    assert response.status_code == 200
    rows = response.json()["sessions"]
    assert len(rows) == 1000
    assert (reload_check.call_count, classify.call_count, which.call_count) == (1, 0, 0)
    assert {s["workspace_context"]["adapter_version"] for s in rows[::100]} == {"v1"}
    assert client.get("/acp/sessions?limit=1000").json()["sessions"][0]["workspace_context"]["adapter_version"] == "v2"


def test_unchanged_yaml_advances_check_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stable file needs one stat per interval, then edits must become visible."""
    path = tmp_path / "agents.yaml"
    path.write_text("agents: [{type: cli, name: Old}]")
    catalog = registry.AgentRegistry(str(path))
    catalog.load()
    mtime = path.stat().st_mtime
    stat = Mock(return_value=mtime)
    monkeypatch.setattr(registry.os.path, "getmtime", stat)
    now = catalog._last_load_time + catalog._reload_interval + 1
    monkeypatch.setattr(registry, "time", SimpleNamespace(time=lambda: now))
    assert catalog.entries[0].name == "Old"
    assert catalog.entries[0].name == "Old"
    assert stat.call_count == 1
    path.write_text("agents: [{type: cli, name: New}]")
    stat.return_value = mtime + 1
    now += catalog._reload_interval
    assert catalog.entries[0].name == "New"


def test_empty_catalog_uses_runner_then_static_fallback(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registry misses must keep the existing runner and built-in fallbacks."""
    path = tmp_path / "agents.yaml"
    path.write_text("agents: []")
    empty = registry.AgentRegistry(str(path))
    monkeypatch.setattr(registry, "get_agent_registry", lambda: empty)
    runner = SimpleNamespace(
        is_running=True,
        list_agents=AsyncMock(return_value={"agents": [{"type": "fake", "name": "Runner"}]}),
    )
    monkeypatch.setattr(acp_config, "load_acp_sandbox_config", lambda: None)
    monkeypatch.setattr(runner_client, "_runner_client", runner)
    assert client.get("/acp/agents").json()["default_agent"] == "fake"
    runner.list_agents.side_effect = RuntimeError("offline")
    assert client.get("/acp/agents").json()["default_agent"] == "claude_code"


def test_repeated_yaml_type_keeps_first_entrypoint(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate YAML types keep ordered rows and the original first-match lookup."""
    path = tmp_path / "agents.yaml"
    path.write_text(
        "agents:\n"
        "  - {type: cli, name: First, entrypoint_strategy: custom_template}\n"
        "  - {type: cli, name: Second, entrypoint_strategy: native_acp}\n"
    )
    duplicate = registry.AgentRegistry(str(path))
    monkeypatch.setattr(registry, "get_agent_registry", lambda: duplicate)
    classify = Mock(wraps=registry.classify_agent_entrypoint)
    monkeypatch.setattr(registry, "classify_agent_entrypoint", classify)
    rows = client.get("/acp/agents").json()["agents"]
    assert [row["name"] for row in rows] == ["First", "Second"]
    assert {row["entrypoint"]["probe_state"] for row in rows} == {"custom_template"}
    assert classify.call_count == 1


def test_session_registry_failure_keeps_the_page_usable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry failure should drop optional enrichment once, leaving session data intact."""
    records = [SessionRecord(session_id=str(i), user_id=7, agent_type="example", workspace_id="ws") for i in range(2)]
    store = SimpleNamespace(list_sessions=AsyncMock(return_value=(records, len(records))))
    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    monkeypatch.setenv("ACP_CONTROL_RATE_LIMIT_PER_MINUTE", "10000")
    monkeypatch.setattr(runner_client, "get_existing_runner_client", lambda: None)
    lookup = Mock(side_effect=OSError("registry offline"))
    monkeypatch.setattr(registry, "get_agent_registry", lookup)
    response = client.get("/acp/sessions")
    assert response.status_code == 200
    contexts = [row["workspace_context"] for row in response.json()["sessions"]]
    assert [(c["workspace_id"], c["runtime_backend"]) for c in contexts] == [("ws", None), ("ws", None)]
    lookup.assert_called_once_with()
