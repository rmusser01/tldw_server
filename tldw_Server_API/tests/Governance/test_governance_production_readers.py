"""Verify production governance decisions against an isolated SQLite store."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.Governance.service import GovernanceService
from tldw_Server_API.app.core.Governance.store import GovernanceStore
from tldw_Server_API.app.core.MCP_unified import config, protocol
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.governance_module import GovernanceModule
from tldw_Server_API.app.core.MCP_unified.protocol_types import GovernanceDeniedError, RequestContext

pytestmark = pytest.mark.integration


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Exercise real constructors without opening the installation's database."""
    db = tmp_path / "rules.db"
    monkeypatch.setenv("MCP_GOVERNANCE_DB_PATH", str(db))
    monkeypatch.setenv("MCP_GOVERNANCE_FALLBACK_MODE", "warn_only")
    settings = config.MCPConfig()
    monkeypatch.setattr(config, "get_config", lambda: settings)
    monkeypatch.setattr(protocol, "get_config", lambda: settings)
    return db, settings


def _clients():
    runner = ACPRunnerClient(SimpleNamespace(command="echo", args=[], env={}, cwd=None, startup_timeout_sec=0))
    module = GovernanceModule(ModuleConfig(name="governance"))
    return runner, protocol.MCPProtocol(), module


async def _decide(runner, proto, module, mode="shadow", workspace="w1"):
    metadata = {"governance_rollout_mode": mode, "workspace_id": workspace, "org_id": 7}
    context = RequestContext(request_id="rule-test", user_id="8", metadata=metadata.copy())
    acp = await runner.check_prompt_governance("test", [], metadata=metadata)
    mcp = await proto._run_governance_preflight(tool_name="acp.sample", tool_args={}, tool_def=None, context=context)
    tool = await module.execute_tool(
        "governance.validate_change",
        {"surface": "mcp_tool", "summary": "Example", "category": "acp"},
        context,
    )
    return acp, mcp, tool


async def _seed(db):
    store = GovernanceStore(str(db))
    await store.ensure_schema()
    now = datetime.now(timezone.utc)
    earlier = (now - timedelta(minutes=5)).isoformat()
    later = (now + timedelta(minutes=5)).isoformat()
    async with store._connect() as conn:
        await conn.executemany(
            """INSERT INTO governance_rules
               (org_id, workspace_id, category, action, status, effective_from, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (7, "w1", "acp", "require_approval", "active", earlier, later),
                (7, "w1", "acp", "deny", "active", None, earlier),
                (7, "w1", "acp", "deny", "active", later, None),
                (7, "w1", "acp", "deny", "draft", None, None),
                (8, "w1", "acp", "deny", "active", None, None),
                (7, "w1", "other", "deny", "active", None, None),
            ],
        )
        await conn.commit()


async def test_scopes_and_utc_windows_are_shared(paths):
    db, _ = paths
    await _seed(db)
    clients = _clients()
    for decision in await _decide(*clients):
        assert decision["action"] == "require_approval"
        assert list(decision["matched_rules"]) == ["governance_rules:1"]
        assert not decision.get("fallback_reason")
    for decision in await _decide(*clients, workspace="other"):
        assert decision["action"] == "allow"
        assert not decision.get("fallback_reason")


@pytest.mark.parametrize("mode, expected", [("warn_only", "warn"), ("fail_open", "allow"), ("fail_closed", "deny")])
@pytest.mark.parametrize("failure", ["missing", "no_result", "sqlite"])
async def test_unavailable_reader_is_not_a_successful_empty_match(mode, expected, failure, tmp_path):
    store = GovernanceStore(str(tmp_path / "no-schema.db"))
    loader = {"missing": object(), "no_result": SimpleNamespace(get_candidates=lambda **kw: None), "sqlite": store}
    svc = GovernanceService(store=store, policy_loader=loader[failure], default_fallback_mode=mode)
    decision = await svc.validate_change(surface="acp_prompt", summary="Example")
    assert decision.action == expected
    assert decision.fallback_reason == "backend_unavailable"
    assert not decision.matched_rules


@pytest.mark.parametrize("mode, expected", [("warn_only", "warn"), ("fail_open", "allow"), ("fail_closed", "deny")])
async def test_startup_outage_and_recovery(paths, mode, expected):
    db, settings = paths
    settings.governance_fallback_mode = mode
    db.mkdir()
    clients = _clients()
    for decision in await _decide(*clients):
        assert decision["action"] == expected
        assert decision["fallback_reason"] == "backend_unavailable"
    db.rmdir()
    await _seed(db)
    for decision in await _decide(*clients):
        assert decision["action"] == "require_approval"


async def test_off_skips_store_and_enforcement_honors_closed_mode(paths):
    db, settings = paths
    settings.governance_fallback_mode = "fail_closed"
    runner, proto, _ = _clients()
    metadata = {"governance_rollout_mode": "off"}
    context = RequestContext(request_id="off", user_id="8", metadata=metadata)
    assert (await runner.check_prompt_governance("test", [], metadata=metadata))["action"] == "allow"
    off = await proto._run_governance_preflight(tool_name="acp.sample", tool_args={}, tool_def=None, context=context)
    assert off["rollout_mode"] == "off"
    assert not db.exists()
    db.mkdir()
    context.metadata["governance_rollout_mode"] = "enforce"
    acp = await runner.check_prompt_governance("test", [], metadata=context.metadata)
    assert acp["action"] == "deny"
    with pytest.raises(GovernanceDeniedError):
        await proto._run_governance_preflight(tool_name="acp.sample", tool_args={}, tool_def=None, context=context)


@pytest.mark.parametrize("mode, expected", [("warn_only", "warn"), ("fail_open", "allow"), ("fail_closed", "deny")])
async def test_read_failure_after_a_successful_lookup_uses_configured_mode(paths, mode, expected):
    db, settings = paths
    settings.governance_fallback_mode = mode
    clients = _clients()
    for decision in await _decide(*clients):
        assert decision["action"] == "allow"
        assert not decision.get("fallback_reason")
    db.rename(db.with_suffix(".old"))
    db.mkdir()
    for decision in await _decide(*clients):
        assert decision["action"] == expected
        assert decision["fallback_reason"] == "backend_unavailable"


async def test_module_honors_explicit_store_and_validation_override(paths, tmp_path):
    db, _ = paths
    custom = tmp_path / "other.db"
    custom.mkdir()
    module = GovernanceModule(ModuleConfig(name="governance", settings={"sqlite_path": str(custom)}))
    result = await module.execute_tool(
        "governance.validate_change",
        {"surface": "mcp_tool", "summary": "Example", "category": "acp", "fallback_mode": "fail_closed"},
    )
    assert result["action"] == "deny"
    assert result["fallback_reason"] == "backend_unavailable"
    assert not db.exists()
    with pytest.raises(RuntimeError, match="Governance store unavailable"):
        await module.execute_tool("governance.resolve_gap", {"question": "Example"})


async def test_live_rule_denies_only_in_enforce_mode(paths):
    db, _ = paths
    await _seed(db)
    async with GovernanceStore(str(db))._connect() as conn:
        await conn.execute("UPDATE governance_rules SET action = 'deny' WHERE id = 1")
        await conn.commit()
    clients = _clients()
    for decision in await _decide(*clients):
        assert decision["action"] == "deny"
        assert list(decision["matched_rules"]) == ["governance_rules:1"]
    with pytest.raises(GovernanceDeniedError) as exc:
        await _decide(*clients, mode="enforce")
    assert list(exc.value.governance["matched_rules"]) == ["governance_rules:1"]


@pytest.mark.parametrize("mode", ["fail_open", "fail_closed"])
async def test_fallback_modes_are_not_rule_actions(mode):
    loader = SimpleNamespace(get_candidates=lambda **kw: [{"action": mode}])
    svc = GovernanceService(store=None, policy_loader=loader)
    decision = await svc.validate_change(surface="acp_prompt", summary="Example")
    assert decision.action == "deny"
    assert decision.fallback_reason == "invalid_candidate_action"
