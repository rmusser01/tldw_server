"""Exercise ACP permission requests against an isolated store without launching an agent."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import acp_permissions
from tldw_Server_API.app.core.Agent_Client_Protocol import policy_conditions, runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig, ACPSandboxConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.governance_filter import GovernanceFilter
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient, ActivePrompt
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import (
    ACPSandboxRunnerManager,
    SandboxSessionHandle,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage
from tldw_Server_API.app.core.Agent_Client_Protocol.stream_client import ACPStreamClient
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services import admin_acp_sessions_service
from tldw_Server_API.app.services.acp_runtime_policy_service import ACPRuntimePolicyService

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
ROUTE = "/api/v1/acp/permissions/decisions"


@pytest.fixture
async def policy(tmp_path, monkeypatch):
    db = ACPSessionsDB(str(tmp_path / "policy.db"))
    store = admin_acp_sessions_service.ACPSessionStore(db)
    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    await store.register_session("local", user_id=42, agent_type="custom", cwd="/test")
    app = FastAPI()
    app.include_router(acp_permissions.router, prefix="/api/v1")
    app.dependency_overrides[acp_permissions.get_request_user] = lambda: SimpleNamespace(id=42)
    doc = {"allowed_tools": ["sample.*"]}
    resolver = SimpleNamespace(resolve_for_context=AsyncMock(return_value={"policy_document": doc}))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as api:
        yield SimpleNamespace(db=db, store=store, doc=doc, resolver=resolver, api=api)
    db.close()


@pytest.fixture(params=["native", "sandbox"])
async def live(request, policy, monkeypatch):
    sid = "local"
    source = None
    client: ACPRunnerClient | ACPSandboxRunnerManager
    current = asyncio.current_task()
    assert current is not None
    if request.param == "native":
        client = ACPRunnerClient(ACPRunnerConfig(command="echo"))
        client._session_owners[sid] = 42
    else:
        client = ACPSandboxRunnerManager(ACPSandboxConfig())
        source = ACPStreamClient(send_bytes=AsyncMock())
        client._sessions[sid] = SandboxSessionHandle(sid, 42, "fixture", "run", source, current)
    op = ActivePrompt(source_client=source, task=current)
    client._active_prompts[sid] = op
    client._runtime_policy_service = ACPRuntimePolicyService(policy_resolver=policy.resolver)
    monkeypatch.setattr(client, "_get_acp_session_store", AsyncMock(return_value=policy.store))
    monkeypatch.setattr(client, "check_permission_governance", AsyncMock(return_value=None))
    reviews = []

    async def reject_prompt(session_id, event):
        if event["type"] == "permission_request":
            reviews.append(event)
            await client.respond_to_permission(session_id, event["request_id"], False)

    monkeypatch.setattr(client, "_broadcast_to_session", reject_prompt)

    async def ask(name="sample.write"):
        message = ACPMessage(
            jsonrpc="2.0",
            id="synthetic",
            method="session/request_permission",
            params={"sessionId": sid, "tool": {"name": name, "input": {"labels": {"team": "test"}}}},
        )
        handler = (
            client._handle_request(message, source_client=source)
            if isinstance(client, ACPSandboxRunnerManager)
            else client._handle_request(message)
        )
        reply = await asyncio.wait_for(handler, timeout=5)
        return reply.result["outcome"]

    return SimpleNamespace(client=client, reviews=reviews, ask=ask, op=op)


async def test_remembered_decision_api_and_revocation(policy, live):
    saved = await policy.api.post(
        ROUTE,
        json={"tool_pattern": "sample.*", "decision": "deny", "session_id": "local"},
    )
    assert saved.status_code == 201
    assert (await policy.api.get(ROUTE)).json() == [saved.json()]
    assert (await live.ask("sample.read"))["outcome"] == "denied"
    assert not live.reviews
    assert (await policy.api.delete(f"{ROUTE}/{saved.json()['id']}")).status_code == 200
    assert (await live.ask("sample.read"))["outcome"] == "approved"
    assert (await policy.api.get(ROUTE)).json() == []
    await live.ask()
    assert len(live.reviews) == 1


async def test_global_precedence_and_stronger_policy(policy, live):
    for scope, decision in [("global", "allow"), ("session", "deny")]:
        saved = await policy.api.post(
            ROUTE,
            json={"tool_pattern": "sample.*", "decision": decision, "scope": scope, "session_id": "local"},
        )
        assert saved.status_code == 201
    assert (await live.ask())["outcome"] == "approved"
    policy.doc["denied_tools"] = ["sample.write"]
    assert (await live.ask())["deny_reason"] == "tool_denied_by_policy"
    del policy.doc["denied_tools"]
    live.client.check_permission_governance.return_value = {"action": "deny", "rollout_mode": "enforce"}
    assert (await live.ask())["deny_reason"] == "governance_denied"
    live.client.check_permission_governance.return_value = {"action": "deny", "rollout_mode": "shadow"}
    assert (await live.ask())["outcome"] == "approved"
    live.client.check_permission_governance.return_value = {"action": "require_approval"}
    await live.ask()
    assert len(live.reviews) == 1
    live.client.check_permission_governance.return_value = None
    policy.doc["approval_mode"] = "require_approval"
    await live.ask()
    assert len(live.reviews) == 2


async def test_unrelated_and_expired_decisions_preserve_review(policy, live, monkeypatch):
    for key, user, sid, expiry in [
        ("other-user", 2, "local", None),
        ("other-session", 42, "different", None),
        ("expired", 42, "local", "2000-01-01T00:00:00Z"),
    ]:
        policy.db.insert_permission_decision(key, user, "sample.*", "allow", session_id=sid, expires_at=expiry)
    await live.ask()
    assert len(live.reviews) == 1

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic storage failure")

    monkeypatch.setattr(policy.db, "check_permission_decision", unavailable)
    await live.ask()
    assert len(live.reviews) == 2
    await live.ask("sample.read")
    assert len(live.reviews) == 3


@pytest.mark.parametrize(
    "conditions",
    [
        {"required_labels": {"team": "test"}},
        {"source_ips": ["192.0.2.0/24"]},
        {"valid_from": "not a date"},
        {"valid_until": "2000-01-01T00:00:00Z"},
        {"delegation": {"principal_type": "agent", "principal_id": "42"}},
        {"required_labels": ["team"]},
        {"unknown": True},
        "invalid",
    ],
)
async def test_inapplicable_grants_are_never_used(policy, live, conditions):
    policy.doc["conditions"] = conditions
    assert (await live.ask("sample.read"))["outcome"] == "denied"
    snapshot = await live.client._get_runtime_policy_snapshot("local")
    adapter = GovernanceFilter(bus=AsyncMock(), policy_snapshot=snapshot)
    assert adapter._check_snapshot_policy("sample.read") != "auto"


async def test_source_change_has_a_bounded_lifetime(policy, live, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(runner_client, "_policy_clock", lambda: now[0])
    assert (await live.ask("sample.read"))["outcome"] == "approved"
    policy.resolver.resolve_for_context.return_value = {"policy_document": {"denied_tools": ["sample.*"]}}
    now[0] = 4.99
    assert (await live.ask("sample.read"))["outcome"] == "approved"
    assert policy.resolver.resolve_for_context.await_count == 1
    now[0] = 5.0
    first, second = await asyncio.gather(live.ask("sample.read"), live.ask("sample.read"))
    assert first["outcome"] == second["outcome"] == "denied"
    assert policy.resolver.resolve_for_context.await_count == 2


async def test_missing_fingerprint_cannot_restore_stale_grant(policy, live):
    assert (await live.ask("sample.read"))["outcome"] == "approved"
    await policy.store.update_policy_snapshot_state(
        "local",
        policy_snapshot_version=None,
        policy_snapshot_fingerprint=None,
        policy_snapshot_refreshed_at=None,
        policy_summary=None,
        policy_provenance_summary=None,
        policy_refresh_error="unavailable",
    )
    policy.resolver.resolve_for_context.side_effect = RuntimeError("offline")
    assert (await live.ask("sample.read"))["deny_reason"] == "policy_snapshot_unavailable"
    assert "local" not in live.client._runtime_policy_snapshots


@pytest.mark.parametrize("mode", ["enforce", "shadow", "off"])
async def test_scoped_policy_matches_in_both_handlers_and_adapter(policy, live, monkeypatch, mode):
    instant = datetime(2026, 4, 7, tzinfo=timezone.utc)
    monkeypatch.setattr(policy_conditions, "_utcnow", lambda: instant)
    live.client.check_permission_governance.return_value = {"action": "allow", "rollout_mode": mode}
    policy.doc["conditions"] = {
        "valid_from": instant.isoformat(),
        "valid_until": instant.isoformat(),
        "required_labels": {"agent_type": "custom"},
        "source_ips": ["192.0.2.0/24"],
        "delegation": {"principal_type": "user", "principal_id": "7"},
    }
    import json
    from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import SessionEventBus

    conn = policy.db._get_conn()
    conn.execute("UPDATE sessions SET ancestry_chain_json = ? WHERE session_id = 'local'", (json.dumps(["user:7"]),))
    conn.commit()
    live.op.client_ip = "192.0.2.8"
    snapshot = await live.client._get_runtime_policy_snapshot("local")
    adapter_context = {**snapshot.context_summary, "client_ip": live.op.client_ip}
    adapter = GovernanceFilter(bus=SessionEventBus("local"), policy_snapshot=snapshot, session_metadata=adapter_context)
    assert adapter._check_snapshot_policy("sample.read") == "auto"
    assert (await live.ask("sample.read"))["outcome"] == "approved"

    for bad_chain in [["agent:7"], ["7"], [{"principal_type": "agent", "principal_id": "7"}]]:
        conn.execute("UPDATE sessions SET ancestry_chain_json = ? WHERE session_id = 'local'", (json.dumps(bad_chain),))
        conn.commit()
        live.client._clear_runtime_policy_session_state("local")
        adapter_context["ancestry_chain"] = bad_chain
        assert adapter._check_snapshot_policy("sample.read") != "auto"
        assert (await live.ask("sample.read"))["outcome"] == "denied"


async def test_configured_review_cannot_be_replaced_by_user_allow(policy, live):
    policy.db.create_permission_policy("admin", '[{"tool_pattern": "sample.*", "tier": "individual"}]')
    policy.db.insert_permission_decision("choice", 42, "sample.*", "allow", scope="global")
    await live.ask("sample.read")
    assert len(live.reviews) == 1


async def test_different_live_owner_never_inherits_cached_approval(policy, live):
    assert (await live.ask("sample.read"))["outcome"] == "approved"
    if isinstance(live.client, ACPRunnerClient):
        live.client._session_owners["local"] = 777
    else:
        live.client._sessions["local"].user_id = 777
    assert (await live.ask("sample.read"))["outcome"] == "denied"


async def test_reader_does_not_list_every_decision(policy, live, monkeypatch):
    policy.db.insert_permission_decision("choice", 42, "sample.*", "deny", scope="global")
    monkeypatch.setattr(policy.db, "list_permission_decisions", lambda **kwargs: pytest.fail("listed all decisions"))
    assert (await live.ask("sample.read"))["deny_reason"] == "remembered_deny"


def _make_ownerless_runner(policy, monkeypatch):
    client = ACPRunnerClient(ACPRunnerConfig(command="echo"))
    client._active_prompts["local"] = ActivePrompt()
    client._runtime_policy_service = ACPRuntimePolicyService(policy_resolver=policy.resolver)
    monkeypatch.setattr(client, "_get_acp_session_store", AsyncMock(return_value=policy.store))
    monkeypatch.setattr(client, "check_permission_governance", AsyncMock(return_value=None))
    registry = runner_client.SessionWebSocketRegistry("local")
    registry.exact_approved_hashes.add(runner_client._exact_tool_input_hash("sample.write", {}))
    client._ws_registry["local"] = registry

    async def review(sid, event):
        if event["type"] == "permission_request":
            await client.respond_to_permission(sid, event["request_id"], False)

    monkeypatch.setattr(client, "_broadcast_to_session", review)
    return client


async def test_ownerless_prompt_cannot_reuse_exact_or_persisted_grants(policy, monkeypatch):
    policy.db.insert_permission_decision("choice", 42, "sample.*", "allow", scope="global")
    client = _make_ownerless_runner(policy, monkeypatch)
    response = await asyncio.wait_for(
        client._handle_request(
            ACPMessage(
                jsonrpc="2.0",
                id="unowned",
                method="session/request_permission",
                params={"sessionId": "local", "tool": {"name": "sample.write", "input": {}}},
            )
        ),
        timeout=5,
    )
    assert response.result["outcome"]["outcome"] == "denied"


async def test_worker_refresh_never_extends_another_workers_deadline(policy, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(runner_client, "_policy_clock", lambda: now[0])
    clients: list[ACPRunnerClient | ACPSandboxRunnerManager] = [
        ACPRunnerClient(ACPRunnerConfig(command="echo")),
        ACPSandboxRunnerManager(ACPSandboxConfig()),
    ]
    for client in clients:
        monkeypatch.setattr(client, "_get_acp_session_store", AsyncMock(return_value=policy.store))
        client._runtime_policy_service = ACPRuntimePolicyService(policy_resolver=policy.resolver)
        await client._get_runtime_policy_snapshot("local")
    now[0] = 4
    await clients[1]._get_runtime_policy_snapshot("local", force_refresh=True)
    policy.resolver.resolve_for_context.return_value = {
        "policy_version": "rev-2",
        "policy_document": {"denied_tools": ["sample.read"]},
    }
    now[0] = 5
    first = await clients[0]._get_runtime_policy_snapshot("local")
    second = await clients[1]._get_runtime_policy_snapshot("local")
    assert first is not None and second is not None
    assert first.policy_snapshot_version == second.policy_snapshot_version == "rev-2"
    assert first.policy_snapshot_fingerprint == second.policy_snapshot_fingerprint
    assert policy.resolver.resolve_for_context.await_count == 5
