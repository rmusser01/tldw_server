"""Prompt governance at the shared REST/WebSocket dispatch boundary."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoint
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig, ACPSandboxConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.prompt_utils import bounded_json_summary, normalize_prompt_content
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPResponseError
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import (
    ACPGovernanceDeniedError,
    ACPRunnerClient,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import ACPSandboxRunnerManager

pytestmark = pytest.mark.unit


@pytest.fixture(params=["local", "sandbox"])
def runner(request, tmp_path, monkeypatch):
    wire = SimpleNamespace(
        rpc_timeout_sec=0,
        call=AsyncMock(return_value=SimpleNamespace(result={"stopReason": "end"})),
    )
    if request.param == "sandbox":
        client = ACPSandboxRunnerManager(ACPSandboxConfig())
        monkeypatch.setattr(client, "_get_session_control_record", AsyncMock(return_value={"user_id": 7}))
        handle = SimpleNamespace(session_id="s", client=wire)
        monkeypatch.setattr(client, "_get_session", AsyncMock(return_value=handle))
    else:
        client = ACPRunnerClient(ACPRunnerConfig(command="unused"))
        client._session_owners["s"] = 7
        client._client = wire
    evaluate = AsyncMock(return_value={"action": "allow"})
    metric = Mock()
    monkeypatch.setattr(client._governance, "validate_change", evaluate)
    monkeypatch.setattr(client, "_resolve_governance_rollout_mode", lambda metadata: "enforce")
    monkeypatch.setattr(client, "_record_governance_check", metric)
    from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import ACPAuditDB

    store = SimpleNamespace(
        check_and_enforce_budget=AsyncMock(return_value=False),
        record_prompt=AsyncMock(return_value=None),
    )
    monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service._store", store)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.ACP_Audit_DB._audit_db",
        ACPAuditDB(str(tmp_path / "audit.db")),
    )
    return client, store, evaluate, metric, wire


async def _dispatch(client, prompt, user_id=7):
    return await endpoint._execute_acp_prompt(
        client=client, session_id="s", prompt=prompt, user_id=user_id, require_access_check=False
    )


@pytest.mark.asyncio
async def test_unchanged_content_has_one_decision_and_metric_per_turn(runner):
    client, store, evaluate, metric, wire = runner
    prompt = [{"role": "user", "content": "same input"}]
    store.build_bootstrap_prompt = AsyncMock(return_value=(copy.deepcopy(prompt), False))
    for count in (1, 2):
        await _dispatch(client, prompt)
        assert evaluate.await_count == metric.call_count == wire.call.await_count == count
        assert evaluate.await_args.kwargs["metadata"] == {"session_id": "s", "user_id": 7}


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_at", ["authored", "effective"])
async def test_bootstrap_enforces_both_decisions_before_dispatch(runner, deny_at):
    client, store, evaluate, metric, wire = runner
    prompt = [{"type": "text", "text": "hello"}]
    prepared = [{"type": "text", "text": "extra"}, *prompt]
    store.build_bootstrap_prompt = AsyncMock(return_value=(prepared, True))
    evaluate.side_effect = [
        {"action": "deny" if stage == deny_at else "allow"} for stage in ("authored", "effective")
    ]
    with pytest.raises(ACPGovernanceDeniedError):
        await _dispatch(client, prompt)
    assert evaluate.await_count == metric.call_count == (1 if deny_at == "authored" else 2)
    assert "extra" not in evaluate.await_args_list[0].kwargs["summary"]
    if deny_at == "effective":
        assert "extra" in evaluate.await_args_list[1].kwargs["summary"]
    wire.call.assert_not_awaited()


@pytest.mark.asyncio
async def test_changed_owner_keeps_each_context(runner):
    client, _, evaluate, metric, _ = runner
    await _dispatch(client, [{"type": "text", "text": "hello"}], user_id=8)
    assert [call.kwargs["metadata"]["user_id"] for call in evaluate.await_args_list] == [8, 7]
    assert metric.call_count == 2


@pytest.mark.asyncio
async def test_mention_does_not_mutate_authored_prompt(runner):
    client, _, evaluate, metric, _ = runner
    prompt = [{"role": "user", "content": "@tool", "metadata": {"original": True}}]
    original = copy.deepcopy(prompt)
    await _dispatch(client, prompt)
    assert prompt == original
    assert evaluate.await_count == metric.call_count == 2
    assert "tool_hints" not in evaluate.await_args_list[0].kwargs["summary"]
    assert "tool_hints" in evaluate.await_args_list[1].kwargs["summary"]


@pytest.mark.asyncio
async def test_direct_call_still_enforces_denial(runner):
    client, _, evaluate, metric, wire = runner
    evaluate.return_value = {"action": "deny"}
    with pytest.raises(ACPGovernanceDeniedError):
        await client.prompt("s", [{"type": "text", "text": "hello"}])
    wire.call.assert_not_awaited()
    assert evaluate.await_count == metric.call_count == 1


@pytest.mark.asyncio
async def test_large_prompt_does_not_serialize_whole_payload_for_diagnostics(runner, monkeypatch):
    client, _, evaluate, _, _ = runner
    text = 'a"雪' * 1_000_000
    prompt = [{"role": "user", "content": text}]
    expected = json.dumps([{"content": text[:1200], "role": "user"}], sort_keys=True)[:1200]
    dumps = json.dumps
    full = []

    def observe(value, *args, **kwargs):
        encoded = dumps(value, *args, **kwargs)
        if len(encoded) > 12000:
            full.append(len(encoded))
        return encoded

    monkeypatch.setattr(json, "dumps", observe)
    await _dispatch(client, prompt)
    assert evaluate.await_args.kwargs["summary"] == "session=s; prompt=" + expected
    assert full == []


@given(
    st.dictionaries(
        st.text(max_size=18),
        st.lists(st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=25)), max_size=8),
        max_size=12,
    ),
    st.integers(min_value=0, max_value=300),
)
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_summary_is_exact_sorted_json_prefix(payload, limit):
    assert bounded_json_summary(payload, max_chars=limit) == json.dumps(payload, sort_keys=True)[:limit]


@pytest.mark.parametrize("invalid", [{1: "coerced"}, ("tuple",), float("nan"), float("inf"), object()])
def test_normalization_still_rejects_non_json_metadata(invalid):
    with pytest.raises(ACPResponseError):
        normalize_prompt_content([{"type": "text", "text": "hello", "_meta": {"value": invalid}}])


@pytest.mark.asyncio
async def test_same_diagnostic_prefix_does_not_merge_distinct_inputs(runner):
    client, store, evaluate, metric, wire = runner
    text = "a" * 1400
    prompt = [{"type": "text", "text": text}]
    store.build_bootstrap_prompt = AsyncMock(return_value=([{"type": "text", "text": text + "!"}], True))
    evaluate.side_effect = [{"action": "allow"}, {"action": "deny"}]
    with pytest.raises(ACPGovernanceDeniedError):
        await _dispatch(client, prompt)
    assert evaluate.await_count == metric.call_count == 2
    assert evaluate.await_args_list[0].kwargs["summary"] == evaluate.await_args_list[1].kwargs["summary"]
    wire.call.assert_not_awaited()
