"""Horizon 3.2 TDD tests: Plan/Todo, Ask-User, Steer/Redirect, Dispatch Hold, Child Routing, Usage, Hooks."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoints
from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
    ACPAskUserAnswerRequest,
    ACPDispatchHoldRequest,
    ACPPlanUpdateRequest,
    ACPSteerDirectiveRequest,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
    ACPInteractiveControlHub,
    AgentChildRouteError,
    HookEvaluationResult,
    aggregate_session_usage,
    get_acp_interactive_control_hub,
    resolve_agent_child_chat_route,
)


@pytest.mark.asyncio
async def test_ask_user_enforces_zero_silent_preselection_and_attempt_fencing() -> None:
    hub = ACPInteractiveControlHub()
    card = hub.create_ask_user(
        session_id="s-ask",
        question="Which test suite should run?",
        options=[
            {"id": "unit", "label": "Unit tests"},
            {"id": "e2e", "label": "E2E tests"},
        ],
        allow_free_text=True,
        multi_select=False,
        timeout_seconds=10,
        attempt_id="att-1",
        generation=2,
    )
    wire = card.to_wire_card()
    assert wire["type"] == "ask_user_request"
    assert len(wire["options"]) == 2
    assert "selected" not in wire["options"][0]

    # Empty answer MUST be rejected (zero silent preselection).
    ok, err = hub.answer_ask_user(
        session_id="s-ask",
        request_id=card.request_id,
        selected_option_ids=[],
        free_text="   ",
        attempt_id="att-1",
        generation=2,
    )
    assert ok is False and err == "explicit_answer_required"

    # Wrong generation MUST be rejected with attempt_stale.
    ok, err = hub.answer_ask_user(
        session_id="s-ask",
        request_id=card.request_id,
        selected_option_ids=["unit"],
        attempt_id="att-1",
        generation=1,
    )
    assert ok is False and err == "attempt_stale"

    # Multiple choices on single_select MUST be rejected.
    ok, err = hub.answer_ask_user(
        session_id="s-ask",
        request_id=card.request_id,
        selected_option_ids=["unit", "e2e"],
        attempt_id="att-1",
        generation=2,
    )
    assert ok is False and err == "single_select_only"

    # Valid explicit answer resolves future cleanly.
    waiter = asyncio.create_task(hub.wait_for_ask_user(card))
    ok, err = hub.answer_ask_user(
        session_id="s-ask",
        request_id=card.request_id,
        selected_option_ids=["unit"],
        free_text="Focus on ACP tests",
        attempt_id="att-1",
        generation=2,
    )
    assert ok is True and err is None
    res = await waiter
    assert res == {
        "outcome": "answered",
        "selected_option_ids": ["unit"],
        "free_text": "Focus on ACP tests",
    }


@pytest.mark.asyncio
async def test_steer_redirect_dispatch_hold_and_plan_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = get_acp_interactive_control_hub()
    hub.clear_session("s-h32")

    fake_client = SimpleNamespace(
        verify_session_access=AsyncMock(return_value=True),
        agent_capabilities={"fs": True},
        _broadcast_to_session=AsyncMock(),
        get_active_attempt_snapshot=lambda _sid: {"attempt_id": "att-9", "generation": 3},
    )
    monkeypatch.setattr(endpoints, "get_runner_client", AsyncMock(return_value=fake_client))
    user = SimpleNamespace(id=1, username="tester")

    # Plan update distinct from model thinking
    plan_res = await endpoints.acp_session_set_plan(
        session_id="s-h32",
        payload=ACPPlanUpdateRequest(
            tasks=[
                {"id": "t1", "title": "Inspect ACP transport", "status": "completed"},
                {"id": "t2", "title": "Verify race tests", "status": "in_progress"},
            ],
            attempt_id="att-9",
            generation=3,
        ),
        user=user,
    )
    assert plan_res["type"] == "plan_update"
    assert len(plan_res["tasks"]) == 2
    fetched = await endpoints.acp_session_get_plan(session_id="s-h32", user=user)
    assert fetched["tasks"][1]["status"] == "in_progress"

    # Steer & Redirect with command_id deduplication
    steer1 = await endpoints.acp_session_steer(
        session_id="s-h32",
        payload=ACPSteerDirectiveRequest(content="Keep diffs minimal", attempt_id="att-9", generation=3, command_id="cmd-steer-1"),
        user=user,
    )
    steer2 = await endpoints.acp_session_steer(
        session_id="s-h32",
        payload=ACPSteerDirectiveRequest(content="Duplicate ignored", attempt_id="att-9", generation=3, command_id="cmd-steer-1"),
        user=user,
    )
    assert steer1["directive"]["content"] == steer2["directive"]["content"] == "Keep diffs minimal"

    redir = await endpoints.acp_session_redirect(
        session_id="s-h32",
        payload=ACPSteerDirectiveRequest(content="Stop writing docs and fix test", attempt_id="att-9", generation=3),
        user=user,
    )
    assert redir["directive"]["mode"] == "redirect"

    # Dispatch hold blocks new prompt admission with 409 dispatch_held without cancelling active work
    hold_res = await endpoints.acp_session_dispatch_hold(
        session_id="s-h32",
        payload=ACPDispatchHoldRequest(held=True, reason="Operator pause"),
        user=user,
    )
    assert hold_res["held"] is True
    with pytest.raises(HTTPException) as exc:
        await endpoints._enforce_acp_prompt_guards(session_id="s-h32", user_id=1)
    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "dispatch_held"

    # Capabilities preview exposes exact HTTP/SSE transports and honest supports_session_load=False
    caps = await endpoints.acp_session_capabilities_preview(session_id="s-h32", user=user)
    assert caps["supported_mcp_transports"] == ["http", "sse"]
    assert caps["supports_session_load"] is False
    assert caps["dispatch_hold"]["held"] is True

    # Release hold and clean up
    await endpoints.acp_session_dispatch_hold(
        session_id="s-h32",
        payload=ACPDispatchHoldRequest(held=False),
        user=user,
    )
    hub.clear_session("s-h32")


def test_agent_child_route_resolution_and_cache_child_usage_aggregation() -> None:
    """09-23 P1 child routing refuses invalid/disabled routes before creation; unknown cost is None."""
    with pytest.raises(AgentChildRouteError) as err_disabled:
        resolve_agent_child_chat_route(
            requested_provider=None,
            requested_model=None,
            requested_preset_id="disabled-preset",
            presets={"disabled-preset": {"enabled": False, "provider": "openai", "model": "gpt-4o"}},
        )
    assert err_disabled.value.code == "preset_disabled"

    with pytest.raises(AgentChildRouteError) as err_bad_model:
        resolve_agent_child_chat_route(
            requested_provider="openai",
            requested_model="nonexistent",
            available_providers={"openai": ["gpt-4o", "gpt-4o-mini"]},
        )
    assert err_bad_model.value.code == "model_unavailable"

    snap = resolve_agent_child_chat_route(
        requested_provider=None,
        requested_model=None,
        requested_preset_id="fast-research",
        available_providers={"anthropic": ["claude-3-5-sonnet"]},
        presets={
            "fast-research": {
                "enabled": True,
                "provider": "anthropic",
                "model": "claude-3-5-sonnet",
                "parameters": {"temperature": 0.2, "max_tokens": 2048},
            }
        },
    )
    assert snap["provider"] == "anthropic"
    assert snap["model"] == "claude-3-5-sonnet"
    assert snap["parameters"] == {"temperature": 0.2, "max_tokens": 2048}
    assert snap["consent_scope"] == "child_isolated"
    assert snap["inherits_parent_grants"] is False

    # Unpriced model MUST return None (rendered as "Unknown"), never 0.0
    unpriced = aggregate_session_usage(
        parent_usage={"input_tokens": 1000, "output_tokens": 500, "cache_read_tokens": 400},
        child_usages=[{"input_tokens": 200, "output_tokens": 100}],
        model_pricing={"gpt-4o": (0.005, 0.015)},
        model_name="custom-local-model",
    )
    assert unpriced["child_tokens"] == 300
    assert unpriced["total_tokens"] == 1800
    assert unpriced["estimated_cost_usd"] is None

    priced = aggregate_session_usage(
        parent_usage={"input_tokens": 1000, "output_tokens": 500, "cache_read_tokens": 400},
        child_usages=[{"input_tokens": 200, "output_tokens": 100}],
        model_pricing={"gpt-4o": (0.005, 0.015)},
        model_name="gpt-4o",
    )
    assert priced["estimated_cost_usd"] is not None and priced["estimated_cost_usd"] > 0


@pytest.mark.asyncio
async def test_run_hooks_refusal_and_ssrf_guarded_webhook_delivery() -> None:
    hub = ACPInteractiveControlHub()

    async def refuse_delete(payload: dict) -> HookEvaluationResult:
        if payload.get("tool") == "fs/delete":
            return HookEvaluationResult(allowed=False, refusal_reason="destructive_blocked")
        return HookEvaluationResult(allowed=True)

    hub.register_hook("s-hook", phase="pre_tool", name="guard-delete", callback=refuse_delete)
    denied = await hub.evaluate_hooks("s-hook", phase="pre_tool", payload={"tool": "fs/delete"})
    assert denied.allowed is False and denied.refusal_reason == "destructive_blocked"
    allowed = await hub.evaluate_hooks("s-hook", phase="pre_tool", payload={"tool": "fs/read"})
    assert allowed.allowed is True

    # Private/loopback webhook MUST be blocked by ADR-026 SSRF policy without raising
    ssrf_report = await hub.dispatch_best_effort_webhook(
        "http://127.0.0.1:9999/hook",
        {"event": "completed"},
    )
    assert ssrf_report.delivered is False
    assert ssrf_report.blocked_by_ssrf is True
