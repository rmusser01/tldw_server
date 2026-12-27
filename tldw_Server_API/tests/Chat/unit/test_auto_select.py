from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select
from tldw_Server_API.app.core.LLM_Calls.routing.models import RoutingOverride
from tldw_Server_API.app.core.LLM_Calls.routing.service import route_model

pytestmark = pytest.mark.unit

_POLICY_KEYS = {
    "boundary_mode",
    "pinned_provider",
    "server_default_provider",
    "objective",
    "mode",
    "strategy",
    "failure_mode",
}


def _listing() -> dict[str, Any]:
    return {
        "default_provider": "openai",
        "providers": [
            {
                "name": "openai",
                "is_configured": True,
                "models": ["m-a", "m-b"],
                "models_info": [{"name": "m-a"}, {"name": "m-b"}],
            }
        ],
    }


def _call(**over: Any):
    async def no_choice(**_kwargs):
        return None, {"skipped": "test"}

    kwargs: dict[str, Any] = {
        "surface": "chat",
        "request_model": "auto",
        "explicit_provider": None,
        "routing_override": RoutingOverride(strategy="rules_router"),
        "provider_listing": _listing(),
        "server_default_provider": "openai",
        "priority_resolver": lambda *_a, **_k: None,
        "requested_capabilities": {},
        "latest_user_turn": "hi",
        "scope": None,
        "routing_context": {},
        "sticky_store": None,
        "select_choice": no_choice,
        "route_model_fn": route_model,
    }
    kwargs.update(over)
    return auto_select.select_auto_route(**kwargs)


@pytest.mark.asyncio
async def test_select_auto_route_returns_decision_and_debug():
    decision, debug = await _call()
    assert (decision.provider, decision.model) == ("openai", "m-a")
    assert debug["candidate_count"] == 2
    assert debug["llm_router"] == {"skipped": "test"}
    assert set(debug["policy"]) == _POLICY_KEYS


@pytest.mark.asyncio
async def test_select_auto_route_hands_the_choice_and_priority_to_route_model():
    seen: dict[str, Any] = {}

    async def choose(**_kwargs):
        return {"provider": "openai", "model": "m-b"}, {}

    def spy(**kwargs):
        seen.update(kwargs)
        return None

    await _call(
        select_choice=choose,
        priority_resolver=lambda *_a, **_k: ["m-b", "m-a"],
        route_model_fn=spy,
    )
    assert seen["llm_router_choice"] == {"provider": "openai", "model": "m-b"}
    assert seen["provider_order"] == {"openai": ["m-b", "m-a"]}


@pytest.mark.asyncio
async def test_select_auto_route_builds_the_router_request_from_its_inputs():
    seen: dict[str, Any] = {}

    async def capture(**kwargs):
        seen.update(kwargs)
        return None, {}

    caps = {"tools": False, "vision": False, "json_mode": False, "reasoning": False}
    await _call(
        select_choice=capture,
        surface="character_chat",
        scope="chat-1",
        requested_capabilities=caps,
        routing_context={"stream": True},
    )
    req = seen["router_request"]
    assert (req.model, req.surface, req.latest_user_turn, req.scope) == ("auto", "character_chat", "hi", "chat-1")
    assert req.requested_capabilities == caps
    assert req.routing_context == {"stream": True}


@pytest.mark.asyncio
async def test_select_auto_route_propagates_selector_errors():
    calls: list[int] = []

    async def refuse(**_kwargs):
        raise LLMPolicyRefusal("Input violates moderation policy")

    with pytest.raises(LLMPolicyRefusal) as exc_info:
        await _call(select_choice=refuse, route_model_fn=lambda **_k: calls.append(1))
    assert "moderation policy" in str(exc_info.value)
    assert calls == []


@pytest.mark.asyncio
async def test_select_auto_route_reads_no_provider_store(monkeypatch):
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides

    def boom(*_a, **_k):
        raise AssertionError("provider store read")

    monkeypatch.setattr(llm_provider_overrides, "get_llm_provider_overrides_snapshot", boom)
    decision, _ = await _call()
    assert decision is not None


_CAP_CASES = {
    "tools": (SimpleNamespace(tools=[{"x": 1}]), "tools", True),
    "image-dict-part": (SimpleNamespace(messages=[{"role": "user", "content": [{"type": "image_url"}]}]), "vision", True),
    "image-object-part": (
        SimpleNamespace(messages=[SimpleNamespace(role="user", content=[SimpleNamespace(type="image_url")])]),
        "vision",
        True,
    ),
    "image-dict-content": (SimpleNamespace(messages=[{"role": "user", "content": {"type": "image_url"}}]), "vision", True),
    "json-schema-dict": (SimpleNamespace(response_format={"type": "json_schema"}), "json_mode", True),
    "json-object-obj": (SimpleNamespace(response_format=SimpleNamespace(type="json_object")), "json_mode", True),
    "text-format": (SimpleNamespace(response_format={"type": "text"}), "json_mode", False),
    "reasoning": (SimpleNamespace(thinking_budget_tokens=512), "reasoning", True),
}


@pytest.mark.parametrize("case", list(_CAP_CASES))
def test_extract_routing_requested_capabilities(case):
    request, key, expected = _CAP_CASES[case]
    assert auto_select.extract_routing_requested_capabilities(request)[key] is expected


_TURN_CASES = {
    "stripped": ([{"role": "user", "content": "  hi  "}], "hi"),
    "text-with-image": (
        [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url"}]}],
        "look",
    ),
    "trailing-assistant": ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "q"),
    "empty-user-falls-back": (
        [{"role": "user", "content": "first"}, {"role": "user", "content": "  "}],
        "first",
    ),
    "namespace": ([SimpleNamespace(role="user", content="ns")], "ns"),
    "no-user": ([{"role": "assistant", "content": "a"}], ""),
}


@pytest.mark.parametrize("case", list(_TURN_CASES))
def test_extract_latest_user_turn_text(case):
    messages, expected = _TURN_CASES[case]
    assert auto_select.extract_latest_user_turn_text(messages) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "character_chat"])
async def test_sticky_reuse_requires_current_default_provider_and_eligible_model(surface):
    from tldw_Server_API.app.core.LLM_Calls.routing import InMemoryRoutingDecisionStore

    calls = []
    store = InMemoryRoutingDecisionStore()

    async def choose(*, candidates, **kwargs):
        choice = candidates[-1]
        calls.append((choice.provider, choice.model))
        return {"provider": choice.provider, "model": choice.model}, {}

    async def select(provider, names):
        listing = _listing()
        listing["providers"].append({"name": "other", "models_info": [{"name": name} for name in names]})
        return await _call(
            surface=surface,
            routing_override=RoutingOverride(mode="sticky_session"),
            sticky_store=store,
            scope="conv",
            select_choice=choose,
            server_default_provider=provider,
            provider_listing=listing,
        )

    first, _ = await select("openai", [])
    changed, _ = await select("other", ["m-a", "m-b"])
    reused, debug = await select("other", ["m-b", "m-c"])
    removed, _ = await select("other", ["m-a", "m-c"])
    assert (first.provider, first.model) == ("openai", "m-b")
    assert (changed.provider, changed.model) == ("other", "m-b")
    assert (reused.model, reused.decision_source) == ("m-b", "sticky_reuse")
    assert debug["llm_router"] == {"skipped": "sticky_reuse"}
    assert (removed.provider, removed.model) == ("other", "m-c")
    assert calls == [("openai", "m-b"), ("other", "m-b"), ("other", "m-c")]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["error", "fallback_then_error"])
async def test_removed_sticky_choice_respects_router_failure_policy(failure_mode):
    from tldw_Server_API.app.core.LLM_Calls.routing import InMemoryRoutingDecisionStore

    store = InMemoryRoutingDecisionStore()

    async def stale_choice(**kwargs):
        return {"provider": "openai", "model": "m-b"}, {}

    options = {
        "routing_override": RoutingOverride(mode="sticky_session", failure_mode=failure_mode),
        "sticky_store": store,
        "scope": "thread",
        "select_choice": stale_choice,
    }
    first, _ = await _call(**options)
    assert first.model == "m-b"
    listing = _listing()
    listing["providers"][0]["models_info"] = [{"name": "m-a"}, {"name": "m-c"}]
    decision, _ = await _call(provider_listing=listing, **options)
    if failure_mode == "error":
        assert decision is None
    else:
        assert (decision.model, decision.decision_source) == ("m-a", "rules_router")
