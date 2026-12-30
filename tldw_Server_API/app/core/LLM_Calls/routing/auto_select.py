"""One auto-router selector for every surface that routes ``model="auto"``.

Serves chat, character chat and prompt improvement. It reads no provider store
(the caller hands in the listing) and catches nothing, so a policy refusal or a
selector error reaches the caller unchanged.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from tldw_Server_API.app.core.LLM_Calls import routing as _routing
from tldw_Server_API.app.core.LLM_Calls.routing.candidate_pool import build_candidate_pool
from tldw_Server_API.app.core.LLM_Calls.routing.decision_store import InMemoryRoutingDecisionStore
from tldw_Server_API.app.core.LLM_Calls.routing.models import (
    RouterRequest,
    RoutingDecision,
    RoutingOverride,
)
from tldw_Server_API.app.core.LLM_Calls.routing.policy import resolve_routing_policy
from tldw_Server_API.app.core.LLM_Calls.routing.runtime import flatten_provider_listing_for_routing
from tldw_Server_API.app.core.LLM_Calls.routing.service import lookup_sticky_route

RouterChoiceSelector = Callable[..., Awaitable[tuple[dict[str, str] | None, dict[str, Any]]]]


def _request_uses_vision_input(messages: list[Any]) -> bool:
    """Return whether messages contain an image-content part."""
    for message in messages or []:
        content = getattr(message, "content", None) if not isinstance(message, dict) else message.get("content")
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict):
                if str(part.get("type") or "").strip().lower() == "image_url":
                    return True
                continue
            if str(getattr(part, "type", "") or "").strip().lower() == "image_url":
                return True
    return False


def extract_routing_requested_capabilities(request_data: Any) -> dict[str, Any]:
    """Derive hard capability filters from a chat-compatible request."""
    response_format = getattr(request_data, "response_format", None)
    if isinstance(response_format, dict):
        response_type = str(response_format.get("type") or "").strip().lower()
    else:
        response_type = str(getattr(response_format, "type", "") or "").strip().lower()

    return {
        "tools": bool(getattr(request_data, "tools", None)),
        "vision": _request_uses_vision_input(getattr(request_data, "messages", [])),
        "json_mode": response_type in {"json_object", "json_schema"},
        "reasoning": bool(getattr(request_data, "thinking_budget_tokens", None)),
    }


def _extract_text_from_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    text_parts: list[str] = []
    for part in content:
        if isinstance(part, dict):
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"].strip())
            continue
        if getattr(part, "type", None) == "text" and isinstance(getattr(part, "text", None), str):
            text_parts.append(part.text.strip())
    return "\n".join(part for part in text_parts if part).strip()


def extract_latest_user_turn_text(messages: list[Any]) -> str:
    """Return the most recent textual user turn from request messages."""
    for message in reversed(messages or []):
        role = getattr(message, "role", None) if not isinstance(message, dict) else message.get("role")
        if role != "user":
            continue
        content = getattr(message, "content", None) if not isinstance(message, dict) else message.get("content")
        text = _extract_text_from_message_content(content)
        if text:
            return text
    return ""


async def select_auto_route(
    *,
    surface: str,
    request_model: str,
    explicit_provider: str | None,
    routing_override: RoutingOverride | None,
    provider_listing: Mapping[str, Any],
    server_default_provider: str,
    priority_resolver: Callable[..., list[str] | None],
    requested_capabilities: dict[str, Any],
    latest_user_turn: str,
    scope: str | None,
    routing_context: dict[str, Any],
    sticky_store: InMemoryRoutingDecisionStore | None,
    select_choice: RouterChoiceSelector,
    route_model_fn: Callable[..., RoutingDecision | None],
) -> tuple[RoutingDecision | None, dict[str, Any]]:
    """Pick a provider/model for an auto request; return the decision and route debug."""
    policy = resolve_routing_policy(
        request_model=request_model,
        explicit_provider=explicit_provider,
        routing_override=routing_override,
        server_default_provider=server_default_provider,
    )
    candidates = build_candidate_pool(
        boundary_mode=policy.boundary_mode,
        pinned_provider=policy.pinned_provider,
        server_default_provider=policy.server_default_provider,
        requested_capabilities=requested_capabilities,
        catalog=flatten_provider_listing_for_routing(provider_listing),
    )
    router_request = RouterRequest(
        model="auto",
        surface=surface,
        latest_user_turn=latest_user_turn,
        scope=scope,
        requested_capabilities=requested_capabilities,
        routing_context=routing_context,
    )
    # Check before resolving router credentials or incurring a separate, billed LLM call.
    _, decision = lookup_sticky_route(
        request=router_request, policy=policy, candidates=candidates, sticky_store=sticky_store
    )
    if decision is not None:
        llm_router_debug: dict[str, Any] = {"skipped": "sticky_reuse"}
    else:
        llm_router_choice, llm_router_debug = await select_choice(
            router_request=router_request,
            policy=policy,
            candidates=candidates,
            provider_listing=provider_listing,
        )
        decision = route_model_fn(
            request=router_request,
            policy=policy,
            candidates=candidates,
            sticky_store=sticky_store,
            llm_router_choice=llm_router_choice,
            provider_order=_routing.build_provider_order_for_routing(
                provider_listing,
                objective=policy.objective,
                priority_resolver=priority_resolver,
            ),
        )
    return decision, {
        "policy": {
            "boundary_mode": policy.boundary_mode,
            "pinned_provider": policy.pinned_provider,
            "server_default_provider": policy.server_default_provider,
            "objective": policy.objective,
            "mode": policy.mode,
            "strategy": policy.strategy,
            "failure_mode": policy.failure_mode,
        },
        "candidate_count": len(candidates),
        "llm_router": llm_router_debug,
    }
