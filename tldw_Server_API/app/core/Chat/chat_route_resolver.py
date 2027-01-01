"""Canonical provider/model route resolution shared by chat-like operations."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.Chat.chat_service import (
    perform_chat_api_call_async,
    resolve_provider_and_model,
    resolve_provider_api_key,
)
from tldw_Server_API.app.core.LLM_Calls.routing import (
    InMemoryRoutingDecisionStore,
    RouterRequest,
    RoutingDecision,
    RoutingUsageContext,
    log_model_router_usage,
    route_model,
    select_llm_router_choice,
)
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select as _auto_select
from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import (
    extract_latest_user_turn_text as _extract_latest_user_turn_text,
)
from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import (
    extract_routing_requested_capabilities,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_helpers import load_server_config_snapshot
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import resolve_byok_credentials
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    apply_llm_provider_overrides_to_listing,
    get_override_model_priority,
)
from tldw_Server_API.app.core.Usage.llm_call_context import billed_credential_source, llm_call_context

_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
)


@dataclass(frozen=True)
class ResolvedChatRoute:
    """The provider/model pair selected for a chat-compatible request."""

    provider: str
    model: str
    was_auto: bool
    routing_decision: RoutingDecision | None
    debug: dict[str, Any]
    metrics_provider: str
    metrics_model: str


class ChatRouteResolutionError(RuntimeError):
    """A routing failure that callers can map to their public error contract."""

    def __init__(self, code: str, message: str, *, debug: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.debug = debug or {}


async def _select_auto_llm_router_choice(
    *,
    router_request: RouterRequest,
    policy: Any,
    candidates: list[dict[str, Any]],
    provider_listing: dict[str, Any],
    request: Any,
    current_user: Any | None,
    request_id: str | None,
    surface: str,
    endpoint: str,
    resolve_provider_api_key_fn: Callable[..., tuple[str | None, dict[str, Any]]],
    resolve_byok_credentials_fn: Callable[..., Any],
    perform_chat_api_call_async_fn: Callable[..., Any],
    log_model_router_usage_fn: Callable[..., Any],
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    def fallback_resolver(name: str) -> str | None:
        key_value, _ = resolve_provider_api_key_fn(name, prefer_module_keys_in_tests=True)
        return key_value

    user_id_int = getattr(current_user, "id_int", None)
    if user_id_int is None:
        try:
            user_id_int = int(getattr(current_user, "id", None))
        except _NONCRITICAL_EXCEPTIONS:
            user_id_int = None

    try:
        request_state = getattr(request, "state", None)
        user_id = getattr(request_state, "user_id", None)
        api_key_id = getattr(request_state, "api_key_id", None)
    except _NONCRITICAL_EXCEPTIONS:
        user_id = None
        api_key_id = None

    router_credential_source: str | None = None  # whose key the router call used, for its usage row

    async def execute_router_call(router_model: Any, router_messages: list[dict[str, str]]) -> Any:
        nonlocal router_credential_source
        # Capture one server config snapshot off the event loop so credential
        # resolution and billed_credential_source read the same generation.
        server_config_snapshot = await asyncio.to_thread(load_server_config_snapshot)
        fallback_override: str | None = None
        try:
            resolved_fallback = await asyncio.to_thread(fallback_resolver, router_model.provider)
            if isinstance(resolved_fallback, str) and resolved_fallback.strip():
                fallback_override = resolved_fallback
        except _NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Auto chat router fallback key resolution skipped provider={} error_type={}",
                router_model.provider,
                type(exc).__name__,
            )
        byok_resolution = await resolve_byok_credentials_fn(
            router_model.provider,
            user_id=user_id_int,
            request=request,
            fallback_override=fallback_override,
            server_config_snapshot=server_config_snapshot,
        )
        # The adapter takes a raw key here, so its base URL is the app_config's or else the environment's
        # (in the snapshot): both decide whether a user key is the user's own spend (ADR-083).
        router_credential_source = billed_credential_source(
            router_model.provider,
            getattr(byok_resolution, "source", None),
            getattr(byok_resolution, "app_config", None),
            server_config_snapshot,
        )
        try:
            with llm_call_context(records_itself=True, credential_source=router_credential_source):
                return await perform_chat_api_call_async_fn(
                    api_endpoint=router_model.provider,
                    messages_payload=router_messages,
                    api_key=byok_resolution.api_key,
                    model=router_model.model,
                    max_tokens=64,
                    streaming=False,
                    user_identifier=str(getattr(current_user, "id", "auto-router")),
                    app_config=byok_resolution.app_config,
                )
        finally:
            await byok_resolution.touch_last_used()

    async def log_router_usage(router_model: Any, usage: dict[str, int], latency_ms: int) -> None:
        try:
            await log_model_router_usage_fn(
                context=RoutingUsageContext(
                    surface=surface,
                    endpoint=endpoint,
                    user_id=user_id,
                    key_id=api_key_id,
                    request_id=request_id,
                    conversation_id=router_request.scope,
                ),
                provider=router_model.provider,
                model=router_model.model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                latency_ms=latency_ms,
                estimated=usage["total_tokens"] == 0,
                credential_source=router_credential_source,
            )
        except _NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Auto chat router usage logging skipped: {}", exc)

    try:
        return await select_llm_router_choice(
            router_request=router_request,
            policy=policy,
            candidates=candidates,
            provider_listing=provider_listing,
            execute_router_call=execute_router_call,
            log_router_usage=log_router_usage,
        )
    except _NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Auto chat LLM router call failed: {}", exc)
        return None, {"error": type(exc).__name__}


async def resolve_chat_route(
    request_data: Any,
    *,
    request: Any,
    sticky_store: InMemoryRoutingDecisionStore,
    current_user: Any | None,
    request_id: str | None,
    configured_providers_getter: Callable[[], dict[str, Any]],
    surface: str = "chat",
    endpoint: str = "POST:/api/v1/chat/completions",
    scope: str | None = None,
    latest_user_turn: str | None = None,
    requested_capabilities: dict[str, Any] | None = None,
    default_provider: str | None = None,
    metrics_default_provider: str | None = None,
    route_model_fn: Callable[..., RoutingDecision | None] = route_model,
    resolve_provider_and_model_fn: Callable[..., tuple[str, str, str, str, dict[str, Any]]] = resolve_provider_and_model,
    resolve_provider_api_key_fn: Callable[..., tuple[str | None, dict[str, Any]]] = resolve_provider_api_key,
    resolve_byok_credentials_fn: Callable[..., Any] = resolve_byok_credentials,
    perform_chat_api_call_async_fn: Callable[..., Any] = partial(
        perform_chat_api_call_async, llm_surface="chat.prompt_improvement"
    ),
    log_model_router_usage_fn: Callable[..., Any] = log_model_router_usage,
    priority_resolver: Callable[..., list[str] | None] = get_override_model_priority,
    apply_provider_overrides_fn: Callable[[dict[str, Any]], dict[str, Any]] = apply_llm_provider_overrides_to_listing,
) -> ResolvedChatRoute:
    """Resolve concrete and automatic chat routes through the canonical policy path."""
    was_auto = str(getattr(request_data, "model", "") or "").strip().lower() == "auto"
    route_scope = scope if scope is not None else getattr(request_data, "conversation_id", None)
    capabilities = requested_capabilities or extract_routing_requested_capabilities(request_data)
    route_debug: dict[str, Any] = {"requested_capabilities": capabilities}
    decision: RoutingDecision | None = None

    if was_auto:
        provider_listing = apply_provider_overrides_fn(configured_providers_getter())
        resolved_default_provider = str(
            provider_listing.get("default_provider") or default_provider or ""
        ).strip().lower()
        decision, debug = await _auto_select.select_auto_route(
            surface=surface,
            request_model="auto",
            explicit_provider=getattr(request_data, "api_provider", None),
            routing_override=getattr(request_data, "routing", None),
            provider_listing=provider_listing,
            server_default_provider=resolved_default_provider,
            priority_resolver=priority_resolver,
            requested_capabilities=capabilities,
            latest_user_turn=(
                latest_user_turn
                if latest_user_turn is not None
                else _extract_latest_user_turn_text(getattr(request_data, "messages", []))
            ),
            scope=route_scope,
            routing_context={
                "stream": bool(getattr(request_data, "stream", False)),
                "response_format": bool(getattr(request_data, "response_format", None)),
            },
            sticky_store=sticky_store,
            select_choice=partial(
                _select_auto_llm_router_choice,
                request=request,
                current_user=current_user,
                request_id=request_id,
                surface=surface,
                endpoint=endpoint,
                resolve_provider_api_key_fn=resolve_provider_api_key_fn,
                resolve_byok_credentials_fn=resolve_byok_credentials_fn,
                perform_chat_api_call_async_fn=perform_chat_api_call_async_fn,
                log_model_router_usage_fn=log_model_router_usage_fn,
            ),
            route_model_fn=route_model_fn,
        )
        route_debug.update(debug)
        if decision is None:
            if debug["candidate_count"]:
                raise ChatRouteResolutionError(
                    "auto_routing_failed",
                    "Auto-routing failed and the current routing policy did not allow deterministic fallback.",
                    debug=route_debug,
                )
            raise ChatRouteResolutionError(
                "auto_routing_no_candidates",
                "No eligible models matched the current auto-routing constraints.",
                debug=route_debug,
            )

    resolved_default_provider = str(default_provider or "").strip()
    metrics_provider, metrics_model, provider, model, provider_debug = resolve_provider_and_model_fn(
        request_data=request_data,
        metrics_default_provider=metrics_default_provider or resolved_default_provider or "local-llm",
        normalize_default_provider=resolved_default_provider or "local-llm",
        routing_decision=decision,
    )
    route_debug["provider_resolution"] = provider_debug
    return ResolvedChatRoute(
        provider=provider,
        model=model,
        was_auto=was_auto,
        routing_decision=decision,
        debug=route_debug,
        metrics_provider=metrics_provider,
        metrics_model=metrics_model,
    )
