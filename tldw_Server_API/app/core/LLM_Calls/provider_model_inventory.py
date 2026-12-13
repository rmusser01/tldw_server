"""Bounded, provider-authoritative cloud model discovery.

Qwen uses its documented native model-list API on the generation origin.
Hugging Face discovery is limited to the global chat router, not Hub listings or
model-specific inference routes. Bedrock control-plane discovery is not yet
implemented; Z.AI and MiniMax lack a verified listing contract in this module, so
those providers defer to the provider (see has_model_listing).
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from importlib import import_module
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlsplit

from loguru import logger

from tldw_Server_API.app.core.http_client import RetryPolicy
from tldw_Server_API.app.core.http_client import fetch as _http_fetch
from tldw_Server_API.app.core.LLM_Calls.anthropic_model_ids import canonical_anthropic_model_id
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import ModelDiscoveryResult
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope

if TYPE_CHECKING:
    from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy

CLOUD_MODEL_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "bedrock",
        "cohere",
        "deepseek",
        "google",
        "groq",
        "huggingface",
        "mistral",
        "openrouter",
        "qwen",
        "moonshot",
        "zai",
        "novita",
        "poe",
        "together",
        "minimax",
    }
)
_SUPPORTED = frozenset(
    {
        "openai",
        "anthropic",
        "cohere",
        "deepseek",
        "google",
        "groq",
        "huggingface",
        "mistral",
        "moonshot",
        "openrouter",
        "qwen",
        "novita",
        "poe",
        "together",
    }
)


def has_model_listing(provider: str | None) -> bool:
    """Whether a cloud provider has a supported model listing.

    A cloud provider without one (today Bedrock, Z.AI and MiniMax) skips the inventory check: its requests go to
    the provider unchanged, whose own 404 rejects a bad model. A provider with a listing fails closed.
    """
    return (provider or "").strip().lower() in _SUPPORTED


_ENDPOINT_ADAPTERS = {
    "openai": ("openai_adapter", "OpenAIAdapter"),
    "anthropic": ("anthropic_adapter", "AnthropicAdapter"),
    "deepseek": ("deepseek_adapter", "DeepSeekAdapter"),
    "google": ("google_adapter", "GoogleAdapter"),
    "groq": ("groq_adapter", "GroqAdapter"),
    "mistral": ("mistral_adapter", "MistralAdapter"),
    "openrouter": ("openrouter_adapter", "OpenRouterAdapter"),
    "qwen": ("qwen_adapter", "QwenAdapter"),
    "huggingface": ("huggingface_adapter", "HuggingFaceAdapter"),
    "novita": ("custom_openai_adapter", "NovitaAdapter"),
    "poe": ("custom_openai_adapter", "PoeAdapter"),
    "together": ("custom_openai_adapter", "TogetherAdapter"),
}
_TIMEOUT_SECONDS = 5.0
_TTL_SECONDS = 300.0
_MAX_PAGES = 10
_MAX_MODELS = 1000
_MAX_CACHE_ENTRIES = 128
_CACHE_FINGERPRINT_KEY = secrets.token_bytes(32)
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
# Short negative cache: a failing /models is not re-fetched on every call. Never auth_failed or not_found.
_FAILURE_TTL_SECONDS = 20.0
_BRIEFLY_CACHED_FAILURES = frozenset({"unreachable", "server_error"})
# The scope is part of the key: a cached result is the outcome of one egress decision.
_CacheKey = tuple[str, str, str, ConfiguredEndpointScope | None]
# Each entry holds the inventory and the single-model lookups checked against it (model -> result).
_CACHE: OrderedDict[_CacheKey, tuple[float, ModelDiscoveryResult, dict[str, ModelDiscoveryResult]]] = OrderedDict()
_FAILED: OrderedDict[_CacheKey, tuple[float, ModelDiscoveryResult]] = OrderedDict()
_IN_FLIGHT: dict[_CacheKey, Future[ModelDiscoveryResult]] = {}
_CACHE_LOCK = threading.Lock()


def _safe_base_url(value: Any) -> str | None:
    """Reject unsafe URL syntax before credential-bearing HTTP dispatch."""
    if (
        not isinstance(value, str)
        or not value
        or any(char.isspace() or ord(char) < 32 for char in value)
        or "\\" in value
    ):
        return None
    try:
        parsed = urlsplit(value)
        if (
            # Same schemes the generation adapters accept; egress policy decides per host (review I2).
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or "?" in value
            or "#" in value
            or parsed.port == 0
        ):
            return None
    except ValueError:
        return None
    return value.rstrip("/")


def resolve_provider_models_base_url(
    provider: str,
    app_config: dict[str, Any] | None = None,
    *,
    credentials_resolved: bool = False,
    base_url: str | None = None,
) -> str | None:
    """Resolve the actual chat adapter base without widening egress policy.

    Imports are lazy because adapter_utils imports chat_service, which can itself
    consume this inventory. Runtime credentials suppress adapter environment
    fallback exactly as they do during generation. Invalid bases never fall back.
    """
    provider = (provider or "").strip().lower()
    if provider not in CLOUD_MODEL_PROVIDERS:
        return None
    if base_url is not None:
        return _safe_base_url(base_url)
    try:
        from tldw_Server_API.app.core.LLM_Calls.adapter_utils import ensure_app_config

        config = ensure_app_config(app_config)
        if not isinstance(config, dict):
            return None
        request = {"app_config": config, "credentials_resolved": credentials_resolved}
        if provider in {"cohere", "moonshot", "zai"}:
            # These functional adapters use the same config field directly.
            defaults = {
                "cohere": "https://api.cohere.ai",
                "moonshot": "https://api.moonshot.cn/v1",
                "zai": "https://api.z.ai/api/paas/v4",
            }
            base = (config.get(f"{provider}_api") or {}).get("api_base_url", defaults[provider])
            return _safe_base_url(base)
        endpoint_adapter = _ENDPOINT_ADAPTERS.get(provider)
        if endpoint_adapter is None:
            return None
        # Endpoint-only resolution must not depend on generation enablement or
        # startup credentials. These adapters have no SDK-initializing constructor.
        module_name, class_name = endpoint_adapter
        adapter_type = getattr(import_module(f"tldw_Server_API.app.core.LLM_Calls.providers.{module_name}"), class_name)
        adapter = adapter_type()
        if provider in {"openai", "anthropic", "groq", "mistral", "openrouter"}:
            base = adapter._resolve_base_url(request)
        elif provider in {"deepseek", "qwen"}:
            base = adapter._base_url(config, request)
        elif provider == "google":
            base = adapter._base_url(request)
        elif provider == "huggingface":
            resolved = adapter._resolve_url_and_headers(request)
            url = resolved["url"]
            if not url.endswith("/chat/completions"):
                return None
            base = url.removesuffix("/chat/completions")
            if not _is_huggingface_router_base(base):
                return None
        elif provider in {"novita", "poe", "together"}:
            base = adapter._resolve_base(request)
        else:
            return None
        return _safe_base_url(base)
    except Exception:  # noqa: BLE001 - configuration failure must not reveal credentials
        return None


# Generation's rule for an endpoint it did not get from server config (custom_openai_adapter, local_adapters).
_CALLER_ENDPOINT_PROVENANCE = frozenset({"byok", "request_override"})


def inventory_endpoint_scope(
    provider: str, base_url: str | None, *, endpoint_provenance: str | None = None,
) -> ConfiguredEndpointScope | None:
    """Make generation's egress decision for the discovery base (re-review I2).

    A server-owned endpoint gets its exact origin, as server-owned local and custom endpoints do
    (``resolve_trusted_provider_endpoint``), so an operator's localhost or private gateway is discoverable.
    Only the base the server's own config and environment resolve to qualifies: caller app config is never
    trusted. A BYOK or per-request base keeps the default policy its base_url was admitted under
    (``validate_base_url_override``), never a wider scope.
    """
    if base_url is None or endpoint_provenance in _CALLER_ENDPOINT_PROVENANCE:
        return None
    safe_base = _safe_base_url(base_url)
    if safe_base is None or safe_base != resolve_provider_models_base_url(provider):
        return None
    try:
        return ConfiguredEndpointScope.from_url(base_url)
    except ValueError:
        return None


def _is_huggingface_router_base(base: str) -> bool:
    """Accept the shared chat router, never Hub or per-model inference routes."""
    parsed = urlsplit(base)
    return (
        parsed.hostname == "router.huggingface.co"
        and parsed.port in {None, 443}
        and parsed.path in {"/v1", "/v1/models"}
    )


def _models_url(provider: str, base: str) -> str | None:
    """Map a validated adapter base to its documented model-list endpoint.

    Return None when the base cannot identify a supported inventory contract.
    """
    if provider == "huggingface" and not _is_huggingface_router_base(base):
        return None
    if provider == "openrouter":
        return base + ("/user" if base.endswith("/models") else "/models/user")
    if base.endswith("/models"):
        return base
    if provider == "qwen":
        if base.endswith("/compatible-mode/v1"):
            return base.removesuffix("/compatible-mode/v1") + "/api/v1/models"
        if base.endswith("/api/v1"):
            return base + "/models"
        return None
    if provider in {"novita", "poe", "together"}:
        if base.endswith("/chat/completions"):
            return base.removesuffix("/chat/completions") + "/models"
        return base + ("/models" if base.endswith("/v1") else "/v1/models")
    if provider in {"anthropic", "cohere"} and not base.endswith("/v1"):
        return base + "/v1/models"
    return base + "/models"


def _identifier(value: Any) -> str:
    """Validate an exact provider ID without case, whitespace, or alias rewriting."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 512
        or any(char.isspace() or ord(char) < 32 for char in value)
    ):
        raise ValueError("Invalid model identifier")
    return value


def _parse_page(provider: str, payload: Any, *, page_number: int = 1) -> tuple[list[str], str | None, int]:
    """Extract exact IDs and one documented cursor; never invent aliases."""
    cursor = None
    if provider == "qwen":
        output = payload.get("output") if isinstance(payload, dict) else None
        if not isinstance(output, dict) or payload.get("success") is not True:
            raise ValueError("Unsupported inventory shape")
        total, page, size = output.get("total"), output.get("page_no"), output.get("page_size")
        if (
            type(total) is not int
            or not 0 <= total <= _MAX_MODELS
            or type(page) is not int
            or page != page_number
            or type(size) is not int
            or not 1 <= size <= _MAX_MODELS
        ):
            raise ValueError("Invalid pagination")
        rows = output.get("models")
        remaining = total - (page - 1) * size
        if not isinstance(rows, list) or remaining < 0 or len(rows) != min(size, remaining):
            raise ValueError("Incomplete model page")
        if remaining > size:
            cursor = str(page + 1)
    elif provider == "together":
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get("models" if provider in {"google", "cohere"} else "data")
    else:
        raise ValueError("Unsupported inventory shape")
    if not isinstance(rows, list) or len(rows) > _MAX_MODELS:
        raise ValueError("Unsupported inventory collection")
    models = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Unsupported inventory entry")
        if provider == "qwen":
            metadata = row.get("inference_metadata")
            if metadata is not None:
                if not isinstance(metadata, dict):
                    raise ValueError("Invalid model capabilities")
                modalities = metadata.get("response_modality")
                if not isinstance(modalities, list):
                    raise ValueError("Invalid output modalities")
                if "Text" not in modalities:
                    continue
            elif "capabilities" in row:
                capabilities = row["capabilities"]
                if not isinstance(capabilities, list):
                    raise ValueError("Invalid model capabilities")
                if not {"TG", "Reasoning"}.intersection(capabilities):
                    continue
            model = _identifier(row.get("model"))
        elif provider == "google":
            methods = row.get("supportedGenerationMethods")
            if not isinstance(methods, list) or "generateContent" not in methods:
                continue
            name = _identifier(row.get("name"))
            if not name.startswith("models/"):
                raise ValueError("Invalid model resource")
            model = _identifier(name.removeprefix("models/"))
        elif provider == "cohere":
            endpoints = row.get("endpoints")
            if row.get("is_deprecated") is True or not isinstance(endpoints, list) or "chat" not in endpoints:
                continue
            if not isinstance(row.get("is_deprecated", False), bool):
                raise ValueError("Invalid model lifecycle")
            model = _identifier(row.get("name"))
        else:
            if provider == "together" and "type" in row and row["type"] != "chat":
                continue
            if provider == "mistral" and "capabilities" in row:
                capabilities = row["capabilities"]
                if not isinstance(capabilities, dict):
                    raise ValueError("Invalid model capabilities")
                if "completion_chat" in capabilities:
                    if not isinstance(capabilities["completion_chat"], bool):
                        raise ValueError("Invalid chat capability")
                    if not capabilities["completion_chat"]:
                        continue
            if provider in {"openrouter", "huggingface"} and "architecture" in row:
                architecture = row["architecture"]
                if not isinstance(architecture, dict):
                    raise ValueError("Invalid model architecture")
                if "output_modalities" in architecture:
                    modalities = architecture["output_modalities"]
                    if not isinstance(modalities, list):
                        raise ValueError("Invalid output modalities")
                    if "text" not in modalities:
                        continue
            model = _identifier(row.get("id"))
        models.append(model)

    if provider == "anthropic":
        has_more = payload.get("has_more")
        if not isinstance(has_more, bool):
            raise ValueError("Invalid pagination")
        if has_more:
            cursor = _identifier(payload.get("last_id"))
            if not rows or cursor != rows[-1].get("id"):
                raise ValueError("Invalid pagination cursor")
    elif provider in {"google", "cohere"}:
        cursor = payload.get("nextPageToken" if provider == "google" else "next_page_token")
        if cursor is not None and (not isinstance(cursor, str) or len(cursor) > 2048):
            raise ValueError("Invalid pagination cursor")
        cursor = cursor or None
    elif isinstance(payload, dict) and payload.get("has_more"):
        raise ValueError("Unsupported pagination")
    return models, cursor, len(rows)


def _cache_key(
    provider: str, endpoint: str, api_key: str, scope: ConfiguredEndpointScope | None = None,
) -> _CacheKey:
    fingerprint = hmac.digest(_CACHE_FINGERPRINT_KEY, api_key.encode("utf-8"), "sha256").hex()
    return provider, endpoint, fingerprint, scope


def _log_discovery_failure(provider: str, endpoint: str, status: str, *, lookup: bool = False) -> None:
    """One sanitized line: provider, status and endpoint host; never the key, path, query or body."""
    try:
        host = urlsplit(endpoint).hostname or "unknown"
    except ValueError:
        host = "unknown"
    kind = "model lookup" if lookup else "model discovery"
    logger.warning("Provider {} failed: provider={} status={} host={}", kind, provider, status, host)


def resolve_provider_model_selection(
    provider: str,
    api_key: str | None,
    model: str,
    *,
    base_url: str,
    inventory: ModelDiscoveryResult,
    call_policy: ProviderCallPolicy | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    fetch_fn: Callable[..., Any] | None = None,
) -> ModelDiscoveryResult:
    """Confirm a request ID against its already scoped, current inventory.

    Ready results preserve the original request string, including provider-
    confirmed Anthropic aliases and documented router selectors. Anthropic
    aliases must resolve to an exact inventory ID. HF provider selectors must
    name a live provider of that exact model. No aliases are inferred from model
    names, and OpenRouter catalog variants are never replaced by the paid base.
    Supplemental lookups use one attempt, no redirects, bounded responses and
    a five-second budget capped by the caller's remaining policy deadline.
    """

    from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy

    if inventory.status != "ready":
        return ModelDiscoveryResult(inventory.status)
    base = _safe_base_url(base_url)
    if base is None:
        return ModelDiscoveryResult("unsupported")
    if not isinstance(api_key, str) or not api_key.strip() or any(ord(char) < 32 for char in api_key):
        return ModelDiscoveryResult("auth_failed")
    budget = _TIMEOUT_SECONDS
    scope = configured_endpoint
    if call_policy is not None:
        if not isinstance(call_policy, ProviderCallPolicy):
            return ModelDiscoveryResult("unsupported")
        if call_policy.required_endpoint_scope is not None:
            scope = call_policy.required_endpoint_scope
        if call_policy.maximum_timeout_seconds is not None:
            budget = min(budget, call_policy.maximum_timeout_seconds)
    endpoint = _models_url(provider, base)
    if endpoint is None or (scope is not None and not scope.matches(endpoint)):
        return ModelDiscoveryResult("unsupported")
    try:
        _identifier(model)
    except ValueError:
        return ModelDiscoveryResult("not_found")
    if model in inventory.models:
        return ModelDiscoveryResult("ready", (model,))
    selected_provider = None
    lookup_model = model
    if provider == "anthropic":
        # A saved dotted name (claude-sonnet-4.5) is checked as its dashed API ID; request builders send that ID.
        lookup_model = canonical_anthropic_model_id(model)
        if lookup_model in inventory.models:
            return ModelDiscoveryResult("ready", (model,))
    if provider == "openrouter":
        parts = model.split(":")
        routing = {"nitro", "floor", "exacto", "online"}
        catalog = {"free", "batch", "thinking", "extended"}
        if any(not part for part in parts) or any(part not in routing | catalog for part in parts[1:]):
            return ModelDiscoveryResult("not_found")
        variants = [part for part in parts[1:] if part in catalog]
        if len(variants) > 1:
            return ModelDiscoveryResult("not_found")
        catalog_id = parts[0] + (":" + variants[0] if variants else "")
        return ModelDiscoveryResult("ready", (model,)) if catalog_id in inventory.models else ModelDiscoveryResult("not_found")
    if provider == "huggingface":
        if model.count(":") != 1:
            return ModelDiscoveryResult("not_found")
        lookup_model, selected_provider = model.split(":")
        if lookup_model not in inventory.models or not selected_provider:
            return ModelDiscoveryResult("not_found")
        if selected_provider in {"cheapest", "fastest", "preferred"}:
            return ModelDiscoveryResult("ready", (model,))
    elif provider != "anthropic":
        return ModelDiscoveryResult("not_found")
    # A lookup lives exactly as long as the inventory entry it was checked against (review I4).
    cache_key = _cache_key(provider, endpoint, api_key.strip(), scope)
    with _CACHE_LOCK:
        entry = _CACHE.get(cache_key)
        known = entry[2].get(model) if entry is not None and entry[1] is inventory else None
    if known is not None:
        return known
    result = _lookup_model(
        provider, api_key, model, lookup_model, selected_provider,
        endpoint=endpoint, inventory=inventory, budget=budget, scope=scope, fetch_fn=fetch_fn,
    )
    if result.status in {"ready", "not_found"}:
        with _CACHE_LOCK:
            entry = _CACHE.get(cache_key)
            if entry is not None and entry[1] is inventory:
                entry[2][model] = result
    else:
        _log_discovery_failure(provider, endpoint, result.status, lookup=True)
    return result


def _lookup_model(
    provider: str,
    api_key: str,
    model: str,
    lookup_model: str,
    selected_provider: str | None,
    *,
    endpoint: str,
    inventory: ModelDiscoveryResult,
    budget: float,
    scope: Any,
    fetch_fn: Callable[..., Any] | None,
) -> ModelDiscoveryResult:
    """One authenticated single-model lookup (Anthropic alias or HF provider selector)."""
    from urllib.parse import quote

    deadline = time.monotonic() + budget
    headers = {"Accept": "application/json"}
    if provider == "anthropic":
        headers.update({"x-api-key": api_key.strip(), "anthropic-version": "2023-06-01"})
    else:
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    try:
        response = (fetch_fn or _http_fetch)(
            method="GET",
            url=endpoint + "/" + quote(lookup_model, safe=""),
            headers=headers,
            timeout=budget,
            deadline=deadline,
            retry=RetryPolicy(attempts=1),
            allow_redirects=False,
            sensitive_observability=True,
            configured_endpoint=scope,
            max_response_bytes=_MAX_RESPONSE_BYTES,
        )
        try:
            if time.monotonic() >= deadline:
                return ModelDiscoveryResult("unreachable")
            if response.status_code in {401, 403, 498}:
                return ModelDiscoveryResult("auth_failed")
            if response.status_code == 429 or response.status_code >= 500:
                return ModelDiscoveryResult("server_error")
            if response.status_code == 404:
                return ModelDiscoveryResult("not_found")
            if response.status_code != 200:
                return ModelDiscoveryResult("unsupported")
            payload = response.json()
            if not isinstance(payload, dict) or payload.get("id") not in inventory.models:
                return ModelDiscoveryResult("not_found")
            if provider == "huggingface":
                providers = payload.get("providers")
                if payload.get("id") != lookup_model or not isinstance(providers, list) or not any(
                    isinstance(entry, dict)
                    and entry.get("provider") == selected_provider
                    and entry.get("status") == "live"
                    for entry in providers
                ):
                    return ModelDiscoveryResult("not_found")
            if time.monotonic() >= deadline:
                return ModelDiscoveryResult("unreachable")
            return ModelDiscoveryResult("ready", (model,))
        finally:
            response.close()
    except Exception:  # noqa: BLE001 - expose neither provider details nor credential-bearing exceptions
        return ModelDiscoveryResult("unreachable")


def discover_provider_models(
    provider: str,
    api_key: str | None,
    *,
    base_url: str | None = None,
    force_refresh: bool = False,
    fetch_fn: Callable[..., Any] | None = None,
    call_policy: ProviderCallPolicy | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> ModelDiscoveryResult:
    """Return a complete authoritative inventory or a sanitized failure.

    ``configured_endpoint`` is the scope ``inventory_endpoint_scope`` gives a server-owned base; a call
    policy's own scope replaces it, as it does for generation. A policy without a scope (capability limits
    only) keeps it: generation treats that policy as non-strict and calls the configured base.

    All pages share a ten-second monotonic budget, with at most two attempts per
    GET and five-second HTTP inactivity timeouts. Caller attempt/deadline limits
    can tighten these bounds; a one-attempt policy retains a five-second budget.
    Limits abort discovery rather than publishing a partial catalog. Only ready
    results (including empty inventories) are cached, scoped by provider, endpoint
    and SHA-256 credential digest. A failed refresh evicts prior cached success.
    Ordinary misses share one refresh within each caller's deadline. Forced
    refreshes supersede pending work and fail its waiters closed.
    """
    provider = (provider or "").strip().lower()
    if provider not in _SUPPORTED:
        return ModelDiscoveryResult("unsupported")
    if not isinstance(api_key, str) or not api_key.strip() or any(ord(char) < 32 for char in api_key):
        return ModelDiscoveryResult("auth_failed")
    key = api_key.strip()
    attempts = 2
    scope = configured_endpoint
    if call_policy is not None:
        from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy

        if not isinstance(call_policy, ProviderCallPolicy):
            return ModelDiscoveryResult("unsupported")
        if call_policy.max_transport_attempts is not None:
            attempts = min(attempts, int(call_policy.max_transport_attempts))
        if call_policy.required_endpoint_scope is not None:
            scope = call_policy.required_endpoint_scope
    budget = _TIMEOUT_SECONDS * attempts
    if call_policy is not None and call_policy.maximum_timeout_seconds is not None:
        budget = min(budget, float(call_policy.maximum_timeout_seconds))
    deadline = time.monotonic() + budget
    base = _safe_base_url(base_url) if base_url is not None else resolve_provider_models_base_url(provider)
    if base is None:
        return ModelDiscoveryResult("unsupported")
    endpoint = _models_url(provider, base)
    if endpoint is None:
        return ModelDiscoveryResult("unsupported")
    if scope is not None and not scope.matches(endpoint):
        return ModelDiscoveryResult("unsupported")
    cache_key = _cache_key(provider, endpoint, key, scope)
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if not force_refresh and cached and time.monotonic() - cached[0] < _TTL_SECONDS:
            _CACHE.move_to_end(cache_key)
            return cached[1]
        failed = _FAILED.get(cache_key)
        if not force_refresh and failed and time.monotonic() - failed[0] < _FAILURE_TTL_SECONDS:
            return failed[1]
        pending = _IN_FLIGHT.get(cache_key)
        follower: Future[ModelDiscoveryResult] | None = None
        if force_refresh or pending is None:
            if pending is not None and not pending.done():
                pending.set_result(ModelDiscoveryResult("unreachable"))
            _CACHE.pop(cache_key, None)
            _FAILED.pop(cache_key, None)
            refresh_token: Future[ModelDiscoveryResult] = Future()
            _IN_FLIGHT[cache_key] = refresh_token
        else:
            follower = pending

    if follower is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ModelDiscoveryResult("unreachable")
        try:
            result = follower.result(timeout=remaining)
        except TimeoutError:
            return ModelDiscoveryResult("unreachable")
        return result if time.monotonic() < deadline else ModelDiscoveryResult("unreachable")

    def finish(result: ModelDiscoveryResult) -> ModelDiscoveryResult:
        """Publish once, without letting superseded work refill the cache."""
        with _CACHE_LOCK:
            current = _IN_FLIGHT.get(cache_key) is refresh_token
            if current and result.status == "ready":
                _CACHE[cache_key] = (time.monotonic(), result, {})
                while len(_CACHE) > _MAX_CACHE_ENTRIES:
                    _CACHE.popitem(last=False)
            elif current and result.status in _BRIEFLY_CACHED_FAILURES:
                _FAILED[cache_key] = (time.monotonic(), result)
                while len(_FAILED) > _MAX_CACHE_ENTRIES:
                    _FAILED.popitem(last=False)
            if not refresh_token.done():
                refresh_token.set_result(result)
        if result.status != "ready":
            _log_discovery_failure(provider, endpoint, result.status)
        return result

    headers = {"Accept": "application/json"}
    if provider == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    elif provider == "google":
        headers["x-goog-api-key"] = key
    else:
        headers["Authorization"] = f"Bearer {key}"
    cursor_parameter = {"anthropic": "after_id", "google": "pageToken", "cohere": "page_token"}.get(provider)
    fetcher = fetch_fn or _http_fetch
    models: dict[str, None] = {}
    cursors: set[str] = set()
    cursor = None
    count = 0
    qwen_total = None
    try:
        for _page in range(_MAX_PAGES):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return finish(ModelDiscoveryResult("unreachable"))
            if provider == "qwen":
                url = endpoint + "?" + urlencode({"page_no": _page + 1, "page_size": 100})
            else:
                url = endpoint + ("?" + urlencode({cursor_parameter: cursor}) if cursor and cursor_parameter else "")
            response = fetcher(
                method="GET",
                url=url,
                headers=headers,
                timeout=min(_TIMEOUT_SECONDS, remaining),
                deadline=deadline,
                retry=RetryPolicy(attempts=attempts, retry_on_status=(429, 500, 502, 503, 504)),
                allow_redirects=False,
                sensitive_observability=True,
                configured_endpoint=scope,
                max_response_bytes=_MAX_RESPONSE_BYTES,
            )
            try:
                status = response.status_code
                if status in {401, 403, 498}:
                    return finish(ModelDiscoveryResult("auth_failed"))
                if status == 429 or status >= 500:
                    return finish(ModelDiscoveryResult("server_error"))
                if status != 200:
                    return finish(ModelDiscoveryResult("unsupported"))
                if time.monotonic() >= deadline:
                    return finish(ModelDiscoveryResult("unreachable"))
                try:
                    payload = response.json()
                    page_models, cursor, page_count = _parse_page(provider, payload, page_number=_page + 1)
                    if provider == "qwen":
                        total = payload["output"]["total"]
                        if qwen_total is not None and qwen_total != total:
                            return finish(ModelDiscoveryResult("unsupported"))
                        qwen_total = total
                except (ValueError, TypeError, KeyError):
                    return finish(ModelDiscoveryResult("unsupported"))
            finally:
                response.close()
            count += page_count
            if count > _MAX_MODELS:
                return finish(ModelDiscoveryResult("unsupported"))
            models.update(dict.fromkeys(page_models))
            if time.monotonic() >= deadline:
                return finish(ModelDiscoveryResult("unreachable"))
            if not cursor:
                return finish(ModelDiscoveryResult("ready", tuple(models)))
            if cursor in cursors:
                return finish(ModelDiscoveryResult("unsupported"))
            cursors.add(cursor)
        return finish(ModelDiscoveryResult("unsupported"))
    except Exception:  # noqa: BLE001 - discovery failures expose no provider response or secrets
        return finish(ModelDiscoveryResult("unreachable"))
    finally:
        with _CACHE_LOCK:
            if _IN_FLIGHT.get(cache_key) is refresh_token:
                _IN_FLIGHT.pop(cache_key, None)
            if not refresh_token.done():
                refresh_token.set_result(ModelDiscoveryResult("unreachable"))
