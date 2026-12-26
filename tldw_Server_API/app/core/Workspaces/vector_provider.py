"""Pin workspace indexing to the same explicit deployment as scoped retrieval.

Only local_api has deployment-owned credentials in both workers and retrieval.
Do not approximate a hosted user's handle with the server's credential.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from uuid import uuid4

from httpx import HTTPError

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.AuthNZ.crypto_utils import derive_hmac_key
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSpace
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Embeddings import embedding_policy, provider_runtime, rate_limiter
from tldw_Server_API.app.core.Embeddings.provider_resolution import embedding_call_target
from tldw_Server_API.app.core.exceptions import EgressPolicyError, raise_detached_error
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context
from tldw_Server_API.app.core.Workspaces.vector_limits import deployment_limits

_BOUNDARY_ERRORS: tuple[type[BaseException], ...] = (
    *provider_runtime._EMBEDDINGS_NONCRITICAL_EXCEPTIONS,
    ImportError,
    OverflowError,
    ByokResolutionError,
    HTTPError,
    EgressPolicyError,
)

_PROVIDER = "local_api"
_UNAVAILABLE = "vector_route_unavailable"
# Native widths and input budgets, not a default for unrecognized deployments.
_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": (384, 256),
    "sentence-transformers/all-mpnet-base-v2": (768, 384),
}


class VectorRequestRefused(RuntimeError):
    """Policy stopped the request after the dispatch checkpoint, before anything was sent."""


@dataclass(frozen=True, slots=True)
class ApprovedRoute:
    """Nonsecret confirmation evidence. Reacquire the transport at dispatch."""

    space: VectorSpace
    revision: str
    max_batch_chunks: int
    max_batch_bytes: int
    timeout_seconds: float
    _owner: int = field(repr=False)
    _max_text_bytes: int = field(repr=False)
    destination: str

    def validate_text(self, text: str) -> None:
        """Use a conservative byte bound, never download a tokenizer or estimate by averaging."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("vector_input_limit")
        if len(text.encode("utf-8")) > self._max_text_bytes:
            raise ValueError("vector_chunk_too_long")


def _limit(*limits: int) -> int:
    """Reject malformed configured limits rather than reverting to larger defaults."""
    if any(type(value) is not int or value < 1 for value in limits):
        raise ValueError(_UNAVAILABLE)
    return min(limits)


def _deployment(owner: int, signing_key: bytes) -> tuple[ApprovedRoute, str, str | None]:
    """Snapshot policy and destination together; the last resolution has no intervening await."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

    settings = config.settings
    deployment = settings["EMBEDDING_CONFIG"]
    model = deployment["embedding_model"]
    if deployment["embedding_provider"] != _PROVIDER or not deployment.get("embedding_api_url"):
        raise ValueError(_UNAVAILABLE)
    app_config = get_embedding_config()
    provider, qualified, key, endpoint = embedding_call_target(app_config)
    if (
        provider != _PROVIDER
        or qualified != f"{provider}:{model}"
        or endpoint != deployment["embedding_api_url"]
        or not endpoint
        or (deployment.get("embedding_api_key") or None) != key
    ):
        raise ValueError(_UNAVAILABLE)

    snapshot = overrides.capture_provider_override_call_snapshot(provider)
    snapshot.ensure_healthy()
    snapshot.enforce(model, require_model=True)
    override = snapshot._override
    policy = None
    if override is not None:
        # Retrieval never uses a chat override's transport for local_api.
        if override.credentials_invalid or override.api_key or override.credential_fields or override.config:
            raise ValueError(_UNAVAILABLE)
        policy = (override.is_enabled, override.allowed_models, override.denied_models, str(override.updated_at))

    providers = settings.get("ALLOWED_EMBEDDING_PROVIDERS") or None
    models = settings.get("ALLOWED_EMBEDDING_MODELS") or None
    if not embedding_policy.is_model_allowed(provider, model, allowed_providers=providers, allowed_models=models):
        raise ValueError(_UNAVAILABLE)

    spec = app_config["embedding_config"]["models"][qualified]
    widths = _MODELS.get(model)
    dimension = deployment.get("embedding_dimension", widths[0] if widths else None)
    if widths and dimension != widths[0]:
        raise ValueError(_UNAVAILABLE)
    space = resolve_vector_space(app_config, provider, model, dimension)
    configured = settings.get("EMBEDDING_MODEL_MAX_TOKENS", {})
    token_limit = configured.get(qualified, configured.get(model, spec.max_length))
    # A recognized encoder's own window is a ceiling, less room for its start/end tokens. The generic
    # default says nothing about any other model, so there only the operator can state a window.
    tokens = _limit(token_limit, spec.max_length, widths[1] - 2) if widths else _limit(token_limit)
    limits = deployment_limits()
    chunks = _limit(
        limits.max_batch_chunks, provider_runtime.MAX_BATCH_SIZE, deployment.get("max_batch_size", limits.max_batch_chunks)
    )
    batch_bytes = _limit(limits.max_batch_bytes, deployment.get("max_batch_bytes", limits.max_batch_bytes))
    timeout = float(_limit(
        limits.call_seconds, provider_runtime.REQUEST_TIMEOUT, deployment.get("timeout_seconds", limits.call_seconds)
    ))

    identity = (
        "workspace-deployment-v1",
        owner,
        space.space_fingerprint,
        endpoint,
        key,
        policy,
        providers,
        models,
        tokens,
        chunks,
        batch_bytes,
        timeout,
        limits._asdict(),
    )
    revision = hmac.digest(signing_key, json.dumps(identity, separators=(",", ":")).encode(), "sha256").hex()
    host = urlsplit(endpoint).hostname
    if not host:
        raise ValueError(_UNAVAILABLE)
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host.lower() == "localhost"
    route = ApprovedRoute(
        space, revision, chunks, batch_bytes, timeout, owner, min(tokens, limits.max_chunk_bytes),
        "local" if local else "remote",
    )
    return route, endpoint, key


def embedding_deployment_revision() -> str:
    """Bind worker presence to the deployment, never to a recipient or a transport."""
    try:
        # Zero is outside the valid owner domain and only used for this fingerprint.
        return _deployment(0, derive_hmac_key())[0].revision
    except _BOUNDARY_ERRORS:
        raise_detached_error(RuntimeError(_UNAVAILABLE))


async def _refresh_policy(*, refresh: bool = True) -> bytes:
    """Refresh standalone worker policy and derive the key off the event loop."""
    try:
        signing_key = await asyncio.to_thread(derive_hmac_key)
        if refresh:
            await overrides.refresh_llm_provider_overrides(force=True)
        return signing_key
    except _BOUNDARY_ERRORS:
        raise_detached_error(RuntimeError(_UNAVAILABLE))


def _checked_deployment(owner: int, signing_key: bytes) -> tuple[ApprovedRoute, str, str | None]:
    """Resolve synchronously so no credential snapshot crosses a dispatch wait."""
    try:
        return _deployment(owner, signing_key)
    except _BOUNDARY_ERRORS:
        raise_detached_error(RuntimeError(_UNAVAILABLE))


async def resolve_approved_route(principal: AuthPrincipal, *, refresh: bool = True) -> ApprovedRoute:
    """Read the active exact retrieval target without a provider probe or quota spend.

    A polled read passes refresh=False and uses the periodically refreshed policy
    snapshot. Its offer authorizes nothing: admission and dispatch refresh first.
    """
    if (
        not isinstance(principal, AuthPrincipal)
        or principal.kind not in {"user", "api_key"}
        or type(principal.user_id) is not int
        or principal.user_id <= 0
    ):
        raise RuntimeError(_UNAVAILABLE)
    route, _, _ = _checked_deployment(principal.user_id, await _refresh_policy(refresh=refresh))
    return route


async def _charge_quota(owner: int, units: int) -> None:
    """Worker calls do not cross ingress. Require an affirmative governor decision."""
    if not rate_limiter._rg_embeddings_enabled():
        return
    try:
        governor = await rate_limiter._get_embeddings_rg_governor()
        operation = f"workspace-embedding-{uuid4()}"
        request = rate_limiter.RGRequest(
            entity=f"user:{owner}",
            categories={"requests": {"units": 1}, "tokens": {"units": units}},
            tags={"policy_id": os.getenv("RG_EMBEDDINGS_POLICY_ID", "embeddings.default"), "module": "embeddings"},
        )
        decision, handle = await governor.reserve(request, op_id=operation)
        if decision.allowed:
            if handle:
                await governor.commit(handle, None, op_id=operation)
            return
    except _BOUNDARY_ERRORS:
        raise_detached_error(RuntimeError("vector_quota_unavailable"))
    raise RuntimeError("vector_quota_exceeded")


def _check_dispatch_context(owner: int) -> None:
    """Never inherit a request's elevated scope, exemption, or billing handle."""
    scope = get_scope()
    call = current_llm_call_context()
    if (
        (scope is not None and (scope.is_admin or scope.user_id != owner))
        or call.user_id not in (None, owner)
        or call.exempt
        or call.prechecked
        or call.provider_credentials is not None
        or call.credential_source not in (None, "server_default")
    ):
        raise RuntimeError(_UNAVAILABLE)


async def embed_approved_batch(
    route: ApprovedRoute, texts: list[str], *, before_send: Callable[[], Awaitable[None]]
) -> list[list[float]]:
    """Recheck the approval and issue at most one request, with no provider fallback."""
    if not 1 <= len(texts) <= route.max_batch_chunks:
        raise ValueError("vector_input_limit")
    batch = list(texts)
    for text in batch:
        route.validate_text(text)
    size = sum(len(text.encode("utf-8")) for text in batch)
    if size > route.max_batch_bytes:
        raise ValueError("vector_input_limit")
    _check_dispatch_context(route._owner)
    await _charge_quota(route._owner, size + 2 * len(batch))
    signing_key = await _refresh_policy()
    if _checked_deployment(route._owner, signing_key)[0] != route:
        raise RuntimeError("vector_route_changed")
    await before_send()
    try:
        _check_dispatch_context(route._owner)
        current, endpoint, key = _checked_deployment(route._owner, signing_key)
    except RuntimeError:
        raise_detached_error(VectorRequestRefused(_UNAVAILABLE))
    if current != route:
        raise VectorRequestRefused("vector_route_changed")
    try:
        async with asyncio.timeout(route.timeout_seconds):
            return await provider_runtime.embed_pinned_local_batch(
                batch,
                model=route.space.model,
                dimensions=route.space.dimensions,
                endpoint=endpoint,
                api_key=key,
                timeout=route.timeout_seconds,
            )
    except (EgressPolicyError, provider_runtime._EmbeddingsRequestRefused):
        raise_detached_error(VectorRequestRefused("vector_request_refused"))
    except _BOUNDARY_ERRORS:
        raise_detached_error(RuntimeError("vector_provider_failed"))
