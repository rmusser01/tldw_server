"""Embeddings request policy: allowlists, provider guessing, token counting, dimensions and L2 (TASK-13950.28)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np
import tiktoken
from fastapi import HTTPException, Request, status
from loguru import logger

import tldw_Server_API.app.core.config as _config
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Embeddings import embedding_policy as embedding_policy_core
from tldw_Server_API.app.core.Embeddings.provider_resolution import resolve_provider_model
from tldw_Server_API.app.core.Embeddings.provider_runtime import (
    _EMBEDDINGS_NONCRITICAL_EXCEPTIONS,
    get_or_create_counter,
)
from tldw_Server_API.app.core.Embeddings.request_types import (
    EmbeddingPolicyDecision,
    EmbeddingPolicyError,
    EmbeddingRequestContext,
    ProviderModelIntent,
)
from tldw_Server_API.app.core.testing import env_flag_enabled, is_truthy

User = Any  # annotation only: core must not import the api's User
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py


embedding_policy_denied_total = get_or_create_counter(
    'embedding_policy_denied_total',
    'Requests denied by policy',
    ['provider', 'model', 'policy_type']
)


embedding_dimension_adjustments_total = get_or_create_counter(
    'embedding_dimension_adjustments_total',
    'Count of dimension adjustments performed',
    ['provider', 'model', 'method']
)


# Optional allowlists and per-model token limits (override via settings)
def _get_allowed_providers() -> list[str] | None:
    try:
        vals = _config.settings.get("ALLOWED_EMBEDDING_PROVIDERS", [])
        if isinstance(vals, list) and vals:
            return [str(v).lower() for v in vals]
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _resolve_model_and_provider(model: str | None, provider: str | None) -> tuple[str, str]:
    # Compatibility shim: provider_resolution owns this once endpoint callers migrate.
    cfg = _config.settings.get("EMBEDDING_CONFIG", {}) or {}
    try:
        intent = resolve_provider_model(
            model,
            provider,
            settings_config=cfg,
            require_model=False,
            guess_provider=guess_provider_for_model,
        )
    except EmbeddingPolicyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message) from exc
    return intent.model, intent.provider


def _get_allowed_models() -> list[str] | None:
    try:
        vals = _config.settings.get("ALLOWED_EMBEDDING_MODELS", [])
        if isinstance(vals, list) and vals:
            return [str(v) for v in vals]
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _get_model_max_tokens(provider: str, model: str) -> int:
    # Settings-driven override map: {"provider:model": max_tokens} or {"model": max_tokens}
    try:
        mapping = _config.settings.get("EMBEDDING_MODEL_MAX_TOKENS", {}) or {}
        key1 = f"{provider}:{model}"
        if key1 in mapping:
            return int(mapping[key1])
        if model in mapping:
            return int(mapping[model])
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    # Reasonable defaults
    if provider == "openai":
        return 8192
    # Default for HF/local_api/others if not configured
    return 8192


# Implemented provider set for the "not implemented" guard
IMPLEMENTED_PROVIDERS = {"openai", "huggingface", "onnx", "local_api", "cohere", "google"}


@lru_cache(maxsize=128)
def get_tokenizer(model_name: str):
    """Get or create a tokenizer for the model"""
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        logger.warning(f"No tokenizer for model '{model_name}', using cl100k_base")
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model_name: str) -> int:
    """Count tokens in a string"""
    try:
        encoding = get_tokenizer(model_name)
        return len(encoding.encode(text))
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Token counting failed: {e}, estimating")
        return len(text) // 4


def tokens_to_texts(
    tokens_input: list[int] | list[list[int]],
    model_name: str
) -> tuple[list[str], int, list[int]]:
    """Convert token arrays to text using model tokenizer when possible.

    Returns (texts, total_token_count, per_input_token_counts).
    Uses tiktoken encoding_for_model or cl100k_base fallback.
    """
    try:
        enc = get_tokenizer(model_name)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        enc = tiktoken.get_encoding("cl100k_base")

    texts: list[str] = []
    total_tokens = 0
    token_counts: list[int] = []
    # Single token array
    if tokens_input and isinstance(tokens_input, list) and tokens_input and isinstance(tokens_input[0], int):
        arr = tokens_input  # type: ignore[assignment]
        total_tokens += len(arr)
        token_counts.append(len(arr))
        try:
            texts.append(enc.decode(arr))
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "Failed to decode token array for model '{}' (index 0, tokens={}): {}",
                model_name,
                len(arr),
                exc,
            )
            raise ValueError("Invalid token array input") from exc
        return texts, total_tokens, token_counts

    # Batch of token arrays
    if tokens_input and isinstance(tokens_input, list):
        for idx, arr in enumerate(tokens_input):  # type: ignore[assignment]
            if not isinstance(arr, list) or not all(isinstance(x, int) for x in arr):
                raise ValueError("Invalid token array format")
            total_tokens += len(arr)
            token_counts.append(len(arr))
            try:
                texts.append(enc.decode(arr))
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning(
                    "Failed to decode token array for model '{}' (index {}, tokens={}): {}",
                    model_name,
                    idx,
                    len(arr),
                    exc,
                )
                raise ValueError("Invalid token array input") from exc
        return texts, total_tokens, token_counts

    raise ValueError("Invalid token array input")


def _dimension_policy() -> str:
    return embedding_policy_core.dimension_policy(os.getenv, default="reduce")


def _supports_openai_dimensions(model: str) -> bool:
    """Return True when OpenAI model supports dimensions parameter."""
    return embedding_policy_core.supports_openai_dimensions(model)


def adjust_dimensions(
    vectors: list[list[float]],
    target_dim: int | None,
    provider: str,
    model: str
) -> list[list[float]]:
    # Compatibility shim: embedding_policy owns vector resizing once legacy tests migrate.
    def _record_adjustment(metric_provider: str, metric_model: str, method: str) -> None:
        embedding_dimension_adjustments_total.labels(
            provider=metric_provider,
            model=metric_model,
            method=method,
        ).inc()

    return embedding_policy_core.adjust_dimensions(
        vectors,
        target_dim,
        provider,
        model,
        dimension_policy=_dimension_policy(),
        record_adjustment=_record_adjustment,
    )


def decide_and_apply_l2(
    embedding: list[float] | np.ndarray,
    encoding_format: str,
    embeddings_from_adapter: bool,
) -> tuple[np.ndarray, bool]:
    """Decide and apply L2-normalization policy.

    Policy:
    - Base64 outputs: never L2-normalize (numeric representation is not returned).
    - Numeric outputs: L2-normalize by default.
    - Adapter-supplied vectors are preserved as-is unless LLM_EMBEDDINGS_L2_NORMALIZE is truthy.

    Returns (arr, did_l2) where arr is a float32 numpy array (possibly normalized).
    If an unexpected error occurs while reading env vars or applying L2, logs with context
    and preserves default behavior (numeric outputs normalized; adapter vectors preserved
    unless normalization is explicitly requested via env flag).
    """
    # Compatibility shim: embedding_policy owns L2 decisions after endpoint formatting migrates.
    normalize_requested: bool | None = None
    try:
        env_val = os.getenv("LLM_EMBEDDINGS_L2_NORMALIZE", "")
        normalize_requested = is_truthy(env_val)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        # Preserve default behavior on error; log with context
        logger.warning(
            "Error reading env var LLM_EMBEDDINGS_L2_NORMALIZE in decide_and_apply_l2; "
            f"encoding_format={encoding_format}, embeddings_from_adapter={embeddings_from_adapter}: {e}"
        )
        normalize_requested = None

    return embedding_policy_core.decide_and_apply_l2(
        embedding,
        encoding_format,
        embeddings_from_adapter,
        normalize_requested=normalize_requested,
    )


def _resolve_auth_principal_from_request(request: Request | None) -> AuthPrincipal | None:
    """Best-effort extraction of AuthPrincipal from request state."""
    if request is None:
        return None
    try:
        ctx = getattr(request.state, "auth", None)
        if isinstance(ctx, AuthContext):
            return ctx.principal
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return None
    return None


def _is_policy_bypass_admin(principal: AuthPrincipal | None, user: User | None) -> bool:
    """
    Determine whether policy checks should allow admin bypass.

    Claim-first behavior:
    - Trust only principal role/permission claims (`admin`, `*`, `system.configure`).
    - Absence of a principal means no bypass.
    """
    _ = user
    if principal is None:
        return False
    try:
        roles = {str(role).strip().lower() for role in (principal.roles or [])}
        permissions = {
            str(permission).strip().lower()
            for permission in (principal.permissions or [])
            if str(permission).strip()
        }
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        roles = set()
        permissions = set()
    return bool(("admin" in roles) or (permissions & _ADMIN_CLAIM_PERMISSIONS))


def _should_enforce_policy(user: User | None = None, principal: AuthPrincipal | None = None) -> bool:
    # 1) Explicit env override takes highest precedence
    env_val = os.getenv("EMBEDDINGS_ENFORCE_POLICY")
    if env_val is not None:
        return is_truthy(env_val)
    # 2) In TESTING, always enforce (even for admin) for deterministic behavior
    if env_flag_enabled("TESTING"):
        return True
    # 3) Settings-level boolean if provided
    try:
        cfg_val = _config.settings.get("EMBEDDINGS_ENFORCE_POLICY", None)
        if isinstance(cfg_val, bool):
            return cfg_val
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    # 4) Admin bypass unless strict enforcement requested
    try:
        if (
            _is_policy_bypass_admin(principal=principal, user=user)
            and not is_truthy(os.getenv("EMBEDDINGS_ENFORCE_POLICY_STRICT", "false"))
        ):
            return False
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    # Default: do not enforce
    return False


def _should_enforce_policy_for_request(
    request: Request | None,
    user: User | None = None,
) -> bool:
    """
    Request-aware policy enforcement with claim-first principal handling.

    Includes a compatibility fallback for tests that monkeypatch
    `_should_enforce_policy` with a single-argument callable.
    """
    principal = _resolve_auth_principal_from_request(request)
    try:
        return _should_enforce_policy(user, principal)
    except TypeError:
        return _should_enforce_policy(user)


def resolve_fallback_chain(primary_provider: str) -> list[str]:
    # Compatibility shim: embedding_policy owns fallback-chain resolution after callers migrate.
    mapping = None
    try:
        mapping = _config.settings.get("EMBEDDINGS_FALLBACK_CHAIN", {}) or {}
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return embedding_policy_core.resolve_fallback_chain(
        primary_provider,
        settings_fallback_chain=mapping if isinstance(mapping, dict) else None,
    )


def _fallback_model_map() -> dict[str, dict[str, str]]:
    """Return mapping for provider-specific model fallbacks.

    Shape: {"<src_provider>:<src_model>": {"<dst_provider>": "<dst_model>"}}
    """
    configured_map = None
    try:
        configured_map = _config.settings.get("EMBEDDINGS_FALLBACK_MODEL_MAP", None)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return embedding_policy_core.fallback_model_map(
        configured_map if isinstance(configured_map, dict) else None,
    )


def map_model_for_provider(src_provider: str, dst_provider: str, model_id: str) -> str:
    """Map a model id to the destination provider if a mapping exists."""
    # Compatibility shim: embedding_policy owns fallback model mapping after callers migrate.
    return embedding_policy_core.map_model_for_provider(
        src_provider,
        dst_provider,
        model_id,
        settings_fallback_model_map=_fallback_model_map(),
    )


def is_model_allowed(provider: str, model: str) -> bool:
    return embedding_policy_core.is_model_allowed(
        provider,
        model,
        allowed_providers=_get_allowed_providers(),
        allowed_models=_get_allowed_models(),
    )


def _allow_fallback_with_header() -> bool:
    try:
        return is_truthy(os.getenv("EMBEDDINGS_ALLOW_FALLBACK_WITH_HEADER"))
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return False


def _policy_error_to_http(exc: EmbeddingPolicyError) -> HTTPException:
    if exc.code in {"provider_denied", "model_denied"}:
        policy_type = "provider" if exc.code == "provider_denied" else "model"
        try:
            embedding_policy_denied_total.labels(
                provider=exc.provider or "unknown",
                model=exc.model or "unknown",
                policy_type=policy_type,
            ).inc()
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=exc.message)
    if exc.code == "provider_unsupported":
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message)
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message)


def _embedding_policy_setting(name: str, default: Any) -> Any:
    try:
        return _config.settings.get(name, default)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return default


def _enforce_embedding_policy_decision(
    *,
    provider: str,
    model: str,
    provider_header: str | None,
    dimensions: int | None,
    encoding_format: str | None,
    enforce_policy: bool,
    allowed_providers: list[str] | None,
    allowed_models: list[str] | None,
) -> EmbeddingPolicyDecision:
    intent = ProviderModelIntent(
        provider=provider,
        model=model,
        requested_provider=provider_header,
        requested_model=model,
        provider_was_explicit=provider_header is not None,
        model_was_provider_qualified=False,
    )
    context = EmbeddingRequestContext(
        user_id=None,
        model_field=model,
        provider_header=provider_header,
        dimensions=dimensions,
        encoding_format=encoding_format,
    )
    try:
        return embedding_policy_core.enforce_embedding_policy(
            intent,
            context,
            allowed_providers=allowed_providers,
            allowed_models=allowed_models,
            implemented_providers=IMPLEMENTED_PROVIDERS,
            enforce_policy=enforce_policy,
            allow_fallback_with_header=_allow_fallback_with_header(),
            settings_fallback_chain=_embedding_policy_setting("EMBEDDINGS_FALLBACK_CHAIN", {}) or {},
            settings_fallback_model_map=_embedding_policy_setting("EMBEDDINGS_FALLBACK_MODEL_MAP", None),
        )
    except EmbeddingPolicyError as exc:
        raise _policy_error_to_http(exc) from exc


def guess_provider_for_model(model: str, explicit_provider: str | None = None) -> str:
    if explicit_provider:
        return explicit_provider.lower()
    if ":" in model:
        p, _ = model.split(":", 1)
        return p.lower()
    # Heuristic for HF-style ids
    if ("/" in model or model.startswith((
        "sentence-transformers/","BAAI/","thenlper/","intfloat/","hkunlp/","Qwen/","microsoft/",
        "google/","facebook/","all-MiniLM-","all-mpnet-","bert-","roberta-","xlm-","distilbert-"
    ))) and model not in ["text-embedding-3-small","text-embedding-3-large","text-embedding-ada-002"]:
        return "huggingface"
    return "openai"
