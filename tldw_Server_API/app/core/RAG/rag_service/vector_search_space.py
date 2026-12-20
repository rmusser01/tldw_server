"""Resolve comparable workspace vector spaces without invoking an embedding provider."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from urllib.parse import urlsplit

from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable, VectorSpace
from tldw_Server_API.app.core.Embeddings.provider_resolution import embedding_call_target
from tldw_Server_API.app.core.LLM_Calls.openai_credentials import openai_credential_base_url

_UNAVAILABLE = "media_vector_space_unavailable"


def model_override(space: VectorSpace) -> str:
    """Qualify once: the bare model may itself contain a colon."""
    return f"{space.provider}:{space.model}"


def _openai_destination(config: dict[str, Any] | None) -> str:
    """Mirror the explicit OpenAI engine path, including credential-bound endpoints."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import _EXPLICIT_OPENAI_API_BASE

    return openai_credential_base_url(config) or _EXPLICIT_OPENAI_API_BASE


def check_openai_destination(config: dict[str, Any], handle: Any) -> None:
    """An asynchronously resolved handle must not redirect a scoped embedding."""
    if _openai_destination(config) != _openai_destination(getattr(handle, "app_config", None)):
        raise VectorSearchUnavailable(_UNAVAILABLE)


def _field(spec: Any, name: str) -> Any:
    """Read a dictionary or a typed embedding model config."""
    return spec.get(name) if isinstance(spec, dict) else getattr(spec, name, None)


def _engine_revision(provider: str, model: str) -> tuple[str | None, ...]:
    """Track the engine's model pin and optional instruction-aware preprocessing."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import COMMIT_HASHES, load_prompt

    revision = COMMIT_HASHES.get(model)
    if provider == "huggingface" and "qwen3" in model.lower() and "embedding" in model.lower():
        return (
            revision,
            load_prompt("embeddings", "qwen3_embeddings_instruction"),
            (load_prompt("embeddings", "qwen3_embeddings_mode") or "auto").strip().lower(),
        )
    return (revision,)


def resolve_vector_space(user_app_config: dict[str, Any], provider: str, model: str, dimensions: int) -> VectorSpace:
    """Bind the exact configured call target, not a default or a guessed provider."""
    if (
        not isinstance(provider, str)
        or provider not in {"local_api", "openai", "huggingface", "onnx"}
        or not isinstance(model, str)
        or not model
        or model != model.strip()
        or type(dimensions) is not int
        or not 1 <= dimensions <= 4096
    ):
        raise VectorSearchUnavailable(_UNAVAILABLE)

    qualified = f"{provider}:{model}"
    try:
        config = user_app_config.get("embedding_config") or user_app_config.get("EMBEDDING_CONFIG") or {}
        models = config.get("models") or {}
        # The runtime also tries other providers by suffix. Only permit an exact
        # key or an unqualified model explicitly owned by this provider.
        spec = models.get(qualified)
        if spec is None and ":" not in model:
            spec = models.get(model)
        if spec is None or not _field(spec, "provider"):
            raise VectorSearchUnavailable(_UNAVAILABLE)
        actual, selected, _, endpoint = embedding_call_target(user_app_config, qualified)
        width = _field(spec, "dimensions")
        if (
            (actual, selected) != (provider, qualified)
            or _field(spec, "model_name_or_path") not in (None, model)
            or (width is not None and (type(width) is not int or width != dimensions))
        ):
            raise VectorSearchUnavailable(_UNAVAILABLE)

        engine_revision = None
        if provider in {"huggingface", "onnx"}:
            # The query runtime uses these engines in process, not a hosted spec.
            if _field(spec, "api_url"):
                raise VectorSearchUnavailable(_UNAVAILABLE)
            engine_revision = _engine_revision(provider, model)
        else:
            if provider == "openai":
                endpoint = _openai_destination(user_app_config)
                if _field(spec, "api_url") not in (None, endpoint):
                    raise VectorSearchUnavailable(_UNAVAILABLE)
            url = urlsplit(endpoint or "")
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.port == 0
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise VectorSearchUnavailable(_UNAVAILABLE)

        # Bump when routing or text preprocessing changes. Never serialize a
        # complete model spec: it can contain credentials and unrelated knobs.
        identity = (
            "workspace-embedding-v1",
            provider,
            model,
            dimensions,
            endpoint,
            engine_revision,
            _field(spec, "revision"),
            _field(spec, "max_length"),
        )
        encoded = json.dumps(identity, separators=(",", ":"), allow_nan=False).encode()
        return VectorSpace(provider, model, dimensions, hashlib.sha256(encoded).hexdigest())
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        raise VectorSearchUnavailable(_UNAVAILABLE) from None
