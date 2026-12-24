"""Resolve comparable workspace vector spaces without invoking an embedding provider."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from urllib.parse import urlsplit

from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable, VectorSpace
from tldw_Server_API.app.core.Embeddings.provider_resolution import embedding_call_target

_UNAVAILABLE = "media_vector_space_unavailable"
# The only provider that can publish workspace vectors, so the only space a search can meet.
_PROVIDER = "local_api"


def model_override(space: VectorSpace) -> str:
    """Qualify once: the bare model may itself contain a colon."""
    return f"{space.provider}:{space.model}"


def _field(spec: Any, name: str) -> Any:
    """Read a dictionary or a typed embedding model config."""
    return spec.get(name) if isinstance(spec, dict) else getattr(spec, name, None)


def resolve_vector_space(user_app_config: dict[str, Any], provider: str, model: str, dimensions: int) -> VectorSpace:
    """Bind the exact configured call target, not a default or a guessed provider."""
    if (
        provider != _PROVIDER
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
            _field(spec, "revision"),
            _field(spec, "max_length"),
        )
        encoded = json.dumps(identity, separators=(",", ":"), allow_nan=False).encode()
        return VectorSpace(provider, model, dimensions, hashlib.sha256(encoded).hexdigest())
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        raise VectorSearchUnavailable(_UNAVAILABLE) from None
