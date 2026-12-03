from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core import config as _config

from .base import EmbeddingsAdapterUnavailableError, EmbeddingsProvider, EmbeddingsUpstreamError
from .embeddings_http import post_embeddings_json

_COHERE_EMBED_URL = "https://api.cohere.com/v1/embed"


class CohereEmbeddingsAdapter(EmbeddingsProvider):
    """Cohere embeddings over the shared async HTTP call; there is no sync path."""

    name = "cohere-embeddings"
    supports_sync_embed = False

    def capabilities(self) -> dict[str, Any]:
        return {
            "dimensions_default": None,
            "max_batch_size": 96,
            "default_timeout_seconds": 60,
        }

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        raise EmbeddingsAdapterUnavailableError("CohereEmbeddingsAdapter has no synchronous path")

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        texts = request["input"]
        api_key = request.get("api_key") or _config.settings.get("COHERE_API_KEY")
        if not api_key:
            raise EmbeddingsUpstreamError(503, "Cohere API key not configured")
        model = request.get("model") or "embed-english-v3.0"
        data = await post_embeddings_json(
            request,
            url=_COHERE_EMBED_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={"model": model, "texts": texts, "input_type": "search_document"},
            error_message="Cohere embeddings error",
        )
        embs = None
        try:
            if isinstance(data.get("embeddings"), list):
                embs = data["embeddings"]
            elif isinstance(data.get("embeddings"), dict) and "float" in data["embeddings"]:
                embs = data["embeddings"]["float"]
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            embs = None
        if not embs:
            raise EmbeddingsUpstreamError(502, "Invalid Cohere response format")
        return {
            # A non-list value passes through so provider_runtime's validation answers 502.
            "data": [{"index": i, "embedding": vec} for i, vec in enumerate(embs)]
            if isinstance(embs, list)
            else embs,
            "object": "list",
            "model": model,
        }
