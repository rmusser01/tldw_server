from __future__ import annotations

from typing import Any

from .base import EmbeddingsAdapterUnavailableError, EmbeddingsProvider


class EngineEmbeddingsMixin:
    """``aembed`` for providers the in-process engine serves.

    The runtime injects ``request["run_engine"]`` so this package never imports ``core.Embeddings``.
    """

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        vectors = await request["run_engine"](request)
        return {
            # A non-list value passes through so provider_runtime's validation answers 502.
            "data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]
            if isinstance(vectors, list)
            else vectors,
            "object": "list",
            "model": request["model"],
        }


class OnnxEmbeddingsAdapter(EngineEmbeddingsMixin, EmbeddingsProvider):
    """ONNX embeddings on the engine; there is no sync path."""

    name = "onnx-embeddings"
    supports_sync_embed = False

    def capabilities(self) -> dict[str, Any]:
        return {"dimensions_default": None, "max_batch_size": None, "default_timeout_seconds": 60}

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        raise EmbeddingsAdapterUnavailableError("OnnxEmbeddingsAdapter has no synchronous path")


class LocalAPIEmbeddingsAdapter(EngineEmbeddingsMixin, EmbeddingsProvider):
    """Local OpenAI-compatible API embeddings on the engine; there is no sync path."""

    name = "local_api-embeddings"
    supports_sync_embed = False

    def capabilities(self) -> dict[str, Any]:
        return {"dimensions_default": None, "max_batch_size": None, "default_timeout_seconds": 60}

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        raise EmbeddingsAdapterUnavailableError("LocalAPIEmbeddingsAdapter has no synchronous path")
