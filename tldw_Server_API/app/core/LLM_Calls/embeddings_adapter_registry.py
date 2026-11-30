from __future__ import annotations

"""
Embeddings provider adapter registry.

Lightweight registry to lazily construct embeddings adapters and expose
capability discovery for diagnostics.
"""

from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Infrastructure.provider_registry import (
    ProviderRegistryBase,
    ProviderRegistryConfig,
)

from .providers.base import EmbeddingsProvider


class EmbeddingsProviderRegistry:
    """Registry for embeddings providers and their adapters."""

    DEFAULT_ADAPTERS: dict[str, str] = {
        # Seed with OpenAI; extended with HF/Google
        "openai": "tldw_Server_API.app.core.LLM_Calls.providers.openai_embeddings_adapter.OpenAIEmbeddingsAdapter",
        "huggingface": "tldw_Server_API.app.core.LLM_Calls.providers.huggingface_embeddings_adapter.HuggingFaceEmbeddingsAdapter",
        "google": "tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter.GoogleEmbeddingsAdapter",
        "mlx": "tldw_Server_API.app.core.LLM_Calls.providers.mlx_provider.MLXEmbeddingsAdapter",
        "cohere": "tldw_Server_API.app.core.LLM_Calls.providers.cohere_embeddings_adapter.CohereEmbeddingsAdapter",
        "onnx": "tldw_Server_API.app.core.LLM_Calls.providers.engine_embeddings_adapters.OnnxEmbeddingsAdapter",
        "local_api": "tldw_Server_API.app.core.LLM_Calls.providers.engine_embeddings_adapters.LocalAPIEmbeddingsAdapter",
    }

    def __init__(self, config: dict[str, Any] | None = None):
        self._config = config or {}
        # Names keep their underscores (local_api); a failed init is retried after one second.
        self._base: ProviderRegistryBase[EmbeddingsProvider] = ProviderRegistryBase(
            config=ProviderRegistryConfig(
                failure_retry_seconds=1.0,
                normalize_name=lambda n: n.strip().lower(),
            ),
            adapter_validator=lambda adapter: isinstance(adapter, EmbeddingsProvider),
        )
        for name, spec in self.DEFAULT_ADAPTERS.items():
            self._base.register_adapter(name, spec)

    def register_adapter(self, name: str, adapter: Any) -> None:
        self._base.register_adapter(name, adapter)
        try:
            n = adapter.__name__  # type: ignore[attr-defined]
        except Exception:
            n = str(adapter)
        logger.info(f"Registered Embeddings adapter {n} for provider '{name}'")

    def has_adapter(self, name: str) -> bool:
        """Return whether an adapter is registered without initializing it."""

        return self._base.resolve_provider_name(name) in self._base.list_providers()

    def get_adapter(self, name: str) -> EmbeddingsProvider | None:
        return self._base.get_adapter(name)

    def get_all_capabilities(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name in self._base.list_providers():
            adapter = self.get_adapter(name)
            if not adapter:
                continue
            try:
                out[name] = adapter.capabilities() or {}
            except Exception as e:
                logger.warning(f"Embeddings capability discovery failed for '{name}': {e}")
        return out


_emb_registry: EmbeddingsProviderRegistry | None = None


def get_embeddings_registry() -> EmbeddingsProviderRegistry:
    global _emb_registry
    if _emb_registry is None:
        _emb_registry = EmbeddingsProviderRegistry()
    return _emb_registry
