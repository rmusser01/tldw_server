"""Install a fake vector store adapter where the vector stores endpoint obtains it (TASK-13950.231).

``vector_stores_openai._adapter_for_user`` resolves its adapter through ``VectorStoreFactory``, so a
test that wants a fake adapter patches the factory (a class every module shares) instead of the
endpoint's private helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory


def install_adapter(monkeypatch: Any, adapter_for_dim: Callable[[int], Any] | Any) -> None:
    """Make the endpoint's adapter lookup return ``adapter_for_dim(embedding_dim)`` (or the adapter itself)."""

    def create_adapter(config: Any, **_kwargs: Any) -> Any:
        if callable(adapter_for_dim):
            return adapter_for_dim(int(config.embedding_dim))
        return adapter_for_dim

    monkeypatch.setattr(VectorStoreFactory, "create_from_settings", lambda _settings, _user_id="0": None)
    monkeypatch.setattr(VectorStoreFactory, "create_adapter", create_adapter)


def with_dim(adapter: Any) -> Callable[[int], Any]:
    """An ``adapter_for_dim`` that records the requested dimension on ``adapter.config`` and returns it."""

    def for_dim(embedding_dim: int) -> Any:
        adapter.config.embedding_dim = embedding_dim
        return adapter

    return for_dim
