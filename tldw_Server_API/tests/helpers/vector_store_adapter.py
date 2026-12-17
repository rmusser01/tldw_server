"""Install a fake vector store adapter where the vector stores endpoint obtains it (TASK-13950.231).

``vector_stores_openai._adapter_for_user`` resolves its adapter through ``VectorStoreFactory``, so a
test that wants a fake adapter patches the factory (a class every module shares) instead of the
endpoint's private helpers. The patch is process-wide for the test's lifetime: every caller of
``VectorStoreFactory.create_from_settings`` gets ``None`` and every ``create_adapter`` call gets the
fake, whatever the store type.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory


def install_adapter(monkeypatch: Any, adapter_for_dim: Callable[[int], Any]) -> None:
    """Make the endpoint's adapter lookup return ``adapter_for_dim(embedding_dim)``.

    Always pass a factory (``lambda _dim: fake`` or ``with_dim(fake)``), never the adapter itself:
    a ``MagicMock`` adapter is callable, so it would be called and its ``return_value`` used instead.
    """

    def create_adapter(config: Any, **_kwargs: Any) -> Any:
        return adapter_for_dim(int(config.embedding_dim))

    monkeypatch.setattr(VectorStoreFactory, "create_from_settings", lambda _settings, _user_id="0": None)
    monkeypatch.setattr(VectorStoreFactory, "create_adapter", create_adapter)


def with_dim(adapter: Any) -> Callable[[int], Any]:
    """An ``adapter_for_dim`` that records the requested dimension on ``adapter.config`` and returns it."""

    def for_dim(embedding_dim: int) -> Any:
        adapter.config.embedding_dim = embedding_dim
        return adapter

    return for_dim
