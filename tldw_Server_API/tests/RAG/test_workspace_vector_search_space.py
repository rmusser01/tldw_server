"""Scoped search must reproduce a configured embedding route without provider guessing."""

from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable

_LOCAL = {"provider": "local_api", "api_url": "http://localhost:9999/v1"}


def _config(key: str = "local_api:demo:v1", **fields: Any) -> dict[str, Any]:
    """Use a different default so implicit fallback cannot pass."""
    return {
        "embedding_config": {
            "default_model_id": "openai:other",
            "models": {key: fields, "openai:other": {"provider": "openai"}},
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sensitive, expected", [(True, True), (False, False)])
async def test_scoped_local_runtime_bypasses_memo_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, sensitive: bool, expected: bool
) -> None:
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.RAG.rag_service.hyde import _embed_texts_via_runtime

    runtime = AsyncMock(return_value=[[1.0]])
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", runtime)
    endpoint = "http://localhost:9999/v1"
    config = _config(provider="local_api", api_url=endpoint, api_key="test-key")
    kwargs = {"cache_scope_sensitive": True} if sensitive else {}
    await _embed_texts_via_runtime(["query"], config, model_id_override="local_api:demo:v1", **kwargs)
    runtime.assert_awaited_once_with(
        ["query"],
        "local_api",
        "local_api:demo:v1",
        api_url=endpoint,
        api_key="test-key",
        metadata=None,
        credentials=None,
        cache_scope_sensitive=expected,
    )


def test_route_preserves_tagged_model_and_binds_destination_without_key() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import model_override, resolve_vector_space

    config = _config(provider="local_api", api_url="http://localhost:9999/v1", api_key="test-key")
    spec = config["embedding_config"]["models"]["local_api:demo:v1"]
    space = resolve_vector_space(config, "local_api", "demo:v1", 3)
    assert model_override(space) == "local_api:demo:v1"
    assert (space.provider, space.model, space.dimensions) == ("local_api", "demo:v1", 3)
    assert "localhost" not in repr(space) and "test-key" not in repr(space)
    spec["api_key"] = "rotated"
    assert resolve_vector_space(config, "local_api", "demo:v1", 3) == space
    spec["api_url"] += "/new"
    assert resolve_vector_space(config, "local_api", "demo:v1", 3).space_fingerprint != space.space_fingerprint


def test_route_tracks_truncation_and_model_revision() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    config = _config("local_api:demo", **_LOCAL, max_length=512)
    spec = config["embedding_config"]["models"]["local_api:demo"]
    original = resolve_vector_space(config, "local_api", "demo", 384)
    resized = resolve_vector_space(config, "local_api", "demo", 768)
    spec["max_length"] = 256
    truncated = resolve_vector_space(config, "local_api", "demo", 384)
    spec["revision"] = "next"
    changed = resolve_vector_space(config, "local_api", "demo", 384)
    assert len({s.space_fingerprint for s in (original, resized, truncated, changed)}) == 4


def test_invalid_port_cannot_certify_a_destination() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    config = _config(provider="local_api", api_url="https://private:invalid/v1")
    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        resolve_vector_space(config, "local_api", "demo:v1", 3)


@pytest.mark.parametrize("provider", ["openai", "huggingface", "onnx"])
def test_only_the_provider_that_publishes_workspaces_can_be_searched(provider: str) -> None:
    """A complete, configured route is still refused, because no worker can write vectors for it."""
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    assert resolve_vector_space(_config("local_api:demo", **_LOCAL), "local_api", "demo", 3)
    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        resolve_vector_space(_config(f"{provider}:demo", provider=provider), provider, "demo", 3)


@pytest.mark.parametrize("dimensions", [True, 0, 4097, 1.5])
def test_invalid_dimension_is_unavailable(dimensions: Any) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    with pytest.raises(VectorSearchUnavailable):
        resolve_vector_space(_config("local_api:demo", **_LOCAL), "local_api", "demo", dimensions)


@pytest.mark.parametrize(
    "key, fields, provider",
    [
        ("openai:demo", {"provider": "openai"}, "local_api"),
        ("local_api:demo", {"provider": "openai"}, "local_api"),
        ("demo", {}, "local_api"),
        ("unknown:demo", {"provider": "unknown"}, "unknown"),
        ("local_api:demo", {"provider": "local_api"}, "local_api"),
        ("local_api:demo", {"provider": "local_api", "api_url": "not-an-endpoint"}, "local_api"),
        ("local_api:demo", {**_LOCAL, "model_name_or_path": "other"}, "local_api"),
        ("local_api:demo", {**_LOCAL, "dimensions": 2}, "local_api"),
    ],
)
def test_unknown_ambiguous_or_mismatched_routes_fail_closed(key: str, fields: dict[str, Any], provider: str) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        resolve_vector_space(_config(key, **fields), provider, "demo", 3)
