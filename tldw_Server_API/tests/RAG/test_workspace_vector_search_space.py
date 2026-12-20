"""Scoped search must reproduce a configured embedding route without provider guessing."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable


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


def test_in_process_route_tracks_model_and_preprocessing_revisions() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    config = _config("huggingface:org/name")
    spec = SimpleNamespace(provider="huggingface", model_name_or_path="org/name", max_length=512)
    config["embedding_config"]["models"]["huggingface:org/name"] = spec
    original = resolve_vector_space(config, "huggingface", "org/name", 384)
    resized = resolve_vector_space(config, "huggingface", "org/name", 768)
    spec.max_length = 256
    truncated = resolve_vector_space(config, "huggingface", "org/name", 384)
    spec.revision = "next"
    changed = resolve_vector_space(config, "huggingface", "org/name", 384)
    assert len({s.space_fingerprint for s in (original, resized, truncated, changed)}) == 4


def test_qwen_preprocessing_changes_invalidate_space(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    model = "Qwen/Qwen3-Embedding-0.6B"
    config = _config(f"huggingface:{model}", provider="huggingface")
    prompts = {"qwen3_embeddings_instruction": "first", "qwen3_embeddings_mode": "auto"}
    monkeypatch.setattr(Embeddings_Create, "load_prompt", lambda section, key: prompts[key])
    original = resolve_vector_space(config, "huggingface", model, 1024)
    prompts["qwen3_embeddings_instruction"] = "second"
    changed = resolve_vector_space(config, "huggingface", model, 1024)
    prompts["qwen3_embeddings_mode"] = "query"
    assert len({original, changed, resolve_vector_space(config, "huggingface", model, 1024)}) == 3


def test_invalid_port_cannot_certify_a_destination() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    config = _config(provider="local_api", api_url="https://private:invalid/v1")
    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        resolve_vector_space(config, "local_api", "demo:v1", 3)


@pytest.mark.parametrize("dimensions", [True, 0, 4097, 1.5])
def test_invalid_dimension_is_unavailable(dimensions: Any) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    with pytest.raises(VectorSearchUnavailable):
        resolve_vector_space(_config("openai:demo", provider="openai"), "openai", "demo", dimensions)


@pytest.mark.parametrize(
    "key, fields, provider",
    [
        ("openai:demo", {"provider": "openai"}, "local_api"),
        ("local_api:demo", {"provider": "openai"}, "local_api"),
        ("demo", {}, "openai"),
        ("unknown:demo", {"provider": "unknown"}, "unknown"),
        ("local_api:demo", {"provider": "local_api"}, "local_api"),
        ("local_api:demo", {"provider": "local_api", "api_url": "not-an-endpoint"}, "local_api"),
        ("openai:demo", {"provider": "openai", "model_name_or_path": "other"}, "openai"),
        ("openai:demo", {"provider": "openai", "dimensions": 2}, "openai"),
        ("huggingface:demo", {"provider": "huggingface", "api_url": "https://private"}, "huggingface"),
    ],
)
def test_unknown_ambiguous_or_mismatched_routes_fail_closed(key: str, fields: dict[str, Any], provider: str) -> None:
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        resolve_vector_space(_config(key, **fields), provider, "demo", 3)


@pytest.mark.asyncio
async def test_scoped_openai_rejects_handle_route_drift_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.RAG.rag_service.hyde import _embed_texts_via_runtime

    runtime = AsyncMock(return_value=[[1.0]])
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", runtime)
    handle = SimpleNamespace(
        provider="openai", api_key="test-key", app_config={"openai_api": {"api_base_url": "https://private"}}
    )
    credentials = SimpleNamespace(resolve=AsyncMock(return_value=handle), mark_used=AsyncMock())
    config = _config("openai:demo", provider="openai")
    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        await _embed_texts_via_runtime(
            ["query"],
            config,
            model_id_override="openai:demo",
            credential_runtime=credentials,
            cache_scope_sensitive=True,
        )
    runtime.assert_not_awaited()
    credentials.mark_used.assert_not_awaited()
    handle.app_config = {}
    await _embed_texts_via_runtime(
        ["query"],
        config,
        model_id_override="openai:demo",
        credential_runtime=credentials,
        cache_scope_sensitive=True,
    )
    credentials.resolve.assert_awaited_with("openai", model="demo")
    assert runtime.await_args.kwargs["credentials"] is handle
    assert runtime.await_args.kwargs["cache_scope_sensitive"] is True
    credentials.mark_used.assert_awaited_once_with(handle)


@pytest.mark.asyncio
async def test_scoped_openai_pins_destination_during_credential_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.RAG.rag_service.hyde import _embed_texts_via_runtime

    runtime = AsyncMock(return_value=[[1.0]])
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", runtime)
    config = _config("openai:demo", provider="openai")
    config["openai_api"] = {"api_base_url": "https://approved.invalid/v1"}

    async def resolve(provider: str, *, model: str) -> SimpleNamespace:
        config["openai_api"]["api_base_url"] = "https://changed.invalid/v1"
        return SimpleNamespace(
            provider=provider, api_key="test-key", app_config={"openai_api": dict(config["openai_api"])}
        )

    credentials = SimpleNamespace(resolve=AsyncMock(side_effect=resolve), mark_used=AsyncMock())
    with pytest.raises(VectorSearchUnavailable, match="^media_vector_space_unavailable$"):
        await _embed_texts_via_runtime(
            ["query"],
            config,
            model_id_override="openai:demo",
            credential_runtime=credentials,
            cache_scope_sensitive=True,
        )
    credentials.resolve.assert_awaited_once_with("openai", model="demo")
    runtime.assert_not_called()
    credentials.mark_used.assert_not_awaited()
