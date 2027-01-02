import pytest

from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import (
    collect_cache_namespaces,
    invalidate_rag_caches,
)

pytestmark = pytest.mark.unit


def test_collect_cache_namespaces_includes_user_id_username_and_explicit_namespaces() -> None:
    namespaces = collect_cache_namespaces(
        type("User", (), {"id": 4, "username": "alice"})(),
        namespaces=[" tenant-a "],
    )

    assert namespaces == {"4", "alice", "tenant-a"}


def test_invalidate_rag_caches_clears_shared_and_agentic_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_calls: list[tuple[str | None, ...]] = []
    agentic_calls: list[str] = []

    def _clear_shared_caches(*, namespace: str | None = None) -> int:
        clear_calls.append((namespace,))
        return 1

    def _invalidate_intra_doc_vectors(media_id: str) -> int:
        agentic_calls.append(media_id)
        return 1

    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.semantic_cache.clear_shared_caches",
        _clear_shared_caches,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.agentic_chunker.invalidate_intra_doc_vectors",
        _invalidate_intra_doc_vectors,
    )

    invalidate_rag_caches(
        type("User", (), {"id": 4, "username": "alice"})(),
        namespaces=["tenant-a"],
        media_id=99,
    )

    assert len(clear_calls) == 3
    assert {namespace for (namespace,) in clear_calls} == {"4", "alice", "tenant-a"}
    assert agentic_calls == ["99"]


def test_invalidate_uses_canonical_owner_even_without_legacy_aliases(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache

    owners = []
    cleared = []
    monkeypatch.setattr(semantic_cache, "clear_owner_caches", owners.append)
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: cleared.append(namespace))
    invalidate_rag_caches(type("User", (), {"id_int": 42})())
    assert owners == ["42"]
    assert cleared == []


@pytest.mark.parametrize("aliases", [None, [], ["  "]])
def test_background_owner_without_aliases_never_clears_all(
    monkeypatch: pytest.MonkeyPatch, aliases: list[str] | None
) -> None:
    """Missing legacy aliases must not expand the scope of a worker request."""
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache

    owners: list[str] = []
    cleared: list[str | None] = []
    monkeypatch.setattr(semantic_cache, "clear_owner_caches", owners.append)
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: cleared.append(namespace))
    invalidate_rag_caches(None, owner_user_id=42, namespaces=aliases)
    assert owners == ["42"]
    assert cleared == []


def test_worker_alias_cannot_address_another_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    """A legacy alias is not proof of ownership of a complete pipeline namespace."""
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache
    from tldw_Server_API.app.core.RAG.rag_service.cache_identity import cache_identity_digest

    other = cache_identity_digest({"kind": "user", "id": "43"})
    partition = f"owner:{other}|workspace:{'a' * 20}|retrieval:{'b' * 20}"
    owners: list[str] = []
    cleared: list[str | None] = []
    monkeypatch.setattr(semantic_cache, "clear_owner_caches", owners.append)
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: cleared.append(namespace))
    invalidate_rag_caches(None, owner_user_id=42, namespaces=["42", partition])
    assert owners == ["42"]
    assert cleared == ["42"]


def test_unscoped_clear_still_reaches_global_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The unscoped maintenance call still clears the registry."""
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache

    cleared: list[str | None] = []
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: cleared.append(namespace))
    invalidate_rag_caches(None)
    assert cleared == [None]


def test_invalidate_uses_explicit_owner_user_id_with_multiple_namespaces(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache

    owners = []
    cleared = []
    monkeypatch.setattr(semantic_cache, "clear_owner_caches", owners.append)
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: cleared.append(namespace))
    invalidate_rag_caches(
        None,
        namespaces=["alice", "42"],
        owner_user_id="42",
    )
    assert owners == ["42"]
    assert cleared == ["42", "alice"]


@pytest.mark.asyncio
async def test_reprocess_generate_embeddings_passes_explicit_owner_user_id(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints.media import reprocess as reprocess_mod

    invalidate_calls = []

    async def _fake_generate_embeddings_for_media(**_kwargs):
        return {"status": "success"}

    async def _fake_mark_complete(**_kwargs):
        return None

    monkeypatch.setattr(
        reprocess_mod._media_embeddings,
        "generate_embeddings_for_media",
        _fake_generate_embeddings_for_media,
    )
    monkeypatch.setattr(
        reprocess_mod,
        "_mark_embeddings_complete_with_retry",
        _fake_mark_complete,
    )
    monkeypatch.setattr(
        reprocess_mod._rag_cache,
        "invalidate_rag_caches",
        lambda current_user, **kwargs: invalidate_calls.append((current_user, kwargs)),
    )

    request = SimpleNamespace(
        chunk_size=500,
        chunk_overlap=50,
        embedding_model="text-embedding-3-small",
        embedding_provider="openai",
    )
    await reprocess_mod._generate_embeddings(
        media_id=77,
        media_payload={"content": "hello"},
        request=request,
        user_id="42",
        db=SimpleNamespace(),
        cache_namespaces=["alice", "42"],
        media_generation=1,
    )

    assert invalidate_calls == [
        (None, {"namespaces": ["alice", "42"], "media_id": 77, "owner_user_id": "42"})
    ]


def test_reprocess_cache_wrapper_forwards_owner_with_multiple_namespaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Background reprocessing has no request user and can have multiple cache aliases."""
    from tldw_Server_API.app.api.v1.utils import rag_cache
    from tldw_Server_API.app.core.RAG.rag_service import semantic_cache

    owners: list[str] = []
    aliases: list[str] = []
    monkeypatch.setattr(semantic_cache, "clear_owner_caches", owners.append)
    monkeypatch.setattr(semantic_cache, "clear_shared_caches", lambda namespace: aliases.append(namespace))

    rag_cache.invalidate_rag_caches(None, namespaces=["alice", "42"], owner_user_id=42)

    assert owners == ["42"]
    assert sorted(aliases) == ["42", "alice"]
