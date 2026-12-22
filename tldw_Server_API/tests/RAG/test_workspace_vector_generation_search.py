"""Generation-bound retrieval against persistent owner Chroma storage."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProvenance
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as retrieval
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def media(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setitem(config.settings, "HYDE_ENABLED", False)
    storage = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    store = ChromaDBAdapter(VectorStoreConfig(VectorStoreType.CHROMADB, {}, 2, user_id="43"))
    monkeypatch.setattr(store, "_embedding_config", lambda: storage)
    await store.initialize()
    monkeypatch.setattr(retrieval, "create_from_settings_for_user", lambda *_: store)
    # These vectors have no Media rows. The delivery test covers edited sources against both databases.
    monkeypatch.setattr(journal, "proofs_match_sources", lambda *_: True)
    retriever = retrieval.MediaDBRetriever(None, user_id="43", media_db=object())
    retriever.config.workspace_vector_scope = True
    monkeypatch.setattr(retrieval, "_embed_texts_via_runtime", AsyncMock(return_value=[[1.0, 0.0]]))
    models = {
        f"local_api:{name}": {"provider": "local_api", "api_url": "http://localhost:9999/v1"}
        for name in ("alpha", "beta")
    }
    runtime = {"embedding_config": {"models": models, "default_model_id": "local_api:beta"}}
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: runtime)
    retrieval.clear_query_embedding_cache()
    try:
        yield retriever
    finally:
        retrieval.clear_query_embedding_cache()
        store.manager.close()
        await store.close()


def embed_ordinarily(media, *ids):
    """Index the way ingestion does: a complete Media generation without workspace provenance."""
    for generation, mid in enumerate(ids, 1):
        media.vector_store.manager.publish_media_vectors(
            mid, generation, texts=[f"ordinary {mid}"], embeddings=[[1.0, 0.0]],
            metadatas=[{"media_id": str(mid), "kind": "chunk"}], model="fixture",
        )


async def test_ordinary_vectors_miss_in_an_enabled_workspace_but_hybrid_keeps_text(media, monkeypatch):
    embed_ordinarily(media, 1)
    text = retrieval.Document(id="text", content="lexical", source=retrieval.DataSource.MEDIA_DB, score=1, metadata={})
    lexical = AsyncMock(return_value=[text])
    monkeypatch.setattr(media, "_retrieve_fts", lexical)
    assert await media._retrieve_vector("lexical", allowed_media_ids=[1]) == []
    lexical.assert_not_awaited()
    docs = await media.retrieve_hybrid("lexical", allowed_media_ids=[1])
    assert docs == [text]
    assert docs[0].metadata["retrieval_mode"] == "fts"
    lexical.assert_awaited_once()
    retrieval._embed_texts_via_runtime.assert_not_awaited()


@pytest.mark.parametrize(("enabled", "workspace"), [(False, False), (False, True), (True, False)])
async def test_chosen_documents_find_ordinary_vectors_outside_an_enabled_workspace(
    media, monkeypatch, enabled, workspace,
):
    """Search over chosen documents needs no workspace proof, and stays inside the choice."""
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", str(enabled))
    media.config.workspace_vector_scope = workspace
    embed_ordinarily(media, 1, 2, 3)
    monkeypatch.setattr(media, "_retrieve_fts", AsyncMock(return_value=[]))

    async def found(search, *ids):
        return {doc.content for doc in await search("query", allowed_media_ids=list(ids))}

    for search in (media._retrieve_vector, media.retrieve_hybrid):
        assert await found(search, 1) == {"ordinary 1"}
        assert await found(search, 1, 2) == {"ordinary 1", "ordinary 2"}
        # Not in this owner's library.
        assert await found(search, 99) == set()
    docs = await media._retrieve_vector("query", allowed_media_ids=[1])
    assert "retrieval_mode" not in docs[0].metadata


async def test_missing_store_still_falls_back_to_text_when_disabled(media, monkeypatch):
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "false")
    media.vector_store = None
    text = retrieval.Document(id="text", content="lexical", metadata={})
    monkeypatch.setattr(media, "_retrieve_fts", AsyncMock(return_value=[text]))
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == [text]


def publish(media, generation, *, mid=1, model="alpha", kind="chunk"):
    """Write a real journal proof, without contacting a provider."""
    from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space

    space = resolve_vector_space(Embeddings_Create.get_embedding_config(), "local_api", model, 2)
    reserved = journal.reserve_media_generation("43", media.vector_store._embedding_config())
    assert reserved == generation
    journal.replace_media_vectors(
        media.vector_store.manager,
        mid,
        generation,
        texts=[f"{mid}-{generation}"],
        embeddings=[[1.0, 0.0]],
        model=model,
        metadatas=[
            {
                "media_id": str(mid),
                "kind": kind,
                "chunk_index": 0,
                "chunk_id": "42",
                "embedding_provider": space.provider,
                "embedding_model": model,
            }
        ],
        provenance=VectorProvenance(
            f"source-{mid}", "rev", space.space_fingerprint, f"job-{generation}", 5, ("42",), space.provider
        ),
    )


async def test_equal_width_model_swap_during_embedding_discards_query(media):
    publish(media, 1)

    async def paused(*args, **kwargs):
        await asyncio.wait_for(asyncio.to_thread(publish, media, 2, model="beta"), timeout=10)
        return [[1.0, 0.0]]

    retrieval._embed_texts_via_runtime.side_effect = paused
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == []
    retrieval._embed_texts_via_runtime.assert_awaited_once()


async def test_selected_space_ignores_sibling_but_rejects_mixed_or_partial_selection(media):
    publish(media, 1)
    publish(media, 2, mid=2, model="beta")
    media.config.vector_selection = retrieval.VectorSelection()
    assert await media._retrieve_vector("mixed", allowed_media_ids=["2", 1, 2]) == []
    assert media.config.vector_selection.diagnostic == {"code": "media_vector_space_mixed", "media_ids": [1, 2]}
    media.config.vector_selection = None
    assert await media._retrieve_vector("partial", allowed_media_ids=[1, 3]) == []
    retrieval._embed_texts_via_runtime.assert_not_awaited()
    docs = await media._retrieve_vector("selected", allowed_media_ids=["1", 1])
    assert [doc.content for doc in docs] == ["1-1"]
    kwargs = retrieval._embed_texts_via_runtime.await_args.kwargs
    assert kwargs["model_id_override"] == "local_api:alpha"
    assert kwargs["cache_scope_sensitive"] is True


async def test_rejects_invalid_scope_and_unbound_vectors_before_embedding(media):
    publish(media, 1)
    for ids in ([], [True], [1.1], [1, "invalid"], [1, 0], [1, -1], "1"):
        assert await media._retrieve_vector("query", allowed_media_ids=ids) == []
    assert await media._retrieve_vector("query", allowed_media_ids=[1], query_vector=[1.0, 0.0]) == []
    media.config.workspace_vector_scope = True
    for namespace in ("*", ["user_43_media_embeddings"], "user_42_media_embeddings"):
        assert await media._retrieve_vector("query", allowed_media_ids=[1], index_namespace=namespace) == []
    assert await media._retrieve_vector("query") == []
    retrieval._embed_texts_via_runtime.assert_not_awaited()


async def test_memo_tracks_selection_and_replacement_even_without_cache_invalidation(media, monkeypatch):
    monkeypatch.setattr(provider_runtime, "_refuse_admin_denied_provider", lambda *_: None)
    monkeypatch.setattr(journal, "_invalidate", lambda *_: None)
    publish(media, 1)
    publish(media, 2, mid=2)
    for ids in ([1, 2], ["2", 1, 2], [1]):
        assert await media._retrieve_vector("query", allowed_media_ids=ids)
    assert retrieval._embed_texts_via_runtime.await_count == 2
    publish(media, 3)
    docs = await media._retrieve_vector("query", allowed_media_ids=[1])
    assert [doc.content for doc in docs] == ["1-3"]
    assert retrieval._embed_texts_via_runtime.await_count == 3


async def test_memo_rechecks_policy_and_bypasses_cache_for_caller_credentials(media, monkeypatch):
    publish(media, 1)
    assert await media._retrieve_vector("query", allowed_media_ids=[1])

    def denied(*args):
        raise provider_runtime._EmbeddingsRequestRefused("disabled")

    monkeypatch.setattr(provider_runtime, "_refuse_admin_denied_provider", denied)
    with pytest.raises(provider_runtime._EmbeddingsRequestRefused):
        await media._retrieve_vector("query", allowed_media_ids=[1])
    media.credential_runtime = object()
    retrieval._embed_texts_via_runtime.side_effect = retrieval.ChatAuthenticationError("denied", provider="local_api")
    with pytest.raises(retrieval.ChatAuthenticationError):
        await media._retrieve_vector("query", allowed_media_ids=[1])


async def test_unavailable_workspace_store_never_returns_lexical_as_vector(media, monkeypatch):
    media.vector_store = None
    media.config.workspace_vector_scope = True
    lexical = AsyncMock(
        return_value=[
            retrieval.Document(id="1", content="lexical", source=retrieval.DataSource.MEDIA_DB, score=1, metadata={}),
            retrieval.Document(
                id="2",
                content="transient",
                source=retrieval.DataSource.MEDIA_DB,
                score=1,
                metadata={"retrieval_mode": "late_chunk"},
            ),
        ]
    )
    monkeypatch.setattr(media, "_retrieve_fts", lexical)
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == []
    lexical.assert_not_awaited()
    docs = await media.retrieve_hybrid("query", allowed_media_ids=[1, 2])
    assert [doc.metadata["retrieval_mode"] for doc in docs] == ["fts", "late_chunk"]


@pytest.mark.parametrize("change", ["replace", "twice", "delete", "fallback"])
async def test_change_between_reads_discards_entire_pass_and_retries_only_once(media, monkeypatch, change):
    monkeypatch.setitem(config.settings, "HYDE_ENABLED", True)
    monkeypatch.setitem(config.settings, "HYDE_ONLY_IF_NEEDED", False)
    publish(media, 1, kind="legacy" if change == "fallback" else "chunk")
    search = media.vector_store.search
    reads = []

    async def interleave(**kwargs):
        reads.append(kwargs["filter"])
        if len(reads) == 2:
            if change == "delete":
                journal.delete_media_generation(media.vector_store.manager, 1)
            else:
                publish(media, 2)
        elif change == "twice" and len(reads) == 4:
            publish(media, 3)
        return await search(**kwargs)

    monkeypatch.setattr(media.vector_store, "search", interleave)
    docs = await media._retrieve_vector("query", allowed_media_ids=[1])
    assert [doc.content for doc in docs] == (["1-2"] if change in ("replace", "fallback") else [])
    if change != "delete":
        assert len(reads) == 4
        assert reads[0] == reads[2]
    retrieval._embed_texts_via_runtime.assert_awaited_once()


@pytest.mark.parametrize("when", ["before", "during"])
async def test_effective_route_must_match_before_and_after_embedding(media, monkeypatch, when):
    publish(media, 1)
    monkeypatch.setattr(provider_runtime, "_refuse_admin_denied_provider", lambda *_: None)
    spec = Embeddings_Create.get_embedding_config()["embedding_config"]["models"]["local_api:alpha"]
    original = spec["api_url"]

    async def rotate(*args, **kwargs):
        spec["api_url"] += "/changed"
        return [[1.0, 0.0]]

    if when == "before":
        await rotate()
    retrieval._embed_texts_via_runtime.side_effect = rotate
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == []
    assert retrieval._embed_texts_via_runtime.await_count == int(when == "during")

    # A vector discarded for route drift must not seed the restored route's memo.
    spec["api_url"] = original
    retrieval._embed_texts_via_runtime.side_effect = None
    assert await media._retrieve_vector("query", allowed_media_ids=[1])
    assert retrieval._embed_texts_via_runtime.await_count == 1 + int(when == "during")


async def test_retry_rechecks_route_after_refreshing_the_snapshot(media, monkeypatch):
    publish(media, 1)
    search = media.vector_store.search

    async def change_before_read(**kwargs):
        monkeypatch.setattr(media.vector_store, "search", search)
        publish(media, 2)
        spec = Embeddings_Create.get_embedding_config()["embedding_config"]["models"]["local_api:alpha"]
        spec["api_url"] += "/changed"
        return await search(**kwargs)

    monkeypatch.setattr(media.vector_store, "search", change_before_read)
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == []
    retrieval._embed_texts_via_runtime.assert_awaited_once()


@pytest.mark.parametrize("empty_first", [True, False])
async def test_variant_config_shares_first_successful_selection_even_for_no_hits(media, empty_first):
    publish(media, 1)
    media.config.vector_selection = retrieval.VectorSelection()
    docs = await media._retrieve_vector("first", media_type="absent" if empty_first else None, allowed_media_ids=[1])
    assert bool(docs) is not empty_first
    media.config = replace(media.config)
    assert await media._retrieve_vector("variant", allowed_media_ids=[1])
    publish(media, 2)
    assert await media._retrieve_vector("later", allowed_media_ids=[1]) == []
    assert retrieval._embed_texts_via_runtime.await_count == 2


async def test_variant_cannot_return_old_hit_after_another_variant_pins_new_snapshot(media, monkeypatch):
    publish(media, 1)
    media.config.vector_selection = retrieval.VectorSelection()
    search = media.vector_store.search

    async def finish_other_variant(**kwargs):
        old = await search(**kwargs)
        monkeypatch.setattr(media.vector_store, "search", search)
        publish(media, 2)
        newer = await media._retrieve_vector("second", allowed_media_ids=[1])
        assert [doc.content for doc in newer] == ["1-2"]
        return old

    monkeypatch.setattr(media.vector_store, "search", finish_other_variant)
    assert await media._retrieve_vector("first", allowed_media_ids=[1]) == []


@pytest.mark.parametrize("change", ["replace", "delete", "route", "store"])
async def test_invalidation_removes_earlier_vector_clones_and_blocks_future_passes(media, change):
    publish(media, 1)
    selection = media.config.vector_selection = retrieval.VectorSelection()
    first = await media._retrieve_vector("baseline", allowed_media_ids=[1])
    assert first[0].metadata["retrieval_mode"] == "vector"
    clone = replace(first[0], metadata=dict(first[0].metadata))
    note = replace(clone, source=retrieval.DataSource.NOTES, content="independent")
    assert len(selection.filter_documents([clone, note])) == 2

    store = media.vector_store
    spec = Embeddings_Create.get_embedding_config()["embedding_config"]["models"]["local_api:alpha"]
    endpoint = spec["api_url"]
    if change == "replace":
        publish(media, 2)
    elif change == "delete":
        journal.delete_media_generation(store.manager, 1)
    elif change == "route":
        spec["api_url"] += "/changed"
    else:
        media.vector_store = None

    assert await media._retrieve_vector("variant", allowed_media_ids=[1]) == []
    assert selection.invalidated
    assert selection.diagnostic == {"code": "media_vector_selection_changed", "media_ids": [1]}
    assert [doc.content for doc in selection.filter_documents([clone, note])] == ["independent"]
    spec["api_url"] = endpoint
    media.vector_store = store
    assert await media._retrieve_vector("later", allowed_media_ids=[1]) == []
    retrieval._embed_texts_via_runtime.assert_awaited_once()


async def test_hybrid_invalidation_keeps_text_and_removes_vector_score(media, monkeypatch):
    publish(media, 1)
    publish(media, 2, mid=2)
    selection = media.config.vector_selection = retrieval.VectorSelection()
    text = retrieval.Document(id="1", content="text match", metadata={})
    monkeypatch.setattr(media, "_retrieve_fts", AsyncMock(return_value=[text]))
    docs = await media.retrieve_hybrid("baseline", allowed_media_ids=[1, 2], alpha=0.7)
    assert {doc.metadata["retrieval_mode"] for doc in docs} == {"fts", "vector"}
    assert text.score > 0.3 / 61
    clones = [replace(doc, metadata=dict(doc.metadata)) for doc in docs]
    journal.delete_media_generation(media.vector_store.manager, 2)
    assert await media._retrieve_vector("hypothesis", allowed_media_ids=[1, 2]) == []
    kept = selection.filter_documents(clones)
    assert [doc.content for doc in kept] == ["text match"]
    assert kept[0].score == pytest.approx(0.3 / 61)


async def test_private_snapshot_error_is_not_a_diagnostic(media, monkeypatch):
    selection = media.config.vector_selection = retrieval.VectorSelection()
    monkeypatch.setattr(
        media.vector_store,
        "vector_search_snapshot",
        AsyncMock(side_effect=retrieval.VectorSearchUnavailable("media_vector_space_mixed: private data")),
    )
    assert await media._retrieve_vector("query", allowed_media_ids=[1]) == []
    assert selection.diagnostic is None
    assert not selection.invalidated
