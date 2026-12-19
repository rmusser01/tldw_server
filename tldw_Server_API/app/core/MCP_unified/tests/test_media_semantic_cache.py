"""Isolation and lifecycle of search state in the MCP media module."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import media_module as media
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as rag

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def scope(user: int = 1, path: str = ":memory:") -> SimpleNamespace:
    return SimpleNamespace(user_id=user, db_paths={"media": path})


@pytest.fixture
def clock(monkeypatch):
    """Count comparisons of the frozen monotonic time against expiry deadlines."""
    state = SimpleNamespace(now=0.0, comparisons=0)

    class Instant(float):
        def __lt__(self, other):
            state.comparisons += 1
            return super().__lt__(other)

    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: Instant(state.now)))
    return state


@pytest_asyncio.fixture
async def module(monkeypatch, tmp_path, clock):
    def database(*, client_id, db_path):
        return SimpleNamespace(client_id=client_id, db_path_str=db_path, close_connection=Mock())

    monkeypatch.setattr(media, "create_media_database", database)
    monkeypatch.setattr(media.DatabasePaths, "get_media_db_path", lambda *_: tmp_path / "default.db")
    settings = {"user_db_cache_max_size": 2, "user_db_cache_ttl_seconds": 60, "cache_ttl": 30, "cache_max_size": 32}
    instance = media.MediaModule(ModuleConfig(name="media", settings=settings))
    await instance.on_initialize()
    yield instance
    await instance.on_shutdown()


@pytest.fixture
def searches(monkeypatch):
    """Use the real MediaDBRetriever and replace only its vector backend."""
    calls = []

    async def search(*, query_vector, k, **kwargs):
        calls.append((query_vector, k))
        return [
            SimpleNamespace(id=str(i), score=0.9, content="text", metadata={"media_id": str(i)})
            for i in range(1, k + 1)
        ]

    def initialize(retriever):
        retriever.vector_store = SimpleNamespace(_initialized=True, search=search)

    monkeypatch.setattr(rag.MediaDBRetriever, "_initialize_vector_store", initialize)
    return calls


async def test_overlapping_embeddings_share_provider_but_not_page_size(module, searches, monkeypatch):
    started = {q: asyncio.Event() for q in ("large", "small")}
    resume = asyncio.Event()
    providers = []

    async def embed(self, query, **kwargs):
        providers.append(self)
        started[query].set()
        await resume.wait()
        return [[1.0 if query == "large" else 2.0]]

    monkeypatch.setattr(rag.MediaDBRetriever, "_memoized_query_embedding", embed)
    monkeypatch.setitem(
        sys.modules,
        "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create",
        SimpleNamespace(get_embedding_config=lambda: {}),
    )
    async with asyncio.timeout(5):
        large = asyncio.create_task(module._search_media("large", "semantic", limit=20, context=scope()))
        await started["large"].wait()
        small = asyncio.create_task(module._search_media("small", "semantic", limit=1, context=scope()))
        await started["small"].wait()
        resume.set()
        results = await asyncio.gather(large, small)

    assert providers[0] is providers[1]  # nosec B101
    assert sorted(searches) == [([1.0], 20), ([2.0], 1)]  # nosec B101
    assert [result["count"] for result in results] == [20, 1]  # nosec B101
    assert providers[0].config.max_results == 20  # nosec B101


async def test_hybrid_precomputed_page_and_fts_fallback_keep_defaults(module, searches, monkeypatch):
    monkeypatch.setattr(module, "_keyword_search_head", lambda *a, **kw: ([], 0))
    page = await module._search_media("hybrid", "hybrid", limit=2, offset=3, context=scope(), query_vector=[1.0])
    assert [row["id"] for row in page["results"]] == [4, 5]  # nosec B101
    provider = module._get_semantic_retriever(module._open_media_db(scope()), scope())
    await provider._retrieve_vector("default", query_vector=[2.0])
    assert searches == [([1.0], 5), ([2.0], 20)]  # nosec B101

    provider.vector_store = None
    fallback = Mock(return_value=([], 0))
    monkeypatch.setattr(rag, "search_media", fallback)
    await module._search_media("fallback", "semantic", limit=4, offset=22, context=scope())
    assert fallback.call_args.kwargs["results_per_page"] == 26  # nosec B101
    assert provider.config.max_results == 20  # nosec B101


async def test_user_db_without_its_context_cannot_reuse_a_provider(module):
    db = module._open_media_db(scope())
    assert module._get_semantic_retriever(db, None) is None


async def test_db_eviction_retires_matching_provider_and_reopens(module, clock, monkeypatch):
    def create(**kwargs):
        return SimpleNamespace(media_db=kwargs["media_db"], close=Mock())

    monkeypatch.setattr(rag, "MediaDBRetriever", create)

    def lookup(user):
        db = module._open_media_db(scope(user))
        provider = module._get_semantic_retriever(db, scope(user))
        assert provider.media_db is db  # nosec B101
        return provider

    first = lookup(1)
    second = lookup(2)
    third = lookup(3)
    assert len(module._semantic_retrievers) == 2  # nosec B101
    first.close.assert_called_once()
    first.media_db.close_connection.assert_called_once()
    assert lookup(3) is third  # nosec B101
    assert lookup(1) is not first  # nosec B101
    second.close.assert_called_once()
    clock.now += 61
    assert lookup(3) is not third  # nosec B101
    third.close.assert_called_once()
    third.media_db.close_connection.assert_called_once()


async def test_failed_initialization_retires_with_db_even_during_cooldown(module, monkeypatch):
    recovered = Mock()
    constructor = Mock(side_effect=[RuntimeError("temporary"), recovered])
    monkeypatch.setattr(rag, "MediaDBRetriever", constructor)
    first = module._open_media_db(scope())
    assert module._get_semantic_retriever(first, scope()) is None  # nosec B101
    module._open_media_db(scope(2))
    module._open_media_db(scope(3))
    assert not module._semantic_retrievers  # nosec B101
    reopened = module._open_media_db(scope())
    assert module._get_semantic_retriever(first, scope()) is None  # nosec B101
    assert module._get_semantic_retriever(reopened, scope()) is recovered  # nosec B101
    assert constructor.call_args.kwargs["media_db"] is reopened  # nosec B101


async def test_module_db_retrievers_are_bounded_without_user_db_eviction(module, monkeypatch):
    monkeypatch.setattr(rag, "MediaDBRetriever", lambda **kwargs: Mock())
    first = module._get_semantic_retriever(module.db, scope())
    second = module._get_semantic_retriever(module.db, scope(2))
    assert module._get_semantic_retriever(module.db, scope()) is first  # nosec B101
    third = module._get_semantic_retriever(module.db, scope(3))
    second.close.assert_called_once()
    first.close.assert_not_called()
    await module.on_shutdown()
    first.close.assert_called_once()
    third.close.assert_called_once()
    second.close.assert_called_once()


@pytest.mark.parametrize("kind", ["semantic", "hybrid"])
async def test_initialization_failure_retries_same_query_without_storms(module, searches, clock, monkeypatch, kind):
    real = rag.MediaDBRetriever.__init__
    constructor = Mock(side_effect=[RuntimeError("temporary"), None])

    def create(self, **kwargs):
        constructor()
        real(self, **kwargs)

    monkeypatch.setattr(rag.MediaDBRetriever, "__init__", create)
    monkeypatch.setattr(module, "_keyword_search_head", lambda *a, **kw: ([], 0))

    async def run(query):
        return await module._search_media(query, kind, limit=1, context=scope(), query_vector=[1.0])

    for term in ("one", "two", "three"):
        assert not (await run(term))["count"]  # nosec B101
    constructor.assert_called_once()
    clock.now += 6
    assert (await run("one"))["count"] == 1  # nosec B101
    assert (await run("two"))["count"] == 1  # nosec B101
    assert constructor.call_count == 2  # nosec B101
    assert len(searches) == 2  # nosec B101


async def test_result_cache_bounds_and_linear_expiry_work(module, clock, monkeypatch):
    keyword = Mock(return_value=([], 0))
    monkeypatch.setattr(module, "_keyword_search", keyword)
    for index in range(1000):
        await module._search_media(str(index), context=scope())
    assert len(module._media_cache) == 32  # nosec B101
    assert 0 < clock.comparisons < 10_000  # nosec B101
    await module._search_media("968", context=scope())
    await module._search_media("new", context=scope())
    await module._search_media("968", context=scope())
    await module._search_media("969", context=scope())
    assert keyword.call_count == 1002  # nosec B101


async def test_cache_identity_expiration_and_mutation(module, searches, clock):
    async def run(ctx=scope(), vector=1.0, namespace="index"):
        return await module._search_media(
            "cached", "semantic", context=ctx, query_vector=[vector], index_namespace=namespace
        )

    await run()
    await run()
    await run(vector=2.0)
    await run(namespace="other")
    await run(ctx=scope(2))
    await run(ctx=scope(path=":memory:other"))
    assert len(searches) == 5  # nosec B101
    module._clear_media_cache(1, dbi=module._open_media_db(scope()))
    await run()
    await run(ctx=scope(2))
    await run(ctx=scope(path=":memory:other"))
    assert len(searches) == 7  # nosec B101
    clock.now += 30
    await run()
    assert len(searches) == 8  # nosec B101


async def test_pre_mutation_search_cannot_repopulate_cache(module, monkeypatch):
    started = asyncio.Event()
    resume = asyncio.Event()
    calls = 0

    async def search(*args, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        await resume.wait()
        return []

    monkeypatch.setattr(module, "_get_semantic_retriever", lambda *_: SimpleNamespace(_retrieve_vector=search))
    async with asyncio.timeout(5):
        task = asyncio.create_task(module._search_media("cached", "semantic", context=scope()))
        await started.wait()
        module._clear_media_cache(1)
        resume.set()
        await task
    await module._search_media("cached", "semantic", context=scope())
    assert calls == 2  # nosec B101
