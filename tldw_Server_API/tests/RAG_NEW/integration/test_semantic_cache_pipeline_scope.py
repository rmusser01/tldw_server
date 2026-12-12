"""Exercise the pipeline registry across authenticated requests and real mutations."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints.media.item import delete_media_item
from tldw_Server_API.app.api.v1.utils import rag_cache
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.RAG.rag_service import advanced_cache, semantic_cache
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def requests(monkeypatch, tmp_path):
    monkeypatch.setattr(semantic_cache, "_SHARED_CACHES", {})
    monkeypatch.setattr(semantic_cache, "_DEFAULT_CACHE_DIR", tmp_path)
    monkeypatch.setattr(advanced_cache, "_shared_semantic_cache", None)
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    retrieved = []
    generated = []

    class Retriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {DataSource.MEDIA_DB: self}

        async def retrieve_from_plan(self, plan, **kwargs):
            owner = get_scope().user_id
            retrieved.append(owner)
            return [
                Document(
                    id=str(owner),
                    content=f"Evidence for {owner}",
                    metadata={},
                    source=DataSource.MEDIA_DB,
                    score=0.95,
                )
            ]

    class Generator:
        def __init__(self, *, model, **kwargs):
            self.model = model

        async def generate(self, **kwargs):
            generated.append((self.model, kwargs.get("prompt_template")))
            return {"answer": f"Answer from {self.model}"}

    monkeypatch.setattr(up, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(up, "AnswerGenerator", Generator)

    async def search(owner, *, batch=False, **overrides):
        options = {
            "user_id": str(owner),
            "workspace_id": "shared",
            "index_namespace": "same-corpus",
            "sources": ["media_db"],
            "media_db_path": str(tmp_path / "media.sqlite"),
            "credential_runtime": SimpleNamespace(_user_id=owner),
            "enable_cache": True,
            "adaptive_cache": False,
            "enable_generation": False,
            "enable_security_filter": False,
            "enable_reranking": False,
            "search_mode": "hybrid",
        }
        options.update(overrides)
        with scoped_context(user_id=owner):
            if batch:
                return (await up.unified_batch_pipeline(queries=["shared query"], **options))[0]
            return await up.unified_rag_pipeline(query="shared query", **options)

    return SimpleNamespace(search=search, retrieved=retrieved, generated=generated)


async def test_media_mutation_evicts_only_its_owner_in_all_workspaces(requests, monkeypatch):
    for owner in (7, 70):
        for workspace in (None, "shared"):
            first = await requests.search(owner, workspace_id=workspace)
            again = await requests.search(owner, workspace_id=workspace)
            assert not first.cache_hit and again.cache_hit
            assert again.documents[0]["content"] == f"Evidence for {owner}"

    monkeypatch.setattr(rag_cache, "delete_media_vectors", AsyncMock())
    db = SimpleNamespace(
        get_media_by_id=lambda media_id, **kwargs: {"id": media_id},
        mark_as_trash=lambda media_id: True,
    )
    response = await delete_media_item(5, db=db, current_user=SimpleNamespace(id=7, username="70"))
    assert response.status_code == 204
    for workspace in (None, "shared"):
        assert not (await requests.search(7, workspace_id=workspace)).cache_hit
        assert (await requests.search(70, workspace_id=workspace)).cache_hit


async def test_workspace_named_global_is_distinct_from_unscoped(requests):
    await requests.search(7, workspace_id=None)
    assert not (await requests.search(7, workspace_id="global")).cache_hit


@pytest.mark.parametrize("batch", [False, True])
async def test_resolved_retrieval_parameters_partition_cache(requests, batch):
    for settings in ({"hybrid_alpha": 0.3}, {"hybrid_alpha": 0.9}, {"search_mode": "fts"}, {"top_k": 3}):
        first = await requests.search(7, batch=batch, **settings)
        second = await requests.search(7, batch=batch, **settings)
        assert not first.cache_hit and second.cache_hit
    assert requests.retrieved == [7] * 4


async def test_batch_and_standard_share_only_evidence_and_generate_as_requested(requests):
    first = await requests.search(7)
    assert not first.cache_hit and first.generated_answer is None
    for batch, model, prompt in [(True, "first", "short"), (False, "second", "long")]:
        answer = await requests.search(
            7, batch=batch, enable_generation=True, generation_model=model, generation_prompt=prompt
        )
        assert answer.generated_answer == f"Answer from {model}"
        assert answer.cache_hit
    final = await requests.search(7, batch=True)
    assert final.cache_hit and final.generated_answer is None
    assert requests.generated == [("first", "short"), ("second", "long")]
    assert requests.retrieved == [7]


async def test_persisted_partitions_do_not_revive_after_owner_invalidation(requests):
    for owner in (7, 70):
        await requests.search(owner)
    for cache in semantic_cache._SHARED_CACHES.values():
        cache.save()
    semantic_cache._SHARED_CACHES.clear()
    rag_cache.invalidate_rag_caches(SimpleNamespace(id=7, username="user7"))
    assert not (await requests.search(7)).cache_hit
    assert (await requests.search(70)).cache_hit


async def test_background_mutation_invalidates_only_the_explicit_owner(requests):
    for owner in (7, 70):
        await requests.search(owner)
    rag_cache.invalidate_rag_caches(None, namespaces=["7"], media_id=5)
    assert not (await requests.search(7)).cache_hit
    assert (await requests.search(70)).cache_hit


async def test_admin_clear_removes_only_managed_pipeline_snapshots(requests, tmp_path):
    unrelated = tmp_path / "semantic_cache_v2_not_a_partition.json"
    unrelated.write_text("unrelated")
    await requests.search(7)
    for cache in semantic_cache._SHARED_CACHES.values():
        cache.save()
    semantic_cache._SHARED_CACHES.clear()
    semantic_cache.clear_shared_caches()
    assert not (await requests.search(7)).cache_hit
    assert unrelated.read_text() == "unrelated"
