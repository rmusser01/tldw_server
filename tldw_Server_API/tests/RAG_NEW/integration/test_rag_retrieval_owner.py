"""Tenant scope at the authenticated convenience and live recipe retrieval boundaries."""

from __future__ import annotations

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints import rag_unified as routes
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_single_user_instance
from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as live
from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_tuning_execution import build_unified_rag_request
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, unified_pipeline
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import resolve_rag_request
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.integration


def _request():
    return Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""})


@pytest.fixture
def single_user_fixed_id(monkeypatch):
    monkeypatch.setattr(get_settings(), "SINGLE_USER_FIXED_ID", 42)
    return 42


@pytest.mark.asyncio
async def test_ablation_and_advanced_bind_each_concurrent_owner(monkeypatch, single_user_fixed_id, tmp_path):
    standard_calls = []
    agentic_calls = []
    agentic_contracts = []
    run_agentic = agentic_chunker.agentic_rag_pipeline

    async def standard(config):
        standard_calls.append((config.scope.user_id, config.runtime.media_db_path, config.runtime.character_db_path))
        return unified_pipeline.UnifiedSearchResult(documents=[], query=config.request.query)

    async def agentic(**kwargs):
        resolved = kwargs.get("resolved_request")
        agentic_contracts.append(
            (getattr(resolved, "user_id", None), getattr(resolved, "feedback_user_id", None), "user_id" in kwargs)
        )
        return await run_agentic(**kwargs)

    class Retriever:
        def __init__(self, paths, *, user_id, **kwargs):
            self.paths = paths
            self.owner = user_id

        async def retrieve_from_plan(self, plan, **kwargs):
            agentic_calls.append((self.owner, self.paths, plan.collection_names["media_db"]))
            return []

    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", standard)
    monkeypatch.setattr(agentic_chunker, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(agentic_chunker, "agentic_rag_pipeline", agentic)

    async def run(current_user):
        owner = current_user.id_str
        media = SimpleNamespace(db_path=str(tmp_path / owner / "media.db"))
        notes = SimpleNamespace(db_path=str(tmp_path / owner / "notes.db"))
        await routes.advanced_search_endpoint(_request(), "same query", False, False, current_user, media, notes)
        response = await routes.rag_ablate(
            _request(),
            routes.AblationRequest(query="same query", search_mode="vector", with_answer=False),
            current_user,
            media,
            notes,
        )
        assert [item["label"] for item in response["summary"]] == ["baseline", "+rerank", "agentic", "agentic_strict"]
        return (owner, media.db_path, notes.db_path)

    owners = await asyncio.gather(run(get_single_user_instance()), run(User(id=73, username="reader")))
    assert Counter(agentic_contracts) == Counter({(owner, owner, False): 2 for owner, _, _ in owners})
    for owner, media_path, notes_path in owners:
        assert standard_calls.count((owner, media_path, notes_path)) == 3
        assert [
            (paths["media_db"], paths["notes_db"], collection)
            for uid, paths, collection in agentic_calls
            if uid == owner
        ] == [(media_path, notes_path, f"user_{owner}_media_embeddings")] * 2


@pytest.mark.asyncio
async def test_agentic_search_builds_storage_plan_from_principal(monkeypatch):
    observed = []

    async def capture(*, resolved_request, retrieval_plan, **kwargs):
        observed.append((resolved_request.user_id, resolved_request.feedback_user_id, retrieval_plan))
        return unified_pipeline.UnifiedSearchResult(documents=[], query=resolved_request.query)

    monkeypatch.setattr(agentic_chunker, "agentic_rag_pipeline", capture)
    search = routes.UnifiedRAGRequest(
        query="same query",
        strategy="agentic",
        user_id="legacy-label",
        feedback_user_id="feedback-label",
        index_namespace="approved-index",
        enable_generation=False,
    )
    await routes.unified_search_endpoint(
        _request(),
        search,
        BackgroundTasks(),
        User(id=42, username="reader"),
        None,
        None,
        None,
        None,
    )
    ((owner, feedback, plan),) = observed
    assert owner == "42"
    assert feedback == "feedback-label"
    assert plan.collection_names["media_db"] == "user_42_media_embeddings"
    assert plan.index_namespace == "approved-index"


@pytest.mark.parametrize("strategy", ["standard", "agentic"])
def test_standard_request_bundle_binds_authenticated_owner_for_both_strategies(strategy):
    search = routes.UnifiedRAGRequest(
        query="same query",
        strategy=strategy,
        user_id="73",
        feedback_user_id="feedback-label",
        index_namespace="approved-index",
        enable_generation=False,
    )
    bundle = routes._build_standard_request_bundle(
        search,
        current_user=User(id=42, username="reader"),
        db_paths={"media_db": None, "chacha_db": None, "prompts_db": None},
        media_db=None,
        chacha_db=None,
    )
    assert bundle.resolved_request.user_id == "42"
    assert bundle.resolved_request.feedback_user_id == "feedback-label"
    assert bundle.retrieval_plan.collection_names["media_db"] == "user_42_media_embeddings"
    assert bundle.retrieval_plan.index_namespace == "approved-index"


@pytest.mark.parametrize("endpoint", ["advanced", "ablate"])
@pytest.mark.asyncio
async def test_authenticated_retrieval_requires_an_owner(endpoint):
    with pytest.raises(HTTPException) as failure:
        if endpoint == "advanced":
            await routes.advanced_search_endpoint(_request(), "same query", False, False, None, None, None)
        else:
            await routes.rag_ablate(
                _request(), routes.AblationRequest(query="same query", with_answer=False), None, None, None
            )
    assert failure.value.status_code == 401


@pytest.mark.asyncio
async def test_agentic_ephemeral_cache_is_owner_and_namespace_local(monkeypatch):
    class Retriever:
        def __init__(self, paths, *, user_id, **kwargs):
            self.owner = user_id

        async def retrieve_from_plan(self, plan, **kwargs):
            text = f"Entry for {self.owner} in {plan.index_namespace}."
            return [Document(id="1", content=text, source=DataSource.MEDIA_DB, metadata={})]

    monkeypatch.setattr(agentic_chunker, "MultiDatabaseRetriever", Retriever)
    agentic_chunker.clear_agentic_caches()

    async def read(owner, namespace):
        request = resolve_rag_request({"query": "Entry", "user_id": owner, "index_namespace": namespace})
        return await agentic_chunker.agentic_rag_pipeline(
            query="Entry",
            resolved_request=request,
            enable_generation=False,
        )

    try:
        for owner, namespace in [("42", "index-a"), ("73", "index-a"), ("42", "index-b")]:
            cold = await read(owner, namespace)
            warm = await read(owner, namespace)
            assert not cold.cache_hit
            assert warm.cache_hit
            assert f"Entry for {owner} in {namespace}." in warm.documents[0].content
    finally:
        agentic_chunker.clear_agentic_caches()


@pytest.mark.asyncio
async def test_tuning_recipe_keeps_owner_and_planned_namespace(monkeypatch):
    seen = []

    async def capture(config):
        seen.append(config)
        return {"documents": []}

    monkeypatch.setattr(live, "run_rag_pipeline", capture)
    request = build_unified_rag_request(query="same query", corpus_scope={}, candidate={}, index_key="approved-index")
    await worker._run_unified_rag_request(request=request, user_id="42")
    (config,) = seen
    assert config.scope.user_id == "42"
    assert config.retrieval.index_namespace == "approved-index"
    assert config.runtime.media_db_path == worker.get_user_media_db_path("42")


@pytest.mark.parametrize("recipe", ["live", "tuning"])
@pytest.mark.asyncio
async def test_live_recipe_requires_owner_before_retrieving(recipe, monkeypatch):
    async def unexpected(config):
        pytest.fail("Ownerless retrieval ran")

    if recipe == "live":
        monkeypatch.setattr(live, "run_rag_pipeline", unexpected)
        with pytest.raises(ValueError, match="owner"):
            await live.run_live_retrieval_request(request_payload={"query": "entry"}, user_id=None)
    else:
        monkeypatch.setattr(live, "run_rag_pipeline", unexpected)
        with pytest.raises(ValueError, match="owner"):
            await worker._run_unified_rag_request(request={"query": "entry"}, user_id=None)
