import json

import pytest

from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    ABTestArm,
    ABTestChunking,
    ABTestQuery,
    ABTestRetrieval,
    EmbeddingsABTestConfig,
)
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_service import (
    EmbeddingsABTestRunError,
    _compute_collection_hash,
    build_collections_vector_only,
    get_collection_manager,
    run_vector_search_and_score,
)


def _stored_json(row, column):
    value = row[column]
    return json.loads(value) if isinstance(value, str) else value


@pytest.fixture
def abtest_client(abtest_database, auth_headers, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as api
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _: SimpleNamespace(db=abtest_database))
    monkeypatch.setitem(app.dependency_overrides, api.get_eval_request_user, lambda: SimpleNamespace(id_str="41"))
    client = TestClient(app, headers=auth_headers)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def garden_media(tmp_path, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as api
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
    from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    media = create_media_database("41", db_path=get_user_media_db_path("41"))
    monkeypatch.setitem(app.dependency_overrides, api.get_media_db_for_user, lambda: media)
    try:
        identifiers = [
            media.add_media_with_keywords(title=content, media_type="text", content=content)[0]
            for content in ("garden tree", "ocean blue")
        ]
        yield media, identifiers
    finally:
        media.close_connection()


class _HybridDoc:
    def __init__(self, doc_id, content, metadata, score):
        self.id = doc_id
        self.content = content
        self.metadata = metadata
        self.score = score


class _HybridResult:
    def __init__(self, documents):
        self.documents = documents


class _DummyCollection:
    def query(self, *, query_embeddings, n_results, include):
        return {
            "ids": [["mid1_ch0"]],
            "metadatas": [[{"media_id": "1"}]],
            "documents": [["doc1"]],
            "distances": [[0.1]],
        }


class _DummyChroma:
    def __init__(self, user_id, user_embedding_config):
        self._collection = _DummyCollection()

    def get_or_create_collection(self, _name):
        return self._collection


class _DummyChromaReuse:
    def __init__(self, user_id, user_embedding_config):
        pass

    def list_collections(self):
        return []

    def delete_collection(self, _name):
        raise AssertionError("delete_collection should not be called during reuse")

    def store_in_chroma(self, **_kwargs):
        raise AssertionError("store_in_chroma should not be called during reuse")


class _FactoryManager:
    def __init__(self):
        self.collection_names = []

    def get_or_create_collection(self, name):
        self.collection_names.append(name)
        return _DummyCollection()


class _StubMediaDB:
    def get_media_by_id(self, _mid):
        return None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_abtest_hybrid_results_are_recorded(tmp_path, monkeypatch):
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
        media_ids=[1],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=1, search_mode="hybrid", hybrid_alpha=0.7),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    test_id = db.create_abtest(name="hybrid", config=config.model_dump(), created_by="tester")
    db.insert_abtest_queries(test_id, [q.model_dump() for q in config.queries])
    arm_id = db.upsert_abtest_arm(
        test_id=test_id,
        arm_index=0,
        provider=config.arms[0].provider,
        model_id=config.arms[0].model,
        dimensions=None,
        collection_name="hybrid_collection",
        status="ready",
    )

    async def _fake_embed(*_args, **_kwargs):
        return [[0.0, 1.0]]

    captured = {}

    async def _fake_unified(rcfg):
        captured["include_media_ids"] = rcfg.as_kwargs().get("include_media_ids")
        docs = [_HybridDoc("doc1", "content", {"media_id": "1"}, 0.9)]
        return _HybridResult(docs)

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as unified_pipeline

    monkeypatch.setattr(service, "_embed_texts", _fake_embed)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", _fake_unified)

    await run_vector_search_and_score(
        db,
        config,
        test_id,
        "1",
        [{"arm_id": arm_id, "collection_name": "hybrid_collection"}],
    )

    rows, total = db.list_abtest_results(test_id, limit=10, offset=0)
    assert total == 1
    assert captured["include_media_ids"] == [1]
    metrics = json.loads(rows[0].get("metrics_json") or "{}")
    assert metrics.get("recall_at_k") == 1.0
    assert rows[0].get("ranked_metadatas") is not None


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("stored_labels", "recall"), [("[1]", 1.0), ([1], 1.0), ({"1": "invalid"}, None)])
async def test_abtest_vector_metrics_use_media_ids(tmp_path, monkeypatch, stored_labels, recall):
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
        media_ids=[1],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=1, search_mode="vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    test_id = db.create_abtest(name="vector", config=config.model_dump(), created_by="tester")
    db.insert_abtest_queries(test_id, [q.model_dump() for q in config.queries])
    query_rows = db.get_abtest_queries(test_id)
    query_rows[0]["ground_truth_ids"] = stored_labels
    monkeypatch.setattr(db, "get_abtest_queries", lambda test_id: query_rows)
    arm_id = db.upsert_abtest_arm(
        test_id=test_id,
        arm_index=0,
        provider=config.arms[0].provider,
        model_id=config.arms[0].model,
        dimensions=None,
        collection_name="vector_collection",
        status="ready",
    )

    async def _fake_embed(*_args, **_kwargs):
        return [[0.0, 1.0]]

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service

    monkeypatch.setattr(service, "_embed_texts", _fake_embed)
    monkeypatch.setattr(service, "ChromaDBManager", _DummyChroma)

    await run_vector_search_and_score(
        db,
        config,
        test_id,
        "1",
        [{"arm_id": arm_id, "collection_name": "vector_collection"}],
    )

    rows, total = db.list_abtest_results(test_id, limit=10, offset=0)
    assert total == 1
    metrics = json.loads(rows[0].get("metrics_json") or "{}")
    assert metrics.get("recall_at_k") == recall


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "stored", "reuse"), [(None, 2, True), (None, None, False), (2, 2, True), (2, 3, False)])
async def test_abtest_reuses_collection_across_tests(tmp_path, monkeypatch, requested, stored, reuse):
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small", dimensions=requested)],
        media_ids=[],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=1, search_mode="vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=True,
    )
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    test_id_1 = db.create_abtest(name="reuse-1", config=config.model_dump(), created_by="tester")
    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service

    monkeypatch.setenv("TESTING", "true")
    snapshot = service.load_snapshot(config, _StubMediaDB(), "1")
    revision = service._get_model_revision(config.arms[0].provider, config.arms[0].model)
    collection_hash = _compute_collection_hash(config, 0, corpus_hash=snapshot.digest, revision=revision)
    db.upsert_abtest_arm(
        test_id=test_id_1,
        arm_index=0,
        provider=config.arms[0].provider,
        model_id=config.arms[0].model,
        dimensions=stored,
        collection_hash=collection_hash,
        stats_json={"embedding_dim": stored},
        metadata_json=dict(
            revision, corpus_hash=snapshot.digest, collection_hash=collection_hash,
            requested_dimensions=requested, embedding_dim=stored,
        ),
        collection_name="shared_collection",
        status="ready",
    )
    test_id_2 = db.create_abtest(name="reuse-2", config=config.model_dump(), created_by="tester")

    async def _fail_embed(*_args, **_kwargs):
        assert not reuse
        return [[1.0, 0.0] for _ in _args[2]]

    monkeypatch.setattr(service, "_embed_texts", _fail_embed)
    monkeypatch.setattr(service, "_collection_exists", lambda _mgr, name: name == "shared_collection")
    rebuilt = []
    monkeypatch.setattr(_DummyChromaReuse, "store_in_chroma", lambda self, **kw: rebuilt.append(kw["embeddings"]))
    monkeypatch.setattr(service, "ChromaDBManager", _DummyChromaReuse)

    arm_info = await build_collections_vector_only(
        db,
        config,
        test_id_2,
        "1",
        _StubMediaDB(),
    )

    if not reuse:
        assert rebuilt == [[[1.0, 0.0]]]
        assert arm_info[0]["collection_name"] != "shared_collection"  # nosec B101
        return
    assert arm_info[0]["collection_name"] == "shared_collection"
    arms = db.get_abtest_arms(test_id_2)
    meta = json.loads(arms[0].get("metadata_json") or "{}")
    assert meta.get("shared_origin_test_id") == test_id_1


def test_get_collection_manager_uses_injected_factory() -> None:
    captured = {}

    def _factory(*, user_id, embedding_config):
        captured["user_id"] = user_id
        captured["embedding_config"] = embedding_config
        return _FactoryManager()

    manager = get_collection_manager(
        user_id="user-123",
        embedding_config={"USER_DB_BASE_DIR": "/tmp/evals"},
        manager_factory=_factory,
    )

    assert isinstance(manager, _FactoryManager)
    assert captured["user_id"] == "user-123"
    assert captured["embedding_config"]["USER_DB_BASE_DIR"] == "/tmp/evals"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_abtest_rejects_fts_search_mode(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="stub", model="m1")],
        media_ids=[],
        chunking=ABTestChunking(method="words", size=20, overlap=0),
        retrieval=ABTestRetrieval(k=1, search_mode="fts"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
    )

    with pytest.raises(EmbeddingsABTestRunError, match="fts search_mode") as exc:
        await run_vector_search_and_score(
            db=db,
            config=config,
            test_id="test-fts",
            user_id="user-1",
            arm_collections=[{"arm_id": "arm_test-fts_0", "collection_name": "ignored"}],
        )

    assert exc.value.retryable is False


@pytest.mark.parametrize(
    "level,query,expected",
    [
        ("chunk", {"expected_chunk_ids": ["mid1_ch0"]}, 1.0),
        ("media", {}, None),
        ("media", {"expected_ids": [77]}, 0.0),
    ],
)
@pytest.mark.asyncio
async def test_persisted_judgments_follow_public_metric_level(tmp_path, monkeypatch, level, query, expected):
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import EmbeddingsABTestCreateRequest
    from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service

    payload = EmbeddingsABTestCreateRequest.model_validate(
        {
            "name": "judgment",
            "config": {
                "arms": [{"provider": "test", "model": "local"}],
                "retrieval": {"k": 1},
                "queries": [{"text": "query", **query}],
                "metric_level": level,
            },
        }
    )
    config = payload.config
    db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    tid = db.create_abtest(name="test", config=config.model_dump(), created_by="tester")
    db.insert_abtest_queries(tid, [q.model_dump() for q in config.queries])
    arm = db.upsert_abtest_arm(
        test_id=tid,
        arm_index=0,
        provider="test",
        model_id="local",
        dimensions=None,
        collection_name="test",
        status="ready",
    )

    async def embed(*args, **kwargs):
        return [[1.0, 0.0]]

    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setattr(service, "ChromaDBManager", _DummyChroma)
    metrics = await run_vector_search_and_score(db, config, tid, "1", [{"arm_id": arm, "collection_name": "test"}])
    rows, total = db.list_abtest_results(tid, limit=5, offset=0)
    assert total == 1 and rows[0]["latency_ms"] is not None  # nosec B101
    scores = json.loads(rows[0]["metrics_json"] or "{}")
    assert scores.get("ndcg") == expected  # nosec B101
    assert metrics[arm].get("ndcg") == expected  # nosec B101
    assert metrics[arm]["judged_query_count"] == int(expected is not None)  # nosec B101


@pytest.mark.parametrize(
    "level,labels",
    [
        ("chunk", {"expected_ids": [1]}),
        ("media", {"expected_chunk_ids": ["mid1_ch0"]}),
        ("chunk", {"expected_chunk_ids": ["1"]}),
    ],
)
def test_public_request_rejects_incompatible_label_identity(level, labels):
    from pydantic import ValidationError

    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import EmbeddingsABTestCreateRequest

    with pytest.raises(ValidationError):
        EmbeddingsABTestCreateRequest.model_validate(
            {
                "name": "labels",
                "config": {
                    "arms": [{"provider": "test", "model": "local"}],
                    "retrieval": {"k": 1},
                    "metric_level": level,
                    "queries": [{"text": "q", **labels}],
                },
            }
        )


def test_unique_rank_cutoffs_agree_between_online_and_evaluation():
    from tldw_Server_API.app.core.Evaluations import metrics_retrieval as ab
    from tldw_Server_API.app.core.RAG.rag_service import retrieval_metrics as online

    ranked = ["a", "a", "b"]
    for calc in (ab.ndcg, online.ndcg_at_k):
        assert calc(ranked, ["a"], 2) == 1.0  # nosec B101
        assert calc(ranked, ["a", "b", "b"], 2) == 1.0  # nosec B101
        assert calc(ranked, ["z"], 2) == 0.0  # nosec B101
    assert ab.recall_at_k(ranked, ["a", "b", "b"], 2) == 1.0  # nosec B101
    assert online.mrr(ranked, ["b"]) == 0.5  # nosec B101
    assert ab.mrr(ranked, ["b"], 1) == 0.0  # nosec B101
    assert ab.mrr(ranked, ["b"], 2) == 0.5  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "level,labels", [("media", {"expected_ids": [2]}), ("chunk", {"expected_chunk_ids": ["mid2_ch0"]})]
)
@pytest.mark.parametrize("mode", ["reversal", "subset", "disabled", "failure", "invalid"])
async def test_reranked_chunk_results_keep_id_content_metadata_and_score(abtest_database, monkeypatch, level, labels, mode, abtest_client):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

    response = {
        "ids": [["mid1_ch0", "mid1_ch1", "mid2_ch0"]],
        "metadatas": [[{"media_id": 1}, {"media_id": 1}, {"media_id": 2}]],
        "documents": [["a", "b", "c"]],
        "distances": [[0.1, 0.4, 0.7]],
    }
    reranked = [0.2, 0.5, 0.8]
    if mode == "reversal":
        for column in response.values():
            del column[0][1]
        del reranked[1]
    collection = SimpleNamespace(query=lambda **kwargs: response)
    manager = SimpleNamespace(get_or_create_collection=lambda name: collection)

    async def embed(*args, **kwargs):
        return [[1.0, 0.0]]

    async def rerank(*, query, documents, original_scores):
        if mode == "failure":
            raise RuntimeError("reranker unavailable")
        if mode == "invalid":
            return [SimpleNamespace(document=documents[2], rerank_score=0.8),
                    SimpleNamespace(document=SimpleNamespace(id="absent"), rerank_score=0.1)]
        assert mode != "disabled"  # nosec B101
        order = (2, 1) if mode == "subset" else (1, 0)
        return [SimpleNamespace(document=documents[i], rerank_score=reranked[i]) for i in order]

    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setattr(advanced_reranking, "create_reranker", lambda *args: SimpleNamespace(rerank=rerank))
    config = EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "test", "model": "local"}],
            "queries": [{"text": "q", **labels}],
            "metric_level": level,
            "retrieval": {"k": 3, "apply_reranker": mode != "disabled", "re_ranker": {"provider": "flashrank", "model": "test"}},
        }
    )
    db = abtest_database
    tid = db.create_abtest(name="rerank", config=config.model_dump(), created_by="41")
    arm = db.upsert_abtest_arm(tid, 0, "test", "local")
    db.insert_abtest_queries(tid, [q.model_dump() for q in config.queries])
    stats = await run_vector_search_and_score(
        db, config, tid, "41", [{"arm_id": arm, "collection_name": "test"}], manager_factory=lambda **kwargs: manager,
    )
    (row,) = db.list_abtest_results(tid, 10, 0)[0]
    exported = abtest_client.get(f"/api/v1/evaluations/embeddings/abtest/{tid}/export")
    assert exported.status_code == 200, exported.text  # nosec B101
    (export_row,) = exported.json()["results"]
    order = {"reversal": [1, 0], "subset": [2, 1]}.get(mode, [0, 1, 2])
    original = [1.0 - response["distances"][0][i] for i in order]
    final = [reranked[i] for i in order] if mode in ("reversal", "subset") else original
    for column, expected in {
        "ranked_ids": [response["ids"][0][i] for i in order],
        "ranked_documents": [response["documents"][0][i] for i in order],
        "ranked_metadatas": [response["metadatas"][0][i] for i in order],
        "scores": pytest.approx(original),
        "ranked_distances": pytest.approx([1.0 - score for score in final]),
        "rerank_scores": None if mode == "disabled" else pytest.approx(final),
    }.items():
        stored = _stored_json(row, column)
        assert stored == expected and export_row[column] == expected  # nosec B101
    mrr = 1.0 if mode in ("reversal", "subset") else (0.5 if level == "media" else 1 / 3)
    assert stats[arm]["mrr"] == export_row["metrics_json"]["mrr"] == pytest.approx(mrr)  # nosec B101


@pytest.mark.integration
@pytest.mark.parametrize(("alpha", "effective"), [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (None, 0.7)])
def test_hybrid_uses_each_arms_vector_once_and_fuses_only_selected_sources(
    abtest_database, monkeypatch, abtest_client, garden_media, alpha, effective
):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as retrievers

    embedded = []
    stored = {}
    searched = []
    _, media_ids = garden_media
    lexical_id, vector_id = media_ids
    sizes = {"local-a": 2, "local-b": 3}

    async def embed(*, provider, model_id, texts, dimensions=None, metadata=None):
        assert provider == "offline" and metadata == {"user_id": "41"}  # nosec B101
        assert dimensions == sizes[model_id]  # nosec B101
        if texts == ["garden"]:
            embedded.append(model_id)
        else:
            assert texts == ["garden tree", "ocean blue"]  # nosec B101
        return [[1.0] + [0.0] * (dimensions - 1) for _ in texts]

    class Collections:
        def __init__(self, **kwargs):
            pass

        def list_collections(self):
            return list(stored)

        def store_in_chroma(self, *, collection_name, embeddings, **kwargs):
            stored[collection_name] = embeddings

    class Store:
        _initialized = True

        async def search(self, *, collection_name, query_vector, filter, **kwargs):
            searched.append((collection_name, query_vector, filter))
            return [SimpleNamespace(id="v", metadata={"media_id": vector_id}, content="vector", score=0.9)]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    monkeypatch.setattr(retrievers.MediaDBRetriever, "_initialize_vector_store", lambda self: setattr(self, "vector_store", Store()))
    monkeypatch.setattr(service, "ChromaDBManager", Collections)
    cfg = EmbeddingsABTestConfig.model_validate({
        "arms": [{"provider": "offline", "model": name, "dimensions": size} for name, size in sizes.items()],
        "queries": [{"text": "garden", "expected_ids": [vector_id]}], "media_ids": media_ids,
        "retrieval": {"k": 2, "search_mode": "hybrid", "hybrid_alpha": alpha},
    })
    path = "/api/v1/evaluations/embeddings/abtest"
    created = abtest_client.post(path, json={"name": "hybrid", "config": cfg.model_dump()})
    assert created.status_code == 200, created.text  # nosec B101
    test = created.json()["test_id"]
    run = abtest_client.post(f"{path}/{test}/run", json={"config": cfg.model_dump()})
    assert run.status_code == 200 and run.json()["status"] == "completed", run.text  # nosec B101
    assert embedded == (list(sizes) if effective else [])  # nosec B101
    names = [f"user_41_abtest_{test}_arm_{i}" for i in range(2)]
    assert list(stored) == names  # nosec B101
    assert [(name, vector) for name, vector, _ in searched] == [  # nosec B101
        (name, stored[name][0]) for name in names if effective
    ]
    for _, _, where in searched:
        assert {"media_id": {"$in": list(map(str, media_ids))}} in where["$and"]  # nosec B101
    for row in abtest_database.list_abtest_results(test, 10, 0)[0]:
        media = [
            int(hit.get("media_id", doc_id)) for doc_id, hit in
            zip(_stored_json(row, "ranked_ids"), _stored_json(row, "ranked_metadatas"), strict=True)
        ]
        evidence = dict(zip(media, _stored_json(row, "ranked_distances"), strict=True))
        weights = {lexical_id: 1 - effective, vector_id: effective}
        assert evidence == pytest.approx({doc: 1 - weight / 61 for doc, weight in weights.items() if weight})  # nosec B101


@pytest.mark.asyncio
async def test_vector_only_blend_with_no_hits_does_not_backfill_from_fts(garden_media, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as retrievers
    from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import RagRunConfig, run_rag_pipeline

    async def no_hits(self, *args, **kwargs):
        return []

    monkeypatch.setattr(retrievers.MediaDBRetriever, "_initialize_vector_store", lambda self: None)
    monkeypatch.setattr(retrievers.MediaDBRetriever, "_retrieve_vector", no_hits)
    media, _ = garden_media
    result = await run_rag_pipeline(RagRunConfig.from_kwargs(
        query="garden", sources=["media_db"], media_db=media, user_id="41",
        search_mode="hybrid", hybrid_alpha=1.0, enable_generation=False, enable_cache=False, enable_reranking=False,
    ))
    assert result.documents == []  # nosec B101


@pytest.mark.parametrize("alpha", [-0.01, 1.01])
def test_mounted_create_refuses_invalid_hybrid_weight(auth_headers, monkeypatch, alpha):
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.main import app

    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    payload = {"name": "bad blend", "config": {"arms": [{"provider": "offline", "model": "a"}],
               "retrieval": {"k": 1, "hybrid_alpha": alpha}, "queries": [{"text": "garden"}]}}
    with TestClient(app) as client:
        response = client.post("/api/v1/evaluations/embeddings/abtest", json=payload, headers=auth_headers)
    assert response.status_code == 422  # nosec B101
    assert response.json()["detail"][0]["loc"][-1] == "hybrid_alpha"  # nosec B101
