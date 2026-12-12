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
async def test_abtest_reuses_collection_across_tests(tmp_path, monkeypatch):
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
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
        dimensions=2,
        collection_hash=collection_hash,
        stats_json={"embedding_dim": 2},
        metadata_json=dict(
            revision, corpus_hash=snapshot.digest, collection_hash=collection_hash,
            requested_dimensions=None, embedding_dim=2,
        ),
        collection_name="shared_collection",
        status="ready",
    )
    test_id_2 = db.create_abtest(name="reuse-2", config=config.model_dump(), created_by="tester")

    async def _fail_embed(*_args, **_kwargs):
        raise AssertionError("embed should not be called for reuse")

    monkeypatch.setattr(service, "_embed_texts", _fail_embed)
    monkeypatch.setattr(service, "_collection_exists", lambda _mgr, name: name == "shared_collection")
    monkeypatch.setattr(service, "ChromaDBManager", _DummyChromaReuse)

    arm_info = await build_collections_vector_only(
        db,
        config,
        test_id_2,
        "1",
        _StubMediaDB(),
    )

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
async def test_reranked_chunk_results_keep_id_content_metadata_and_score(tmp_path, monkeypatch, level, labels):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

    response = {
        "ids": [["mid1_ch0", "mid1_ch1", "mid2_ch0"]],
        "metadatas": [[{"media_id": 1}, {"media_id": 1}, {"media_id": 2}]],
        "documents": [["a", "b", "c"]],
        "distances": [[0.1, 0.4, 0.7]],
    }
    monkeypatch.setattr(_DummyCollection, "query", lambda *args, **kwargs: response)
    monkeypatch.setattr(service, "ChromaDBManager", _DummyChroma)

    async def embed(*args, **kwargs):
        return [[1.0, 0.0]]

    async def rerank(*, query, documents, original_scores):
        return [
            SimpleNamespace(document=documents[i], rerank_score=score) for i, score in ((2, 0.8), (1, 0.5), (0, 0.2))
        ]

    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setattr(advanced_reranking, "create_reranker", lambda *args: SimpleNamespace(rerank=rerank))
    config = EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "test", "model": "local"}],
            "queries": [{"text": "q", **labels}],
            "metric_level": level,
            "retrieval": {"k": 3, "apply_reranker": True, "re_ranker": {"provider": "flashrank", "model": "test"}},
        }
    )
    db = EvaluationsDatabase(str(tmp_path / "rerank.db"))
    tid = db.create_abtest(name="rerank", config=config.model_dump(), created_by="tester")
    arm = db.upsert_abtest_arm(tid, 0, "test", "local")
    db.insert_abtest_queries(tid, [q.model_dump() for q in config.queries])
    stats = await run_vector_search_and_score(db, config, tid, "1", [{"arm_id": arm, "collection_name": "test"}])
    (row,) = db.list_abtest_results(tid, 10, 0)[0]
    assert json.loads(row["ranked_ids"]) == ["mid2_ch0", "mid1_ch1", "mid1_ch0"]  # nosec B101
    assert json.loads(row["ranked_documents"]) == ["c", "b", "a"]  # nosec B101
    assert [m["media_id"] for m in json.loads(row["ranked_metadatas"])] == [2, 1, 1]  # nosec B101
    assert json.loads(row["rerank_scores"]) == [0.8, 0.5, 0.2]  # nosec B101
    assert json.loads(row["ranked_distances"]) == pytest.approx([0.2, 0.5, 0.8])  # nosec B101
    assert stats[arm]["ndcg"] == stats[arm]["mrr"] == 1.0  # nosec B101
