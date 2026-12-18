"""Verify snapshot and dimension reuse through real arm and scoring persistence."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import ABTestArm, EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service


def config(*widths):
    return EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "local_api", "model": "local", "dimensions": n} for n in widths],
            "media_ids": [3, 1, 2],
            "chunking": {"method": "words", "size": 50, "overlap": 0},
            "queries": [{"text": "one"}, {"text": "two"}],
            "retrieval": {"k": 1},
        }
    )


def metadata(row):
    value = row["metadata_json"]
    return json.loads(value) if isinstance(value, str) else value


class Vectors:
    def __init__(self):
        self.collections = {}
        self.requests = []
        self.searches = []
        self.interrupt = False
        self.override = None

    async def embed(self, *, provider, model_id, texts, dimensions=None, metadata=None):
        self.requests.append((tuple(texts), dimensions, metadata["user_id"]))
        width = self.override or dimensions or 5
        return [[1.0] * width for _ in texts]

    def list_collections(self):
        return list(self.collections)

    def store_in_chroma(self, *, collection_name, **kwargs):
        self.collections[collection_name] = kwargs

    def delete_collection(self, name):
        del self.collections[name]

    def get_or_create_collection(self, name):
        def query(*, query_embeddings, **_):
            if self.interrupt and self.searches:
                raise ConnectionError("interrupted")
            self.searches.append((name, len(query_embeddings[0])))
            return {"ids": [[]], "metadatas": [[]], "documents": [[]], "distances": [[]]}

        return SimpleNamespace(query=query)


@pytest.fixture
def fixture(tmp_path, monkeypatch, request):
    engine = getattr(request, "param", "legacy")
    mode = engine.removeprefix("postgres-")
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", mode)
    backend = None
    if engine.startswith("postgres-"):
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = EvaluationsDatabase(None, backend=backend)
    else:
        db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    vectors = Vectors()
    media = {1: {"content": "Pine evidence.", "version": 1}, 2: {"content": {"content": "Oak evidence."}}}
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", vectors.embed)
    monkeypatch.setattr(service, "get_collection_manager", lambda **_: vectors)
    monkeypatch.setattr(service, "validate_abtest_policy", lambda cfg: None)
    try:
        assert (db._abtest_store is not None) == (mode == "sqlalchemy")
        yield db, vectors, media
    finally:
        if db._abtest_store:
            db._abtest_store._repo._engine.dispose()
        if backend:
            backend.get_pool().close_all()


def create(db, cfg, owner="17"):
    test_id = db.create_abtest("snapshot", cfg.model_dump(), owner)
    db.insert_abtest_queries(test_id, [q.model_dump() for q in cfg.queries])
    return test_id


async def build(fixture, cfg, *, test_id=None, owner="17"):
    db, _, media = fixture
    test_id = test_id or create(db, cfg, owner)
    arms = await service.build_collections_vector_only(
        db, cfg, test_id, owner, SimpleNamespace(get_media_by_id=media.get)
    )
    return test_id, arms


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fixture",
    [
        "legacy",
        "sqlalchemy",
        pytest.param("postgres-legacy", marks=pytest.mark.postgres),
        pytest.param("postgres-sqlalchemy", marks=pytest.mark.postgres),
    ],
    indirect=True,
)
async def test_edit_omissions_and_reordering_bind_each_arm_to_the_effective_snapshot(fixture):
    db, vectors, media = fixture
    cfg = config(2)
    first, [old] = await build(fixture, cfg)
    cfg.media_ids.reverse()
    second, [shared] = await build(fixture, cfg)
    assert shared["collection_name"] == old["collection_name"]
    assert len(vectors.requests) == 1
    media[1]["content"] = "Edited source."
    _, [edited] = await build(fixture, cfg, test_id=first)
    assert edited["collection_name"] != old["collection_name"]
    assert "Edited source." in vectors.collections[edited["collection_name"]]["texts"]
    assert "Pine evidence." in vectors.collections[shared["collection_name"]]["texts"]
    previous = metadata(db.get_abtest_arms(second)[0])["corpus_hash"]
    seen = {previous}
    for change in ("revision", "delete", "restore"):
        seen.add(metadata(db.get_abtest_arms(first)[0])["corpus_hash"])
        if change == "revision":
            media[1]["version"] += 1
        elif change == "delete":
            del media[2]
        else:
            media[3] = {"content": "Birch evidence."}
        await build(fixture, cfg, test_id=first)
        evidence = metadata(db.get_abtest_arms(first)[0])
        assert evidence["corpus_hash"] not in seen
        assert "Edited source" not in str(evidence)
    assert len(vectors.requests) == 5
    _, [other] = await build(fixture, cfg, owner="18")
    assert other["collection_name"] not in {old["collection_name"], edited["collection_name"]}
    assert len(vectors.requests) == 6
    service.cleanup_abtest_resources(db, "17", second, created_by="17", delete_db=True, delete_idempotency=True)
    assert old["collection_name"] not in vectors.collections


@pytest.mark.asyncio
async def test_dimensions_reach_every_corpus_and_query_and_are_recorded_on_reuse(fixture):
    db, vectors, _ = fixture
    cfg = config(2, 4, None)
    test_id, arms = await build(fixture, cfg)
    await service.run_vector_search_and_score(db, cfg, test_id, "17", arms)
    assert [width for _, width, _ in vectors.requests] == [2, 4, None] * 2
    assert {owner for _, _, owner in vectors.requests} == {"17"}
    assert [width for _, width in vectors.searches] == [2, 2, 4, 4, 5, 5]
    borrower, reused = await build(fixture, cfg)
    assert len(vectors.requests) == 6
    for expected, mapping, row in zip([2, 4, 5], reused, db.get_abtest_arms(borrower), strict=True):
        assert row["dimensions"] == expected
        assert metadata(row)["embedding_dim"] == expected
        stored = vectors.collections[mapping["collection_name"]]
        assert {len(v) for v in stored["embeddings"]} == {expected}
        assert all(m["corpus_hash"] == metadata(row)["corpus_hash"] for m in stored["metadatas"])


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["legacy", "width", "metadata"])
async def test_reuse_rejects_unproven_or_mismatched_arm(fixture, bad):
    db, vectors, _ = fixture
    cfg = config(2)
    test_id, [arm] = await build(fixture, cfg)
    (row,) = db.get_abtest_arms(test_id)
    db.upsert_abtest_arm(
        test_id=test_id,
        arm_index=0,
        provider="local_api",
        model_id="local",
        status="ready",
        collection_hash=row["collection_hash"],
        collection_name=arm["collection_name"],
        dimensions=4 if bad == "width" else 2,
        metadata_json=None if bad == "legacy" else {**metadata(row), "embedding_dim": 4 if bad == "metadata" else 2},
        stats_json={"embedding_dim": 2},
    )
    _, [rebuilt] = await build(fixture, cfg)
    assert rebuilt["collection_name"] != arm["collection_name"]
    assert len(vectors.requests) == 2


@pytest.mark.asyncio
async def test_model_revision_change_invalidates_only_the_changed_arm(fixture, monkeypatch):
    db, vectors, _ = fixture
    cfg = config(2, 2)
    cfg.arms[1].model = "another"
    revisions = {"local": "v1", "another": "pinned"}
    monkeypatch.setattr(service, "_get_model_revision", lambda provider, model: {"hf_revision": revisions[model]})
    _, before = await build(fixture, cfg)
    revisions["local"] = "v2"
    test_id, after = await build(fixture, cfg)
    assert after[0]["collection_name"] != before[0]["collection_name"]
    assert after[1]["collection_name"] == before[1]["collection_name"]
    assert metadata(db.get_abtest_arms(test_id)[0])["hf_revision"] == "v2"
    assert len(vectors.requests) == 3


@pytest.mark.parametrize("value", [0, -1, True, 2.5, "3"])
def test_dimensions_require_a_positive_integer(value):
    with pytest.raises(ValidationError):
        ABTestArm(provider="local_api", model="local", dimensions=value)


@pytest.mark.asyncio
@pytest.mark.parametrize("width,stage", [(2, "corpus"), (2, "query"), (None, "query")])
async def test_provider_shape_mismatch_is_terminal_before_publication_or_search(fixture, width, stage):
    db, vectors, _ = fixture
    cfg = config(width)
    test_id = create(db, cfg)
    if stage == "query":
        _, arms = await build(fixture, cfg, test_id=test_id)
    vectors.override = 7
    with pytest.raises(service.EmbeddingsABTestRunError, match="dimension") as error:
        if stage == "corpus":
            await build(fixture, cfg, test_id=test_id)
        else:
            await service.run_vector_search_and_score(db, cfg, test_id, "17", arms)
    assert not error.value.retryable
    assert not vectors.searches
    if stage == "corpus":
        assert not vectors.collections
        assert db.get_abtest_arms(test_id)[0]["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fixture",
    [
        "legacy",
        "sqlalchemy",
        pytest.param("postgres-legacy", marks=pytest.mark.postgres),
        pytest.param("postgres-sqlalchemy", marks=pytest.mark.postgres),
    ],
    indirect=True,
)
async def test_retry_cannot_combine_partial_measurements_from_different_snapshots(fixture):
    db, vectors, media = fixture
    cfg = config(2)
    test_id = create(db, cfg)
    corpus = SimpleNamespace(get_media_by_id=media.get)
    vectors.interrupt = True
    with pytest.raises(service.EmbeddingsABTestRunError):
        await service.run_abtest_full(db, cfg, test_id, "17", corpus, execution_id="run")
    assert db.list_abtest_results(test_id)[1] == 1
    media[1]["content"] = "Revised."
    vectors.interrupt = False
    with pytest.raises(service.EmbeddingsABTestRunError, match="snapshot") as error:
        await service.run_abtest_full(db, cfg, test_id, "17", corpus, execution_id="run")
    assert not error.value.retryable
    assert db.list_abtest_results(test_id)[1] == 1
    await service.run_abtest_full(db, cfg, test_id, "17", corpus, execution_id="fresh")
    assert db.list_abtest_results(test_id)[1] == 3
    service.cleanup_abtest_resources(db, "17", test_id, created_by="17", delete_db=True, delete_idempotency=True)
    assert db.get_abtest(test_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["vector", "hybrid"])
async def test_unsupported_dimensions_refused_before_build(fixture, mode):
    db, vectors, _ = fixture
    cfg = config(2)
    cfg.arms[0] = ABTestArm(provider="openai", model="text-embedding-ada-002", dimensions=2)
    cfg.retrieval.search_mode = mode
    test_id = create(db, cfg)
    with pytest.raises(service.EmbeddingsABTestPolicyError) as refusal:
        await build(fixture, cfg, test_id=test_id)
    assert not refusal.value.retryable
    assert not vectors.requests
    assert not db.get_abtest_arms(test_id)


@pytest.mark.asyncio
async def test_cancelled_build_never_publishes_and_can_be_retried(fixture, monkeypatch):
    db, vectors, media = fixture
    cfg = config(2)
    test_id = create(db, cfg)

    async def cancel(**_):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(provider_runtime, "create_embeddings_batch_async", cancel)
        with pytest.raises(asyncio.CancelledError):
            await build(fixture, cfg, test_id=test_id)
    assert not vectors.collections
    media[1]["content"] = "Updated while cancelled."
    _, [retried] = await build(fixture, cfg, test_id=test_id)
    assert "Updated while cancelled." in vectors.collections[retried["collection_name"]]["texts"]
    assert metadata(db.get_abtest_arms(test_id)[0])["collection_hash"] == retried["collection_hash"]


@pytest.mark.asyncio
async def test_ragged_provider_batch_is_never_stored(fixture, monkeypatch):
    _, vectors, _ = fixture

    async def malformed(**_):
        return [[1.0, 2.0], [1.0]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", malformed)
    with pytest.raises(service.EmbeddingsABTestRunError, match="dimensions"):
        await build(fixture, config(None))
    assert not vectors.collections


@pytest.mark.asyncio
async def test_all_arms_use_the_same_reads_and_an_empty_selection_cannot_reuse(fixture, monkeypatch):
    db, vectors, media = fixture
    cfg = config(2, 4)
    requested = []

    def read(mid):
        requested.append(mid)
        return media.get(mid)

    monkeypatch.setenv("TESTING", "true")
    test_id = create(db, cfg)
    source = SimpleNamespace(get_media_by_id=read)
    await service.build_collections_vector_only(db, cfg, test_id, "17", source)
    assert requested == [1, 2, 3]
    assert vectors.requests[0][0] == vectors.requests[1][0]
    media.clear()
    with pytest.raises(service.EmbeddingsABTestRunError, match="No usable sources"):
        await service.build_collections_vector_only(db, cfg, test_id, "17", source)
    assert len(vectors.requests) == 2


@pytest.mark.asyncio
async def test_legacy_partial_score_without_receipt_evidence_cannot_be_resumed(fixture):
    db, vectors, _ = fixture
    cfg = config(2)
    test_id, arms = await build(fixture, cfg)
    prefix = service.abtest_result_prefix("legacy")
    db.set_abtest_status(test_id, "running", score_run=prefix, admit_run=True)
    query = db.get_abtest_queries(test_id)[0]
    db.insert_abtest_result(
        test_id, arms[0]["arm_id"], query["query_id"], [], metrics={"ndcg": 0}, result_id=prefix + "old"
    )
    with pytest.raises(service.EmbeddingsABTestRunError, match="snapshot"):
        await service.run_vector_search_and_score(db, cfg, test_id, "17", arms, execution_id="legacy")
    assert not vectors.searches
    assert db.list_abtest_results(test_id)[1] == 1

@pytest.mark.asyncio
async def test_hybrid_query_checks_actual_corpus_width(fixture):
    _, vectors, _ = fixture
    arm = ABTestArm(provider="local_api", model="local")
    vectors.override = 3
    with pytest.raises(service.EmbeddingsABTestRunError, match="dimensions") as error:
        await service._embed_arm_query(arm, "17", "garden", width=2)
    assert not error.value.retryable


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["refusal", "mismatch"])
async def test_hybrid_retrieval_propagates_terminal_errors_without_fts_fallback(
    fixture, monkeypatch, failure_kind
):
    from fastapi import HTTPException
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState

    db, vectors, _ = fixture
    cfg = config(2)
    cfg.retrieval.search_mode = "hybrid"
    test_id, arms = await build(fixture, cfg)
    fts_calls: list[object] = []

    class _SentinelMediaDB:
        def search_media_db(self, *args, **kwargs):
            fts_calls.append((args, kwargs))
            return []

    monkeypatch.setattr(
        PipelineState,
        "build_multi_retriever",
        lambda self, _db_paths: SimpleNamespace(
            retrievers={up.DataSource.MEDIA_DB: SimpleNamespace(vector_store=object())}
        ),
    )

    if failure_kind == "refusal":
        async def refuse(**_):
            raise provider_runtime._EmbeddingsRequestRefused("provider disabled")

        monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", refuse)
        with pytest.raises(service.EmbeddingsABTestPolicyError) as err:
            await service.run_vector_search_and_score(
                db, cfg, test_id, "17", arms, media_db=_SentinelMediaDB()
            )
        assert not err.value.retryable
        assert err.value.status_code == 400
        assert err.value.details.get("error_code") == "provider_request_invalid"
    else:
        vectors.override = 7
        with pytest.raises(service.EmbeddingsABTestRunError, match="dimensions") as err:
            await service.run_vector_search_and_score(
                db, cfg, test_id, "17", arms, media_db=_SentinelMediaDB()
            )
        assert not err.value.retryable

    assert not fts_calls
