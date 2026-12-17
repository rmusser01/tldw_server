"""Verify A/B chunk fan-out using real SQLite reservations and the local Chroma store."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
from tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry import get_embeddings_registry

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """Keep the provider offline, and use identical deterministic vectors in every arm."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    manager = service.ChromaDBManager(
        user_id="17",
        user_embedding_config={
            "USER_DB_BASE_DIR": str(tmp_path),
            "chroma_client_settings": {"backend": "stub"},
        },
    )
    monkeypatch.setattr(service, "get_collection_manager", lambda **kw: manager)
    db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    config = service.EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "openai", "model": name} for name in ("first", "second", "third")],
            "media_ids": list(range(1, 101)),
            "chunking": {"method": "words", "size": 3, "overlap": 1},
            "retrieval": {"k": 1},
            "queries": [{"text": "needle", "expected_ids": [1]}],
        }
    )
    test_id = db.create_abtest("Shared plan", config.model_dump(), "17")
    calls = []
    reads = []

    def source(mid):
        reads.append(mid)
        return {"content": "needle" if mid == 1 else f"doc{mid} with overlapping words"}

    async def embed(provider, model, texts, **kwargs):
        calls.append((model, len(texts), len(reads)))
        return [[1.0, 0.0] if text == "needle" else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(service, "_embed_texts", embed)
    args = db, config, test_id, "17", SimpleNamespace(get_media_by_id=source)
    yield args, manager, calls, reads
    manager.close()


@pytest.mark.parametrize(("provider_limit", "chroma_limit"), [(9, 17), (23, 11)])
async def test_partition_once_and_score_identical_chunks(experiment, monkeypatch, provider_limit, chroma_limit):
    args, manager, calls, reads = experiment
    db, config, test_id, user, _ = args
    adapter = get_embeddings_registry().get_adapter("openai")
    monkeypatch.setattr(adapter, "capabilities", lambda: {"max_batch_size": provider_limit})
    monkeypatch.setattr(manager.client, "get_max_batch_size", lambda: chroma_limit, raising=False)
    partition = service.Chunker.chunk_text_with_metadata
    sources = []
    writes = []
    store = manager.store_in_chroma

    def chunk(self, **kwargs):
        sources.append(kwargs["text"])
        return partition(self, **kwargs)

    def write(**kwargs):
        writes.append(len(kwargs["ids"]))
        return store(**kwargs)

    monkeypatch.setattr(service.Chunker, "chunk_text_with_metadata", chunk)
    monkeypatch.setattr(manager, "store_in_chroma", write)
    arms = await service.build_collections_vector_only(*args)
    assert len(sources) == len(set(sources)) == 100
    assert reads == config.media_ids
    assert calls[0][2] == len(config.media_ids)
    assert max(size for _, size, _ in calls) <= provider_limit
    assert max(writes) <= chroma_limit

    plans = []
    for arm, mapping in zip(config.arms, arms, strict=True):
        rows = manager.get_or_create_collection(mapping["collection_name"]).get()
        assert len(rows["ids"]) > 100
        assert rows["ids"][:3] == ["mid1_ch0", "mid2_ch0", "mid2_ch1"]
        assert {md["embedding_model"] for md in rows["metadatas"]} == {arm.model}
        offsets = [(md["chunk_start"], md["chunk_end"]) for md in rows["metadatas"]]
        plans.append((rows["ids"], rows["documents"], offsets))
    assert plans[0] == plans[1] == plans[2]
    scores = await service.run_vector_search_and_score(db, config, test_id, user, arms)
    assert [metrics["ndcg"] for metrics in scores.values()] == [1.0] * 3
    for row in db.get_abtest_arms(test_id):
        stats = json.loads(row["stats_json"])
        assert stats == {"doc_count": 100, "chunk_count": len(plans[0][0]), "embedding_dim": 2}


async def test_reuse_checks_snapshot_and_only_rebuilds_missing_arms(experiment, monkeypatch):
    args, manager, calls, reads = experiment
    arms = await service.build_collections_vector_only(*args)
    reads.clear()
    calls.clear()
    with monkeypatch.context() as patch:
        def unexpected_partition(*_args, **_kwargs):
            pytest.fail("A matching snapshot must reuse its partition")

        patch.setattr(service.Chunker, "chunk_text_with_metadata", unexpected_partition)
        assert await service.build_collections_vector_only(*args) == arms
    assert reads == args[1].media_ids
    assert not calls
    reads.clear()
    manager.delete_collection(arms[1]["collection_name"])
    rebuilt = await service.build_collections_vector_only(*args)
    assert rebuilt[0] == arms[0] and rebuilt[2] == arms[2]
    assert {model for model, _, _ in calls} == {"second"}
    assert len(reads) == 100


@pytest.mark.parametrize("failure", ["store", "short", "cancel"])
async def test_interrupted_long_document_rolls_back_partial_writes(experiment, monkeypatch, failure):
    args, manager, calls, _ = experiment
    db, config, test_id, _, media = args
    config.media_ids = [1]
    media.get_media_by_id = lambda mid: {"content": " ".join(f"word{i}" for i in range(120))}
    monkeypatch.setattr(manager.client, "max_batch_size", 7, raising=False)
    store = manager.store_in_chroma
    writes = []

    def interrupt(**kwargs):
        store(**kwargs)
        writes.append(len(kwargs["ids"]))
        if failure == "store" and len(writes) == 4:
            raise RuntimeError("injected partial write")

    embed = service._embed_texts

    async def embedding(*positional, **kwargs):
        if len(writes) == 3:
            assert {row["status"] for row in db.get_abtest_arms(test_id)} == {"building"}
            if failure == "cancel":
                raise asyncio.CancelledError
            if failure == "short":
                return []
        return await embed(*positional, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(manager, "store_in_chroma", interrupt)
        patch.setattr(service, "_embed_texts", embedding)
        error = asyncio.CancelledError if failure == "cancel" else service.EmbeddingsABTestRunError
        with pytest.raises(error):
            await service.build_collections_vector_only(*args)
    assert max(writes) <= 7
    assert {row["status"] for row in db.get_abtest_arms(test_id)} == {"failed"}
    assert not manager.list_collections()
    media.get_media_by_id = lambda mid: {"content": "shorter"}
    rebuilt = await service.build_collections_vector_only(*args)
    for arm in rebuilt:
        data = manager.get_or_create_collection(arm["collection_name"]).get()
        assert data["ids"] == ["mid1_ch0"] and data["documents"] == ["shorter"]


async def test_cancel_during_reservation_retires_late_build(experiment, monkeypatch):
    """A cancellation delivered as the transaction commits must not strand a building arm."""
    args, manager, _, _ = experiment
    db, _, test_id, _, _ = args
    reserve = db.start_abtest_arm_build
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()

    def cancel_after_commit(**kwargs):
        reservation = reserve(**kwargs)
        loop.call_soon_threadsafe(task.cancel)
        return reservation

    monkeypatch.setattr(db, "start_abtest_arm_build", cancel_after_commit)
    with pytest.raises(asyncio.CancelledError):
        await service.build_collections_vector_only(*args)
    assert [row["status"] for row in db.get_abtest_arms(test_id)] == ["failed"]
    assert not manager.list_collections()

async def test_repeated_media_ids_are_partitioned_once(experiment):
    """Each selected source contributes one sequence of chunk IDs to each arm."""
    args, manager, _, reads = experiment
    _, config, *_ = args
    config.media_ids = [1, 2, 1]
    arms = await service.build_collections_vector_only(*args)
    assert reads == [1, 2]
    for arm in arms:
        ids = manager.get_or_create_collection(arm["collection_name"]).get()["ids"]
        assert ids.count("mid1_ch0") == 1


@pytest.mark.parametrize("missing", [True, False], ids=["missing-source", "empty-chunks"])
async def test_empty_selection_cannot_publish_ready_arms(experiment, monkeypatch, missing):
    """A specified corpus that yields no rows cannot be replaced with a test query."""
    args, manager, calls, _ = experiment
    db, config, test_id, _, media = args
    config.media_ids = [1]
    monkeypatch.setenv("TESTING", "true")
    if missing:
        media.get_media_by_id = lambda mid: None
    else:
        monkeypatch.setattr(service.Chunker, "chunk_text_with_metadata", lambda self, **kwargs: [])
    reason = "No usable sources" if missing else "No indexable chunks"
    with pytest.raises(service.EmbeddingsABTestRunError, match=reason) as error:
        await service.build_collections_vector_only(*args)
    assert not error.value.retryable
    assert not calls
    # A missing selection is rejected before reservation. Empty chunks fail after it.
    if missing:
        assert not db.get_abtest_arms(test_id)
    else:
        assert {arm["status"] for arm in db.get_abtest_arms(test_id)} == {"failed"}
    assert not manager.list_collections()


async def test_requested_dimensions_gate_publication_and_retry(experiment):
    args, manager, _, reads = experiment
    db, config, test_id, _, _ = args
    config.media_ids = [1]
    config.arms[1].model = "text-embedding-3-small"
    config.arms[1].dimensions = 3
    with pytest.raises(service.EmbeddingsABTestRunError, match="dimensions"):
        await service.build_collections_vector_only(*args)
    assert {row["status"] for row in db.get_abtest_arms(test_id)} == {"failed"}
    assert not manager.list_collections()

    config.arms[1].dimensions = 2
    rebuilt = await service.build_collections_vector_only(*args)
    assert {row["dimensions"] for row in db.get_abtest_arms(test_id)} == {2}
    reads.clear()
    assert await service.build_collections_vector_only(*args) == rebuilt
    assert reads == [1]


async def test_wrong_query_dimensions_fail_before_scoring(experiment, monkeypatch):
    args, _, _, _ = experiment
    db, config, test_id, user, _ = args
    config.media_ids = [1]
    config.arms[0].model = "text-embedding-3-small"
    config.arms[0].dimensions = 2
    prefix = service.abtest_result_prefix("wrong-width")
    assert db.set_abtest_status(test_id, "running", score_run=prefix, admit_run=True)
    arms = await service.build_collections_vector_only(*args)

    async def wrong_width(provider, model, texts, **kwargs):
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(service, "_embed_texts", wrong_width)
    with pytest.raises(service.EmbeddingsABTestRunError, match="dimensions"):
        await service.run_vector_search_and_score(db, config, test_id, user, arms, execution_id="wrong-width")
    assert not db.get_abtest_run_scores(test_id, prefix)


async def test_query_batches_respect_adapter_limit_and_keep_query_alignment(experiment, monkeypatch):
    args, _, calls, _ = experiment
    db, config, test_id, user, media = args
    config.media_ids = [1, 2]
    media.get_media_by_id = lambda mid: {"content": "needle" if mid == 1 else "other"}
    config.queries = [
        config.queries[0].model_copy(update={"text": "needle" if mid == 1 else "other", "expected_ids": [mid]})
        for mid in (1, 2, 2, 1, 2)
    ]
    adapter = get_embeddings_registry().get_adapter("openai")
    monkeypatch.setattr(adapter, "capabilities", lambda: {"max_batch_size": 2})
    prefix = service.abtest_result_prefix("bounded")
    assert db.set_abtest_status(test_id, "running", score_run=prefix, admit_run=True)
    arms = await service.build_collections_vector_only(*args)
    calls.clear()
    scores = await service.run_vector_search_and_score(db, config, test_id, user, arms, execution_id="bounded")
    assert [(model, size) for model, size, _ in calls] == [
        (arm.model, n) for arm in config.arms for n in (2, 2, 1)
    ]
    assert len(db.get_abtest_run_scores(test_id, prefix)) == 15
    assert [metrics["ndcg"] for metrics in scores.values()] == [1.0] * 3
