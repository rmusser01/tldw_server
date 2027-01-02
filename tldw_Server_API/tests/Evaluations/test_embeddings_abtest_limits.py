"""Exercise per-run A/B limits through Jobs and the real execution and collection receipts."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """Record media reads, vector writes and model calls without external services."""
    db = EvaluationsDatabase(str(tmp_path / "limits.db"))
    state = SimpleNamespace(
        db=db, reads=[], stored={}, calls=[], matches=[], documents={4: "first", 3: "second"}, now=0, delays=[],
    )

    def read(mid):
        state.reads.append(mid)
        return {"content": state.documents.get(mid)}

    def store(*, collection_name, ids, **kwargs):
        state.stored[collection_name] = ids

    def query(**kwargs):
        state.matches.append(kwargs)
        return {"ids": [[]]}

    async def embed(provider, model, texts, **kwargs):
        state.calls.append(texts)
        if state.delays:
            state.now += state.delays.pop(0)
        return [[1.0] for _ in texts]

    vectors = SimpleNamespace(
        list_collections=lambda: list(state.stored),
        delete_collection=state.stored.pop,
        store_in_chroma=store,
        get_or_create_collection=lambda _: SimpleNamespace(query=query),
    )
    monkeypatch.setenv("EMBEDDINGS_ENFORCE_POLICY", "false")
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda _: state)
    monkeypatch.setattr(worker, "_build_media_db", lambda _: SimpleNamespace(get_media_by_id=read))
    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: state.now, time=lambda: state.now))
    monkeypatch.setattr(service, "get_collection_manager", lambda **_: vectors)
    monkeypatch.setattr(service, "_embed_texts", embed)

    def setup(**overrides):
        config = EmbeddingsABTestConfig.model_validate({
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "retrieval": {"k": 1},
            "queries": [{"text": "one"}, {"text": "two"}],
            **overrides,
        }).with_default_chunking()
        test_id, _ = db.create_or_get_abtest(name="budget", config=config, created_by="1")
        state.test_id = test_id
        state.job = {
            "id": 77, "job_type": worker.ABTEST_JOBS_JOB_TYPE, "owner_user_id": "1",
            "max_retries": 3, "payload": {"test_id": test_id, "config": config.model_dump()},
        }
        state.config = config
        return state

    return setup


@pytest.mark.parametrize("provided, effective, document", [
    ({"media_ids": [4, 3]}, 4, "first"),
    ({}, 100000, "one"),
])
async def test_bounded_corpus_controls_reads_embeddings_reuse_identity_and_counts(
    experiment, provided, effective, document,
):
    state = experiment(limits={"max_docs": 1}, **provided)
    await worker.handle_abtest_job(state.job)
    assert state.reads == ([effective] if provided else [])
    assert state.calls == [[document], ["one", "two"]]
    assert list(state.stored.values()) == [[f"mid{effective}_ch0"]]
    arm, = state.db.get_abtest_arms(state.test_id)
    media = SimpleNamespace(get_media_by_id=lambda mid: {"content": state.documents.get(mid)})
    snapshot = service.load_snapshot(state.config, media, "1")
    assert snapshot.texts == ((effective, document),)
    revision = service._get_model_revision("openai", "text-embedding-3-small")
    assert arm["collection_hash"] == service._compute_collection_hash(
        state.config, 0, corpus_hash=snapshot.digest, revision=revision
    )
    stats = arm["stats_json"]
    assert (json.loads(stats) if isinstance(stats, str) else stats)["doc_count"] == 1
    assert state.db.resolve_abtest_run_config(state.db.get_abtest(state.test_id), state.config) == state.config


@pytest.mark.parametrize("provided", [{"media_ids": [99, 3]}, {}])
async def test_no_usable_bounded_corpus_fails_before_model_calls(experiment, provided, monkeypatch):
    state = experiment(limits={"max_docs": 1}, **provided)
    if not provided:
        monkeypatch.setenv("TESTING", "false")
    with pytest.raises(service.EmbeddingsABTestRunError, match="no usable") as error:
        await worker.handle_abtest_job(state.job)
    assert not error.value.retryable
    assert state.reads == ([99] if provided else [])
    assert state.calls == []
    assert state.db.get_abtest(state.test_id)["status"] == "failed"
    assert not state.stored


async def test_full_input_is_still_checked_against_deployment_quota(experiment, monkeypatch):
    state = experiment(media_ids=[4, 3], limits={"max_docs": 1})
    monkeypatch.setenv("EVALS_ABTEST_MAX_MEDIA_IDS", "1")
    with pytest.raises(service.EmbeddingsABTestPolicyError, match="media_ids quota"):
        await worker.handle_abtest_job(state.job)
    assert state.reads == []


@pytest.mark.parametrize("delays,expected_arm", [([5], "failed"), ([3, 2], "ready")])
async def test_shared_deadline_stops_late_embedding_publication_or_scoring(experiment, delays, expected_arm):
    state = experiment(media_ids=[4], limits={"timeout_s": 5})
    state.delays = delays
    with pytest.raises(service.EmbeddingsABTestRunError, match="timeout_s") as error:
        await worker.handle_abtest_job(state.job)
    assert not error.value.retryable
    assert state.db.get_abtest(state.test_id)["status"] == "failed"
    arm, = state.db.get_abtest_arms(state.test_id)
    assert arm["status"] == expected_arm
    assert bool(state.stored) == (expected_arm == "ready")
    assert not state.matches


async def test_deadline_cancels_an_inflight_embedding_and_releases_the_build(experiment, monkeypatch):
    state = experiment(media_ids=[4], limits={"timeout_s": 5})
    loop = asyncio.get_running_loop()
    clock = loop.time
    cancelled = False

    async def delayed(*args, **kwargs):
        nonlocal cancelled
        # Advance the event-loop clock so an actual asyncio timer can interrupt this provider.
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: clock() + 6)
            try:
                for _ in range(3):
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                cancelled = True
                raise
        return [[1.0]]

    monkeypatch.setattr(service, "_embed_texts", delayed)
    with pytest.raises(service.EmbeddingsABTestRunError, match="timeout_s") as error:
        await worker.handle_abtest_job(state.job)
    assert cancelled and not error.value.retryable
    assert state.db.get_abtest_arms(state.test_id)[0]["status"] == "failed"
    assert not state.stored


async def test_unlimited_run_keeps_all_documents_and_queries(experiment):
    state = experiment(media_ids=[4, 3])
    state.delays = [100, 100]
    await worker.handle_abtest_job(state.job)
    assert state.reads == [3, 4]  # Unbounded snapshots retain canonical source order.
    assert state.calls == [["second", "first"], ["one", "two"]]
    assert len(state.matches) == 2
    assert state.db.get_abtest(state.test_id)["status"] == "completed"


async def test_hybrid_reads_only_effective_media(experiment, monkeypatch):
    state = experiment(media_ids=[99, 4, 3], limits={"max_docs": 2}, retrieval={"k": 1, "search_mode": "hybrid"})
    scopes = []

    async def retrieve(config):
        scopes.append(config.as_kwargs()["include_media_ids"])
        return SimpleNamespace(documents=[], errors=[])

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.run_rag_pipeline", retrieve)
    await worker.handle_abtest_job(state.job)
    assert state.reads == [99, 4]
    assert scopes == [[4], [4]]


async def test_late_vector_write_discards_only_the_unpublished_generation(experiment, monkeypatch):
    state = experiment(media_ids=[4], limits={"timeout_s": 2})
    manager = service.get_collection_manager()
    store = manager.store_in_chroma
    state.stored["other_collection"] = ["untouched"]

    def delayed_store(**kwargs):
        store(**kwargs)
        state.now += 3

    monkeypatch.setattr(manager, "store_in_chroma", delayed_store)
    with pytest.raises(service.EmbeddingsABTestRunError, match="timeout_s") as error:
        await worker.handle_abtest_job(state.job)
    assert not error.value.retryable
    assert state.db.get_abtest_arms(state.test_id)[0]["status"] == "failed"
    assert state.stored == {"other_collection": ["untouched"]}
    assert len(state.calls) == 1


async def test_significance_must_finish_within_the_same_budget(experiment, monkeypatch):
    state = experiment(media_ids=[4], limits={"timeout_s": 5}, cleanup_policy={"on_complete": True})
    state.delays = [2, 2]

    def slow_comparison(*args, **kwargs):
        state.now += 1
        return {}

    monkeypatch.setattr(service, "compute_significance", slow_comparison)
    with pytest.raises(service.EmbeddingsABTestRunError, match="timeout_s") as error:
        await worker.handle_abtest_job(state.job)
    assert not error.value.retryable
    assert state.db.get_abtest(state.test_id)["status"] == "failed"
    assert state.stored


async def test_provider_failure_at_deadline_does_not_requeue_the_run(experiment, monkeypatch):
    state = experiment(media_ids=[4], limits={"timeout_s": 1})

    async def late_failure(*args, **kwargs):
        state.now += 2
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(service, "_embed_texts", late_failure)
    with pytest.raises(service.EmbeddingsABTestRunError, match="timeout_s") as error:
        await worker.handle_abtest_job(state.job)
    assert not error.value.retryable
    assert state.db.get_abtest(state.test_id)["status"] == "failed"


@pytest.mark.parametrize("phase", ["media", "provider", "score"])
@pytest.mark.parametrize("elapsed", [0, 2])
async def test_failure_retry_depends_on_remaining_budget(experiment, monkeypatch, phase, elapsed):
    """A failed operation can cross the deadline before the next checkpoint runs."""
    state = experiment(media_ids=[4], limits={"timeout_s": 2, "max_docs": 1})

    def fail(*args, **kwargs):
        state.now += elapsed
        raise OSError("storage unavailable")

    async def unavailable(*args, **kwargs):
        state.now += elapsed
        raise HTTPException(status_code=503, detail="provider unavailable")

    if phase == "provider":
        monkeypatch.setattr(service, "_embed_texts", unavailable)
    elif phase == "media":
        monkeypatch.setattr(worker, "_build_media_db", lambda _: SimpleNamespace(get_media_by_id=fail))
    else:
        monkeypatch.setattr(service, "compute_significance", fail)

    with pytest.raises(service.EmbeddingsABTestRunError) as error:
        await worker.handle_abtest_job(state.job)
    assert error.value.retryable is (elapsed == 0)
    assert ("timeout_s" in str(error.value)) == (elapsed == 2)
    assert state.db.get_abtest(state.test_id)["status"] == ("failed" if elapsed else "running")
    if phase == "provider":
        assert state.db.get_abtest_arms(state.test_id)[0]["status"] == "failed"
