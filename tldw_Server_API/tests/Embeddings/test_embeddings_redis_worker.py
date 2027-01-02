import asyncio
import sys

import pytest

from tldw_Server_API.app.core.Embeddings import redis_pipeline
from tldw_Server_API.app.core.Embeddings.services import redis_worker
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis


@pytest.mark.asyncio
async def test_embeddings_redis_worker_chunking_enqueues_embedding(monkeypatch):
    client = InMemoryAsyncRedis(decode_responses=True)
    streams = redis_pipeline.RedisEmbeddingsQueues(
        streams={
            "chunking": "embeddings:chunking",
            "embedding": "embeddings:embedding",
            "storage": "embeddings:storage",
        },
        groups={
            "chunking": "chunking-workers",
            "embedding": "embedding-workers",
            "storage": "storage-workers",
        },
        dlq_prefix="embeddings:dlq",
    )

    async def fake_chunking(job, payload, **_kwargs):
        return {
            "chunks_path": "chunks.json",
            "total_chunks": 1,
            "chunks_processed": 1,
        }, False

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", fake_chunking)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_progress", lambda *_a, **_k: None)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_job", lambda *_a, **_k: None)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_result", lambda *_a, **_k: None)
    monkeypatch.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *_a: ("model", "provider"))

    fields = {
        "root_job_uuid": "root-1",
        "media_id": "1",
        "user_id": "user1",
        "chunk_size": "1000",
        "chunk_overlap": "200",
    }

    await redis_worker._handle_stage_message(
        stage="chunking",
        message_id="1-0",
        fields=fields,
        client=client,
        streams=streams,
    )

    assert await client.xlen(streams.streams["embedding"]) == 1
    entries = await client.xrange(streams.streams["embedding"], "-", "+")
    assert entries
    _, payload = entries[0]
    assert payload.get("root_job_uuid") == "root-1"
    assert payload.get("chunks_path") == "chunks.json"


@pytest.mark.asyncio
async def test_embeddings_redis_worker_storage_marks_media_complete_after_root(monkeypatch):
    client = InMemoryAsyncRedis(decode_responses=True)
    streams = redis_pipeline.RedisEmbeddingsQueues(
        streams={
            "chunking": "embeddings:chunking",
            "embedding": "embeddings:embedding",
            "storage": "embeddings:storage",
        },
        groups={
            "chunking": "chunking-workers",
            "embedding": "embedding-workers",
            "storage": "storage-workers",
        },
        dlq_prefix="embeddings:dlq",
    )
    call_order: list[tuple[object, ...]] = []

    async def fake_storage(job, payload, **_kwargs):
        return {
            "embedding_count": 1,
            "chunks_processed": 1,
            "total_chunks": 1,
            "embedding_model": "model",
            "embedding_provider": "provider",
        }

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_storage_job", fake_storage)
    monkeypatch.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *_a: ("model", "provider"))
    monkeypatch.setattr(
        redis_worker.jobs_worker,
        "_update_root_job",
        lambda root_uuid, *, status, result=None, error=None: call_order.append(("root", root_uuid, status)),
    )
    monkeypatch.setattr(
        redis_worker.jobs_worker,
        "_mark_media_embeddings_complete",
        lambda *, user_id, media_id: call_order.append(("complete", user_id, media_id)),
    )

    await redis_worker._handle_stage_message(
        stage="storage",
        message_id="1-0",
        fields={
            "root_job_uuid": "root-2",
            "media_id": "2",
            "user_id": "user2",
            "embedding_model": "model",
            "embedding_provider": "provider",
        },
        client=client,
        streams=streams,
    )

    assert call_order == [
        ("root", "root-2", "completed"),
        ("complete", "user2", 2),
    ]


async def _run_a_refused_stage(monkeypatch, stage: str, model: str, provider: str):
    """Run one stage message whose provider or model is refused; no embedding work may start."""
    client = InMemoryAsyncRedis(decode_responses=True)
    streams = redis_pipeline.RedisEmbeddingsQueues(
        streams={
            "chunking": "embeddings:chunking",
            "embedding": "embeddings:embedding",
            "storage": "embeddings:storage",
            "content": "embeddings:content",
        },
        groups={
            "chunking": "chunking-workers",
            "embedding": "embedding-workers",
            "storage": "storage-workers",
            "content": "content-workers",
        },
        dlq_prefix="embeddings:dlq",
    )
    root_calls: list[tuple[object, ...]] = []
    sent: list[tuple[str, dict]] = []

    async def fake_xadd(stream, fields, *_a, **_kw):
        sent.append((stream, dict(fields)))

    monkeypatch.setattr(client, "xadd", fake_xadd)

    def _must_not_run(*_a, **_kw):
        raise AssertionError("a refused provider or model must be refused before any embedding work")

    for name in ("generate_embeddings_for_media", "_handle_custom_content_job", "_artifact_dir"):
        monkeypatch.setattr(redis_worker.jobs_worker, name, _must_not_run)
    monkeypatch.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *_a: (model, provider))
    monkeypatch.setattr(
        redis_worker.jobs_worker,
        "_update_root_job",
        lambda root_uuid, *, status, result=None, error=None: root_calls.append((root_uuid, status, error)),
    )
    monkeypatch.setattr(redis_worker.jobs_worker, "_mark_media_embeddings_error_safely", lambda **_kw: None)

    await redis_worker._handle_stage_message(
        stage=stage,
        message_id="1-0",
        fields={
            "root_job_uuid": "root-9",
            "media_id": "9",
            "user_id": "user9",
            "embedding_model": model,
            "embedding_provider": provider,
            "content": "text",
            "collection_name": "coll",
            "document_id": "doc-1",
        },
        client=client,
        streams=streams,
    )
    return root_calls, sent


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["embedding", "content"], ids=["redis-embedding", "redis-content"])
async def test_worker_fails_an_unimplemented_provider_without_the_fallback(monkeypatch, stage):
    root_calls, sent = await _run_a_refused_stage(monkeypatch, stage, "voyage-3", "voyage")

    assert root_calls == [("root-9", "failed", "Provider 'voyage' not implemented")]
    assert [stream for stream, _ in sent] == [f"embeddings:dlq:{stage}"]
    assert sent[0][1]["error"] == "Provider 'voyage' not implemented"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["embedding", "content"], ids=["redis-embedding", "redis-content"])
async def test_worker_fails_an_admin_denied_model_without_the_fallback(monkeypatch, stage):
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    model = "sentence-transformers/all-MiniLM-L6-v2"
    message = "model_denied: The selected model is disabled by administrator policy."

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    set_llm_provider_overrides_cache_for_tests(
        {"huggingface": LLMProviderOverride(provider="huggingface", denied_models=[model])}
    )

    root_calls, sent = await _run_a_refused_stage(monkeypatch, stage, model, "huggingface")

    assert root_calls == [("root-9", "failed", message)]
    assert [stream for stream, _ in sent] == [f"embeddings:dlq:{stage}"]  # one DLQ send, no retry
    assert sent[0][1]["error"] == message


class _StartupRecorder:
    """Records the store context and the stage loops in the order they run.

    The store yields to the loop before it is entered, as the real forced refresh does, so a stage task created
    before the store is entered runs first.
    """

    def __init__(self) -> None:
        self.events: list[str] = []

    def store(self) -> "_StartupRecorder":
        return self

    async def __aenter__(self) -> None:
        await asyncio.sleep(0)
        self.events.append("store-enter")

    async def __aexit__(self, *_exc: object) -> None:
        self.events.append("store-exit")

    async def worker_loop(self, stage: str, _worker_id: str, _stop_event: asyncio.Event) -> None:
        self.events.append(f"run:{stage}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("embedding", ["store-enter", "run:embedding", "store-exit"]),
        ("content", ["store-enter", "run:content", "store-exit"]),
        (
            "all",
            [
                "store-enter",
                "run:chunking",
                "run:embedding",
                "run:storage",
                "run:content",
                "store-exit",
            ],
        ),
        ("chunking", ["run:chunking"]),
    ],
    ids=["embedding", "content", "all", "chunking"],
)
async def test_main_loads_the_override_store_before_starting_stages(authnz_users_db, monkeypatch, stage, expected):
    authnz_users_db.touch()
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides

    recorder = _StartupRecorder()
    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", recorder.store)
    monkeypatch.setattr(redis_worker, "_worker_loop", recorder.worker_loop)
    monkeypatch.setattr(sys, "argv", ["redis_worker", "--stage", stage])
    monkeypatch.delenv(f"EMBEDDINGS_REDIS_WORKERS_{stage.upper()}", raising=False)

    await redis_worker.main()

    assert recorder.events == expected


@pytest.mark.asyncio
async def test_main_stops_before_any_stage_when_the_api_users_db_is_missing(authnz_users_db, monkeypatch):
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import LLMProviderOverridesRefreshError

    recorder = _StartupRecorder()
    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", recorder.store)
    monkeypatch.setattr(redis_worker, "_worker_loop", recorder.worker_loop)
    monkeypatch.setattr(sys, "argv", ["redis_worker", "--stage", "all"])

    with pytest.raises(LLMProviderOverridesRefreshError):
        await redis_worker.main()

    assert recorder.events == []
    assert not authnz_users_db.exists()


@pytest.mark.asyncio
async def test_main_fails_closed_when_the_store_raises(authnz_users_db, monkeypatch):
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import LLMProviderOverridesRefreshError

    class _Unreadable:
        async def __aenter__(self):
            raise LLMProviderOverridesRefreshError()

        async def __aexit__(self, *_exc):
            return False

    recorder = _StartupRecorder()
    authnz_users_db.touch()
    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", _Unreadable)
    monkeypatch.setattr(redis_worker, "_worker_loop", recorder.worker_loop)
    monkeypatch.setattr(sys, "argv", ["redis_worker", "--stage", "embedding"])

    with pytest.raises(LLMProviderOverridesRefreshError):
        await redis_worker.main()

    assert recorder.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("state", "runs"), [("queued", True), ("missing", True), ("cancelled", False), ("erased", False)])
async def test_stage_does_not_run_after_its_job_was_cancelled_or_erased(monkeypatch, tmp_path, state, runs):
    """The queued message still carries the text, so running it would write erased content back.

    A missing job proves nothing: the worker may use another Jobs database than the API.
    """
    from tldw_Server_API.app.core.DB_Management.jobs_subject_erasure import erase_subject_jobs
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    jobs = JobManager(tmp_path / "jobs.db")
    monkeypatch.setattr(redis_worker.jobs_worker, "_jobs_manager", lambda: jobs)
    root = jobs.create_job(
        domain="embeddings", queue="default", job_type="embeddings_pipeline", payload={}, owner_user_id="7",
    )
    if state == "cancelled":
        assert jobs.cancel_job(root["id"])
    elif state == "erased":
        erase_subject_jobs(jobs, "7")
        erase_subject_jobs(jobs, "7")  # A later attempt must keep the proof.
    elif state == "missing":
        monkeypatch.setattr(redis_worker.jobs_worker, "_jobs_manager", lambda: JobManager(tmp_path / "other.db"))
    ran = []

    async def content(*_args, **_kwargs):
        ran.append(True)
        return {"embedding_count": 1, "chunks_processed": 1}

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", content)
    monkeypatch.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *_a: ("model", "provider"))
    client = InMemoryAsyncRedis(decode_responses=True)
    streams = redis_pipeline.RedisEmbeddingsQueues(
        streams={"content": "embeddings:content"}, groups={"content": "content-workers"}, dlq_prefix="embeddings:dlq",
    )
    await redis_worker._handle_stage_message(
        stage="content", message_id="1-0", client=client, streams=streams,
        fields={"root_job_uuid": root["uuid"], "user_id": "7", "content": "private text", "document_id": "1",
                "collection_name": "c"},
    )
    assert bool(ran) == runs
    # The failure stream would keep the text as well.
    assert await client.xlen(streams.dlq_stream("content")) == 0
