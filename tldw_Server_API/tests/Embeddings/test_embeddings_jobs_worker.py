import asyncio
from contextlib import contextmanager

import pytest

import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.services import jobs_worker
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK


@pytest.mark.asyncio
async def test_embeddings_worker_retryable_backoff_from_result(monkeypatch):
    async def fake_generate_embeddings_for_media(**_kwargs):
        return {
            "status": "error",
            "error": "rate limited",
            "retryable": True,
            "backoff_seconds": 12,
        }

    monkeypatch.setattr(jobs_worker, "generate_embeddings_for_media", fake_generate_embeddings_for_media)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))

    job = {
        "job_type": "content_embeddings",
        "payload": {
            "item_id": 123,
            "content": "example content",
        },
    }

    with pytest.raises(jobs_worker.EmbeddingsJobError) as excinfo:
        await jobs_worker._handle_job(job)

    assert excinfo.value.retryable is True
    assert getattr(excinfo.value, "backoff_seconds", None) == 12


def test_load_media_content_uses_managed_media_database(monkeypatch):
    class _Db:
        def __init__(self) -> None:
            self.closed = False

        def get_media_by_id(
            self,
            media_id,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            assert media_id == 42
            return {"id": media_id, "content": "hello embeddings", "title": "Doc"}

        def close_connection(self) -> None:
            self.closed = True

    db = _Db()
    managed_calls: list[dict[str, object]] = []

    @contextmanager
    def _fake_managed_media_database(client_id, *, initialize=True, **kwargs):
        managed_calls.append(
            {
                "client_id": client_id,
                "initialize": initialize,
                "kwargs": kwargs,
            }
        )
        try:
            yield db
        finally:
            db.close_connection()

    monkeypatch.setattr(jobs_worker, "get_user_media_db_path", lambda user_id: f"/tmp/{user_id}.db")
    monkeypatch.setattr(jobs_worker, "managed_media_database", _fake_managed_media_database, raising=False)
    monkeypatch.setattr(
        jobs_worker,
        "create_media_database",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("legacy raw factory should not be used")),
        raising=False,
    )

    result = jobs_worker._load_media_content(42, "user-42")

    assert result == {
        "media_item": {"id": 42, "content": "hello embeddings", "title": "Doc"},
        "content": {"id": 42, "content": "hello embeddings", "title": "Doc"},
    }
    assert db.closed is True
    assert managed_calls == [
        {
            "client_id": "embeddings_jobs_worker",
            "initialize": False,
            "kwargs": {"db_path": "/tmp/user-42.db"},
        }
    ]


@pytest.mark.asyncio
async def test_embeddings_worker_smoke_queue_to_retrieval(monkeypatch, tmp_path):
    db_path = tmp_path / "jobs.db"
    ensure_jobs_tables(db_path)
    jm = JobManager(db_path)

    job = jm.create_job(
        domain="embeddings",
        queue="default",
        job_type="content_embeddings",
        payload={
            "item_id": 321,
            "content": "hello embeddings",
            "title": "Hello",
        },
        owner_user_id="user1",
    )

    embedding_config = {
        "USER_DB_BASE_DIR": str(tmp_path / "chroma"),
        "embedding_config": {"default_model_id": "test-model"},
        "chroma_client_settings": {"backend": "stub", "use_in_memory_stub": True},
    }
    manager = ChromaDBManager(user_id="user1", user_embedding_config=embedding_config)
    collection_name = "user_user1_media_embeddings"

    async def fake_generate_embeddings_for_media(*, media_id, **_kwargs):
        texts = ["hello embeddings"]
        embeddings = [[0.1, 0.2, 0.3]]
        ids = [f"media_{media_id}_chunk_0"]
        metadatas = [
            {
                "media_id": str(media_id),
                "embedding_model": "test-model",
                "embedding_provider": "test-provider",
            }
        ]
        manager.store_in_chroma(collection_name, texts, embeddings, ids, metadatas)
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    monkeypatch.setattr(jobs_worker, "generate_embeddings_for_media", fake_generate_embeddings_for_media)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))

    cfg = WorkerConfig(
        domain="embeddings",
        queue="default",
        worker_id="worker-test",
        lease_seconds=10,
        renew_threshold_seconds=1,
        renew_jitter_seconds=0,
    )
    sdk = WorkerSDK(jm, cfg)

    async def handler(job_row):
        result = await jobs_worker._handle_job(job_row)
        sdk.stop()
        return result

    await asyncio.wait_for(sdk.run(handler=handler), timeout=1)

    stored = jm.get_job(int(job["id"]))
    assert stored["status"] == "completed"
    assert stored["result"]["embedding_count"] == 1

    collection = manager.get_or_create_collection(collection_name)
    data = collection.get(where={"media_id": "321"}, include=["embeddings"])
    assert data.get("ids")
    assert len(data.get("embeddings") or []) == 1


@pytest.mark.asyncio
async def test_embeddings_worker_content_job_marks_media_processed(monkeypatch):
    captured: dict[str, object] = {}

    async def fake_generate_embeddings_for_media(*, media_id, **_kwargs):
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1, "media_id": media_id}

    monkeypatch.setattr(jobs_worker, "generate_embeddings_for_media", fake_generate_embeddings_for_media)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", lambda *_, **__: None)
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_complete",
        lambda *, user_id, media_id: captured.setdefault("processed", (user_id, media_id)),
    )

    job = {
        "job_type": "content_embeddings",
        "payload": {
            "item_id": 654,
            "content": "hello workspace",
            "title": "Workspace",
        },
        "owner_user_id": "user-654",
    }

    result = await jobs_worker._handle_job(job)

    assert result["embedding_count"] == 1
    assert captured["processed"] == ("user-654", 654)


@pytest.mark.asyncio
async def test_embeddings_worker_custom_content_stores_in_chroma(monkeypatch, tmp_path):
    async def fake_create_embeddings_batch_async(*, texts, provider, model_id, metadata):
        assert texts == ["hello kanban"]
        assert provider == "test-provider"
        assert model_id == "test-model"
        assert metadata.get("user_id") == "1"
        return [[0.1, 0.2, 0.3]]

    stored: dict[str, object] = {}
    created: dict[str, object] = {}

    class FakeChromaDBManager:
        def __init__(self, *, user_id, user_embedding_config):
            created["user_id"] = user_id
            created["user_embedding_config"] = user_embedding_config

        def store_in_chroma(
            self,
            collection_name,
            texts,
            embeddings,
            ids,
            metadatas,
            embedding_model_id_for_dim_check=None,
        ):
            stored["texts"] = texts
            stored["embeddings"] = embeddings
            stored["ids"] = ids
            stored["metadatas"] = metadatas
            stored["collection_name"] = collection_name
            stored["embedding_model_id_for_dim_check"] = embedding_model_id_for_dim_check

    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_batch_async",
        fake_create_embeddings_batch_async,
    )
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))
    monkeypatch.setattr(jobs_worker, "_kanban_card_indexable", lambda **_: True)
    monkeypatch.setattr(
        jobs_worker,
        "_embedding_config_for_user",
        lambda: {"USER_DB_BASE_DIR": str(tmp_path / "test")},
    )
    monkeypatch.setattr(jobs_worker, "ChromaDBManager", FakeChromaDBManager)

    job = {
        "job_type": "content_embeddings",
        "owner_user_id": "1",
        "payload": {
            "item_id": 55,
            "content": "hello kanban",
            "collection_name": "kanban_user_1",
            "document_id": "card_55",
            "metadata": {"card_id": 55, "board_id": 1, "list_id": 2},
            "request_source": "kanban",
            "card_id": 55,
            "card_version": 3,
        },
    }

    result = await jobs_worker._handle_job(job)

    assert result["embedding_count"] == 1
    assert created["user_id"] == "1"
    assert stored["collection_name"] == "kanban_user_1"
    assert stored["ids"] == ["card_55"]
    assert stored["metadatas"][0]["card_id"] == 55
    assert stored["embedding_model_id_for_dim_check"] == "test-model"


@pytest.mark.asyncio
async def test_embeddings_worker_storage_uses_user_scoped_chroma_manager(monkeypatch, tmp_path):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = artifact_dir / "chunks.json"
    embeddings_path = artifact_dir / "embeddings.json"

    chunks_path.write_text(
        '[{"text": "hello embeddings", "index": 0, "start": 0, "end": 16}]',
        encoding="utf-8",
    )
    embeddings_path.write_text(
        '{"embeddings": [[0.1, 0.2, 0.3]], "embedding_model": "test-model", "embedding_provider": "test-provider"}',
        encoding="utf-8",
    )

    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *_, **__: artifact_dir)
    monkeypatch.setattr(
        jobs_worker,
        "_load_media_content",
        lambda *_: {"media_item": {"title": "Doc", "author": "A"}, "content": {"content": "hello embeddings"}},
    )
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", lambda *_, **__: None)
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: {"USER_DB_BASE_DIR": str(tmp_path)})

    captured: dict[str, object] = {}

    class FakeChromaDBManager:
        def __init__(self, *, user_id, user_embedding_config):
            captured["user_id"] = user_id
            captured["user_embedding_config"] = user_embedding_config

        def close(self):
            pass

        def publish_media_vectors(self, media_id, generation, *, texts, embeddings, metadatas, model):
            captured["media_id"] = media_id
            captured["texts"] = texts
            captured["embeddings"] = embeddings
            captured["metadatas"] = metadatas
            captured["embedding_model_id_for_dim_check"] = model

    monkeypatch.setattr(jobs_worker, "ChromaDBManager", FakeChromaDBManager)

    result = await jobs_worker._handle_storage_job(
        job={"id": 1, "uuid": "job-1"},
        payload={},
        media_id=42,
        user_id="user-42",
        embedding_model="test-model",
        embedding_provider="test-provider",
        root_uuid=None,
    )

    assert result["embedding_count"] == 1
    assert captured["user_id"] == "user-42"
    assert captured["media_id"] == 42  # nosec B101
    assert captured["embedding_model_id_for_dim_check"] == "test-model"
    assert captured["metadatas"][0]["chunk_type"] == "text"


@pytest.mark.asyncio
async def test_embeddings_worker_storage_uses_first_normalized_chunk_type(monkeypatch, tmp_path):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = artifact_dir / "chunks.json"
    embeddings_path = artifact_dir / "embeddings.json"

    chunks_path.write_text(
        (
            '[{"text": "hello embeddings", "chunk_type": "   ", "metadata": {"kind": "code_fence"}, '
            '"index": 0, "start": 0, "end": 16}]'
        ),
        encoding="utf-8",
    )
    embeddings_path.write_text(
        '{"embeddings": [[0.1, 0.2, 0.3]], "embedding_model": "test-model", "embedding_provider": "test-provider"}',
        encoding="utf-8",
    )

    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *_, **__: artifact_dir)
    monkeypatch.setattr(
        jobs_worker,
        "_load_media_content",
        lambda *_: {"media_item": {"title": "Doc", "author": "A"}, "content": {"content": "hello embeddings"}},
    )
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", lambda *_, **__: None)
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: {"USER_DB_BASE_DIR": str(tmp_path)})

    captured: dict[str, object] = {}

    class FakeChromaDBManager:
        def __init__(self, *, user_id, user_embedding_config):
            captured["user_id"] = user_id
            captured["user_embedding_config"] = user_embedding_config

        def close(self):
            pass

        def publish_media_vectors(self, media_id, generation, *, texts, embeddings, metadatas, model):
            captured["media_id"] = media_id
            captured["texts"] = texts
            captured["embeddings"] = embeddings
            captured["metadatas"] = metadatas
            captured["embedding_model_id_for_dim_check"] = model

    monkeypatch.setattr(jobs_worker, "ChromaDBManager", FakeChromaDBManager)

    result = await jobs_worker._handle_storage_job(
        job={"id": 1, "uuid": "job-1"},
        payload={},
        media_id=42,
        user_id="user-42",
        embedding_model="test-model",
        embedding_provider="test-provider",
        root_uuid=None,
    )

    assert result["embedding_count"] == 1
    assert captured["metadatas"][0]["chunk_type"] == "code"


def test_normalize_chunk_type_logs_noncritical_failures(monkeypatch):
    debug_calls: list[tuple[str, tuple[object, ...]]] = []

    def fail_normalization(_value):
        raise ValueError("bad chunk metadata")

    monkeypatch.setattr(jobs_worker.Chunker, "normalize_chunk_type", fail_normalization)
    monkeypatch.setattr(
        jobs_worker.logger,
        "debug",
        lambda message, *args: debug_calls.append((message, args)),
    )

    result = jobs_worker._normalize_chunk_type({"bad": "metadata"})

    assert result is None
    assert debug_calls
    assert "Failed to normalize chunk type candidate" in debug_calls[0][0]


@pytest.mark.asyncio
async def test_embeddings_worker_storage_rejects_malformed_idempotent_artifact(monkeypatch, tmp_path):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    storage_path = artifact_dir / "storage.json"
    storage_path.write_text('["bad-shape"]', encoding="utf-8")

    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *_, **__: artifact_dir)

    with pytest.raises(jobs_worker.EmbeddingsJobError) as excinfo:
        await jobs_worker._handle_storage_job(
            job={"id": 2, "uuid": "job-2"},
            payload={},
            media_id=77,
            user_id="user-77",
            embedding_model="test-model",
            embedding_provider="test-provider",
            root_uuid=None,
        )

    assert "Storage artifact invalid for idempotent reuse" in str(excinfo.value)
    assert excinfo.value.retryable is False


@pytest.mark.asyncio
async def test_embeddings_worker_content_job_delays_complete_until_root_bookkeeping(monkeypatch):
    call_order: list[tuple[object, ...]] = []
    captured: dict[str, object] = {}

    async def fake_generate_embeddings_for_media(*, media_id, **_kwargs):
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1, "media_id": media_id}

    def fake_update_root_job(root_uuid, *, status, result=None, error=None):
        call_order.append(("root", root_uuid, status, result, error))
        if status == "completed":
            raise RuntimeError("root update failed")

    monkeypatch.setattr(jobs_worker, "generate_embeddings_for_media", fake_generate_embeddings_for_media)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", lambda *_, **__: None)
    monkeypatch.setattr(jobs_worker, "_update_root_job", fake_update_root_job)
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_complete",
        lambda *, user_id, media_id: call_order.append(("complete", user_id, media_id)),
    )
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_error",
        lambda *, user_id, media_id, error_message: captured.setdefault(
            "error",
            (user_id, media_id, error_message),
        ),
    )

    job = {
        "job_type": "content_embeddings",
        "payload": {
            "item_id": 808,
            "content": "bookkeeping failure",
            "root_job_uuid": "root-808",
        },
        "owner_user_id": "user-808",
    }

    with pytest.raises(RuntimeError, match="root update failed"):
        await jobs_worker._handle_job(job)

    assert ("complete", "user-808", 808) not in call_order
    assert "error" not in captured  # nosec B101


@pytest.mark.asyncio
async def test_embeddings_worker_storage_marks_media_complete_after_root_bookkeeping(monkeypatch):
    call_order: list[tuple[object, ...]] = []

    async def fake_handle_storage_job(_job, _payload, **_kwargs):
        return {
            "embedding_count": 1,
            "chunks_processed": 1,
            "total_chunks": 1,
            "embedding_model": "test-model",
            "embedding_provider": "test-provider",
        }

    monkeypatch.setattr(jobs_worker, "_handle_storage_job", fake_handle_storage_job)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))
    monkeypatch.setattr(
        jobs_worker,
        "_update_root_job",
        lambda root_uuid, *, status, result=None, error=None: call_order.append(("root", root_uuid, status)),
    )
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_complete",
        lambda *, user_id, media_id: call_order.append(("complete", user_id, media_id)),
    )

    job = {
        "job_type": "embeddings_storage",
        "payload": {
            "media_id": 909,
            "root_job_uuid": "root-909",
        },
        "owner_user_id": "user-909",
    }

    result = await jobs_worker._handle_job(job)

    assert result["embedding_count"] == 1
    assert call_order == [
        ("root", "root-909", "completed"),
        ("complete", "user-909", 909),
    ]


@pytest.mark.asyncio
async def test_embeddings_worker_chunking_skip_delays_complete_until_root_bookkeeping(monkeypatch):
    call_order: list[tuple[object, ...]] = []
    captured: dict[str, object] = {}

    async def fake_handle_chunking_job(_job, _payload, **_kwargs):
        return ({"chunks_processed": 0, "total_chunks": 0}, True)

    def fake_update_root_job(root_uuid, *, status, result=None, error=None):
        call_order.append(("root", root_uuid, status, result, error))
        if status == "completed":
            raise RuntimeError("root update failed")

    monkeypatch.setattr(jobs_worker, "_handle_chunking_job", fake_handle_chunking_job)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("test-model", "test-provider"))
    monkeypatch.setattr(jobs_worker, "_update_root_job", fake_update_root_job)
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_complete",
        lambda *, user_id, media_id: call_order.append(("complete", user_id, media_id)),
    )
    monkeypatch.setattr(
        jobs_worker,
        "_mark_media_embeddings_error",
        lambda *, user_id, media_id, error_message: captured.setdefault(
            "error",
            (user_id, media_id, error_message),
        ),
    )

    job = {
        "job_type": "embeddings_chunking",
        "payload": {
            "media_id": 707,
            "root_job_uuid": "root-707",
        },
        "owner_user_id": "user-707",
    }

    with pytest.raises(RuntimeError, match="root update failed"):
        await jobs_worker._handle_job(job)

    assert ("complete", "user-707", 707) not in call_order
    assert "error" not in captured  # nosec B101


async def _run_a_refused_job(monkeypatch, job_type: str, model: str, provider: str):
    """Run one job whose provider or model is refused; no embedding work may start."""
    root_calls: list[dict[str, object]] = []

    def _must_not_run(*_a, **_kw):
        raise AssertionError("a refused provider or model must be refused before any embedding work")

    for name in ("generate_embeddings_for_media", "_handle_custom_content_job", "_artifact_dir"):
        monkeypatch.setattr(jobs_worker, name, _must_not_run)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: (model, provider))
    monkeypatch.setattr(
        jobs_worker,
        "_update_root_job",
        lambda root_uuid, **kwargs: root_calls.append({"root": root_uuid, **kwargs}),
    )
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", lambda **_kw: None)

    job = {
        "job_type": job_type,
        "owner_user_id": "user-1",
        "payload": {
            "media_id": 5,
            "root_job_uuid": "root-1",
            "embedding_model": model,
            "embedding_provider": provider,
            "content": "text",
            "collection_name": "coll",
            "document_id": "doc-1",
        },
    }

    with pytest.raises(jobs_worker.EmbeddingsJobError) as excinfo:
        await jobs_worker._handle_job(job)
    return excinfo.value, root_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_type",
    ["embeddings_embedding", "content_embeddings"],
    ids=["jobs-embedding", "jobs-content"],
)
async def test_worker_fails_an_unimplemented_provider_without_the_fallback(monkeypatch, job_type):
    error, root_calls = await _run_a_refused_job(monkeypatch, job_type, "voyage-3", "voyage")

    assert error.retryable is False
    assert str(error) == "Provider 'voyage' not implemented"
    assert root_calls == []  # nosec B101


DENIED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENIED_MESSAGE = "model_denied: The selected model is disabled by administrator policy."


def _deny_the_huggingface_model(monkeypatch) -> None:
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    set_llm_provider_overrides_cache_for_tests(
        {"huggingface": LLMProviderOverride(provider="huggingface", denied_models=[DENIED_MODEL])}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_type",
    ["embeddings_embedding", "content_embeddings"],
    ids=["jobs-embedding", "jobs-content"],
)
async def test_worker_fails_an_admin_denied_model_without_the_fallback(monkeypatch, job_type):
    _deny_the_huggingface_model(monkeypatch)

    error, root_calls = await _run_a_refused_job(monkeypatch, job_type, DENIED_MODEL, "huggingface")

    assert error.retryable is False
    assert str(error) == DENIED_MESSAGE
    assert root_calls == []  # nosec B101



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_type",
    ["embeddings_embedding", "content_embeddings"],
    ids=["jobs-embedding", "jobs-content"],
)
async def test_worker_fails_a_denied_tagged_local_api_model(monkeypatch, job_type):
    """An Ollama-style tag is part of the model id: the denial applies to local_api, not to a provider named by it."""
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    tagged = "nomic-embed-text:latest"
    set_llm_provider_overrides_cache_for_tests(
        {"local_api": LLMProviderOverride(provider="local_api", denied_models=[tagged])}
    )

    error, root_calls = await _run_a_refused_job(monkeypatch, job_type, tagged, "local_api")

    assert error.retryable is False
    assert str(error) == DENIED_MESSAGE
    assert root_calls == []  # nosec B101

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "job_type",
    ["embeddings_embedding", "content_embeddings"],
    ids=["jobs-embedding", "jobs-custom-content"],
)
async def test_worker_does_not_retry_a_denied_fallback_model(monkeypatch, tmp_path, job_type):
    from fastapi import HTTPException

    _deny_the_huggingface_model(monkeypatch)
    real_batch = emb_runtime.create_embeddings_batch_async
    calls: list[tuple[str, str]] = []

    async def _primary_fails(*, texts, provider, model_id, metadata):
        calls.append((provider, model_id))
        if provider != "huggingface":
            raise HTTPException(status_code=500, detail="upstream failed")
        return await real_batch(texts=texts, provider=provider, model_id=model_id, metadata=metadata)

    monkeypatch.setattr(emb_runtime, "create_embeddings_batch_async", _primary_fails)
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("text-embedding-3-small", "openai"))
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *_a: tmp_path)
    (tmp_path / "chunks.json").write_text('[{"text": "chunk"}]')
    monkeypatch.setattr(jobs_worker, "_update_root_job", lambda *_a, **_kw: None)
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", lambda **_kw: None)
    job = {
        "job_type": job_type,
        "owner_user_id": "user-1",
        "payload": {"media_id": 5, "content": "text", "collection_name": "coll", "document_id": "doc-1"},
    }

    with pytest.raises(jobs_worker.EmbeddingsJobError) as excinfo:
        await jobs_worker._handle_job(job)

    expected_calls = [("openai", "text-embedding-3-small")]
    if job_type == "content_embeddings":
        # Custom content has no media preparation step. Its batch enforces the policy.
        expected_calls.append(("huggingface", DENIED_MODEL))
    assert calls == expected_calls
    assert excinfo.value.retryable is False
    assert str(excinfo.value) == DENIED_MESSAGE


@pytest.mark.asyncio
async def test_a_media_content_job_fails_a_denied_fallback_with_its_code_and_message(monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings import media_embeddings

    _deny_the_huggingface_model(monkeypatch)
    real_batch = emb_runtime.create_embeddings_batch_async

    async def _primary_fails(*, texts, provider, model_id, metadata):
        if provider != "huggingface":
            raise HTTPException(status_code=500, detail="upstream failed")
        return await real_batch(texts=texts, provider=provider, model_id=model_id, metadata=metadata)

    monkeypatch.setattr(emb_runtime, "create_embeddings_batch_async", _primary_fails)
    monkeypatch.setattr(
        media_embeddings, "chunk_media_content", lambda *_a, **_kw: [{"text": "hello", "index": 0, "start": 0, "end": 5}]
    )
    monkeypatch.setattr(jobs_worker, "_resolve_model_provider", lambda *_: ("text-embedding-3-small", "openai"))
    monkeypatch.setattr(jobs_worker, "_update_root_job", lambda *_a, **_kw: None)
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", lambda **_kw: None)
    job = {"job_type": "content_embeddings", "owner_user_id": "user-1", "payload": {"media_id": 5, "content": "text"}}

    with pytest.raises(jobs_worker.EmbeddingsJobError) as excinfo:
        await jobs_worker._handle_job(job)

    assert excinfo.value.retryable is False
    assert str(excinfo.value) == DENIED_MESSAGE


class _RecordingStore:
    """A store context that yields to the loop before it is entered, as the real forced refresh does."""

    def __init__(self, order: list[str]) -> None:
        self.order = order

    async def __aenter__(self) -> None:
        await asyncio.sleep(0)
        self.order.append("store-enter")

    async def __aexit__(self, *_exc: object) -> None:
        self.order.append("store-exit")


@pytest.mark.asyncio
async def test_main_loads_the_override_store_before_taking_jobs(authnz_users_db, monkeypatch):
    authnz_users_db.touch()
    import tldw_Server_API.app.core.Moderation.gateway_hooks as gateway_hooks
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides

    order: list[str] = []

    class _SDK:
        def __init__(self, *_a, **_kw) -> None:
            pass

        async def run(self, *, handler, on_failed=None, **_kwargs) -> None:
            assert handler is jobs_worker._handle_job
            assert callable(on_failed)
            order.append("run")

    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", lambda: _RecordingStore(order))
    monkeypatch.setattr(gateway_hooks, "register_moderation_gateway_hooks", lambda *, worker: order.append("hooks" if worker else "api"))
    monkeypatch.setattr(jobs_worker, "WorkerSDK", _SDK)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: object())

    await jobs_worker.main()

    assert order == ["hooks", "store-enter", "run", "store-exit"]


class _UnreadableStore:
    async def __aenter__(self):
        from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
            LLMProviderOverridesRefreshError,
        )

        raise LLMProviderOverridesRefreshError()

    async def __aexit__(self, *exc):
        return False


async def _enter_store_and_capture_errors(store: object) -> str:
    """Enter ``store`` as a worker does; expect the refresh error and return what was logged at ERROR."""
    import contextlib

    from loguru import logger as loguru_logger

    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import LLMProviderOverridesRefreshError

    messages: list[str] = []
    sink = loguru_logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        with pytest.raises(LLMProviderOverridesRefreshError):
            async with contextlib.AsyncExitStack() as stack:
                await jobs_worker._enter_override_store(stack, store)
    finally:
        loguru_logger.remove(sink)
    return "".join(messages)


_SETTING_NAMES = ("AUTH_MODE", "DATABASE_URL", "SINGLE_USER_API_KEY", "JWT_SECRET_KEY")


@pytest.mark.asyncio
async def test_a_worker_that_cannot_read_the_override_store_names_the_settings_it_needs(authnz_users_db):
    authnz_users_db.touch()  # the file check passes, so the store itself is what fails
    text = await _enter_store_and_capture_errors(_UnreadableStore())
    for name in _SETTING_NAMES:
        assert name in text
    assert "users.db was not found" not in text


@pytest.mark.asyncio
async def test_a_worker_whose_auth_settings_do_not_load_names_the_settings_it_needs(authnz_users_db, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    authnz_users_db.touch()
    for name in ("SINGLE_USER_API_KEY", "SINGLE_USER_TEST_API_KEY", "API_KEY"):
        monkeypatch.delenv(name, raising=False)  # no key at all: the settings refuse to load (ValueError)
    reset_settings()
    order: list[str] = []
    text = await _enter_store_and_capture_errors(_RecordingStore(order))
    for name in _SETTING_NAMES:
        assert name in text
    assert order == []


@pytest.mark.asyncio
async def test_single_user_with_a_postgres_url_still_needs_the_api_users_db(monkeypatch, tmp_path):
    """AuthNZ ignores a PostgreSQL URL in single-user mode and opens ./Databases/users.db, so the check must too."""
    import tldw_Server_API.app.core.AuthNZ.database as authnz_database
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    # Outside tests: the fallback keeps a PostgreSQL URL under pytest so integration tests can use one.
    monkeypatch.setattr(authnz_database, "is_test_mode", lambda: False)
    monkeypatch.setattr(authnz_database, "is_explicit_pytest_runtime", lambda: False)
    monkeypatch.delenv("TLDW_USER_DB_BACKEND", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@postgres:5432/tldw_users")
    reset_settings()
    try:
        order: list[str] = []
        text = await _enter_store_and_capture_errors(_RecordingStore(order))
    finally:
        monkeypatch.undo()
        reset_settings()
    assert "users.db was not found" in text
    assert order == []
    assert not (tmp_path / "Databases" / "users.db").exists()


@pytest.mark.asyncio
async def test_main_stops_before_the_store_when_the_api_users_db_is_missing(authnz_users_db, monkeypatch):
    import tldw_Server_API.app.core.Moderation.gateway_hooks as gateway_hooks
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides
    from loguru import logger as loguru_logger

    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import LLMProviderOverridesRefreshError

    order: list[str] = []
    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", lambda: _RecordingStore(order))
    monkeypatch.setattr(gateway_hooks, "register_moderation_gateway_hooks", lambda *, worker: None)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: pytest.fail("a job manager was built"))
    messages: list[str] = []
    sink = loguru_logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        with pytest.raises(LLMProviderOverridesRefreshError):
            await jobs_worker.main()
    finally:
        loguru_logger.remove(sink)

    text = "".join(messages)
    assert "users.db was not found" in text
    assert str(authnz_users_db) in text
    assert order == []
    assert not authnz_users_db.exists()


@pytest.mark.asyncio
async def test_an_existing_api_users_db_lets_the_worker_enter_the_store(authnz_users_db):
    import contextlib

    order: list[str] = []
    authnz_users_db.touch()
    async with contextlib.AsyncExitStack() as stack:
        await jobs_worker._enter_override_store(stack, _RecordingStore(order))
    assert order == ["store-enter", "store-exit"]


@pytest.mark.asyncio
async def test_main_fails_closed_when_the_store_raises(authnz_users_db, monkeypatch):
    import tldw_Server_API.app.core.Moderation.gateway_hooks as gateway_hooks
    import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as overrides
    from loguru import logger as loguru_logger

    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import LLMProviderOverridesRefreshError

    authnz_users_db.touch()
    monkeypatch.setattr(overrides, "standalone_llm_provider_overrides", _UnreadableStore)
    monkeypatch.setattr(gateway_hooks, "register_moderation_gateway_hooks", lambda *, worker: None)
    monkeypatch.setattr(jobs_worker, "WorkerSDK", lambda *_a, **_k: pytest.fail("the worker SDK was built"))
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: object())
    messages: list[str] = []
    sink = loguru_logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        with pytest.raises(LLMProviderOverridesRefreshError):
            await jobs_worker.main()
    finally:
        loguru_logger.remove(sink)

    assert "AUTH_MODE" in "".join(messages)
