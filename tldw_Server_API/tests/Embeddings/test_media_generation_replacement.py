"""Public media generation semantics with a real, reopened Chroma index."""

from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import media_embeddings as status_routes
from tldw_Server_API.app.api.v1.endpoints.media import reprocess
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.media_vector_publication import reserve_media_generation
from tldw_Server_API.app.core.Embeddings import media_embeddings, provider_runtime
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.services import jobs_worker, redis_worker
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis


@pytest.mark.asyncio
@pytest.mark.parametrize("staged", ["inline", "http", "jobs", "redis"])
async def test_success_replaces_only_requested_media_generation(tmp_path, monkeypatch, staged):
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    source = {"media_item": {"type": "audio"}, "content": {}}
    api = FastAPI()
    api.include_router(status_routes.router, prefix="/api/v1")
    api.include_router(reprocess.router, prefix="/api/v1/media")

    async def owner():
        return User(id=43, username="fixture", email="fixture@example.test", is_active=True)

    api.dependency_overrides[status_routes.get_request_user] = owner
    for route in [*status_routes.router.routes, *reprocess.router.routes]:
        if getattr(route, "endpoint", None) in {status_routes.get_embeddings_status, reprocess.reprocess_media_item}:
            for dep in route.dependencies:
                api.dependency_overrides[dep.dependency] = lambda: None
    db_file = tmp_path / "media.db"

    def media_db():
        with jobs_worker.managed_media_database(client_id="fixture", db_path=str(db_file)) as db:
            yield db

    api.dependency_overrides[status_routes.get_media_db_for_user] = media_db
    with jobs_worker.managed_media_database(client_id="fixture", db_path=str(db_file)) as db:
        for unique in ("main", "other"):
            db.add_media_with_keywords(title=unique, url=f"urn:reindex:{unique}", media_type="audio", content=unique)
    redis = InMemoryAsyncRedis(decode_responses=True)
    queues = redis_worker.redis_pipeline.load_queues()
    settled = Mock()
    for callback in ("_update_root_progress", "_update_root_result", "_mark_media_embeddings_complete"):
        monkeypatch.setattr(jobs_worker, callback, Mock())
    monkeypatch.setattr(jobs_worker, "_update_root_job", settled)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *args: artifacts)
    monkeypatch.setattr(jobs_worker, "_load_media_content", lambda *args: source)

    def chunks(text, *_):
        if staged == "http":
            text = source["content"]["content"]
            if not text:
                return []
        return [{"text": part, "index": i, "start": i, "end": i + 1} for i, part in enumerate(text.split("|"))]

    monkeypatch.setattr(media_embeddings, "chunk_media_content", chunks)
    monkeypatch.setattr(jobs_worker, "chunk_media_content", chunks)
    monkeypatch.setattr(
        provider_runtime,
        "create_embeddings_batch_async",
        AsyncMock(side_effect=lambda texts, **kwargs: [[1.0, 0.0] for _ in texts]),
    )

    async def generate(mid, text):
        source["content"]["content"] = text
        if staged == "http":
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
                response = await client.post(
                    f"/api/v1/media/{mid}/reprocess",
                    json={
                        "perform_chunking": False,
                        "generate_embeddings": True,
                        "force_regenerate_embeddings": True,
                        "embedding_model": "fixture",
                        "embedding_provider": "openai",
                    },
                )
                assert response.status_code == 200, response.text  # nosec B101
                status = await client.get(f"/api/v1/media/{mid}/embeddings/status")
                return status.json()["embedding_count"] or 0
        if staged == "inline":
            result = await media_embeddings.generate_embeddings_for_media(mid, source, "fixture", "openai", 10, 0, "43")
            assert result["status"] == "success", result  # nosec B101
        elif staged == "redis":
            fields = {
                "media_id": mid,
                "user_id": "43",
                "root_job_uuid": "fixture",
                "force_regenerate": "true",
                "embedding_model": "fixture",
                "embedding_provider": "openai",
                "media_generation": str(reserve_media_generation("43", config)),
            }
            stage = "chunking"
            while True:
                await redis_worker._handle_stage_message(
                    stage=stage, message_id="1-0", fields=fields, client=redis, streams=queues
                )
                if stage == "storage" or not text:
                    return settled.call_args.kwargs["result"]["embedding_count"]
                stage = "embedding" if stage == "chunking" else "storage"
                entries = await redis.xrange(queues.streams[stage])
                fields = entries[-1][1]
        else:
            args = {
                "job": {"id": mid},
                "payload": {"force_regenerate": True, "media_generation": reserve_media_generation("43", config)},
                "media_id": mid,
                "user_id": "43",
                "root_uuid": None,
            }
            result, skip = await jobs_worker._handle_chunking_job(**args, chunk_size=10, chunk_overlap=0)
            if skip:
                return result["total_chunks"]
            model = {"embedding_model": "fixture", "embedding_provider": "openai"}
            await jobs_worker._handle_embedding_job(**args, **model, chunk_size=10, chunk_overlap=0)
            result = await jobs_worker._handle_storage_job(**args, **model)
        return result["embedding_count"]

    assert await generate(2, "independent") == 1  # nosec B101
    assert await generate(1, "original|old middle|old tail") == 3  # nosec B101
    from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCache, get_shared_cache

    for text, expected in (("replacement", ["replacement"]), ("", [])):
        cache = get_shared_cache(SemanticCache, namespace="43", similarity_threshold=0.9, ttl=60, max_size=5)
        await cache.set("original query", [{"id": "media_1_chunk_2", "content": "old tail"}])
        assert (await cache.get("original query", use_semantic=False))[0]["content"] == "old tail"  # nosec B101
        assert await generate(1, text) == len(expected)  # nosec B101
        assert await cache.get("original query", use_semantic=False) is None  # nosec B101
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
            status = await client.get("/api/v1/media/1/embeddings/status")
            assert status.status_code == 200, status.text  # nosec B101
            assert status.json()["has_embeddings"] == bool(expected)  # nosec B101
            assert (status.json()["embedding_count"] or 0) == len(expected)  # nosec B101
        with ChromaDBManager("43", config) as manager:
            collection = manager.get_collection("user_43_media_embeddings")
            results = collection.query(query_embeddings=[[1.0, 0.0]], n_results=3, where={"media_id": "1"})
            assert results["documents"] == [expected]  # nosec B101
            assert collection.get(where={"media_id": "1"}, include=["documents"])["documents"] == expected  # nosec B101
            assert collection.get(where={"media_id": "2"}, include=["documents"])["documents"] == ["independent"]  # nosec B101


@pytest.mark.asyncio
async def test_late_provider_result_cannot_replace_newer_media(tmp_path, monkeypatch):
    import asyncio

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    started, release = asyncio.Event(), asyncio.Event()

    async def embed(texts, **kwargs):
        if texts == ["older"]:
            started.set()
            await release.wait()
        return [[1.0, 0.0]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    monkeypatch.setattr(
        media_embeddings,
        "chunk_media_content",
        lambda text, *_: [{"text": text, "index": 0, "start": 0, "end": len(text)}],
    )

    def generate(text):
        return media_embeddings.generate_embeddings_for_media(
            1, {"media_item": {"type": "audio"}, "content": text}, "fixture", "openai", 10, 0, "43"
        )

    older = asyncio.create_task(generate("older"))
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        assert (await generate("newer"))["status"] == "success"  # nosec B101
    finally:
        release.set()
        await older
    with ChromaDBManager("43", config) as manager:
        collection = manager.get_collection("user_43_media_embeddings")
        assert collection.get(include=["documents"])["documents"] == ["newer"]  # nosec B101


def _publish(manager, number, words, dimension=2, media=1):
    manager.publish_media_vectors(
        media,
        number,
        texts=words,
        embeddings=[[1.0] * dimension for _ in words],
        metadatas=[{"media_id": str(media)} for _ in words],
        model="fixture",
    )


def test_failed_replacement_restores_exact_prior_generation_and_recovers_after_failed_undo(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as publication
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    name = "user_43_media_embeddings"
    with ChromaDBManager("43", config) as manager:
        _publish(manager, 1, ["first", "second", "third"])
        _publish(manager, 2, ["independent"], media=2)
        old = manager.get_collection(name).get(include=["documents", "metadatas", "embeddings"])
        with pytest.raises(ValueError, match="dimension mismatch"):
            _publish(manager, 3, ["wrong model"], dimension=3)
        with monkeypatch.context() as mp:
            original_write = manager.store_in_chroma

            def write_then_fail(*args, **kwargs):
                original_write(*args, **kwargs)
                raise OSError("simulated failure after durable upsert")

            mp.setattr(manager, "store_in_chroma", write_then_fail)
            with pytest.raises(OSError, match="after durable upsert"):
                _publish(manager, 3, ["short"])

            def unavailable_undo(*_args):
                raise OSError("temporarily unavailable rollback")

            mp.setattr(publication, "_restore", unavailable_undo)
            with pytest.raises(OSError, match="unavailable rollback"):
                _publish(manager, 3, ["short"])

    with pytest.raises(ChromaStorageError, match="recovery_required"):
        ChromaDBManager("43", config, existing_only=True)
    with ChromaDBManager("43", config) as manager:
        recovered = manager.get_collection(name).get(include=["documents", "metadatas", "embeddings"])
        assert recovered["ids"] == old["ids"] or set(recovered["ids"]) == set(old["ids"])  # nosec B101

        def by_id(result):
            return {
                k: (d, m, v.tolist())
                for k, d, m, v in zip(
                    result["ids"], result["documents"], result["metadatas"], result["embeddings"], strict=True
                )
            }

        assert by_id(recovered) == by_id(old)  # nosec B101
        _publish(manager, 3, ["retry"])
        _publish(manager, 4, [])
        with pytest.raises(ValueError, match="superseded"):
            _publish(manager, 3, ["delayed retry"])
        assert manager.get_collection(name).get(include=["documents"])["documents"] == ["independent"]  # nosec B101


def test_interrupted_writer_restores_previous_generation_on_process_restart(tmp_path, monkeypatch):
    import subprocess  # nosec B404
    import sys

    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    with ChromaDBManager("43", config) as manager:
        _publish(manager, 1, ["first", "second", "third"])
        _publish(manager, 2, ["independent"], media=2)
    script = """
import os, sys
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
m = ChromaDBManager("43", {"USER_DB_BASE_DIR": sys.argv[1], "chroma_client_settings": {"backend":"persistent"}})
original = m.store_in_chroma
def stop_after_write(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(24)
m.store_in_chroma = stop_after_write
m.publish_media_vectors(1, 3, texts=["unfinished"], embeddings=[[0.0,1.0]], metadatas=[{"media_id":"1"}], model="fixture")
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=30, check=False)  # nosec B603
    assert child.returncode == 24  # nosec B101
    with ChromaDBManager("43", config) as manager:
        collection = manager.get_collection("user_43_media_embeddings")
        assert sorted(collection.get(include=["documents"])["documents"]) == ["first", "independent", "second", "third"]  # nosec B101


def test_failed_undo_blocks_reads_even_inside_the_original_storage_session(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as publication
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    with ChromaDBManager("43", config) as manager:
        _publish(manager, 1, ["original", "tail"])
        with manager.storage_access():
            collection = manager.get_collection("user_43_media_embeddings")
            with monkeypatch.context() as mp:
                writer = manager.store_in_chroma

                def interrupted(*args, **kwargs):
                    writer(*args, **kwargs)
                    raise OSError("write incomplete")

                mp.setattr(manager, "store_in_chroma", interrupted)
                mp.setattr(publication, "_restore", lambda *_: (_ for _ in ()).throw(OSError("undo unavailable")))
                with pytest.raises(OSError, match="undo unavailable"):
                    _publish(manager, 2, ["partial"])
                with pytest.raises(ChromaStorageError, match="recovery_required"):
                    collection.get()
        assert sorted(collection.get()["documents"]) == ["original", "tail"]  # nosec B101


@pytest.mark.asyncio
async def test_redis_late_empty_attempt_keeps_newer_ready_state_and_root_count(tmp_path, monkeypatch):
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *args: tmp_path)
    monkeypatch.setattr(jobs_worker, "_load_media_content", lambda *args: {"media_item": {"type": "audio"}})
    completed, failed, roots = Mock(), Mock(), Mock()
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_complete", completed)
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", failed)
    monkeypatch.setattr(jobs_worker, "_update_root_job", roots)
    monkeypatch.setattr(jobs_worker, "_update_root_progress", Mock())
    with ChromaDBManager("43", config) as manager:
        _publish(manager, 2, ["newer", "still searchable"])
    await redis_worker._handle_stage_message(
        stage="chunking",
        message_id="1-0",
        streams=redis_worker.redis_pipeline.load_queues(),
        client=InMemoryAsyncRedis(decode_responses=True),
        fields={
            "root_job_uuid": "delayed",
            "user_id": "43",
            "media_id": 1,
            "media_generation": 1,
            "embedding_model": "fixture",
            "embedding_provider": "openai",
        },
    )
    assert roots.call_args.kwargs["result"]["embedding_count"] == 2  # nosec B101
    assert roots.call_args.kwargs["result"]["superseded"]  # nosec B101
    completed.assert_not_called()
    failed.assert_not_called()


def test_recovery_cannot_rewrite_independently_restored_collection(tmp_path, monkeypatch):
    import shutil

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as publication
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path / "original"), "chroma_client_settings": {"backend": "persistent"}}
    name = "user_43_media_embeddings"
    with ChromaDBManager("43", config) as manager:
        location = manager.user_chroma_path
        with monkeypatch.context() as mp:
            original = manager.store_in_chroma

            def interrupted(*args, **kwargs):
                original(*args, **kwargs)
                raise OSError("write interrupted")

            def offline(*_):
                raise OSError("store stopped")

            mp.setattr(manager, "store_in_chroma", interrupted)
            mp.setattr(publication, "_restore", offline)
            with pytest.raises(OSError, match="store stopped"):
                _publish(manager, 1, ["uncommitted"])
    other = {**config, "USER_DB_BASE_DIR": str(tmp_path / "backup")}
    with ChromaDBManager("43", other) as manager:
        independent = manager.user_chroma_path
        _publish(manager, 1, ["independent media"])
    location.rename(tmp_path / "old-native-index")
    shutil.copytree(independent, location)
    with pytest.raises(ChromaStorageError, match="media_vector_collection_changed"):
        with ChromaDBManager("43", config) as manager:
            manager.get_collection(name).get()
    # Restore the corresponding owner-local journal along with this index.
    shutil.copy2(publication.journal_path(independent), publication.journal_path(location))
    with ChromaDBManager("43", config) as manager:
        assert manager.get_collection(name).get()["documents"] == ["independent media"]  # nosec B101


@pytest.mark.asyncio
async def test_delayed_storage_failure_does_not_overwrite_newer_media_readiness(tmp_path, monkeypatch):
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *args: tmp_path)
    mark_error = Mock()
    roots = Mock()
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", mark_error)
    monkeypatch.setattr(jobs_worker, "_update_root_job", roots)
    with ChromaDBManager("43", config) as manager:
        _publish(manager, 2, ["newer"])
    job = {
        "job_type": "embeddings_storage",
        "owner_user_id": "43",
        "payload": {
            "media_id": 1,
            "media_generation": 1,
            "root_job_uuid": "older",
            "embedding_provider": "openai",
            "embedding_model": "fixture",
        },
    }
    with pytest.raises(jobs_worker.EmbeddingsJobError, match="artifacts missing") as exc_info:
        await jobs_worker._handle_job(job)
    jobs_worker._publish_terminal_failure(job, exc_info.value)
    assert roots.call_args.kwargs["status"] == "failed"  # nosec B101
    mark_error.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "collections"])
async def test_collection_identity_isolated_while_unmarked_jobs_keep_historical_read_key(tmp_path, monkeypatch, source):
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", AsyncMock(return_value=[[1.0, 0.0]]))
    monkeypatch.setattr(
        media_embeddings,
        "chunk_media_content",
        lambda text, *_: [{"text": text, "index": 0, "start": 0, "end": len(text)}],
    )
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *args: tmp_path)
    payload = {"item_id": 1, "content": "collection content"}
    if source:
        payload["request_source"] = source
    name = "user_43_media_embeddings"
    with ChromaDBManager("43", config) as manager:
        manager.store_in_chroma(
            name,
            ["old prefix", "other media tail"],
            [[1.0, 0.0], [0.0, 1.0]],
            ["media_1_chunk_0", "media_1_chunk_1"],
            [{"media_id": "1"}] * 2,
            "fixture",
        )
    await jobs_worker._handle_content_job(
        {"id": 77},
        payload,
        media_id=1,
        user_id="43",
        embedding_model="fixture",
        embedding_provider="openai",
        chunk_size=10,
        chunk_overlap=0,
        root_uuid="legacy-item",
    )
    with ChromaDBManager("43", config) as manager:
        assert manager.get_collection(name).get(where={"media_id": "1"})["documents"] == [
            "old prefix" if source else "collection content",
            "other media tail",
        ]  # nosec B101
        if source:
            items = manager.get_collection("user_43_collection_items").get(where={"item_id": "1"})
            assert items["documents"] == ["collection content"]


def test_unidentified_injected_client_cannot_apply_another_store_journal(tmp_path):
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    client = Mock()
    with ChromaDBManager("43", {"USER_DB_BASE_DIR": str(tmp_path)}, client=client) as manager:
        with pytest.raises(ChromaStorageError, match="media_vector_publication_unsupported"):
            _publish(manager, 1, [])
    client.get_or_create_collection.assert_not_called()


def test_empty_dimension_recreation_publishes_to_the_new_native_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    with ChromaDBManager("43", config) as manager:
        name = "user_43_media_embeddings"
        original = manager.get_or_create_collection(name, collection_metadata={"embedding_dimension": 2})
        _publish(manager, 1, ["new dimension"], dimension=3)
        replacement = manager.get_collection(name)
        assert replacement.id != original.id  # nosec B101
        assert replacement.get()["documents"] == ["new dimension"]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [True, False])
async def test_pending_preupgrade_artifacts_finishing_in_reverse_order(tmp_path, monkeypatch, registered):
    import json
    import os

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda user, root, *_: tmp_path / root)
    monkeypatch.setattr(jobs_worker, "_load_media_content", lambda *_: {"media_item": {"title": "fixture"}})
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    jobs = JobManager(db_path=tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: jobs)
    roots = {}
    for day, text in enumerate(("older", "newer"), start=1):
        if registered:
            row = jobs.create_job(
                domain="embeddings",
                queue="default",
                job_type="embeddings_pipeline",
                payload={"media_id": 1},
                owner_user_id="43",
            )
            roots[text] = row["uuid"]
            day = 3 - day  # Source artifacts finished in the opposite order from Jobs admission.
        else:
            roots[text] = text
        directory = tmp_path / roots[text]
        directory.mkdir()
        for name, data in (("chunks.json", [{"text": text}]), ("embeddings.json", [[1.0, 0.0]])):
            artifact = directory / name
            artifact.write_text(json.dumps(data))
            os.utime(artifact, (86400 * day, 86400 * day))
    for root in ("newer", "older"):
        result = await jobs_worker._handle_storage_job(
            {"uuid": root},
            {},
            media_id=1,
            user_id="43",
            embedding_model="fixture",
            embedding_provider="openai",
            root_uuid=roots[root],
        )
    assert result["superseded"]  # nosec B101
    with ChromaDBManager("43", config) as manager:
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["newer"]  # nosec B101


@pytest.mark.asyncio
async def test_inline_publication_allows_progress_and_drains_on_cancellation(tmp_path, monkeypatch):
    import asyncio
    from threading import Event

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    monkeypatch.setattr(media_embeddings, "chunk_media_content", lambda *args: [{"text": "updated", "index": 0, "start": 0, "end": 7}])
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", AsyncMock(return_value=[[1.0, 2.0]]))
    entered, released, timed_out = asyncio.Event(), Event(), Event()
    from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCache, get_shared_cache

    cache = get_shared_cache(SemanticCache, namespace="43", similarity_threshold=0.9, ttl=60, max_size=5)
    await cache.set("cancelled update", [{"content": "old tail"}])
    loop = asyncio.get_running_loop()
    publish = ChromaDBManager.publish_media_vectors

    def held_publication(manager, *args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        if not released.wait(2):
            timed_out.set()
        return publish(manager, *args, **kwargs)

    monkeypatch.setattr(ChromaDBManager, "publish_media_vectors", held_publication)
    task = asyncio.create_task(media_embeddings.generate_embeddings_for_media(
        1, {"media_item": {"type": "text"}, "content": "updated"}, "fixture", "openai", 10, 0, "43"
    ))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert not timed_out.is_set()  # nosec B101 - the independent event loop callback ran while storage waited
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()  # nosec B101 - native publication is still owned
    finally:
        released.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await cache.get("cancelled update", use_semantic=False) is None  # nosec B101
    with ChromaDBManager("43", config) as manager:
        result = manager.get_collection("user_43_media_embeddings").get(include=["documents"])
        assert result["documents"] == ["updated"]  # nosec B101


@pytest.mark.asyncio
async def test_inline_cancel_before_native_worker_starts_does_not_publish(monkeypatch):
    import asyncio

    submitted = asyncio.Event()
    operation = Mock()

    async def queued(*args):
        submitted.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "to_thread", queued)
    request = asyncio.create_task(media_embeddings._publish_off_loop(operation))
    await asyncio.wait_for(submitted.wait(), 2)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(request, 2)
    operation.assert_not_called()


@pytest.mark.asyncio
async def test_journal_or_parse_failure_in_error_projection_still_dlqs_and_preserves_original_error(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda *args: tmp_path)
    roots = Mock()
    monkeypatch.setattr(jobs_worker, "_update_root_job", roots)

    @contextmanager
    def broken_journal(*_args, **_kwargs):
        raise ChromaStorageError("media_vector_journal_invalid", retryable=False)
        yield  # pragma: no cover

    monkeypatch.setattr(jobs_worker, "media_status_current", broken_journal)

    # 1. Redis worker must catch the journal failure during error projection and still route to DLQ.
    redis = InMemoryAsyncRedis(decode_responses=True)
    queues = redis_worker.redis_pipeline.load_queues()
    await redis_worker._handle_stage_message(
        stage="storage",
        message_id="1-0",
        streams=queues,
        client=redis,
        fields={
            "root_job_uuid": "redis-fail",
            "user_id": "43",
            "media_id": "1",
            "media_generation": "1",
            "embedding_model": "fixture",
            "embedding_provider": "openai",
        },
    )
    dlq_entries = await redis.xrange(queues.dlq_stream("storage"))
    assert len(dlq_entries) == 1  # nosec B101
    assert "artifacts missing" in dlq_entries[0][1]["error"]  # nosec B101
    assert roots.call_args.kwargs["status"] == "failed"  # nosec B101

    # 2. Jobs worker must re-raise the original EmbeddingsJobError and tolerate journal or generation parsing failures.
    for media_generation in (1, "not-an-integer"):
        job = {
            "job_type": "embeddings_storage",
            "owner_user_id": "43",
            "payload": {
                "media_id": 1,
                "media_generation": media_generation,
                "root_job_uuid": "jobs-fail",
                "embedding_provider": "openai",
                "embedding_model": "fixture",
            },
        }
        with pytest.raises(jobs_worker.EmbeddingsJobError, match="artifacts missing") as exc_info:
            await jobs_worker._handle_job(job)
        jobs_worker._publish_terminal_failure(job, exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [True, False])
async def test_older_preupgrade_failure_does_not_overwrite_newer_preupgrade_publication(
    tmp_path, monkeypatch, registered
):
    import json
    import os

    from tldw_Server_API.app.core.Jobs.manager import JobManager

    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(jobs_worker, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(jobs_worker, "_artifact_dir", lambda user, root, *_: tmp_path / root)
    monkeypatch.setattr(jobs_worker, "_load_media_content", lambda *_: {"media_item": {"title": "fixture"}})
    jobs = JobManager(db_path=tmp_path / "jobs.db")
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: jobs)

    roots = {}
    for label in ("older", "newer", "newest"):
        if registered:
            row = jobs.create_job(
                domain="embeddings",
                queue="default",
                job_type="embeddings_pipeline",
                payload={"media_id": 1},
                owner_user_id="43",
            )
            roots[label] = row["uuid"]
        else:
            roots[label] = label
        (tmp_path / roots[label]).mkdir()

    # Publish the "newer" pre-upgrade generation (negative generation).
    newer_dir = tmp_path / roots["newer"]
    for name, data in (("chunks.json", [{"text": "newer"}]), ("embeddings.json", [[1.0, 0.0]])):
        artifact = newer_dir / name
        artifact.write_text(json.dumps(data))
        os.utime(artifact, (86400 * 2, 86400 * 2))

    newer_payload = {}
    await jobs_worker._handle_storage_job(
        {"uuid": "newer"},
        newer_payload,
        media_id=1,
        user_id="43",
        embedding_model="fixture",
        embedding_provider="openai",
        root_uuid=roots["newer"],
    )
    assert isinstance(newer_payload.get("media_generation"), int) and newer_payload["media_generation"] < 0  # nosec B101

    # Now an older pre-upgrade job (no media_generation in payload, missing artifacts) fails.
    mark_error = Mock()
    monkeypatch.setattr(jobs_worker, "_mark_media_embeddings_error_safely", mark_error)
    monkeypatch.setattr(jobs_worker, "_update_root_job", Mock())
    older_job = {
        "job_type": "embeddings_storage",
        "owner_user_id": "43",
        "payload": {
            "media_id": 1,
            "root_job_uuid": roots["older"],
            "embedding_provider": "openai",
            "embedding_model": "fixture",
        },
    }
    with pytest.raises(jobs_worker.EmbeddingsJobError, match="artifacts missing") as exc_info:
        await jobs_worker._handle_job(older_job)
    jobs_worker._publish_terminal_failure(older_job, exc_info.value)
    mark_error.assert_not_called()

    # A newer registered pre-upgrade failure after the older publication still marks error.
    if registered:
        newest_job = {
            "job_type": "embeddings_storage",
            "owner_user_id": "43",
            "payload": {
                "media_id": 1,
                "root_job_uuid": roots["newest"],
                "embedding_provider": "openai",
                "embedding_model": "fixture",
            },
        }
        with pytest.raises(jobs_worker.EmbeddingsJobError, match="artifacts missing") as exc_info:
            await jobs_worker._handle_job(newest_job)
        jobs_worker._publish_terminal_failure(newest_job, exc_info.value)
        mark_error.assert_called_once()


@pytest.fixture
def durable_owner(tmp_path, monkeypatch):
    """Use a disposable native owner index rather than the test stub."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    return {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}


def test_wrong_media_tail_is_removed_even_on_interrupted_undo(durable_owner, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    name = journal.media_embedding_collection("43")
    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["old"])
        _publish(manager, 2, ["sibling"], media=2)
        write = manager.store_in_chroma

        def corrupt(*args, **kwargs):
            write(*args, **kwargs)
            manager.get_collection(name).update(ids=["media_1_chunk_1"], metadatas=[{"media_id": "2"}])
            raise OSError("simulated native error")

        with monkeypatch.context() as mp:
            mp.setattr(manager, "store_in_chroma", corrupt)
            mp.setattr(journal, "_restore", Mock(side_effect=OSError("undo interrupted")))
            with pytest.raises(OSError, match="undo interrupted"):
                _publish(manager, 3, ["new", "tail"])
    with ChromaDBManager("43", durable_owner) as manager:
        rows = manager.get_collection(name).get()
        assert sorted(rows["documents"]) == ["old", "sibling"]


def test_same_generation_replay_checks_input_and_storage(durable_owner):
    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["first"])
        _publish(manager, 1, ["first"])
        with pytest.raises(ValueError):
            _publish(manager, 1, ["different"])
        collection = manager.get_collection("user_43_media_embeddings")
        from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

        collection.delete(ids=["media_1_chunk_0"])
        with pytest.raises(ChromaStorageError, match="verification_failed"):
            _publish(manager, 1, ["first"])


def test_no_owner_journal_created_by_proof_read(durable_owner, tmp_path):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert journal.read_proofs("43", [1], config=durable_owner) == {}
    assert list(tmp_path.iterdir()) == []


def _proven(manager, generation=1, *, text="fact", job="job-1"):
    from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProvenance
    from tldw_Server_API.app.core.DB_Management.media_vector_publication import replace_media_vectors

    return replace_media_vectors(
        manager,
        1,
        generation,
        texts=[text],
        embeddings=[[1.0, 0.25]],
        model="fixture",
        metadatas=[
            {
                "media_id": "1",
                "chunk_id": "42",
                "chunk_index": 0,
                "embedding_provider": "local",
                "embedding_model": "fixture",
            }
        ],
        provenance=VectorProvenance("stable", "rev", "space", job, 5, ("42",), "local"),
    )


def test_reconcile_fences_abandoned_work_without_hiding_older_proof(durable_owner):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert journal.reserve_media_generation("43", durable_owner) == 1
    with ChromaDBManager("43", durable_owner) as manager:
        _proven(manager)
    attempt = journal.PublicationAttempt("43", durable_owner, 1, 1, "job-1", 5)
    assert journal.reconcile_generation(attempt).committed
    assert journal.reserve_media_generation("43", durable_owner) == 2
    abandoned = journal.PublicationAttempt("43", durable_owner, 1, 2, "job-2", 5)
    assert not journal.reconcile_generation(abandoned).committed
    assert not journal.reconcile_generation(abandoned).committed
    assert journal.read_proofs("43", [1], config=durable_owner)[1].generation == 1
    with ChromaDBManager("43", durable_owner) as manager:
        with pytest.raises(journal.MediaGenerationSuperseded):
            _proven(manager, 2, job="job-2")
        _publish(manager, 3, ["unproven"])
    assert not journal.read_proofs("43", [1], config=durable_owner)
    assert journal.reconcile_generation(attempt).committed


@pytest.mark.parametrize("newer_head", [False, True])
def test_abandoned_attempt_does_not_supersede_other_reserved_work(durable_owner, newer_head):
    """Generation 2 gave up. Generation 1 wrote nothing yet, so only a newer head makes it obsolete."""
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert [journal.reserve_media_generation("43", durable_owner) for _ in range(4)] == [1, 2, 3, 4]
    for number in (3, 2):  # Settling an older attempt must not lift the newer fence either.
        attempt = journal.PublicationAttempt("43", durable_owner, 1, number, f"job-{number}", 5)
        assert not journal.reconcile_generation(attempt).committed
    with ChromaDBManager("43", durable_owner) as manager:
        if newer_head:
            _publish(manager, 4, ["newest"])
            with pytest.raises(journal.MediaGenerationSuperseded):
                _publish(manager, 1, ["ordinary"])
        else:
            _publish(manager, 1, ["ordinary"])
        stored = manager.get_collection("user_43_media_embeddings").get()["documents"]
        assert stored == (["newest"] if newer_head else ["ordinary"])
        for number in (2, 3):
            with pytest.raises(journal.MediaGenerationSuperseded):
                _proven(manager, number, job=f"job-{number}")
    with journal.media_status_current("43", durable_owner, 1, 1) as superseded:
        assert bool(superseded) is newer_head
    for number in (2, 3):
        with journal.media_status_current("43", durable_owner, 1, number) as superseded:
            assert superseded


def test_journal_that_fenced_one_attempt_per_item_is_rebuilt(durable_owner):
    """An earlier build of this branch kept one fence per item, so a second would be dropped silently."""
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert [journal.reserve_media_generation("43", durable_owner) for _ in range(3)] == [1, 2, 3]
    attempts = {n: journal.PublicationAttempt("43", durable_owner, 1, n, f"job-{n}", 5) for n in (2, 3)}
    assert not journal.reconcile_generation(attempts[3]).committed
    with ChromaDBManager("43", durable_owner) as manager:
        path = journal.journal_path(manager.user_chroma_path)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            DROP TABLE abandoned;
            CREATE TABLE abandoned(media INTEGER PRIMARY KEY, generation INTEGER NOT NULL);
            INSERT INTO abandoned VALUES(1, 3);
        """)
    assert not journal.reconcile_generation(attempts[2]).committed
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT media, generation FROM abandoned ORDER BY generation").fetchall() == [(1, 2), (1, 3)]
    for number in (2, 3):
        with journal.media_status_current("43", durable_owner, 1, number) as superseded:
            assert superseded


def test_proof_without_a_digest_is_not_verified(durable_owner):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    journal.reserve_media_generation("43", durable_owner)
    with ChromaDBManager("43", durable_owner) as manager:
        _proven(manager)
        path = journal.journal_path(manager.user_chroma_path)
    assert journal.read_proofs("43", [1], config=durable_owner)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE media_vector_proof SET data=json_remove(data, '$.vector_digest')")
    assert journal.read_proofs("43", [1], config=durable_owner) == {}


def test_replay_and_rollback_reject_wrong_identity(durable_owner):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert journal.reserve_media_generation("43", durable_owner) == 1
    with ChromaDBManager("43", durable_owner) as manager:
        _proven(manager)
        collection = manager.get_collection("user_43_media_embeddings")
        collection.upsert(
            ids=["media_1_chunk_1"], documents=["foreign"], metadatas=[{"media_id": "2"}], embeddings=[[1.0, 0.25]]
        )
        with pytest.raises(ValueError):
            _publish(manager, 2, ["a", "b"])
        assert sorted(collection.get()["documents"]) == ["fact", "foreign"]
        with pytest.raises(ValueError):
            _proven(manager, job="job-2")
    assert journal.read_proofs("43", [1], config=durable_owner)[1].valid


def test_legacy_pending_is_recovered_before_journal_upgrade(durable_owner):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    name = journal.media_embedding_collection("43")
    with ChromaDBManager("43", durable_owner) as manager:
        path = manager.user_chroma_path
        collection = manager.get_or_create_collection(name)
        collection.upsert(
            ids=["media_1_chunk_0"], documents=["torn"], embeddings=[[1.0, 1.0]], metadatas=[{"media_id": "1"}]
        )
        identity = str(collection.id)
    with closing(sqlite3.connect(journal.journal_path(path))) as db, db:
        db.executescript("""
            CREATE TABLE sequence(id INTEGER PRIMARY KEY, value INTEGER NOT NULL);
            INSERT INTO sequence VALUES(1, 8);
            CREATE TABLE published(media INTEGER PRIMARY KEY, generation INTEGER NOT NULL, chunks INTEGER NOT NULL);
            CREATE TABLE pending(name TEXT NOT NULL, media INTEGER NOT NULL, collection_id TEXT);
            CREATE TABLE prior(id TEXT PRIMARY KEY, data TEXT NOT NULL);
            INSERT INTO prior VALUES('media_1_chunk_0', '["saved",[1,1],{"media_id":"1"}]');
            PRAGMA user_version=1;
        """)
        db.execute("INSERT INTO pending VALUES(?,1,?)", (name, identity))
    with pytest.raises(ChromaStorageError, match="recovery_required"):
        journal.read_proofs("43", [1], config=durable_owner)
    with ChromaDBManager("43", durable_owner) as manager:
        assert manager.get_collection(name).get()["documents"] == ["saved"]
        _publish(manager, 9, ["legacy"])
    assert not journal.read_proofs("43", [1], config=durable_owner)
    assert journal.reserve_media_generation("43", durable_owner) > 9


def test_process_death_after_commit_can_settle_without_republishing(tmp_path, durable_owner):
    import subprocess  # nosec B404
    import sys

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert journal.reserve_media_generation("43", durable_owner) == 1
    script = """
import os, sys
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProvenance

original = journal._commit
def stop_after_commit(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(24)
journal._commit = stop_after_commit
with ChromaDBManager("43", {"USER_DB_BASE_DIR": sys.argv[1], "chroma_client_settings": {"backend":"persistent"}}) as m:
    m.publish_media_vectors(
        1, 1, texts=["fact"], embeddings=[[1.0, 0.25]], model="fixture",
        metadatas=[{"media_id": "1", "chunk_id": "42", "chunk_index": 0,
                    "embedding_provider": "local", "embedding_model": "fixture"}],
        provenance=VectorProvenance("stable", "rev", "space", "job-1", 5, ("42",), "local"),
    )
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=90, check=False)  # nosec B603
    assert child.returncode == 24
    proof = journal.read_proofs("43", [1], config=durable_owner)[1]
    attempt = journal.PublicationAttempt("43", durable_owner, 1, 1, "job-1", 5)
    assert journal.reconcile_generation(attempt) == journal.PublicationOutcome(True, 1, 1)
    assert journal.read_proofs("43", [1], config=durable_owner)[1] == proof


def test_exact_replay_cannot_recertify_invalidated_proof(durable_owner):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    generation = journal.reserve_media_generation("43", durable_owner)
    with ChromaDBManager("43", durable_owner) as manager:
        proof = _proven(manager, generation)
        assert _proven(manager, generation) == proof
        journal.invalidate_media_proofs(manager, {1})
        with pytest.raises(ChromaStorageError, match="proof_invalidated"):
            _proven(manager, generation)
    assert journal.read_proofs("43", [1], config=durable_owner) == {}


def test_mismatched_attempt_cannot_fence_a_committed_job(durable_owner):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    generation = journal.reserve_media_generation("43", durable_owner)
    with ChromaDBManager("43", durable_owner) as manager:
        proof = _proven(manager, generation)
    for job, authority in (("job-1", 6), ("different", 5)):
        attempt = journal.PublicationAttempt("43", durable_owner, 1, generation, job, authority)
        with pytest.raises(ChromaStorageError, match="receipt_mismatch"):
            journal.reconcile_generation(attempt)
    with journal.media_status_current("43", durable_owner, 1, generation) as superseded:
        assert superseded is None
    assert journal.read_proofs("43", [1], config=durable_owner)[1] == proof


def test_uncertain_undo_blocks_recovery_and_reads(durable_owner, monkeypatch):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    with ChromaDBManager("43", durable_owner) as manager:
        path = manager.user_chroma_path
        _publish(manager, 1, ["previous"])
        with monkeypatch.context() as mp:
            mp.setattr(journal, "_commit", Mock(side_effect=OSError("interrupt")))
            mp.setattr(journal, "_restore", Mock(side_effect=OSError("interrupt")))
            with pytest.raises(OSError, match="interrupt"):
                _publish(manager, 2, ["unfinished"])
    with closing(sqlite3.connect(journal.journal_path(path))) as db, db:
        db.execute("DELETE FROM prior")
    attempt = journal.PublicationAttempt("43", durable_owner, 1, 2, "unfinished", 1)
    with pytest.raises(ChromaStorageError, match="journal_invalid"):
        journal.reconcile_generation(attempt)
    with pytest.raises(ChromaStorageError, match="recovery_required"):
        journal.read_proofs("43", [1], config=durable_owner)


def test_commit_ack_failure_does_not_undo_durable_publication(durable_owner, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    original = journal._commit

    def lost_ack(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("lost acknowledgment")

    monkeypatch.setattr(journal, "_commit", lost_ack)
    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["committed"])
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["committed"]


def test_late_page_failure_preserves_prior_proof_and_rows(durable_owner, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    assert journal.reserve_media_generation("43", durable_owner) == 1
    pages = []
    with ChromaDBManager("43", durable_owner) as manager:
        proof = _proven(manager)
        write = manager.store_in_chroma

        def interrupt(*args, **kwargs):
            pages.append(len(args[1]))
            write(*args, **kwargs)
            if len(pages) == 2:
                raise OSError("late failure")

        monkeypatch.setattr(manager, "store_in_chroma", interrupt)
        with pytest.raises(OSError, match="late failure"):
            _publish(manager, 2, ["part"] * 129)
        assert pages == [128, 1]
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["fact"]
    assert journal.read_proofs("43", [1], config=durable_owner)[1] == proof


@pytest.mark.parametrize("absent", [False, True])
def test_sweep_fences_each_deletion_revision(durable_owner, absent):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    def sweep(revision):
        with ChromaDBManager.existing_media_writer("43", durable_owner) as manager:
            if absent:
                assert manager is None  # nosec B101
                journal.fence_absent_media("43", durable_owner, 1, sweep=True, deletion_revision=revision)
            else:
                journal.delete_media_generation(manager, 1, sweep=True, deletion_revision=revision)

    if not absent:
        with ChromaDBManager("43", durable_owner) as manager:
            _publish(manager, 1, ["before trash"])
    sweep("stable:2")
    late = journal.reserve_media_generation("43", durable_owner)  # restored at version 3
    sweep("stable:2")
    with journal.media_status_current("43", durable_owner, 1, late) as status:
        assert status is None  # nosec B101
    sweep("stable:4")
    with ChromaDBManager("43", durable_owner) as manager:
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late"])
        explicit = journal.reserve_media_generation("43", durable_owner)
        journal.delete_media_generation(manager, 1, deletion_revision="stable:4")
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, explicit, ["after explicit deletion"])


@pytest.mark.parametrize("fault", ["duplicate", "boolean", "float"])
def test_inexact_undo_readback_keeps_pending(durable_owner, monkeypatch, fault):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    pages = journal._target_pages

    def corrupt_readback(collection, media_id):
        for page in pages(collection, media_id):
            if fault == "duplicate":
                for field in ("ids", "documents", "embeddings", "metadatas"):
                    page[field] = [page[field][0], page[field][0]]
            else:
                page["metadatas"][0]["index"] = False if fault == "boolean" else 0.0
            yield page

    def interrupt(*args, **kwargs):
        monkeypatch.setattr(journal, "_target_pages", corrupt_readback)
        raise OSError("interrupt before commit")

    with ChromaDBManager("43", durable_owner) as manager:
        manager.publish_media_vectors(
            1,
            1,
            texts=["first", "second"],
            embeddings=[[1.0, 1.0], [1.0, 1.0]],
            metadatas=[{"media_id": "1", "index": 0}] * 2,
            model="fixture",
        )
        monkeypatch.setattr(journal, "_commit", interrupt)
        with pytest.raises(ChromaStorageError, match="undo_incomplete"):
            _publish(manager, 2, ["replacement"])
    with pytest.raises(ChromaStorageError, match="recovery_required"):
        journal.read_proofs("43", [1], config=durable_owner)
    monkeypatch.setattr(journal, "_target_pages", pages)
    with ChromaDBManager("43", durable_owner) as manager:
        rows = manager.get_collection(journal.media_embedding_collection("43")).get()
        assert sorted(rows["documents"]) == ["first", "second"]  # nosec B101


def test_only_proven_publications_limit_what_they_replace(durable_owner):
    """A person can always delete a large item; the undo budget protects workspace writes only."""
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["old"] * 1025)
        _publish(manager, 2, ["large"] * 1025)  # Positive legacy replacements remain supported.
        collection = manager.get_collection(journal.media_embedding_collection("43"))
        # Positive writes run preflight inside the Chroma writer's wrapped callback.
        with pytest.raises(RuntimeError) as failure:
            _proven(manager, journal.reserve_media_generation("43", durable_owner))
        assert isinstance(failure.value.__cause__, ChromaStorageError)  # nosec B101
        assert failure.value.__cause__.code == "media_vector_undo_limit"  # nosec B101
        assert collection.count() == 1025  # nosec B101
        assert collection.get(limit=1)["documents"] == ["large"]  # nosec B101
        _publish(manager, journal.reserve_media_generation("43", durable_owner), [])
        assert collection.count() == 0  # nosec B101


@pytest.mark.parametrize("sweep", [False, True])
def test_deletion_of_a_large_item_copies_nothing(durable_owner, monkeypatch, sweep):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["large"] * 1025)
        _publish(manager, 2, ["sibling"], media=2)
        monkeypatch.setattr(journal, "_undo_rows", Mock(side_effect=AssertionError("copied old vectors")))
        assert journal.delete_media_generation(manager, 1, sweep=sweep, deletion_revision="stable:2")  # nosec B101
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["sibling"]  # nosec B101
        assert not journal.delete_media_generation(manager, 1, sweep=True, deletion_revision="stable:2")  # nosec B101


@pytest.mark.parametrize("moment", ["before", "during", "after"])
def test_interrupted_deletion_is_finished_and_never_undone(durable_owner, monkeypatch, moment):
    """Process death anywhere in a deletion must not bring the deleted text back."""
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    base = durable_owner["USER_DB_BASE_DIR"]
    with ChromaDBManager("43", durable_owner) as manager:
        _proven(manager, journal.reserve_media_generation("43", durable_owner))
        _publish(manager, 2, ["sibling"], media=2)
        rows = manager.get_collection("user_43_media_embeddings")
        for start in range(1, 1025, 128):
            keys = [f"legacy_{i}" for i in range(start, start + 128)]
            rows.upsert(ids=keys, documents=["old"] * 128, embeddings=[[1.0, 1.0]] * 128,
                        metadatas=[{"media_id": "1"}] * 128)
        assert rows.count() > 1024 + 1  # nosec B101
        late = journal.reserve_media_generation("43", durable_owner)
        with monkeypatch.context() as dying:
            # Losing the process also loses the in-process undo.
            dying.setattr(journal, "_restore", Mock(side_effect=OSError("process died")))
            if moment == "after":
                dying.setattr(journal, "_commit", Mock(side_effect=OSError("process died")))
            else:
                delete, calls = journal.delete_media_vector_ids, []

                def die(collection, ids):
                    if moment == "before" or calls:
                        raise OSError("process died")
                    calls.append(ids)
                    delete(collection, ids)

                dying.setattr(journal, "delete_media_vector_ids", die)
            with pytest.raises(OSError, match="process died"):
                journal.delete_media_generation(manager, 1, sweep=True, deletion_revision="stable:2")
    with pytest.raises(ChromaStorageError, match="recovery_required"):
        journal.read_proofs("43", [1], config=durable_owner)
    with ChromaDBManager("43", durable_owner) as manager:
        rows = manager.get_collection("user_43_media_embeddings")
        assert rows.get()["documents"] == ["sibling"]  # nosec B101
        assert journal.read_proofs("43", [1], config=durable_owner) == {}  # nosec B101
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late provider result"])
        assert not journal.delete_media_generation(manager, 1, sweep=True, deletion_revision="stable:2")  # nosec B101
        assert journal.read_publication_state("43", [1], base=base)[0][1][1] is True  # nosec B101
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late provider result"])


@pytest.mark.parametrize("removed", [True, False])
def test_failed_deletion_is_fenced_whether_or_not_its_rows_are_gone(durable_owner, monkeypatch, removed):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    base = durable_owner["USER_DB_BASE_DIR"]
    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["old"])
        late = journal.reserve_media_generation("43", durable_owner)
        delete, calls = journal.delete_media_vector_ids, []

        def fail(collection, ids):
            calls.append(ids)
            if len(calls) == 1 or not removed:
                raise OSError(f"delete {len(calls)} failed")
            delete(collection, ids)

        with monkeypatch.context() as fault:
            fault.setattr(journal, "delete_media_vector_ids", fail)
            with pytest.raises(OSError, match="delete 1 failed" if removed else "delete 2 failed"):
                journal.delete_media_generation(manager, 1, deletion_revision="stable:2")
        assert len(calls) == 2  # nosec B101
    if not removed:
        # The fence is recorded, but nobody may read it as settled while rows remain.
        with pytest.raises(ChromaStorageError, match="recovery_required"):
            journal.read_publication_state("43", [1], base=base)
    with ChromaDBManager("43", durable_owner) as manager:
        assert manager.get_collection("user_43_media_embeddings").get()["ids"] == []  # nosec B101
        assert journal.read_publication_state("43", [1], base=base)[0] == {1: (late + 1, True)}  # nosec B101
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late"])


def test_deletion_is_fenced_even_if_its_last_journal_write_fails(durable_owner, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["old"])
        late = journal.reserve_media_generation("43", durable_owner)
        commit = Mock(side_effect=[OSError("first failure"), AssertionError("second try")])
        with monkeypatch.context() as fault:
            fault.setattr(journal, "_commit", commit)
            with pytest.raises(OSError, match="first failure"):
                journal.delete_media_generation(manager, 1)
        assert commit.call_count == 1  # nosec B101
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late"])
        # The rows are gone and the store stays usable, so an explicit retry still works.
        assert not journal.delete_media_generation(manager, 1)  # nosec B101


def test_deletion_that_cannot_record_its_fence_removes_nothing(durable_owner):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    with ChromaDBManager("43", durable_owner) as manager:
        proof = _proven(manager, journal.reserve_media_generation("43", durable_owner))
        path = journal.journal_path(manager.user_chroma_path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TRIGGER refuse BEFORE INSERT ON published_detail BEGIN SELECT RAISE(ABORT, 'no fence'); END"
            )
        with pytest.raises(sqlite3.IntegrityError, match="no fence"):
            journal.delete_media_generation(manager, 1)
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["fact"]  # nosec B101
    assert journal.read_proofs("43", [1], config=durable_owner) == {1: proof}  # nosec B101


def test_process_death_after_arming_a_deletion_leaves_it_fenced(tmp_path, durable_owner):
    """Trash is never repeated, so the one attempt must fence late work even if its process dies."""
    import subprocess  # nosec B404
    import sys

    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
    from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError

    base = durable_owner["USER_DB_BASE_DIR"]
    with ChromaDBManager("43", durable_owner) as manager:
        _publish(manager, 1, ["trashed"])
        _publish(manager, 2, ["sibling"], media=2)
    late = journal.reserve_media_generation("43", durable_owner)
    script = """
import os, sys
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

journal._remove_rows = lambda *args: os._exit(24)
with ChromaDBManager("43", {"USER_DB_BASE_DIR": sys.argv[1], "chroma_client_settings": {"backend":"persistent"}}) as m:
    journal.delete_media_generation(m, 1, deletion_revision="stable:2")
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=90, check=False)  # nosec B603
    assert child.returncode == 24  # nosec B101
    with pytest.raises(ChromaStorageError, match="recovery_required"):
        journal.read_publication_state("43", [1], base=base)
    with ChromaDBManager("43", durable_owner) as manager:
        assert manager.get_collection("user_43_media_embeddings").get()["documents"] == ["sibling"]  # nosec B101
        assert journal.read_publication_state("43", [1], base=base)[0] == {1: (late + 1, True)}  # nosec B101
        with manager.storage_access():
            assert journal.unsettled_tombstones(manager, "43", durable_owner, [(1, "stable:2")]) == []  # nosec B101
        with pytest.raises(journal.MediaGenerationSuperseded):
            _publish(manager, late, ["late provider result"])


def test_failed_deletion_in_a_live_process_is_finished_at_once(durable_owner, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal

    with ChromaDBManager("43", durable_owner) as manager:
        _proven(manager, journal.reserve_media_generation("43", durable_owner))
        with monkeypatch.context() as fault:
            fault.setattr(journal, "_commit", Mock(side_effect=OSError("journal write failed")))
            with pytest.raises(OSError, match="journal write failed"):
                journal.delete_media_generation(manager, 1)
        assert manager.get_collection("user_43_media_embeddings").get()["ids"] == []  # nosec B101
    # The rows are gone, so nothing may still certify them.
    assert journal.read_proofs("43", [1], config=durable_owner) == {}  # nosec B101
