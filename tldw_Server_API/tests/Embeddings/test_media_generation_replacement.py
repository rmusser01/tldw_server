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
    dlq_entries = await redis.xrange(f"{redis_worker.redis_pipeline.dlq_prefix()}:storage")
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
