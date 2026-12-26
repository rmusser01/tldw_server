"""Native Redis content delivery contracts with production producers and local stores."""

import asyncio
import json
from contextlib import closing

import pytest

from tldw_Server_API.app.core.Collections import embedding_queue
from tldw_Server_API.app.core.Collections.reading_service import ReadingService
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.Embeddings import media_embeddings, provider_runtime, redis_pipeline
from tldw_Server_API.app.core.Embeddings.services import jobs_worker as jobs
from tldw_Server_API.app.core.Embeddings.services import redis_worker
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Kanban import vector_search as kanban


@pytest.fixture
def local_index(monkeypatch, tmp_path):
    """Keep Redis dispatch enabled and use an isolated SQLite Jobs DB and persistent Chroma."""
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDINGS_REDIS_RETRY_BACKOFF_BASE", "0")
    monkeypatch.setenv("EMBEDDINGS_REDIS_POLL_INTERVAL_MS", "25")
    monkeypatch.setenv("EMBEDDINGS_REDIS_BATCH_SIZE", "5")
    monkeypatch.setenv("EMBEDDINGS_REDIS_DLQ_PREFIX", "embeddings:dlq")
    config = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "default_model_id": "text-embedding-3-small",
        "embedding_provider": "openai",
        "chroma_client_settings": {"backend": "persistent"},
    }
    for producer in (kanban, embedding_queue):
        monkeypatch.setattr(producer, "is_test_mode", lambda: False)
    monkeypatch.setattr(jobs, "_embedding_config_for_user", lambda: config)
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    monkeypatch.setattr(jobs, "invalidate_rag_caches", lambda *a, **kw: None)

    async def embed(*, texts, **kwargs):
        return [[0.5, 0.25, 0.1] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    monkeypatch.setattr(chroma, "create_embedding", lambda **kwargs: [0.5, 0.25, 0.1])
    return config


async def _dispatch(client, entry):
    mid, fields = entry
    await redis_worker._handle_stage_message(
        stage="content", message_id=mid, fields=fields, client=client, streams=redis_pipeline.load_queues()
    )


def _latest(client):
    entries = client.run(client.xrange(redis_pipeline.stream_name("content"), "-", "+"))
    assert entries
    return entries[-1]


@pytest.mark.integration
def test_kanban_card_roundtrip_keeps_searchable_board_list_and_card(local_index, redis_client, monkeypatch):
    def indexable(*, user_id, card_id, expected_version):
        return (user_id, card_id, int(expected_version)) == ("43", 23, 9)

    monkeypatch.setattr(jobs, "_kanban_card_indexable", indexable)
    card = {"id": 23, "board_id": 4, "list_id": 7, "title": '{"kind":"text"}', "priority": "high", "version": 9}
    with kanban.KanbanVectorSearch("43", local_index) as search:
        assert search.index_card(card)
        entry = _latest(redis_client)
        assert "item_id" not in entry[1] and json.loads(entry[1]["metadata"])["board_id"] == 4
        redis_client.run(_dispatch(redis_client, entry))
        [hit] = search.search("query", board_id=4)
        assert (hit["card_id"], hit["board_id"], hit["list_id"]) == (23, 4, 7)
        assert not search.search("query", board_id=9)
        assert search.search("query", priority="high") == [hit]


@pytest.mark.integration
def test_collections_retry_preserves_metadata_and_literal_text(local_index, redis_client, monkeypatch):
    seen = []
    text = '{"part": 123}'
    metadata = {"title": "true", "source": "001", "tags": ["one", "two"]}

    async def generate(**kwargs):
        seen.append(kwargs["media_content"])
        if len(seen) == 1:
            return {"status": "error", "retryable": True, "error": "fixture busy"}
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    monkeypatch.setattr(jobs, "generate_embeddings_for_media", generate)
    redis_client.run(
        embedding_queue.enqueue_embeddings_job_for_item(user_id=43, item_id=8, content=text, metadata=metadata)
    )
    entry = _latest(redis_client)
    redis_client.run(_dispatch(redis_client, entry))
    retry = _latest(redis_client)
    assert retry[0] != entry[0] and json.loads(retry[1]["metadata"]) == metadata
    redis_client.run(_dispatch(redis_client, retry))
    assert len(seen) == 2
    for item in seen:
        assert item["content"]["content"] == text
        assert item["media_item"]["metadata"] == metadata
        assert item["media_item"]["title"] == "true"


@pytest.mark.integration
@pytest.mark.parametrize("dlq_available", [True, False])
def test_content_worker_isolates_bad_messages_without_early_ack(local_index, redis_client, monkeypatch, dlq_available):
    queues = redis_pipeline.load_queues()
    stream, group = queues.streams["content"], queues.groups["content"]
    dlq = f"{redis_pipeline.dlq_prefix()}:content"
    processed = []

    async def generate(**kwargs):
        processed.append(kwargs["media_content"]["content"]["content"])
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    monkeypatch.setattr(jobs, "generate_embeddings_for_media", generate)

    async def work():
        if not dlq_available:
            await redis_client.set(dlq, "wrong type")
        bad = {"root_job_uuid": "bad", "user_id": "43", "request_source": "collections", "content": "invalid"}
        await redis_client.xadd(stream, bad)
        await redis_client.xadd(stream, dict(bad, item_id="not-numeric"))
        await redis_client.xadd(stream, dict(bad, item_id="9", metadata="["))
        await redis_client.xadd(stream, dict(bad, item_id="9", metadata="[]"))
        await embedding_queue.enqueue_embeddings_job_for_item(user_id=43, item_id=8, content="valid")
        stop = asyncio.Event()
        task = asyncio.create_task(redis_worker._worker_loop("content", "reader", stop))
        try:
            async with asyncio.timeout(8):
                while not task.done():
                    if processed and "valid" in processed:
                        pending = await redis_client.xpending(stream, group)
                        if pending["pending"] == (0 if dlq_available else 4):
                            break
                    await asyncio.sleep(0.01)
        finally:
            stop.set()
            await task
        assert processed == ["valid"]
        if dlq_available:
            failures = await redis_client.xrange(dlq)
            assert len(failures) == 4
            assert all(entry["failed_stage"] == "content" for _, entry in failures)
        else:
            assert (await redis_client.xpending(stream, group))["pending"] == 4

    redis_client.run(work())


def _seed_media(path, index):
    with jobs.managed_media_database(client_id="fixture", db_path=str(path)) as db:
        ids = [
            db.add_media_with_keywords(title=name, url=f"urn:redis-content:{name}", media_type="article", content=name)[
                0
            ]
            for name in ("overlap", "linked")
        ]
    index.store_in_chroma(
        "user_43_media_embeddings",
        ["overlap", "linked"],
        [[0.1, 0.3, 0.2]] * 2,
        [f"media_{mid}_chunk_0" for mid in ids],
        [{"media_id": str(mid)} for mid in ids],
    )
    return ids


def _media_snapshot(path, index, ids):
    with jobs.managed_media_database(client_id="fixture", db_path=str(path)) as db:
        state = [db.get_media_status_by_id(mid) for mid in ids]
    data = index.get_collection("user_43_media_embeddings").get(include=["documents", "embeddings"])
    rows = dict(zip(data["ids"], zip(data["documents"], data["embeddings"].tolist())))
    return state, rows


def _run_saved_item(redis_client, manager, *, through_jobs, fail):
    entry = _latest(redis_client)
    root = manager.get_job_by_uuid(entry[1]["root_job_uuid"])
    if through_jobs:
        payload = dict(root["payload"], root_job_uuid=root["uuid"])
        job = {"job_type": "content_embeddings", "payload": payload, "owner_user_id": "43"}
        if fail:
            with pytest.raises(jobs.EmbeddingsJobError) as failure:
                redis_client.run(jobs._handle_job(job))
            jobs._publish_terminal_failure(job, failure.value)
        else:
            redis_client.run(jobs._handle_job(job))
    else:
        redis_client.run(_dispatch(redis_client, entry))
    assert manager.get_job_by_uuid(root["uuid"])["status"] == ("failed" if fail else "completed")


@pytest.mark.integration
@pytest.mark.usefixtures("local_hf_tokenizer_lookups")
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("through_jobs", [False, True])
def test_saved_reading_item_cannot_replace_or_mark_overlapping_media(
    local_index, redis_client, tmp_path, monkeypatch, linked, through_jobs
):
    media_path = tmp_path / "media.db"
    monkeypatch.setattr(jobs, "get_user_media_db_path", lambda _: str(media_path))
    manager = JobManager(db_path=tmp_path / "jobs.db")
    service = ReadingService(43)
    with closing(service.collections), chroma.ChromaDBManager(user_id="43", user_embedding_config=local_index) as index:
        ids = _seed_media(media_path, index)
        before = _media_snapshot(media_path, index, ids)
        linked_id = ids[1] if linked else None

        async def fetch(*, url, content_override, **kwargs):
            return {"url": url, "content": content_override, "title": "Reading title", "media_id": linked_id}

        monkeypatch.setattr(service, "_fetch_article", fetch)

        def save(text, *, fail):
            result = redis_client.run(
                service.save_url(url="https://example.org/item", content_override=text, archive_mode="never")
            )
            assert result.item.id == ids[0] and result.item.media_id == linked_id
            _run_saved_item(redis_client, manager, through_jobs=through_jobs, fail=fail)
            assert _media_snapshot(media_path, index, ids) == before

        save("first reading text", fail=False)
        saved = index.get_collection("user_43_collection_items")
        data = saved.get(where={"item_id": str(ids[0])})
        assert data["ids"] == [f"item_{ids[0]}_chunk_0"]
        [metadata] = data["metadatas"]
        assert metadata["title"] == "Reading title" and metadata["origin"] == "reading"
        assert "media_id" not in metadata and metadata.get("linked_media_id") == linked_id

        async def unavailable(**kwargs):
            raise RuntimeError("fixture provider unavailable")

        with monkeypatch.context() as failure:
            failure.setattr(provider_runtime, "create_embeddings_batch_async", unavailable)
            save("changed reading text", fail=True)
        assert saved.get()["documents"] == ["first reading text"]
        save("word " * 1100, fail=False)
        assert len(saved.get(where={"item_id": str(ids[0])})["ids"]) > 1
        save("final reading text", fail=False)
        assert saved.get()["documents"] == ["final reading text"]


@pytest.mark.unit
def test_legacy_objects_and_json_looking_scalar_fields_preserve_types():
    from tldw_Server_API.app.core.Embeddings.content_payload import decode_content_payload

    fields = {"document_id": "123", "content": "[1]", "title": "null", "metadata": {"labels": ["true"]}}
    assert decode_content_payload(fields) == fields
    assert decode_content_payload(dict(fields, metadata=json.dumps(fields["metadata"]))) == fields


@pytest.mark.unit
def test_collection_identity_ignores_media_link_and_preserves_legacy_reading_jobs():
    for payload in (
        {"request_source": "collections", "item_id": 8, "media_id": 22},
        {"metadata": {"origin": "reading"}, "item_id": 8},
    ):
        assert jobs._job_media_id("content_embeddings", payload) == 8
        assert not jobs._should_track_media_state("content_embeddings", payload)
