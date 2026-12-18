"""Embedding admission, delivery recovery and failure handoff against native Redis."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pytest
from redis import Redis
from redis.asyncio import Redis as AsyncRedis

from tldw_Server_API.app.core.Embeddings import redis_pipeline
from tldw_Server_API.app.core.Embeddings.jobs_adapter import EmbeddingsJobsAdapter
from tldw_Server_API.app.core.Embeddings.services import redis_worker
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("stage", ["chunking", "content"])
@pytest.mark.parametrize("redis6", [False, True])
def test_guarded_dispatch_retry_concurrency_and_force(redis_client, stage, redis6, monkeypatch):
    if redis6:
        monkeypatch.setattr(redis_pipeline, "_GUARDED_APPEND", redis_pipeline._GUARDED_APPEND.replace(
            "if redis.acl_check_cmd then", "if false then"
        ))
    enqueue = getattr(redis_pipeline, f"enqueue_{stage}_job")
    stream = redis_pipeline.stream_name(stage)
    with Redis.from_url(redis_client.url, decode_responses=True) as redis:
        redis.set(stream, "wrong-type")
        def submit(client, force=False):
            return enqueue(root_job_uuid="fixture-root", payload={"media_id": 23},
                           force_regenerate=force, redis_client=client)

        with pytest.raises(Exception, match="WRONGTYPE|enqueue"):
            submit(redis)
        redis.delete(stream)
        barrier = Barrier(2)

        def competitor():
            with Redis.from_url(redis_client.url, decode_responses=True) as independent:
                barrier.wait(timeout=5)
                return submit(independent)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: competitor(), range(2)))
        assert sum(bool(response) for response in responses) == 1
        assert redis.xlen(stream) == 1
        assert submit(redis, force=True)
        assert redis.xlen(stream) == 2


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("lose_completion_reply", [False, True])
def test_failed_stage_dispatch_can_resume_same_root(redis_client, monkeypatch, tmp_path, backend, request,
                                                   lose_completion_reply):
    if backend == "sqlite":
        db = tmp_path / "jobs.db"
        ensure_jobs_tables(db)
        monkeypatch.setenv("JOBS_DB_PATH", str(db))
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    else:
        from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        ensure_jobs_tables_pg(dsn)
        monkeypatch.setenv("JOBS_DB_URL", dsn)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("JOBS_REQUIRE_COMPLETION_TOKEN", "1")
    stream = redis_pipeline.stream_name("chunking")
    with Redis.from_url(redis_client.url, decode_responses=True) as redis:
        monkeypatch.setattr(redis_pipeline, "create_sync_redis_client", lambda **kwargs: redis)
        adapter = EmbeddingsJobsAdapter()
        args = {"media_id": 73, "user_id": "43", "embedding_model": "fixture"}
        redis.set(stream, "wrong-type")
        with pytest.raises(Exception, match="WRONGTYPE|enqueue"):
            adapter.create_job(**args)
        failed, = adapter._jm.list_jobs(domain="embeddings", owner_user_id="43")
        assert failed["status"] == "failed"
        redis.delete(stream)
        retry = adapter.create_job(**args)
        assert (retry["uuid"], retry["status"]) == (failed["uuid"], "queued")
        replay = adapter.create_job(**args)
        assert replay["uuid"] == retry["uuid"]
        assert redis.xlen(stream) == 1
        assert adapter._jm.fail_job(retry["id"], error="stage rejected the input", retryable=False, enforce=False,
                                    completion_token=f"fixture-stage:{retry['uuid']}")
        redis.delete(f"embeddings:root:{retry['uuid']}:enqueued")
        assert adapter.create_job(**args)["status"] == "failed"
        assert redis.xlen(stream) == 1

        # A fresh root is delivered, abandoned, retried once, and completed by
        # a replacement worker. Both Jobs stores must expose its real result.
        args["media_id"] = 74
        active = adapter.create_job(**args)
        committed = []
        if lose_completion_reply:
            manager_type = type(adapter._jm)
            complete_job = manager_type.complete_job

            def lose_reply(manager, job_id, **kwargs):
                applied = complete_job(manager, job_id, **kwargs)
                if applied and job_id == active["id"] and not committed:
                    committed.append(manager.get_job_by_uuid(active["uuid"]))
                    raise ConnectionError("fixture lost reply after Jobs completion committed")
                return applied

            monkeypatch.setattr(manager_type, "complete_job", lose_reply)
        group = redis_pipeline.group_name("chunking")
        redis.xgroup_create(stream, group, id="0")
        entries = redis.xreadgroup(group, "original", {stream: ">"}, count=2)[0][1]
        redis.xack(stream, group, entries[0][0])
        redis.xclaim(stream, group, "original", 0, [entries[1][0]], idle=5000)
        attempts = []
        async def chunk(job, payload, **kwargs):
            attempts.append(payload.get("retry_count", "0"))
            if len(attempts) == 1:
                raise redis_worker.jobs_worker.EmbeddingsJobError("fixture retry", retryable=True, backoff_seconds=0)
            return {"total_chunks": 0, "chunks_processed": 0}, True
        monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", chunk)
        monkeypatch.setattr(redis_worker.jobs_worker, "_mark_media_embeddings_complete", lambda **kwargs: None)
        async def processing():
            stop = asyncio.Event()
            worker = asyncio.create_task(redis_worker._worker_loop("chunking", "replacement", stop))
            try:
                async def complete():
                    return (await redis_client.xpending(stream, group))["pending"] == 0 and len(attempts) == 2
                await _until(complete)
            finally:
                stop.set()
                await worker
        with _worker_settings(monkeypatch, redis_client):
            redis_client.run(processing())
        row = adapter._jm.get_job_by_uuid(active["uuid"])
        assert row["status"] == "completed"
        assert row["progress_percent"] == 100
        if lose_completion_reply:
            first, = committed
            assert (first["status"], first["progress_percent"], first["completion_token"]) == (
                "completed", 100, row["completion_token"],
            )
        assert attempts == ["0", "1"]
        assert redis.xlen(redis_pipeline.load_queues().dlq_stream("chunking")) == 0


@pytest.mark.parametrize("had_entry", [False, True])
@pytest.mark.parametrize("failed_root", [False, True])
def test_preupgrade_marker_recovers_without_duplicate(redis_client, monkeypatch, tmp_path, had_entry, failed_root):
    db = tmp_path / "jobs.db"
    ensure_jobs_tables(db)
    monkeypatch.setenv("JOBS_DB_PATH", str(db))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    stream = redis_pipeline.stream_name("chunking")
    with Redis.from_url(redis_client.url, decode_responses=True) as redis:
        monkeypatch.setattr(redis_pipeline, "create_sync_redis_client", lambda **kwargs: redis)
        adapter = EmbeddingsJobsAdapter()
        args = {"media_id": 75, "user_id": "43", "embedding_model": "fixture"}
        row = adapter.create_job(**args)
        if not had_entry:
            redis.delete(stream)
        for i in range(103):
            redis.xadd(stream, {"root_job_uuid": f"other-{i}"})
        marker = f"embeddings:root:{row['uuid']}:enqueued"
        redis.set(marker, "1", ex=300)
        if failed_root:
            assert adapter._jm.fail_job(row["id"], error="Failed to enqueue embeddings job to Redis",
                                        retryable=False, enforce=False)
        assert adapter.create_job(**args)["status"] == "queued"
        assert adapter.create_job(**args)["uuid"] == row["uuid"]
        assert redis.xlen(stream) == 104
        assert redis.get(marker) != "1"


def test_admission_recognizes_a_committed_append_after_a_lost_reply(redis_client):
    with Redis.from_url(redis_client.url, decode_responses=True) as redis:
        class LostReply:
            def eval(self, *args):
                redis.eval(*args)
                raise ConnectionError("fixture dropped the committed reply")

            get = redis.get

        assert redis_pipeline.enqueue_content_job(payload={"content": "fixture"}, root_job_uuid="fixture",
                                                  force_regenerate=False, redis_client=LostReply()) is None
        assert redis.xlen(redis_pipeline.stream_name("content")) == 1


def test_unavailable_dlq_keeps_source_pending_after_stage_failure(redis_client, monkeypatch):
    """Refuse a handoff before commit, then lose the reply on a successful redelivery."""
    queues = redis_pipeline.load_queues()
    stream, group = queues.streams["content"], queues.groups["content"]
    observed = []
    async def refuse_stage(*args, **kwargs):
        observed.append("stage")
        raise redis_worker.jobs_worker.EmbeddingsJobError("fixture")
    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", refuse_stage)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_job", lambda *a, **kw: observed.append(kw["status"]))

    async def run():
        redis = redis_client.client
        await redis_worker._ensure_group(redis, stream=stream, group=group)
        await redis.xadd(stream, {"item_id": 1, "root_job_uuid": "fixture", "user_id": "43",
                                  "collection_name": "fixture", "document_id": "42"})
        (_, [(mid, fields)]), = await redis.xreadgroup(group, "original", {stream: ">"})
        class FaultyTransport:
            async def eval(self, script, numkeys, *args):
                if "finish" in args and numkeys == 4:
                    if len(failures) == 1:
                        await redis.eval(script, numkeys, *args)
                    failures.append("unconfirmed")
                    raise ConnectionError("fixture handoff unavailable")
                return await redis.eval(script, numkeys, *args)
        failures = []
        sink = FaultyTransport()
        for owner in ("original", "replacement"):
            await redis.xclaim(stream, group, owner, 0, [mid])
            delivery = redis_worker._Delivery(sink, stream, group, owner, mid)
            with pytest.raises(ConnectionError, match="handoff"):
                await redis_worker._handle_stage_message(stage="content", message_id=mid, fields=fields,
                                                         client=sink, streams=queues, delivery=delivery)
            assert (await redis.xpending(stream, group))["pending"] == int(owner == "original")
            assert await redis.xlen(queues.dlq_stream("content")) == int(owner == "replacement")
        assert observed == ["stage", "failed"]
    redis_client.run(run())


@contextmanager
def _worker_settings(monkeypatch, redis_client):
    with monkeypatch.context() as settings:
        settings.setenv("EMBEDDINGS_REDIS_RECLAIM_IDLE_MS", "120")
        settings.setenv("EMBEDDINGS_REDIS_POLL_INTERVAL_MS", "15")
        settings.setenv("EMBEDDINGS_REDIS_BATCH_SIZE", "1")
        async def factory(**kwargs):
            return AsyncRedis.from_url(redis_client.url, decode_responses=True)
        settings.setattr(redis_worker, "create_async_redis_client", factory)
        settings.setattr(redis_worker.jobs_worker, "_update_root_progress", lambda *args, **kwargs: None)
        settings.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *args: ("fixture", "fixture"))
        yield settings


async def _until(check):
    async with asyncio.timeout(4):
        while not await check():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("custom", [False, True])
def test_reclaimed_structured_failure_survives_dlq_outage(redis_client, monkeypatch, admin_user, custom):
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.main import app
    if custom:
        monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_CONTENT", "fixture:contents")
        monkeypatch.setenv("EMBEDDINGS_REDIS_DLQ_PREFIX", "fixture:errors")
    queues = redis_pipeline.load_queues()
    stream, group = queues.streams["content"], queues.groups["content"]
    dlq = queues.dlq_stream("content")
    calls, terminals = [], []
    metadata = {"topics": ["one", "two"]}
    async def stage(job, payload, **kwargs):
        calls.append(payload["metadata"])
        raise redis_worker.jobs_worker.EmbeddingsJobError("fixture failure")

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", stage)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_job", lambda *args, **kw: terminals.append(kw["status"]))
    async def run():
        redis = redis_client.client
        await redis_worker._ensure_group(redis, stream=stream, group=group)
        await redis.set(dlq, "temporarily unavailable")
        await redis.xadd(stream, {"root_job_uuid": "root", "user_id": "43", "item_id": "1",
                                  "metadata": json.dumps(metadata), "collection_name": "items", "document_id": "1"})
        await redis.xreadgroup(group, "abandoned-worker", {stream: ">"})
        stop = asyncio.Event()
        task = asyncio.create_task(redis_worker._worker_loop("content", "replacement", stop))
        try:
            async def attempted():
                return bool(calls)
            await _until(attempted)
            assert (await redis.xpending(stream, group))["pending"] == 1
            await redis.delete(dlq)
            async def recovered():
                return await redis.xlen(dlq) == 1 and (await redis.xpending(stream, group))["pending"] == 0
            await _until(recovered)
        finally:
            stop.set()
            await asyncio.wait_for(task, 2)
        _, record = (await redis.xrange(dlq))[0]
        assert json.loads(record["metadata"]) == metadata
        assert record["error"] == "fixture failure"
        assert calls == [metadata]
        assert terminals == ["failed"]
        return (await redis.xrange(dlq))[0][0]

    with _worker_settings(monkeypatch, redis_client):
        entry_id = redis_client.run(run())
    with TestClient(app) as http:
        http.cookies.set("csrf_token", "x")
        http.headers.update({"X-CSRF-Token": "x", "Authorization": "Bearer key"})
        response = http.post("/api/v1/embeddings/dlq/requeue", json={"stage": "content", "entry_id": entry_id})
        assert response.status_code == 200, response.text
    with Redis.from_url(redis_client.url, decode_responses=True) as redis:
        _, recovered = redis.xrevrange(stream, count=1)[0]
        assert redis_worker._normalize_payload(recovered)["metadata"] == metadata
        assert "error" not in recovered
        assert redis.xlen(dlq) == 0


@pytest.mark.parametrize("redis6", [False, True])
def test_idle_and_fresh_delivery_alternate_with_a_bounded_batch(redis_client, monkeypatch, redis6):
    queues = redis_pipeline.load_queues()
    source, group = queues.streams["chunking"], queues.groups["chunking"]
    order = []

    async def stage(job, payload, **kwargs):
        order.append(payload["root_job_uuid"])
        return {"chunks_path": "fixture", "chunks_processed": 1}, False

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", stage)
    async def run():
        redis = redis_client.client
        await redis_worker._ensure_group(redis, stream=source, group=group)
        for name in ("old-1", "old-2", "old-3", "fresh"):
            await redis.xadd(source, {"root_job_uuid": name, "media_id": "23", "user_id": "43"})
        (_, old), = await redis.xreadgroup(group, "abandoned", {source: ">"}, count=3)
        await redis.xclaim(source, group, "abandoned", 0, [mid for mid, _ in old], idle=5000)
        stop = asyncio.Event()
        worker = asyncio.create_task(redis_worker._worker_loop("chunking", "most-recent", stop))
        try:
            async def done():
                return await redis.xlen(queues.streams["embedding"]) == 4
            await _until(done)
        finally:
            stop.set()
            await asyncio.wait_for(worker, 2)
        assert order == ["old-1", "fresh", "old-2", "old-3"]
        assert (await redis.xpending(source, group))["pending"] == 0
    with _worker_settings(monkeypatch, redis_client) as settings:
        probes = []
        if redis6:
            from redis.exceptions import ResponseError
            async def unavailable(*args, **kwargs):
                probes.append("XAUTOCLAIM")
                raise ResponseError("unknown command 'XAUTOCLAIM'")
            settings.setattr(AsyncRedis, "xautoclaim", unavailable)
            settings.setattr(redis_worker, "_DELIVERY", redis_worker._DELIVERY.replace(
                "if redis.acl_check_cmd then", "if false then"
            ))
        redis_client.run(run())
        if redis6:
            assert probes == ["XAUTOCLAIM"]


@pytest.mark.parametrize("lost_after_commit", [False, True])
def test_stage_handoff_survives_lost_reply_without_failure_or_duplicate(redis_client, monkeypatch, lost_after_commit):
    queues = redis_pipeline.load_queues()
    stream, group = queues.streams["chunking"], queues.groups["chunking"]
    calls, terminals = [], []
    async def stage(job, payload, **kwargs):
        calls.append(job["uuid"])
        return {"chunks_path": "fixture", "chunks_processed": 1}, False
    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", stage)
    monkeypatch.setattr(redis_worker.jobs_worker, "_update_root_job", lambda *a, **kw: terminals.append(kw))

    async def run():
        stopped = asyncio.Event()
        async def factory(**kwargs):
            client = AsyncRedis.from_url(redis_client.url, decode_responses=True)
            original = client.eval
            async def interrupted(script, nkeys, *args):
                if script == redis_worker._DELIVERY and args[nkeys + 3] == "finish" and not stopped.is_set():
                    if lost_after_commit:
                        await original(script, nkeys, *args)
                    stopped.set()
                    raise ConnectionError("fixture lost connection")
                return await original(script, nkeys, *args)
            client.eval = interrupted
            return client
        settings.setattr(redis_worker, "create_async_redis_client", factory)
        redis = redis_client.client
        await redis.xadd(stream, {"media_id": 23, "user_id": "43", "root_job_uuid": "fixture"})
        await asyncio.wait_for(redis_worker._worker_loop("chunking", "original", stopped), 2)
        assert (await redis.xpending(stream, group))["pending"] == int(not lost_after_commit)
        stop = asyncio.Event()
        replacement = asyncio.create_task(redis_worker._worker_loop("chunking", "replacement", stop))
        try:
            async def done():
                return (await redis.xpending(stream, group))["pending"] == 0
            await _until(done)
        finally:
            stop.set()
            await replacement
        assert len(calls) == 1
        assert terminals == []
        assert await redis.xlen(queues.streams["embedding"]) == 1
        assert await redis.xlen(queues.dlq_stream("chunking")) == 0
    with _worker_settings(monkeypatch, redis_client) as settings:
        redis_client.run(run())


def test_live_worker_and_prefetched_delivery_keep_ownership(redis_client, monkeypatch):
    queues = redis_pipeline.load_queues()
    stream, group = queues.streams["chunking"], queues.groups["chunking"]
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def stage(job, payload, **kwargs):
        calls.append(job["uuid"])
        started.set()
        await release.wait()
        return {"chunks_path": "fixture", "chunks_processed": 1}, False
    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", stage)
    async def run():
        redis = redis_client.client
        for name in ("first", "prefetched"):
            await redis.xadd(stream, {"media_id": 23, "user_id": "43", "root_job_uuid": name})
        stop = asyncio.Event()
        worker = asyncio.create_task(redis_worker._worker_loop("chunking", "shared-name", stop))
        rival = None
        try:
            await asyncio.wait_for(started.wait(), 2)
            rival = asyncio.create_task(redis_worker._worker_loop("chunking", "shared-name", stop))
            await asyncio.sleep(0.4)
            pending = await redis.xpending_range(stream, group, "-", "+", 2)
            assert len({row["consumer"] for row in pending}) == 1
            assert [row["times_delivered"] for row in pending] == [1, 1]
            assert len(calls) == 1
            release.set()
            async def done():
                return await redis.xlen(queues.streams["embedding"]) == 2
            await _until(done)
        finally:
            release.set()
            stop.set()
            await asyncio.gather(*(task for task in (worker, rival) if task))
    with _worker_settings(monkeypatch, redis_client) as settings:
        settings.setenv("EMBEDDINGS_REDIS_BATCH_SIZE", "2")
        redis_client.run(run())


@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
def test_replayed_media_failure_preserves_version_and_sync_entry(backend_name, request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

    backend = None
    if backend_name == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="stream-fixture", backend=backend)
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="Fixture", url="urn:embedding:fixture", media_type="audio", content="Fixture"
        )
        def snapshot():
            with db.transaction() as conn:
                media = db._fetchone_with_connection(conn, "SELECT version, vector_processing, chunking_status "
                                                      "FROM Media WHERE id = ?", (media_id,))
                sync = db._fetchone_with_connection(conn, "SELECT COUNT(*) AS entries FROM sync_log", ())
            return dict(media), sync["entries"]
        before, count_before = snapshot()
        db.mark_embeddings_error(media_id, "transient fixture")
        first, count_first = snapshot()
        assert first["version"] == before["version"] + 1
        assert first["vector_processing"] == -1
        assert count_first > count_before
        db.mark_embeddings_error(media_id, "transient fixture")
        assert snapshot() == (first, count_first)
        db.mark_embeddings_error(media_id, "different failure")
        assert snapshot()[0]["version"] == first["version"] + 1
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.parametrize(("backend_name", "legacy"), [("sqlite", False), ("postgres", False),
                                                    ("sqlite", True), ("postgres", True)])
def test_admin_recovers_a_real_failed_kanban_stage_and_its_root(
    redis_client, admin_user, backend_name, legacy, request, tmp_path, monkeypatch,
):
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.main import app

    if backend_name == "postgres":
        from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        ensure_jobs_tables_pg(dsn)
        monkeypatch.setenv("JOBS_DB_URL", dsn)
        manager = JobManager(backend="postgres", db_url=dsn)
    else:
        db = tmp_path / "jobs.db"
        ensure_jobs_tables(db)
        monkeypatch.setenv("JOBS_DB_PATH", str(db))
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        manager = JobManager(db_path=db)
    monkeypatch.setenv("JOBS_REQUIRE_COMPLETION_TOKEN", "1")
    payload = {"content": "fixture card", "collection_name": "kanban_user_43", "document_id": "card_12",
               "request_source": "kanban", "card_id": 12, "user_id": "43", "current_stage": "content",
               "metadata": {"labels": ["one"]}, "embedding_model": "text-embedding-3-small",
               "embedding_provider": "openai"}
    root = manager.create_job(domain="embeddings", queue="low", job_type="embeddings_pipeline", payload=payload,
                              max_retries=0, owner_user_id="43")
    payload["root_job_uuid"] = root["uuid"]
    queues = redis_pipeline.load_queues()
    stream, group, dlq = queues.streams["content"], queues.groups["content"], queues.dlq_stream("content")
    phases = [12] if legacy else []
    retired = []
    def indexable(**kwargs):
        phases.append(kwargs["card_id"])
        if len(phases) == 1:
            raise RuntimeError("fixture lookup failed")
        if not legacy:
            old_token, = retired
            # The first owner can wake after another worker published the DLQ
            # and an operator readmitted the root, before this stage completes.
            assert not manager.fail_job(root["id"], error="fixture lookup failed", enforce=False, retryable=False,
                                        completion_token=old_token)
            assert not manager.complete_job(root["id"], result={"late": True}, enforce=False,
                                            completion_token=old_token)
            assert manager.get_job_by_uuid(root["uuid"])["status"] == "queued"
            assert not manager.update_job_progress(root["id"], progress_percent=99, active_only=True,
                                                   delivery_token=old_token)
            assert not manager.update_job_result(root["id"], result={"late": True}, active_only=True,
                                                 delivery_token=old_token)
            redis_worker.jobs_worker._project_job_error(payload={"media_generation": 1}, user_id="43", media_id=12,
                                                        root_uuid=root["uuid"], error_message="fixture lookup failed",
                                                        delivery_token=old_token)
            if len(phases) == 2:
                raise redis_worker.jobs_worker.EmbeddingsJobError("retry the restored stage", retryable=True, backoff_seconds=0)
        return False
    monkeypatch.setattr(redis_worker.jobs_worker, "_kanban_card_indexable", indexable)
    monkeypatch.setattr(redis_worker.jobs_worker, "_embedding_config_for_user", lambda: {"USER_DB_BASE_DIR": str(tmp_path)})
    monkeypatch.setattr(redis_worker.jobs_worker, "_mark_media_embeddings_error_safely",
                        lambda **kwargs: pytest.fail("retired failure changed media after readmission"))
    async def work(wanted, expected_count):
        stop = asyncio.Event()
        worker = asyncio.create_task(redis_worker._worker_loop("content", "worker", stop))
        try:
            async def done():
                return (len(phases) == expected_count and
                        manager.get_job_by_uuid(root["uuid"])["status"] == wanted and
                        (await redis_client.xpending(stream, group))["pending"] == 0)
            await _until(done)
        finally:
            stop.set()
            await worker
    with _worker_settings(monkeypatch, redis_client) as settings:
        settings.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda model, provider: (model, provider))
        if legacy:
            from tldw_Server_API.app.core.Embeddings import dlq_requeue

            settings.setattr(dlq_requeue, "_PUBLISH", dlq_requeue._PUBLISH.replace(
                "if redis.acl_check_cmd then", "if false then"
            ))
            with settings.context() as old:
                old.delenv("JOBS_REQUIRE_COMPLETION_TOKEN")
                assert manager.fail_job(root["id"], error="fixture lookup failed", enforce=False, retryable=False)
            redis_client.run(redis_client.xadd(dlq, redis_pipeline.encode_stream_payload({
                **payload, "failed_stage": "content", "error": "fixture lookup failed",
            })))
        else:
            redis_client.run(redis_client.xadd(stream, redis_pipeline.encode_stream_payload(payload)))
            redis_client.run(work("failed", 1))
        [(mid, failed)] = redis_client.run(redis_client.xrange(dlq))
        assert failed["error"] == "fixture lookup failed"
        if not legacy:
            retired.append(manager.get_job_by_uuid(root["uuid"])["completion_token"])
        with TestClient(app) as client:
            client.cookies.set("csrf_token", "x")
            client.headers.update({"X-CSRF-Token": "x", "Authorization": "Bearer key"})
            def requeue(delete):
                body = {"stage": "content", "delete_from_dlq": delete}
                if legacy and backend_name == "sqlite":
                    body["override_fields"] = {"card_id": "unindexable-fixture"}
                if backend_name == "sqlite":
                    response = client.post("/api/v1/embeddings/dlq/requeue", json={**body, "entry_id": mid})
                else:
                    response = client.post("/api/v1/embeddings/dlq/requeue/bulk", json={**body, "entry_ids": [mid]})
                assert response.status_code == 200, response.text
                data = response.json()
                if backend_name == "postgres":
                    data, = data["results"]
                assert data["root_job_uuid"] == root["uuid"]
                return data["live_entry_id"]
            assert requeue(False) == requeue(True)
        expected_calls = (1 if backend_name == "sqlite" else 2) if legacy else 3
        redis_client.run(work("completed", expected_calls))
        row = manager.get_job_by_uuid(root["uuid"])
        assert row["result"]["skip_reason"] == "card_not_indexable"
        assert row["completion_token"]
        assert phases == [12] * expected_calls
        assert not manager.update_job_progress(root["id"], progress_percent=1, active_only=True)
        assert not manager.update_job_result(root["id"], result={"stale": True}, active_only=True)
        assert manager.get_job_by_uuid(root["uuid"])["result"] == row["result"]


def test_redis6_pending_scan_cannot_steal_a_renewed_delivery(redis_client):
    stream, group = "fixture:reclaim", "workers"
    async def run():
        redis = redis_client.client
        await redis_worker._ensure_group(redis, stream=stream, group=group)
        mid = await redis.xadd(stream, {"content": "fixture"})
        await redis.xreadgroup(group, "active", {stream: ">"})
        await redis.xclaim(stream, group, "active", 0, [mid], idle=5000)
        async with AsyncRedis.from_url(redis_client.url, decode_responses=True) as peer:
            class ClaimAfterRenewal:
                async def xpending_range(self, *args):
                    records = await peer.xpending_range(*args)
                    # The current owner renewed after the candidate scan.
                    await redis.xclaim(stream, group, "active", 0, [mid], justid=True)
                    return records

                xclaim = peer.xclaim
            _, claimed, auto = await redis_worker._reclaim(ClaimAfterRenewal(), stream, group, "replacement",
                                                          500, "0-0", 1, False)
        assert claimed == []
        assert not auto
        pending, = await redis.xpending_range(stream, group, "-", "+", 1)
        assert pending["consumer"] == "active"
    redis_client.run(run())
