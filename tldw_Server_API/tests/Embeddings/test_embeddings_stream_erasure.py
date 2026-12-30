"""Handled and erased messages must not stay in the embeddings Redis streams (ADR-374)."""

import asyncio
import json

import pytest
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.exceptions import AuthenticationError
from redis.exceptions import ConnectionError as RedisConnectionError

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import redis_pipeline
from tldw_Server_API.app.core.Embeddings.services import redis_worker

pytestmark = pytest.mark.integration

STAGES = ("chunking", "embedding", "storage", "content")
QUEUES = redis_pipeline.load_queues()


def _text(owner):
    return f"private-literature-marker<{owner}>"


def _message(owner, **changes):
    return {"user_id": owner, "root_job_uuid": f"root-{owner}", "content": _text(owner), "document_id": "1",
            "collection_name": "c", **changes}


@pytest.fixture
def redis(redis_client, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_REDIS_URL", redis_client.url)
    monkeypatch.setenv("EMBEDDINGS_REDIS_POLL_INTERVAL_MS", "15")
    monkeypatch.setitem(settings, "REDIS_URL", redis_client.url)

    async def connect(**_kwargs):
        return AsyncRedis.from_url(redis_client.url, decode_responses=True)

    monkeypatch.setattr(redis_worker, "create_async_redis_client", connect)
    monkeypatch.setattr(redis_worker, "_job_was_cancelled", lambda _root: False)
    for name in ("_update_root_progress", "_update_root_result", "_update_root_job"):
        monkeypatch.setattr(redis_worker.jobs_worker, name, lambda *_a, **_k: None)
    monkeypatch.setattr(redis_worker.jobs_worker, "_resolve_model_provider", lambda *_a: ("model", "provider"))
    with Redis.from_url(redis_client.url, decode_responses=True) as client:
        yield client


def _dump(redis, *, without=None):
    """Every key with its value, optionally without the entries and keys that mention a text."""
    found = {}
    for key in redis.scan_iter():
        value = {"stream": redis.xrange, "hash": redis.hgetall, "string": redis.get}[redis.type(key)](key)
        if isinstance(value, list):
            found[key] = [entry for entry in value if not without or without not in repr(entry)]
        elif not without or without not in repr(value):
            found[key] = value
    return found


def _claimed(redis, stage):
    return {entry["message_id"] for entry in redis.xpending_range(
        QUEUES.streams[stage], QUEUES.groups[stage], "-", "+", 100)}


def _work(stage, until):
    """Run one worker of this stage until the condition holds."""

    async def run():
        stop = asyncio.Event()
        worker = asyncio.create_task(redis_worker._worker_loop(stage, "worker", stop))
        try:
            async with asyncio.timeout(10):
                while not until():
                    await asyncio.sleep(0.01)
        finally:
            stop.set()
            await worker

    asyncio.run(run())


def _idle(redis, stage):
    """Whether everything in the stream was delivered and settled."""
    groups = redis.xinfo_groups(QUEUES.streams[stage]) if redis.exists(QUEUES.streams[stage]) else []
    return bool(groups) and groups[0]["pending"] == 0 and groups[0]["last-delivered-id"] != "0-0"


@pytest.mark.parametrize("fails", [False, True])
def test_a_handled_message_leaves_its_stream(redis, monkeypatch, fails):
    async def content(*_args, **_kwargs):
        if fails:
            raise redis_worker.jobs_worker.EmbeddingsJobError("bad input", retryable=False)
        return {"embedding_count": 1}

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", content)
    redis.xadd(QUEUES.streams["content"], _message("7"))
    _work("content", lambda: _idle(redis, "content"))

    assert redis.xrange(QUEUES.streams["content"]) == []
    # Operators can still see and retry a failure.
    assert redis.xlen(QUEUES.dlq_stream("content")) == int(fails)


def test_a_message_that_cannot_be_deleted_is_still_settled(redis, monkeypatch):
    """A Redis account may lack XDEL. The work must not run again because of it."""
    monkeypatch.setattr(redis_worker, "_DELIVERY", redis_worker._DELIVERY.replace("'XDEL'", "'NOSUCHCOMMAND'"))
    runs = []

    async def content(*_args, **_kwargs):
        runs.append(True)
        return {"embedding_count": 1}

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", content)
    redis.xadd(QUEUES.streams["content"], _message("7"))
    _work("content", lambda: _idle(redis, "content"))
    assert runs == [True]


def test_worker_removes_messages_that_were_handled_before_the_upgrade(redis, monkeypatch):
    """Only acknowledged entries go. Waiting and unfinished ones are somebody's work."""
    stream, group = QUEUES.streams["content"], QUEUES.groups["content"]
    ids = [redis.xadd(stream, _message("7", n=n)) for n in range(205)]
    redis.xgroup_create(stream, group, id="0")
    redis.xreadgroup(group, "earlier-worker", {stream: ">"}, count=203)
    unfinished = [ids[0], ids[150], ids[202]]
    # A deleted entry that is still pending must not push others out of view.
    redis.xdel(stream, ids[1])
    redis.xack(stream, group, *[mid for mid in ids[2:203] if mid not in unfinished])

    asyncio.run(_remove_handled(redis))

    assert [mid for mid, _ in redis.xrange(stream)] == [*unfinished, *ids[203:]]


async def _remove_handled(redis):
    client = await redis_worker.create_async_redis_client()
    try:
        await redis_worker._remove_handled(client, QUEUES.streams["content"], QUEUES.groups["content"])
    finally:
        await client.aclose()


def test_worker_cleans_up_when_it_starts(redis):
    stream, group = QUEUES.streams["content"], QUEUES.groups["content"]
    mid = redis.xadd(stream, _message("7"))
    redis.xgroup_create(stream, group, id="0")
    redis.xreadgroup(group, "earlier-worker", {stream: ">"})
    redis.xack(stream, group, mid)
    _work("content", lambda: redis.xlen(stream) == 0)


def _fill(redis, owner):
    """Everything Redis can hold for one user: waiting, claimed, handled and failed messages, and their keys."""
    for stage in STAGES:
        stream, group = QUEUES.streams[stage], QUEUES.groups[stage]
        if not redis.exists(stream):
            redis.xgroup_create(stream, group, id="0", mkstream=True)
        handled, claimed = redis.xadd(stream, _message(owner)), redis.xadd(stream, _message(owner))
        redis.xreadgroup(group, f"worker-{owner}", {stream: ">"})
        redis.xack(stream, group, handled)
        redis.set(redis_worker._Delivery(None, stream, group, "", claimed).key,
                  json.dumps({"action": "completed", "result": {}, "payload": _message(owner), "user_id": owner}))
        # The checkpoint of a retry has no owner of its own, only the message it will send.
        redis.set(redis_worker._Delivery(None, stream, group, "", f"{claimed}9").key,
                  json.dumps({"action": stage, "result": _message(owner)}))
        redis.xadd(stream, _message(owner))
        dlq = QUEUES.dlq_stream(stage)
        failed = redis.xadd(dlq, _message(owner, error=_text(owner), payload=json.dumps(_message(owner))))
        # Entries written by older versions name the owner only inside the original message.
        redis.xadd(dlq, {"error": "e", "payload": json.dumps(_message(owner))})
        redis.hset(f"dlqstate:{dlq}:{failed}", mapping={"state": "quarantined", "operator_note": _text(owner)})
        redis.set(f"dlqrequeue:{dlq}:{failed}", f"abc 1-0 0 {_text(owner)}")
        proof = json.dumps({"root": f"root-{owner}", "owner": owner, "token": None, "error": _text(owner)})
        redis.set(redis_pipeline.admin_receipt_key(stream, f"ref-{owner}"), f"1-0 {proof}")


def test_erasure_clears_the_subject_from_redis_and_nobody_else(redis):
    # "77" must not be taken for "7".
    for owner in ("7", "77", "8"):
        _fill(redis, owner)
    others = _dump(redis, without=_text("7"))
    claimed = {stage: _claimed(redis, stage) for stage in STAGES}

    assert redis_pipeline.erase_subject_messages(7) == 4 * 5

    assert _text("7") not in repr(_dump(redis))
    assert _dump(redis) == others
    for stage in STAGES:
        assert _claimed(redis, stage) == claimed[stage] & {mid for mid, _ in others[QUEUES.streams[stage]]}
    assert redis_pipeline.erase_subject_messages(7) == 0


def test_messages_without_an_owner_belong_only_to_a_single_user_account(redis):
    redis.xadd(QUEUES.streams["content"], {"content": "x", "root_job_uuid": "r"})
    redis.xadd(QUEUES.dlq_stream("content"), {"payload": "not json"})
    damaged = f"{QUEUES.streams['content']}:embedding-pending:group:1-0"
    redis.set(damaged, "not json")
    assert redis_pipeline.erase_subject_messages(1) == 0
    assert redis.exists(damaged)
    assert redis_pipeline.erase_subject_messages(1, include_unowned=True) == 2
    assert _dump(redis) == {QUEUES.streams["content"]: [], QUEUES.dlq_stream("content"): []}


def test_a_worker_cannot_pass_on_a_message_that_was_erased_while_it_worked(redis, monkeypatch):
    async def chunk(*_args, **_kwargs):
        redis_pipeline.erase_subject_messages(7)
        return {"chunks_processed": 1, "total_chunks": 1}, False

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_chunking_job", chunk)
    redis.xadd(QUEUES.streams["chunking"], _message("7", media_id=1))
    _work("chunking", lambda: _idle(redis, "chunking"))
    assert _text("7") not in repr(_dump(redis))


def test_waiting_work_of_other_users_still_runs(redis, monkeypatch):
    ran = []

    async def content(_job, _payload, *, user_id, **_kwargs):
        ran.append(user_id)
        return {"embedding_count": 1}

    monkeypatch.setattr(redis_worker.jobs_worker, "_handle_content_job", content)
    for owner in ("8", "7", "9", "7"):
        redis.xadd(QUEUES.streams["content"], _message(owner))
    redis_pipeline.erase_subject_messages(7)
    _work("content", lambda: len(ran) >= 2 and _idle(redis, "content"))
    assert ran == ["8", "9"]


@pytest.mark.parametrize(
    ("env", "enabled", "url", "error", "stops"),
    [
        ({}, False, "redis://localhost:6379/0", RedisConnectionError, False),
        ({}, True, "redis://localhost:6379/0", RedisConnectionError, True),
        ({}, False, "redis://queue.internal:6379/0", RedisConnectionError, True),
        ({"REDIS_URL": "redis://localhost:6379/0"}, False, "redis://localhost:6379/0", RedisConnectionError, True),
        # Something answered, so there is a server that can hold messages.
        ({}, False, "redis://localhost:6379/0", AuthenticationError, True),
    ],
)
def test_an_unreachable_redis_stops_the_erasure_unless_none_is_set_up(monkeypatch, env, enabled, url, error, stops):
    """Redis is optional. Skipping one that is only down would report text as erased that is still there."""
    for name in ("REDIS_URL", "EMBEDDINGS_REDIS_URL"):
        monkeypatch.delenv(name, raising=False)
        if name in env:
            monkeypatch.setenv(name, env[name])
    monkeypatch.setitem(settings, "REDIS_ENABLED", enabled)
    monkeypatch.setitem(settings, "REDIS_URL", url)

    def refuse(**_kwargs):
        raise error("no answer")

    monkeypatch.setattr(redis_pipeline, "create_sync_redis_client", refuse)
    if stops:
        with pytest.raises(error):
            redis_pipeline.erase_subject_messages(7)
    else:
        assert redis_pipeline.erase_subject_messages(7) == 0
