"""Cross-route recovery against the real Redis fixture and in-memory adapter."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
import redis.asyncio as aioredis
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from tldw_Server_API.app.core.Embeddings import dlq_requeue
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.main import app

LIVE = "embeddings:embedding"
DLQ = LIVE + ":dlq"
URL = "/api/v1/embeddings/dlq/"
pytestmark = pytest.mark.integration


def _submit(entry, *, bulk=False, delete=True, overrides=None):
    body = {"stage": "embedding", "delete_from_dlq": delete, "override_fields": overrides}
    body["entry_ids" if bulk else "entry_id"] = [entry] if bulk else entry
    return TestClient(app).post(URL + ("requeue/bulk" if bulk else "requeue"), json=body)


def _result(response, bulk):
    assert response.status_code == 200, response.text
    return response.json()["results"][0] if bulk else response.json()


def _state(entry, value):
    return TestClient(app).post(
        URL + "state",
        json={
            "stage": "embedding",
            "entry_id": entry,
            "state": value,
            "operator_note": "checked",
        },
    )


@pytest.mark.parametrize("delete", [True, False])
def test_single_and_bulk_share_one_approved_publication(redis_client, admin_user, delete):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "A", "dlq_state": "quarantined", "error": "old"}))
    assert _state(entry, "approved_for_requeue").status_code == 200
    start = Barrier(2)

    def recover(bulk):
        start.wait(timeout=10)
        return _result(_submit(entry, bulk=bulk, delete=delete), bulk)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(recover, (False, True)))
    live = db.run(db.xrange(LIVE))
    assert len(live) == 1
    assert live[0][1] == {"job_id": "A"}
    assert [item["live_entry_id"] for item in results] == [live[0][0]] * 2
    assert db.run(db.xlen(DLQ)) == int(not delete)
    state = db.run(db.hgetall(f"dlqstate:{DLQ}:{entry}"))
    if delete:
        assert state == {}
    else:
        assert state["state"] == "approved_for_requeue"
    assert _result(_submit(entry, delete=delete), False)["live_entry_id"] == live[0][0]
    assert db.run(db.xlen(LIVE)) == 1


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("delete", [False, True])
def test_lost_response_after_publish_is_replayable(redis_client, admin_user, monkeypatch, bulk, delete):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "B", "retry_count": "2"}))
    original = aioredis.Redis.eval

    async def lose_reply(client, script, n, *args):
        result = await original(client, script, n, *args)
        if DLQ in args[:n] and LIVE in args[:n]:
            raise RedisConnectionError("lost response after commit")
        return result

    with monkeypatch.context() as ctx:
        ctx.setattr(aioredis.Redis, "eval", lose_reply)
        failed = _submit(entry, bulk=bulk, delete=delete, overrides={"retry_count": 0})
    if bulk:
        assert _result(failed, True)["status"] == "error"
    else:
        assert failed.status_code == 500
    live = db.run(db.xrange(LIVE))
    assert len(live) == 1
    result = _result(_submit(entry, bulk=bulk, delete=delete, overrides={"retry_count": 0}), bulk)
    assert result["live_entry_id"] == live[0][0]
    assert db.run(db.xrange(LIVE)) == [(live[0][0], {"job_id": "B", "retry_count": "0"})]
    assert db.run(db.xlen(DLQ)) == int(not delete)


def test_bulk_isolates_unavailable_state_and_duplicates(redis_client, admin_user):
    db = redis_client
    good, blocked, broken = [db.run(db.xadd(DLQ, {"job_id": job})) for job in ["good", "blocked", "broken"]]
    assert _state(blocked, "quarantined").status_code == 200
    db.run(db.set(f"dlqstate:{DLQ}:{broken}", "unreadable"))
    response = TestClient(app).post(
        URL + "requeue/bulk", json={"stage": "embedding", "entry_ids": [blocked, broken, good, "1-0", good]}
    )
    rows = response.json()["results"]
    assert [row["status"] for row in rows] == ["blocked:quarantined", "error", "success", "not_found", "success"]
    assert [fields["job_id"] for _, fields in db.run(db.xrange(LIVE))] == ["good"]
    assert _submit(broken).status_code == 500
    assert db.run(db.xlen(DLQ)) == 2


def test_quarantine_winning_before_publication_blocks_the_append(redis_client, admin_user, monkeypatch):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "race"}))
    assert _state(entry, "approved_for_requeue").status_code == 200
    original = aioredis.Redis.eval

    async def quarantine_first(client, script, n, *args):
        if DLQ in args[:n] and LIVE in args[:n]:
            await client.hset(f"dlqstate:{DLQ}:{entry}", mapping={"state": "quarantined"})
        return await original(client, script, n, *args)

    monkeypatch.setattr(aioredis.Redis, "eval", quarantine_first)
    assert _submit(entry).status_code == 400
    assert db.run(db.xlen(LIVE)) == 0
    assert db.run(db.xlen(DLQ)) == 1


def test_late_state_write_cannot_resurrect_deleted_sidecar(redis_client, admin_user):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "gone"}))
    assert _submit(entry).status_code == 200
    assert _state(entry, "quarantined").status_code == 404
    assert db.run(db.hgetall(f"dlqstate:{DLQ}:{entry}")) == {}


def test_wrong_live_type_preserves_source_and_approval(redis_client, admin_user):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "pending"}))
    assert _state(entry, "approved_for_requeue").status_code == 200
    db.run(db.set(LIVE, "wrong type"))
    assert _submit(entry).status_code == 500
    assert db.run(db.xlen(DLQ)) == 1
    assert db.run(db.hget(f"dlqstate:{DLQ}:{entry}", "state")) == "approved_for_requeue"
    db.run(db.delete(LIVE))
    assert _submit(entry).status_code == 200
    assert db.run(db.xlen(LIVE)) == 1


@pytest.mark.asyncio
async def test_stub_matches_retained_and_deleted_replay_semantics():
    db = InMemoryAsyncRedis()
    for delete in (False, True):
        root = f"root-{delete}"
        entry = await db.xadd(DLQ, {
            "root_job_uuid": root, "user_id": "43", "failed_stage": "embedding", "error": "failed"
        })
        args = {
            "source": DLQ,
            "live": LIVE,
            "sidecar": f"dlqstate:{DLQ}:{entry}",
            "entry_id": entry,
            "stage": "embedding",
            "remove": delete,
            "overrides": None,
            "bulk": False,
        }
        results = await asyncio.gather(*(dlq_requeue.requeue(db, **args) for _ in range(3)))
        assert len({row.live_entry_id for row in results}) == 1
        assert {row.root_job_uuid for row in results} == {root}
    assert await db.xlen(LIVE) == 2
    assert await db.xlen(DLQ) == 1


def test_replay_keeps_original_expiration_and_rejects_changed_options(redis_client, admin_user):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "done"}))
    first = _result(_submit(entry), False)
    receipt = f"dlqrequeue:{DLQ}:{entry}"
    assert 0 < db.run(db.ttl(receipt)) <= 86400
    db.run(db.expire(receipt, 300))
    assert _result(_submit(entry), False) == first
    assert 0 < db.run(db.ttl(receipt)) <= 300
    assert _submit(entry, overrides={"retry_count": 3}).status_code == 409
    assert _result(_submit(entry, bulk=True, overrides={"retry_count": 3}), True)["status"] == "conflict"
    assert db.run(db.xlen(LIVE)) == 1


@pytest.mark.parametrize("inline", ["ignored", "quarantined", ""])
def test_unapproved_inline_state_is_not_bypassed_by_overrides(redis_client, admin_user, inline):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "paused", "dlq_state": inline}))
    assert _submit(entry, overrides={"dlq_state": "approved_for_requeue"}).status_code == 400
    assert db.run(db.xlen(LIVE)) == 0
    assert db.run(db.xlen(DLQ)) == 1


def test_requesting_cleanup_of_a_retained_retry_never_publishes_twice(redis_client, admin_user):
    db = redis_client
    entry = db.run(db.xadd(DLQ, {"job_id": "retained"}))
    first = _result(_submit(entry, delete=False), False)
    assert _state(entry, "quarantined").status_code == 200
    assert _submit(entry).status_code == 400
    assert db.run(db.xlen(DLQ)) == 1
    assert _state(entry, "approved_for_requeue").status_code == 200
    cleanup = _result(_submit(entry, bulk=True), True)
    assert cleanup["live_entry_id"] == first["live_entry_id"]
    assert db.run(db.xlen(LIVE)) == 1
    assert db.run(db.xlen(DLQ)) == 0
    assert not db.run(db.hgetall(f"dlqstate:{DLQ}:{entry}"))


@pytest.mark.parametrize("bulk", [False, True])
def test_deleted_retry_still_identifies_the_original_failed_job(redis_client, admin_user, bulk):
    """A lost response must not lose the Job binding or publish a second attempt."""
    db = redis_client
    fields = {"user_id": "43", "root_job_uuid": "fixture-root", "failed_stage": "embedding",
              "error": "failed", "embedding_failure_token": uuid4().hex}
    entry = db.run(db.xadd(DLQ, fields))
    first = _result(_submit(entry, bulk=bulk), bulk)
    replay = _result(_submit(entry, bulk=not bulk), not bulk)
    [(live_id, message)] = db.run(db.xrange(LIVE))
    assert first["live_entry_id"] == replay["live_entry_id"] == live_id
    assert first["root_job_uuid"] == replay["root_job_uuid"] == fields["root_job_uuid"]
    assert message["_embedding_admin_retry"]
    assert "embedding_failure_token" not in message


def test_pending_worker_proof_survives_upgrade(redis_client, admin_user):
    """Existing worker admission has no replay digest. Do not issue a second live ID."""
    from tldw_Server_API.app.core.Embeddings import redis_pipeline

    db = redis_client
    fields = {"user_id": "43", "root_job_uuid": "prior-job", "failed_stage": "embedding", "error": "failed"}
    entry = db.run(db.xadd(DLQ, fields))
    wire, proof = redis_pipeline.prepare_admin_requeue(DLQ, entry, fields, fields)
    key = redis_pipeline.admin_receipt_key(LIVE, wire["_embedding_admin_retry"])
    original = f"123-0 {proof}"
    db.run(db.set(key, original))
    assert _submit(entry).status_code == 409
    assert db.run(db.get(key)) == original
    assert db.run(db.xlen(DLQ)) == 1
    assert db.run(db.xlen(LIVE)) == 0
