"""Admission and administrative queue views follow Redis consumer-group delivery."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import backpressure
from tldw_Server_API.app.api.v1.utils import embeddings_requests
from tldw_Server_API.app.core.Embeddings.queue_pressure import orchestrator_depth_and_age
from tldw_Server_API.app.main import app

STREAM = "team:chunks"
GROUP = "team:readers"
NOW = 1_700_000_000
OLD = "1699999000000-0"
RECENT = "1699999995000-0"
LAST = "1699999998000-0"


@pytest.fixture
def configured(monkeypatch):
    """Select a non-default pipeline that shares its stream with an observer."""
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_CHUNKING", STREAM)
    monkeypatch.setenv("EMBEDDINGS_REDIS_GROUP_CHUNKING", GROUP)
    monkeypatch.setenv("EMBEDDINGS_REDIS_DLQ_PREFIX", "team:dead")
    monkeypatch.delenv("EMBEDDINGS_PRIORITY_ENABLED", raising=False)


class History:
    """A Redis 6 or 7 group with one pending job and one unread entry."""

    def __init__(self, lag):
        self.lag = lag
        self.reads = []

    async def xinfo_groups(self, name):
        if name != STREAM:
            return []
        return [
            {"name": "observer", "pending": 0, "lag": 3, "last-delivered-id": "0-0"},
            {"name": GROUP.encode(), "pending": 1, "lag": self.lag, "last-delivered-id": RECENT.encode()},
        ]

    async def xpending(self, name, group):
        assert (name, group) == (STREAM, GROUP)
        return {"pending": 1, "min": RECENT.encode(), "max": RECENT.encode()}

    async def xlen(self, name):
        return 3 if name == STREAM else 0

    async def xrange(self, name, min, max, count):
        if name != STREAM:
            return []
        self.reads.append((min, count))
        return [(key.encode(), {}) for key in (OLD, RECENT, LAST) if key >= min and (max == "+" or key <= max)][:count]

    async def xrevrange(self, name, count):
        return [(LAST.encode(), {})]

    async def scan(self, *args, **kwargs):
        return 0, []

    async def get(self, key):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("lag", [1, None])
async def test_only_the_configured_groups_unacknowledged_suffix_counts(configured, lag):
    redis = History(lag)
    snapshot = await embeddings_requests._build_orchestrator_snapshot(redis, NOW)
    assert snapshot["queues"][STREAM] == 2
    assert snapshot["ages"][STREAM] == 5.0
    assert "embeddings:chunking" not in snapshot["queues"]
    assert all(start > RECENT and 0 < count <= 512 for start, count in redis.reads)
    if lag is None:
        assert redis.reads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failed_read,lag,expected_depth",
    [("xpending", 1, 2), ("xrange", 1, 1), ("xrevrange", None, 1)],
)
async def test_followup_timeout_preserves_known_queue_pressure(configured, monkeypatch, failed_read, lag, expected_depth):
    redis = History(lag)

    async def timeout(*args, **kwargs):
        raise TimeoutError("Redis read timed out")

    async def acknowledged(name, group):
        return {"pending": 0, "min": None, "max": None}

    if failed_read == "xrange":
        # Only the unread entry remains, so XRANGE is needed for its age.
        monkeypatch.setattr(redis, "xpending", acknowledged)
    monkeypatch.setattr(redis, failed_read, timeout)

    snapshot = await embeddings_requests._build_orchestrator_snapshot(redis, NOW)
    assert snapshot["queues"][STREAM] == expected_depth
    if failed_read == "xrevrange":
        assert snapshot["ages"][STREAM] == 5.0
    assert (await orchestrator_depth_and_age(redis, stop_at=expected_depth))[0] == expected_depth


def test_live_redis_keeps_history_but_only_counts_delivery_work(redis_client, configured, admin_user):
    redis = redis_client.client
    run = redis_client.run
    for key in (OLD, RECENT, LAST):
        run(redis.xadd(STREAM, {"item": key}, id=key))
    run(redis.xgroup_create(STREAM, "observer", id="0"))
    run(redis.xadd("team:dead:chunking", {"error": "retained"}))

    def measure():
        view = run(embeddings_requests._build_orchestrator_snapshot(redis, NOW))
        return view["queues"][STREAM], view["ages"][STREAM]

    # A new worker creates its group at 0 and must process the existing backlog.
    assert measure() == (3, 1000.0)
    run(redis.xgroup_create(STREAM, GROUP, id="0"))
    run(redis.xreadgroup(GROUP, "first", {STREAM: ">"}, count=2))
    run(redis.xack(STREAM, GROUP, OLD))
    assert measure() == (2, 5.0)
    run(redis.xack(STREAM, GROUP, RECENT))
    assert measure() == (1, 2.0)
    run(redis.xreadgroup(GROUP, "restarted", {STREAM: ">"}, count=1))
    assert measure() == (1, 2.0)
    run(redis.xack(STREAM, GROUP, LAST))
    assert measure() == (0, 0.0)
    assert run(redis.xlen(STREAM)) == 3
    client = TestClient(app)
    for path in ("orchestrator/summary", "dlq/stats"):
        response = client.get("/api/v1/embeddings/" + path)
        assert response.status_code == 200
        data = response.json()
        assert data["queues"][STREAM] == 0
        assert data["dlq"]["team:dead:chunking"] == 1


@pytest.mark.parametrize(
    "path", ["media/mediawiki/ingest-dump", "media/ingest-web-content", "paper-search/arxiv/ingest"]
)
def test_acknowledgements_reopen_ingestion_and_embedding_admission(path, redis_client, admin_user, monkeypatch):
    monkeypatch.setenv("REDIS_ENABLED", "true")
    monkeypatch.setattr(embeddings_requests, "BP_MAX_DEPTH", 2)
    monkeypatch.setattr(embeddings_requests, "BP_MAX_AGE_S", 60)
    monkeypatch.setattr(backpressure, "_bp_limits", lambda: (2, 60))
    stream = "embeddings:chunking"
    group = "chunking-workers"
    redis = redis_client.client
    run = redis_client.run
    for key in (OLD, RECENT):
        run(redis.xadd(stream, {"item": key}, id=key))
    run(redis.xgroup_create(stream, group, id="0"))
    run(redis.xreadgroup(group, "worker", {stream: ">"}))
    client = TestClient(app)
    request = Request({"type": "http", "headers": []})
    user = SimpleNamespace(id=42)

    def admission():
        return run(embeddings_requests._check_backpressure_and_quotas(request, user))

    assert admission().status_code == 429
    # Missing required payload fields stop processing immediately after admission.
    assert client.post("/api/v1/" + path).status_code == 429
    run(redis.xack(stream, group, OLD, RECENT))
    assert admission() is None
    assert client.post("/api/v1/" + path).status_code == 422
    assert run(redis.xlen(stream)) == 2


def test_legacy_lag_pages_only_the_fixed_unread_suffix(redis_client, configured):
    """A Redis 6 response omits lag. Only count work through the original tail."""
    redis = redis_client.client
    run = redis_client.run
    run(redis.xadd(STREAM, {"data": "acknowledged"}, id=OLD))
    run(redis.xgroup_create(STREAM, GROUP, id=OLD))
    for index in range(260):
        run(redis.xadd(STREAM, {"data": index}, id=f"1699999995000-{index}"))

    pages = []

    class Legacy:
        def __getattr__(self, name):
            return getattr(redis, name)

        async def xinfo_groups(self, stream):
            groups = await redis.xinfo_groups(stream)
            for group in groups:
                group.pop("lag", None)
            return groups

        async def xrange(self, stream, min, max, count):
            if stream == STREAM:
                if not pages:
                    await redis.xadd(STREAM, {"data": "too new"}, id=LAST)
                pages.append((min, max, count))
            return await redis.xrange(stream, min=min, max=max, count=count)

    snapshot = run(embeddings_requests._build_orchestrator_snapshot(Legacy(), NOW))
    assert snapshot["queues"][STREAM] == 260
    assert snapshot["ages"][STREAM] == 5.0
    assert len(pages) == 3
    assert all(end == "1699999995000-259" for _, end, _ in pages)
    assert run(redis.xlen(STREAM)) == 262
    depth, _ = run(orchestrator_depth_and_age(Legacy(), stop_at=20))
    assert depth >= 20
    assert len(pages) == 4


def test_priority_and_secondary_stage_honor_independent_group_progress(redis_client, configured, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "true")
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_STORAGE", "team:saves")
    monkeypatch.setenv("EMBEDDINGS_REDIS_GROUP_STORAGE", "savers")
    redis = redis_client.client
    run = redis_client.run
    high = STREAM + ":high"
    for stream, group in ((high, GROUP), ("team:saves", "savers")):
        run(redis.xadd(stream, {"item": "old"}, id=OLD))
        run(redis.xgroup_create(stream, group, id="0"))
        run(redis.xreadgroup(group, "worker", {stream: ">"}))
    run(redis.xack(high, GROUP, OLD))
    run(redis.xadd(high, {"item": "new"}, id=LAST))
    view = run(embeddings_requests._build_orchestrator_snapshot(redis, NOW))
    assert view["priority"]["chunking"] == {"high": 1, "normal": 0, "low": 0}
    assert view["ages"][high] == 2.0
    assert view["ages"]["team:saves"] == 1000.0
    run(redis.xack("team:saves", "savers", OLD))
    assert run(orchestrator_depth_and_age(redis))[0] == 1
    run(redis.xreadgroup(GROUP, "worker", {high: ">"}))
    run(redis.xack(high, GROUP, LAST))
    assert run(orchestrator_depth_and_age(redis)) == (0, 0.0)


def test_same_stream_keeps_pressure_from_each_configured_group(redis_client, configured, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_STORAGE", STREAM)
    monkeypatch.setenv("EMBEDDINGS_REDIS_GROUP_STORAGE", "savers")
    redis = redis_client.client
    run = redis_client.run
    run(redis.xadd(STREAM, {"item": "shared"}, id=OLD))
    run(redis.xgroup_create(STREAM, GROUP, id="0"))
    run(redis.xgroup_create(STREAM, "savers", id="0"))
    for group in (GROUP, "savers"):
        run(redis.xreadgroup(group, "worker", {STREAM: ">"}))
    run(redis.xack(STREAM, "savers", OLD))
    view = run(embeddings_requests._build_orchestrator_snapshot(redis, NOW))
    assert view["queues"][STREAM] == 1
    assert view["ages"][STREAM] == 1000.0
    run(redis.xack(STREAM, GROUP, OLD))
    assert run(orchestrator_depth_and_age(redis)) == (0, 0.0)
