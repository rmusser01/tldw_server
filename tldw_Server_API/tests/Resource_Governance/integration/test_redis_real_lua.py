import asyncio
from contextlib import AsyncExitStack

import pytest

from tldw_Server_API.app.core.Resource_Governance import RedisResourceGovernor, RGRequest

pytestmark = pytest.mark.rate_limit


@pytest.mark.asyncio
async def test_real_redis_multi_key_lua_path(real_redis, rg_unique_ns):
    """Validate multi-key Lua path on real Redis (skipped when fixture not available)."""

    class _Loader:
        def get_policy(self, pid):
                     # Modest limits to trigger multi-key reservation across requests+tokens
            return {"requests": {"rpm": 3}, "tokens": {"per_min": 3}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    # Reserve both categories at once; with real Redis we expect the multi-key Lua path to be used
    e = "user:realredis"
    req = RGRequest(entity=e, categories={"requests": {"units": 1}, "tokens": {"units": 1}}, tags={"policy_id": "preal"})
    d1, h1 = await rg.reserve(req)
    assert d1.allowed and h1

    caps = await rg.capabilities()
    assert caps.get("real_redis") is True
    # multi-key Lua should be considered loaded and used after reserve
    assert caps.get("multi_lua_loaded") is True
    # Depending on client behavior, last_used flag should indicate Lua path used
    assert caps.get("last_used_multi_lua") in (True, None)  # Some clients may not expose evalsha path nuances


@pytest.mark.asyncio
async def test_real_redis_multi_category_denial(real_redis, rg_unique_ns):
    """Ensure multi-category reserve denies cleanly when limits exhausted (atomic path)."""

    class _Loader:
        def get_policy(self, pid):
                     # Very small limits to force denial on second combined reserve
            return {"requests": {"rpm": 1}, "tokens": {"per_min": 1}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    e = "user:deny"
    # First should pass
    d1, h1 = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}, "tokens": {"units": 1}}, tags={"policy_id": "pdeny"}))
    assert d1.allowed and h1

    # Second should deny atomically without creating a handle
    d2, h2 = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}, "tokens": {"units": 1}}, tags={"policy_id": "pdeny"}))
    assert (not d2.allowed) and (h2 is None)

    # Rollback diagnostics: No increments should persist in the windows beyond first success
    client = await rg._client_get()
    # Check keys for both categories and scopes
    for cat in ("requests", "tokens"):
        for sc, ev in (("global", "*"), ("user", "deny")):
            key = f"{rg_unique_ns}:win:pdeny:{cat}:{sc}:{ev}"
            cnt = await client.zcard(key)
            # Count should be 1 for the first success only; denial must not increment
            assert cnt == 1


@pytest.mark.asyncio
async def test_real_redis_streams_renew_release(real_redis, rg_unique_ns):
    """Validate concurrency lease renew and release on real Redis (skipped when unavailable)."""

    class _Loader:
        def get_policy(self, pid):
            return {"streams": {"max_concurrent": 1, "ttl_sec": 2}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    e = "user:realredis"
    req = RGRequest(entity=e, categories={"streams": {"units": 1}}, tags={"policy_id": "pcon"})
    d1, h1 = await rg.reserve(req)
    assert d1.allowed and h1

    # Second reserve should deny while lease is active
    d2, h2 = await rg.reserve(req)
    assert not d2.allowed and not h2

    # Renew the lease and ensure still denied
    await rg.renew(h1, ttl_s=2)
    d3, h3 = await rg.reserve(req)
    assert not d3.allowed and not h3

    # Release and then acquire again
    await rg.release(h1)
    d4, h4 = await rg.reserve(req)
    assert d4.allowed and h4


@pytest.mark.asyncio
async def test_real_redis_streams_renew_under_contention(real_redis, rg_unique_ns):
    class _Loader:
        def get_policy(self, pid):
            return {"streams": {"max_concurrent": 1, "ttl_sec": 3}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    e = "user:c"
    req = RGRequest(entity=e, categories={"streams": {"units": 1}}, tags={"policy_id": "pc"})
    d1, h1 = await rg.reserve(req)
    assert d1.allowed and h1

    # In parallel: attempt reserve and renew; reserve should remain denied
    async def do_reserve():
        return await rg.reserve(req)

    async def do_renew():
        await rg.renew(h1, ttl_s=3)
        return True

    (d2, h2), _ = await asyncio.gather(do_reserve(), do_renew())
    assert not d2.allowed and h2 is None


@pytest.mark.asyncio
async def test_real_redis_denial_rollback_and_refunds(real_redis, rg_unique_ns):
    """On denial, no members are added; on commit with refunds, counters drop per scope."""

    class _Loader:
        def get_policy(self, pid):
                     # Limits designed to allow initial reserve then deny on second; also test refunds
            return {
                "requests": {"rpm": 2},
                "tokens": {"per_min": 3},
                "scopes": ["global", "user"],
            }

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    policy_id = "pmix"
    e = "user:mix"

    # First reserve: consume some capacity
    d1, h1 = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 2}, "tokens": {"units": 3}}, tags={"policy_id": policy_id}))
    assert d1.allowed and h1

    # Second reserve exceeds both, should deny atomically and not leave partial state
    d2, h2 = await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}, "tokens": {"units": 1}}, tags={"policy_id": policy_id}))
    assert (not d2.allowed) and (h2 is None)

    # Now refund part of the first handle: reduce tokens from 3 → 1, requests from 2 → 1
    await rg.commit(h1, actuals={"tokens": 1, "requests": 1})

    # Validate via peek that remaining aligns with policy limits (per scope)
    peek = await rg.peek_with_policy(e, ["requests", "tokens"], policy_id)
    # After commit actuals 1 per scope per category, remaining should be limit-1
    assert peek["requests"]["remaining"] == 1
    assert peek["tokens"]["remaining"] == 2


@pytest.mark.asyncio
async def test_real_redis_concurrent_reserve_race_is_atomic(real_redis, rg_unique_ns):
    """Two concurrent reserves for a 1/1 (req/tok) policy: exactly one succeeds."""

    class _Loader:
        def get_policy(self, pid):
            return {"requests": {"rpm": 1}, "tokens": {"per_min": 1}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    policy_id = "prace"
    e = "user:race"

    async def do_reserve():
        return await rg.reserve(RGRequest(entity=e, categories={"requests": {"units": 1}, "tokens": {"units": 1}}, tags={"policy_id": policy_id}))

    (d1, h1), (d2, h2) = await asyncio.gather(do_reserve(), do_reserve())

    # Exactly one should succeed
    success_count = int(bool(h1)) + int(bool(h2))
    assert success_count == 1
    assert (d1.allowed and h1 and (not d2.allowed)) or (d2.allowed and h2 and (not d1.allowed))

    # Cleanup: release the successful handle (if any)
    if h1:
        await rg.release(h1)
    if h2:
        await rg.release(h2)


@pytest.mark.asyncio
async def test_real_redis_tokens_retry_after_monotonic(real_redis, rg_unique_ns):
    class _Loader:
        def get_policy(self, pid):
            return {"tokens": {"per_min": 1}, "scopes": ["global", "user"]}

    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    e = "user:ra"
    req = RGRequest(entity=e, categories={"tokens": {"units": 1}}, tags={"policy_id": "p"})
    d1, _ = await rg.reserve(req)
    assert d1.allowed
    d2, _ = await rg.reserve(req)
    assert not d2.allowed and d2.retry_after is not None
    ra1 = int(d2.retry_after)
    assert 1 <= ra1 <= 60


@pytest.mark.asyncio
async def test_real_redis_requests_retry_after_monotonic(real_redis, rg_unique_ns):
    """Requests-only path should also yield decreasing retry_after over time on real Redis."""

    class _Loader:
        def get_policy(self, pid):
            return {"requests": {"rpm": 1}, "scopes": ["global", "user"]}

    # Use real Redis and a fresh namespace
    rg = RedisResourceGovernor(policy_loader=_Loader(), ns=rg_unique_ns)
    if not await rg._is_real_redis():
        pytest.skip("Redis client is not real; using in-memory stub")

    e = "user:reqra"
    req = RGRequest(entity=e, categories={"requests": {"units": 1}}, tags={"policy_id": "p"})
    d1, _ = await rg.reserve(req)
    assert d1.allowed
    d2, _ = await rg.reserve(req)
    assert not d2.allowed and d2.retry_after is not None
    ra1 = int(d2.retry_after)
    assert 1 <= ra1 <= 60
    # Sleep on real event loop to advance wall time for real Redis
    await asyncio.sleep(1)
    d3, _ = await rg.reserve(req)
    ra2 = int(d3.retry_after or 0)
    assert 0 <= ra2 <= ra1


@pytest.mark.parametrize("lost_script", [False, True], ids=["lua", "watch"])
@pytest.mark.parametrize("bottleneck", ["requests", "tokens", "streams", "jobs"])
async def test_mixed_reservations_compete_across_independent_clients(real_redis, rg_unique_ns, monkeypatch, bottleneck, lost_script):
    from redis.asyncio import Redis

    limits = {"requests": "rpm", "tokens": "per_min", "streams": "max_concurrent", "jobs": "max_concurrent"}
    policy = {name: {field: 1 if name == bottleneck else 2} for name, field in limits.items()}
    policy["scopes"] = ["global", "user"]

    class Loader:
        def get_policy(self, _policy_id):
            return policy

    gate = asyncio.Barrier(2)

    def staged_check(check):
        async def check_then_contend(req):
            result = await check(req)
            await asyncio.wait_for(gate.wait(), timeout=5)
            return result
        return check_then_contend

    async with AsyncExitStack() as stack:
        workers = [RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns) for _ in range(2)]
        for worker in workers:
            worker._client = await stack.enter_async_context(Redis.from_url(real_redis, decode_responses=True))
            if lost_script:
                worker._multi_lua_sha = "f" * 40
            monkeypatch.setattr(worker, "check", staged_check(worker.check))
        categories = {name: {"units": 1} for name in limits}
        reqs = [RGRequest(entity=f"user:{i}", categories=categories, tags={"policy_id": "p"}) for i in range(2)]
        results = await asyncio.gather(*(w.reserve(req, op_id=f"op-{i}") for i, (w, req) in enumerate(zip(workers, reqs))))
        assert sorted((decision.allowed, bool(handle)) for decision, handle in results) == [(False, False), (True, True)]
        client = workers[0]._client
        for i, (decision, _) in enumerate(results):
            if not decision.allowed:
                assert decision.details["categories"][bottleneck]["allowed"] is False
                assert decision.retry_after > 0
            for name in limits:
                make_key = workers[i]._keys.win if name in ("requests", "tokens") else workers[i]._keys.lease
                assert await client.zcard(make_key("p", name, "global", "*")) == 1
                assert await client.zcard(make_key("p", name, "user", str(i))) == int(decision.allowed)
        for i, worker in enumerate(workers):
            assert await worker.reserve(reqs[1 - i], op_id=f"op-{1 - i}") == results[1 - i]

@pytest.mark.parametrize("lost_script", [False, True], ids=["lua", "watch"])
async def test_quantized_tokens_charge_the_same_real_members(real_redis, rg_unique_ns, lost_script):
    class Loader:
        def get_policy(self, _policy_id):
            return {"tokens": {"per_min": 1_000_000}, "scopes": ["user"]}

    worker = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    if lost_script:
        worker._multi_lua_sha = "f" * 40
    req = RGRequest(entity="user:quantum", categories={"tokens": {"units": 50_000}}, tags={"policy_id": "p"})
    decision, handle = await worker.reserve(req)
    assert decision.allowed and handle
    client = await worker._client_get()
    assert await client.zcard(worker._keys.win("p", "tokens", "user", "quantum")) == 50
    assert worker._last_used_multi_lua is (not lost_script)


@pytest.mark.parametrize("outcome", ["daily_denial", "cancel"])
async def test_ungranted_daily_admission_restores_live_and_owned_charges(real_redis, rg_unique_ns, monkeypatch, outcome):
    from tldw_Server_API.app.core.Resource_Governance import governor, governor_redis

    class Loader:
        def get_policy(self, _policy_id):
            return {"requests": {"rpm": 2, "daily_cap": 10}, "jobs": {"max_concurrent": 1, "daily_cap": 1}}

    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    writes = {}
    pending = asyncio.Event()

    async def precheck(**kwargs):
        return True, 0, {}

    async def spend(*, category, units, op_id, **kwargs):
        if category == "requests":
            writes[(op_id, "2026-12-10")] = units
            return True, 0, {"daily_inserted": True, "daily_day_utc": "2026-12-10", "daily_entry_id": 1}
        if outcome == "cancel":
            pending.set()
            await asyncio.Future()
        return False, 60, {}

    async def settle(*, units, op_id, day_utc, **kwargs):
        assert writes.pop((op_id, day_utc)) == units
        return True

    monkeypatch.setattr(governor_redis, "check_daily_cap", precheck)
    monkeypatch.setattr(governor, "consume_daily_cap", spend)
    monkeypatch.setattr(governor, "discard_unpublished_daily_cap", settle)
    req = RGRequest(entity="user:daily", categories={"requests": {"units": 1}, "jobs": {"units": 1}}, tags={"policy_id": "p"})
    task = asyncio.create_task(gov.reserve(req, op_id="operation"))
    if outcome == "cancel":
        await asyncio.wait_for(pending.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        decision, handle = await task
        assert not decision.allowed and handle is None
    client = await gov._client_get()
    assert await client.zcard(gov._keys.win("p", "requests", "user", "daily")) == 0
    assert await client.zcard(gov._keys.lease("p", "jobs", "user", "daily")) == 0
    assert writes == {}


@pytest.mark.parametrize("limit", [1, 2])
async def test_overlapping_operation_retries_publish_one_handle(real_redis, rg_unique_ns, monkeypatch, limit):
    from redis.asyncio import Redis

    from tldw_Server_API.app.core.Resource_Governance import governor, governor_redis

    class Loader:
        def get_policy(self, _pid):
            return {"jobs": {"max_concurrent": limit}, "minutes": {"daily_cap": 5}}

    start = asyncio.Event()
    finish = asyncio.Event()
    duplicate_started = asyncio.Event()

    async def precheck(**kwargs):
        return True, 0, {}

    async def spend(**kwargs):
        start.set()
        await finish.wait()
        return True, 0, {}

    monkeypatch.setattr(governor_redis, "check_daily_cap", precheck)
    monkeypatch.setattr(governor_redis, "_RESERVE_CLAIM_TTL", 1)
    monkeypatch.setattr(governor, "consume_daily_cap", spend)
    req = RGRequest(entity="user:retry", categories={"jobs": {"units": 1}, "minutes": {"units": 1}}, tags={"policy_id": "p"})
    async with AsyncExitStack() as stack:
        a, b = [RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns) for _ in range(2)]
        for worker in (a, b):
            worker._client = await stack.enter_async_context(Redis.from_url(real_redis, decode_responses=True))

        async def duplicate():
            duplicate_started.set()
            return await b.reserve(req, op_id="logical")

        first = asyncio.create_task(a.reserve(req, op_id="logical"))
        await asyncio.wait_for(start.wait(), timeout=5)
        second = asyncio.create_task(duplicate())
        await asyncio.wait_for(duplicate_started.wait(), timeout=5)
        await asyncio.sleep(1.1)  # The owner must renew its claim while the ledger is still busy.
        finish.set()
        result, repeated = await asyncio.gather(first, second)
        assert result[0].allowed and result[1]
        assert repeated == result
        assert await b.reserve(req, op_id="logical") == result
        assert await b._client.zcard(b._keys.lease("p", "jobs", "user", "retry")) == 1


@pytest.mark.parametrize("op_id", [None, "publish"])
async def test_cancelled_handle_publication_returns_all_live_capacity(real_redis, rg_unique_ns, monkeypatch, ledger, op_id):
    class Loader:
        def get_policy(self, _pid):
            return {"requests": {"rpm": 1, "daily_cap": 5}, "jobs": {"max_concurrent": 1}, "scopes": ["global", "user"]}

    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    client = await gov._client_get()
    written = asyncio.Event()

    store = gov._store_handle

    async def pause_handle(*args, **kwargs):
        await store(*args, **kwargs)
        written.set()
        await asyncio.Future()

    req = RGRequest(entity="user:publish", categories={"requests": {"units": 1}, "jobs": {"units": 1}}, tags={"policy_id": "p"})
    with monkeypatch.context() as patch:
        patch.setattr(gov, "_store_handle", pause_handle)
        task = asyncio.create_task(gov.reserve(req, op_id=op_id))
        await asyncio.wait_for(written.wait(), timeout=5)
        assert await ledger.total_for_day("user", "publish", "requests") == 1
        (key,) = await gov._scan_keys(f"{rg_unique_ns}:handle:*")
        assert await client.ttl(key) > 0
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not await client.exists(key)
    for sc, ev in (("global", "*"), ("user", "publish")):
        assert await client.zcard(gov._keys.win("p", "requests", sc, ev)) == 0
        assert await client.zcard(gov._keys.lease("p", "jobs", sc, ev)) == 0
    assert await ledger.total_for_day("user", "publish", "requests") == 0
    retry, handle = await gov.reserve(req, op_id=op_id)
    assert retry.allowed and handle
    assert await ledger.total_for_day("user", "publish", "requests") == 1


async def test_slow_ledger_starts_redis_lease_at_live_admission(real_redis, rg_unique_ns, ledger, monkeypatch):
    from tldw_Server_API.app.core.Resource_Governance import governor

    class Loader:
        def get_policy(self, _pid):
            return {"jobs": {"max_concurrent": 1, "ttl_sec": 2}, "minutes": {"daily_cap": 5}}

    clock = [1000.0]
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: clock[0])
    spend = governor.consume_daily_cap

    async def slow(**kwargs):
        result = await spend(**kwargs)
        clock[0] += 3
        return result

    monkeypatch.setattr(governor, "consume_daily_cap", slow)
    req = RGRequest(entity="user:slow", categories={"minutes": {"units": 1}, "jobs": {"units": 1}}, tags={"policy_id": "p"})
    decision, handle = await gov.reserve(req, op_id="slow")
    assert decision.allowed and handle
    job = RGRequest(entity="user:slow", categories={"jobs": {"units": 1}}, tags={"policy_id": "p"})
    assert not (await gov.check(job)).allowed
    clock[0] += 2
    assert (await gov.check(job)).allowed


async def test_durable_daily_charge_survives_missing_redis_receipt_and_memory_fallback(real_redis, rg_unique_ns, ledger):
    from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor

    policy = {"requests": {"rpm": 10, "daily_cap": 5}}

    class Loader:
        def get_policy(self, _pid):
            return policy

    req = RGRequest(entity="user:durable", categories={"requests": {"units": 1}}, tags={"policy_id": "p"})
    first = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    owner = await first.reserve(req, op_id="stable")
    assert owner[0].allowed and owner[1]
    await first.commit(owner[1])
    client = await first._client_get()
    from tldw_Server_API.app.core.Resource_Governance.operation_replay import reservation_identity

    key, _ = reservation_identity(req, "stable")
    assert await client.delete(first._keys.op(key)) == 1

    # Losing the Redis receipt loses its handle. Both a newly connected worker
    # and its memory fallback can still recognize the charged durable identity.
    second = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    fallback = MemoryResourceGovernor(policies={"p": policy})
    for worker in (second, fallback):
        decision, handle = await worker.reserve(req, op_id="stable")
        assert decision.allowed and handle
        assert await ledger.total_for_day("user", "durable", "requests") == 1


@pytest.mark.asyncio
async def test_real_redis_retries_across_workers_share_one_charge(real_redis, rg_unique_ns):
    class Policy:
        def get_policy(self, policy_id):
            return {"requests": {"rpm": 3}, "scopes": ["user"]}

    clients = [RedisResourceGovernor(policy_loader=Policy(), ns=rg_unique_ns) for _ in range(4)]
    request = RGRequest(entity="user:1", categories={"requests": {"units": 1}}, tags={"policy_id": "op"})
    results = await asyncio.gather(*(gov.reserve(request, op_id="retry") for gov in clients))
    assert results[0][0].allowed and results[0][1]
    assert all(result == results[0] for result in results)
    redis = await clients[0]._client_get()
    assert await redis.zcard(f"{rg_unique_ns}:win:op:requests:user:1") == 1
    other = RGRequest(entity="user:2", categories=request.categories, tags=request.tags)
    _, handle = await clients[1].reserve(other, op_id="retry")
    assert handle and handle != results[0][1]
    changed = RGRequest(entity="user:1", categories={"requests": {"units": 2}}, tags=request.tags)
    with pytest.raises(ValueError, match="different"):
        await clients[2].reserve(changed, op_id="retry")
