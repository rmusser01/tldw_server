"""Verify ownership and key expiry on a real Redis server."""

from __future__ import annotations

import asyncio

import pytest

from tldw_Server_API.app.core.Resource_Governance import RedisResourceGovernor, RGRequest

pytestmark = [pytest.mark.integration, pytest.mark.rate_limit, pytest.mark.asyncio]


class Loader:
    def get_policy(self, policy_id):
        return {"scopes": ["user"], "requests": {"rpm": 5}}


def lease(ttl: int) -> RGRequest:
    return RGRequest("user:held", {"jobs": {"units": 1, "max_concurrent": 2, "ttl_sec": ttl}}, {"policy_id": "p"})


@pytest.mark.parametrize("watch", [False, True], ids=["lua", "watch"])
async def test_lease_ttl_covers_latest_member_and_renewal(real_redis, rg_unique_ns, monkeypatch, watch):
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    client = await gov._client_get()
    if watch:

        async def unavailable():
            raise RuntimeError("script unavailable")

        monkeypatch.setattr(gov, "_ensure_multi_reserve_lua", unavailable)
    key = gov._keys.lease("p", "jobs", "user", "held")
    _, longer = await gov.reserve(lease(60))
    _, short = await gov.reserve(lease(3))
    assert longer and short
    assert gov._last_used_multi_lua is (not watch)
    assert 59 <= await client.ttl(key) <= 66
    await gov.renew(short, 120)
    await gov.renew(longer, 1)
    assert 119 <= await client.ttl(key) <= 126
    assert not (await gov.reserve(lease(1)))[0].allowed


async def test_abandoned_redis_lease_key_expires_without_reuse(real_redis, rg_unique_ns):
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    client = await gov._client_get()
    key = gov._keys.lease("p", "jobs", "user", "held")
    assert (await gov.reserve(lease(1)))[0].allowed
    assert 0 < await client.ttl(key) <= 6
    await asyncio.sleep(6.3)
    assert not await client.exists(key)


async def test_cross_worker_completion_expires_local_state_without_losing_replay(real_redis, rg_unique_ns):
    now = 1000.0
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now)
    other = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now)
    request = RGRequest("user:rate", {"requests": {"units": 1}}, {"policy_id": "p"})
    _, rate = await gov.reserve(request)
    _, handle = await gov.reserve(lease(10), op_id="lease")
    assert rate and handle
    await other.commit(rate)
    await other.release(handle)
    now += 61
    assert (await gov.reserve(lease(10), op_id="lease"))[1] == handle
    assert not gov._local_handles and not gov._stub_leases and not gov._requests_accept_window
    await gov.renew(handle, 60)
    assert not await (await gov._client_get()).exists(gov._keys.lease("p", "jobs", "user", "held"))


async def test_renewal_cannot_resurrect_expired_or_remotely_settled_lease(real_redis, rg_unique_ns):
    now = 1000.0
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now)
    other = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now)
    client = await gov._client_get()
    key = gov._keys.lease("p", "jobs", "user", "held")
    _, expired = await gov.reserve(lease(2))
    _, settled = await gov.reserve(lease(30))
    await other.release(settled)
    now += 3
    await gov.renew(expired, 60)
    await gov.renew(settled, 60)
    assert await client.zcount(key, f"({now}", "+inf") == 0


async def test_refundable_window_survives_handle_write_failure_until_expiry(real_redis, rg_unique_ns, monkeypatch):
    now = 1000.0
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now)
    client = await gov._client_get()
    request = RGRequest("user:rate", {"requests": {"units": 1}}, {"policy_id": "p"})
    key = gov._keys.win("p", "requests", "user", "rate")

    def unavailable(*args, **kwargs):
        raise RuntimeError("handle write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(client, "pipeline", unavailable)
        _, abandoned = await gov.reserve(request)
        _, refunded = await gov.reserve(request)
    assert await client.zcard(key) == 2
    await gov.commit(refunded, actuals={"requests": 0})
    assert await client.zcard(key) == 1
    now += 61
    await gov.check(request)
    assert abandoned not in gov._local_handles


@pytest.mark.parametrize("settlement", ["commit", "refund"])
async def test_transient_handle_read_failure_preserves_partial_refund(
    real_redis, rg_unique_ns, monkeypatch, settlement
):
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    client = await gov._client_get()
    request = RGRequest("user:rate", {"requests": {"units": 3}}, {"policy_id": "p"})
    key = gov._keys.win("p", "requests", "user", "rate")
    _, handle = await gov.reserve(request)
    assert await client.zcard(key) == 3

    async def unavailable(*args, **kwargs):
        raise RuntimeError("metadata temporarily unavailable")

    monkeypatch.setattr(client, "hgetall", unavailable)
    if settlement == "commit":
        await gov.commit(handle, actuals={"requests": 1})
    else:
        await gov.refund(handle, deltas={"requests": 2})
    assert await client.zcard(key) == 1


async def test_stale_worker_does_not_refund_cross_worker_commit(real_redis, rg_unique_ns):
    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    other = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns)
    request = RGRequest("user:charged", {"requests": {"units": 1}}, {"policy_id": "p"})
    _, handle = await gov.reserve(request)
    await other.commit(handle)
    await gov.refund(handle, deltas={"requests": 1})
    await gov.commit(handle, actuals={"requests": 0})
    key = gov._keys.win("p", "requests", "user", "charged")
    assert await (await gov._client_get()).zcard(key) == 1


async def test_burst_refills_in_memory_but_redis_keeps_the_whole_window(real_redis, rg_unique_ns):
    from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor

    class SixPerMinute:
        def get_policy(self, policy_id):
            return {"scopes": ["user"], "requests": {"rpm": 6}}

    now = 1000.0
    memory = MemoryResourceGovernor(policy_loader=SixPerMinute(), time_source=lambda: now)
    redis = RedisResourceGovernor(policy_loader=SixPerMinute(), ns=rg_unique_ns, time_source=lambda: now)
    request = RGRequest("user:burst", {"requests": {"units": 1}}, {"policy_id": "p"})
    for gov in (memory, redis):
        for _ in range(6):
            assert (await gov.reserve(request))[0].allowed
        assert not (await gov.reserve(request))[0].allowed
    now += 10
    assert (await memory.reserve(request))[0].allowed
    assert not (await redis.reserve(request))[0].allowed
    now += 50
    assert (await redis.reserve(request))[0].allowed
