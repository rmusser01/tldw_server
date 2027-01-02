"""Lease and settlement races between independent Redis governor clients."""

import asyncio
from contextlib import AsyncExitStack

import pytest

from tldw_Server_API.app.core.Resource_Governance import RedisResourceGovernor, RGRequest

pytestmark = [pytest.mark.integration, pytest.mark.asyncio, pytest.mark.rate_limit]


@pytest.fixture
async def workers(real_redis, rg_unique_ns, monkeypatch):
    """Serve both workers the same policy and clock with separate Redis connections."""
    from redis.asyncio import Redis

    monkeypatch.delenv("RG_TEST_PURGE_LEASES_BEFORE_RESERVE", raising=False)

    class Loader:
        def get_policy(self, policy_id: str) -> dict:
            return {
                "tokens": {"per_min": 10000 if policy_id == "packed" else 10},
                "jobs": {"max_concurrent": 1, "ttl_sec": 5},
                "streams": {"max_concurrent": 1, "ttl_sec": 10},
                "scopes": ["global", "user"],
                "fail_mode": "fail_open",
            }

    now = [1000.0]
    async with AsyncExitStack() as stack:
        governors = [
            RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: now[0]) for _ in range(2)
        ]
        for gov in governors:
            gov._client = await stack.enter_async_context(Redis.from_url(real_redis, decode_responses=True))
        yield *governors, now


async def test_distinct_refunds_replay_and_final_actuals(workers) -> None:
    first, second, _ = workers

    async def reserve(units: int) -> str:
        decision, handle = await first.reserve(RGRequest("user:x", {"tokens": {"units": units}}, {"policy_id": "p"}))
        assert decision.allowed and handle
        return handle

    async def counts() -> list[int]:
        return [
            await first._client.zcard(first._keys.win("p", "tokens", scope, entity))
            for scope, entity in (("global", "*"), ("user", "x"))
        ]

    handle, other = await reserve(4), await reserve(6)
    await asyncio.gather(*(gov.refund(handle, {"tokens": 1}, op_id="one") for gov in (first, second)))
    assert await counts() == [9, 9]
    await second.refund(handle, {"tokens": 1}, op_id="two")
    await first.refund(handle, {"tokens": 1}, op_id="one")
    assert await counts() == [8, 8]
    await second.commit(handle, {"tokens": 1})
    await first.refund(handle)
    await first.commit(handle, {"tokens": 0})
    assert await counts() == [7, 7]
    await second.refund(other)
    assert await counts() == [1, 1]


async def test_concurrent_distinct_refunds_and_rounding(workers) -> None:
    gov, peer, _ = workers
    request = RGRequest("user:x", {"tokens": {"units": 40}}, {"policy_id": "packed"})
    _, handle = await gov.reserve(request)
    key = gov._keys.win("packed", "tokens", "user", "x")
    await asyncio.gather(
        gov.refund(handle, {"tokens": 13}, op_id="a"),
        peer.refund(handle, {"tokens": 17}, op_id="b"),
    )
    assert await gov._client.zcard(key) == 1
    await gov.commit(handle, {"tokens": 10})
    assert await gov._client.zcard(key) == 1


async def test_late_heartbeat_cannot_reclaim_replaced_slot(workers) -> None:
    owner, peer, now = workers
    req = RGRequest("user:x", {"jobs": {"units": 1}}, {"policy_id": "p"})
    _, old = await owner.reserve(req)
    now[0] += 5
    decision, new = await peer.reserve(req)
    assert decision.allowed and new
    renewed = await owner.renew(old, 30)
    key = owner._keys.lease("p", "jobs", "user", "x")
    assert await peer._client.zcard(key) == 1
    assert renewed is False
    assert await owner.renew(new, 20) is True
    now[0] += 6
    assert not (await peer.reserve(req))[0].allowed
    await peer.release(new)
    assert (await owner.reserve(req))[0].allowed


@pytest.mark.parametrize("remove_member", [True, False])
async def test_renewal_guards_every_lease_before_extending_any(workers, remove_member: bool) -> None:
    owner, peer, now = workers
    req = RGRequest("user:x", {"streams": {"units": 1}, "jobs": {"units": 1}}, {"policy_id": "p"})
    _, handle = await owner.reserve(req)
    if remove_member:
        await owner._client.delete(owner._keys.lease("p", "jobs", "user", "x"))
    else:
        now[0] += 5
    renewed = await peer.renew(handle, 30)
    streams = owner._keys.lease("p", "streams", "user", "x")
    assert (await owner._client.zrange(streams, 0, -1, withscores=True))[0][1] == 1010
    assert renewed is False


async def test_observed_release_clears_the_owners_local_copy(workers) -> None:
    owner, peer, _ = workers
    req = RGRequest("user:x", {"jobs": {"units": 1}}, {"policy_id": "p"})
    _, handle = await owner.reserve(req)
    await peer.release(handle)
    assert await owner.renew(handle, 10) is False
    assert (await owner.reserve(req))[0].allowed


@pytest.mark.parametrize("occupied", [False, True])
async def test_lease_acquired_offline_rejoins_only_a_free_slot(workers, monkeypatch, occupied: bool) -> None:
    """ADR-078 restoration counts the local lease once and preserves release rights."""
    from redis.exceptions import ConnectionError as RedisConnectionError

    owner, peer, now = workers
    req = RGRequest("user:x", {"jobs": {"units": 1}}, {"policy_id": "p"})

    async def disconnected(*args, **kwargs):
        raise RedisConnectionError("worker temporarily offline")

    with monkeypatch.context() as patch:
        patch.setattr(owner._client, "execute_command", disconnected)
        decision, handle = await owner.reserve(req)
    assert decision.allowed and handle
    if occupied:
        assert (await peer.reserve(req))[0].allowed
    now[0] += 1
    assert await owner.renew(handle, 10) is (not occupied)
    assert await owner._client.zcard(owner._keys.lease("p", "jobs", "user", "x")) == 1
    await owner.release(handle)
    assert (await peer.reserve(req))[0].allowed is (not occupied)
