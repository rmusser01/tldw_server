"""Check governor expiry by inspecting work and accounting with a controlled clock."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RGRequest

pytestmark = [pytest.mark.unit, pytest.mark.rate_limit, pytest.mark.asyncio]


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


class CountingDict(dict):
    """Count records visited by purge, including periodic scans on slower bursts."""

    visits = 0

    def items(self):
        for item in super().items():
            self.visits += 1
            yield item

    def get(self, *args):
        self.visits += 1
        return super().get(*args)


@pytest.mark.parametrize("size", [100, 1000])
@pytest.mark.parametrize("finish", [True, False], ids=["committed", "outstanding"])
@pytest.mark.parametrize("step", [0, 5], ids=["burst", "purge_intervals"])
async def test_burst_only_inspects_due_state(size, finish, step, record_property):
    clock = Clock()
    gov = MemoryResourceGovernor(
        policies={"p": {"requests": {"rpm": 5}, "scopes": ["user"]}}, time_source=clock, default_handle_ttl=6000
    )
    gov._handles = handles = CountingDict()
    gov._ops = operations = CountingDict()
    for n in range(size):
        request = RGRequest(f"user:{n}", {"requests": {"units": 1}}, {"policy_id": "p"})
        decision, handle = await gov.reserve(request, op_id=str(n))
        assert decision.allowed and handle
        if finish:
            await gov.commit(handle, op_id=str(n))
        clock.now += step
    visits = handles.visits + operations.visits
    record_property("expiry_visits", visits)
    assert visits <= 6 * size
    assert len(operations) == size * (2 if finish else 1)
    clock.now += 6001
    await gov.commit("unknown")
    assert not handles and not operations and not gov._buckets


def lease(user: str, ttl: int) -> RGRequest:
    return RGRequest(f"user:{user}", {"jobs": {"units": 1, "ttl_sec": ttl, "max_concurrent": 1}}, {"policy_id": "p"})


async def test_abandoned_lease_reclaims_idle_map_without_forgetting_renewal_or_denial():
    clock = Clock()
    gov = MemoryResourceGovernor(policies={"p": {"scopes": ["global"]}}, time_source=clock)
    _, held = await gov.reserve(lease("held", 10), op_id="first")
    _, lost = await gov.reserve(lease("lost", 10), op_id="second")
    denied = await gov.reserve(lease("held", 10), op_id="denied")
    assert not denied[0].allowed
    clock.now += 5
    await gov.renew(held, ttl_s=90)
    clock.now += 60
    await gov.check(lease("other", 1))
    assert {key[-1] for key in gov._leases} == {"held"}
    await gov.renew(lost, ttl_s=120)
    assert (await gov.check(lease("lost", 10))).allowed
    assert not (await gov.check(lease("held", 10))).allowed
    await gov.release(held)
    assert await gov.reserve(lease("held", 10), op_id="denied") == denied
    assert (await gov.reserve(lease("held", 10), op_id="new"))[0].allowed
    clock.now += 121
    await gov.check(lease("other", 1))
    assert not gov._leases and not gov._handles and not gov._ops


async def test_global_only_slow_refill_keeps_debt_across_idle_sweep():
    clock = Clock()
    policy = {"scopes": ["global"], "requests": {"rpm": 0.01, "burst": 100}}
    gov = MemoryResourceGovernor(policies={"p": policy}, time_source=clock)
    for n in range(100):
        req = RGRequest(f"user:{n}", {"requests": {"units": 1}}, {"policy_id": "p"})
        decision, _ = await gov.reserve(req, op_id=str(n))
        assert decision.allowed == (n == 0)
    # ADR-056 always charges the admitted caller as well as the opt-in global bucket.
    assert set(gov._buckets) == {("p", "requests", "global", "*"), ("p", "requests", "user", "0")}
    clock.now += 601
    assert not (await gov.check(req)).allowed
    clock.now += 5400
    await gov.check(lease("other", 1))
    assert not gov._buckets
    assert (await gov.check(req)).allowed


async def test_long_lease_can_be_released_after_default_handle_lifetime():
    clock = Clock()
    gov = MemoryResourceGovernor(policies={"p": {"scopes": ["user"]}}, time_source=clock, default_handle_ttl=5)
    request = lease("long", 3600)
    _, handle = await gov.reserve(request)
    clock.now += 121
    assert not (await gov.check(request)).allowed
    await gov.release(handle)
    assert (await gov.check(request)).allowed
    assert not gov._leases


async def test_repeated_renewals_compact_superseded_deadlines_and_preserve_latest_owner():
    clock = Clock()
    gov = MemoryResourceGovernor(policies={"p": {"scopes": ["user"]}}, time_source=clock)
    request = lease("active", 10)
    _, handle = await gov.reserve(request)
    for n in range(1000):
        await gov.renew(handle, 1000 + n)
    assert len(gov._lease_deadlines._heap) < 50
    clock.now += 1998
    assert not (await gov.check(request)).allowed
    clock.now += 1
    assert (await gov.check(request)).allowed
    assert not gov._leases


async def test_peek_does_not_allocate_unspent_entity_buckets():
    gov = MemoryResourceGovernor(policies={"p": {"requests": {"rpm": 5}}})
    assert (await gov.peek_with_policy("user:read", ["requests"], "p"))["requests"]["remaining"] == 5
    assert not gov._buckets
