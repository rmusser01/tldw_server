"""Per-handle accounting and expiration using deterministic time."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RedisResourceGovernor, RGRequest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio, pytest.mark.rate_limit]


async def test_partial_refunds_never_return_another_handles_capacity() -> None:
    """Replay, over-refund and finalization must each respect outstanding units."""
    gov = MemoryResourceGovernor(
        policies={"p": {"tokens": {"per_min": 10}, "requests": {"rpm": 10}, "scopes": ["global", "user"]}},
        time_source=lambda: 1000.0,
    )

    async def reserve(units: int) -> str:
        decision, handle = await gov.reserve(
            RGRequest("user:1", {"tokens": {"units": units}, "requests": {"units": units}}, {"policy_id": "p"})
        )
        assert decision.allowed and handle
        return handle

    async def remaining() -> tuple[int, int]:
        result = await gov.peek_with_policy("user:1", ["tokens", "requests"], "p")
        return result["tokens"]["remaining"], result["requests"]["remaining"]

    first = await reserve(4)
    second = await reserve(6)
    await gov.refund(first, {"tokens": 3}, op_id="one")
    await gov.refund(first, {"tokens": 3}, op_id="one")
    assert await remaining() == (3, 0)
    await gov.refund(first, {"tokens": 3, "requests": 1}, op_id="two")
    assert await remaining() == (4, 1)
    await gov.commit(first, {"tokens": 0, "requests": 2})
    assert await remaining() == (4, 2)
    await gov.refund(second)
    await gov.release(second)
    assert await remaining() == (10, 8)


@pytest.mark.parametrize("handle_ttl,lease_ttl", [(5, 60), (60, 5)])
async def test_expired_handle_or_lease_cannot_renew(handle_ttl: int, lease_ttl: int) -> None:
    """An unpurged record expires at equality, even if the other record remains live."""
    now = [1000.0]
    gov = MemoryResourceGovernor(
        policies={"p": {"jobs": {"max_concurrent": 1, "ttl_sec": lease_ttl}}},
        default_handle_ttl=handle_ttl,
        time_source=lambda: now[0],
    )
    req = RGRequest("user:1", {"jobs": {"units": 1}}, {"policy_id": "p"})
    _, handle = await gov.reserve(req)
    now[0] += 5
    assert await gov.renew(handle, 100) is False
    now[0] += 55
    decision, replacement = await gov.reserve(req)
    assert decision.allowed and replacement
    assert await gov.renew(replacement, 100) is True
    assert await gov.renew(handle, 100) is False
    await gov.release(replacement)
    assert (await gov.reserve(req))[0].allowed


@pytest.mark.parametrize("backend", ["memory", "redis_stub"])
@settings(max_examples=30, deadline=None)
@given(
    refunds=st.lists(st.tuples(st.integers(0, 3), st.integers(-1, 6)), max_size=8),
    actual=st.integers(-1, 8),
)
async def test_total_returned_units_are_bounded(backend: str, refunds: list[tuple[int, int]], actual: int) -> None:
    """A model with one outstanding debit agrees across duplicate and reordered callbacks."""

    class Loader:
        def get_policy(self, policy_id: str) -> dict:
            return {"tokens": {"per_min": 10}, "scopes": ["user"]}

    def clock() -> float:
        return 1000.0

    if backend == "redis_stub":
        governor = RedisResourceGovernor(policy_loader=Loader(), time_source=clock)
        governor._client = InMemoryAsyncRedis()
    else:
        governor = MemoryResourceGovernor(policy_loader=Loader(), time_source=clock)

    async def reserve(units: int) -> str:
        decision, handle = await governor.reserve(RGRequest("user:x", {"tokens": {"units": units}}, {"policy_id": "p"}))
        assert decision.allowed and handle
        return handle

    handle = await reserve(4)
    await reserve(6)
    await governor.refund(handle, {})
    seen = set()
    remaining = 4
    for operation, units in refunds:
        await governor.refund(handle, {"tokens": units}, op_id=str(operation))
        if operation not in seen:
            remaining = max(0, remaining - max(0, units))
            seen.add(operation)
    await governor.commit(handle, {"tokens": actual})
    await governor.refund(handle)
    result = await governor.peek_with_policy("user:x", ["tokens"], "p")
    assert result["tokens"]["remaining"] == 4 - min(remaining, max(0, actual))


async def test_reserved_units_bound_packed_tokens_by_request_and_smallest_scope() -> None:
    """A partial token quantum and replicated scope members must not overstate a debit."""
    from tldw_Server_API.app.core.Resource_Governance.governor_redis import _reserved_units

    request = RGRequest("user:1", {"tokens": {"units": 13}, "requests": {"units": 2}}, {})
    members = {
        "tokens": {("global", "*"): ["a", "b"], ("user", "1"): ["c", "d"]},
        "requests": {("global", "*"): ["e", "f"], ("user", "1"): ["g"]},
    }
    assert _reserved_units(request, {"tokens": {"per_min": 10000}}, members) == {"tokens": 13, "requests": 1}
