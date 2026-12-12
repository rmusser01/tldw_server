"""Billing identity is independent of client correlation and scoped to one reservation."""

import pytest

from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RedisResourceGovernor, RGRequest

pytestmark = [pytest.mark.asyncio, pytest.mark.rate_limit, pytest.mark.unit]


class Policy:
    def get_policy(self, policy_id):
        return {"requests": {"rpm": 2 if policy_id == "normal" else 1}, "scopes": ["user"]}


@pytest.fixture(params=["memory", "redis"])
def governor(request):
    policy = Policy()
    if request.param == "memory":
        return MemoryResourceGovernor(
            policies={key: policy.get_policy(key) for key in ("normal", "strict")},
            time_source=lambda: 1000.0,
        )
    governor = RedisResourceGovernor(policy_loader=policy, time_source=lambda: 1000.0)
    governor._client = InMemoryAsyncRedis()
    return governor


def _req(owner="user:1", policy="normal", units=1):
    return RGRequest(entity=owner, categories={"requests": {"units": units}}, tags={"policy_id": policy})


async def test_retry_key_cannot_share_an_allow_or_denial_across_entities_or_policies(governor):
    first, handle = await governor.reserve(_req(), op_id="same")
    second, other = await governor.reserve(_req("user:2"), op_id="same")
    strict, strict_handle = await governor.reserve(_req(policy="strict"), op_id="same")
    assert first.allowed and second.allowed and strict.allowed
    assert None not in {handle, other, strict_handle}
    assert len({handle, other, strict_handle}) == 3

    denied = await governor.reserve(_req(policy="strict"), op_id="next")
    assert not denied[0].allowed and denied[1] is None
    assert (await governor.reserve(_req("user:2"), op_id="next"))[0].allowed
    assert (await governor.reserve(_req(), op_id="next"))[0].allowed
    assert await governor.reserve(_req(policy="strict"), op_id="next") == denied
    assert not (await governor.reserve(_req("user:2"), op_id="third"))[0].allowed


async def test_same_retry_with_changed_charge_is_a_conflict_and_keeps_the_original(governor):
    first = await governor.reserve(_req(), op_id="op")
    with pytest.raises(ValueError, match="different"):
        await governor.reserve(_req(units=2), op_id="op")
    assert await governor.reserve(_req(), op_id="op") == first
    assert (await governor.reserve(_req(), op_id="new"))[0].allowed


async def test_replay_precedes_the_exhausted_window_even_after_commit(governor):
    request = _req(policy="strict")
    original = await governor.reserve(request, op_id="same")
    assert original[0].allowed and original[1]
    await governor.commit(original[1], op_id="same")
    assert await governor.reserve(request, op_id="same") == original
    assert not (await governor.reserve(request, op_id="different"))[0].allowed


async def test_refund_callback_replay_is_bound_to_each_handle(governor):
    _, first = await governor.reserve(_req(units=2), op_id="a")
    _, other = await governor.reserve(_req("user:2", units=2), op_id="b")
    assert first and other
    for handle in (first, other, first):
        await governor.refund(handle, {"requests": 1}, op_id="a")
    for entity in ("user:1", "user:2"):
        assert (await governor.reserve(_req(entity), op_id="next"))[0].allowed
        assert not (await governor.reserve(_req(entity), op_id="c"))[0].allowed


async def test_trace_tags_do_not_change_the_charge_but_a_new_endpoint_conflicts(governor):
    request = _req()
    request.tags.update(endpoint="/first", request_id="client-A")
    first = await governor.reserve(request, op_id="server-id")
    request.tags.update(request_id="client-B")
    assert await governor.reserve(request, op_id="server-id") == first
    request.tags.update(endpoint="/different")
    with pytest.raises(ValueError, match="different"):
        await governor.reserve(request, op_id="server-id")


async def test_commit_retries_settle_each_handle_once(governor):
    first = await governor.reserve(_req(units=2), op_id="shared")
    other = await governor.reserve(_req("user:2", units=2), op_id="shared")
    assert first[1] and other[1] and first[1] != other[1]
    for handle in (first[1], other[1], first[1]):
        await governor.commit(handle, {"requests": 1}, op_id="shared")
    for entity, original in (("user:1", first), ("user:2", other)):
        assert await governor.reserve(_req(entity, units=2), op_id="shared") == original
        assert (await governor.reserve(_req(entity), op_id="next"))[0].allowed
        assert not (await governor.reserve(_req(entity), op_id="last"))[0].allowed
