"""Shared quota, backend lease and cancellation regressions."""

import asyncio
import traceback
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Image_Search.admission import admit, check_governor_topology
from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, SearchContext
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor, RGDecision, RGRequest
from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader
from tldw_Server_API.tests.Resource_Governance.integration.conftest import real_redis, rg_unique_ns  # noqa: F401
from tldw_Server_API.tests.Resource_Governance.test_governor_memory import FakeTime


async def allow_url(url):
    return "allow"


def context(user="1", request="reusable-id"):
    return SearchContext(user, frozenset(), request, allow_url)


class RecordingGovernor:
    def __init__(self, pause=None, denial=None):
        self.released = []
        self.committed = []
        self.pause = pause
        self.denial = denial
        self.started = asyncio.Event()
        self.finish = asyncio.Event()

    async def wait(self, phase):
        if phase == self.pause:
            self.started.set()
            await self.finish.wait()

    async def reserve(self, request, op_id=None):
        assert op_id is None
        handle = "backend" if "streams" in request.categories else "request"
        await self.wait(handle)
        return RGDecision(handle != self.denial, None, {}), handle if handle != self.denial else None

    async def commit(self, handle_id, actuals=None, op_id=None):
        await self.wait("commit")
        self.committed.append(handle_id)

    async def release(self, handle_id):
        await self.wait("release")
        self.released.append(handle_id)


@pytest.mark.asyncio
async def test_cancelled_call_releases_backend_lease():
    governor = RecordingGovernor()
    with pytest.raises(asyncio.CancelledError):
        async with admit(governor, context(), "lens_primary"):
            raise asyncio.CancelledError
    assert "backend" in governor.released


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["backend", "request", "commit", "release"])
async def test_repeated_cancellation_settles_owned_admission(phase):
    governor = RecordingGovernor(pause=phase)

    async def call():
        async with admit(governor, context(), "lens_primary"):
            pass

    task = asyncio.create_task(call())
    await asyncio.wait_for(governor.started.wait(), 1)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    governor.finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert governor.released == ["backend"]
    assert governor.committed == ([] if phase == "backend" else ["request"])


@pytest.mark.asyncio
async def test_request_denial_releases_backend_without_submission():
    governor = RecordingGovernor(denial="request")
    with pytest.raises(ImageSearchError):
        async with admit(governor, context(), "lens_primary"):
            pytest.fail("Denied request reached submission")
    assert governor.released == ["backend"]


@pytest.fixture
async def memory():
    loader = PolicyLoader(Path(__file__).parents[2] / "Config_Files/resource_governor_policies.yaml")
    await loader.load_once()
    return MemoryResourceGovernor(policy_loader=loader, time_source=FakeTime())


@pytest.mark.asyncio
async def test_rest_and_mcp_share_user_allowance_even_with_repeated_request_id(memory):
    for transport in ["rest", "mcp"] * 5:
        async with admit(memory, context(request=transport), "lens_primary"):
            pass
    with pytest.raises(ImageSearchError):
        async with admit(memory, context(request="rest"), "lens_primary"):
            pytest.fail("Eleventh shared request admitted")
    async with admit(memory, context("2"), "lens_primary"):
        pass


@pytest.mark.asyncio
async def test_backend_capacity_shared_across_users_but_distinct_backends_independent(memory):
    async with AsyncExitStack() as leases:
        for user in ["1", "2", "3"]:
            await leases.enter_async_context(admit(memory, context(user), "lens_primary"))
        with pytest.raises(ImageSearchError):
            async with admit(memory, context("4"), "lens_primary"):
                pytest.fail("Fourth backend lease admitted")
        await leases.enter_async_context(admit(memory, context("4"), "lens_secondary"))
    async with admit(memory, context("4"), "lens_primary"):
        pass


@pytest.mark.asyncio
async def test_safe_retry_and_ambiguous_failure_do_not_refund_or_charge_twice(memory):
    for _ in range(9):
        async with admit(memory, context(), "lens_primary"):
            pass
    with pytest.raises(ConnectionError):
        async with admit(memory, context(), "lens_primary"):
            for _ in range(2):  # A safe retry remains inside one admission.
                await asyncio.sleep(0)
            raise ConnectionError("Ambiguous provider submission")
    with pytest.raises(ImageSearchError):
        async with admit(memory, context(), "lens_primary"):
            pytest.fail("Ambiguous failure refunded allowance")


@pytest.mark.asyncio
async def test_memory_topology_requires_explicit_single_worker(memory):
    with pytest.raises(ImageSearchError):
        await check_governor_topology(memory, single_worker=False)
    await check_governor_topology(memory, single_worker=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("single_worker", [True, False])
async def test_topology_rejects_redis_stub_even_with_configured_url(monkeypatch, single_worker):
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

    governor = RedisResourceGovernor(policy_loader=Loader())
    governor._client = InMemoryAsyncRedis()
    monkeypatch.setenv("REDIS_URL", "redis://configured-but-not-shared:6379")
    with pytest.raises(ImageSearchError):
        await check_governor_topology(governor, single_worker=single_worker)


@pytest.mark.asyncio
async def test_outage_after_commit_fails_before_submission(monkeypatch):
    recording = RecordingGovernor()
    governor = RedisResourceGovernor(policy_loader=Loader())
    monkeypatch.setattr(governor, "reserve", recording.reserve)
    monkeypatch.setattr(governor, "commit", recording.commit)
    monkeypatch.setattr(governor, "release", recording.release)

    async def offline():
        return False

    monkeypatch.setattr(governor, "_is_real_redis", offline)
    with pytest.raises(ImageSearchError):
        async with admit(governor, context(), "lens_primary"):
            pytest.fail("Redis outage reached submission")
    assert recording.released == ["backend"]
    assert recording.committed == ["request"]


@pytest.mark.asyncio
async def test_release_cleanup_is_bounded_without_caller_cancellation(monkeypatch):
    from tldw_Server_API.app.core.Image_Search import admission

    monkeypatch.setattr(admission, "_CLEANUP_TIMEOUT", 0.01, raising=False)
    governor = RecordingGovernor(pause="release")

    async def release(handle):
        await asyncio.wait_for(governor.finish.wait(), 0.05)

    monkeypatch.setattr(governor, "release", release)
    with pytest.raises(ImageSearchError):
        async with admit(governor, context(), "lens_primary"):
            pass


@pytest.mark.asyncio
async def test_crashed_backend_lease_expires_after_ninety_seconds(memory):
    request = RGRequest(
        "service:image_search:lens_primary", {"streams": {"units": 1}}, {"policy_id": "image_search.backend"}
    )
    for _ in range(3):
        decision, _ = await memory.reserve(request)
        assert decision.allowed
    memory._time.advance(89)
    denied, _ = await memory.reserve(request)
    assert not denied.allowed
    memory._time.advance(1)
    admitted, _ = await memory.reserve(request)
    assert admitted.allowed


class Loader:
    def get_policy(self, policy):
        return {
            "requests": {"rpm": 10, "burst": 1.0},
            "streams": {"max_concurrent": 3, "ttl_sec": 90},
            "scopes": ["entity"],
            "fail_mode": "fail_closed",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["requests", "streams"])
@pytest.mark.parametrize(
    "failure",
    ["probe", "stub", "load", "eval", "malformed", "invalid_success", "ambiguous", "bad_index", "boolean_wait"],
)
async def test_strict_redis_never_admits_non_atomic_or_unknown_reservation(monkeypatch, category, failure):
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

    governor = RedisResourceGovernor(policy_loader=Loader())
    client = InMemoryAsyncRedis()
    governor._client = client

    async def real():
        return failure != "probe"

    async def check(request):
        return RGDecision(True, None, {"categories": {category: {"allowed": True}}})

    async def load():
        return None if failure == "load" else "script"

    async def evaluate(*args):
        if failure in {"eval", "ambiguous"}:
            if failure == "ambiguous":
                await client.zadd(args[2], {"unknown-owned-lease": 90})
            raise ConnectionError("Redis outcome unknown")
        if failure == "bad_index":
            return [0, 30]
        if failure == "boolean_wait":
            return [1, True]
        if failure == "invalid_success":
            return [1, 0]
        return [1] if failure == "malformed" else []

    monkeypatch.setattr(governor, "_is_real_redis", real)
    monkeypatch.setattr(governor, "check", check)
    monkeypatch.setattr(governor, "_ensure_multi_reserve_lua", load)
    monkeypatch.setattr(client, "evalsha", evaluate)
    monkeypatch.setenv("RG_TEST_FORCE_STUB_RATE", "1" if failure == "stub" else "0")
    decision, handle = await governor.reserve(
        RGRequest("service:image_search:backend", {category: {"units": 1}}, {"policy_id": "p", "strict_atomic": "true"})
    )
    assert not decision.allowed
    assert handle is None
    assert decision.details.get("reason") == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["requests", "streams"])
async def test_strict_redis_distinguishes_atomic_capacity_denial(monkeypatch, category):
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

    governor = RedisResourceGovernor(policy_loader=Loader())
    governor._client = InMemoryAsyncRedis()

    async def real():
        return True

    async def check(request):
        return RGDecision(True, None, {"categories": {category: {"allowed": True}}})

    async def load():
        return "script"

    async def denied(*args):
        return [1, 30]

    monkeypatch.setattr(governor, "_is_real_redis", real)
    monkeypatch.setattr(governor, "check", check)
    monkeypatch.setattr(governor, "_ensure_multi_reserve_lua", load)
    monkeypatch.setattr(governor._client, "evalsha", denied)
    decision, handle = await governor.reserve(
        RGRequest("user:1", {category: {"units": 1}}, {"policy_id": "p", "strict_atomic": "true"})
    )
    assert not decision.allowed
    assert decision.retry_after == 30
    assert handle is None
    assert decision.details.get("reason") != "unavailable"
    assert decision.details.get("categories", {}).get(category, {}).get("allowed") is False


@pytest.mark.asyncio
async def test_real_redis_shares_image_ceilings_between_governors(rg_unique_ns):  # noqa: F811 - imported pytest fixture
    loader = PolicyLoader(Path(__file__).parents[2] / "Config_Files/resource_governor_policies.yaml")
    await loader.load_once()
    governors = [RedisResourceGovernor(policy_loader=loader, ns=rg_unique_ns) for _ in range(2)]
    try:
        for governor in governors:
            await check_governor_topology(governor, single_worker=False)
        async with AsyncExitStack() as leases:
            for index in range(3):
                await leases.enter_async_context(admit(governors[index % 2], context(str(index)), "lens_primary"))
            with pytest.raises(ImageSearchError):
                async with admit(governors[1], context("4"), "lens_primary"):
                    pytest.fail("Cross-instance backend ceiling exceeded")
            await leases.enter_async_context(admit(governors[1], context("4"), "lens_secondary"))
        for index in range(10):
            async with admit(governors[index % 2], context("shared-user"), "lens_primary"):
                pass
        with pytest.raises(ImageSearchError):
            async with admit(governors[0], context("shared-user"), "lens_primary"):
                pytest.fail("Cross-instance user ceiling exceeded")
    finally:
        for governor in governors:
            if governor._client:
                await governor._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [0.01, -1])
async def test_service_cleanup_budget_bounds_lease_release(remaining):
    governor = RecordingGovernor(pause="release")
    shared_deadline = None

    async def call():
        nonlocal shared_deadline
        async with admit(governor, context(), "lens_primary", cleanup_deadline=lambda: shared_deadline):
            # Staging has already consumed part (or all) of its total cleanup budget.
            shared_deadline = asyncio.get_running_loop().time() + remaining

    with pytest.raises(ImageSearchError):
        await asyncio.wait_for(call(), 0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["backend", "request"])
async def test_capacity_denial_uses_approved_rate_limited_reason(denial):
    with pytest.raises(ImageSearchError) as error:
        async with admit(RecordingGovernor(denial=denial), context(), "lens_primary"):
            pytest.fail("Denied admission reached submission")
    assert error.value.reason_code == "rate_limited"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["reserve", "commit", "release", "capabilities"])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
async def test_infrastructure_failure_uses_safe_approved_reason(monkeypatch, phase, failure):
    governor = RecordingGovernor()

    async def failed(*args, **kwargs):
        raise failure("credential=DO-NOT-LOG")

    monkeypatch.setattr(governor, phase, failed, raising=False)
    with pytest.raises(ImageSearchError) as error:
        if phase == "capabilities":
            await check_governor_topology(governor, single_worker=False)
        else:
            async with admit(governor, context(), "lens_primary"):
                pass
    assert error.value.reason_code == "backend_unavailable"
    assert "DO-NOT-LOG" not in "".join(traceback.format_exception(error.value))


class CountFailureRedis(InMemoryAsyncRedis):
    """Inject only Redis operations; retain the production governor check/helper."""

    def __init__(self, failure):
        super().__init__()
        self._tldw_is_stub = False
        self.failure = failure
        self.probes = 0

    async def zcard(self, key):
        if key.endswith("__rg_probe__"):
            self.probes += 1
            if self.failure == "late_probe" and self.probes > 1:
                raise ConnectionError("Count backend unavailable")
        elif (self.failure == "requests" and ":win:" in key) or (self.failure == "streams" and ":lease:" in key):
            raise ConnectionError("Count backend unavailable")
        return await super().zcard(key)

    async def evalsha(self, sha, num_keys, *args):
        # Existing Redis atomic paths have independent real-Lua coverage. This
        # regression targets the real precheck, not an imitation of Lua itself.
        return [1, 60] if self.failure == "capacity" and ":win:" in args[0] else []


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["requests", "streams"])
async def test_real_precheck_count_outage_is_unavailable_without_user_charge(monkeypatch, category):
    governor = RedisResourceGovernor(policy_loader=Loader(), time_source=FakeTime(120))
    governor._client = CountFailureRedis(category)
    reservations = []
    original_reserve = governor.reserve

    async def record(request, op_id=None):
        result = await original_reserve(request, op_id=op_id)
        reservations.append((request, result))
        return result

    monkeypatch.setattr(governor, "reserve", record)
    with pytest.raises(ImageSearchError) as error:
        async with admit(governor, context(), "lens_primary"):
            pytest.fail("Count outage reached chargeable provider submission")
    assert error.value.reason_code == "backend_unavailable"
    assert not any("requests" in request.categories and decision.allowed for request, (decision, _) in reservations)
    decision = reservations[-1][1][0]
    assert decision.details.get("reason") == "unavailable"
    assert decision.retry_after is None
    assert not governor._requests_deny_until
    assert not governor._stub_backoff_until


@pytest.mark.asyncio
async def test_strict_real_check_rejects_probe_failure_after_initial_health():
    governor = RedisResourceGovernor(policy_loader=Loader(), time_source=FakeTime(120))
    governor._client = CountFailureRedis("late_probe")
    assert await governor._is_real_redis()
    decision = await governor.check(
        RGRequest("user:1", {"requests": {"units": 1}}, {"policy_id": "p", "strict_atomic": "true"})
    )
    assert not decision.allowed
    assert decision.details.get("reason") == "unavailable"
    assert decision.retry_after is None


@pytest.mark.asyncio
async def test_genuine_real_precheck_capacity_remains_rate_limited():
    governor = RedisResourceGovernor(policy_loader=Loader(), time_source=FakeTime(120))
    client = CountFailureRedis("capacity")
    governor._client = client
    await client.zadd(
        governor._keys.win("image_search.requests", "requests", "user", "1"), {str(i): 120 for i in range(10)}
    )
    with pytest.raises(ImageSearchError) as error:
        async with admit(governor, context(), "lens_primary"):
            pytest.fail("Genuine capacity denial reached provider submission")
    assert error.value.reason_code == "rate_limited"
