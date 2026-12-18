"""Rate buckets follow published policy transitions, including when the tenant is idle."""

import json
import os

import pytest

from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RGRequest
from tldw_Server_API.app.core.Resource_Governance.governor_factory import create_governor
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader

pytestmark = [pytest.mark.unit, pytest.mark.rate_limit, pytest.mark.asyncio]


@pytest.fixture
def live_policy(tmp_path, monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    now = [0]
    path = tmp_path / "limits.yaml"
    loader = PolicyLoader(path, time_source=lambda: now[0])
    governor = create_governor(policy_loader=loader, time_source=lambda: now[0])
    assert isinstance(governor, MemoryResourceGovernor)
    version = 0

    async def publish(rate, burst=1):
        nonlocal version
        version += 1
        limits = {
            "requests": {"rpm": rate, "burst": burst},
            "tokens": {"per_min": rate, "burst": burst},
            "scopes": ["tenant"],
        }
        path.write_text(json.dumps({"version": version, "policies": {"default": limits}}), encoding="utf-8")
        os.utime(path, (1700000000 + version, 1700000000 + version))
        await loader._maybe_reload()
        assert loader.get_snapshot().version == version

    return now, governor, publish


def request(category, units=1, tenant="warm", policy="default"):
    return RGRequest(entity=f"tenant:{tenant}", categories={category: {"units": units}}, tags={"policy_id": policy})


@pytest.mark.parametrize("category", ["requests", "tokens"])
async def test_quiet_bucket_uses_old_rate_until_publish_then_new_rate(live_policy, category):
    now, governor, publish = live_policy
    await publish(10)
    assert (await governor.reserve(request(category, 10)))[0].allowed

    now[0] = 3  # 0.5 units earned at 10/minute.
    await publish(1)
    now[0] = 9  # Another 0.1 earned at 1/minute.
    assert (await governor.query("tenant:warm", category))["entity"]["available"] == 0
    decision = await governor.check(request(category))
    assert (decision.allowed, decision.retry_after) == (False, 24)
    assert decision.details["categories"][category]["remaining"] == 0
    assert (await governor.check(request(category, tenant="new"))).allowed

    now[0] = 15
    await publish(1)
    await publish(1)
    decision = await governor.check(request(category))
    assert (decision.allowed, decision.retry_after) == (False, 18)
    now[0] = 33
    assert (await governor.reserve(request(category)))[0].allowed


@pytest.mark.parametrize("category", ["requests", "tokens"])
async def test_unobserved_reloads_preserve_spend_and_apply_fallback(live_policy, category):
    now, governor, publish = live_policy
    await publish(10)
    assert (await governor.reserve(request(category, 10, policy="alias")))[0].allowed
    now[0] = 3
    await publish(1)
    now[0] = 9
    await publish(10)
    now[0] = 10
    # Two policy changes happened between this tenant's first and second calls.
    for tenant, remaining in [("warm", 9), ("cold", 10)]:
        decision = await governor.check(request(category, tenant=tenant, policy="alias"))
        assert decision.details["categories"][category]["remaining"] == remaining
    now[0] = 12
    assert (await governor.reserve(request(category, 10, policy="alias")))[0].allowed
    await publish(10, burst=2)
    assert (await governor.check(request(category, policy="alias"))).details["categories"][category]["remaining"] == 10
    await publish(1)
    assert (await governor.check(request(category, policy="alias"))).details["categories"][category]["remaining"] == 1


async def test_reservation_spanning_publication_cannot_restore_old_rate(live_policy, monkeypatch):
    _, governor, publish = live_policy
    await publish(10)
    assert (await governor.reserve(request("requests")))[0].allowed
    charge_daily = governor._consume_daily_caps_for_reserve

    async def publish_during_daily_check(**kwargs):
        await publish(1)
        return await charge_daily(**kwargs)

    monkeypatch.setattr(governor, "_consume_daily_caps_for_reserve", publish_during_daily_check)
    assert (await governor.reserve(request("requests")))[0].allowed
    assert await governor.peek("tenant:warm", ["requests"]) == {"requests": {"remaining": 0, "reset": 0}}
    denied = await governor.check(request("requests"))
    assert (denied.allowed, denied.retry_after) == (False, 60)
