import os

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import quota_config
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config import (
    apply_prompt_studio_quota_defaults,
    apply_prompt_studio_quota_policy,
)


def test_apply_prompt_studio_quota_defaults_sets_jobs_env(monkeypatch):
    monkeypatch.delenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO", raising=False)
    monkeypatch.delenv("JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO", raising=False)
    monkeypatch.delenv("JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO", raising=False)
    monkeypatch.setenv("PROMPT_STUDIO_MAX_CONCURRENT_JOBS", "12")
    monkeypatch.setenv("PROMPT_STUDIO_JOBS_MAX_QUEUED", "50")
    monkeypatch.setenv("PROMPT_STUDIO_JOBS_SUBMITS_PER_MIN", "8")

    applied = apply_prompt_studio_quota_defaults()

    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO") == "12"
    assert os.getenv("JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO") == "50"
    assert os.getenv("JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO") == "8"
    assert applied["JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO"] == 12
    assert applied["JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO"] == 50
    assert applied["JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO"] == 8


def test_apply_prompt_studio_quota_defaults_does_not_override(monkeypatch):
    monkeypatch.setenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO", "3")
    monkeypatch.setenv("PROMPT_STUDIO_MAX_CONCURRENT_JOBS", "9")

    applied = apply_prompt_studio_quota_defaults()

    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO") == "3"
    assert "JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO" not in applied


def test_apply_prompt_studio_quota_defaults_ignores_invalid(monkeypatch):
    monkeypatch.delenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO", raising=False)
    monkeypatch.setenv("PROMPT_STUDIO_MAX_CONCURRENT_JOBS", "bad")

    applied = apply_prompt_studio_quota_defaults()

    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO") is None
    assert applied == {}


@pytest.mark.asyncio
async def test_apply_prompt_studio_quota_policy_sets_user_env(monkeypatch):
    async def fake_effective_config(_user_id):
        return {
            "limits.prompt_studio_max_concurrent_jobs": 4,
            "limits.prompt_studio_max_queued_jobs": 20,
            "limits.prompt_studio_submits_per_min": 6,
        }

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config._load_effective_config",
        fake_effective_config,
        raising=True,
    )
    monkeypatch.delenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_5", raising=False)
    monkeypatch.delenv("JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO_USER_5", raising=False)
    monkeypatch.delenv("JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO_USER_5", raising=False)

    applied = await apply_prompt_studio_quota_policy("5")

    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_5") == "4"
    assert os.getenv("JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO_USER_5") == "20"
    assert os.getenv("JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO_USER_5") == "6"
    assert applied["JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_5"] == 4
    assert applied["JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO_USER_5"] == 20
    assert applied["JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO_USER_5"] == 6


@pytest.mark.asyncio
async def test_apply_prompt_studio_quota_policy_clears_removed(monkeypatch):
    async def config_with_limits(_user_id):
        return {"limits.prompt_studio_max_concurrent_jobs": 2}

    async def config_empty(_user_id):
        return {}

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config._load_effective_config",
        config_with_limits,
        raising=True,
    )
    await apply_prompt_studio_quota_policy("7")
    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_7") == "2"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config._load_effective_config",
        config_empty,
        raising=True,
    )
    await apply_prompt_studio_quota_policy("7")
    assert os.getenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_7") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("baseline", [None, "", "0", " 03 "])
async def test_quota_refresh_preserves_individual_baselines(
    monkeypatch: pytest.MonkeyPatch, baseline: str | None
) -> None:
    """Keep each original setting through partial updates and failed loads."""
    monkeypatch.setenv("TEST_MODE", "false")
    inflight = "JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_31"
    queued = "JOBS_QUOTA_MAX_QUEUED_PROMPT_STUDIO_USER_31"
    other = "JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_32"
    monkeypatch.setenv(inflight, "7")
    monkeypatch.setenv(other, "8")
    if baseline is None:
        monkeypatch.delenv(queued, raising=False)
    else:
        monkeypatch.setenv(queued, baseline)
    profile = {
        "limits.prompt_studio_max_concurrent_jobs": 4,
        "limits.prompt_studio_max_queued_jobs": 6,
    }
    fail = False

    async def load(_user_id: int) -> dict[str, int]:
        if fail:
            raise RuntimeError("profile unavailable")
        return profile

    monkeypatch.setattr(quota_config, "_load_effective_config", load)
    monkeypatch.setattr(quota_config, "_APPLIED_USER_QUOTAS", {})
    assert await apply_prompt_studio_quota_policy("31") == {inflight: 4, queued: 6}
    profile.clear()
    profile["limits.prompt_studio_max_concurrent_jobs"] = 2
    await apply_prompt_studio_quota_policy("32")
    await apply_prompt_studio_quota_policy("031")
    assert os.getenv(queued) == baseline
    fail = True
    assert await apply_prompt_studio_quota_policy("31") == {}
    assert os.getenv(inflight) == "2"
    fail = False
    profile.clear()
    await apply_prompt_studio_quota_policy("31")
    assert os.getenv(inflight) == "7"
    assert os.getenv(other) == "2"
    await apply_prompt_studio_quota_policy("32")
    assert os.getenv(other) == "8"


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [False, True])
async def test_removal_keeps_an_operator_update_during_profile_override(
    monkeypatch: pytest.MonkeyPatch, refresh: bool
) -> None:
    """A later environment change supersedes the previously saved baseline."""
    key = "JOBS_QUOTA_SUBMITS_PER_MIN_PROMPT_STUDIO_USER_33"
    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv(key, "10")
    profile = {"limits.prompt_studio_submits_per_min": 5}

    async def load(_user_id: int) -> dict[str, int]:
        return profile

    monkeypatch.setattr(quota_config, "_load_effective_config", load)
    monkeypatch.setattr(quota_config, "_APPLIED_USER_QUOTAS", {})
    await apply_prompt_studio_quota_policy("33")
    monkeypatch.setenv(key, "15")
    if refresh:
        await apply_prompt_studio_quota_policy("33")
        assert os.environ[key] == "5"
    profile.clear()
    await apply_prompt_studio_quota_policy("33")
    assert os.environ[key] == "15"


@pytest.mark.asyncio
@pytest.mark.parametrize("newer", ["removed", "changed", "failed", "cancelled"])
async def test_late_profile_read_respects_a_newer_successful_refresh(
    monkeypatch: pytest.MonkeyPatch, newer: str
) -> None:
    """A delayed result cannot reinstate a removed limit or undo a newer override."""
    import asyncio

    key = "JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_37"
    field = "limits.prompt_studio_max_concurrent_jobs"
    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv(key, "7")
    monkeypatch.setattr(quota_config, "_APPLIED_USER_QUOTAS", {})
    started = asyncio.Event()
    release = asyncio.Event()

    async def load(_user_id: int) -> dict[str, int]:
        if not started.is_set():
            started.set()
            await release.wait()
            return {field: 9}
        if newer == "failed":
            raise RuntimeError("profile unavailable")
        if newer == "cancelled":
            raise asyncio.CancelledError
        return {field: 2} if newer == "changed" else {}

    monkeypatch.setattr(quota_config, "_load_effective_config", load)
    older = asyncio.create_task(apply_prompt_studio_quota_policy("037"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if newer == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await apply_prompt_studio_quota_policy("37")
        else:
            await apply_prompt_studio_quota_policy("37")
    finally:
        release.set()
        result = await older
    if newer in {"removed", "changed"}:
        assert os.environ[key] == ("7" if newer == "removed" else "2")
        assert result == {}
    else:
        assert os.environ[key] == "9"
        assert result == {key: 9}
