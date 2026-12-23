import asyncio
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import quota_config
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.quota_config import (
    apply_prompt_studio_quota_defaults,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services import jobs_worker


def test_prompt_studio_inflight_quota_blocks_second_acquire(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMPT_STUDIO_MAX_CONCURRENT_JOBS", "1")
    monkeypatch.delenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO", raising=False)
    apply_prompt_studio_quota_defaults()

    jm = JobManager(db_path=Path(tmp_path / "ps_jobs.db"))
    jm.create_job(
        domain="prompt_studio",
        queue="default",
        job_type="optimization",
        payload={},
        owner_user_id="user-1",
    )
    jm.create_job(
        domain="prompt_studio",
        queue="default",
        job_type="optimization",
        payload={},
        owner_user_id="user-1",
    )

    first = jm.acquire_next_job(
        domain="prompt_studio",
        queue="default",
        lease_seconds=30,
        worker_id="worker-1",
        owner_user_id="user-1",
    )
    assert first is not None

    second = jm.acquire_next_job(
        domain="prompt_studio",
        queue="default",
        lease_seconds=30,
        worker_id="worker-2",
        owner_user_id="user-1",
    )
    assert second is None


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.asyncio
async def test_profile_removal_reinstates_operator_limit_for_real_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, backend: str
) -> None:
    """The per-user limit takes precedence over a looser domain fallback again."""
    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO", "10")
    monkeypatch.setenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_34", "1")
    monkeypatch.delenv("JOBS_QUOTA_MAX_INFLIGHT_USER_34", raising=False)
    profile = {"limits.prompt_studio_max_concurrent_jobs": 2}

    async def load(_user_id: int) -> dict[str, int]:
        return profile

    monkeypatch.setattr(quota_config, "_load_effective_config", load)
    monkeypatch.setattr(quota_config, "_APPLIED_USER_QUOTAS", {})
    if backend == "postgres":
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        manager = JobManager(backend="postgres", db_url=dsn)
    else:
        manager = JobManager(backend="sqlite", db_path=tmp_path / "profile.db")
    scope = {"domain": "prompt_studio", "queue": "default", "owner_user_id": "34"}
    for _ in range(3):
        manager.create_job(**scope, job_type="optimization", payload={})

    await quota_config.apply_prompt_studio_quota_policy("34")
    for worker in ("one", "two"):
        assert manager.acquire_next_job(**scope, lease_seconds=60, worker_id=worker) is not None

    profile.clear()
    await quota_config.apply_prompt_studio_quota_policy("34")
    assert manager.acquire_next_job(**scope, lease_seconds=60, worker_id="three") is None


@pytest.mark.asyncio
async def test_prompt_studio_shared_worker_guard_requeues(tmp_path, monkeypatch):
    async def fake_apply_policy(_user_id):
        return {}

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_1", "1")
    monkeypatch.setattr(jobs_worker, "apply_prompt_studio_quota_policy", fake_apply_policy, raising=True)

    jm = JobManager(db_path=Path(tmp_path / "ps_jobs_guard.db"))
    for _ in range(2):
        jm.create_job(
            domain="prompt_studio",
            queue="default",
            job_type="optimization",
            payload={},
            owner_user_id="1",
        )

    first = jm.acquire_next_job(
        domain="prompt_studio",
        queue="default",
        lease_seconds=30,
        worker_id="worker-1",
        owner_user_id="1",
    )
    assert first is not None

    cfg = WorkerConfig(
        domain="prompt_studio",
        queue="default",
        worker_id="worker-2",
        lease_seconds=10,
        renew_jitter_seconds=0,
        renew_threshold_seconds=1,
    )
    sdk = WorkerSDK(jm, cfg)

    async def guard(job):
        ok = await jobs_worker._inflight_quota_guard(job, jm)
        sdk.stop()
        return ok

    async def handler(_job):
        sdk.stop()
        return {}

    await asyncio.wait_for(sdk.run(handler=handler, acquire_guard=guard), timeout=2)

    queued = jm.list_jobs(domain="prompt_studio", queue="default", status="queued", owner_user_id="1")
    processing = jm.list_jobs(domain="prompt_studio", queue="default", status="processing", owner_user_id="1")
    assert len(queued) == 1
    assert len(processing) == 1


@pytest.fixture(params=["sqlite", "postgres"])
def quota_manager(request, tmp_path, monkeypatch):
    """Isolate one native Jobs database and the worker's per-owner limit."""
    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    monkeypatch.setenv("JOBS_QUOTA_MAX_INFLIGHT_PROMPT_STUDIO_USER_1", "1")

    async def local_policy(_user_id):
        return {}

    monkeypatch.setattr(jobs_worker, "apply_prompt_studio_quota_policy", local_policy)
    if request.param == "postgres":
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        return JobManager(backend="postgres", db_url=dsn)
    return JobManager(backend="sqlite", db_path=tmp_path / "quota.sqlite")


@pytest.mark.asyncio
async def test_shared_worker_defers_quota_owner_and_resumes_with_a_fresh_lease(quota_manager):
    jm = quota_manager
    scope = {"domain": "prompt_studio", "queue": "default"}
    options = {**scope, "job_type": "optimization", "payload": {}}
    jm.create_job(**options, owner_user_id="1", priority=1)
    busy = jm.acquire_next_job(**scope, owner_user_id="1", worker_id="busy", lease_seconds=60)
    blocked = jm.create_job(**options, owner_user_id="1", priority=1)
    ready = jm.create_job(**options, owner_user_id="2", priority=9)
    config = jobs_worker._build_worker_config(worker_id="shared", queue="default")
    sdk = WorkerSDK(jm, config)
    acquired = []

    async def guard(job):
        acquired.append(job)
        if len(acquired) >= 4:
            sdk.stop()
        return await jobs_worker._inflight_quota_guard(job, jm)

    async def handle(job):
        sdk.stop()
        return {"owner": job["owner_user_id"]}

    await asyncio.wait_for(sdk.run(handler=handle, acquire_guard=guard), timeout=5)
    assert [job["id"] for job in acquired] == [blocked["id"], ready["id"]]
    assert jm.get_job(ready["id"])["status"] == "completed"
    waiting = jm.get_job(blocked["id"])
    assert waiting["status"] == "queued" and waiting["available_at"] is not None
    assert waiting["retry_count"] == blocked["retry_count"] and waiting["priority"] == blocked["priority"]
    assert waiting["lease_id"] is None
    assert jm.complete_job(busy["id"], worker_id="busy", lease_id=busy["lease_id"], enforce=True)

    async def reacquire():
        while True:
            job = jm.acquire_next_job(**scope, worker_id="shared", lease_seconds=60)
            if job:
                return job
            await asyncio.sleep(0.05)

    resumed = await asyncio.wait_for(reacquire(), timeout=8)
    assert resumed["uuid"] == blocked["uuid"] and resumed["owner_user_id"] == "1"
    assert resumed["lease_id"] != acquired[0]["lease_id"]
    assert await jobs_worker._inflight_quota_guard(resumed, jm)
    assert not jm.release_job(
        resumed["id"], worker_id="shared", lease_id=acquired[0]["lease_id"], delay_seconds=2, enforce=False,
    )
    assert jm.complete_job(resumed["id"], worker_id="shared", lease_id=resumed["lease_id"], enforce=True)
    assert jm.get_job(resumed["id"])["retry_count"] == blocked["retry_count"]


def test_delayed_release_preserves_scheduled_counters_and_cancellation(quota_manager):
    jm = quota_manager
    scope = {"domain": "prompt_studio", "queue": "default"}
    row = jm.create_job(**scope, job_type="optimization", owner_user_id="1", payload={})
    lease = jm.acquire_next_job(**scope, worker_id="worker", lease_seconds=60)
    identity = {"worker_id": "worker", "lease_id": lease["lease_id"]}
    assert jm.release_job(row["id"], **identity, delay_seconds=30)
    with closing(jm._connect()) as conn, closing(conn.cursor()) as cursor:
        cursor.execute("SELECT ready_count, scheduled_count, processing_count FROM job_counters")
        assert tuple(cursor.fetchone()) == (0, 1, 0)
    assert jm.cancel_job(row["id"], expected_uuid=row["uuid"], queued_only=True)
    assert not jm.release_job(row["id"], **identity, delay_seconds=30)
    assert jm.get_job(row["id"])["status"] == "cancelled"


def test_quota_deferral_rejects_an_expired_lease_even_before_reacquisition(quota_manager):
    jm = quota_manager
    scope = {"domain": "prompt_studio", "queue": "default"}
    row = jm.create_job(**scope, job_type="optimization", owner_user_id="1", payload={})
    lease = jm.acquire_next_job(**scope, worker_id="slow", lease_seconds=60)
    with closing(jm._connect()) as conn:
        conn.execute("UPDATE jobs SET leased_until = '2000-01-01 00:00:00' WHERE status = 'processing'")
        conn.commit()
    assert not jm.release_job(row["id"], worker_id="slow", lease_id=lease["lease_id"], delay_seconds=2)
    persisted = jm.get_job(row["id"])
    assert persisted["status"] == "processing" and persisted["lease_id"] == lease["lease_id"]


def test_sqlite_deferred_release_uses_the_acquisition_clock(tmp_path, monkeypatch):
    jm = JobManager(backend="sqlite", db_path=tmp_path / "quota-clock.sqlite")
    now = datetime.now(timezone.utc) + timedelta(hours=1)
    monkeypatch.setattr(jm._clock, "now_utc", lambda: now)
    options = {"domain": "prompt_studio", "queue": "default"}
    row = jm.create_job(**options, job_type="optimization", owner_user_id="1", payload={})
    take = {**options, "worker_id": "worker", "lease_seconds": 60}
    lease = jm.acquire_next_job(**take)
    assert jm.release_job(row["id"], worker_id="worker", lease_id=lease["lease_id"], delay_seconds=2)
    assert jm.acquire_next_job(**take) is None
    now += timedelta(seconds=2)
    assert jm.acquire_next_job(**take)["uuid"] == row["uuid"]
