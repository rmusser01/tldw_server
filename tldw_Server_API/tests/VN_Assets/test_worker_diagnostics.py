"""Cross-process VN queue diagnostics and privacy boundaries."""

import asyncio
import contextlib
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.VN_Assets import worker_diagnostics as diagnostics
from tldw_Server_API.app.core.VN_Assets.jobs import VN_ASSET_GENERATE_VARIANT_JOB_TYPE, VN_ASSETS_DOMAIN
from tldw_Server_API.app.services import vn_asset_jobs_worker as service
from tldw_Server_API.tests.VN_Assets.test_generation_jobs import FakeImageAdapter, FakeImageRegistry
from tldw_Server_API.tests.VN_Assets.test_pr3071_worker_retry_lifecycle import deliver
from tldw_Server_API.tests.VN_Assets.test_pr3071_worker_retry_lifecycle import lifecycle as lifecycle

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Use distinct worker and API clients of the same Jobs database."""
    path = tmp_path / "worker.db"
    monkeypatch.setattr(diagnostics, "JobManager", lambda: JobManager(db_path=path))
    monkeypatch.setenv("VN_ASSET_JOBS_QUEUE", "control")
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_QUEUE", "generation")
    monkeypatch.setenv("VN_ASSET_GENERATION_JOBS_WORKER_ENABLED", "false")
    return JobManager(db_path=path)


async def test_remote_worker_and_controls(remote: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """A running idle worker is observable even when API workers are disabled."""
    monkeypatch.setattr(service, "JobManager", lambda: remote)
    stop = asyncio.Event()
    task = asyncio.create_task(service.run_vn_asset_generation_jobs_worker(stop))
    try:
        for _ in range(50):
            queues = (await diagnostics.worker_diagnostics())["queues"]
            if queues[1]["health"] == "recent":
                break
            await asyncio.sleep(0.02)
        assert [q["health"] for q in queues] == ["unknown", "recent"]
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=5)
    monkeypatch.setattr(diagnostics, "RECENT_SECONDS", -1)
    for action, expected in [("pause", "paused"), ("drain", "draining"), ("resume", "stale")]:
        remote.set_queue_control(VN_ASSETS_DOMAIN, "generation", action)
        remote.record_queue_heartbeat(VN_ASSETS_DOMAIN, "generation")
        assert (await diagnostics.worker_diagnostics())["queues"][1]["health"] == expected


@pytest.mark.parametrize(
    ("error_class", "hint"),
    [
        ("ImageGenerationError", "provider"),
        ("ImageBackendUnavailableError", "configuration"),
        ("sensitive", "job"),
    ],
)
async def test_safe_failure_counts(
    remote: JobManager,
    monkeypatch: pytest.MonkeyPatch,
    error_class: str,
    hint: str,
) -> None:
    """Raw adapter messages and arbitrary class names stay private."""
    monkeypatch.setenv("VN_ASSET_JOBS_QUEUE", "generation")
    scope = {"domain": VN_ASSETS_DOMAIN, "queue": "generation"}
    for _ in range(3):
        remote.create_job(
            **scope,
            job_type=VN_ASSET_GENERATE_VARIANT_JOB_TYPE,
            owner_user_id="321654",
            payload={"prompt": "sensitive"},
        )
    claim = dict(**scope, worker_id="sensitive", lease_seconds=120)
    job = remote.acquire_next_job(**claim)
    assert remote.fail_job(
        job["id"],
        worker_id="sensitive",
        lease_id=job["lease_id"],
        error="sensitive",
        error_class=error_class,
        retryable=False,
    )
    assert remote.acquire_next_job(**claim)
    (row,) = (await diagnostics.worker_diagnostics())["queues"]
    assert (row["queued"], row["active"], row["failed"]) == (1, 1, 1)
    assert hint in row["diagnostic"].lower()
    assert "sensitive" not in str(row) and "321654" not in str(row)


async def test_provider_failure_through_sdk(lifecycle: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider exceptions survive Jobs retry settlement as a safe actionable hint."""

    class Offline(FakeImageAdapter):
        def generate(self, request: Any) -> Any:
            raise ImageGenerationError("private-provider-detail")

    lifecycle.worker.image_registry = FakeImageRegistry(Offline())
    lifecycle.start()
    await deliver(lifecycle)
    await deliver(lifecycle)
    monkeypatch.setattr(diagnostics, "JobManager", lambda: JobManager(db_path=lifecycle.jobs.db_path))
    row = (await diagnostics.worker_diagnostics())["queues"][-1]
    assert row["failed"] == 1
    assert "provider" in row["diagnostic"]
    assert "private-provider-detail" not in str(row)


async def test_missing_adapter_through_sdk_points_to_configuration(
    lifecycle: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stable VN code must survive the worker SDK, which records only failure_code."""
    lifecycle.worker.image_registry = FakeImageRegistry(None)
    lifecycle.start()
    await deliver(lifecycle)
    monkeypatch.setattr(diagnostics, "JobManager", lambda: JobManager(db_path=lifecycle.jobs.db_path))
    row = (await diagnostics.worker_diagnostics())["queues"][-1]
    assert row["failed"] == 1
    assert "configuration" in row["diagnostic"]


async def test_existing_jobs_database_gains_heartbeats_and_keeps_controls(tmp_path: Path) -> None:
    """Upgrading a Jobs database from before heartbeats must not resume a paused queue."""
    path = tmp_path / "old.db"
    JobManager(db_path=path).set_queue_control(VN_ASSETS_DOMAIN, "generation", "pause")
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE job_queue_controls DROP COLUMN worker_seen_at")
    upgraded = JobManager(db_path=path)
    before = upgraded.queue_diagnostics(VN_ASSETS_DOMAIN, "generation")
    assert before["paused"] and before["age"] is None
    upgraded.record_queue_heartbeat(VN_ASSETS_DOMAIN, "generation")
    after = upgraded.queue_diagnostics(VN_ASSETS_DOMAIN, "generation")
    assert after["paused"] and after["age"] >= 0
