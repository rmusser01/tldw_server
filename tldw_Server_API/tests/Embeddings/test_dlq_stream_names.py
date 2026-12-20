"""Redis worker failures and HTTP administration must target the same streams."""

from __future__ import annotations

import json
from contextlib import aclosing

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced import _sse_orchestrator_stream
from tldw_Server_API.app.api.v1.utils.embeddings_requests import _orchestrator_depth_and_age
from tldw_Server_API.app.core.Embeddings import redis_pipeline
from tldw_Server_API.app.core.Embeddings.services import jobs_worker, redis_worker
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.main import app

pytestmark = pytest.mark.integration
BASE = "/api/v1/embeddings"
STAGES = ("chunking", "embedding", "storage", "content")


async def _first_summary(client):
    """Take a single event from the production SSE generator."""
    async with aclosing(_sse_orchestrator_stream(client)) as events:
        chunk = await events.__anext__()
    return json.loads(next(line[6:] for line in chunk.splitlines() if line.startswith("data: ")))


@pytest.fixture
def stream_names(stage, config, monkeypatch):
    """Configure the worker and admin server with the same stage environment."""
    live_key = f"EMBEDDINGS_REDIS_STREAM_{stage.upper()}"
    monkeypatch.delenv(live_key, raising=False)
    monkeypatch.delenv("EMBEDDINGS_REDIS_DLQ_PREFIX", raising=False)
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "true")
    live = f"embeddings:{stage}"
    if config != "default":
        live = "custom-work" if config == "live_only" else "tenant:custom:work"
        monkeypatch.setenv(live_key, live)
    dlq = f"{live}:dlq"
    if config == "explicit_prefix":
        monkeypatch.setenv("EMBEDDINGS_REDIS_DLQ_PREFIX", "tenant:failures")
        dlq = f"tenant:failures:{stage}"
    return live, dlq


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("config", ["default", "live_only", "explicit_prefix"])
def test_worker_failure_round_trips_through_admin_routes(
    stage, config, stream_names, redis_client, admin_user, monkeypatch, tmp_path
):
    """Send an actual stage failure through discovery, quarantine, release and consumer read."""
    live, dlq = stream_names
    jobs = JobManager(db_path=tmp_path / "jobs.db")
    root = jobs.create_job(
        domain="embeddings",
        queue="default",
        job_type="embeddings_pipeline",
        payload={"media_id": 9},
        owner_user_id="42",
    )
    projections = []

    async def fail_stage(*args, **kwargs):
        if config == "live_only":
            raise RuntimeError("unable to process job")
        raise jobs_worker.EmbeddingsJobError("failed job", retryable=False)

    monkeypatch.setattr(jobs_worker, f"_handle_{stage}_job", fail_stage)
    monkeypatch.setattr(jobs_worker, "_jobs_manager", lambda: jobs)
    monkeypatch.setattr(jobs_worker, "_project_job_error", lambda **args: projections.append(args["root_uuid"]))
    queues = redis_pipeline.load_queues()
    fields = {
        "root_job_uuid": root["uuid"],
        "job_id": "job-7",
        "user_id": "42",
        "media_id": "9",
        "embedding_model": "fixture",
        "embedding_provider": "openai",
    }
    run = redis_client.run
    run(
        redis_worker._handle_stage_message(
            stage=stage,
            message_id="1-0",
            fields=fields,
            client=redis_client.client,
            streams=queues,
        )
    )
    assert jobs.get_job_by_uuid(root["uuid"])["status"] == "failed"
    assert projections == [root["uuid"]]
    assert run(redis_client.xlen(dlq)) == 1
    client = TestClient(app)
    listing = client.get(f"{BASE}/dlq", params={"stage": stage, "job_id": "job-7"})
    assert listing.status_code == 200
    assert listing.json()["stream"] == dlq
    (item,) = listing.json()["items"]
    assert item["job_id"] == "job-7"
    entry = {"stage": stage, "entry_id": item["entry_id"]}
    state = client.post(f"{BASE}/dlq/state", json={**entry, "state": "quarantined"})
    assert state.status_code == 200
    assert state.json()["stream"] == dlq
    assert client.post(f"{BASE}/dlq/requeue", json=entry).status_code == 400
    assert run(redis_client.xlen(live)) == 0

    stats = client.get(f"{BASE}/dlq/stats").json()
    assert stats["total_dlq"] == 1
    assert stats["dlq"][dlq] == 1
    assert stage in stats["stages"]
    run(redis_client.xadd(f"{live}:high", {"priority": "high"}))
    for summary in (client.get(f"{BASE}/orchestrator/summary").json(), run(_first_summary(redis_client.client))):
        assert summary["dlq"] == stats["dlq"]
        assert summary["priority"][stage]["high"] == 1
        assert summary["queues"][live] == 0
        assert summary["ages"][live] == 0

    approval = {**entry, "state": "approved_for_requeue", "operator_note": "ready"}
    assert client.post(f"{BASE}/dlq/state", json=approval).status_code == 200
    if config == "explicit_prefix":
        result = client.post(f"{BASE}/dlq/requeue/bulk", json={"stage": stage, "entry_ids": [entry["entry_id"]]})
        assert result.json()["results"][0]["status"] == "success"
    else:
        result = client.post(f"{BASE}/dlq/requeue", json=entry)
    assert result.status_code == 200
    assert result.json()["to"] == live
    after = client.get(f"{BASE}/dlq/stats").json()
    assert after["dlq"][dlq] == 0
    assert after["queues"][live] == 1
    assert run(_orchestrator_depth_and_age(redis_client.client))[0] == 1
    group = queues.groups[stage]
    run(redis_worker._ensure_group(redis_client.client, stream=queues.streams[stage], group=group))
    consumed = run(redis_client.xreadgroup(group, "test-worker", {queues.streams[stage]: ">"}, count=1))
    assert consumed[0][1][0][1]["root_job_uuid"] == root["uuid"]


def test_admin_can_drain_legacy_worker_stream(redis_client, admin_user, monkeypatch):
    """Select the old default prefix explicitly while draining pre-upgrade failures."""
    monkeypatch.setenv("EMBEDDINGS_REDIS_DLQ_PREFIX", "embeddings:dlq")
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_STORAGE", "replacement")
    key = "embeddings:dlq:storage"
    entry_id = redis_client.run(redis_client.xadd(key, {"job_id": "legacy"}))
    client = TestClient(app)
    (item,) = client.get(f"{BASE}/dlq", params={"stage": "storage"}).json()["items"]
    assert item["entry_id"] == entry_id
    result = client.post(f"{BASE}/dlq/requeue", json={"stage": "storage", "entry_id": entry_id})
    assert result.status_code == 200
    assert redis_client.run(redis_client.xlen(key)) == 0
    assert redis_client.run(redis_client.xrange("replacement"))[0][1]["job_id"] == "legacy"
