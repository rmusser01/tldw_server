"""Dual-backend regression tests for the Workflows persistence layer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict

import pytest


pytestmark = pytest.mark.integration


def _now_iso() -> str:


    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()


def test_workflow_definition_and_run_roundtrip(workflows_dual_backend_db):


    backend_label, db = workflows_dual_backend_db

    definition_body: Dict[str, object] = {
        "name": "Sample Workflow",
        "version": 1,
        "description": "demo",
        "tags": ["demo", backend_label],
        "steps": [
            {
                "id": "step-1",
                "name": "Echo",
                "type": "prompt",
                "config": {"prompt": "Hello"},
            }
        ],
    }

    workflow_id = db.create_definition(
        tenant_id="tenant-1",
        name="Sample Workflow",
        version=1,
        owner_id="owner-1",
        visibility="private",
        description=definition_body["description"],
        tags=definition_body["tags"],
        definition=definition_body,
    )

    fetched = db.get_definition(workflow_id)
    assert fetched is not None
    assert fetched.tenant_id == "tenant-1"
    assert fetched.name == "Sample Workflow"

    definitions = db.list_definitions(tenant_id="tenant-1", owner_id="owner-1")
    assert any(d.id == workflow_id for d in definitions)

    run_id = f"run-{backend_label}"
    snapshot = {
        "name": fetched.name,
        "version": fetched.version,
        "steps": definition_body["steps"],
    }

    db.create_run(
        run_id=run_id,
        tenant_id="tenant-1",
        user_id="runner",
        inputs={"input": "value"},
        workflow_id=workflow_id,
        definition_version=fetched.version,
        definition_snapshot=snapshot,
        idempotency_key=f"idem-{backend_label}",
        session_id="session-1",
    )

    run = db.get_run(run_id)
    assert run is not None
    assert run.status == "queued"

    db.update_run_status(
        run_id,
        status="running",
        status_reason="started",
        started_at=_now_iso(),
        tokens_input=42,
    )
    db.set_cancel_requested(run_id, cancel=True)
    assert db.is_cancel_requested(run_id) is True

    db.update_run_status(
        run_id,
        status="completed",
        outputs={"foo": "bar"},
        ended_at=_now_iso(),
        duration_ms=1234,
        tokens_output=100,
        cost_usd=0.12,
    )

    # Events round-trip
    seq = db.append_event(
        tenant_id="tenant-1",
        run_id=run_id,
        event_type="run_completed",
        payload={"status": "completed"},
    )
    assert seq == 1
    events = db.get_events(run_id)
    assert events and events[0]["event_seq"] == seq

    # Step runs and artifacts
    step_run_id = f"{run_id}:step-1"
    db.create_step_run(
        step_run_id=step_run_id,
        tenant_id="tenant-1",
        run_id=run_id,
        step_id="step-1",
        name="Echo",
        step_type="prompt",
        status="running",
        inputs={"config": {"prompt": "Hello"}},
    )
    db.update_step_attempt(step_run_id=step_run_id, attempt=1)
    db.update_step_lock_and_heartbeat(
        step_run_id=step_run_id,
        locked_by="tester",
        lock_ttl_seconds=30,
    )
    db.update_step_subprocess(
        step_run_id=step_run_id,
        pid=123,
        workdir="/tmp/workdir",  # nosec B108
        stdout_path="stdout.log",
    )
    db.complete_step_run(
        step_run_id=step_run_id,
        status="succeeded",
        outputs={"response": "Hello"},
    )
    step_runs = db.list_step_runs(run_id=run_id)
    assert len(step_runs) == 1
    assert step_runs[0]["step_run_id"] == step_run_id
    assert step_runs[0]["status"] == "succeeded"
    attempt_id = db.create_step_attempt(
        tenant_id="tenant-1",
        run_id=run_id,
        step_run_id=step_run_id,
        step_id="step-1",
        attempt_number=1,
        status="running",
        metadata={"backend": backend_label},
    )
    db.complete_step_attempt(
        attempt_id=attempt_id,
        status="succeeded",
        metadata={"backend": backend_label, "result": "ok"},
    )
    attempts = db.list_step_attempts(run_id=run_id, step_id="step-1")
    assert len(attempts) == 1
    assert attempts[0]["attempt_id"] == attempt_id
    assert attempts[0]["status"] == "succeeded"
    assert attempts[0]["metadata_json"]["backend"] == backend_label

    db.add_artifact(
        artifact_id=f"artifact-{backend_label}",
        tenant_id="tenant-1",
        run_id=run_id,
        step_run_id=step_run_id,
        type="text",
        uri="s3://bucket/object",
        size_bytes=12,
        mime_type="text/plain",
        checksum_sha256="deadbeef",
        metadata={"source": backend_label},
    )

    artifacts = db.list_artifacts_for_run(run_id)
    assert artifacts and artifacts[0]["type"] == "text"
    artifact = db.get_artifact(f"artifact-{backend_label}")
    assert artifact is not None and artifact["artifact_id"] == f"artifact-{backend_label}"

    orphans = db.find_orphan_step_runs(_now_iso())
    assert isinstance(orphans, list)

    subprocesses = db.find_running_subprocesses_for_run(run_id)
    assert isinstance(subprocesses, list)

    # Cleanup flag should succeed without raising
    assert db.soft_delete_definition(workflow_id) is True


def test_step_attempt_contract_exists_on_both_backends(workflows_dual_backend_db):
    _backend_label, db = workflows_dual_backend_db

    assert callable(getattr(db, "create_step_attempt", None))
    assert callable(getattr(db, "complete_step_attempt", None))
    assert callable(getattr(db, "list_step_attempts", None))
    assert callable(getattr(db, "list_step_runs", None))


def test_cancel_running_step_runs_cancels_only_the_runs_running_rows(workflows_dual_backend_db):
    """One conditional statement: a step that finished meanwhile keeps its status and outputs (TASK-15851)."""
    backend_label, db = workflows_dual_backend_db
    run_id, other_run_id = f"run-sweep-{backend_label}", f"run-other-{backend_label}"
    for rid in (run_id, other_run_id):
        db.create_run(run_id=rid, tenant_id="tenant-1", user_id="7", inputs={}, workflow_id=None,
                      definition_version=1, definition_snapshot={"name": rid, "version": 1, "steps": []})
    for rid, step_id in ((run_id, "done"), (run_id, "live"), (other_run_id, "live")):
        db.create_step_run(step_run_id=f"{rid}:{step_id}", tenant_id="tenant-1", run_id=rid, step_id=step_id,
                           name=step_id, step_type="log", status="running")
    db.complete_step_run(step_run_id=f"{run_id}:done", status="succeeded", outputs={"logged": True})

    db.cancel_running_step_runs(run_id=run_id)

    rows = {row["step_id"]: row for row in db.list_step_runs(run_id=run_id)}
    done_outputs = rows["done"]["outputs_json"]
    done_outputs = json.loads(done_outputs) if isinstance(done_outputs, str) else done_outputs
    assert (rows["done"]["status"], done_outputs) == ("succeeded", {"logged": True})
    assert rows["live"]["status"] == "cancelled" and rows["live"]["ended_at"]
    assert [row["status"] for row in db.list_step_runs(run_id=other_run_id)] == ["running"]


def test_take_back_steps_drop_retries_and_cancel_runs_and_leave_the_store_open(
    workflows_dual_backend_db, monkeypatch, tmp_path
):
    """TASK-15683: both steps on each backend; on PostgreSQL the sweep must not close the shared pool."""
    from tldw_Server_API.app.core.AuthNZ import take_back_sweep
    from tldw_Server_API.app.core.config import settings as app_settings
    from tldw_Server_API.app.core.DB_Management.DB_Manager import create_workflows_database

    _backend_label, db = workflows_dual_backend_db
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    monkeypatch.setitem(app_settings, "USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    monkeypatch.setattr(  # a second handle on the same store, as the sweep's own opener returns
        take_back_sweep, "_open_workflows_db", lambda: create_workflows_database(db_path=db.db_path, backend=db.backend)
    )
    arranged = (("mine-running", "7", "running"), ("mine-waiting", "7", "waiting_human"), ("theirs", "8", "running"))
    for run_id, owner, status in arranged:
        db.create_run(run_id=run_id, tenant_id="default", user_id=owner, inputs={})
        db.update_run_status(run_id, status=status)
        db.enqueue_webhook_dlq(tenant_id="default", run_id=run_id, url="https://hooks.example.test/x", body={})

    assert len(db.list_webhook_dlq_due(limit=10)) == 3  # the retry worker's own read, on both backends

    cancelled = []
    dropped = take_back_sweep.drop_webhook_retries(7)
    take_back_sweep.cancel_active_workflow_runs(7, cancelled)

    # the fixture's handle reads the same store afterwards: a closed PostgreSQL pool would raise here
    assert dropped == 2 and [row["run_id"] for row in db.list_webhook_dlq_all()] == ["theirs"]
    assert sorted(item.item_id for item in cancelled) == ["mine-running", "mine-waiting"]
    assert {run_id: (db.get_run(run_id).status, db.get_run(run_id).status_reason) for run_id, _, _ in arranged} == {
        "mine-running": ("cancelled", "owner_blocked"),
        "mine-waiting": ("cancelled", "owner_blocked"),
        "theirs": ("running", None),
    }
