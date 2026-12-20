"""Checkpoint HTTP retries must reconcile the exact accepted Research decision."""

import asyncio
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import research_runs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Research import service as research_service
from tldw_Server_API.app.core.Research.phase_dispatch import new_phase_dispatch
from tldw_Server_API.app.core.Research.phase_jobs import dispatch_pending_phase

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def approval(tmp_path, monkeypatch, request):
    """Exercise the actual router, artifact store, SQLite decisions and Jobs admission."""
    backend = getattr(request, "param", "sqlite")
    if backend == "postgres":
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        jobs = JobManager(backend=backend, db_url=dsn)
    else:
        jobs = JobManager(tmp_path / "jobs.db", backend=backend)
    db = ResearchSessionsDB(tmp_path / "research.db")
    run = db.create_session(
        owner_user_id="1",
        query="Rowan",
        source_policy="local_only",
        autonomy_mode="checkpointed",
        limits_json={},
        phase="awaiting_plan_review",
        status="waiting_human",
    )
    checkpoint = db.create_checkpoint(
        session_id=run.id, checkpoint_type="plan_review", proposed_payload={"query": "Rowan"}
    )
    app = FastAPI()
    app.include_router(research_runs.router)
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[research_runs.get_research_service] = lambda: research_service.ResearchService(
        research_db_path=db.db_path, outputs_dir=tmp_path / "outputs", job_manager=jobs
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workflows.research_wait_bridge.resume_workflows_waiting_on_research_checkpoint", AsyncMock()
    )
    url = f"/research/runs/{run.id}/checkpoints/{checkpoint.id}/patch-and-approve"
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    )
    return client, url, db, jobs, checkpoint


def _canonical_rows(db, jobs, checkpoint):
    run = db.get_session(checkpoint.session_id)
    return (
        run,
        db.get_checkpoint(checkpoint.id),
        db.list_artifacts(run.id),
        db.list_run_events_after(owner_user_id="1", session_id=run.id, after_id=0),
        jobs.list_jobs(domain="research", owner_user_id="1"),
    )


@pytest.mark.parametrize("patch", [{}, {"focus_areas": ["history"], "constraints": ["local"]}])
async def test_same_checkpoint_decision_replays_and_conflicting_edit_is_explicit(approval, patch):
    client, url, db, jobs, checkpoint = approval
    async with client:
        first = await client.post(url, json={"patch_payload": patch})
        assert first.status_code == 200, first.text
        before = _canonical_rows(db, jobs, checkpoint)
        replay = await client.post(url, json={"patch_payload": dict(reversed(patch.items()))})
        assert replay.status_code == 200 and replay.json() == first.json()
        conflict = await client.post(url, json={"patch_payload": {"focus_areas": ["other"]}})
        assert (conflict.status_code, conflict.json()["detail"]) == (409, "checkpoint_decision_conflict")
        assert _canonical_rows(db, jobs, checkpoint) == before


async def test_changed_json_value_type_is_a_different_decision(approval):
    client, url, db, jobs, checkpoint = approval
    async with client:
        accepted = await client.post(url, json={"patch_payload": {"stop_criteria": {"min_sources": 1}}})
        assert accepted.status_code == 200, accepted.text
        before = _canonical_rows(db, jobs, checkpoint)
        changed = await client.post(url, json={"patch_payload": {"stop_criteria": {"min_sources": True}}})
        assert (changed.status_code, changed.json()["detail"]) == (409, "checkpoint_decision_conflict")
        assert _canonical_rows(db, jobs, checkpoint) == before


@pytest.mark.parametrize("same", [False, True])
async def test_two_independent_http_approvals_choose_one_decision(approval, monkeypatch, same):
    client, url, db, jobs, checkpoint = approval
    arrived = Barrier(2, timeout=10)
    apply_patch = research_service.apply_checkpoint_patch

    def synchronize_pending_read(**kwargs):
        result = apply_patch(**kwargs)
        arrived.wait()
        return result

    monkeypatch.setattr(research_service, "apply_checkpoint_patch", synchronize_pending_read)
    patches = [{"focus_areas": ["first"]}, {"focus_areas": ["first" if same else "second"]}]
    async with client:
        replies = await asyncio.gather(*(client.post(url, json={"patch_payload": patch}) for patch in patches))
    assert sorted(reply.status_code for reply in replies) == ([200, 200] if same else [200, 409])
    accepted = next(i for i, reply in enumerate(replies) if reply.status_code == 200)
    run, decision, artifacts, events, admitted = _canonical_rows(db, jobs, checkpoint)
    assert decision.user_patch_payload == patches[accepted]
    assert len(artifacts) == len(admitted) == 1
    assert [event.event_type for event in events].count("checkpoint") == 1
    assert [event.event_type for event in events].count("artifact") == 1
    assert {reply.json()["active_job_id"] for reply in replies if reply.status_code == 200} == {run.active_job_id}
    assert run.active_job_id == str(admitted[0]["id"])


@pytest.mark.parametrize("approval", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("admitted_before_failure", [False, True])
async def test_approval_post_recovers_its_committed_dispatch(approval, monkeypatch, admitted_before_failure):
    client, url, db, jobs, checkpoint = approval
    create = jobs.create_job

    def interrupt_publication(**kwargs):
        if admitted_before_failure:
            create(**kwargs)
        raise RuntimeError("interrupted Jobs publication")

    async with client:
        with monkeypatch.context() as fault:
            fault.setattr(jobs, "create_job", interrupt_publication)
            assert (await client.post(url, json={})).status_code == 500
        run, decision, artifacts, events, admitted = _canonical_rows(db, jobs, checkpoint)
        assert run.active_job_id is None and decision.status == "resolved" and len(artifacts) == 1
        assert len(admitted) == int(admitted_before_failure)
        conflict = await client.post(url, json={"patch_payload": {"focus_areas": ["other"]}})
        assert conflict.status_code == 409 and _canonical_rows(db, jobs, checkpoint) == (
            run,
            decision,
            artifacts,
            events,
            admitted,
        )
        replay = await client.post(url, json={})
        assert replay.status_code == 200, replay.text
        bound, saved, manifest, after_events, canonical = _canonical_rows(db, jobs, checkpoint)
        assert bound.phase_dispatch_json["dispatch_id"] == run.phase_dispatch_json["dispatch_id"]
        assert saved == decision and manifest == artifacts and len(canonical) == 1
        assert bound.active_job_id == replay.json()["active_job_id"] == str(canonical[0]["id"])
        assert after_events[: len(events)] == events
        assert [event.event_type for event in after_events[len(events) :]] == ["status"]


async def test_original_approval_returns_current_state_when_its_job_has_already_advanced(approval, monkeypatch):
    client, url, db, jobs, checkpoint = approval
    write = research_service.ResearchArtifactStore.write_json

    def advance_while_approval_is_returning(store, **kwargs):
        artifact = write(store, **kwargs)
        bound = dispatch_pending_phase(jobs, db, db.get_session(checkpoint.session_id))
        successor = new_phase_dispatch(
            "synthesizing",
            authorization="continuation",
            checkpoint_id=checkpoint.id,
            predecessor_job_uuid=bound.phase_dispatch_json["job_uuid"],
        )
        db.compare_and_set_phase(
            bound,
            phase="synthesizing",
            status="queued",
            control_state="running",
            active_job_id=None,
            phase_dispatch_json=successor,
        )
        return artifact

    monkeypatch.setattr(research_service.ResearchArtifactStore, "write_json", advance_while_approval_is_returning)
    async with client:
        result = await client.post(url, json={})
        assert result.status_code == 200, result.text
        assert (result.json()["phase"], result.json()["active_job_id"]) == ("synthesizing", None)
        assert [job["payload"]["phase"] for job in jobs.list_jobs(domain="research", owner_user_id="1")] == [
            "collecting"
        ]


@pytest.mark.parametrize("later", ["next_checkpoint", "continuation", "completed"])
async def test_old_checkpoint_cannot_rewind_later_state(approval, later):
    client, url, db, jobs, checkpoint = approval
    async with client:
        assert (await client.post(url, json={})).status_code == 200
        if later == "next_checkpoint":
            db.update_phase(
                checkpoint.session_id, phase="awaiting_source_review", status="waiting_human", active_job_id=None
            )
            db.create_checkpoint(
                session_id=checkpoint.session_id, checkpoint_type="sources_review", proposed_payload={}
            )
        elif later == "continuation":
            current = db.get_session(checkpoint.session_id)
            successor = new_phase_dispatch("collecting", authorization="continuation", checkpoint_id=checkpoint.id)
            db.compare_and_set_phase(
                current,
                phase="collecting",
                status="queued",
                control_state="running",
                active_job_id=None,
                phase_dispatch_json=successor,
            )
        else:
            db.update_phase(checkpoint.session_id, phase="completed", status="completed", active_job_id=None)
        before = _canonical_rows(db, jobs, checkpoint)
        for patch in ({}, {"focus_areas": ["other"]}):
            stale = await client.post(url, json={"patch_payload": patch})
            assert (stale.status_code, stale.json()["detail"]) == (409, "checkpoint_approval_not_allowed")
        assert _canonical_rows(db, jobs, checkpoint) == before
