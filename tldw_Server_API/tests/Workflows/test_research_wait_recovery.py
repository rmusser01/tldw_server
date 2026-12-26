"""Durable research notification recovery through independent workflow connections."""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management import Workflows_DB
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows import research_wait_bridge as bridge
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine
from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler


@pytest.fixture
def stores(workflows_dual_backend_db, request):
    kind, db = workflows_dual_backend_db
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if kind == "postgres"
        else None
    )
    peer = WorkflowsDatabase(db.db_path, backend=backend)
    try:
        yield db, peer
    finally:
        peer.close()


def seed(
    db, *, run="workflow", generation="old", checkpoint="approval", user="1", tenant="tenant", research="research"
):
    payload = {"reason": "research_checkpoint", "run_id": research, "research_checkpoint_id": checkpoint}
    if db.get_run(run) is None:
        db.create_run(
            run_id=run,
            tenant_id=tenant,
            user_id=user,
            inputs={},
            workflow_id=None,
            definition_version=1,
            definition_snapshot={"steps": [{"id": "wait", "type": "log", "config": {}}]},
        )
    db.update_run_status(run, status="waiting_human", outputs=payload)
    db.create_step_run(
        step_run_id=run + generation, tenant_id=tenant, run_id=run, step_id="wait", name="wait", step_type="log"
    )
    db.complete_step_run(step_run_id=run + generation, status="waiting_human", outputs=payload)
    db.upsert_research_wait_link(
        wait_id=run + generation,
        tenant_id=tenant,
        workflow_run_id=run,
        step_id="wait",
        research_run_id=research,
        checkpoint_id=checkpoint,
        checkpoint_type="sources_review",
        wait_status="waiting",
        wait_payload=payload,
        active_poll_seconds=0.0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("abandoned", ["source_commit", "claim", "admission", "dispatch"])
async def test_restart_and_repeat_recover_one_continuation(stores, monkeypatch, tmp_path, abandoned):
    db, peer = stores
    source = ResearchSessionsDB(tmp_path / "research.db")
    session = source.create_session(
        owner_user_id="1",
        query="fixture",
        source_policy="web",
        autonomy_mode="supervised",
        limits_json={},
        phase="awaiting_source_review",
        status="waiting_human",
    )
    checkpoint = source.create_checkpoint(session_id=session.id, checkpoint_type="sources_review", proposed_payload={})
    source.resolve_checkpoint(checkpoint.id, resolution="approved")
    seed(db, research=session.id, checkpoint=checkpoint.id)
    seed(db, run="unrelated", user="2", research=session.id, checkpoint=checkpoint.id)
    monkeypatch.setattr(ResearchSessionsDB, "for_user", lambda owner: source)
    monkeypatch.setattr(bridge, "_build_workflows_db", lambda: WorkflowsDatabase(db.db_path, backend=db.backend))
    scheduler = object.__new__(_WFRecurringScheduler)
    scheduler._research_wait_cursor = None
    effects = []

    async def adapter(self, kind, config, context, last, run, **kwargs):
        effects.append((run.run_id, context["user_id"]))
        return {"ok": True}

    monkeypatch.setattr(WorkflowEngine, "_run_step_adapter", adapter)
    if abandoned != "source_commit":
        claimed = db.claim_research_waits_for_resume(
            research_run_id=session.id, checkpoint_id=checkpoint.id, owner_user_id="1"
        )
        assert [row["workflow_run_id"] for row in claimed] == ["workflow"]
    if abandoned in {"admission", "dispatch"}:
        step_run_id = db.reserve_research_wait_step(claimed[0])
        assert step_run_id
        if abandoned == "dispatch":

            async def interrupt(*args, **kwargs):
                raise asyncio.CancelledError

            with monkeypatch.context() as patch:
                patch.setattr(WorkflowEngine, "_continue_run_impl", interrupt)
                with pytest.raises(asyncio.CancelledError):
                    await bridge._schedule_resume(engine=WorkflowEngine(peer), link=claimed[0], step_run_id=step_run_id)
        assert db.get_latest_step_run(run_id="workflow", step_id="wait")["status"] == "queued"
        assert db.list_step_attempts(run_id="workflow") == []
    from apscheduler.schedulers.base import STATE_PAUSED

    scheduler._aps = Mock(state=STATE_PAUSED)
    scheduler._core_scheduler = Mock(leader_election=Mock(acquire_leadership=AsyncMock(return_value=True)))
    scheduler._load_all = AsyncMock()
    assert await scheduler._refresh_cron_owner()
    await scheduler._recover_research_waits()
    await asyncio.gather(*list(bridge._background_deliveries))
    assert (
        await bridge.resume_workflows_waiting_on_research_checkpoint(
            research_run_id=session.id, checkpoint_id=checkpoint.id, owner_user_id="1", tenant_id="tenant", db=peer
        )
        == 0
    )
    assert effects == [("workflow", "1")]
    assert peer.get_run("workflow").status == "succeeded"
    assert peer.get_research_wait_link(workflow_run_id="workflow", step_id="wait")["wait_status"] == "resumed"
    assert peer.get_research_wait_link(workflow_run_id="unrelated", step_id="wait")["wait_status"] == "waiting"
    assert [a["status"] for a in peer.list_step_attempts(run_id="workflow")] == ["succeeded"]
    assert len(peer.list_step_runs(run_id="workflow")) == 2
    assert peer.list_pending_research_waits() == []


@pytest.fixture
def coarse_clock(monkeypatch):
    """Windows clocks can stand still for 16 ms, longer than it takes to park, reserve and park again."""
    frozen = datetime.now(timezone.utc)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen

    monkeypatch.setattr(Workflows_DB, "datetime", FrozenClock)


@pytest.mark.usefixtures("coarse_clock")
def test_reserved_step_starts_when_it_shares_a_clock_tick_with_the_parked_one(stores):
    """The continuation is the latest step however the two ids sort."""
    db, peer = stores
    seed(db)
    (claim,) = db.claim_research_waits_for_resume(research_run_id="research", checkpoint_id="approval")
    reserved = db.reserve_research_wait_step(claim)
    assert peer.get_latest_step_run(run_id="workflow", step_id="wait")["step_run_id"] == reserved
    assert peer.reserve_research_wait_step(claim) == reserved
    assert peer.start_reserved_research_wait_step(claim, reserved)


@pytest.mark.usefixtures("coarse_clock")
@pytest.mark.parametrize("outcome", ["cancel", "replace"])
def test_stale_reserved_step_cannot_consume_new_wait(stores, outcome):
    db, peer = stores
    seed(db)
    (claim,) = db.claim_research_waits_for_resume(research_run_id="research", checkpoint_id="approval")
    reserved = db.reserve_research_wait_step(claim)
    if outcome == "cancel":
        WorkflowEngine(peer).cancel("workflow")
    else:
        seed(peer, generation="new", checkpoint="approval-2")
        (newer,) = peer.claim_research_waits_for_resume(research_run_id="research", checkpoint_id="approval-2")
        assert peer.reserve_research_wait_step(newer)
    assert not db.start_reserved_research_wait_step(claim, reserved)
    assert not db.reserve_research_wait_step(claim)
    row = db.get_research_wait_link(workflow_run_id="workflow", step_id="wait")
    assert row["wait_status"] == ("cancelled" if outcome == "cancel" else "resuming")
    if outcome == "replace":
        assert row["checkpoint_id"] == "approval-2"
        assert row["resumed_at"] is None
    assert (
        next(s for s in db.list_step_runs(run_id="workflow") if s["step_run_id"] == reserved)["status"] == "cancelled"
    )


@pytest.mark.asyncio
async def test_notification_matches_owner_and_tenant_before_admission(stores, monkeypatch):
    db, peer = stores
    seed(db)
    seed(db, run="other-tenant", tenant="elsewhere")
    seed(db, run="other-user", user="2")
    effects = []

    async def adapter(self, kind, config, context, last, run, **kwargs):
        effects.append((run.run_id, context["tenant_id"], context["user_id"]))
        return {}

    monkeypatch.setattr(WorkflowEngine, "_run_step_adapter", adapter)
    assert (
        await bridge.resume_workflows_waiting_on_research_checkpoint(
            research_run_id="research", checkpoint_id="approval", owner_user_id="1", tenant_id="tenant", db=peer
        )
        == 1
    )
    assert effects == [("workflow", "tenant", "1")]
    for run in ["other-tenant", "other-user"]:
        assert db.get_research_wait_link(workflow_run_id=run, step_id="wait")["wait_status"] == "waiting"


@pytest.mark.asyncio
async def test_recovery_rotates_past_unresolved_checkpoints(stores, tmp_path, monkeypatch):
    db, peer = stores
    source = ResearchSessionsDB(tmp_path / "research.db")
    session = source.create_session(
        owner_user_id="1",
        query="fixture",
        source_policy="web",
        autonomy_mode="supervised",
        limits_json={},
        phase="awaiting_source_review",
        status="waiting_human",
    )
    pending = source.create_checkpoint(session_id=session.id, checkpoint_type="sources_review", proposed_payload={})
    approved = source.create_checkpoint(session_id=session.id, checkpoint_type="sources_review", proposed_payload={})
    source.resolve_checkpoint(approved.id, resolution="patched")
    for idx in range(50):
        seed(db, run=f"pending-{idx:02}", research=session.id, checkpoint=pending.id)
    seed(db, run="target", research=session.id, checkpoint=approved.id)
    db.upsert_research_wait_link(
        wait_id="targetold",
        tenant_id="tenant",
        workflow_run_id="target",
        step_id="wait",
        research_run_id=session.id,
        checkpoint_id=approved.id,
        checkpoint_type="",
        wait_status="waiting",
        wait_payload={},
        active_poll_seconds=0,
    )
    monkeypatch.setattr(ResearchSessionsDB, "for_user", lambda owner: source)
    monkeypatch.setattr(bridge, "_build_workflows_db", lambda: WorkflowsDatabase(db.db_path, backend=db.backend))
    seen = []

    async def adapter(self, kind, config, context, last, run, **kwargs):
        seen.append(run.run_id)
        return {}

    monkeypatch.setattr(WorkflowEngine, "_run_step_adapter", adapter)
    cursor = await bridge.schedule_research_wait_recovery()
    assert cursor == "pending-49old"
    await asyncio.gather(*list(bridge._background_deliveries))
    assert seen == []
    assert await bridge.schedule_research_wait_recovery(cursor) is None
    await asyncio.gather(*list(bridge._background_deliveries))
    assert seen == ["target"]
    assert peer.get_run("pending-00").status == "waiting_human"


@pytest.mark.parametrize("historical", [True, False])
def test_old_notification_during_replacement_parking(stores, historical):
    db, peer = stores
    seed(db)
    if historical:
        db.upsert_research_wait_link(
            wait_id="historical-link",
            tenant_id="tenant",
            workflow_run_id="workflow",
            step_id="wait",
            research_run_id="research",
            checkpoint_id="approval",
            checkpoint_type="sources_review",
            wait_status="waiting",
            wait_payload={},
            active_poll_seconds=0,
        )
    (old,) = db.claim_research_waits_for_resume(research_run_id="research", checkpoint_id="approval")
    # New-format links distinguish even a second visit to the same checkpoint.
    replacement = "another" if historical else "approval"
    # Sorts after the parked "workflowold" step when a coarse clock gives both the same start time.
    replacement_id = "workflowreplacement"
    peer.create_step_run(
        step_run_id=replacement_id,
        tenant_id="tenant",
        run_id="workflow",
        step_id="wait",
        name="wait",
        step_type="log",
    )
    peer.complete_step_run(
        step_run_id=replacement_id,
        status="waiting_human",
        outputs={"reason": "research_checkpoint", "run_id": "research", "research_checkpoint_id": replacement},
    )
    assert db.reserve_research_wait_step(old) is None
    assert len(db.list_step_runs(run_id="workflow")) == 2


@pytest.mark.asyncio
async def test_cancellation_after_engine_acceptance_closes_first_attempt(stores, monkeypatch):
    db, peer = stores
    seed(db)
    begin = db.start_reserved_research_wait_step

    def cancel_after_start(*args, **kwargs):
        attempt_id = begin(*args, **kwargs)
        assert attempt_id
        WorkflowEngine(peer).cancel("workflow")
        return attempt_id

    monkeypatch.setattr(db, "start_reserved_research_wait_step", cancel_after_start)
    adapter = AsyncMock()
    monkeypatch.setattr(WorkflowEngine, "_run_step_adapter", adapter)
    await bridge.resume_workflows_waiting_on_research_checkpoint(
        research_run_id="research", checkpoint_id="approval", owner_user_id="1", tenant_id="tenant", db=db
    )
    adapter.assert_not_awaited()
    assert peer.get_run("workflow").status == "cancelled"
    assert [a["status"] for a in peer.list_step_attempts(run_id="workflow")] == ["cancelled"]
    assert peer.get_latest_step_run(run_id="workflow", step_id="wait")["status"] == "cancelled"
