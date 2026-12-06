"""Horizon 3 (H3.3) tests for Async Subagent Fleet Orchestration and Supervisor Mailbox (A12-A14)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import (
    get_or_create_session_event_bus,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
    get_acp_interactive_control_hub,
)
from tldw_Server_API.app.core.Agent_Orchestration.fleet_supervisor_service import (
    FleetPolicyError,
    FleetSupervisorService,
)
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB


@pytest.mark.asyncio
async def test_fleet_concurrent_spawn_cancel_isolation_consent_and_single_delivery_mailbox(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=9, db_dir=str(orch_dir))
    svc = FleetSupervisorService(user_id=9, orchestration_db=orch_db)
    parent_id = "acp_parent_fleet_1"

    # Spawn 2 concurrent children within concurrency cap = 2 and shared budget = 1000
    c1 = svc.spawn_child(
        parent_session_id=parent_id,
        label="Research child",
        budget_tokens=400,
        max_concurrent_children=2,
        shared_fleet_budget=1000,
    )
    c2 = svc.spawn_child(
        parent_session_id=parent_id,
        label="Code child",
        budget_tokens=400,
        max_concurrent_children=2,
        shared_fleet_budget=1000,
    )
    assert c1["status"] == "running"
    assert c2["status"] == "running"
    assert c1["consent_scope"] == "child_isolated"

    # Third concurrent child rejected by concurrency limit (429)
    with pytest.raises(FleetPolicyError) as conc_exc:
        svc.spawn_child(
            parent_session_id=parent_id,
            label="Overflow child",
            max_concurrent_children=2,
        )
    assert conc_exc.value.code == "fleet_concurrency_limit"
    assert conc_exc.value.status_code == 429

    # Parent session grant MUST NOT authorize child decision (A12 consent isolation)
    with pytest.raises(FleetPolicyError) as consent_exc:
        svc.verify_decision_scope(
            parent_session_id=parent_id,
            child_id=c1["child_id"],
            grantor_session_id=parent_id,
        )
    assert consent_exc.value.code == "child_consent_isolated"
    assert consent_exc.value.status_code == 403

    # Child's own session grant succeeds
    ok = svc.verify_decision_scope(
        parent_session_id=parent_id,
        child_id=c1["child_id"],
        grantor_session_id=c1["child_session_id"],
    )
    assert ok["allowed"] is True

    # Steer child 2 queues exclusively onto child 2's session
    steered = svc.steer_child(
        parent_session_id=parent_id,
        child_id=c2["child_id"],
        content="Focus on unit tests first",
        mode="steer",
    )
    assert steered["child_session_id"] == c2["child_session_id"]
    hub = get_acp_interactive_control_hub()
    assert len(hub.list_directives(c2["child_session_id"])) >= 1
    assert len(hub.list_directives(c1["child_session_id"])) == 0

    # Cancel child 1 leaves child 2 running untouched (A13)
    cancelled, mbx_cancel, created_cancel = svc.cancel_child(
        parent_session_id=parent_id,
        child_id=c1["child_id"],
        reason="user_cancelled_child_1",
    )
    assert cancelled["status"] == "cancelled"
    assert created_cancel is True
    assert mbx_cancel["event_type"] == "child_cancelled"

    listing = svc.list_children(parent_session_id=parent_id)
    by_id = {c["child_id"]: c for c in listing["children"]}
    assert by_id[c1["child_id"]]["status"] == "cancelled"
    assert by_id[c2["child_id"]]["status"] == "running"
    assert listing["running_count"] == 1

    # Child 2 outlives detached parent -> completes, delivers ONCE to mailbox & SessionEventBus!
    bus = get_or_create_session_event_bus(parent_id)
    sub_q = bus.subscribe("fleet-test-consumer")
    try:
        completed_1, mbx_1, created_1 = svc.complete_child(
            parent_session_id=parent_id,
            child_id=c2["child_id"],
            status="completed",
            result_summary="All unit tests passed",
            used_tokens=250,
        )
        assert completed_1["status"] == "completed"
        assert created_1 is True
        seq = await svc.publish_supervisor_wake(parent_session_id=parent_id, mailbox_entry=mbx_1)
        assert seq > 0

        event = sub_q.get_nowait()
        assert event.payload.get("type") == "supervisor_wake"
        assert event.payload.get("child_id") == c2["child_id"]

        # Duplicate completion call MUST NOT create a second mailbox entry (single-delivery guarantee!)
        _, mbx_dup, created_dup = svc.complete_child(
            parent_session_id=parent_id,
            child_id=c2["child_id"],
            status="completed",
            result_summary="All unit tests passed",
            used_tokens=250,
        )
        assert created_dup is False
        assert mbx_dup["id"] == mbx_1["id"]
    finally:
        bus.unsubscribe("fleet-test-consumer")

    # Ack mailbox entry
    pending = svc.list_mailbox(parent_session_id=parent_id, include_acked=False)
    assert any(m["id"] == mbx_1["id"] for m in pending)
    acked = svc.ack_mailbox(parent_session_id=parent_id, message_id=mbx_1["id"])
    assert acked["acked"] is True
    pending_after = svc.list_mailbox(parent_session_id=parent_id, include_acked=False)
    assert all(m["id"] != mbx_1["id"] for m in pending_after)

    # Shared budget enforcement on new spawn after usage
    with pytest.raises(FleetPolicyError) as budget_exc:
        svc.spawn_child(
            parent_session_id=parent_id,
            label="Over budget child",
            budget_tokens=900,
            shared_fleet_budget=1000,
        )
    assert budget_exc.value.code == "fleet_budget_exceeded"
    orch_db.close()


@pytest.mark.asyncio
async def test_fleet_spawn_429_cleans_up_orphaned_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from types import SimpleNamespace

    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_ep
    from tldw_Server_API.app.core.Agent_Orchestration import db_factory as orch_db_factory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Workspaces.subagent_worktree_service import SubagentWorktreeService

    repo_dir = tmp_path / "fleet_repo"
    repo_dir.mkdir()
    for args in (
        ["init"],
        ["config", "user.email", "fleet@example.com"],
        ["config", "user.name", "Fleet Test"],
    ):
        subprocess.run(["git", *args], cwd=str(repo_dir), check=True, capture_output=True)
    (repo_dir / "README.md").write_text("fleet\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)

    orch_dir = tmp_path / "orch_429"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha_429.db"), client_id="test_client")
    ws = chacha_db.workspace_store.upsert_workspace("ws-fleet-429", "Fleet 429")
    chacha_db.workspace_store.upsert_workspace_primary_root(
        ws["id"],
        {
            "root_id": "root-fleet",
            "backend": "host_local",
            "absolute_root": str(repo_dir),
            "display_name": "fleet_repo",
            "root_state": "ready",
        },
    )

    monkeypatch.setattr(orch_db_factory, "get_orchestration_db", lambda _uid: orch_db)
    fake_user = SimpleNamespace(id=7, id_int=7, username="tester")

    # Fill max_concurrent_children=1 first without worktree
    first = await orch_ep.spawn_fleet_child(
        parent_session_id="acp-parent-429",
        payload=orch_ep.FleetSpawnChildRequest(
            label="First child",
            max_concurrent_children=1,
            use_worktree=False,
        ),
        user=fake_user,
        canonical_db=chacha_db,
    )
    assert first["child"]["status"] == "running"

    # Second spawn requests a worktree but hits 429 fleet concurrency cap -> worktree MUST be cleaned up!
    with pytest.raises(HTTPException) as cap_exc:
        await orch_ep.spawn_fleet_child(
            parent_session_id="acp-parent-429",
            payload=orch_ep.FleetSpawnChildRequest(
                label="Over-cap worktree child",
                max_concurrent_children=1,
                use_worktree=True,
                workspace_id=ws["id"],
            ),
            user=fake_user,
            canonical_db=chacha_db,
        )
    assert cap_exc.value.status_code == 429
    assert cap_exc.value.detail["code"] == "fleet_concurrency_limit"

    wt_svc = SubagentWorktreeService(user_id=7, orchestration_db=orch_db)
    worktrees = wt_svc.list_worktrees(workspace_id=ws["id"])
    assert len(worktrees) == 1
    assert worktrees[0]["status"] == "discarded"
    assert not Path(worktrees[0]["worktree_path"]).exists()
    branches = subprocess.run(
        ["git", "branch", "--list"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "tldw-subagent/" not in branches

    orch_db.close()
    chacha_db.close_connection()
