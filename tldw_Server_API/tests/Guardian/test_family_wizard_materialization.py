from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import pytest

import tldw_Server_API.app.core.Moderation.family_wizard_materializer as materializer_module
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.Moderation.family_wizard_materializer import (
    materialize_pending_plans_for_relationship,
)


@pytest.fixture
def db(tmp_path) -> GuardianDB:
    return GuardianDB(str(tmp_path / "family_wizard_materialization.db"))


def _create_pending_plan_for_relationship(db: GuardianDB) -> dict[str, str]:
    draft_id = db.create_household_draft(owner_user_id="guardian-1", mode="family", name="Home")
    guardian_member_id = db.add_household_member_draft(
        household_draft_id=draft_id,
        role="guardian",
        display_name="Parent",
        user_id="guardian-1",
    )
    dependent_member_id = db.add_household_member_draft(
        household_draft_id=draft_id,
        role="dependent",
        display_name="Child",
        user_id="child-1",
    )

    relationship = db.create_relationship(
        guardian_user_id="guardian-1",
        dependent_user_id="child-1",
        relationship_type="parent",
    )
    relationship_draft_id = db.create_relationship_draft(
        household_draft_id=draft_id,
        guardian_member_draft_id=guardian_member_id,
        dependent_member_draft_id=dependent_member_id,
        relationship_type="parent",
    )
    db.link_relationship_draft(
        relationship_draft_id=relationship_draft_id,
        relationship_id=relationship.id,
        status=relationship.status,
    )

    plan_id = db.create_guardrail_plan_draft(
        household_draft_id=draft_id,
        dependent_user_id="child-1",
        relationship_draft_id=relationship_draft_id,
        template_id="default-child-safe",
        overrides={"category": "explicit_content", "action": "block"},
    )
    assert db.accept_relationship(relationship.id) is True

    return {
        "draft_id": draft_id,
        "relationship_id": relationship.id,
        "plan_id": plan_id,
    }


def test_acceptance_materializes_queued_plans(db: GuardianDB) -> None:
    draft_id = db.create_household_draft(owner_user_id="guardian-1", mode="family", name="Home")
    guardian_member_id = db.add_household_member_draft(
        household_draft_id=draft_id,
        role="guardian",
        display_name="Parent",
        user_id="guardian-1",
    )
    dependent_member_id = db.add_household_member_draft(
        household_draft_id=draft_id,
        role="dependent",
        display_name="Child",
        user_id="child-1",
    )

    relationship = db.create_relationship(
        guardian_user_id="guardian-1",
        dependent_user_id="child-1",
        relationship_type="parent",
    )
    relationship_draft_id = db.create_relationship_draft(
        household_draft_id=draft_id,
        guardian_member_draft_id=guardian_member_id,
        dependent_member_draft_id=dependent_member_id,
        relationship_type="parent",
    )
    db.link_relationship_draft(
        relationship_draft_id=relationship_draft_id,
        relationship_id=relationship.id,
        status=relationship.status,
    )

    plan_id = db.create_guardrail_plan_draft(
        household_draft_id=draft_id,
        dependent_user_id="child-1",
        relationship_draft_id=relationship_draft_id,
        template_id="default-child-safe",
        overrides={"category": "explicit_content", "action": "block"},
    )

    assert db.accept_relationship(relationship.id) is True
    result = materialize_pending_plans_for_relationship(
        db=db,
        relationship_id=relationship.id,
        actor_user_id="child-1",
    )

    policies = db.list_policies_for_relationship(relationship.id)
    runs = db.list_activation_runs(draft_id)
    updated_plan = db.get_guardrail_plan_draft(plan_id)

    assert result["materialized_count"] == 1
    assert len(policies) == 1
    assert updated_plan is not None
    assert updated_plan["status"] == "active"
    assert any(run["plan_draft_id"] == plan_id and run["status"] == "active" for run in runs)


def test_materializer_noops_when_no_queued_plans(db: GuardianDB) -> None:
    relationship = db.create_relationship(
        guardian_user_id="guardian-1",
        dependent_user_id="child-1",
        relationship_type="parent",
    )
    db.accept_relationship(relationship.id)

    result = materialize_pending_plans_for_relationship(
        db=db,
        relationship_id=relationship.id,
        actor_user_id="child-1",
    )

    assert result["materialized_count"] == 0
    assert result["failed_count"] == 0


def test_materializer_failure_sanitizes_persisted_and_logged_details(
    monkeypatch: pytest.MonkeyPatch,
    db: GuardianDB,
) -> None:
    ids = _create_pending_plan_for_relationship(db)

    def fail_create_policy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("materialization failed at /private/family-wizard.db")

    monkeypatch.setattr(db, "create_policy", fail_create_policy)

    messages: list[str] = []
    sink_id = materializer_module.logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        result = materialize_pending_plans_for_relationship(
            db=db,
            relationship_id=ids["relationship_id"],
            actor_user_id="child-1",
        )
    finally:
        materializer_module.logger.remove(sink_id)

    updated_plan = db.get_guardrail_plan_draft(ids["plan_id"])
    runs = db.list_activation_runs(ids["draft_id"])
    failed_run = next(run for run in runs if run["plan_draft_id"] == ids["plan_id"])
    joined_logs = "\n".join(messages)

    assert result["materialized_count"] == 0
    assert result["failed_count"] == 1
    assert updated_plan is not None
    assert updated_plan["status"] == "failed"
    assert updated_plan["failure_reason"] == "Wizard plan materialization failed"
    assert failed_run["status"] == "failed"
    assert failed_run["detail"] == "Wizard plan materialization failed"
    assert "family-wizard.db" not in joined_logs
    assert "materialization failed at" not in joined_logs


def test_concurrent_materializers_consume_one_plan_once(db: GuardianDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both workers discover the same plan on independent database connections."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]
    readers = Barrier(2)
    discover = GuardianDB.list_pending_plans_for_relationship

    def simultaneous_discovery(self: GuardianDB, relationship_id: str) -> list[dict[str, Any]]:
        plans = discover(self, relationship_id)
        assert len(plans) == 1
        readers.wait(timeout=5)
        return plans

    workers = [db, GuardianDB(db.db_path)]
    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        patch.setattr(GuardianDB, "list_pending_plans_for_relationship", simultaneous_discovery)
        pending = [
            pool.submit(materialize_pending_plans_for_relationship, worker, relationship, "child-1")
            for worker in workers
        ]
        results = [future.result(timeout=15) for future in pending]

    assert sorted(result["materialized_count"] for result in results) == [0, 1]
    assert not any(result["failed_count"] for result in results)
    (policy,) = db.list_policies_for_relationship(relationship)
    assert [pid for result in results for pid in result["policy_ids"]] == [policy.id]
    plan = db.get_guardrail_plan_draft(ids["plan_id"])
    assert plan and plan["status"] == "active" and plan["materialized_policy_id"] == policy.id
    (run,) = db.list_activation_runs(ids["draft_id"])
    assert (run["plan_draft_id"], run["status"], run["metadata"]["policy_id"]) == (
        ids["plan_id"],
        "active",
        policy.id,
    )
    (audit,) = db.get_audit_log(relationship)
    assert (audit.action, audit.policy_id) == ("wizard_plan_materialized", policy.id)


@pytest.mark.parametrize(
    "step",
    ["create_policy", "update_guardrail_plan_draft_status", "record_activation_run", "log_action"],
)
def test_failed_write_rolls_back_all_activation_side_effects(
    db: GuardianDB, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """Interrupt after the actual write to exercise rollback at each boundary."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]
    write = getattr(db, step)

    def fail_after_write(*args: Any, **kwargs: Any) -> None:
        write(*args, **kwargs)
        monkeypatch.setattr(db, step, write)
        raise RuntimeError("unpublished private detail")

    monkeypatch.setattr(db, step, fail_after_write)
    result = materialize_pending_plans_for_relationship(db, relationship, "child-1")
    assert result == {"materialized_count": 0, "failed_count": 1, "policy_ids": []}
    assert not db.list_policies_for_relationship(relationship)
    assert not db.get_audit_log(relationship)
    plan = db.get_guardrail_plan_draft(ids["plan_id"])
    assert plan and plan["status"] == "failed" and plan["materialized_policy_id"] is None
    (run,) = db.list_activation_runs(ids["draft_id"])
    assert run["status"] == "failed"
    assert run["detail"] == plan["failure_reason"] == materializer_module.MATERIALIZATION_FAILURE_DETAIL


def test_unavailable_history_leaves_queued_plan_retryable(db: GuardianDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed failure record must not strand a plan in an inconsistent state."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("private storage failure")

    with monkeypatch.context() as patch:
        patch.setattr(db, "record_activation_run", unavailable)
        result = materialize_pending_plans_for_relationship(db, relationship, "child-1")
    assert result == {"materialized_count": 0, "failed_count": 1, "policy_ids": []}
    plan = db.get_guardrail_plan_draft(ids["plan_id"])
    assert plan and plan["status"] == "queued" and plan["materialized_policy_id"] is None
    assert not db.list_policies_for_relationship(relationship)
    assert not db.list_activation_runs(ids["draft_id"])
    assert not db.get_audit_log(relationship)
    replay = materialize_pending_plans_for_relationship(db, relationship, "child-1")
    assert replay["materialized_count"] == 1
    assert len(db.list_policies_for_relationship(relationship)) == 1


def test_discovery_cannot_activate_a_reassigned_plan(db: GuardianDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relink after discovery invalidates the old relationship's claim."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]
    stale = db.list_pending_plans_for_relationship(relationship)
    other = db.create_relationship("guardian-2", "child-1", "parent")
    assert db.link_relationship_draft(stale[0]["relationship_draft_id"], other.id)
    monkeypatch.setattr(db, "list_pending_plans_for_relationship", lambda _: stale)

    result = materialize_pending_plans_for_relationship(db, relationship, "child-1")
    assert result == {"materialized_count": 0, "failed_count": 0, "policy_ids": []}
    assert not db.list_policies_for_relationship(relationship)
    assert not db.list_activation_runs(ids["draft_id"])
    plan = db.get_guardrail_plan_draft(ids["plan_id"])
    assert plan and plan["status"] == "queued"


def test_unlinked_policy_cannot_commit(db: GuardianDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero-row status update cannot count as successful publication."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]
    monkeypatch.setattr(db, "update_guardrail_plan_draft_status", lambda **_: False)
    result = materialize_pending_plans_for_relationship(db, relationship, "child-1")
    assert result == {"materialized_count": 0, "failed_count": 1, "policy_ids": []}
    assert not db.list_policies_for_relationship(relationship)
    assert not db.list_activation_runs(ids["draft_id"])
    plan = db.get_guardrail_plan_draft(ids["plan_id"])
    assert plan and plan["status"] == "queued"


def test_lost_failure_claim_does_not_count_another_workers_activation(
    db: GuardianDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second worker can consume the queue between rollback and failure recording."""
    ids = _create_pending_plan_for_relationship(db)
    relationship = ids["relationship_id"]
    other = GuardianDB(db.db_path)
    claim = db.queued_guardrail_plan
    winners: list[dict[str, Any]] = []

    def claim_after_retry(relationship_id: str, plan_id: str) -> Any:
        winners.append(materialize_pending_plans_for_relationship(other, relationship_id, "child-1"))
        return claim(relationship_id, plan_id)

    def fail_audit(**kwargs: Any) -> None:
        monkeypatch.setattr(db, "queued_guardrail_plan", claim_after_retry)
        raise RuntimeError("audit write failed")

    monkeypatch.setattr(db, "log_action", fail_audit)
    result = materialize_pending_plans_for_relationship(db, relationship, "child-1")

    (policy,) = db.list_policies_for_relationship(relationship)
    assert winners == [{"materialized_count": 1, "failed_count": 0, "policy_ids": [policy.id]}]
    assert result == {"materialized_count": 0, "failed_count": 0, "policy_ids": []}
    assert [run["status"] for run in db.list_activation_runs(ids["draft_id"])] == ["active"]
