"""
Materialization helpers for Family Guardrails Wizard queued plans.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB

MATERIALIZATION_FAILURE_DETAIL = "Wizard plan materialization failed"


def _activate_plan(db: GuardianDB, relationship_id: str, plan_id: str, actor_user_id: str) -> str | None:
    """Return a committed policy ID or skip a plan already handled by another worker."""
    with db.queued_guardrail_plan(relationship_id, plan_id) as claim:
        if claim is None:
            return None
        connection, plan = claim
        overrides = plan["overrides"] or {}
        policy = db.create_policy(
            connection=connection,
            relationship_id=relationship_id,
            policy_type=overrides.get("policy_type", "block"),
            category=overrides.get("category", ""),
            pattern=overrides.get("pattern", ""),
            pattern_type=overrides.get("pattern_type", "literal"),
            action=overrides.get("action", "block"),
            phase=overrides.get("phase", "both"),
            severity=overrides.get("severity", "warning"),
            notify_guardian=overrides.get("notify_guardian", True),
            notify_context=overrides.get("notify_context", "topic_only"),
            message_to_dependent=overrides.get("message_to_dependent"),
            enabled=overrides.get("enabled", True),
            metadata={"source": "family_wizard", "template_id": plan.get("template_id")},
        )
        if not db.update_guardrail_plan_draft_status(
            connection=connection,
            plan_draft_id=plan["id"],
            status="active",
            materialized_policy_id=policy.id,
        ):
            raise RuntimeError("Guardrail plan link was not updated")
        db.record_activation_run(
            connection=connection,
            household_draft_id=plan["household_draft_id"],
            relationship_id=relationship_id,
            dependent_user_id=plan["dependent_user_id"],
            plan_draft_id=plan["id"],
            status="active",
            detail="Queued wizard plan materialized after acceptance",
            metadata={"actor_user_id": actor_user_id, "policy_id": policy.id},
        )
        db.log_action(
            connection=connection,
            relationship_id=relationship_id,
            actor_user_id=actor_user_id,
            action="wizard_plan_materialized",
            target_user_id=plan["dependent_user_id"],
            policy_id=policy.id,
            detail=f"plan_draft_id={plan['id']}",
        )
        return policy.id


def _record_failure(db: GuardianDB, relationship_id: str, plan_id: str, actor_user_id: str) -> bool:
    """Return whether this worker recorded a failure for the rolled-back plan."""
    with db.queued_guardrail_plan(relationship_id, plan_id) as claim:
        if claim is None:
            return False
        connection, plan = claim
        if not db.update_guardrail_plan_draft_status(
            connection=connection,
            plan_draft_id=plan["id"],
            status="failed",
            failure_reason=MATERIALIZATION_FAILURE_DETAIL,
        ):
            raise RuntimeError("Guardrail plan link was not updated")
        db.record_activation_run(
            connection=connection,
            household_draft_id=plan["household_draft_id"],
            relationship_id=relationship_id,
            dependent_user_id=plan["dependent_user_id"],
            plan_draft_id=plan["id"],
            status="failed",
            detail=MATERIALIZATION_FAILURE_DETAIL,
            metadata={"actor_user_id": actor_user_id},
        )
    return True


def materialize_pending_plans_for_relationship(
    db: GuardianDB,
    relationship_id: str,
    actor_user_id: str,
) -> dict[str, Any]:
    """Materialize queued wizard plans into supervised policies for one relationship."""
    failed_count = 0
    policy_ids: list[str] = []

    for plan in db.list_pending_plans_for_relationship(relationship_id):
        plan_id = plan["id"]
        try:
            policy_id = _activate_plan(db, relationship_id, plan_id, actor_user_id)
        except Exception:
            logger.error(
                "Failed to materialize wizard plan {} for relationship {}",
                plan_id,
                relationship_id,
            )
            try:
                if not _record_failure(db, relationship_id, plan_id, actor_user_id):
                    # Another worker already handled the plan after rollback.
                    continue
            except Exception:
                # A damaged history store must leave the plan queued for a retry.
                logger.error("Failed to record wizard plan failure for plan {}", plan_id)
            failed_count += 1
        else:
            if policy_id is not None:
                policy_ids.append(policy_id)

    return {
        "materialized_count": len(policy_ids),
        "failed_count": failed_count,
        "policy_ids": policy_ids,
    }
