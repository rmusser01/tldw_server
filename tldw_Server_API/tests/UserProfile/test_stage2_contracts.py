"""Behavioral contracts for the dormant, transport-neutral Stage 2 pipeline."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
from dataclasses import FrozenInstanceError, dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = "tldw_Server_API.app.core"
UTC_TIME = datetime(2026, 11, 2, 12, tzinfo=timezone.utc)
SUBMITTED_VALUE = "submitted-secret@example.invalid"
LEGACY_DIAGNOSTICS = (
    "unknown_key",
    "unsupported_key",
    "invalid_payload",
    "invalid_action",
    "invalid_value",
    "type_mismatch",
    "enum_violation",
    "min_violation",
    "max_violation",
    "invalid_role",
    "forbidden",
    "forbidden_scope",
    "forbidden_role_escalation",
    "user_not_found",
    "membership_not_found",
    "team_not_found",
    "org_not_found",
    "profile_version_mismatch",
    "null_not_allowed",
    "invalid_email",
    "invalid_membership_payload",
    "invalid_org_id",
    "invalid_team_id",
    "invalid_team_action",
    "invalid_team_membership",
    "owner_required",
    "org_membership_required",
    "unsupported_type",
    "ambiguous_org_membership",
    "ambiguous_team_membership",
)


def test_stage2_package_exists():
    assert importlib.util.find_spec(f"{ROOT}.UserProfiles.pipeline") is not None


@pytest.fixture(scope="module")
def c():
    return importlib.import_module(f"{ROOT}.UserProfiles.pipeline.contracts")


@pytest.fixture(scope="module")
def taxonomy():
    return importlib.import_module(f"{ROOT}.UserProfiles.pipeline.error_mapping")


def test_command_copies_and_freezes_nested_values_preserving_duplicates(c):
    raw = {"nested": [1, {"sample": SUBMITTED_VALUE}], "flags": {"a", "b"}}
    updates = [("preferences.test", raw), ("preferences.test", None)]
    command = c.ProfileUpdateCommand(actor_user_id=1, target_user_id=2, updates=updates)
    raw["nested"].append("later")
    updates.clear()
    assert command.updates == (
        ("preferences.test", {"nested": (1, {"sample": SUBMITTED_VALUE}), "flags": frozenset({"a", "b"})}),
        ("preferences.test", None),
    )
    with pytest.raises(TypeError):
        command.updates[0][1]["nested"][1]["sample"] = "changed"
    with pytest.raises(FrozenInstanceError):
        command.dry_run = True
    assert SUBMITTED_VALUE not in repr(command)


def test_command_has_no_transport_or_connection_fields(c):
    names = {item.name for item in fields(c.ProfileUpdateCommand)}
    assert names == {
        "actor_user_id",
        "target_user_id",
        "updates",
        "roles",
        "dry_run",
        "expected_version",
        "active_org_id",
        "active_team_id",
        "current_password",
    }
    command = c.ProfileUpdateCommand(
        actor_user_id=1,
        target_user_id=2,
        updates=(),
        roles=[" ADMIN ", "admin", "USER"],
        current_password=SUBMITTED_VALUE,
    )
    assert command.roles == ("admin", "user")
    assert SUBMITTED_VALUE not in repr(command)


@dataclass(frozen=True)
class ShallowFrozen:
    values: list


@pytest.mark.parametrize("value", [bytearray(b"secret"), object(), ShallowFrozen([]), {1: "value"}])
def test_unsupported_objects_are_rejected_without_exposing_them(c, value):
    with pytest.raises((TypeError, ValueError)) as error:
        c.ProfileUpdateCommand(actor_user_id=1, target_user_id=2, updates=(("key", value),))
    assert "secret" not in str(error.value)


def test_cycles_are_rejected_without_recursion_error(c):
    value = []
    value.append(value)
    with pytest.raises(ValueError, match="payload"):
        c.ProfileUpdateCommand(actor_user_id=1, target_user_id=2, updates=(("key", value),))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_payloads_are_rejected(c, value):
    with pytest.raises(ValueError):
        c.freeze_value(value)


@settings(max_examples=40, deadline=None)
@given(
    st.recursive(
        st.none() | st.booleans() | st.integers() | st.text(),
        lambda child: st.lists(child, max_size=4) | st.dictionaries(st.text(), child, max_size=4),
        max_leaves=12,
    )
)
def test_recursive_freezing_is_idempotent_and_contains_no_mutable_containers(c, value):
    frozen = c.freeze_value(value)
    assert c.freeze_value(frozen) == frozen

    def check(item):
        assert type(item) not in (dict, list, set, bytearray)
        if isinstance(item, MappingProxyType):
            for nested in item.values():
                check(nested)
        elif isinstance(item, (tuple, frozenset)):
            for nested in item:
                check(nested)

    check(frozen)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_user_id": 0},
        {"actor_user_id": True},
        {"active_org_id": -1},
        {"roles": [object()]},
        {"dry_run": 1},
        {"updates": [("key",)]},
    ],
)
def test_command_rejects_invalid_identifiers_and_shapes(c, kwargs):
    values = {"actor_user_id": 1, "target_user_id": 2, "updates": ()}
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        c.ProfileUpdateCommand(**values)


def test_snapshot_is_minimum_data_detached_and_hidden_from_repr(c):
    roles = {4: " ADMIN "}
    snapshot = c.MembershipSnapshot(
        target_org_roles=roles,
        target_team_roles={5: "member"},
        target_team_orgs={5: 4},
        actor_org_roles={4: "owner"},
        actor_team_roles={5: "lead"},
    )
    roles.clear()
    assert snapshot.target_org_roles == {4: "admin"}
    with pytest.raises(TypeError):
        snapshot.actor_team_roles[5] = "admin"
    assert repr(snapshot) == "MembershipSnapshot()"
    context = c.ExecutionContext(
        actor_user_id=1,
        target_user_id=2,
        roles=["ADMIN"],
        membership_snapshot=snapshot,
    )
    assert "MembershipSnapshot" not in repr(context)
    assert {item.name for item in fields(snapshot)} == {
        "target_org_roles",
        "target_team_roles",
        "target_team_orgs",
        "actor_org_roles",
        "actor_team_roles",
    }
    assert {item.name for item in fields(context)} == {
        "actor_user_id",
        "target_user_id",
        "roles",
        "active_org_id",
        "active_team_id",
        "membership_snapshot",
    }
    with pytest.raises(FrozenInstanceError):
        context.target_user_id = 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"actor_org_roles": {True: "admin"}},
        {"target_team_roles": {1: "invented"}},
        {"target_team_orgs": {1: 0}},
        {"actor_team_roles": {1: []}},
    ],
)
def test_snapshot_rejects_non_identifier_or_role_data(c, kwargs):
    with pytest.raises((TypeError, ValueError)):
        c.MembershipSnapshot(**kwargs)


def test_execution_state_canonicalizes_identifiers_and_normalizes_floors(c):
    offset_time = UTC_TIME.astimezone(timezone(timedelta(hours=5)))
    state = c.ExecutionState(
        affected_user_ids=[4, 2, 4],
        version_floors=[
            c.ExecutionVersionFloor(user_id=4, version_floor=offset_time),
            c.ExecutionVersionFloor(user_id=2, version_floor=UTC_TIME),
        ],
    )
    assert state.affected_user_ids == (2, 4)
    assert tuple(floor.user_id for floor in state.version_floors) == (2, 4)
    assert state.floor_for(4) == UTC_TIME
    assert state.floor_for(4).tzinfo is timezone.utc
    assert state.floor_for(9) is None
    assert c.ExecutionState().floor_for(2) is None
    assert {item.name for item in fields(state)} == {"affected_user_ids", "version_floors"}
    with pytest.raises(FrozenInstanceError):
        state.version_floors[0].user_id = 3


@pytest.mark.parametrize("ids,floor_ids", [((1,), ()), ((), (1,)), ((1,), (1, 1)), ((0,), (0,)), ((True,), (1,))])
def test_execution_state_requires_exactly_one_floor_per_positive_affected_user(c, ids, floor_ids):
    with pytest.raises((TypeError, ValueError)):
        c.ExecutionState(
            affected_user_ids=ids,
            version_floors=tuple(c.ExecutionVersionFloor(user_id=i, version_floor=UTC_TIME) for i in floor_ids),
        )


def test_naive_floor_is_rejected(c):
    with pytest.raises(ValueError):
        c.ExecutionVersionFloor(user_id=1, version_floor=datetime(2026, 1, 1))


def test_lockout_configuration_and_exact_set_mutation(c):
    config = c.LockoutConfiguration(lockout_threshold=5, lockout_duration_minutes=30)
    mutation = c.AccountLockStateMutation(
        key="identity.is_locked",
        ordinal=0,
        locked=True,
        failed_attempts=config.lockout_threshold,
        locked_until=UTC_TIME,
    )
    assert mutation.locked_until == UTC_TIME
    assert (
        c.AccountLockStateMutation(
            key="identity.is_locked",
            ordinal=0,
            locked=False,
            failed_attempts=0,
            locked_until=None,
        ).failed_attempts
        == 0
    )
    with pytest.raises(FrozenInstanceError):
        config.lockout_threshold = 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"locked": True, "failed_attempts": 0, "locked_until": UTC_TIME},
        {"locked": True, "failed_attempts": 1, "locked_until": None},
        {"locked": False, "failed_attempts": 1, "locked_until": None},
        {"locked": False, "failed_attempts": 0, "locked_until": UTC_TIME},
    ],
)
def test_lock_state_cannot_describe_increment_or_inconsistent_unlock(c, kwargs):
    with pytest.raises(ValueError):
        c.AccountLockStateMutation(key="identity.is_locked", ordinal=0, **kwargs)


@pytest.mark.parametrize("field,value", [("lockout_threshold", 0), ("lockout_duration_minutes", -1)])
def test_lockout_configuration_is_resolved_and_positive(c, field, value):
    with pytest.raises(ValueError):
        c.LockoutConfiguration(**{"lockout_threshold": 5, "lockout_duration_minutes": 30, field: value})


def variants(c):
    return (
        c.UserFieldMutation(key="identity.email", ordinal=0, column="email", value=SUBMITTED_VALUE),
        c.TouchUserVersionMutation(),
        c.AccountLockStateMutation(
            key="identity.is_locked",
            ordinal=1,
            locked=False,
            failed_attempts=0,
            locked_until=None,
        ),
        c.OverrideUpsertMutation(key="preferences.test", ordinal=2, value={"nested": [SUBMITTED_VALUE]}),
        c.OverrideDeleteMutation(key="limits.storage_quota_mb", ordinal=3),
        c.OrgRoleMutation(key="memberships.orgs.role", ordinal=4, org_id=4, role="admin"),
        c.TeamRoleMutation(key="memberships.teams.role", ordinal=5, team_id=5, role="lead"),
        c.TeamMembershipMutation(
            key="memberships.teams.member",
            ordinal=6,
            team_id=5,
            action="add",
            role="member",
        ),
    )


def test_variants_have_fixed_unique_discriminators_and_no_open_operations(c):
    mutations = variants(c)
    assert set(get_args(c.Mutation)) == {type(item) for item in mutations}
    assert len({item.kind for item in mutations}) == len(mutations)
    for item in mutations:
        assert SUBMITTED_VALUE not in repr(item)
        assert not ({"operation", "payload"} & {f.name for f in fields(item)})
        with pytest.raises(FrozenInstanceError):
            item.kind = "invented"
        with pytest.raises((TypeError, ValueError)):
            replace(item, kind="invented")


@pytest.mark.parametrize("column,value", [("storage_quota_mb", 10), ("email", []), ("is_active", 1)])
def test_user_field_mutations_are_whitelisted_and_normalized(c, column, value):
    with pytest.raises((TypeError, ValueError)):
        c.UserFieldMutation(key="identity.email", ordinal=0, column=column, value=value)


@pytest.mark.parametrize("action,role", [("toggle", None), ("add", None), ("remove", "member")])
def test_team_membership_has_closed_action_and_role_shape(c, action, role):
    with pytest.raises(ValueError):
        c.TeamMembershipMutation(key="memberships.teams.member", ordinal=0, team_id=1, action=action, role=role)


def test_effect_uses_the_canonical_frozen_leaf_and_ordered_duplicate_changes(c):
    leaf_module = importlib.import_module(f"{ROOT}.Evaluations.rate_limit_config_models")
    change = leaf_module.EvaluationLimitChange
    assert c.EvaluationLimitChange is change
    changes = [change(field="evaluations_per_day", value=10), change(field="evaluations_per_day", value=20)]
    effect = c.SetEvaluationLimits(user_id=2, changes=changes)
    changes.clear()
    assert tuple(item.value for item in effect.changes) == (10, 20)
    assert effect.required is True
    assert c.InvalidateStorageQuotaCache(user_id=2).required is False
    assert set(get_args(c.Effect)) == {c.SetEvaluationLimits, c.InvalidateStorageQuotaCache}
    assert "value=" not in repr(effect)
    with pytest.raises(FrozenInstanceError):
        effect.changes[0].value = 1


@pytest.mark.parametrize(
    "field,value", [("tier", 1), ("unknown", 1), ("evaluations_per_day", True), ("burst_size", -1)]
)
def test_evaluation_limit_leaf_rejects_unvalidated_fields_or_values(c, field, value):
    with pytest.raises(ValueError):
        c.EvaluationLimitChange(field=field, value=value)


def test_plan_retains_normalized_data_only_and_ordered_duplicates(c):
    context = c.ExecutionContext(actor_user_id=1, target_user_id=2)
    mutations = [
        c.OverrideUpsertMutation(key="preferences.test", ordinal=0, value=[SUBMITTED_VALUE]),
        c.OverrideDeleteMutation(key="preferences.test", ordinal=1),
        c.TouchUserVersionMutation(),
    ]
    plan = c.PlanAccepted(context=context, accepted_keys=["preferences.test", "preferences.test"], mutations=mutations)
    mutations.clear()
    assert plan.accepted_keys == ("preferences.test", "preferences.test")
    assert len(plan.mutations) == 3
    assert not hasattr(plan, "command")
    assert SUBMITTED_VALUE not in repr(plan)
    assert c.ExecutionState().affected_user_ids == ()  # Executor no-op does not erase the planned touch.
    assert type(plan.mutations[-1]) is c.TouchUserVersionMutation
    assert set(get_args(c.PlanDecision)) == {c.PlanAccepted, c.PlanRejected}


@pytest.mark.parametrize(
    "case", ["missing", "double", "not_final", "empty_touch", "empty_effect", "wrong_key", "unknown"]
)
def test_plan_enforces_touch_and_empty_plan_invariants(c, case):
    mutation = c.OverrideDeleteMutation(key="preferences.test", ordinal=0)
    touch = c.TouchUserVersionMutation()
    mutations = {
        "missing": (mutation,),
        "double": (mutation, touch, touch),
        "not_final": (touch, mutation),
        "empty_touch": (touch,),
        "empty_effect": (),
        "wrong_key": (mutation, touch),
        "unknown": (object(), touch),
    }[case]
    keys = () if case.startswith("empty") else ("other" if case == "wrong_key" else "preferences.test",)
    with pytest.raises((TypeError, ValueError)):
        c.PlanAccepted(
            context=c.ExecutionContext(actor_user_id=1, target_user_id=2),
            mutations=mutations,
            accepted_keys=keys,
            effects=(c.InvalidateStorageQuotaCache(user_id=2),) if case == "empty_effect" else (),
        )


def test_empty_plan_is_valid_and_has_no_touch(c):
    plan = c.PlanAccepted(context=c.ExecutionContext(actor_user_id=None, target_user_id=2))
    assert plan.mutations == plan.effects == plan.accepted_keys == ()


def test_rejected_plan_preserves_diagnostic_order_not_taxonomy_order(c, taxonomy):
    rejected = (
        c.ProfileRejection(key=SUBMITTED_VALUE, ordinal=0, code=taxonomy.ProfileErrorCode.INVALID_VALUE),
        c.ProfileRejection(key="identity.email", ordinal=2, code=taxonomy.ProfileErrorCode.FORBIDDEN_KEY),
    )
    plan = c.PlanRejected(accepted_keys=["preferences.test"], rejections=list(rejected))
    assert plan.rejections == rejected
    assert plan.failure_code is taxonomy.ProfileFailureCode.FORBIDDEN
    assert SUBMITTED_VALUE not in repr(plan)
    with pytest.raises(ValueError):
        c.PlanRejected()


def test_domain_outcomes_and_codes_have_stable_values(taxonomy):
    assert {item.value for item in taxonomy.ProfileOutcome} == {
        "success",
        "dry_run_accepted",
        "plan_rejected",
        "version_conflict",
        "concurrency_conflict",
        "database_busy",
        "required_effect_failed",
        "execution_failed",
    }
    assert {item.value for item in taxonomy.ProfileFailureCode} == {
        "profile_update_unknown_key",
        "profile_update_invalid",
        "profile_update_forbidden",
        "profile_update_not_found",
        "profile_version_mismatch",
        "account_locked",
        "email_change_requires_admin",
        "current_password_required",
        "current_password_invalid",
        "email_recently_released",
        "profile_update_concurrency_conflict",
        "database_busy",
        "profile_update_dependency_unavailable",
        "profile_update_execution_failed",
    }


def test_taxonomy_precedence_is_exhaustive_and_independent_of_input_order(taxonomy):
    precedence = taxonomy.PLANNER_CODE_PRECEDENCE
    assert tuple(code.value for code in precedence) == (
        "user_not_found",
        "forbidden",
        "forbidden_scope",
        "forbidden_role_escalation",
        "org_membership_required",
        "unknown_key",
        "unsupported_key",
        "unsupported_type",
        "team_not_found",
        "org_not_found",
        "profile_version_mismatch",
        "invalid_payload",
        "invalid_action",
        "membership_not_found",
        "invalid_value",
        "type_mismatch",
        "enum_violation",
        "min_violation",
        "max_violation",
        "invalid_role",
        "null_not_allowed",
        "invalid_email",
        "invalid_membership_payload",
        "invalid_org_id",
        "invalid_team_id",
        "invalid_team_action",
        "invalid_team_membership",
        "owner_required",
        "ambiguous_org_membership",
        "ambiguous_team_membership",
    )
    assert len(precedence) == len(set(precedence)) == len(taxonomy.ProfileErrorCode)
    for index, higher in enumerate(precedence):
        for lower in precedence[index:]:
            expected = taxonomy.failure_code_for(higher)
            assert taxonomy.classify_profile_rejections([lower, higher]) is expected
            assert taxonomy.classify_profile_rejections([higher, lower]) is expected
    assert taxonomy.classify_profile_rejections([]) is None
    assert (
        taxonomy.failure_code_for(taxonomy.ProfileErrorCode.MEMBERSHIP_NOT_FOUND)
        is taxonomy.ProfileFailureCode.NOT_FOUND
    )


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("team_not_found", "profile_update_not_found"),
        ("org_not_found", "profile_update_not_found"),
        ("user_not_found", "profile_update_not_found"),
        ("membership_not_found", "profile_update_not_found"),
        ("profile_version_mismatch", "profile_version_mismatch"),
        ("forbidden", "profile_update_forbidden"),
        ("forbidden_scope", "profile_update_forbidden"),
        ("forbidden_role_escalation", "profile_update_forbidden"),
        ("unknown_key", "profile_update_unknown_key"),
        ("unsupported_key", "profile_update_unknown_key"),
        ("invalid_payload", "profile_update_invalid"),
        ("invalid_action", "profile_update_invalid"),
        ("invalid_value", "profile_update_invalid"),
        ("type_mismatch", "profile_update_invalid"),
        ("enum_violation", "profile_update_invalid"),
        ("min_violation", "profile_update_invalid"),
        ("max_violation", "profile_update_invalid"),
        ("invalid_role", "profile_update_invalid"),
        ("null_not_allowed", "profile_update_invalid"),
        ("invalid_email", "profile_update_invalid"),
        ("invalid_membership_payload", "profile_update_invalid"),
        ("invalid_org_id", "profile_update_invalid"),
        ("invalid_team_id", "profile_update_invalid"),
        ("invalid_team_action", "profile_update_invalid"),
        ("invalid_team_membership", "profile_update_invalid"),
        ("owner_required", "profile_update_invalid"),
        ("org_membership_required", "profile_update_forbidden"),
        ("unsupported_type", "profile_update_unknown_key"),
        ("ambiguous_org_membership", "profile_update_invalid"),
        ("ambiguous_team_membership", "profile_update_invalid"),
    ],
)
def test_each_domain_reason_maps_to_the_binding_failure_class(taxonomy, reason, expected):
    assert taxonomy.failure_code_for(taxonomy.ProfileErrorCode(reason)).value == expected


def test_result_separates_accepted_and_committed_keys_and_bounds_retry(c, taxonomy):
    outcome, code = taxonomy.ProfileOutcome, taxonomy.ProfileFailureCode
    result = c.ProfileCommandResult(
        outcome=outcome.DRY_RUN_ACCEPTED,
        profile_version=UTC_TIME,
        accepted_keys=["key", "key"],
    )
    assert result.accepted_keys == ("key", "key")
    assert result.applied_keys == ()
    success = c.ProfileCommandResult(
        outcome=outcome.SUCCESS,
        profile_version=UTC_TIME,
        accepted_keys=["key", "key"],
        applied_keys=["key", "key"],
    )
    assert success.applied_keys == success.accepted_keys
    busy = c.ProfileCommandResult(
        outcome=outcome.DATABASE_BUSY,
        failure_code=code.DATABASE_BUSY,
        retry_after_seconds=10**9,
    )
    assert busy.retry_after_seconds == 10**9
    assert {item.name for item in fields(result)} == {
        "outcome",
        "profile_version",
        "accepted_keys",
        "applied_keys",
        "rejections",
        "failure_code",
        "retry_after_seconds",
        "email_change",
    }


def test_email_receipt_is_private_and_requires_confirmed_email_apply(c, taxonomy):
    receipt = c.EmailChangeReceipt(previous_email="old@example.com", new_email="new@example.com")
    result = c.ProfileCommandResult(
        outcome=taxonomy.ProfileOutcome.SUCCESS,
        accepted_keys=("identity.email",),
        applied_keys=("identity.email",),
        email_change=receipt,
    )

    assert result.email_change is receipt
    assert "example.com" not in repr(receipt)
    assert "example.com" not in repr(result)
    with pytest.raises(ValueError, match="Invalid profile email change receipt"):
        c.ProfileCommandResult(
            outcome=taxonomy.ProfileOutcome.DRY_RUN_ACCEPTED,
            accepted_keys=("identity.email",),
            email_change=receipt,
        )


@pytest.mark.parametrize(
    "case",
    [
        "rolled_back",
        "dry_applied",
        "success_mismatch",
        "failure_without_code",
        "success_code",
        "bad_retry",
        "wrong_code",
    ],
)
def test_result_rejects_inconsistent_success_and_failure_states(c, taxonomy, case):
    outcome, code = taxonomy.ProfileOutcome, taxonomy.ProfileFailureCode
    kwargs = {
        "rolled_back": {"outcome": outcome.EXECUTION_FAILED, "failure_code": code.INVALID, "applied_keys": ("key",)},
        "dry_applied": {"outcome": outcome.DRY_RUN_ACCEPTED, "accepted_keys": ("key",), "applied_keys": ("key",)},
        "success_mismatch": {"outcome": outcome.SUCCESS, "accepted_keys": ("key",)},
        "failure_without_code": {"outcome": outcome.EXECUTION_FAILED},
        "success_code": {"outcome": outcome.SUCCESS, "failure_code": code.INVALID},
        "bad_retry": {"outcome": outcome.DATABASE_BUSY, "failure_code": code.DATABASE_BUSY, "retry_after_seconds": -1},
        "wrong_code": {"outcome": outcome.VERSION_CONFLICT, "failure_code": code.DATABASE_BUSY},
    }[case]
    with pytest.raises(ValueError):
        c.ProfileCommandResult(**kwargs)


def test_domain_modules_have_no_transport_or_live_pipeline_dependencies(c, taxonomy):
    for module in (c, taxonomy, importlib.import_module(f"{ROOT}.Evaluations.rate_limit_config_models")):
        tree = ast.parse(Path(module.__file__).read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        assert not any(
            part in name
            for name in imports
            for part in ("fastapi", "starlette", "UserProfiles.contracts", "update_service", "user_rate_limiter")
        )


def test_review_i1_diagnostics_round_trip_without_raw_command_or_values(c, taxonomy):
    rejections = tuple(
        c.ProfileRejection(key="identity.email", ordinal=index, code=taxonomy.ProfileErrorCode(reason))
        for index, reason in enumerate(LEGACY_DIAGNOSTICS)
    )
    plan = c.PlanRejected(rejections=rejections)
    result = c.ProfileCommandResult(
        outcome=taxonomy.ProfileOutcome.PLAN_REJECTED,
        failure_code=plan.failure_code,
        rejections=plan.rejections,
    )
    assert tuple(item.code.value for item in result.rejections) == LEGACY_DIAGNOSTICS
    assert tuple(item.ordinal for item in result.rejections) == tuple(range(len(LEGACY_DIAGNOSTICS)))
    assert tuple(item.key for item in result.rejections) == ("identity.email",) * len(LEGACY_DIAGNOSTICS)
    assert {item.name for item in fields(rejections[0])} == {"key", "ordinal", "code"}
    assert {reason.value for reason in taxonomy.ProfileErrorCode} == set(LEGACY_DIAGNOSTICS)
    with pytest.raises(ValueError, match="Invalid profile domain code") as error:
        taxonomy.ProfileErrorCode(SUBMITTED_VALUE)
    assert SUBMITTED_VALUE not in str(error.value)


@pytest.mark.parametrize(
    "reasons,expected",
    [
        (("team_not_found", "forbidden_scope"), "profile_update_forbidden"),
        (("org_not_found", "unknown_key"), "profile_update_unknown_key"),
        (("user_not_found", "forbidden_scope", "unknown_key"), "profile_update_not_found"),
        (("team_not_found", "org_membership_required"), "profile_update_forbidden"),
        (("org_not_found", "unsupported_type"), "profile_update_unknown_key"),
        (("invalid_payload", "profile_version_mismatch"), "profile_version_mismatch"),
        (("org_not_found", "profile_version_mismatch"), "profile_update_not_found"),
        (("invalid_email", "null_not_allowed"), "profile_update_invalid"),
    ],
)
def test_review_i2_active_buckets_and_fallback_precedence(taxonomy, reasons, expected):
    codes = [taxonomy.ProfileErrorCode(reason) for reason in reasons]
    assert taxonomy.classify_profile_rejections(codes).value == expected
    assert taxonomy.classify_profile_rejections(reversed(codes)).value == expected


def test_review_i2_all_nonexception_reason_pairs_match_active_legacy_classifier(taxonomy):
    legacy = importlib.import_module(f"{ROOT}.UserProfiles.error_mapping")
    reasons = [reason for reason in LEGACY_DIAGNOSTICS if reason not in {"owner_required", "membership_not_found"}]
    for first in reasons:
        for second in reasons:
            skipped = [{"key": "duplicate", "message": reason} for reason in (first, second)]
            expected = legacy.classify_legacy_profile_update_skips(skipped).error_code
            codes = [taxonomy.ProfileErrorCode(reason) for reason in (first, second)]
            assert taxonomy.classify_profile_rejections(codes).value == expected, (first, second)
    assert taxonomy.classify_profile_rejections([]) is None


@pytest.mark.parametrize(
    "reason,legacy_expected,new_expected",
    [
        ("membership_not_found", "profile_update_invalid", "profile_update_not_found"),
        ("owner_required", "profile_update_forbidden", "profile_update_invalid"),
        ("org_membership_required", "profile_update_forbidden", "profile_update_forbidden"),
    ],
)
def test_review_i2_binding_parity_exceptions_are_explicit_and_bulk_is_unchanged(
    taxonomy,
    reason,
    legacy_expected,
    new_expected,
):
    legacy = importlib.import_module(f"{ROOT}.UserProfiles.error_mapping")
    assert (
        legacy.classify_legacy_profile_update_skips([{"key": "key", "message": reason}]).error_code == legacy_expected
    )
    assert taxonomy.failure_code_for(taxonomy.ProfileErrorCode(reason)).value == new_expected
    assert taxonomy.classify_profile_rejections([taxonomy.ProfileErrorCode(reason)]).value == new_expected


@pytest.mark.parametrize(
    "reasons,expected",
    [
        (("owner_required", "unknown_key"), "profile_update_unknown_key"),
        (("owner_required", "org_membership_required"), "profile_update_forbidden"),
        (("membership_not_found", "forbidden_scope"), "profile_update_forbidden"),
        (("membership_not_found", "unknown_key"), "profile_update_unknown_key"),
        (("membership_not_found", "invalid_payload"), "profile_update_invalid"),
        (("membership_not_found", "owner_required"), "profile_update_not_found"),
    ],
)
def test_review_i2_parity_exceptions_keep_normal_mixed_bucket_order(taxonomy, reasons, expected):
    codes = [taxonomy.ProfileErrorCode(reason) for reason in reasons]
    assert taxonomy.classify_profile_rejections(codes).value == expected
    assert taxonomy.classify_profile_rejections(reversed(codes)).value == expected


@pytest.mark.parametrize("key", ["", "   ", "\t\r\n"])
def test_review_i3_schema_admitted_blank_keys_reach_ordered_unknown_diagnostics(c, taxonomy, key):
    schema = importlib.import_module("tldw_Server_API.app.api.v1.schemas.user_profile_schemas")
    request = schema.UserProfileUpdateRequest.model_validate_json(
        json.dumps(
            {
                "updates": [{"key": key, "value": SUBMITTED_VALUE}, {"key": key, "value": None}],
            }
        )
    )
    command = c.ProfileUpdateCommand(
        actor_user_id=1,
        target_user_id=2,
        updates=[(entry.key, entry.value) for entry in request.updates],
    )
    plan = c.PlanRejected(
        rejections=tuple(
            c.ProfileRejection(key=entry[0], ordinal=index, code=taxonomy.ProfileErrorCode.UNKNOWN_KEY)
            for index, entry in enumerate(command.updates)
        )
    )
    assert tuple(item.key for item in plan.rejections) == (key, key)
    assert plan.failure_code is taxonomy.ProfileFailureCode.UNKNOWN_KEY
    assert SUBMITTED_VALUE not in repr(command)
    with pytest.raises(ValueError):
        c.OverrideDeleteMutation(key=key, ordinal=0)


@pytest.mark.parametrize("depth", [101, 150, 190])
def test_review_i3_schema_admitted_deep_json_can_reach_normal_planner_rejections(c, taxonomy, depth):
    schema = importlib.import_module("tldw_Server_API.app.api.v1.schemas.user_profile_schemas")
    payload = "[" * depth + json.dumps(SUBMITTED_VALUE) + "]" * depth
    request = schema.UserProfileUpdateRequest.model_validate_json(
        '{"updates":[{"key":"unknown","value":' + payload + "}]}"
    )
    command = c.ProfileUpdateCommand(
        actor_user_id=1,
        target_user_id=2,
        updates=[(entry.key, entry.value) for entry in request.updates],
    )
    value = command.updates[0][1]
    for _ in range(depth):
        assert type(value) is tuple
        value = value[0]
    assert value == SUBMITTED_VALUE
    codes = [taxonomy.ProfileErrorCode.UNKNOWN_KEY, taxonomy.ProfileErrorCode.FORBIDDEN_KEY]
    assert taxonomy.classify_profile_rejections(codes) is taxonomy.ProfileFailureCode.FORBIDDEN


def test_review_i3_freezing_has_no_replacement_recursion_ceiling(c):
    value = SUBMITTED_VALUE
    for _ in range(2000):
        value = [value]
    frozen = c.freeze_value(value)
    for _ in range(2000):
        assert type(frozen) is tuple
        frozen = frozen[0]
    assert frozen == SUBMITTED_VALUE


def test_review_i3_shared_containers_are_detached_but_real_cycles_rejected(c):
    shared = {"sample": [SUBMITTED_VALUE]}
    frozen = c.freeze_value([shared, shared])
    shared["sample"].clear()
    assert frozen == ({"sample": (SUBMITTED_VALUE,)}, {"sample": (SUBMITTED_VALUE,)})
    cyclic = {"child": []}
    cyclic["child"].append(cyclic)
    with pytest.raises(ValueError, match="Cyclic profile payload"):
        c.freeze_value(cyclic)
