"""Literal caller-policy controls for the dormant atomic-cutover adapters."""

from __future__ import annotations

import ast
import inspect
from dataclasses import FrozenInstanceError, fields, is_dataclass
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.UserProfiles import response_mappers as mappers
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    ProfileCommandResult,
    ProfileRejection,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileErrorCode as Error,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileFailureCode as Failure,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileOutcome as Outcome,
)

pytestmark = pytest.mark.unit
VERSION = datetime(2026, 7, 25, tzinfo=timezone.utc)


def _legacy_error(decision):
    """Project adapter-facing fields into the existing JSON error shape."""
    return {
        "error_code": decision.error_code,
        "detail": decision.detail,
        "errors": [dict(item) for item in decision.skipped],
    }


# Each row independently pins status, top-level classification and public text.
REJECTIONS = [
    (Error.UNKNOWN_KEY, Failure.UNKNOWN_KEY, 400, "One or more keys are not recognized"),
    (Error.UNSUPPORTED_KEY, Failure.UNKNOWN_KEY, 400, "One or more keys are not recognized"),
    (Error.UNSUPPORTED_TYPE, Failure.UNKNOWN_KEY, 400, "One or more keys are not recognized"),
    (Error.INVALID_PAYLOAD, Failure.INVALID, 400, "Invalid profile update payload"),
    (Error.INVALID_ACTION, Failure.INVALID, 400, "Invalid profile update action"),
    (Error.INVALID_VALUE, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.TYPE_MISMATCH, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.ENUM_VIOLATION, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.MIN_VIOLATION, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.MAX_VIOLATION, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_ROLE, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.FORBIDDEN_KEY, Failure.FORBIDDEN, 403, "Caller cannot edit one or more fields"),
    (Error.FORBIDDEN_SCOPE, Failure.FORBIDDEN, 403, "Caller cannot edit one or more fields"),
    (Error.FORBIDDEN_ROLE_ESCALATION, Failure.FORBIDDEN, 403, "Caller cannot edit one or more fields"),
    (Error.ORG_MEMBERSHIP_REQUIRED, Failure.FORBIDDEN, 403, "Caller cannot edit one or more fields"),
    (Error.TARGET_NOT_FOUND, Failure.NOT_FOUND, 404, "Target user not found"),
    (Error.MEMBERSHIP_NOT_FOUND, Failure.NOT_FOUND, 404, "Target resource not found"),
    (Error.TEAM_NOT_FOUND, Failure.NOT_FOUND, 404, "Target resource not found"),
    (Error.ORG_NOT_FOUND, Failure.NOT_FOUND, 404, "Target resource not found"),
    (Error.VERSION_MISMATCH, Failure.VERSION_MISMATCH, 409, "profile_version_mismatch"),
    (Error.NULL_NOT_ALLOWED, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_EMAIL, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_MEMBERSHIP_PAYLOAD, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_ORG_ID, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_TEAM_ID, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_TEAM_ACTION, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.INVALID_TEAM_MEMBERSHIP, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.OWNER_REQUIRED, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.AMBIGUOUS_ORG_MEMBERSHIP, Failure.INVALID, 422, "One or more updates failed validation"),
    (Error.AMBIGUOUS_TEAM_MEMBERSHIP, Failure.INVALID, 422, "One or more updates failed validation"),
]


@pytest.mark.parametrize("outcome", [Outcome.PLAN_REJECTED, Outcome.EXECUTION_FAILED])
@pytest.mark.parametrize("reason,failure,status,detail", REJECTIONS)
def test_rejection_matrix_preserves_literal_caller_contracts(outcome, reason, failure, status, detail):
    result = ProfileCommandResult(
        outcome=outcome,
        accepted_keys=("preferences.ui.theme",),
        rejections=(ProfileRejection(key="identity.email", ordinal=3, code=reason),),
        failure_code=failure,
    )
    expected = {
        "error_code": failure.value,
        "detail": detail,
        "errors": [{"key": "identity.email", "message": reason.value}],
    }
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update):
        decision = mapper(result)
        assert type(decision) is mappers.LegacyUpdateDecision
        assert decision.status_code == status
        assert _legacy_error(decision) == expected
        assert decision.applied == ()
        assert decision.retry_after_seconds is None
        assert decision.use_global_error_handler is False
    v2 = mappers.map_v2_self_update(result)
    assert type(v2) is mappers.V2UpdateDecision
    assert v2.status_code == status
    assert v2.detail == {**expected, "errors": tuple(expected["errors"])}
    assert v2.applied == ()
    assert v2.retry_after_seconds is None
    assert v2.use_global_error_handler is False
    assert mappers.map_chatbooks_restore(result).accepted is False
    deprecated = mappers.map_deprecated_email_update(result)
    assert deprecated.status_code == (404 if reason is Error.TARGET_NOT_FOUND else 500)
    assert deprecated.detail == ("User not found" if reason is Error.TARGET_NOT_FOUND else "Failed to update profile")
    assert deprecated.apply_deprecation_headers is False
    assert deprecated.retry_after_seconds is None


@pytest.mark.parametrize("keys", [(), ("identity.email", "identity.email", "preferences.ui.theme")])
@pytest.mark.parametrize("outcome", [Outcome.SUCCESS, Outcome.DRY_RUN_ACCEPTED])
def test_success_and_dry_run_use_only_the_correct_keys(keys, outcome):
    result = ProfileCommandResult(
        outcome=outcome,
        profile_version=VERSION,
        accepted_keys=keys,
        applied_keys=keys if outcome is Outcome.SUCCESS else (),
    )
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update):
        decision = mapper(result)
        assert decision.status_code == 200
        assert decision.profile_version == VERSION
        assert decision.applied == keys
        assert decision.skipped == ()
        assert decision.error_code is None
        assert decision.detail is None
        assert decision.use_global_error_handler is False
        assert decision.retry_after_seconds is None
    v2 = mappers.map_v2_self_update(result)
    assert v2.status_code == 200
    assert v2.profile_version == VERSION
    assert v2.applied == keys
    assert v2.detail is None
    assert v2.use_global_error_handler is False
    assert v2.retry_after_seconds is None
    chatbooks = mappers.map_chatbooks_restore(result)
    assert type(chatbooks) is mappers.ChatbooksRestoreDecision
    assert chatbooks.accepted is (outcome is Outcome.SUCCESS)
    deprecated = mappers.map_deprecated_email_update(result)
    assert type(deprecated) is mappers.DeprecatedEmailDecision
    assert deprecated.status_code == (200 if outcome is Outcome.SUCCESS else 500)
    assert deprecated.detail == (None if outcome is Outcome.SUCCESS else "Failed to update profile")
    assert deprecated.apply_deprecation_headers is (outcome is Outcome.SUCCESS)
    assert deprecated.retry_after_seconds is None


def test_v2_dry_run_exposes_accepted_duplicates_without_marking_domain_applied():
    result = ProfileCommandResult(
        outcome=Outcome.DRY_RUN_ACCEPTED,
        profile_version=VERSION,
        accepted_keys=("preferences.ui.theme", "preferences.ui.theme"),
    )
    decision = mappers.map_v2_self_update(result)
    assert decision.status_code == 200
    assert decision.profile_version == VERSION
    assert decision.applied == ("preferences.ui.theme", "preferences.ui.theme")
    assert result.applied_keys == ()
    assert result.accepted_keys == ("preferences.ui.theme", "preferences.ui.theme")
    assert result.outcome is Outcome.DRY_RUN_ACCEPTED


@pytest.mark.parametrize(
    "outcome,failure,status,code,detail,errors",
    [
        (
            Outcome.VERSION_CONFLICT,
            Failure.VERSION_MISMATCH,
            409,
            "profile_version_mismatch",
            "profile_version_mismatch",
            ({"key": "profile_version", "message": "mismatch"},),
        ),
        (
            Outcome.CONCURRENCY_CONFLICT,
            Failure.CONCURRENCY_CONFLICT,
            409,
            "profile_update_concurrency_conflict",
            "Profile update conflicted",
            (),
        ),
        (
            Outcome.REQUIRED_EFFECT_FAILED,
            Failure.REQUIRED_EFFECT_FAILED,
            503,
            "profile_update_dependency_unavailable",
            "Profile update dependency is unavailable",
            (),
        ),
    ],
)
def test_fixed_failure_outcomes_never_report_accepted_keys(outcome, failure, status, code, detail, errors):
    result = ProfileCommandResult(
        outcome=outcome,
        failure_code=failure,
        accepted_keys=("identity.email",),
        profile_version=VERSION,
    )
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update):
        decision = mapper(result)
        assert decision.status_code == status
        assert _legacy_error(decision) == {"error_code": code, "detail": detail, "errors": list(errors)}
        assert decision.applied == ()
        assert decision.use_global_error_handler is False
    v2 = mappers.map_v2_self_update(result)
    assert v2.status_code == status
    assert v2.detail == {"error_code": code, "detail": detail, "errors": errors}
    assert v2.applied == ()
    assert mappers.map_chatbooks_restore(result).accepted is False
    deprecated = mappers.map_deprecated_email_update(result)
    assert (deprecated.status_code, deprecated.detail, deprecated.apply_deprecation_headers) == (
        500,
        "Failed to update profile",
        False,
    )


@pytest.mark.parametrize("retry", [None, 0, 1, 86401])
def test_busy_uses_plain_detail_and_exact_retry_metadata(retry):
    result = ProfileCommandResult(
        outcome=Outcome.DATABASE_BUSY,
        failure_code=Failure.DATABASE_BUSY,
        retry_after_seconds=retry,
        accepted_keys=("identity.email",),
    )
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update, mappers.map_v2_self_update):
        decision = mapper(result)
        assert decision.status_code == 503
        assert decision.detail == "Authentication database is busy. Please retry shortly."
        assert decision.retry_after_seconds == retry
        assert decision.applied == ()
        assert decision.use_global_error_handler is False
    assert mappers.map_v1_self_update(result).error_code is None
    assert mappers.map_admin_single_update(result).skipped == ()
    deprecated = mappers.map_deprecated_email_update(result)
    assert deprecated.status_code == 503
    assert deprecated.detail == "Authentication database is busy. Please retry shortly."
    assert deprecated.retry_after_seconds == retry
    assert deprecated.apply_deprecation_headers is False
    assert mappers.map_chatbooks_restore(result).accepted is False


def test_unexpected_failure_delegates_to_existing_global_handler_without_envelope():
    result = ProfileCommandResult(
        outcome=Outcome.EXECUTION_FAILED,
        failure_code=Failure.EXECUTION_FAILED,
        accepted_keys=("identity.email",),
    )
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update, mappers.map_v2_self_update):
        decision = mapper(result)
        assert decision.status_code == 500
        assert decision.use_global_error_handler is True
        assert decision.detail is None
        assert decision.applied == ()
        assert decision.retry_after_seconds is None
    assert mappers.map_v1_self_update(result).error_code is None
    assert mappers.map_v1_self_update(result).skipped == ()
    assert mappers.map_chatbooks_restore(result).accepted is False
    deprecated = mappers.map_deprecated_email_update(result)
    assert (deprecated.status_code, deprecated.detail, deprecated.apply_deprecation_headers) == (
        500,
        "Failed to update profile",
        False,
    )


def test_domain_classification_wins_without_reordering_or_deduplicating_errors():
    result = ProfileCommandResult(
        outcome=Outcome.PLAN_REJECTED,
        failure_code=Failure.FORBIDDEN,
        rejections=(
            ProfileRejection(key="identity.email", ordinal=0, code=Error.INVALID_PAYLOAD),
            ProfileRejection(key="identity.email", ordinal=1, code=Error.UNKNOWN_KEY),
            ProfileRejection(key="identity.role", ordinal=2, code=Error.FORBIDDEN_SCOPE),
        ),
    )
    expected = {
        "error_code": "profile_update_forbidden",
        "detail": "Caller cannot edit one or more fields",
        "errors": [
            {"key": "identity.email", "message": "invalid_payload"},
            {"key": "identity.email", "message": "unknown_key"},
            {"key": "identity.role", "message": "forbidden_scope"},
        ],
    }
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update):
        assert _legacy_error(mapper(result)) == expected
        assert mapper(result).status_code == 403
    assert mappers.map_v2_self_update(result).detail == {**expected, "errors": tuple(expected["errors"])}


def test_execution_classification_is_not_reclassified_from_secondary_diagnostics():
    result = ProfileCommandResult(
        outcome=Outcome.EXECUTION_FAILED,
        failure_code=Failure.INVALID,
        rejections=(ProfileRejection(key="identity.email", ordinal=0, code=Error.TARGET_NOT_FOUND),),
    )
    decision = mappers.map_v1_self_update(result)
    assert decision.status_code == 422
    assert decision.error_code == "profile_update_invalid"
    assert decision.detail == "One or more updates failed validation"
    assert mappers.map_deprecated_email_update(result).status_code == 500


@pytest.mark.parametrize(
    "failure,status,detail",
    [
        (Failure.NOT_FOUND, 404, "Target user not found"),
        (Failure.FORBIDDEN, 403, "Caller cannot edit one or more fields"),
        (Failure.INVALID, 422, "One or more updates failed validation"),
        (Failure.UNKNOWN_KEY, 400, "One or more keys are not recognized"),
    ],
)
def test_execution_failure_without_per_key_diagnostic(failure, status, detail):
    result = ProfileCommandResult(outcome=Outcome.EXECUTION_FAILED, failure_code=failure)
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update):
        decision = mapper(result)
        assert decision.status_code == status
        assert _legacy_error(decision) == {"error_code": failure.value, "detail": detail, "errors": []}
        assert decision.applied == ()
    v2 = mappers.map_v2_self_update(result)
    assert v2.status_code == status
    assert v2.detail == {"error_code": failure.value, "detail": detail, "errors": ()}
    deprecated = mappers.map_deprecated_email_update(result)
    assert deprecated.status_code == (404 if failure is Failure.NOT_FOUND else 500)
    assert deprecated.detail == ("User not found" if failure is Failure.NOT_FOUND else "Failed to update profile")


def test_version_conflict_replaces_diagnostics_with_legacy_transport_mismatch():
    result = ProfileCommandResult(
        outcome=Outcome.VERSION_CONFLICT,
        failure_code=Failure.VERSION_MISMATCH,
        rejections=(ProfileRejection(key="identity.email", ordinal=0, code=Error.INVALID_EMAIL),),
    )
    assert _legacy_error(mappers.map_v1_self_update(result)) == {
        "error_code": "profile_version_mismatch",
        "detail": "profile_version_mismatch",
        "errors": [{"key": "profile_version", "message": "mismatch"}],
    }


def test_decision_repr_does_not_retain_diagnostic_keys_or_input_values():
    result = ProfileCommandResult(
        outcome=Outcome.PLAN_REJECTED,
        failure_code=Failure.UNKNOWN_KEY,
        rejections=(ProfileRejection(key="private-key@example.com", ordinal=0, code=Error.UNKNOWN_KEY),),
    )
    for mapper in (mappers.map_v1_self_update, mappers.map_admin_single_update, mappers.map_v2_self_update):
        decision = mapper(result)
        assert "private-key@example.com" not in repr(decision)
        assert "ordinal" not in repr(decision)
    assert _legacy_error(mappers.map_v1_self_update(result))["errors"] == [
        {"key": "private-key@example.com", "message": "unknown_key"},
    ]


def test_invalid_payload_precedes_action_without_reordering_diagnostics():
    result = ProfileCommandResult(
        outcome=Outcome.PLAN_REJECTED,
        failure_code=Failure.INVALID,
        rejections=(
            ProfileRejection(key="first", ordinal=0, code=Error.INVALID_ACTION),
            ProfileRejection(key="second", ordinal=1, code=Error.INVALID_PAYLOAD),
        ),
    )
    assert _legacy_error(mappers.map_v1_self_update(result)) == {
        "error_code": "profile_update_invalid",
        "detail": "Invalid profile update payload",
        "errors": [{"key": "first", "message": "invalid_action"}, {"key": "second", "message": "invalid_payload"}],
    }


def test_new_decisions_are_frozen_and_recursively_detached():
    skipped = [{"key": "identity.email", "message": "invalid_email"}]
    applied = ["identity.email", "identity.email"]
    detail = {"error_code": "profile_update_invalid", "errors": skipped, "context": {"keys": applied}}
    legacy = mappers.LegacyUpdateDecision(applied=applied, skipped=skipped)
    v2 = mappers.V2UpdateDecision(detail=detail, applied=applied)
    skipped[0]["message"] = "private-value"
    applied.clear()
    detail["context"]["keys"] = ["private-value"]
    assert legacy.applied == ("identity.email", "identity.email")
    assert legacy.skipped == ({"key": "identity.email", "message": "invalid_email"},)
    assert v2.detail == {
        "error_code": "profile_update_invalid",
        "errors": ({"key": "identity.email", "message": "invalid_email"},),
        "context": {"keys": ("identity.email", "identity.email")},
    }
    assert v2.applied == ("identity.email", "identity.email")
    with pytest.raises(TypeError):
        legacy.skipped[0]["message"] = "changed"
    with pytest.raises(TypeError):
        v2.detail["errors"][0]["message"] = "changed"
    with pytest.raises(TypeError):
        v2.detail["context"]["keys"] = ()
    for decision in (legacy, v2, mappers.ChatbooksRestoreDecision(accepted=False), mappers.DeprecatedEmailDecision()):
        assert is_dataclass(decision)
        with pytest.raises(FrozenInstanceError):
            setattr(decision, fields(decision)[0].name, None)


def test_legacy_dto_contract_remains_unchanged_for_active_callers():
    skipped = [{"key": "email", "message": "invalid_email"}]
    result = mappers.LegacyProfileCommandResult(skipped=skipped)
    skipped[0]["message"] = "changed"
    assert [item.name for item in fields(result)] == [
        "status_code",
        "profile_version",
        "applied",
        "skipped",
        "error_code",
        "detail",
    ]
    assert (result.status_code, result.profile_version, result.applied, result.error_code, result.detail) == (
        200,
        None,
        (),
        None,
        None,
    )
    assert result.skipped == ({"key": "email", "message": "invalid_email"},)
    with pytest.raises(TypeError):
        result.skipped[0]["message"] = "changed"


def test_mappers_import_no_framework_or_effectful_caller_modules():
    tree = ast.parse(inspect.getsource(mappers))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    assert not any(
        part in {"fastapi", "starlette", "pydantic", "services", "AuthNZ", "api", "command_service"}
        for module in modules
        for part in module.split(".")
    )
    result = ProfileCommandResult(outcome=Outcome.SUCCESS)
    assert type(mappers.map_v1_self_update(result)) is mappers.LegacyUpdateDecision
    assert type(mappers.map_v2_self_update(result)) is mappers.V2UpdateDecision
    assert type(mappers.map_admin_single_update(result)) is mappers.LegacyUpdateDecision
    assert type(mappers.map_chatbooks_restore(result)) is mappers.ChatbooksRestoreDecision
    assert type(mappers.map_deprecated_email_update(result)) is mappers.DeprecatedEmailDecision
