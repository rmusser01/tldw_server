from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.UserProfiles.bulk_command_service import (
    ProfileBulkCommandService,
)


def test_filter_visible_targets_keeps_candidate_order() -> None:
    service = ProfileBulkCommandService()

    visible = service.filter_visible_targets(
        candidate_user_ids=[1, 2, 3],
        visible_user_ids={1, 3},
    )

    assert visible == [1, 3]


def test_filter_visible_targets_coerces_ids_and_drops_duplicates() -> None:
    service = ProfileBulkCommandService()

    visible = service.filter_visible_targets(
        candidate_user_ids=["3", 2, "3", 1],
        visible_user_ids={"1", 3},
    )

    assert visible == [3, 1]


def test_requires_confirmation_only_for_non_dry_run_above_threshold() -> None:
    service = ProfileBulkCommandService()

    assert service.requires_confirmation(
        dry_run=False,
        total_targets=3,
        threshold=2,
        confirmed=False,
    ) is True
    assert service.requires_confirmation(
        dry_run=True,
        total_targets=3,
        threshold=2,
        confirmed=False,
    ) is False
    assert service.requires_confirmation(
        dry_run=False,
        total_targets=2,
        threshold=2,
        confirmed=False,
    ) is False
    assert service.requires_confirmation(
        dry_run=False,
        total_targets=3,
        threshold=2,
        confirmed=True,
    ) is False


def test_build_diffs_defaults_missing_before_values_to_none() -> None:
    service = ProfileBulkCommandService()

    diffs = service.build_diffs(
        updates=[
            ("limits.storage_quota_mb", 2048),
            ("preferences.ui.theme", "paper"),
        ],
        applied_keys={"limits.storage_quota_mb"},
        before_values={},
        mask_value=lambda key, value: f"{key}:{value}",
    )

    assert len(diffs) == 1
    assert diffs == [
        {
            "key": "limits.storage_quota_mb",
            "before": None,
            "after": "limits.storage_quota_mb:2048",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_actual_facade_role_abort_vs_partial_success(monkeypatch, dry_run, dictionary, reverse):
    from tldw_Server_API.app.core.UserProfiles import update_service as facade

    service = facade.UserProfileUpdateService(object())
    monkeypatch.setattr(service, "_build_membership_context", AsyncMock(return_value=facade._MembershipContext()))
    write = AsyncMock(return_value=True)
    monkeypatch.setattr(service, "_apply_key_update", write)
    role_value = {"team_id": 7, "role": 7} if dictionary else 7
    updates = [
        ("preferences.ui.theme", "paper"),
        ("memberships.teams.role", role_value),
        ("preferences.ui.theme", "terminal"),
    ]
    if reverse:
        updates.reverse()
    result = await service.apply_updates(
        user_id=2, updates=iter(updates), roles={"admin", "user"}, dry_run=dry_run, db_conn=object(), updated_by=1
    )
    aborted = dictionary and not dry_run
    assert result.applied == ([] if aborted else ["preferences.ui.theme", "preferences.ui.theme"])
    assert result.skipped == [{"key": "memberships.teams.role", "message": "invalid_value"}]
    assert [call.kwargs["value"] for call in write.call_args_list] == (
        [] if aborted else [value for key, value in updates if key.startswith("preferences.")]
    )


@pytest.mark.asyncio
async def test_actual_facade_catalog_policy_order_duplicates_and_diagnostics():
    from tldw_Server_API.app.core.UserProfiles.update_service import UserProfileUpdateService

    updates = [
        ("unknown", None),
        ("identity.is_active", None),
        ("identity.email", None),
        ("identity.email", "invalid-email"),
        ("preferences.ui.theme", "paper"),
        ("preferences.ui.theme", None),
        ("preferences.ui.theme", "paper"),
        ("limits.storage_quota_mb", -1),
    ]
    result = await UserProfileUpdateService(object()).apply_updates(
        user_id=2, updates=iter(updates), roles={"user"}, dry_run=True, db_conn=object(), updated_by=2
    )
    assert result.applied == ["preferences.ui.theme"] * 3
    assert result.skipped == [
        {"key": "unknown", "message": "unknown_key"},
        {"key": "identity.is_active", "message": "forbidden"},
        {"key": "identity.email", "message": "null_not_allowed"},
        {"key": "identity.email", "message": "invalid_email"},
        {"key": "limits.storage_quota_mb", "message": "forbidden"},
    ]


def test_actual_facade_private_policy_names_are_shared_aliases():
    from tldw_Server_API.app.core.UserProfiles import update_service as facade
    from tldw_Server_API.app.core.UserProfiles.pipeline import update_policy as policy

    assert facade._can_edit is policy.can_edit
    assert facade._validate_value is policy.validate_value
    assert facade._parse_team_membership_payload is policy.parse_team_membership_payload


def test_canonical_numeric_catalog_rules_and_platform_only_limits():
    from tldw_Server_API.app.core.UserProfiles.pipeline import update_policy as policy
    from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog

    for entry in load_user_profile_catalog().entries:
        if entry.type not in {"integer", "number"}:
            continue
        roles = (
            {"platform_admin"}
            if entry.key.startswith("limits.") or entry.key == "preferences.ui.theme_migration_version"
            else {"user"}
        )
        if entry.key.startswith("limits."):
            assert policy.validate_update(entry, None, {"org_admin", "team_admin"}) == (False, None, "forbidden")
            assert policy.validate_update(entry, None, roles) == (True, None, None)
        lower = int(entry.minimum or 0)
        assert policy.validate_update(entry, lower, roles) == (True, lower, None)
        assert policy.validate_update(entry, True, roles) == (False, None, "type_mismatch")
        if entry.minimum is not None:
            assert policy.validate_update(entry, lower - 1, roles) == (False, None, "min_violation")
        if entry.maximum is not None:
            assert policy.validate_update(entry, int(entry.maximum), roles) == (True, entry.maximum, None)
            assert policy.validate_update(entry, entry.maximum + 1, roles) == (False, None, "max_violation")
