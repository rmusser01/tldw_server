"""Bulk receipts follow the submitted order of membership changes and direct overrides."""

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.UserProfiles.overrides_repo import TeamProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.service import UserProfileService
from tldw_Server_API.tests.UserProfile import test_bulk_membership_preview as membership_tests
from tldw_Server_API.tests.UserProfile.test_profile_role_update_validation import _bulk_receipt

membership_db = membership_tests.membership_db


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_run", [True, False])
async def test_each_scalar_sees_inheritance_at_its_position(membership_db, monkeypatch, dry_run):
    pool, actor, target = membership_db
    groups = AuthnzOrgsTeamsRepo(pool)
    org = await groups.create_organization_with_owner_membership(
        name="Quota owner", owner_user_id=actor, context=membership_tests.BOOTSTRAP
    )
    await groups.add_org_member(org_id=org["id"], user_id=target, role="member", context=membership_tests.BOOTSTRAP)
    team = (await groups.create_team(org_id=org["id"], name="Quota team"))["id"]
    await groups.add_team_member(team_id=team, user_id=target, role="member", context=membership_tests.BOOTSTRAP)

    key = "limits.storage_quota_mb"
    member = "memberships.teams.member"
    other_team = (await groups.create_team(org_id=org["id"], name="Second quota team"))["id"]
    overrides = TeamProfileOverridesRepo(pool)
    await overrides.upsert_override(team_id=team, key=key, value=512, updated_by=actor)
    await overrides.upsert_override(team_id=other_team, key=key, value=256, updated_by=actor)

    response, _ = await _bulk_receipt(
        monkeypatch,
        {"actor": actor},
        [target],
        [
            (key, None),  # The target still inherits 512.
            (member, {"team_id": team, "action": "remove"}),
            (key, 768),  # The source of the previous quota is gone.
            (key, 1024),
            (key, None),
            (member, {"team_id": other_team, "action": "add"}),
            (key, None),
            (member, {"team_id": team, "action": "add"}),
            (key, 2048),
        ],
        dry_run=dry_run,
    )

    receipt = response.results[0]
    assert receipt.error is None
    assert [(item.before, item.after) for item in receipt.diffs if item.key == key] == [
        (512, 512),
        (None, 768),
        (768, 1024),
        (1024, None),
        (256, 256),
        (512, 2048),
    ]
    effective = await UserProfileService(pool)._build_effective_config(target, include_sources=False, mask_secrets=True)
    assert effective[key] == (512 if dry_run else 2048)
