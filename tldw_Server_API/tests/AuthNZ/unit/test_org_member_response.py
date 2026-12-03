from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.api.v1.schemas.org_team_schemas import OrgMemberListItem, TeamResponse


@pytest.mark.parametrize(
    ("added_at", "expected"),
    [
        (datetime(2026, 1, 1, tzinfo=timezone.utc), "2026-01-01T00:00:00+00:00"),
        ("2026-01-01 00:00:00", "2026-01-01 00:00:00"),
        (None, None),
    ],
)
def test_org_member_response_preserves_string_timestamp_contract(added_at, expected):
    member = OrgMemberListItem(user_id=1, role="member", added_at=added_at)
    assert member.model_dump(mode="json")["added_at"] == expected


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (datetime.fromisoformat("2026-01-02T03:04:05.123456+05:30"), "2026-01-02T03:04:05.123456+05:30"),
        (datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05"),
        ("2026-01-02 03:04:05", "2026-01-02 03:04:05"),
        (None, None),
    ],
)
def test_team_response_preserves_stored_timestamp_contract(stored, expected):
    team = TeamResponse(id=7, org_id=3, name="Research", created_at=stored, updated_at=stored)
    assert team.model_dump(mode="json", include={"created_at", "updated_at"}) == {
        "created_at": expected,
        "updated_at": expected,
    }
