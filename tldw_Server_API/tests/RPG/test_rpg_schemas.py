import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.rpg_schemas import (
    RPGAuthoritySettingsReplaceRequest,
    RPGCampaignUpdateRequest,
    RPGSessionUpdateRequest,
)

pytestmark = pytest.mark.unit


def test_campaign_update_requires_one_mutable_field():
    with pytest.raises(ValidationError):
        RPGCampaignUpdateRequest(expected_version=1)
    ok = RPGCampaignUpdateRequest(title="New", expected_version=1)
    assert ok.title == "New"  # nosec B101


@pytest.mark.parametrize(
    ("request_model", "field"),
    [(RPGCampaignUpdateRequest, "custom_rules"), (RPGSessionUpdateRequest, "linked_chat_id")],
)
def test_update_distinguishes_explicit_clear_from_omission(
    request_model: type[RPGCampaignUpdateRequest] | type[RPGSessionUpdateRequest], field: str
) -> None:
    """A version alone changes nothing, but clearing an existing link or ruleset is a valid patch."""
    with pytest.raises(ValidationError, match="no_mutable_fields"):
        request_model.model_validate({"expected_version": 1})
    patch = {"expected_version": 1, field: None}
    assert request_model.model_validate(patch).model_dump(exclude_unset=True) == patch  # nosec B101


def test_campaign_update_rejects_unknown_status_and_extra_fields():
    with pytest.raises(ValidationError):
        RPGCampaignUpdateRequest(status="deleted", expected_version=1)
    with pytest.raises(ValidationError):
        RPGCampaignUpdateRequest(title="New", expected_version=1, owner_user_id=7)


def test_session_update_bounds():
    with pytest.raises(ValidationError):
        RPGSessionUpdateRequest(title="", expected_version=1)
    with pytest.raises(ValidationError):
        RPGSessionUpdateRequest(title="x" * 201, expected_version=1)
    req = RPGSessionUpdateRequest(title="Act II", status="archived", expected_version=3)
    assert req.title == "Act II"  # nosec B101
    assert req.status == "archived"  # nosec B101
    assert req.expected_version == 3  # nosec B101


def test_authority_settings_request_strict_shape():
    base = {"import_auto_commit": False, "mcp_auto_commit": False, "model_auto_commit": True, "model_auto_commit_event_types": ["note.added"]}
    parsed = RPGAuthoritySettingsReplaceRequest(**base, expected_version=2)
    assert parsed.model_auto_commit is True  # nosec B101
    assert parsed.model_auto_commit_event_types == ["note.added"]  # nosec B101
    with pytest.raises(ValidationError):  # extra field
        RPGAuthoritySettingsReplaceRequest(**base, expected_version=2, surprise=1)
    with pytest.raises(ValidationError):  # missing field
        RPGAuthoritySettingsReplaceRequest(import_auto_commit=False, mcp_auto_commit=False, model_auto_commit=False, expected_version=2)
    with pytest.raises(ValidationError):  # integer 1 must not coerce to bool
        RPGAuthoritySettingsReplaceRequest(**{**base, "mcp_auto_commit": 1}, expected_version=2)
    with pytest.raises(ValidationError):  # exceeds max_length bound
        RPGAuthoritySettingsReplaceRequest(
            **{**base, "model_auto_commit_event_types": ["note.added"] * 51},
            expected_version=2,
        )
