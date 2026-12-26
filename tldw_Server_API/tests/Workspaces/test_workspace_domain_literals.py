"""Workspace response enums and domain validation must share the same values."""

from typing import get_args

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas import workspace_schemas as api
from tldw_Server_API.app.core.Workspaces import membership_models as memberships
from tldw_Server_API.app.core.Workspaces import models as bindings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "field,alias,choices",
    [
        ("resource_type", "WorkspaceMembershipResourceType", memberships.WORKSPACE_MEMBERSHIP_RESOURCE_TYPES),
        ("role", "WorkspaceMembershipRole", memberships.WORKSPACE_MEMBERSHIP_ROLES),
        ("transfer_policy", "WorkspaceMembershipTransferPolicy", memberships.WORKSPACE_MEMBERSHIP_TRANSFER_POLICIES),
    ],
)
def test_membership_enums(field: str, alias: str, choices: frozenset[str]) -> None:
    literal = getattr(memberships, alias)
    values = get_args(literal)
    assert api.WorkspaceMembershipResponse.model_fields[field].annotation is literal
    assert frozenset(values) == choices
    assert api.WorkspaceMembershipResponse.model_json_schema(mode="serialization")["properties"][field]["enum"] == list(
        values
    )


@pytest.mark.parametrize(
    "field,alias,choices",
    [
        ("binding_kind", "WorkspaceRuntimeBindingKind", bindings.WORKSPACE_RUNTIME_BINDING_KINDS),
        ("owner_domain", "WorkspaceRuntimeBindingOwnerDomain", bindings.WORKSPACE_RUNTIME_BINDING_OWNER_DOMAINS),
        ("status", "WorkspaceRuntimeBindingStatus", bindings.WORKSPACE_RUNTIME_BINDING_STATUSES),
        ("portability", "WorkspaceRuntimeBindingPortability", bindings.WORKSPACE_RUNTIME_BINDING_PORTABILITY),
    ],
)
def test_binding_enums(field: str, alias: str, choices: frozenset[str]) -> None:
    literal = getattr(bindings, alias)
    values = get_args(literal)
    response = api.WorkspaceRuntimeBindingDescriptorResponse
    assert response.model_fields[field].annotation is literal
    assert frozenset(values) == choices
    assert response.model_json_schema(mode="serialization")["properties"][field]["enum"] == list(values)


def test_future_memberships_stay_out_of_resource_responses() -> None:
    resource = api.WorkspaceResourceMembershipListResponse.model_json_schema()["properties"]["resource_type"]
    assert memberships.WORKSPACE_MEMBERSHIP_FUTURE_RESOURCE_TYPES.isdisjoint(resource["enum"])


@pytest.mark.parametrize("status,portability", [("inspect_only", "local_only"), ("runtime_missing", "metadata_only")])
def test_write_aliases_and_read_only_archive_status(status: str, portability: str) -> None:
    request = api.WorkspaceRuntimeBindingDescriptorUpsertRequest
    data = {"binding_id": "example", "binding_kind": "acp_session", "owner_domain": "acp", "locator_ref": "session-1"}
    item = request.model_validate({**data, "status": status, "portability": portability})
    assert (item.status, item.portability) == (status.replace("_", "-"), portability.replace("_", "-"))
    archived = {**item.model_dump(), "status": "archived"}
    with pytest.raises(ValidationError, match="status"):
        request.model_validate(archived)
    response = api.WorkspaceRuntimeBindingDescriptorResponse.model_validate(
        {**archived, "workspace_id": "w", "version": 1, "created_at": "2026-12-15", "updated_at": "2026-12-15"}
    )
    assert response.status == "archived"
