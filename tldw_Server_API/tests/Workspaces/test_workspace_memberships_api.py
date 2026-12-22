from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import try_get_prompts_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import try_get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspace_memberships as workspace_memberships_endpoint
from tldw_Server_API.app.api.v1.endpoints import workspaces as workspaces_endpoint
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_DELETE_RATE_LIMIT,
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError
from tldw_Server_API.app.core.exceptions import WorkspaceMembershipServiceError
from tldw_Server_API.app.core.Workspaces import membership_adapters


class FakeMembershipDB:
    """Emulate ChaCha membership pages including the extra row for cursor detection."""

    workspace_store = property(lambda self: self)  # PR I1: the fake serves its own workspace methods
    def __init__(self) -> None:
        self.workspaces: dict[str, dict[str, object]] = {
            "workspace-1": {"id": "workspace-1", "archived": False},
            "workspace-2": {"id": "workspace-2", "archived": False},
            "workspace-archived": {"id": "workspace-archived", "archived": True},
        }
        self.conversations: dict[str, dict[str, object]] = {
            "chat-1": {
                "id": "chat-1",
                "title": "Research chat",
                "scope_type": "global",
                "workspace_id": None,
                "last_modified": "2026-06-07T12:00:00Z",
                "version": 1,
            }
        }
        self.memberships: dict[tuple[str, str, str], dict[str, object]] = {}
        self._clock = 0

    def _timestamp(self) -> str:
        self._clock += 1
        return f"2026-06-07T12:00:{self._clock:02d}Z"

    def get_workspace(self, workspace_id: str) -> dict[str, object] | None:
        return self.workspaces.get(workspace_id)

    def get_conversation_for_workspace_membership(self, conversation_id: str) -> dict[str, object] | None:
        return self.conversations.get(conversation_id)

    def add_workspace_resource_membership_with_transition(
        self,
        workspace_id: str,
        data: dict[str, object],
        *,
        user_id: str | None = None,
    ) -> tuple[dict[str, object], str | None]:
        key = (workspace_id, str(data["resource_type"]), str(data["resource_id"]))
        existing = self.memberships.get(key)
        if existing is not None:
            if existing.get("deleted"):
                if data.get("restore_deleted") is not True:
                    return dict(existing), None
                existing.update(
                    {
                        "role": data.get("role", "member"),
                        "label": data.get("label"),
                        "transfer_policy": data.get("transfer_policy", "link"),
                        "provenance": data.get("provenance", {}),
                        "metadata": data.get("metadata", {}),
                        "updated_by_user_id": user_id,
                        "updated_at": self._timestamp(),
                        "version": int(existing.get("version", 1)) + 1,
                        "deleted": False,
                    }
                )
                return dict(existing), "restored"
            if (
                existing.get("role") != data.get("role", "member")
                or existing.get("label") != data.get("label")
                or existing.get("transfer_policy") != data.get("transfer_policy", "link")
            ):
                raise ConflictError(entity="workspace_resource_memberships")
            return dict(existing), None

        now = self._timestamp()
        row = {
            "workspace_id": workspace_id,
            "resource_type": str(data["resource_type"]),
            "resource_id": str(data["resource_id"]),
            "role": data.get("role", "member"),
            "label": data.get("label"),
            "transfer_policy": data.get("transfer_policy", "link"),
            "provenance": data.get("provenance", {}),
            "metadata": data.get("metadata", {}),
            "created_at": now,
            "updated_at": now,
            "version": 1,
            "deleted": False,
            "created_by_user_id": user_id,
            "updated_by_user_id": user_id,
        }
        self.memberships[key] = row
        return dict(row), "created"

    def get_workspace_resource_membership(
        self,
        workspace_id: str,
        resource_type: str,
        resource_id: str,
        *,
        include_deleted: bool = False,
    ) -> dict[str, object] | None:
        row = self.memberships.get((workspace_id, resource_type, resource_id))
        if row is None or (row.get("deleted") and not include_deleted):
            return None
        return dict(row)

    def list_workspace_resource_memberships(
        self,
        workspace_id: str,
        *,
        resource_type: str | None = None,
        role: str | None = None,
        include_deleted: bool = False,
        limit: int = 100,
        cursor: tuple[str, str, str] | None = None,
    ) -> list[dict[str, object]]:
        rows = [
            row
            for (row_workspace_id, _, _), row in self.memberships.items()
            if row_workspace_id == workspace_id
            and (resource_type is None or row["resource_type"] == resource_type)
            and (role is None or row["role"] == role)
            and (include_deleted or not row.get("deleted"))
        ]
        rows.sort(key=lambda row: (str(row["resource_type"]), str(row["resource_id"])))
        rows.sort(key=lambda row: str(row["updated_at"]), reverse=True)
        if cursor:
            rows = [
                row
                for row in rows
                if str(row["updated_at"]) < cursor[0]
                or (
                    row["updated_at"] == cursor[0] and (str(row["resource_type"]), str(row["resource_id"])) > cursor[1:]
                )
            ]
        return [dict(row) for row in rows[: limit + 1]]

    def list_resource_workspace_memberships(
        self,
        resource_type: str,
        resource_id: str,
        *,
        include_deleted: bool = False,
        limit: int = 100,
        cursor: tuple[str, str] | None = None,
    ) -> list[dict[str, object]]:
        rows = [
            row
            for (_, row_resource_type, row_resource_id), row in self.memberships.items()
            if row_resource_type == resource_type
            and row_resource_id == resource_id
            and (include_deleted or not row.get("deleted"))
        ]
        rows.sort(key=lambda row: str(row["workspace_id"]))
        rows.sort(key=lambda row: str(row["updated_at"]), reverse=True)
        if cursor:
            rows = [
                row
                for row in rows
                if str(row["updated_at"]) < cursor[0]
                or (row["updated_at"] == cursor[0] and str(row["workspace_id"]) > cursor[1])
            ]
        return [dict(row) for row in rows[: limit + 1]]

    def delete_workspace_resource_membership(
        self,
        workspace_id: str,
        resource_type: str,
        resource_id: str,
        *,
        user_id: str | None = None,
    ) -> dict[str, object] | None:
        row = self.memberships.get((workspace_id, resource_type, resource_id))
        if row is None or row.get("deleted"):
            return None
        row["deleted"] = True
        row["updated_by_user_id"] = user_id
        row["updated_at"] = self._timestamp()
        row["version"] = int(row.get("version", 1)) + 1
        return dict(row)


class FakePromptsDB:
    def __init__(self) -> None:
        self.prompts = {
            7: {
                "id": 7,
                "uuid": "11111111-1111-4111-8111-111111111111",
                "name": "Research Prompt",
                "author": "analyst",
                "details": "do not expose",
                "last_modified": "2026-06-07T12:00:00Z",
                "deleted": 0,
            }
        }

    def fetch_prompt_details(self, prompt_id_or_name_or_uuid: object, include_deleted: bool = False) -> dict[str, object] | None:
        identifier = str(prompt_id_or_name_or_uuid)
        for row in self.prompts.values():
            if not include_deleted and row.get("deleted"):
                continue
            if identifier in {str(row["id"]), str(row["uuid"]), str(row["name"])}:
                return dict(row)
        return None


class FakeWorkflowsDB:
    def get_definition(self, workflow_id: int) -> SimpleNamespace | None:
        if workflow_id != 9:
            return None
        return SimpleNamespace(
            id=9,
            tenant_id="tenant-a",
            owner_id="user-1",
            name="Investigation",
            version=2,
            description="Workflow description",
            tags='["research"]',
            definition_json='{"secret":"do not expose"}',
            is_active=1,
            updated_at="2026-06-07T12:00:00Z",
        )


class FakeWatchlistsDB:
    def get_watchlist(self, watchlist_id: int, include_deleted: bool = False) -> SimpleNamespace:
        if watchlist_id != 12:
            raise KeyError("watchlist_not_found")
        return SimpleNamespace(
            id=12,
            name="Claims Monitor",
            domain="claims",
            status="active",
            priority="high",
            tags=["claims"],
            objective="do not expose",
            deleted_at=None,
            archived_at=None,
            updated_at="2026-06-07T12:00:00Z",
        )


@pytest.fixture
def db() -> FakeMembershipDB:
    return FakeMembershipDB()


@pytest.fixture
def membership_app(db: FakeMembershipDB) -> FastAPI:
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")
    app.include_router(workspace_memberships_endpoint.router, prefix="/api/v1/workspace-memberships")

    async def _allow_rate_limit() -> None:
        return None

    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1", tenant_id="tenant-a")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: object()
    app.dependency_overrides[try_get_prompts_db_for_user] = lambda: FakePromptsDB()
    app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: FakeWatchlistsDB()
    app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: FakeWorkflowsDB()
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit
    app.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = _allow_rate_limit
    app.dependency_overrides[WORKSPACES_DELETE_RATE_LIMIT] = _allow_rate_limit
    return app


@pytest.fixture
def client(membership_app: FastAPI) -> TestClient:
    with TestClient(membership_app, raise_server_exceptions=False) as test_client:
        yield test_client


def _membership_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        "resource_type": "chat",
        "resource_id": "chat-1",
        "role": "conversation",
        "label": "Research chat",
        "transfer_policy": "link",
        "provenance": {"source_surface": "test"},
    }
    payload.update(overrides)
    return payload


def test_post_creates_membership(client: TestClient) -> None:
    response = client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    assert response.status_code == 201
    body = response.json()
    assert body["workspace_id"] == "workspace-1"
    assert body["resource_type"] == "chat"
    assert body["resource_id"] == "chat-1"
    assert body["role"] == "conversation"
    assert body["summary"]["title"] == "Research chat"


def test_duplicate_same_request_is_idempotent(client: TestClient, db: FakeMembershipDB) -> None:
    first = client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())
    second = client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json()["version"] == first.json()["version"]
    assert second.json()["created_at"] == first.json()["created_at"]
    assert len(db.memberships) == 1


def test_duplicate_conflicting_request_returns_409(client: TestClient) -> None:
    created = client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(role="reference"),
    )

    assert created.status_code == 201
    assert response.status_code == 409


def test_archived_workspace_write_returns_stable_error_code(client: TestClient) -> None:
    response = client.post(
        "/api/v1/workspaces/workspace-archived/memberships",
        json=_membership_payload(),
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "workspace_archived"


def test_workspace_list_filters_and_resolve_false(client: TestClient, db: FakeMembershipDB) -> None:
    db.conversations["chat-2"] = {
        "id": "chat-2",
        "title": "Reference chat",
        "scope_type": "global",
        "workspace_id": None,
        "last_modified": "2026-06-07T12:01:00Z",
    }
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())
    client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(resource_id="chat-2", role="reference", label="Reference chat"),
    )

    response = client.get(
        "/api/v1/workspaces/workspace-1/memberships",
        params={"resource_type": "chat", "role": "conversation", "resolve": "false"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["workspace_id"] == "workspace-1"
    assert body["total"] == 1
    assert body["items"][0]["resource_id"] == "chat-1"
    assert body["items"][0]["summary"] is None
    assert body["summary"]["by_role"] == {"conversation": 1}


def test_workspace_list_default_omits_resolved_summaries(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    response = client.get("/api/v1/workspaces/workspace-1/memberships")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["summary"] is None


def test_get_one_membership_and_missing_returns_stable_404(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    found = client.get("/api/v1/workspaces/workspace-1/memberships/chat/chat-1")
    missing = client.get("/api/v1/workspaces/workspace-1/memberships/chat/missing-chat")

    assert found.status_code == 200
    assert found.json()["resource_id"] == "chat-1"
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "workspace_membership_not_found"


def test_delete_soft_deletes_and_default_list_hides_membership(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    delete_response = client.delete("/api/v1/workspaces/workspace-1/memberships/chat/chat-1")
    list_response = client.get("/api/v1/workspaces/workspace-1/memberships")

    assert delete_response.status_code == 204
    assert list_response.status_code == 200
    assert list_response.json()["items"] == []


def test_relink_after_delete_restores_membership(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())
    client.delete("/api/v1/workspaces/workspace-1/memberships/chat/chat-1")

    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(role="reference"),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["role"] == "reference"
    assert body["deleted"] is False
    assert body["version"] == 3


def test_reverse_resource_route_returns_resource_memberships(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())
    client.post("/api/v1/workspaces/workspace-2/memberships", json=_membership_payload())

    response = client.get("/api/v1/workspace-memberships/resources/chat/chat-1", params={"resolve": "false"})

    assert response.status_code == 200
    body = response.json()
    assert body["resource_type"] == "chat"
    assert body["resource_id"] == "chat-1"
    assert "workspace_id" not in body
    assert body["total"] == 2
    assert {item["workspace_id"] for item in body["items"]} == {"workspace-1", "workspace-2"}
    assert all(item["summary"] is None for item in body["items"])


def test_reverse_resource_route_default_omits_resolved_summaries(client: TestClient) -> None:
    client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    response = client.get("/api/v1/workspace-memberships/resources/chat/chat-1")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["items"][0]["summary"] is None


def test_prompt_membership_route_uses_optional_prompts_db(client: TestClient) -> None:
    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(
            resource_type="prompt",
            resource_id="11111111-1111-4111-8111-111111111111",
            role="reference",
        ),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["resource_type"] == "prompt"
    assert body["resource_id"] == "7"
    assert body["summary"]["title"] == "Research Prompt"
    assert "do not expose" not in response.text


def test_workflow_membership_route_passes_request_tenant_metadata(client: TestClient) -> None:
    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(resource_type="workflow", resource_id="9", role="runtime"),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["resource_type"] == "workflow"
    assert body["summary"]["title"] == "Investigation"
    assert body["summary"]["metadata"]["version"] == 2
    assert "do not expose" not in response.text


def test_workflow_membership_route_allows_owner_without_tenant_id(membership_app: FastAPI) -> None:
    membership_app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1", tenant_id=None)
    with TestClient(membership_app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/api/v1/workspaces/workspace-1/memberships",
            json=_membership_payload(resource_type="workflow", resource_id="9", role="runtime"),
        )

    assert response.status_code == 201
    assert response.json()["resource_id"] == "9"


def test_optional_workflows_db_dependency_is_sync_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import Workflows_DB_Deps as workflows_db_deps

    class FakeWorkflowsDependencyDB:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    created: list[FakeWorkflowsDependencyDB] = []

    def _create_workflows_database(*, backend: object | None = None) -> FakeWorkflowsDependencyDB:
        _ = backend
        db = FakeWorkflowsDependencyDB()
        created.append(db)
        return db

    workflows_db_deps.close_cached_workflows_db_for_user()
    monkeypatch.setattr(workflows_db_deps, "get_content_backend_instance", lambda: object())
    monkeypatch.setattr(workflows_db_deps, "create_workflows_database", _create_workflows_database)

    try:
        first = workflows_db_deps.try_get_workflows_db_for_user()
        second = workflows_db_deps.try_get_workflows_db_for_user()

        assert not inspect.isawaitable(first)
        assert first is second
        assert len(created) == 1
    finally:
        workflows_db_deps.close_cached_workflows_db_for_user()
    assert created[0].closed is True


def test_watchlist_membership_route_uses_optional_watchlists_db(client: TestClient) -> None:
    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(resource_type="watchlist", resource_id="12", role="runtime"),
    )

    assert response.status_code == 201
    body = response.json()
    assert body["resource_type"] == "watchlist"
    assert body["summary"]["title"] == "Claims Monitor"
    assert body["summary"]["metadata"]["priority"] == "high"
    assert "do not expose" not in response.text


def test_reverse_prompt_route_canonicalizes_with_optional_prompts_db(client: TestClient) -> None:
    client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(resource_type="prompt", resource_id="Research Prompt", role="reference"),
    )

    response = client.get(
        "/api/v1/workspace-memberships/resources/prompt/11111111-1111-4111-8111-111111111111",
        params={"resolve": "false"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["resource_type"] == "prompt"
    assert body["resource_id"] == "7"
    assert body["total"] == 1


def test_unrelated_chat_membership_does_not_require_optional_domain_dbs(membership_app: FastAPI) -> None:
    membership_app.dependency_overrides[try_get_prompts_db_for_user] = lambda: None
    membership_app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: None
    membership_app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: None
    with TestClient(membership_app, raise_server_exceptions=False) as test_client:
        response = test_client.post("/api/v1/workspaces/workspace-1/memberships", json=_membership_payload())

    assert response.status_code == 201
    assert response.json()["resource_type"] == "chat"


def test_unsupported_resource_type_returns_stable_400_code(client: TestClient) -> None:
    response = client.get("/api/v1/workspace-memberships/resources/note/1")

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "unsupported_resource_type"


def test_post_unsupported_resource_type_returns_stable_400_code(client: TestClient) -> None:
    response = client.post(
        "/api/v1/workspaces/workspace-1/memberships",
        json=_membership_payload(resource_type="note", resource_id="1"),
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "unsupported_resource_type"


def test_missing_media_db_on_media_link_returns_503_code(membership_app: FastAPI) -> None:
    membership_app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    with TestClient(membership_app, raise_server_exceptions=False) as test_client:
        response = test_client.post(
            "/api/v1/workspaces/workspace-1/memberships",
            json=_membership_payload(resource_type="media", resource_id="42", role="source"),
        )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "media_db_unavailable"


_FORWARD = "/api/v1/workspaces/workspace-1/memberships"
_REVERSE = "/api/v1/workspace-memberships/resources"


@pytest.fixture
def opened(membership_app: FastAPI) -> list[str]:
    """Record optional acquisitions through the same overrides as the route fixtures."""
    calls: list[str] = []

    def instrument(name: str, dependency: Any) -> None:
        provide = membership_app.dependency_overrides[dependency]

        def record() -> Any:
            calls.append(name)
            return provide()

        membership_app.dependency_overrides[dependency] = record

    instrument("media", try_get_media_db_for_user)
    instrument("prompt", try_get_prompts_db_for_user)
    instrument("workflow", workspaces_endpoint.try_get_workflows_db_for_user)
    instrument("watchlist", try_get_watchlists_db_for_user)
    return calls


@pytest.mark.parametrize("url", [_FORWARD, f"{_REVERSE}/workspace_note/1", f"{_FORWARD}?resolve=true&role=source"])
def test_local_lists_skip_optional_stores(
    client: TestClient, db: FakeMembershipDB, opened: list[str], url: str
) -> None:
    db.add_workspace_resource_membership("workspace-1", _membership_payload(resource_type="media", resource_id="2"))
    assert client.get(url).status_code == 200
    assert opened == []


def test_forward_summaries_open_only_the_returned_page_stores(
    client: TestClient, db: FakeMembershipDB, opened: list[str]
) -> None:
    for kind, identifier in [("workflow", "9"), ("prompt", "7")]:
        db.add_workspace_resource_membership(
            "workspace-1", _membership_payload(resource_type=kind, resource_id=identifier)
        )
    params = {"limit": "1"}
    for kind, title in [("prompt", "Research Prompt"), ("workflow", "Investigation")]:
        plain = client.get(_FORWARD, params=params).json()
        assert opened == []
        resolved = client.get(_FORWARD, params={**params, "resolve": "true"}).json()
        assert opened == [kind]
        opened.clear()
        assert resolved["items"][0]["summary"]["title"] == title
        resolved["items"][0]["summary"] = None
        assert resolved == plain
        if kind == "prompt":
            assert plain["next_cursor"]
            params["cursor"] = plain["next_cursor"]
        else:
            assert plain["next_cursor"] is None


@pytest.mark.parametrize("resolve", [True, False])
def test_reverse_pagination_validates_only_the_selected_domain(
    client: TestClient, db: FakeMembershipDB, opened: list[str], resolve: bool
) -> None:
    for workspace_id in ["workspace-1", "workspace-2"]:
        db.add_workspace_resource_membership(
            workspace_id, _membership_payload(resource_type="watchlist", resource_id="12")
        )
    url = f"{_REVERSE}/watchlist/12"
    params = {"limit": "1", "resolve": str(resolve)}
    first = client.get(url, params=params).json()
    assert first["next_cursor"]
    second = client.get(url, params={**params, "cursor": first["next_cursor"]}).json()
    assert second["next_cursor"] is None
    assert [page["items"][0]["workspace_id"] for page in [first, second]] == ["workspace-2", "workspace-1"]
    assert all((page["items"][0]["summary"] is not None) == resolve for page in [first, second])
    assert opened == ["watchlist", "watchlist"]


@pytest.mark.parametrize("found", [True, False])
def test_reverse_media_checks_owner_and_releases_on_success_or_error(
    client: TestClient, membership_app: FastAPI, opened: list[str], monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    del membership_app.dependency_overrides[try_get_media_db_for_user]

    def media_for_user(user: Any) -> SimpleNamespace:
        opened.append(f"media:{user.id}")
        return SimpleNamespace(owner=user.id, release_context_connection=lambda: opened.append("release"))

    def lookup(db: Any, media_id: int, *, include_deleted: bool, include_trash: bool) -> dict[str, int] | None:
        assert (db.owner, media_id, include_deleted, include_trash) == ("user-1", 42, False, False)
        opened.append("validated")
        return {"id": media_id} if found else None

    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", media_for_user)
    monkeypatch.setattr(membership_adapters.media_db_api, "get_media_by_id", lookup)
    response = client.get(f"{_REVERSE}/media/042")
    assert response.status_code == (200 if found else 404)
    assert opened == ["media:user-1", "validated", "release"]


def test_unavailable_media_degrades_summary_but_blocks_reverse(
    client: TestClient, membership_app: FastAPI, db: FakeMembershipDB, opened: list[str]
) -> None:
    db.add_workspace_resource_membership("workspace-1", _membership_payload(resource_type="media", resource_id="42"))
    membership_app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    summary = client.get(_FORWARD, params={"resolve": True}).json()["items"][0]["summary"]
    assert summary["state"] == "unresolved"
    assert summary["metadata"]["code"] == "media_db_unavailable"
    reverse = client.get(f"{_REVERSE}/media/42")
    assert reverse.status_code == 503
    assert reverse.json()["detail"]["code"] == "media_db_unavailable"
    assert opened == []


@pytest.mark.parametrize("status", [401, 403])
def test_required_provider_auth_errors_propagate(client: TestClient, membership_app: FastAPI, status: int) -> None:
    async def denied() -> None:
        raise HTTPException(status_code=status, detail="denied")

    membership_app.dependency_overrides[try_get_prompts_db_for_user] = denied
    response = client.get(f"{_REVERSE}/prompt/7")
    assert response.status_code == status
    assert response.json() == {"detail": "denied"}


@pytest.mark.parametrize(
    ("url", "method", "fallback"),
    [
        (_FORWARD, "list_workspace_resource_memberships", "Failed to fetch workspace memberships"),
        (
            f"{_REVERSE}/chat/chat-1",
            "list_resource_workspace_memberships",
            "Failed to fetch resource workspace memberships",
        ),
    ],
)
@pytest.mark.parametrize("details", [None, {}, {"context": {"resources": ["chat-1"]}}])
def test_list_error_contracts(
    client: TestClient,
    db: FakeMembershipDB,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    method: str,
    fallback: str,
    details: dict[str, Any] | None,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        if details is None:
            raise CharactersRAGDBError("internal error")
        raise WorkspaceMembershipServiceError("conflict", "Try again", status_code=409, details=details)

    monkeypatch.setattr(db, method, fail)
    response = client.get(url)
    if details is None:
        assert response.status_code == 500
        assert response.json() == {"detail": fallback}
    else:
        assert response.status_code == 409
        assert response.json() == {"detail": {"code": "conflict", "message": "Try again", "details": details}}


def test_mixed_page_reuses_owner_media_and_releases_if_prompt_access_denied(
    client: TestClient, membership_app: FastAPI, db: FakeMembershipDB, opened: list[str]
) -> None:
    for kind, identifier in [("media", "1"), ("media", "2"), ("prompt", "7")]:
        db.add_workspace_resource_membership(
            "workspace-1", _membership_payload(resource_type=kind, resource_id=identifier)
        )

    async def media(current_user: Any = Depends(get_request_user)) -> AsyncIterator[object]:
        opened.append(f"media:{current_user.id}")
        try:
            yield object()
        finally:
            opened.append("release")

    def denied() -> None:
        raise HTTPException(status_code=403, detail="denied")

    membership_app.dependency_overrides[try_get_media_db_for_user] = media
    membership_app.dependency_overrides[try_get_prompts_db_for_user] = denied
    assert client.get(_FORWARD, params={"resolve": True}).status_code == 403
    assert opened == ["media:user-1", "release"]
