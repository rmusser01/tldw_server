from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import try_get_prompts_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import try_get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces as workspaces_endpoint
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import WORKSPACES_READ_RATE_LIMIT
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Workspaces.activity_index import WorkspaceActivityIndexService
from tldw_Server_API.app.core.Workspaces.membership_adapters import WorkspaceNoteMembershipAdapter


def test_workspace_activity_events_are_timestamped_newest_first_and_safe(tmp_path) -> None:
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        db.workspace_store.upsert_workspace("workspace-1", "Activity Workspace")

        db.workspace_store.record_workspace_activity_event(
            "workspace-1",
            {
                "event_type": "membership.linked",
                "category": "membership",
                "resource_type": "chat",
                "resource_id": "chat-1",
                "summary": "Linked chat",
                "metadata": {
                    "role": "conversation",
                    "absolute_root": "/Users/alice/private/project",
                    "api_key": "sk-secret-value",
                },
            },
            user_id="user-1",
        )
        db.workspace_store.record_workspace_activity_event(
            "workspace-1",
            {
                "event_type": "runtime_binding.upserted",
                "category": "runtime_binding",
                "resource_type": "workspace_runtime_binding",
                "resource_id": "repo-main",
                "summary": "Updated runtime binding",
                "metadata": {"binding_kind": "repo", "status": "missing"},
            },
            user_id="user-1",
        )

        rows = db.workspace_store.list_workspace_activity_events("workspace-1", limit=10)

        assert [row["event_type"] for row in rows] == [
            "runtime_binding.upserted",
            "membership.linked",
        ]
        assert rows[0]["category"] == "runtime_binding"
        assert rows[0]["actor_user_id"] == "user-1"
        assert rows[0]["created_at"]
        assert rows[1]["metadata"]["absolute_root"] == "project"
        assert "api_key" not in rows[1]["metadata"]
        assert "/Users/alice" not in repr(rows)
        assert "sk-secret" not in repr(rows)
        assert [
            row["event_type"]
            for row in db.workspace_store.list_workspace_activity_events("workspace-1", limit=10, category="runtime_binding")
        ] == ["runtime_binding.upserted"]
    finally:
        db.close_connection()


class FakeWorkspaceIndexDB:
    workspace_store = property(lambda self: self)  # PR I1: the fake serves its own workspace methods
    def __init__(self) -> None:
        self.workspaces: dict[str, dict[str, object]] = {
            "workspace-1": {
                "id": "workspace-1",
                "name": "Activity Workspace",
                "archived": False,
                "deleted": False,
                "workspace_profile": "project",
                "study_materials_policy": "workspace",
                "created_at": "2026-06-18T12:00:00Z",
                "last_modified": "2026-06-18T12:00:00Z",
                "version": 3,
            }
        }
        self.conversations: dict[str, dict[str, object]] = {
            "chat-1": {
                "id": "chat-1",
                "title": "Research chat",
                "scope_type": "global",
                "workspace_id": None,
                "last_modified": "2026-06-18T12:05:00Z",
                "version": 1,
            }
        }
        self.memberships: list[dict[str, object]] = [
            {
                "workspace_id": "workspace-1",
                "resource_type": "chat",
                "resource_id": "chat-1",
                "role": "conversation",
                "label": "Research chat",
                "transfer_policy": "link",
                "provenance": {},
                "metadata": {},
                "created_at": "2026-06-18T12:10:00Z",
                "updated_at": "2026-06-18T12:10:00Z",
                "version": 1,
                "deleted": False,
            },
            {
                "workspace_id": "workspace-1",
                "resource_type": "prompt",
                "resource_id": "7",
                "role": "reference",
                "label": "Research Prompt",
                "transfer_policy": "link",
                "provenance": {},
                "metadata": {},
                "created_at": "2026-06-18T12:09:00Z",
                "updated_at": "2026-06-18T12:09:00Z",
                "version": 1,
                "deleted": False,
            },
        ]
        self.runtime_bindings: list[dict[str, object]] = [
            {
                "workspace_id": "workspace-1",
                "binding_id": "repo-main",
                "binding_kind": "repo",
                "owner_domain": "workspaces",
                "locator_ref": "repo-1",
                "label": "Main Repo",
                "status": "missing",
                "path_hint": "/Users/alice/private/project",
                "portability": "reference",
                "metadata": {"branch": "dev"},
                "redaction_report": {"redacted": True, "redacted_fields": ["path_hint"], "rejected_fields": []},
                "created_at": "2026-06-18T12:00:00Z",
                "updated_at": "2026-06-18T12:00:00Z",
                "deleted": False,
                "version": 1,
            }
        ]

    def get_workspace(self, workspace_id: str, *, include_deleted: bool = False) -> dict[str, object] | None:
        _ = include_deleted
        return self.workspaces.get(workspace_id)

    def get_conversation_for_workspace_membership(self, conversation_id: str) -> dict[str, object] | None:
        return self.conversations.get(conversation_id)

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
            for row in self.memberships
            if row["workspace_id"] == workspace_id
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
                    str(row["updated_at"]) == cursor[0]
                    and (str(row["resource_type"]), str(row["resource_id"])) > cursor[1:]
                )
            ]
        return [dict(row) for row in rows[: limit + 1]]

    def workspace_resource_membership_summary(self, workspace_id: str) -> dict[str, object]:
        rows = [
            row
            for row in self.memberships
            if row["workspace_id"] == workspace_id and not row.get("deleted")
        ]
        by_resource_type: dict[str, int] = {}
        by_role: dict[str, int] = {}
        for row in rows:
            by_resource_type[str(row["resource_type"])] = by_resource_type.get(str(row["resource_type"]), 0) + 1
            by_role[str(row["role"])] = by_role.get(str(row["role"]), 0) + 1
        return {"total": len(rows), "by_resource_type": by_resource_type, "by_role": by_role}

    def list_workspace_runtime_bindings(
        self,
        workspace_id: str,
        *,
        binding_kind: str | None = None,
        owner_domain: str | None = None,
        include_deleted: bool = False,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        _ = workspace_id, binding_kind, owner_domain, include_deleted, limit
        return [dict(row) for row in self.runtime_bindings[:limit]]

    def workspace_runtime_binding_summary(
        self,
        workspace_id: str,
        *,
        include_deleted: bool = False,
    ) -> dict[str, object]:
        _ = workspace_id, include_deleted
        by_kind: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for row in self.runtime_bindings:
            kind = str(row.get("binding_kind") or "")
            status = str(row.get("status") or "")
            by_kind[kind] = by_kind.get(kind, 0) + 1
            by_status[status] = by_status.get(status, 0) + 1
        return {
            "total": len(self.runtime_bindings),
            "by_kind": by_kind,
            "by_status": by_status,
        }

    def list_workspace_activity_events(
        self,
        workspace_id: str,
        *,
        limit: int = 50,
        category: str | None = None,
    ) -> list[dict[str, object]]:
        _ = workspace_id, category
        return [
            {
                "workspace_id": "workspace-1",
                "event_id": "evt-1",
                "event_type": "membership.linked",
                "category": "membership",
                "actor_user_id": "user-1",
                "resource_type": "chat",
                "resource_id": "chat-1",
                "summary": "Linked chat",
                "metadata": {"role": "conversation"},
                "created_at": "2026-06-18T12:10:00Z",
                "version": 1,
            }
        ][:limit]


class FakePromptsDB:
    def fetch_prompt_details(self, prompt_id_or_name_or_uuid: object, include_deleted: bool = False) -> dict[str, object] | None:
        _ = include_deleted
        if str(prompt_id_or_name_or_uuid) != "7":
            return None
        return {
            "id": 7,
            "uuid": "11111111-1111-4111-8111-111111111111",
            "name": "Research Prompt",
            "author": "analyst",
            "details": "do not expose",
            "last_modified": "2026-06-18T12:04:00Z",
            "deleted": 0,
        }


def test_workspace_index_api_groups_resources_activity_and_warnings() -> None:
    db = FakeWorkspaceIndexDB()
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")

    async def _allow_rate_limit() -> None:
        return None

    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1", tenant_id="tenant-a")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    app.dependency_overrides[try_get_prompts_db_for_user] = lambda: FakePromptsDB()
    app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: None
    app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: None
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/workspaces/workspace-1/index", params={"group_limit": "2", "activity_limit": "5"})

    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == 1
    assert body["workspace"]["id"] == "workspace-1"
    assert body["workspace"]["workspace_profile"] == "project"
    assert body["membership_summary"] == {
        "total": 2,
        "by_resource_type": {"chat": 1, "prompt": 1},
        "by_role": {"conversation": 1, "reference": 1},
    }
    groups = {group["resource_type"]: group for group in body["resource_groups"]}
    assert groups["chat"]["count"] == 1
    assert groups["chat"]["owner_surface"]["href"]
    assert groups["chat"]["items"][0]["summary"]["title"] == "Research chat"
    assert groups["prompt"]["items"][0]["summary"]["title"] == "Research Prompt"
    assert body["runtime_summary"]["total"] == 1
    assert body["runtime_summary"]["by_status"] == {"missing": 1}
    assert body["recent_activity"][0]["event_type"] == "membership.linked"
    assert body["recent_activity"][0]["created_at"] == "2026-06-18T12:10:00Z"
    assert any(warning["reason_code"] == "runtime_binding_missing" for warning in body["warnings"])
    assert "/Users/alice" not in response.text
    assert "do not expose" not in response.text


def test_workspace_index_scans_resource_warnings_beyond_preview_limit() -> None:
    db = FakeWorkspaceIndexDB()
    db.memberships.append(
        {
            "workspace_id": "workspace-1",
            "resource_type": "chat",
            "resource_id": "chat-missing",
            "role": "conversation",
            "label": "Missing chat",
            "transfer_policy": "link",
            "provenance": {},
            "metadata": {},
            "created_at": "2026-06-18T11:00:00Z",
            "updated_at": "2026-06-18T11:00:00Z",
            "version": 1,
            "deleted": False,
        }
    )
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")

    async def _allow_rate_limit() -> None:
        return None

    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1", tenant_id="tenant-a")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    app.dependency_overrides[try_get_prompts_db_for_user] = lambda: FakePromptsDB()
    app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: None
    app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: None
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/workspaces/workspace-1/index", params={"group_limit": "1"})

    assert response.status_code == 200
    body = response.json()
    groups = {group["resource_type"]: group for group in body["resource_groups"]}
    assert groups["chat"]["count"] == 2
    assert [item["resource_id"] for item in groups["chat"]["items"]] == ["chat-1"]
    assert any(
        warning["reason_code"] == "resource_unresolved"
        and warning["resource_id"] == "chat-missing"
        for warning in body["warnings"]
    )


def test_workspace_index_runtime_summary_counts_beyond_binding_preview() -> None:
    db = FakeWorkspaceIndexDB()
    base = db.runtime_bindings[0]
    db.runtime_bindings = [
        {
            **base,
            "binding_id": f"repo-ready-{idx}",
            "status": "ready",
        }
        for idx in range(50)
    ] + [
        {
            **base,
            "binding_id": f"repo-missing-{idx}",
            "status": "missing",
        }
        for idx in range(10)
    ]
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")

    async def _allow_rate_limit() -> None:
        return None

    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1", tenant_id="tenant-a")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    app.dependency_overrides[try_get_prompts_db_for_user] = lambda: FakePromptsDB()
    app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: None
    app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: None
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/workspaces/workspace-1/index")

    assert response.status_code == 200
    body = response.json()
    assert body["runtime_summary"]["total"] == 60
    assert body["runtime_summary"]["by_status"] == {"missing": 10, "ready": 50}
    assert len(body["runtime_summary"]["bindings"]) == 50
    assert all(binding["status"] == "ready" for binding in body["runtime_summary"]["bindings"])
    assert any(
        warning["reason_code"] == "runtime_binding_missing"
        and warning["resource_id"] is None
        for warning in body["warnings"]
    )


def test_workspace_index_api_returns_deleted_warning_for_soft_deleted_workspace(tmp_path) -> None:
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        workspace = db.workspace_store.upsert_workspace("workspace-deleted", "Deleted Workspace")
        db.workspace_store.record_workspace_activity_event(
            "workspace-deleted",
            {
                "event_type": "workspace.deleted",
                "category": "workspace",
                "summary": "Deleted workspace",
            },
            user_id="user-1",
        )
        db.workspace_store.delete_workspace("workspace-deleted", expected_version=workspace["version"])
        app = FastAPI()
        app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")

        async def _allow_rate_limit() -> None:
            return None

        app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[try_get_media_db_for_user] = lambda: None
        app.dependency_overrides[try_get_prompts_db_for_user] = lambda: None
        app.dependency_overrides[workspaces_endpoint.try_get_workflows_db_for_user] = lambda: None
        app.dependency_overrides[try_get_watchlists_db_for_user] = lambda: None
        app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/api/v1/workspaces/workspace-deleted/index")

        assert response.status_code == 200
        body = response.json()
        assert body["workspace"]["deleted"] in (True, 1)
        assert body["membership_summary"] == {"total": 0, "by_resource_type": {}, "by_role": {}}
        assert body["resource_groups"] == []
        assert body["runtime_summary"] == {"total": 0, "by_kind": {}, "by_status": {}, "bindings": []}
        assert body["recent_activity"][0]["event_type"] == "workspace.deleted"
        assert any(warning["reason_code"] == "workspace_deleted" for warning in body["warnings"])
    finally:
        db.close_connection()


def test_workspace_index_batches_5000_notes_without_bodies_or_repeat_reads(tmp_path, monkeypatch) -> None:
    """Even the last warning must be found without fetching the preview twice."""
    db = CharactersRAGDB(str(tmp_path / "notes.db"), "101")
    try:
        db.workspace_store.upsert_workspace("ws", "Many notes")
        with db.transaction() as conn:
            conn.executemany(
                "INSERT INTO workspace_notes (workspace_id, id, title, content, deleted) VALUES ('ws', ?, ?, 'body', ?)",
                [(i, f"Note {i}", i in (1, 999)) for i in range(1, 5001)],
            )
            conn.execute(
                "INSERT INTO workspace_resource_memberships (workspace_id, resource_type, resource_id) "
                "SELECT workspace_id, 'workspace_note', CAST(id AS TEXT) FROM workspace_notes"
            )

        queries = []
        summaries = Counter()
        original = WorkspaceNoteMembershipAdapter._ref

        def record_summary(self, row, note_id: int, **kwargs):
            summaries[note_id] += 1
            return original(self, row, note_id, **kwargs)

        monkeypatch.setattr(WorkspaceNoteMembershipAdapter, "_ref", record_summary)
        service = WorkspaceActivityIndexService(db)
        db.get_connection().set_trace_callback(queries.append)
        body = service.build_index("ws")
        db.get_connection().set_trace_callback(None)

        reads = [sql.lower() for sql in queries if "from workspace_notes" in sql.lower()]
        membership_reads = [sql for sql in queries if "from workspace_resource_memberships" in sql.lower()]
        assert len(membership_reads) <= 10  # Preview, five continuation pages and grouped counts.
        assert 1 <= len(reads) <= 11
        assert all("content" not in sql and "*" not in sql for sql in reads)
        (group,) = body["resource_groups"]
        assert group["count"] == 5000
        assert len(group["items"]) == 5
        assert group["items"][0]["summary"]["title"] == "Note 1"
        assert all(summaries[int(item["resource_id"])] == 1 for item in group["items"])
        assert [(w["resource_id"], w["reason_code"]) for w in body["warnings"]] == [
            ("1", "resource_deleted"),
            ("999", "resource_deleted"),
        ]
        after = service.memberships.list_workspace_memberships(
            "ws", resource_type="workspace_note", cursor=group["next_cursor"], resolve=False, limit=1
        )
        assert after["items"][0]["resource_id"] == "1002"
    finally:
        db.close_all_connections()


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_workspace_index_respects_linked_and_foreign_note_visibility(backend, tmp_path, request) -> None:
    """A missing canonical Note or a different workspace cannot supply a title."""
    db = request.getfixturevalue("postgres_db") if backend == "postgres" else CharactersRAGDB(tmp_path / "ws.db", "101")
    try:
        store = db.workspace_store
        store.upsert_workspace("ws", "Here")
        store.upsert_workspace("other", "Elsewhere")
        note_id = db.add_note("Live title", "Private body")
        linked = store.link_canonical_quick_note("ws", note_id, owner_id=db.owner_user_id)
        other = store.add_workspace_note("other", {"title": "Hidden title"})
        for note in [linked, other]:
            store.add_workspace_resource_membership(
                "ws", {"resource_type": "workspace_note", "resource_id": str(note["id"])}
            )
        service = WorkspaceActivityIndexService(db)
        body = service.build_index("ws")
        items = body["resource_groups"][0]["items"]
        summaries = {item["resource_id"]: item["summary"] for item in items}
        assert summaries[str(linked["id"])]["title"] == "Live title"
        assert summaries[str(other["id"])]["state"] == "unresolved"
        assert "Hidden title" not in repr(body)
        db.soft_delete_note(note_id, 1)
        warnings = service.build_index("ws", group_limit=1)["warnings"]
        assert [w["reason_code"] for w in warnings] == ["resource_unresolved"] * 2
    finally:
        if backend == "sqlite":
            db.close_all_connections()


def test_workspace_index_batches_keep_domain_visibility_and_summary_fields(tmp_path) -> None:
    """Compare native batch lookups with individual adapters, including hidden and inactive rows."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

    db = CharactersRAGDB(tmp_path / "ws.db", "101")
    prompts = PromptsDatabase(tmp_path / "prompts.db", "101")
    workflows = WorkflowsDatabase(str(tmp_path / "workflows.db"))
    media = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="101")
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    )
    try:
        store = db.workspace_store
        store.upsert_workspace("ws", "Here")
        store.upsert_workspace("other", "Elsewhere")
        chat = db.add_conversation({"title": "Private", "scope_type": "workspace", "workspace_id": "other"})
        store.add_workspace_source("ws", {"id": "s", "media_id": 1, "source_type": "article", "title": "Source"})
        store.add_workspace_artifact("ws", {"id": "a", "artifact_type": "report", "title": "Report"})
        store.upsert_workspace_runtime_binding(
            "ws",
            {
                "binding_id": "session",
                "binding_kind": "acp_session",
                "owner_domain": "acp",
                "locator_ref": "session-1",
                "label": "Session",
                "status": "ready",
                "portability": "reference",
                "path_hint": "/private/project",
            },
        )
        media_id, _, _ = MediaRepository.from_legacy_db(media).add_text_media(
            url="https://example.com/item", title="Article", media_type="article", content="Body", owner_user_id=101
        )
        prompt_id, _, _ = prompts.add_prompt("Prompt", "Author", "Details")
        prompts.soft_delete_prompt(prompt_id)
        watchlists = WatchlistsDatabase(user_id=101, backend=backend)
        watch = watchlists.create_watchlist(name="Watch", status="archived", tags=["tag"])
        foreign = WatchlistsDatabase(user_id=102, backend=backend).create_watchlist(name="Private")
        workflow = workflows.create_definition("tenant", "Flow", 1, "101", "private", None, ["tag"], {}, False)
        hidden = workflows.create_definition("other", "Private", 1, "101", "private", None, [], {})
        for resource_type, ids in {
            "workspace_source": ["s"],
            "workspace_artifact": ["a"],
            "acp_session": ["session"],
            "sandbox_session": ["session"],
            "chat": [chat],
            "media": [media_id],
            "workflow": [workflow, hidden, "invalid", 2**80],
            "prompt": [prompt_id],
            "watchlist": [watch.id, foreign.id],
        }.items():
            for resource_id in ids:
                store.add_workspace_resource_membership(
                    "ws", {"resource_type": resource_type, "resource_id": str(resource_id)}
                )
        service = WorkspaceActivityIndexService(db)
        options = {
            "user_id": "101",
            "request_metadata": {"tenant_id": "tenant"},
            "media_db": media,
            "workflows_db": workflows,
            "watchlists_db": watchlists,
            "prompts_db": prompts,
        }
        reference = service.memberships.list_workspace_memberships("ws", **options)
        body = service.build_index("ws", **options)
        summaries = {
            (item["resource_type"], item["resource_id"]): item["summary"]
            for group in body["resource_groups"]
            for item in group["items"]
        }
        assert summaries == {
            (item["resource_type"], item["resource_id"]): item["summary"] for item in reference["items"]
        }
        assert summaries["prompt", str(prompt_id)]["title"] == "Prompt"
        assert summaries["workflow", str(workflow)]["state"] == "archived"
        assert summaries["watchlist", str(watch.id)]["state"] == "archived"
        assert summaries["media", str(media_id)]["title"] == "Article"
        assert "Private" not in repr(summaries)
        assert "/private" not in repr(summaries)
        assert Counter(w["reason_code"] for w in body["warnings"]) == {
            "resource_deleted": 1,
            "resource_archived": 2,
            "resource_unresolved": 6,
        }
    finally:
        db.close_all_connections()
        prompts.close()
        workflows.close()
        media.close_connection()
        backend.get_pool().close_all()


def test_workspace_index_failed_batch_marks_unresolved_without_detail_retry(monkeypatch) -> None:
    db = FakeWorkspaceIndexDB()
    db.memberships = db.memberships[:1]

    def fail_batch(*args):
        raise RuntimeError("private details")

    monkeypatch.setattr(db, "get_workspace_membership_rows", fail_batch, raising=False)
    body = WorkspaceActivityIndexService(db).build_index("workspace-1")
    summary = body["resource_groups"][0]["items"][0]["summary"]
    assert summary["state"] == "unresolved"
    assert summary["metadata"]["code"] == "summary_unavailable"
    assert "private details" not in repr(body)
