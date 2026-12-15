from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.services.mcp_hub_service import McpHubService


class _Repo:
    def __init__(self) -> None:
        self.workspace_sets = {
            51: {
                "id": 51,
                "name": "Overlap Set",
                "owner_scope_type": "user",
                "owner_scope_id": 7,
                "is_active": True,
            },
        }
        self.workspace_set_members = {
            51: [
                {"workspace_set_object_id": 51, "workspace_id": "workspace-alpha"},
                {"workspace_set_object_id": 51, "workspace_id": "workspace-beta"},
            ],
        }
        self.scope_reads: list[tuple[str | None, int | None]] = []
        self.detail_reads: list[int] = []
        self.shared_entries: list[dict[str, Any]] = [
            {
                "id": 71,
                "workspace_id": "shared-alpha",
                "display_name": "Shared Alpha",
                "absolute_root": "/srv/shared/repo",
                "owner_scope_type": "team",
                "owner_scope_id": 21,
                "is_active": True,
            },
            {
                "id": 72,
                "workspace_id": "shared-beta",
                "display_name": "Shared Beta",
                "absolute_root": "/srv/shared/repo/docs",
                "owner_scope_type": "team",
                "owner_scope_id": 21,
                "is_active": True,
            },
        ]

    async def get_workspace_set_object(self, workspace_set_object_id: int):
        return self.workspace_sets.get(workspace_set_object_id)

    async def list_workspace_set_members(self, workspace_set_object_id: int):
        return list(self.workspace_set_members.get(workspace_set_object_id, []))

    async def list_shared_workspace_entries(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
        workspace_id: str | None = None,
    ) -> list[dict[str, Any]]:
        self.scope_reads.append((owner_scope_type, owner_scope_id))
        rows = list(self.shared_entries)
        if workspace_id is not None:
            rows = [row for row in rows if str(row.get("workspace_id") or "") == workspace_id]
        if owner_scope_type is not None:
            rows = [row for row in rows if str(row.get("owner_scope_type") or "") == owner_scope_type]
        if owner_scope_type != "global":
            rows = [row for row in rows if owner_scope_id is None or row.get("owner_scope_id") == owner_scope_id]
        return rows

    async def get_shared_workspace_entry(self, shared_workspace_id: int) -> dict[str, Any] | None:
        self.detail_reads.append(shared_workspace_id)
        for row in self.shared_entries:
            if int(row.get("id") or 0) == int(shared_workspace_id):
                return dict(row)
        return None


def _workspace_service(repo: _Repo) -> McpHubService:
    """Provide the subset of the hub repository used by workspace readiness."""

    return McpHubService(repo=cast(McpHubRepo, repo))


class _Resolver:
    async def resolve_for_context(
        self,
        *,
        session_id: str | None,
        user_id: str | None,
        workspace_id: str | None,
        workspace_trust_source: str | None = None,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ):
        _ = session_id
        _ = user_id
        _ = owner_scope_type
        _ = owner_scope_id
        if workspace_trust_source == "shared_registry":
            mapping = {
                "shared-alpha": "/srv/shared/repo",
                "shared-beta": "/srv/shared/repo/docs",
            }
        else:
            mapping = {
                "workspace-alpha": "/repo",
                "workspace-beta": "/repo/docs",
            }
        root = mapping.get(str(workspace_id or "").strip())
        return {
            "workspace_root": root,
            "workspace_id": workspace_id,
            "source": workspace_trust_source or "user_local",
            "reason": None if root else "workspace_root_unavailable",
        }


@pytest.mark.asyncio
async def test_workspace_set_readiness_summary_reports_overlap_warning():
    service = _workspace_service(_Repo())
    service.workspace_root_resolver = _Resolver()

    summary = await service.get_workspace_set_readiness_summary(workspace_set_object_id=51)

    assert summary["is_multi_root_ready"] is False
    assert "multi_root_overlap_warning" in summary["warning_codes"]
    assert summary["conflicting_workspace_ids"] == ["workspace-alpha", "workspace-beta"]
    assert summary["conflicting_workspace_roots"] == [
        str(Path("/repo").resolve(strict=False)),
        str(Path("/repo/docs").resolve(strict=False)),
    ]


@pytest.mark.asyncio
async def test_workspace_set_readiness_summary_reports_unresolved_workspace_warning():
    repo = _Repo()
    repo.workspace_set_members[51] = [
        {"workspace_set_object_id": 51, "workspace_id": "workspace-alpha"},
        {"workspace_set_object_id": 51, "workspace_id": "workspace-missing"},
    ]
    service = _workspace_service(repo)
    service.workspace_root_resolver = _Resolver()

    summary = await service.get_workspace_set_readiness_summary(workspace_set_object_id=51)

    assert summary["is_multi_root_ready"] is False
    assert "workspace_unresolvable_warning" in summary["warning_codes"]
    assert summary["unresolved_workspace_ids"] == ["workspace-missing"]


@pytest.mark.asyncio
async def test_shared_workspace_readiness_summary_reports_overlap_against_visible_entries():
    service = _workspace_service(_Repo())
    service.workspace_root_resolver = _Resolver()

    summary = await service.get_shared_workspace_readiness_summary(shared_workspace_id=71)

    assert summary["is_multi_root_ready"] is False
    assert "multi_root_overlap_warning" in summary["warning_codes"]
    assert summary["conflicting_workspace_ids"] == ["shared-alpha", "shared-beta"]


def _entry(row_id: int, root: str, scope: str = "team", owner: int | None = 21) -> dict[str, Any]:
    """Create a row with a predictable workspace ID."""

    return {
        "id": row_id,
        "workspace_id": f"ws-{row_id}",
        "display_name": f"Workspace {row_id}",
        "absolute_root": root,
        "owner_scope_type": scope,
        "owner_scope_id": owner,
        "is_active": True,
    }


def _workspace_client(repo: _Repo, *, admin: bool = False) -> TestClient:
    """Use real list filters and readiness calculations with a local registry."""

    principal = AuthPrincipal(
        kind="user", subject="7", user_id=7, team_ids=[21, 22], org_ids=[21], roles=["admin"] if admin else []
    )
    service = _workspace_service(repo)
    app = FastAPI()
    app.include_router(mcp_hub_management.router)
    app.dependency_overrides[mcp_hub_management.get_auth_principal] = lambda: principal
    app.dependency_overrides[mcp_hub_management.get_mcp_hub_service] = lambda: service
    return TestClient(app)


def test_shared_workspace_page_reads_scopes_and_resolves_roots_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One hundred disjoint team roots need one owner read and one global read."""

    repo = _Repo()
    repo.shared_entries = [_entry(i, str(tmp_path / f"root-{i}")) for i in range(1, 101)]
    resolved: list[Path] = []
    original = Path.resolve

    def count_resolve(path: Path, strict: bool = False) -> Path:
        if path.parent == tmp_path and path.name.startswith("root-"):
            resolved.append(path)
        return original(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", count_resolve)
    with _workspace_client(repo) as client:
        response = client.get("/mcp/hub/shared-workspaces?owner_scope_type=team&owner_scope_id=21")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 100
    assert all(row["readiness_summary"]["is_multi_root_ready"] for row in rows)
    assert repo.detail_reads == []
    assert repo.scope_reads == [("team", 21), ("global", None)]
    assert len(resolved) == len(set(resolved)) == 100


@pytest.mark.parametrize("admin", [False, True])
def test_shared_workspace_list_matches_detail_across_scopes(admin: bool, tmp_path: Path) -> None:
    """Select a same-scope peer before globals, preserving repository order."""

    repo = _Repo()
    root = str(tmp_path)
    repo.shared_entries = [
        _entry(1, root, "global", None),
        _entry(2, root, "org", 21),
        _entry(3, root + "/docs/sub"),
        _entry(4, root + "/docs"),
        _entry(5, root + "/docs/sub"),
        _entry(6, ""),
        _entry(7, root + "/docs/sub", "team", 22),
        _entry(8, root + "/docs/sub", "team", 23),
        _entry(9, root + "/docs/sub/deep"),
    ]
    service = _workspace_service(repo)
    expected = {
        row["id"]: asyncio.run(service.get_shared_workspace_readiness_summary(shared_workspace_id=row["id"]))
        for row in repo.shared_entries
    }
    repo.detail_reads.clear()
    repo.scope_reads.clear()
    with _workspace_client(repo, admin=admin) as client:
        response = client.get("/mcp/hub/shared-workspaces")
    assert response.status_code == 200
    summaries = {row["id"]: row["readiness_summary"] for row in response.json()}
    assert list(summaries) == ([1, 2, 3, 4, 5, 6, 7, 8, 9] if admin else [1, 2, 3, 4, 5, 6, 9, 7])
    assert summaries == {row_id: expected[row_id] for row_id in summaries}
    assert summaries[1]["is_multi_root_ready"]
    assert summaries[3]["conflicting_workspace_ids"] == ["ws-3", "ws-4"]
    assert summaries[4]["conflicting_workspace_ids"] == ["ws-4", "ws-3"]
    assert summaries[5]["conflicting_workspace_ids"] == ["ws-5", "ws-3"]
    assert summaries[6]["unresolved_workspace_ids"] == ["ws-6"]
    assert summaries[7]["conflicting_workspace_ids"] == ["ws-7", "ws-1"]
    assert repo.detail_reads == []
    if admin:
        assert repo.scope_reads == [(None, None)]
    else:
        assert repo.scope_reads == [("global", None), ("org", 21), ("team", 21), ("team", 22)]


def test_team_filter_checks_globals_without_returning_them() -> None:
    """Only the requested team appears, with the first matching global peer."""

    repo = _Repo()
    repo.shared_entries = [
        _entry(4, "/docs", "team", 23),
        _entry(9, "/docs", "global", None),
        _entry(1, "/docs/sub", "global", None),
        _entry(5, "/docs/sub"),
    ]
    with _workspace_client(repo) as client:
        assert client.get("/mcp/hub/shared-workspaces?owner_scope_type=team&owner_scope_id=23").status_code == 403
        assert not repo.scope_reads
        response = client.get("/mcp/hub/shared-workspaces?owner_scope_type=team&owner_scope_id=21")
    assert response.status_code == 200
    (row,) = response.json()
    assert row["readiness_summary"]["conflicting_workspace_ids"] == ["ws-5", "ws-9"]
    assert repo.scope_reads == [("team", 21), ("global", None)]


@pytest.mark.asyncio
@settings(max_examples=45, deadline=None)
@given(
    paths=st.lists(
        st.lists(st.sampled_from(["a", "ab", "b"]), max_size=4),
        min_size=1,
        max_size=10,
    )
)
async def test_root_index_matches_standalone_order(paths: list[list[str]]) -> None:
    """Compare the root index to an independent linear search over arbitrary registry order."""

    repo = _Repo()
    repo.shared_entries = [
        _entry(len(paths) - position, str(Path("/registry").joinpath(*parts))) for position, parts in enumerate(paths)
    ]
    service = _workspace_service(repo)
    summaries = await service.get_shared_workspace_readiness_summaries(repo.shared_entries, includes_global=False)
    for row in repo.shared_entries:
        assert summaries[row["id"]] == await service.get_shared_workspace_readiness_summary(
            shared_workspace_id=row["id"]
        )
