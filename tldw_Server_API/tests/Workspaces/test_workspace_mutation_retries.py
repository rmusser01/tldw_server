"""Retries should change only the workspace rows and activity they actually affect."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Workspaces.membership_service import WorkspaceMembershipService


@pytest.fixture
def workspace(tmp_path: Path):
    """Seed three sources with different positions and selection states."""
    db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id="user-1")
    try:
        db.workspace_store.upsert_workspace("ws", "Workspace")
        for position, name in enumerate("abc"):
            db.workspace_store.add_workspace_source(
                "ws",
                {
                    "id": name,
                    "media_id": position + 1,
                    "title": name,
                    "source_type": "video",
                    "position": position,
                    "selected": name == "a",
                },
            )
        yield db
    finally:
        db.close_all_connections()


@pytest.mark.parametrize(
    ("ids", "selected", "versions"),
    [
        (["a"], [True, False, False], [1, 1, 1]),
        (["b", "b"], [False, True, False], [2, 2, 1]),
        ([], [False, False, False], [2, 1, 1]),
        (None, [True, True, True], [1, 2, 2]),
    ],
)
def test_selection_versions_only_changed_sources(workspace, ids, selected, versions) -> None:
    store = workspace.workspace_store
    for _ in range(2):
        store.update_workspace_source_selection("ws", selected_ids=ids)
        rows = store.list_workspace_sources("ws")
        assert [row["selected"] for row in rows] == selected
        assert [row["version"] for row in rows] == versions

    unchanged = "abc"[versions.index(1)]
    updated = store.update_workspace_source("ws", unchanged, {"title": "Edited"}, expected_version=1)
    assert updated["version"] == 2


@pytest.mark.parametrize("ids", [["b", "a"], ["a", "a", "b"]])
def test_partial_reorder_only_versions_changed_positions(workspace, ids) -> None:
    store = workspace.workspace_store
    for _ in range(2):
        store.reorder_workspace_sources("ws", ids)
        for original, name in enumerate("abc"):
            row = store.get_workspace_source("ws", name)
            position = max((index for index, value in enumerate(ids) if value == name), default=original)
            assert (row["position"], row["version"]) == (position, 1 + (position != original))


@pytest.mark.parametrize("restore", [False, True])
def test_overlapping_links_emit_one_event(workspace, tmp_path: Path, monkeypatch, restore: bool) -> None:
    request = {"resource_type": "workspace_source", "resource_id": "a"}
    store = workspace.workspace_store
    if restore:
        store.add_workspace_resource_membership("ws", request)
        store.delete_workspace_resource_membership("ws", "workspace_source", "a")

    # Let both callers finish validation before either starts its write transaction.
    barrier = Barrier(2, timeout=10)
    normalize = WorkspaceStore._normalize_workspace_membership_input

    def synchronize(self, data):
        values = normalize(self, data)
        barrier.wait()
        return values

    monkeypatch.setattr(WorkspaceStore, "_normalize_workspace_membership_input", synchronize)

    def link(index: int):
        db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id=f"client-{index}")
        try:
            return WorkspaceMembershipService(db).link_membership("ws", request, user_id="user-1")
        finally:
            db.close_all_connections()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(link, range(2))
    assert first == second
    events = store.list_workspace_activity_events("ws", category="membership")
    assert [row["event_type"] for row in events] == ["membership.restored" if restore else "membership.linked"]
