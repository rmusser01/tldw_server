"""A browser edit must name the observed graph and the associations to unlink."""

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.tests.Sync.test_research_source_exchange import backend, migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.


def test_conditional_unlink_and_reorder_keep_newer_work(tmp_path, backend):
    db = CharactersRAGDB(tmp_path / "layout.sqlite", "101", backend=backend)
    try:
        store = db.workspace_store
        store.upsert_workspace("w", "Research")
        for position, media in enumerate([3, 5, 7]):
            store.add_workspace_source("w", {"id": str(media), "media_id": media, "position": position})
        revision = store.get_workspace("w")["source_revision"]
        store.apply_source_layout("w", revision, ["7", "3"], ["5"])
        assert [s["id"] for s in store.list_workspace_sources("w")] == ["7", "3"]
        with pytest.raises(ConflictError):
            store.apply_source_layout("w", revision, ["3"], ["7"])
        with pytest.raises(ConflictError):
            store.update_workspace_source_selection("w", selected_ids=[], expected_revision=revision)
        assert all(s["selected"] for s in store.list_workspace_sources("w"))
        latest = store.get_workspace("w")["source_revision"]
        with pytest.raises(ConflictError):
            store.apply_source_layout("w", latest, ["3"], [])
        assert [s["id"] for s in store.list_workspace_sources("w")] == ["7", "3"]
    finally:
        db.close_connection()
