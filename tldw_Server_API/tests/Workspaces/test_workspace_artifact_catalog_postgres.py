"""The artifact list survives metadata that PostgreSQL cannot read as JSONB."""

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.workspace_artifact_catalog import list_workspace_artifact_revisions
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration


def test_one_unreadable_artifact_does_not_hide_the_others(postgres_db: CharactersRAGDB) -> None:
    postgres_db.workspace_store.upsert_workspace("ws", "Workspace")
    for name, text in (("good", "plain"), ("bad", "nul \0 inside")):
        postgres_db.workspace_store.add_workspace_artifact("ws", {
            "id": name, "artifact_type": "report", "title": name, "status": "completed", "content": "text",
            "version_metadata": {"workspaceClient": {"schemaVersion": 1, "note": text}},
        })
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        rows = list_workspace_artifact_revisions(postgres_db, "ws")
    finally:
        logger.remove(sink)
    assert any("projection unavailable" in line for line in warnings)
    assert {row["id"] for row in rows} == {"good", "bad"}
    postgres_db.workspace_store.upsert_workspace("ws-2", "The connection still works")


def test_progress_updates_raise_the_version_without_storing_a_snapshot(postgres_db: CharactersRAGDB) -> None:
    store = postgres_db.workspace_store
    store.upsert_workspace("ws", "Workspace")
    store.add_workspace_artifact("ws", {"id": "long", "artifact_type": "report", "title": "Long", "status": "generating"})
    progress = store.update_workspace_artifact(
        "ws", "long", {"content": "Chapter 1"}, expected_version=1, record_version=False)
    assert (progress["version"], progress["artifact_version_id"]) == (2, "long:v1")
    with pytest.raises(ConflictError):
        store.update_workspace_artifact("ws", "long", {"content": "stale"}, expected_version=1, record_version=False)
    store.update_workspace_artifact("ws", "long", {"status": "complete"}, expected_version=2)
    versions = store.list_workspace_artifact_versions("ws", "long")
    assert [(row["version"], row["content"]) for row in versions] == [(1, None), (3, "Chapter 1")]
