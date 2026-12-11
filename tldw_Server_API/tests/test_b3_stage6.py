"""Tests for Batch 3 Stage 6 (TASK-13515): endpoint gathers and refetch elimination.

1. ``list_vector_stores`` gathers per-store stats concurrently (bounded by a
   semaphore) instead of sequentially — wall time ≈ slowest, not the sum.
2. Shared-with-me resolves workspace names with one batched lookup per owner
   (``get_workspaces_by_ids``) instead of one ``get_workspace`` per item.
3. Writing snapshot export fetches all sessions in one batched query
   (``get_writing_sessions_by_ids``) instead of one refetch per session.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.unit, pytest.mark.performance]


class _FakeStatsAdapter:
    def __init__(self, stats_delay: float) -> None:
        self._stats_delay = stats_delay
        self.stats_calls = 0
        self.max_in_flight = 0
        self._in_flight = 0

    async def initialize(self) -> None:
        return None

    async def list_collections(self) -> list[str]:
        return []

    async def get_collection_stats(self, collection_id: str) -> dict[str, Any]:
        self.stats_calls += 1
        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            await asyncio.sleep(self._stats_delay)
            return {
                "id": collection_id,
                "dimension": 1536,
                "metadata": {"created_at": 123, "openai_id": collection_id, "name": collection_id},
            }
        finally:
            self._in_flight -= 1


def test_vector_store_stats_gather_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    """10 stores × 50ms sequential ≈ 500ms; gathered must complete < 300ms.

    The collaborators are patched where the endpoint looks them up — the meta-DB
    module and the factory class — not on the endpoint module.
    """
    import tldw_Server_API.app.core.Embeddings.vector_store_meta_db as meta_db
    from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vso
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory

    adapter = _FakeStatsAdapter(0.05)
    rows = [{"id": f"vs-{i}", "name": f"Store {i}", "created_at": 1} for i in range(10)]

    monkeypatch.setattr(meta_db, "init_meta_db", lambda uid: None)
    monkeypatch.setattr(meta_db, "list_stores", lambda uid: rows)
    # No configured store: the endpoint then builds its fallback config and
    # asks the factory for an adapter, which is the fake.
    monkeypatch.setattr(VectorStoreFactory, "create_from_settings", classmethod(lambda cls, settings, user_id: None))
    monkeypatch.setattr(
        VectorStoreFactory, "create_adapter", classmethod(lambda cls, config, initialize=False: adapter)
    )

    class _User:
        id = "user-1"

    start = time.perf_counter()
    result = asyncio.run(vso.list_vector_stores(current_user=_User()))
    elapsed = time.perf_counter() - start

    assert len(result["data"]) == 10
    assert adapter.stats_calls == 10
    assert adapter.max_in_flight > 1, "stats calls must overlap"
    assert elapsed < 0.3, f"gathered stats took {elapsed:.3f}s (sequential would be ~0.5s)"


def test_writing_sessions_batched_lookup(tmp_path: Path) -> None:
    """get_writing_sessions_by_ids returns full rows for present ids only."""
    db = CharactersRAGDB(db_path=str(tmp_path / "writing.db"), client_id="1", owner_user_id="1")
    try:
        import uuid

        ids = []
        for index in range(3):
            row_id = db.add_writing_session(
                f"Session {index}",
                {"chapters": [f"c{index}"]},
                schema_version=2,
                session_id=str(uuid.uuid4()),
            )
            ids.append(str(row_id))

        fetched = db.writing_store.get_writing_sessions_by_ids([ids[0], "missing-id", ids[2]])
        assert sorted(str(row["id"]) for row in fetched) == sorted([ids[0], ids[2]])
        by_id = {str(row["id"]): row for row in fetched}
        assert by_id[ids[0]]["name"] == "Session 0"
        assert by_id[ids[0]]["payload"] == {"chapters": ["c0"]}
        assert by_id[ids[2]]["schema_version"] == 2
        assert db.writing_store.get_writing_sessions_by_ids([]) == []
    finally:
        db.close_all_connections()


def test_workspaces_batched_lookup(tmp_path: Path) -> None:
    """WorkspaceStore.get_workspaces_by_ids returns visible workspaces in one query.

    ``sharing.py`` decides whether a linked share is still live from these rows,
    so they must match ``get_workspace``: a soft-deleted workspace is absent,
    not merely flagged.
    """
    db = CharactersRAGDB(db_path=str(tmp_path / "ws.db"), client_id="1", owner_user_id="1")
    try:
        import uuid

        store = db.workspace_store
        ws_ids = []
        for index in range(3):
            workspace_id = str(uuid.uuid4())
            store.upsert_workspace(workspace_id, f"WS {index}")
            ws_ids.append(workspace_id)
        store.delete_workspace(ws_ids[1], expected_version=1)

        fetched = store.get_workspaces_by_ids([ws_ids[0], "missing", ws_ids[1], ws_ids[2]])
        assert sorted(str(row["id"]) for row in fetched) == sorted([ws_ids[0], ws_ids[2]])
        assert all(row.get("name").startswith("WS") for row in fetched)
        # Same visibility as the per-workspace read.
        assert store.get_workspace(ws_ids[1]) is None
        assert store.get_workspaces_by_ids([]) == []
    finally:
        db.close_all_connections()
