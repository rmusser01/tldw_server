"""Tests for bulk destructive endpoints (TASK-13517, Batch 5 Stage 5).

Deleting a conversation no longer touches its messages: it trashes the
conversation row only, so a restore returns the same transcript (CS-N2,
#3104). What remains of this stage is the batched permanent delete.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_permanently_delete_items_chunked(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_maintenance import (
        permanently_delete_items,
    )
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="bulk-del")
    db.initialize_db()
    try:
        ids = []
        for index in range(7):
            media_id, _uuid, _msg = db.add_media_with_keywords(
                title=f"Doc {index}", media_type="text", content=f"body {index}", keywords=None
            )
            ids.append(int(media_id))
        conn = sqlite3.connect(str(tmp_path / "media.db"))
        # Sync trigger requires version increments.
        conn.execute("UPDATE Media SET deleted = 1, is_trash = 1, version = version + 1")
        conn.commit()
        conn.close()

        deleted = permanently_delete_items(db, ids, chunk_size=3)
        assert deleted == 7
        remaining = db.execute_query("SELECT COUNT(*) FROM Media").fetchone()
        assert int(remaining[0]) == 0
        assert permanently_delete_items(db, []) == 0
    finally:
        db.close_connection()


def test_empty_trash_endpoint_runs_off_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """empty_media_trash performs no direct sync DB work on the loop.

    The collaborators are patched where they live (``asyncio.to_thread`` and
    the maintenance helper), never on the endpoint module: the endpoint reads
    a real database with three trashed items.
    """
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints.media import listing as media_listing
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

    media = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="trash-off-loop")
    media.initialize_db()
    trashed_ids: list[int] = []
    for index in range(3):
        media_id, _uuid, _message = media.add_media_with_keywords(
            title=f"Trashed {index}", media_type="text", content=f"body {index}", keywords=None
        )
        trashed_ids.append(int(media_id))
    conn = sqlite3.connect(str(tmp_path / "media.db"))
    # Trash is is_trash = 1 on a live row. The sync trigger requires version increments.
    conn.execute("UPDATE Media SET is_trash = 1, version = version + 1")
    conn.commit()
    conn.close()

    thread_calls: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def tracking_to_thread(fn, *args, **kwargs):
        thread_calls.append(fn)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", tracking_to_thread)
    # The endpoint reaches the batch delete through the media_db.api facade,
    # which calls the maintenance helper with keyword arguments.
    offered: list[list[int]] = []

    def fake_batch_delete(db_instance, media_ids, **kw):
        offered.append([int(media_id) for media_id in media_ids])
        return len(media_ids)

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.media_db.legacy_maintenance.permanently_delete_items",
        fake_batch_delete,
    )

    try:
        result = asyncio.run(
            media_listing.empty_media_trash_endpoint(
                response=SimpleNamespace(headers={}),
                db=media,
                current_user=SimpleNamespace(id="1"),
            )
        )
    finally:
        media.close_connection()

    assert result["deleted_count"] == 3
    assert offered == [trashed_ids]
    # The one off-loop call is the batch delete, not the trash listing.
    assert [fn.__name__ for fn in thread_calls] == ["permanently_delete_items"], thread_calls
