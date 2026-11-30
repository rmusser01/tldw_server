"""Trash search on native SQLite handles and a shared PostgreSQL database."""

from types import SimpleNamespace

import pytest
from fastapi import Response

from tldw_Server_API.app.api.v1.endpoints.media.listing import empty_media_trash_endpoint
from tldw_Server_API.app.core.DB_Management import DB_Manager
from tldw_Server_API.app.core.DB_Management.media_db.api import count_trashed_media, list_trashed_media_ids
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context


@pytest.mark.postgres
@pytest.mark.integration
@pytest.mark.asyncio
async def test_shared_database_trash_filters_and_counts_only_the_current_owner(pg_restricted_backend):
    org_id = 531
    ids = {}
    for owner in (341, 342):
        with scoped_context(user_id=owner, org_ids=[org_id]):
            db = MediaDatabase(":memory:", client_id=str(owner), backend=pg_restricted_backend)
            try:
                media_id, _, _ = db.add_media_with_keywords(
                    title="ÉCHO %_ shared source", media_type="ebook", content=f"Source for {owner}",
                    url=f"https://fixture.invalid/source-{owner}", owner_user_id=owner,
                    visibility="personal",
                )
                assert db.share_media(media_id, "org", org_id=org_id)
                assert db.mark_as_trash(media_id)
                ids[owner] = media_id
            finally:
                db.release_context_connection()

    with scoped_context(user_id=341, org_ids=[org_id]):
        db = MediaDatabase(":memory:", client_id="341", backend=pg_restricted_backend)
        try:
            target = ids[341]
            assert list_trashed_media_ids(db) == [target]
            assert count_trashed_media(db) == 1
            for term in (None, "écho", "%_", "EBOOK", str(target), "source-341"):
                rows, pages, current, total = db.get_paginated_trash_list(
                    page=1, results_per_page=1, search=term,
                )
                assert [r["id"] for r in rows] == [target]
                assert (pages, current, total) == (1, 1, 1)
            assert db.get_paginated_trash_list(search="source-342") == ([], 0, 1, 0)
            assert db.restore_from_trash(target)
            assert db.get_paginated_trash_list(search="écho") == ([], 0, 1, 0)
            assert db.mark_as_trash(target)
            cleared = await empty_media_trash_endpoint(
                response=Response(), db=db, current_user=SimpleNamespace(id=341),
            )
            assert (cleared["deleted_count"], cleared["failed_count"], cleared["remaining_count"]) == (1, 0, 0)
        finally:
            db.release_context_connection()

    with scoped_context(user_id=342, org_ids=[org_id]):
        other = MediaDatabase(":memory:", client_id="342", backend=pg_restricted_backend)
        try:
            assert list_trashed_media_ids(other) == [ids[342]]
        finally:
            other.release_context_connection()


@pytest.mark.parametrize("in_memory", [True, False], ids=["memory", "file"])
def test_sqlite_trash_search_uses_unicode_on_normal_and_transaction_connections(tmp_path, in_memory):
    db = MediaDatabase(":memory:" if in_memory else str(tmp_path / "trash.db"), client_id="341")
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="ÉCHO", media_type="article", content="Local source",
        )
        assert db.mark_as_trash(media_id)
        assert DB_Manager.get_paginated_trash_files(db_instance=db)[3] == 1
        assert DB_Manager.get_paginated_trash_files(db_instance=db, search="absent")[3] == 0
        assert db.get_paginated_trash_list(search="écho")[3] == 1
        with db.transaction():
            rows, _, _, _ = db.get_paginated_trash_list(search="écho")
            assert [row["id"] for row in rows] == [media_id]
    finally:
        db.close_connection()
