"""PostgreSQL media children must inherit visibility from the active parent."""

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = [pytest.mark.postgres, pytest.mark.integration]


def test_media_child_visibility(pg_restricted_backend):
    """Two accounts share an organization but only published media is shared."""
    backend = pg_restricted_backend
    with scoped_context(user_id=341, org_ids=[531]):
        db = MediaDatabase(":memory:", client_id="341", backend=backend)
        try:
            mid, _, _ = db.add_media_with_keywords(
                title="Private",
                media_type="ebook",
                content="test",
                url="https://fixture.invalid/private",
                owner_user_id=341,
                visibility="personal",
            )
            with backend.transaction() as conn:
                conn.execute(
                    "INSERT INTO mediachunks(media_id,chunk_text,uuid,last_modified,client_id) "
                    "VALUES (%s,'chunk','child',now(),'341')",
                    (mid,),
                )
                conn.execute(
                    "INSERT INTO document_reading_progress(media_id,user_id,last_read_at) VALUES (%s,'341','now')",
                    (mid,),
                )
                conn.execute(
                    "INSERT INTO audio_presets(id,user_id,kind,name,config_json,created_at,updated_at) "
                    "VALUES ('preset','341','tts','private','{}','now','now')"
                )
            with scoped_context(user_id=342, org_ids=[531]), backend.transaction() as conn:
                assert not conn.execute("SELECT id FROM mediachunks WHERE uuid='child'").fetchall()
                assert not conn.execute("SELECT id FROM audio_presets WHERE id='preset'").fetchall()
            assert db.share_media(mid, "org", org_id=531)
            with scoped_context(user_id=342, org_ids=[531]), backend.transaction() as conn:
                assert conn.execute("SELECT id FROM mediachunks WHERE uuid='child'").fetchone()
                assert not conn.execute("SELECT user_id FROM document_reading_progress").fetchall()
                conn.execute(
                    "INSERT INTO document_reading_progress(media_id,user_id,last_read_at) VALUES (%s,'342','now')",
                    (mid,),
                )
                assert conn.execute("SELECT user_id FROM document_reading_progress").fetchall() == [{"user_id": "342"}]
                assert not conn.execute("SELECT id FROM audio_presets WHERE id='preset'").fetchall()
            with scoped_context(user_id=343), backend.transaction() as conn:
                assert not conn.execute("DELETE FROM mediachunks WHERE uuid='child' RETURNING id").fetchall()
        finally:
            db.release_context_connection()
