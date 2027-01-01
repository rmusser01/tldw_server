"""Persisted media and keyword search must reflect the last committed source state."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
    reset_schema_verification_cache,
)
from tldw_Server_API.app.core.RAG.rag_service import synonyms_registry
from tldw_Server_API.app.core.Sync.server_sync_processor import ServerSyncProcessor
from tldw_Server_API.app.core.Sync.Sync_Client import ClientSyncEngine


def _media_hits(db, query):
    return [
        row[0]
        for row in db.get_connection().execute(
            "SELECT rowid FROM media_fts WHERE media_fts MATCH ? ORDER BY rowid",
            (query,),
        )
    ]


def _keyword_hits(db, query):
    return [
        row[0]
        for row in db.get_connection().execute(
            "SELECT rowid FROM keyword_fts WHERE keyword_fts MATCH ? ORDER BY rowid",
            (query,),
        )
    ]


def _add(db, title, content):
    return db.add_media_with_keywords(title=title, content=content, media_type="text", keywords=[])


@pytest.fixture
def aliases(monkeypatch):
    dictionary = {"original": ["firstalias"], "edited": ["secondalias"]}
    monkeypatch.setattr(synonyms_registry, "get_corpus_synonyms", lambda corpus: dictionary)
    return dictionary


def test_media_edit_and_version_rollback_remove_the_aliases_actually_indexed(file_db, aliases):
    db = file_db
    media_id, _, _ = _add(db, "Report", "original")
    assert _media_hits(db, "firstalias") == [media_id]
    aliases["original"] = ["replacementalias"]
    db.apply_media_item_update(media_id=media_id, fields={"content": "edited"})
    assert _media_hits(db, "original OR firstalias") == []
    assert _media_hits(db, "edited AND secondalias") == [media_id]

    aliases["edited"] = []
    assert not db.rollback_to_version(media_id, 1).get("error")
    assert _media_hits(db, "edited OR secondalias") == []
    assert _media_hits(db, "original AND replacementalias") == [media_id]


@pytest.mark.parametrize("direction", ["push", "pull"])
def test_sync_replaces_media_and_keyword_postings_across_delete_and_restore(
    file_db,
    tmp_path,
    aliases,
    direction,
):
    db = file_db
    mid, media_uuid, _ = _add(db, "Oldtitle", "original")
    kid, keyword_uuid = db.add_keyword("oldkeyword")
    aliases["original"] = []
    server = ServerSyncProcessor(db=db, user_id="owner", requesting_client_id="remote")
    client = ClientSyncEngine(db, "https://example.test", "local", str(tmp_path / "sync.json"))

    def apply(entity, entity_uuid, operation, version, payload):
        event = {
            "change_id": version,
            "entity": entity,
            "entity_uuid": entity_uuid,
            "operation": operation,
            "version": version,
            "client_id": "remote",
            "timestamp": "2026-01-01T00:00:00Z",
            "payload": json.dumps(payload),
        }
        if direction == "push":
            success, errors = server.apply_client_changes_batch([event])
            assert success, errors
        else:
            assert client._apply_remote_changes_batch([event])

    apply("Media", media_uuid, "update", 2, {"content": "edited"})
    apply("Keywords", keyword_uuid, "update", 2, {"keyword": "newkeyword"})
    assert _media_hits(db, "original OR firstalias") == []
    assert _media_hits(db, "oldtitle AND edited AND secondalias") == [mid]
    assert _keyword_hits(db, "oldkeyword") == []
    assert _keyword_hits(db, "newkeyword") == [kid]

    apply("Media", media_uuid, "delete", 3, {"deleted": 1})
    apply("Keywords", keyword_uuid, "delete", 3, {"deleted": 1})
    assert _media_hits(db, "edited OR secondalias") == []
    assert _keyword_hits(db, "newkeyword") == []

    apply("Media", media_uuid, "update", 4, {"deleted": 0})
    apply("Keywords", keyword_uuid, "update", 4, {"deleted": 0})
    assert _media_hits(db, "edited AND secondalias") == [mid]
    assert _keyword_hits(db, "newkeyword") == [kid]


def _legacy_store(db):
    mid, _, _ = _add(db, "report", "original")
    deleted, _, _ = _add(db, "deletedterm", "deletedbody")
    db.soft_delete_media(deleted)
    staged, _, _ = _add(db, "stagedterm", "stagedbody")
    db.get_connection().execute(
        "UPDATE Media SET system_operation_id='pending', system_operation_kind='shared_workspace_clone', "
        "system_source_identity='source', system_content_hash=?, version=version+1 WHERE id=?",
        ("a" * 64, staged),
    )
    kid, _ = db.add_keyword("activekeyword")
    db.add_keyword("deletedkeyword")
    db.soft_delete_keyword("deletedkeyword")
    # These are the production external-content declarations before the repair.
    db.get_connection().executescript("""
        DROP TABLE media_fts;
        DROP TABLE keyword_fts;
        CREATE VIRTUAL TABLE media_fts USING fts5(title, content, content='Media', content_rowid='id');
        CREATE VIRTUAL TABLE keyword_fts USING fts5(keyword, content='Keywords', content_rowid='id');
        INSERT INTO media_fts(rowid, title, content) SELECT id, title, 'obsolete' FROM Media;
        INSERT INTO keyword_fts(rowid, keyword) SELECT id, 'stalekeyword' FROM Keywords;
    """)
    reset_schema_verification_cache()
    return mid, kid


def test_reopen_repairs_external_indexes_once_and_preserves_visibility(file_db, aliases):
    mid, kid = _legacy_store(file_db)
    path = file_db.db_path_str
    file_db.close_connection()
    db = MediaDatabase(db_path=path, client_id="reopen")
    try:
        assert _media_hits(db, "obsolete OR deletedterm OR stagedterm") == []
        assert _media_hits(db, "original AND firstalias") == [mid]
        assert _keyword_hits(db, "stalekeyword OR deletedkeyword") == []
        assert _keyword_hits(db, "activekeyword") == [kid]
        assert db.mark_as_trash(mid)
        assert MediaDatabase.search_media_db(db, search_query="firstalias")[1] == 0
        assert db.restore_from_trash(mid)
        assert MediaDatabase.search_media_db(db, search_query="firstalias")[1] == 1
    finally:
        db.close_connection()

    # A new process opening the repaired file must not reindex with today's dictionary.
    aliases["original"] = ["newalias"]
    reset_schema_verification_cache()
    db = MediaDatabase(db_path=path, client_id="next-open")
    try:
        assert _media_hits(db, "firstalias") == [mid]
        assert _media_hits(db, "newalias") == []
    finally:
        db.close_connection()


def test_failed_repair_rolls_back_both_indexes_and_next_open_retries(file_db, aliases):
    mid, kid = _legacy_store(file_db)
    conn = file_db.get_connection()

    def interrupt_keyword_backfill(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_INSERT and table == "keyword_fts":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(interrupt_keyword_backfill)
    try:
        with pytest.raises(DatabaseError):
            file_db._initialize_schema()
    finally:
        conn.set_authorizer(None)
    assert mid in _media_hits(file_db, "obsolete")
    assert kid in _keyword_hits(file_db, "stalekeyword")
    file_db._initialize_schema()
    assert _media_hits(file_db, "original AND firstalias") == [mid]
    assert _keyword_hits(file_db, "activekeyword") == [kid]


def test_claims_bootstrap_failure_cannot_bypass_required_index_repair(file_db, aliases, monkeypatch):
    mid, _ = _legacy_store(file_db)
    # Claims setup is mandatory. FTS repair must already be durable when it fails.
    with monkeypatch.context() as patch:
        patch.setattr(file_db, "_CLAIMS_TABLE_SQL", "invalid sql")
        with pytest.raises(DatabaseError, match="syntax error"):
            file_db._initialize_schema()
    with closing(sqlite3.connect(file_db.db_path_str)) as reader:
        sql = "SELECT rowid FROM media_fts WHERE media_fts MATCH ? ORDER BY rowid"
        assert reader.execute(sql, ("original AND firstalias",)).fetchall() == [(mid,)]
        assert reader.execute(sql, ("obsolete",)).fetchall() == []
    file_db._initialize_schema()


def test_repeated_sync_refresh_preserves_bm25_scores_and_order(file_db):
    db = file_db
    mid, media_uuid, _ = _add(db, "needle", "needle needle")
    other, _, _ = _add(db, "other", "needle")
    _add(db, "unrelated", "sample")

    def ranked_results():
        rows, count = MediaDatabase.search_media_db(db, search_query="needle", sort_by="relevance")
        assert count == 2
        return [(row["id"], row["relevance_score"]) for row in rows]

    before = ranked_results()
    assert [item[0] for item in before] == [mid, other]
    with db.transaction() as conn:
        for _ in range(2):
            db.sync_refresh_fts_for_entity(
                conn,
                entity="Media",
                entity_uuid=media_uuid,
                operation="update",
                payload={"title": "needle"},
            )
    assert ranked_results() == before
