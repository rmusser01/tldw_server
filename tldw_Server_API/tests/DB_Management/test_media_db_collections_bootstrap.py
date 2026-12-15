"""Exercise SQLite Collections initialization through the Media DB entry point."""

import re
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

pytestmark = pytest.mark.integration

_COLLECTIONS_OBJECTS = {
    "output_templates",
    "idx_output_templates_user",
    "ux_output_templates_user_name",
    "reading_highlights",
    "idx_highlights_user_item",
    "collection_tags",
    "content_items",
    "ux_content_items_user_canonical",
    "ux_content_items_user_hash",
    "idx_content_items_user_updated",
    "idx_content_items_user_domain",
    "idx_content_items_job",
    "idx_content_items_run",
    "content_item_tags",
    "content_items_fts",
}


def test_fresh_media_db_installs_each_collections_object_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Trace real bootstrap DDL, including redundant CREATE IF NOT EXISTS attempts."""
    statements: list[str] = []
    initialize = MediaDatabase._initialize_schema

    def traced_initialize(db: MediaDatabase) -> None:
        conn = db.get_connection()
        conn.set_trace_callback(statements.append)
        try:
            initialize(db)
        finally:
            conn.set_trace_callback(None)

    monkeypatch.setattr(MediaDatabase, "_initialize_schema", traced_initialize)
    MediaDatabase(str(tmp_path / "fresh.db"), client_id="71").close_connection()
    create = re.compile(r"CREATE (?:UNIQUE |VIRTUAL )?(?:TABLE|INDEX) (?:IF NOT EXISTS )?(\w+)", re.I)
    names = Counter(
        match[1]
        for statement in statements
        if (match := create.match(statement.strip())) and match[1] in _COLLECTIONS_OBJECTS
    )
    assert names == Counter(_COLLECTIONS_OBJECTS)


def _schema(conn: sqlite3.Connection) -> dict[str, str]:
    """Inspect the Media DB schema before the Collections adapter can repair it."""
    return {
        name: sql for name, sql in conn.execute("SELECT name, sql FROM sqlite_master") if name in _COLLECTIONS_OBJECTS
    }


@pytest.mark.parametrize("initial", ["fresh", "current", "v26"])
def test_collections_schema_and_writes_after_bootstrap(tmp_path: Path, initial: str) -> None:
    """Opening a current or migrating store must repair missing tables, indexes and FTS."""
    path = str(tmp_path / "media.db")
    db = MediaDatabase(path, client_id="71")
    try:
        conn = db.get_connection()
        expected = _schema(conn)
        assert expected.keys() == _COLLECTIONS_OBJECTS
        if initial != "fresh":
            conn.executescript(
                """
                DROP TABLE output_templates;
                DROP TABLE reading_highlights;
                DROP TABLE content_items_fts;
                DROP INDEX ux_content_items_user_hash;
                """
            )
            if initial == "v26":
                conn.executescript(
                    """
                    DROP TABLE claims_cluster_publication_receipts;
                    DROP TABLE claims_cluster_publication_heads;
                    UPDATE schema_version SET version = 26;
                    """
                )
            db.close_connection()
            db = MediaDatabase(path, client_id="71")
            conn = db.get_connection()
            assert db._get_db_version(conn) == db._CURRENT_SCHEMA_VERSION
            assert _schema(conn) == expected

        collections = CollectionsDatabase.from_backend("71", db.backend)
        item = collections.upsert_content_item(
            origin="reading",
            url=None,
            canonical_url=None,
            domain=None,
            title="Bootstrap",
            summary="Example",
            content_hash="sample",
            word_count=1,
            published_at=None,
            tags=["sqlite"],
        )
        highlight = collections.create_highlight(item.id, "Example", 0, 7, None, None)
        template = collections.create_output_template("Example", "reading", "markdown", "body", None, False)

        assert collections.get_content_item(item.id).title == "Bootstrap"
        assert collections.get_highlight(highlight.id).item_id == item.id
        assert collections.get_output_template(template.id).body == "body"
        assert (
            conn.execute("SELECT rowid FROM content_items_fts WHERE content_items_fts MATCH 'Bootstrap'").fetchone()[0]
            == item.id
        )
    finally:
        db.close_connection()
