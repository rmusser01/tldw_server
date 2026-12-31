"""Migration tests for Collections reader metadata."""

from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.schema.bootstrap import ensure_media_schema

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("rebuild", [False, True], ids=["core", "post-core"])
def test_media_first_reader_bootstrap(tmp_path: Path, rebuild: bool) -> None:
    """Opening Collections after either Media bootstrap needs triggers, but no column changes."""
    path = str(tmp_path / "shared.db")
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
    media = MediaDatabase(db_path=path, client_id="media-first", backend=backend)
    try:
        if rebuild:
            # On an up-to-date Media DB the post-core fallback creates missing tables.
            backend.execute("DROP TABLE content_items")
            ensure_media_schema(media)
        insert = """INSERT INTO content_items (id, user_id, origin, created_at, updated_at)
                    VALUES (?, '1', 'feed', '2026-01-01', '2026-01-01')"""
        backend.execute(insert, (1,))
        with patch.object(backend, "execute", wraps=backend.execute) as execute:
            store = CollectionsDatabase.from_backend("1", backend)
        statements = [" ".join(call.args[0].upper().split()) for call in execute.call_args_list]
        assert not [sql for sql in statements if "ALTER TABLE CONTENT_ITEMS ADD COLUMN" in sql]
        backend.execute(insert, (2,))
        articles = [store.get_content_item(item_id) for item_id in (1, 2)]
        assert len({UUID(article.uid) for article in articles}) == 2
        assert all(article.read_version == 0 for article in articles)
        with backend.transaction() as conn:
            rows = store.reader_articles(tuple(article.uid for article in articles), connection=conn)
            assert [row["filing_version"] for row in rows] == [None, None]
    finally:
        media.close_connection()
        backend.get_pool().close_all()


@pytest.mark.parametrize("declared", [False, True], ids=["legacy", "declared"])
def test_reader_upgrade_keeps_article_decisions_across_restarts(tmp_path: Path, declared: bool) -> None:
    """Upgrade old rows and accept old writers even if the base DDL already ran."""
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "legacy.db"))
    backend = SQLiteBackend(config)
    prior_uid = "61a68ea4-cad2-44cc-af96-275cfaca0ab7"
    try:
        backend.create_tables("""
            CREATE TABLE content_items (
                id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, origin TEXT NOT NULL,
                url TEXT, canonical_url TEXT, domain TEXT, title TEXT, summary TEXT,
                content_hash TEXT, word_count INTEGER, published_at TEXT, status TEXT,
                favorite INTEGER NOT NULL DEFAULT 0, metadata_json TEXT, media_id INTEGER,
                job_id INTEGER, run_id INTEGER, read_at TEXT, created_at TEXT, updated_at TEXT
            );
            INSERT INTO content_items (id, user_id, origin, status, favorite, created_at, updated_at)
                VALUES (1, '1', 'feed', 'archived', 1, '2026-01-01', '2026-01-02'),
                       (2, '2', 'feed', 'read', 0, '2026-01-01', '2026-01-03');
            """)
        if declared:
            backend.create_tables("""
                ALTER TABLE content_items ADD COLUMN uid TEXT;
                ALTER TABLE content_items ADD COLUMN read_version BIGINT NOT NULL DEFAULT 0;
                ALTER TABLE content_items ADD COLUMN filing_version BIGINT;
                """)
            backend.execute("UPDATE content_items SET uid=?, read_version=7, filing_version=4 WHERE id=1", (prior_uid,))
        store = CollectionsDatabase.from_backend("1", backend)
        first = store.get_content_item(1)
        assert UUID(first.uid).version == 4
        if declared:
            assert first.uid == prior_uid
        assert first.read_version == (7 if declared else 0)
        with backend.transaction() as conn:
            store.apply_article_read(first.uid, first.read_version, True, connection=conn)
        backend.execute("INSERT INTO content_items (id, user_id, origin) VALUES (3, '1', 'feed')")
        added = store.get_content_item(3)
        assert UUID(added.uid) != UUID(first.uid)
        assert added.read_version == 0
        with pytest.raises(UniqueConstraintError):
            backend.execute("UPDATE content_items SET uid=? WHERE id=3", (first.uid,))
        backend.execute("UPDATE content_items SET uid=? WHERE id=2", (first.uid,))
    finally:
        backend.get_pool().close_all()

    for _ in range(2):
        backend = SQLiteBackend(config)
        try:
            store = CollectionsDatabase.from_backend("1", backend)
            current = store.get_content_item(1)
            assert current.uid == first.uid and current.read_version == first.read_version + 1
            assert current.favorite and current.status == "archived" and current.read_at
            assert store.get_content_item(3).uid == added.uid
            with backend.transaction() as conn:
                article = store.reader_articles((first.uid,), connection=conn)[0]
                assert article["filing_version"] == (4 if declared else None)
            with pytest.raises(KeyError):
                store.get_content_item(2)
            other = CollectionsDatabase.from_backend("2", backend).get_content_item(2)
            assert other.uid == first.uid
            assert other.status == "saved" and other.read_at == "2026-01-03"
        finally:
            backend.get_pool().close_all()
