"""Regression tests for Collections schema bootstrap SQL."""

import sqlite3
import types
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import schema_once
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseConfig,
    QueryResult,
)
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, _postgres_predicate_matches
from tldw_Server_API.app.core.DB_Management.presentation_render_removals import ensure_render_removals

pytestmark = pytest.mark.unit


def test_fresh_content_items_bootstrap_does_not_readd_declared_columns(
    tmp_path: Path,
) -> None:
    """Fresh SQLite bootstrap must not re-add columns already in CREATE TABLE."""
    backend = SQLiteBackend(
        DatabaseConfig(
            backend_type=BackendType.SQLITE,
            sqlite_path=str(tmp_path / "collections.db"),
        )
    )
    original_execute = backend.execute
    executed_sql: list[str] = []

    def spy_execute(
        self: SQLiteBackend,
        query: str,
        params: tuple[object, ...] | dict[str, object] | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> QueryResult:
        """Record SQL before delegating to the real backend executor."""
        executed_sql.append(query)
        return original_execute(query, params, connection)

    backend.execute = types.MethodType(spy_execute, backend)
    try:
        CollectionsDatabase.from_backend(user_id="1", backend=backend)
    finally:
        backend.get_pool().close_all()

    assert (
        not [  # nosec B101
            sql for sql in executed_sql if "ALTER TABLE CONTENT_ITEMS ADD COLUMN" in " ".join(sql.upper().split())
        ]
    )


def test_schema_memo_verifier_accepts_sqlite_mapping_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second Collections adapter must not replay schema setup."""
    backend = SQLiteBackend(
        DatabaseConfig(
            backend_type=BackendType.SQLITE,
            sqlite_path=str(tmp_path / "memo.db"),
        )
    )
    # Use the installed schema, including the indexes that distinguish an older restore.
    CollectionsDatabase.from_backend(user_id="1", backend=backend).close()

    ensure_calls: list[int] = []
    ensure_render_removals(backend)
    monkeypatch.setattr(
        CollectionsDatabase,
        "_create_schema_tables",
        lambda self: ensure_calls.append(1),
    )
    monkeypatch.setattr(
        CollectionsDatabase,
        "_seed_watchlists_output_templates",
        lambda self: None,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.Collections_DB.ensure_tag_identity",
        lambda *_args: None,
    )
    schema_once.reset("collections")
    try:
        CollectionsDatabase.from_backend(user_id="1", backend=backend)
        CollectionsDatabase.from_backend(user_id="1", backend=backend)
    finally:
        schema_once.reset("collections")
        backend.get_pool().close_all()

    assert ensure_calls == [1]


def test_cached_postgres_adapter_does_not_write_sqlite_fts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached PostgreSQL bootstrap must still disable SQLite-only FTS writes."""
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.Collections_DB.render_removals_ready", lambda _db: True)
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.Collections_DB.output_versions_ready", lambda _db: True)
    executed_sql: list[str] = []
    backend = types.SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        execute=lambda query, *_args: executed_sql.append(query),
    )
    monkeypatch.setattr(CollectionsDatabase, "_initialize_owner_data", lambda self: None)
    key = "cached-postgres-fts-probe"
    monkeypatch.setattr(CollectionsDatabase, "_postgres_schema_state", staticmethod(lambda _backend: (True, True)))
    monkeypatch.setattr(CollectionsDatabase, "_backend_target_key", lambda self, _backend: key)
    CollectionsDatabase._bootstrapped_backend_targets.add(key)
    try:
        db = CollectionsDatabase.from_backend(user_id="1", backend=backend)
        db._update_content_fts_entry(
            1,
            title="Synthetic",
            summary="Synthetic",
            notes=None,
            tags=None,
            metadata_json=None,
        )
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(key)

    assert executed_sql == []


@pytest.mark.parametrize(
    "actual,expected,matched",
    [
        (None, None, True),
        (None, "deleted = FALSE", False),
        ("(((deleted = false)))", "deleted = FALSE", True),
        ("(idempotency_key IS NOT NULL AND deleted) = FALSE", "idempotency_key IS NOT NULL AND deleted = FALSE", False),
        ("deleted = (", "deleted = FALSE", False),
    ],
)
def test_postgres_unique_predicate_preserves_operator_grouping(actual, expected, matched):
    """Catalog expressions must match structurally, including malformed-expression refusal."""
    assert _postgres_predicate_matches(actual, expected) is matched  # nosec B101 -- exact schema predicate admission.


def test_pre_plan_sqlite_database_upgrades_without_rebinding_legacy_items(tmp_path):
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "old.db")))
    try:
        old = CollectionsDatabase.from_backend("alice", backend)
        collection = old.create_media_collection(name="Repeated", kind="conference")
        item = old.add_media_collection_item(collection_id=collection.id, source_url="https://example.test")
        backend.execute("DROP TABLE quick_ingest_plan_attempts")
        backend.execute("DROP TABLE quick_ingest_plan_sources")
        backend.execute("DROP TABLE quick_ingest_plans")
        upgraded = CollectionsDatabase.from_backend("alice", backend)
        new, rows = upgraded.put_quick_ingest_plan("new", {"name": "Repeated", "kind": "conference"},
                                                  [("source", {"source_url": "https://example.test"})])
        assert new != collection.id and rows["source"].id != item.id
        assert upgraded.get_media_collection(collection.id).items[0] == item
    finally:
        backend.get_pool().close_all()


@pytest.mark.parametrize(
    ("table", "column", "index"),
    [
        ("file_artifacts", "export_expires_at", "idx_file_artifacts_export_expires_at"),
        ("content_items", "run_id", "idx_content_items_run"),
    ],
)
def test_restored_historical_collections_upgrade_on_cached_sqlite_path(tmp_path, table, column, index):
    """An in-place restore can preserve every required table and the memoized inode."""
    from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file

    target, snapshot = tmp_path / "owner.db", tmp_path / "legacy.db"
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(target))
    current = SQLiteBackend(config)
    try:
        db = CollectionsDatabase.from_backend("alice", current)
        saved = db.create_file_artifact(file_type="table", title="Original", structured_json="[]", validation_json="{}")
        item = db.upsert_content_item(
            origin="reading",
            title="Article",
            url=None,
            canonical_url=None,
            domain=None,
            summary=None,
            content_hash="legacy",
            word_count=None,
            published_at=None,
        )
        CollectionsDatabase.from_backend("alice", current)
    finally:
        current.get_pool().close_all()
    with closing(sqlite3.connect(target)) as source, closing(sqlite3.connect(snapshot)) as legacy:
        source.backup(legacy)
        legacy.execute(f"DROP INDEX {index}")
        legacy.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    inode = target.stat().st_ino
    restore_sqlite_database_file(source_db_path=str(snapshot), target_db_path=str(target))
    assert target.stat().st_ino == inode  # nosec B101
    restored = SQLiteBackend(config)
    try:
        reopened = CollectionsDatabase.from_backend("alice", restored)
        assert reopened.get_file_artifact(saved.id).title == "Original"  # nosec B101
        assert reopened.get_content_item(item.id).title == "Article"  # nosec B101
        assert restored.execute("SELECT name FROM sqlite_master WHERE type='index' AND name=?", (index,)).first  # nosec B101
    finally:
        restored.get_pool().close_all()


def test_postgres_partial_migration_failure_evicts_memo_and_retries_until_final_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial PG migration failure on a restored snapshot must evict the cached key and defer the revision index."""
    steps: list[str] = []
    key = "restored-pg-snapshot-target"
    attempts = 0
    state = {"audiobook_revision": False}

    class _FakePgBackend:
        backend_type = BackendType.POSTGRESQL

        def connect(self) -> object:
            return object()

        def disconnect(self, _conn: object) -> None:
            return None

        def transaction(self, connection: object = None):
            del connection
            return nullcontext(object())

        def execute(self, query: str, *_args: object, **_kwargs: object) -> QueryResult:
            if "idx_audiobook_projects_pending_id" in query:
                steps.append("pending_index")
                state["audiobook_revision"] = True
            return QueryResult(rows=[], rowcount=0)

    backend = _FakePgBackend()

    def fake_create_tables(self: CollectionsDatabase) -> None:
        del self
        steps.append("create_tables")

    def fake_tag_identity(_backend: object, _spec: object) -> None:
        nonlocal attempts
        attempts += 1
        steps.append(f"tag_identity:{attempts}")
        if attempts == 1:
            raise RuntimeError("interrupted tag identity")

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.Collections_DB.render_removals_ready", lambda _db: True)
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.Collections_DB.output_versions_ready", lambda _db: True)
    monkeypatch.setattr(CollectionsDatabase, "_backend_target_key", staticmethod(lambda _backend: key))
    monkeypatch.setattr(
        CollectionsDatabase,
        "_postgres_schema_state",
        staticmethod(lambda _backend: (True, state["audiobook_revision"])),
    )
    monkeypatch.setattr(CollectionsDatabase, "_create_schema_tables", fake_create_tables)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.Collections_DB.ensure_tag_identity",
        fake_tag_identity,
    )
    monkeypatch.setattr(CollectionsDatabase, "_initialize_owner_data", lambda self: None)

    CollectionsDatabase._bootstrapped_backend_targets.add(key)
    try:
        with pytest.raises(RuntimeError, match="interrupted tag identity"):
            CollectionsDatabase.from_backend(user_id="1", backend=backend)

        assert key not in CollectionsDatabase._bootstrapped_backend_targets  # nosec B101
        assert state["audiobook_revision"] is False  # nosec B101
        assert steps == ["create_tables", "tag_identity:1"]  # nosec B101

        # Even if a subsequent probe saw audiobook_revision=True, the evicted key still forces a retry.
        state["audiobook_revision"] = True
        db = CollectionsDatabase.from_backend(user_id="1", backend=backend)
        assert db._backend is backend  # nosec B101
        assert key in CollectionsDatabase._bootstrapped_backend_targets  # nosec B101
        assert steps == [  # nosec B101
            "create_tables",
            "tag_identity:1",
            "create_tables",
            "tag_identity:2",
            "pending_index",
        ]
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(key)
