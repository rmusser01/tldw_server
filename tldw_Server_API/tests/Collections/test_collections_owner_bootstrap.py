"""Shared Collections bootstrap must prepare each owner's data on both native stores."""

import json
import multiprocessing
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management import schema_once
from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


def _open_cold_collections(config, owner, start):
    """Use the real constructor and a one-slot connection pool in a fresh process."""
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        start.wait(timeout=30)
        db = CollectionsDatabase.from_backend(owner, backend)
        db.create_output_template(
            name="Worker marker", type_="summary", format_="markdown", body=owner, description=None, is_default=False
        )
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
def test_concurrent_first_postgres_processes_with_one_connection(pg_database_config, monkeypatch):
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    cfg = replace(pg_database_config, pool_size=1, max_overflow=0, pool_timeout=5)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(2)
    workers = [ctx.Process(target=_open_cold_collections, args=(cfg, owner, start)) for owner in ("owner-a", "owner-b")]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
        assert [worker.exitcode for worker in workers] == [0, 0]  # nosec B101
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    backend = DatabaseBackendFactory.create_backend(cfg)
    try:
        for owner in ("owner-a", "owner-b"):
            db = CollectionsDatabase.from_backend(owner, backend)
            assert db.get_output_template_by_name("Worker marker").body == owner  # nosec B101
    finally:
        backend.get_pool().close_all()


@pytest.fixture(params=["sqlite", "postgres"])
def shared_store(request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig

    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared.sqlite"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
@pytest.mark.parametrize("order", [("101", "202"), ("202", "101")])
def test_shared_database_initializes_each_owner_in_arrival_order(shared_store, order, tmp_path, monkeypatch):

    directory = tmp_path / "catalog"
    directory.mkdir()
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(directory))
    monkeypatch.setitem(settings, "WATCHLISTS_SEED_OUTPUT_TEMPLATES", False)
    monkeypatch.setattr(CollectionsDatabase, "_bootstrapped_backend_targets", set())
    owners = {owner: CollectionsDatabase.from_backend(owner, shared_store) for owner in order}
    books = {
        owner: db.create_audiobook_project(
            project_id=None,
            title=owner,
            source_ref=None,
            status="draft",
            settings_json=json.dumps({"project_id": "legacy-" + owner}),
        )
        for owner, db in owners.items()
    }
    preservable = owners[order[0]].create_output_template(
        name="untouched",
        type_="summary",
        format_="md",
        body="Kept private",
        description=None,
        is_default=False,
        metadata_json=json.dumps({"seeded_from": "watchlists_templates", "seeded_locked": True}),
    )
    (directory / "starter.md").write_text("Shared starter", encoding="utf-8")
    (directory / "untouched.md").write_text("Library body", encoding="utf-8")
    settings["WATCHLISTS_SEED_OUTPUT_TEMPLATES"] = True
    schema_once.reset("collections")
    CollectionsDatabase._bootstrapped_backend_targets.clear()

    first, second = order
    first_db = CollectionsDatabase.from_backend(first, shared_store)
    assert first_db.get_audiobook_project_by_project_id("legacy-" + first).id == books[first].id  # nosec B101
    assert owners[second].get_audiobook_project(books[second].id).project_id is None  # nosec B101
    second_db = CollectionsDatabase.from_backend(second, shared_store)
    assert second_db.get_audiobook_project_by_project_id("legacy-" + second).id == books[second].id  # nosec B101
    assert first_db.get_output_template_by_name("untouched") == preservable  # nosec B101
    assert second_db.get_output_template_by_name("untouched").body == "Library body"  # nosec B101
    copies = [db.get_output_template_by_name("starter") for db in (first_db, second_db)]
    assert copies[0].id != copies[1].id  # nosec B101
    for owner, template in zip(order, copies, strict=True):
        reopened = CollectionsDatabase.from_backend(owner, shared_store)
        assert reopened.get_output_template_by_name("starter") == template  # nosec B101
        assert reopened.get_audiobook_project_by_project_id("legacy-" + owner).id == books[owner].id  # nosec B101
        with pytest.raises(KeyError):
            reopened.get_audiobook_project_by_project_id("legacy-" + next(other for other in order if other != owner))


@pytest.mark.integration
def test_owner_edit_survives_inflight_seed_refresh(shared_store, tmp_path, monkeypatch):

    directory = tmp_path / "catalog"
    directory.mkdir()
    template = directory / "starter.md"
    template.write_text("First catalog body", encoding="utf-8")
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(directory))
    monkeypatch.setitem(settings, "WATCHLISTS_SEED_OUTPUT_TEMPLATES", True)
    writer = CollectionsDatabase.from_backend("101", shared_store)
    original = writer.get_output_template_by_name("starter")
    locked = {**json.loads(original.metadata_json), "seeded_locked": True}
    template.write_text("New catalog body", encoding="utf-8")
    read_template = CollectionsDatabase.get_output_template_by_name
    edits = []

    def edit_after_read(store, name):
        observed = read_template(store, name)
        if store is not writer and name == "starter" and not edits:
            edits.append(
                writer.update_output_template(
                    original.id,
                    {"body": "Draft from owner", "metadata_json": json.dumps(locked), "is_default": True},
                )
            )
        return observed

    monkeypatch.setattr(CollectionsDatabase, "get_output_template_by_name", edit_after_read)
    reopened = CollectionsDatabase.from_backend("101", shared_store)
    assert reopened.get_output_template(original.id) == edits[0]  # nosec B101


@pytest.mark.integration
def test_warm_owner_reads_only_changed_legacy_settings_and_catalog_names(shared_store, tmp_path, monkeypatch):

    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "starter.md").write_text("Catalog body", encoding="utf-8")
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(catalog))
    monkeypatch.setitem(settings, "WATCHLISTS_SEED_OUTPUT_TEMPLATES", True)
    db = CollectionsDatabase.from_backend("101", shared_store)
    for index in range(20):
        db.create_output_template(f"Custom {index}", "summary", "md", "Kept", None, False)
        old = db.create_audiobook_project(
            project_id=None,
            title=str(index),
            source_ref=None,
            status="draft",
            settings_json='{"format":"m4b"}' if index % 2 else "{malformed",
        )
    CollectionsDatabase.from_backend("101", shared_store)
    read_sizes = []
    execute = shared_store.execute

    def record_reads(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        sql = " ".join(query.lower().split())
        if sql.startswith("select") and ("from audiobook_projects" in sql or "from output_templates" in sql):
            read_sizes.append(len(result.rows))
        return result

    monkeypatch.setattr(shared_store, "execute", record_reads)
    CollectionsDatabase.from_backend("101", shared_store)
    db.update_audiobook_project_status(old.id, status="draft", settings_json='{"project_id":"now-available"}')
    reopened = CollectionsDatabase.from_backend("101", shared_store)
    assert reopened.get_audiobook_project_by_project_id("now-available").id == old.id  # nosec B101
    assert max(read_sizes) == 1  # nosec B101


@pytest.mark.integration
def test_explicit_ensure_preserves_legacy_lookup_and_actual_affected_count(shared_store):
    db = CollectionsDatabase.from_backend("101", shared_store)
    first, second = (
        db.create_audiobook_project(
            project_id=None,
            title=name,
            source_ref=None,
            status="draft",
            settings_json='{"project_id":"' + name + '"}',
        )
        for name in ("first", "second")
    )
    assert db._backfill_audiobook_project_ids() == 2  # nosec B101
    assert db.get_audiobook_project_by_project_id("first").id == first.id  # nosec B101
    assert db.get_audiobook_project_by_project_id("second").id == second.id  # nosec B101
    assert db._backfill_audiobook_project_ids() == 0  # nosec B101
    third = db.create_audiobook_project(
        project_id=None,
        title="Third",
        source_ref=None,
        status="draft",
        settings_json='{"project_id":"third"}',
    )
    db.ensure_schema()
    assert db.get_audiobook_project_by_project_id("third").id == third.id  # nosec B101


@pytest.mark.integration
def test_audiobook_repair_uses_current_settings_and_counts_only_applied_writes(shared_store, monkeypatch):
    db = CollectionsDatabase.from_backend("101", shared_store)
    book = db.create_audiobook_project(
        project_id=None,
        title="Book",
        source_ref=None,
        status="draft",
        settings_json='{"project_id":"from-old-edit"}',
    )
    execute = shared_store.execute
    changed = []

    def edit_after_read(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if "FROM audiobook_projects" in query and "settings_json" in query and not changed:
            changed.append(True)
            db.update_audiobook_project_status(book.id, status="ready", settings_json='{"project_id":"from-new-edit"}')
        return result

    monkeypatch.setattr(shared_store, "execute", edit_after_read)
    assert db._backfill_audiobook_project_ids() == 0  # nosec B101
    assert db.get_audiobook_project(book.id).project_id is None  # nosec B101
    assert db._backfill_audiobook_project_ids() == 1  # nosec B101
    assert db.get_audiobook_project_by_project_id("from-new-edit").id == book.id  # nosec B101


@pytest.mark.integration
def test_new_owner_process_repairs_lookup_index_and_warm_opens_skip_global_lock(pg_database_config, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, max_overflow=0))
    monkeypatch.setattr(CollectionsDatabase, "_bootstrapped_backend_targets", set())
    try:
        CollectionsDatabase.from_backend("101", backend)
        backend.execute("DROP INDEX idx_audiobook_projects_project_id")
        CollectionsDatabase._bootstrapped_backend_targets.clear()
        CollectionsDatabase.from_backend("202", backend)
        assert backend.execute("SELECT to_regclass('public.idx_audiobook_projects_project_id') IS NOT NULL").scalar  # nosec B101
        monkeypatch.setattr(backend, "connect", lambda: pytest.fail("Warm owner acquired a schema connection"))
        CollectionsDatabase.from_backend("101", backend)
        CollectionsDatabase.from_backend("202", backend)
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
def test_historical_schema_preserves_books_and_repairs_escaped_json_keys(shared_store):

    db = CollectionsDatabase.from_backend("101", shared_store)
    old = db.create_audiobook_project(
        project_id=None,
        title="Historical book",
        source_ref="retained",
        status="draft",
        settings_json=r'{"project\u005fid":"escaped-legacy"}',
    )
    shared_store.execute("DROP INDEX idx_audiobook_projects_pending_id")
    shared_store.execute("ALTER TABLE audiobook_projects DROP COLUMN project_id_checked_at")
    upgraded = CollectionsDatabase.from_backend("101", shared_store)
    assert upgraded.get_audiobook_project_by_project_id("escaped-legacy") == replace(old, project_id="escaped-legacy")  # nosec B101


@pytest.mark.integration
def test_failed_schema_migration_can_be_retried_with_one_connection(pg_database_config, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(
        replace(pg_database_config, pool_size=1, max_overflow=0, pool_timeout=4)
    )
    migrate = CollectionsDatabase._create_schema_tables
    attempts = []

    def interrupted(store):
        attempts.append(store.user_id)
        migrate(store)
        if len(attempts) == 1:
            raise RuntimeError("interrupted first deployment")

    monkeypatch.setattr(CollectionsDatabase, "_create_schema_tables", interrupted)
    monkeypatch.setattr(CollectionsDatabase, "_bootstrapped_backend_targets", set())
    try:
        with pytest.raises(RuntimeError, match="interrupted first deployment"):
            CollectionsDatabase.from_backend("101", backend)
        reopened = CollectionsDatabase.from_backend("202", backend)
        assert reopened.list_audiobook_projects() == []  # nosec B101
        assert attempts == ["101", "202"]  # nosec B101
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
def test_in_place_legacy_sqlite_restore_retains_public_audiobook_lookup(tmp_path):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file

    live = tmp_path / "live.sqlite"
    archive = tmp_path / "archived.sqlite"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(live))
    )
    try:
        db = CollectionsDatabase.from_backend("101", backend)
        book = db.create_audiobook_project(
            project_id=None,
            title="Restored",
            source_ref=None,
            status="draft",
            settings_json='{"project_id":"recover-me"}',
        )
        restore_sqlite_database_file(source_db_path=str(live), target_db_path=str(archive))
        with sqlite3.connect(archive) as archived:
            archived.execute("DROP INDEX idx_audiobook_projects_pending_id")
            archived.execute("ALTER TABLE audiobook_projects DROP COLUMN project_id_checked_at")
        for _ in range(2):
            db = CollectionsDatabase.from_backend("101", backend)
        assert db.get_audiobook_project_by_project_id("recover-me").id == book.id  # nosec B101
        inode = live.stat().st_ino
        restore_sqlite_database_file(source_db_path=str(archive), target_db_path=str(live))
        assert live.stat().st_ino == inode  # nosec B101
        reopened = CollectionsDatabase.from_backend("101", backend)
        assert reopened.get_audiobook_project_by_project_id("recover-me").id == book.id  # nosec B101
        assert reopened.update_audiobook_project_status(book.id, status="ready", settings_json="{}").status == "ready"  # nosec B101
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
def test_shared_media_page_matches_owner_detail_reads(shared_store):
    """Both backends must return just the requested owner's ordered children."""
    db = CollectionsDatabase.from_backend("101", shared_store)
    other = CollectionsDatabase.from_backend("202", shared_store)
    private = other.create_media_collection(name="Private", kind="conference")
    other.add_media_collection_item(collection_id=private.id, source_url="https://example.org/private")
    ids = [db.create_media_collection(name=name, kind="conference").id for name in ("A", "B")]
    for collection_id in ids:
        for ordinal in (2, 1):
            db.add_media_collection_item(
                collection_id=collection_id, ordinal=ordinal, source_url=f"https://example.org/{ordinal}"
            )
    page, total = db.list_media_collections()
    assert total == 2
    assert page == [db.get_media_collection(key) for key in reversed(ids)]
    with pytest.raises(KeyError, match="media_collection_not_found"):
        db.delete_media_collection(private.id)
