import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Watchlists import template_store

pytestmark = pytest.mark.unit


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch):
    template_dir = tmp_path / "watchlists_templates"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "seeded.md").write_text("Seeded {{ title }}", encoding="utf-8")
    (template_dir / "seeded.meta.json").write_text(json.dumps({"description": "Seeded template"}), encoding="utf-8")
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(template_dir))

    base_dir = tmp_path / "users"
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(base_dir), raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    return template_dir


def test_seed_watchlists_templates_into_outputs(seeded_db):
    cdb = CollectionsDatabase.for_user(user_id=901)
    items, total = cdb.list_output_templates(q=None, limit=50, offset=0)
    assert total >= 1
    seeded = next((tpl for tpl in items if tpl.name == "seeded"), None)
    assert seeded is not None
    assert seeded.format == "md"
    meta = json.loads(seeded.metadata_json or "{}")
    assert meta.get("seeded_from") == "watchlists_templates"

    # Seeding should be idempotent
    cdb_again = CollectionsDatabase.for_user(user_id=901)
    items_again, total_again = cdb_again.list_output_templates(q=None, limit=50, offset=0)
    names = [tpl.name for tpl in items_again]
    assert names.count("seeded") == 1


def test_output_templates_search_case_insensitive_sqlite(seeded_db):
    cdb = CollectionsDatabase.for_user(user_id=902)
    cdb.create_output_template(
        name="CaseTemplate",
        type_="summary",
        format_="md",
        body="Body",
        description="Mixed Case Template",
        is_default=False,
    )
    items, total = cdb.list_output_templates(q="casetemplate", limit=10, offset=0)
    assert total >= 1
    assert any(tpl.name == "CaseTemplate" for tpl in items)


def test_seed_watchlists_templates_refresh_updates_output_templates(seeded_db):
    template_dir = seeded_db
    cdb = CollectionsDatabase.for_user(user_id=903)
    seeded = cdb.get_output_template_by_name("seeded")
    assert seeded.body == "Seeded {{ title }}"
    assert seeded.description == "Seeded template"

    (template_dir / "seeded.md").write_text("Updated {{ title }}", encoding="utf-8")
    (template_dir / "seeded.meta.json").write_text(json.dumps({"description": "Updated template"}), encoding="utf-8")

    cdb_refresh = CollectionsDatabase.for_user(user_id=903)
    refreshed = cdb_refresh.get_output_template_by_name("seeded")
    assert refreshed.body == "Updated {{ title }}"
    assert refreshed.description == "Updated template"
    meta = json.loads(refreshed.metadata_json or "{}")
    assert meta.get("seeded_from") == "watchlists_templates"


def test_seed_watchlists_templates_refresh_format_change_md_to_html(seeded_db):
    template_dir = seeded_db
    cdb = CollectionsDatabase.for_user(user_id=904)
    seeded = cdb.get_output_template_by_name("seeded")
    assert seeded.format == "md"

    (template_dir / "seeded.md").unlink(missing_ok=True)
    (template_dir / "seeded.html").write_text("<h1>{{ title }}</h1>", encoding="utf-8")
    (template_dir / "seeded.meta.json").write_text(
        json.dumps({"description": "Seeded HTML template"}), encoding="utf-8"
    )

    cdb_refresh = CollectionsDatabase.for_user(user_id=904)
    refreshed = cdb_refresh.get_output_template_by_name("seeded")
    assert refreshed.format == "html"
    assert refreshed.type == "newsletter_html"
    assert refreshed.body == "<h1>{{ title }}</h1>"
    assert refreshed.description == "Seeded HTML template"


def test_seed_watchlists_templates_does_not_override_user_template(seeded_db, monkeypatch):
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")

    cdb = CollectionsDatabase.for_user(user_id=905)
    cdb.create_output_template(
        name="seeded",
        type_="briefing_markdown",
        format_="md",
        body="User body",
        description="User description",
        is_default=False,
    )
    row = cdb.get_output_template_by_name("seeded")
    assert json.loads(row.metadata_json or "{}").get("seeded_from") is None

    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "true")
    cdb_refresh = CollectionsDatabase.for_user(user_id=905)
    refreshed = cdb_refresh.get_output_template_by_name("seeded")
    assert refreshed.body == "User body"
    assert refreshed.description == "User description"
    assert json.loads(refreshed.metadata_json or "{}").get("seeded_from") is None


def test_seed_watchlists_templates_preserves_concurrent_owner_insert(seeded_db, monkeypatch):
    """The owner creates the catalog name between the seed lookup and its INSERT."""
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    writer = CollectionsDatabase.for_user(user_id=906)
    read = CollectionsDatabase.get_output_template_by_name
    inserted = []

    def race(store, name):
        try:
            return read(store, name)
        except KeyError:
            if name == "seeded" and not inserted:
                inserted.append(writer.create_output_template(
                    name=name, type_="summary", format_="md", body="User body",
                    description="User description", is_default=True,
                ))
            raise

    monkeypatch.setattr(CollectionsDatabase, "get_output_template_by_name", race)
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "true")
    reopened = CollectionsDatabase.for_user(user_id=906)
    assert reopened.get_output_template_by_name("seeded") == inserted[0]  # nosec B101


def test_multi_user_seeding_quarantines_historic_catalog_copies(seeded_db, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    db = CollectionsDatabase.for_user(user_id=901)
    old = db.get_output_template_by_name("seeded")
    db.create_output_template("owned", "summary", "md", "original", None, False)
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    other = CollectionsDatabase.for_user(user_id=902)
    assert other.get_output_template_by_name("briefing_markdown").body
    with pytest.raises(KeyError):
        other.get_output_template_by_name("seeded")
    with pytest.raises(KeyError):
        db.get_output_template(old.id)
    with pytest.raises(KeyError):
        db.get_output_template_by_name("seeded")
    assert db.list_output_templates(q="seeded", limit=5, offset=0) == ([], 0)
    assert db.get_output_template_by_name("owned").body == "original"
    with pytest.raises(KeyError):
        db.update_output_template(old.id, {"body": "changed"})
    assert not db.delete_output_template(old.id)
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    assert db.get_output_template(old.id) == old


def test_multi_user_quarantine_checks_only_the_seed_source(seeded_db, monkeypatch):
    """Unrelated local metadata must not turn a user's own default into a hidden legacy import."""
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    monkeypatch.setattr(get_settings(), "AUTH_MODE", "single_user")
    db = CollectionsDatabase.for_user(user_id=907)
    owned = db.create_output_template(
        "owned", "summary", "md", "user content", None, True,
        metadata_json=json.dumps({"seeded_from": "personal", "label": "watchlists_templates"}),
    )
    old = db.create_output_template(
        "legacy", "summary", "md", "legacy", None, True,
        metadata_json=json.dumps({"seeded_from": "watchlists_templates"}, separators=(",", ":")),
    )
    monkeypatch.setattr(get_settings(), "AUTH_MODE", "multi_user")
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    reopened = CollectionsDatabase.for_user(user_id=907)
    assert reopened.get_default_output_template_by_type("summary") == owned
    with pytest.raises(KeyError):
        reopened.get_output_template(old.id)


def test_warm_sqlite_requests_skip_ddl_and_template_reads(seeded_db):
    """The very next request should need only catalog and owner version checks."""
    for index in range(20):
        (seeded_db / f"more{index}.md").write_text(str(index), encoding="utf-8")
    with CollectionsDatabase.for_user(907) as db:
        backend = db.backend
        with (
            patch.object(backend, "execute", wraps=backend.execute) as queries,
            patch.object(backend, "create_tables", wraps=backend.create_tables) as ddl,
            patch.object(template_store, "list_templates", wraps=template_store.list_templates) as discover,
            patch.object(template_store, "load_template", wraps=template_store.load_template) as load,
        ):
            for _ in range(2):
                with CollectionsDatabase.for_user(907) as reopened:
                    assert reopened.backend is backend
                statements = [call.args[0].strip().upper() for call in queries.call_args_list]
                ddl.assert_not_called()
                assert not any(sql.startswith(("CREATE", "ALTER", "DROP")) for sql in statements)
                assert len(statements) <= 7
                assert sum("OUTPUT_TEMPLATES" in sql for sql in statements) <= 1
                queries.reset_mock()
            discover.assert_not_called()
            load.assert_not_called()


def test_concurrent_first_sqlite_opens_seed_and_migrate_once(seeded_db, tmp_path, monkeypatch):
    """An absent file must participate in the same first-open lock as an existing file."""
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared.db"))
    start = Barrier(4)
    create = CollectionsDatabase._create_schema_tables
    migrations = []

    def record(db):
        migrations.append(db.user_id)
        create(db)

    def open_database(_):
        backend = SQLiteBackend(config)
        try:
            start.wait(timeout=10)
            db = CollectionsDatabase.from_backend("owner", backend)
            return db.get_output_template_by_name("seeded").id
        finally:
            backend.get_pool().close_all()

    monkeypatch.setattr(CollectionsDatabase, "_create_schema_tables", record)
    with (
        patch.object(template_store, "load_template", wraps=template_store.load_template) as load,
        ThreadPoolExecutor(max_workers=4) as workers,
    ):
        assert len(set(workers.map(open_database, range(4)))) == 1
    assert migrations == ["owner"]
    assert load.call_count == 1


def test_seeds_follow_replaced_databases_and_private_memory(seeded_db, tmp_path):
    target = tmp_path / "replace.db"
    for path in (str(target), str(target), ":memory:", ":memory:"):
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
        try:
            db = CollectionsDatabase.from_backend("owner", backend)
            assert db.get_output_template_by_name("seeded").body == "Seeded {{ title }}"
            db.create_media_collection(name="New database", kind="conference")
            assert db.list_media_collections()[1] == 1
        finally:
            backend.get_pool().close_all()
        if target.exists():
            target.replace(tmp_path / "previous.db")


def test_warm_owner_handles_seed_deletion_sidecar_and_published_revision(seeded_db):
    """Keep the usual repair, file refresh and explicit refresh paths available."""
    with CollectionsDatabase.for_user(908) as db:
        original = db.get_output_template_by_name("seeded")
        db.delete_output_template(original.id)
    with CollectionsDatabase.for_user(908) as db:
        assert db.get_output_template_by_name("seeded").body == original.body
    (seeded_db / "seeded.meta.json").write_text('{"description":"New description"}', encoding="utf-8")
    with CollectionsDatabase.for_user(908) as db:
        assert db.get_output_template_by_name("seeded").description == "New description"
    template_store.save_template("seeded", "md", "Revision two", overwrite=True)
    with CollectionsDatabase.for_user(908) as db:
        assert db.get_output_template_by_name("seeded").body == "Revision two"
        template_store.save_template("seeded", "md", "Revision three", overwrite=True)
        db.refresh_output_templates()
        assert db.get_output_template_by_name("seeded").body == "Revision three"


def test_request_reopens_managed_pool_after_file_replacement(seeded_db, tmp_path):
    """Closing a request adapter leaves the factory-managed connection alive."""
    with CollectionsDatabase.for_user(909) as db:
        db.create_media_collection(name="Original", kind="conference")
        path = Path(db.backend.config.sqlite_path)
    replacement = tmp_path / "empty.db"
    replacement.touch()
    replacement.replace(path)
    with CollectionsDatabase.for_user(909) as reopened:
        assert reopened.list_media_collections() == ([], 0)
        assert reopened.get_output_template_by_name("seeded").body == "Seeded {{ title }}"


def test_transient_seed_read_error_is_retried_on_next_open(seeded_db):
    with patch.object(template_store, "load_template", side_effect=OSError("unavailable")):
        with CollectionsDatabase.for_user(910) as db, pytest.raises(KeyError):
            db.get_output_template_by_name("seeded")
    with CollectionsDatabase.for_user(910) as db:
        assert db.get_output_template_by_name("seeded").body == "Seeded {{ title }}"


def test_seed_cache_respects_mode_change_without_local_discovery(seeded_db, monkeypatch):
    """A warm local owner must switch to built-ins without opening private files."""
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    with CollectionsDatabase.for_user(917) as db:
        assert db.get_output_template_by_name("seeded").body
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    with patch.object(template_store, "_resolved_dir", side_effect=AssertionError("private catalog touched")):
        with CollectionsDatabase.for_user(917) as db:
            assert db.get_output_template_by_name("briefing_markdown").body
            with pytest.raises(KeyError):
                db.get_output_template_by_name("seeded")


def test_warm_owner_detects_indexed_only_template_overwrite_even_with_static_dir_stamp(seeded_db):
    """Indexed-only templates (.meta.json + .rev, no .md) must invalidate warm caches even on same-tick dir stamps."""
    template_store.save_template("indexed_only", "md", "Version one", overwrite=True)
    with CollectionsDatabase.for_user(918) as db:
        assert db.get_output_template_by_name("indexed_only").body == "Version one"
    original_stamp = template_store._file_stamp
    dir_path = seeded_db.resolve()
    frozen_dir_stamp = original_stamp(dir_path)

    def freeze_dir(path: Path):
        if path.resolve() == dir_path:
            return frozen_dir_stamp
        return original_stamp(path)

    template_store.save_template("indexed_only", "md", "Version two", overwrite=True)
    with patch.object(template_store, "_file_stamp", side_effect=freeze_dir):
        with CollectionsDatabase.for_user(918) as db:
            assert db.get_output_template_by_name("indexed_only").body == "Version two"


def test_warm_owner_keeps_cache_after_delete_with_static_dir_stamp(seeded_db):
    """Deleting a template in the same directory tick must refresh _legacy_seed_files via epoch."""
    template_store.save_template("ephemeral_tmpl", "md", "Temp body", overwrite=True)
    with CollectionsDatabase.for_user(919) as db:
        assert db.get_output_template_by_name("ephemeral_tmpl").body == "Temp body"
    original_stamp = template_store._file_stamp
    dir_path = seeded_db.resolve()
    frozen_dir_stamp = original_stamp(dir_path)

    def freeze_dir(path: Path):
        if path.resolve() == dir_path:
            return frozen_dir_stamp
        return original_stamp(path)

    with patch.object(template_store, "_file_stamp", side_effect=freeze_dir):
        assert template_store.seed_catalog_version()
        template_store.delete_template("ephemeral_tmpl")
        version = template_store.seed_catalog_version()
        assert version
        with CollectionsDatabase.for_user(919) as db:
            assert db.get_output_template_by_name("seeded").body
        with patch.object(template_store, "list_templates", wraps=template_store.list_templates) as discover:
            with CollectionsDatabase.for_user(919) as db:
                assert db.get_output_template_by_name("seeded").body
            discover.assert_not_called()
