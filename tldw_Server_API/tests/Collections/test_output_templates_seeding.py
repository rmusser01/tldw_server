import json
import shutil
from pathlib import Path

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


pytestmark = pytest.mark.unit


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch):
    template_dir = tmp_path / "watchlists_templates"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "seeded.md").write_text("Seeded {{ title }}", encoding="utf-8")
    (template_dir / "seeded.meta.json").write_text(json.dumps({"description": "Seeded template"}), encoding="utf-8")
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(template_dir))

    base_dir = Path.cwd() / "Databases" / "test_user_dbs_seed"
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    try:
        yield template_dir
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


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


def test_multi_user_rejects_reserved_watchlist_quarantine_metadata_before_writing(seeded_db, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    monkeypatch.setattr(get_settings(), "AUTH_MODE", "multi_user")
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    db = CollectionsDatabase.for_user(user_id=908)

    reserved_payload = json.dumps({"seeded_from": "watchlists_templates"})
    with pytest.raises(ValueError, match="reserved_template_metadata"):
        db.create_output_template(
            "should_not_commit",
            "summary",
            "md",
            "body",
            None,
            False,
            metadata_json=reserved_payload,
        )
    # Row must not have been inserted under single-user visibility either.
    monkeypatch.setattr(get_settings(), "AUTH_MODE", "single_user")
    with pytest.raises(KeyError):
        db.get_output_template_by_name("should_not_commit")

    monkeypatch.setattr(get_settings(), "AUTH_MODE", "multi_user")
    created = db.create_output_template("editable", "summary", "md", "v1", None, False)
    with pytest.raises(ValueError, match="reserved_template_metadata"):
        db.update_output_template(
            created.id,
            {"body": "v2", "metadata_json": json.dumps({"nested": {"seeded_from": "watchlists_templates"}})},
        )
    with pytest.raises(ValueError, match="reserved_template_metadata"):
        db.update_output_template(
            created.id,
            {"body": "v3", "metadata_json": '{\n\t"SEEDED_FROM" : "WATCHLISTS_TEMPLATES"\r\n}'},
        )
    assert db.get_output_template(created.id).body == "v1"
