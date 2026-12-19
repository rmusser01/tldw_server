"""Storage contracts for built-in template identity and revision checks."""

from __future__ import annotations

from pathlib import Path

from tldw_Server_API.app.core.DB_Management.media_db import api


def test_restore_uses_only_a_retired_builtin_and_guards_version(tmp_path: Path) -> None:
    """Simulate a legacy tombstone unavailable through the public delete API."""
    with api.managed_media_database(client_id="restore", db_path=str(tmp_path / "templates.db")) as db:
        old = db.create_chunking_template("paper", "{}", is_builtin=True)
        with db.transaction() as conn:
            db._execute_with_connection(
                conn, "UPDATE ChunkingTemplates SET deleted = ? WHERE uuid = ?", (True, old["uuid"])
            )
        retired = db.get_chunking_template(uuid=old["uuid"], include_deleted=True)
        current = {"name": "paper", "template": {"name": "paper"}}
        assert db.seed_builtin_templates([current]) == 1
        assert not api._replace_builtin_template(db, retired, current)
        saved = db.get_chunking_template(name="paper")
        assert (saved["uuid"], saved["version"], saved["deleted"]) == (old["uuid"], 2, False)
        assert api._replace_builtin_template(db, saved, current)
        assert not api._replace_builtin_template(db, saved, current)
        assert db.get_chunking_template(name="paper")["version"] == 3


def test_even_a_stale_snapshot_cannot_replace_custom_or_unrelated_rows(tmp_path: Path) -> None:
    with api.managed_media_database(client_id="restore", db_path=str(tmp_path / "templates.db")) as db:
        db.create_chunking_template("custom", "{}", user_id="owner")
        db.create_chunking_template("other", "{}", is_builtin=True)
        package = {"name": "custom", "template": {"name": "custom"}}
        for name in ("custom", "other"):
            row = db.get_chunking_template(name=name)
            assert not api._replace_builtin_template(db, {**row, "is_builtin": True}, package)
            assert db.get_chunking_template(name=name) == row


def test_restore_prefers_builtin_revision_over_earlier_custom_tombstone(tmp_path: Path) -> None:
    with api.managed_media_database(client_id="restore", db_path=str(tmp_path / "templates.db")) as db:
        shared_name = "paper"
        custom = db.create_chunking_template(shared_name, "{}", user_id="owner")
        db.delete_chunking_template(name=shared_name)
        retired = db.create_chunking_template(shared_name, "{}", is_builtin=True)
        with db.transaction() as conn:
            db._execute_with_connection(
                conn, "UPDATE ChunkingTemplates SET deleted = ? WHERE uuid = ?", (True, retired["uuid"])
            )
        assert db.seed_builtin_templates([{"name": shared_name}]) == 1
        assert db.get_chunking_template(name=shared_name)["uuid"] == retired["uuid"]
        assert db.get_chunking_template(uuid=custom["uuid"], include_deleted=True)["deleted"]
