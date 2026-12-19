"""Persistence and startup contracts for packaged chunking templates."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Chunking import template_initialization as initialization
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, InputError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.services import startup_heavy_init


@pytest.fixture
def database(tmp_path: Path) -> Iterator[MediaDatabase]:
    """Exercise actual transaction and soft-delete semantics on disk."""
    with managed_media_database(client_id="reconciliation", db_path=str(tmp_path / "library.db")) as db:
        yield db


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Use two packaged defaults so failed writes are easy to distinguish."""
    templates = initialization.load_builtin_templates()[:2]
    monkeypatch.setattr(initialization, "load_builtin_templates", lambda: templates)
    return templates


@pytest.mark.parametrize("automatic", [True, False])
def test_reconcile_only_changes_outdated_packaged_rows(
    database: MediaDatabase, catalog: list[dict[str, Any]], automatic: bool
) -> None:
    old, current = catalog
    outdated = database.create_chunking_template(old["name"], '{"old": true}', is_builtin=True)
    database.create_chunking_template(
        current["name"],
        json.dumps(current["template"], sort_keys=True, indent=2),
        description=current["description"],
        tags=current["tags"],
        is_builtin=True,
    )
    untouched = database.get_chunking_template(name=current["name"])
    third_party = database.create_chunking_template("extra", "{}", is_builtin=True)
    reconcile = initialization.initialize_chunking_templates if automatic else initialization.update_builtin_templates
    assert reconcile(db=database) == 1
    actual = database.get_chunking_template(name=old["name"])
    assert actual["uuid"] == outdated["uuid"]
    assert actual["version"] == outdated["version"] + 1
    assert json.loads(actual["template_json"]) == old["template"]
    assert (actual["description"], actual["tags"]) == (old["description"], old["tags"])
    assert reconcile(db=database) == 0
    assert initialization.ensure_templates_initialized(db=database)
    assert database.get_chunking_template(name=old["name"]) == actual
    assert database.get_chunking_template(name=current["name"]) == untouched
    assert database.get_chunking_template(uuid=third_party["uuid"])["version"] == 1
    with pytest.raises(InputError, match="built-in"):
        database.update_chunking_template(name=old["name"], template_json="{}")
    with pytest.raises(InputError, match="built-in"):
        database.delete_chunking_template(name=old["name"])


def test_metadata_only_change_and_explicit_force(database: MediaDatabase, catalog: list[dict[str, Any]]) -> None:
    template = catalog[0]
    name = template["name"]
    database.create_chunking_template(name, json.dumps(template["template"]), is_builtin=True)
    assert initialization.update_builtin_templates(db=database) == 1
    assert database.get_chunking_template(name=name)["tags"] == template["tags"]
    assert initialization.update_builtin_templates(db=database, force=True) == 1
    assert database.get_chunking_template(name=name)["version"] == 3
    assert database.get_chunking_template(name=catalog[1]["name"]) is None


@pytest.mark.parametrize("deleted", [True, False])
def test_custom_name_collision_preserves_custom_identity_and_body(
    database: MediaDatabase, catalog: list[dict[str, Any]], deleted: bool
) -> None:
    name = catalog[0]["name"]
    custom = database.create_chunking_template(name, '{"mine":true}', user_id="owner")
    if deleted:
        database.delete_chunking_template(name=name)
    before = database.get_chunking_template(uuid=custom["uuid"], include_deleted=True)
    for _ in range(2):
        assert initialization.ensure_templates_initialized(db=database) is deleted
        assert database.get_chunking_template(uuid=custom["uuid"], include_deleted=True) == before
        assert database.get_chunking_template(name=name)["is_builtin"] is deleted


@pytest.mark.parametrize("reject_all", [True, False])
def test_incomplete_seed_is_not_ready_and_retries_only_missing_rows(
    database: MediaDatabase, catalog: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, reject_all: bool
) -> None:
    create = database.create_chunking_template

    def failing_create(**kwargs: Any) -> dict[str, Any]:
        if reject_all or kwargs["name"] == catalog[0]["name"]:
            raise DatabaseError("write unavailable")
        return create(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(database, "create_chunking_template", failing_create)
        assert initialization.ensure_templates_initialized(db=database) is False
    assert len(database.list_chunking_templates()) == (0 if reject_all else 1)
    assert initialization.ensure_templates_initialized(db=database)
    assert [row["version"] for row in database.list_chunking_templates()] == [1, 1]


def test_readback_checks_content_even_when_writes_report_success(
    database: MediaDatabase, catalog: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    database.seed_builtin_templates(catalog)
    catalog[0]["description"] = "revised"
    execute = database._execute_with_connection

    def ignore_write(conn: Any, sql: str, *args: Any, **kwargs: Any) -> Any:
        if "UPDATE ChunkingTemplates" in sql:
            return Mock(rowcount=1)
        return execute(conn, sql, *args, **kwargs)

    monkeypatch.setattr(database, "_execute_with_connection", ignore_write)
    assert initialization.ensure_templates_initialized(db=database) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [True, False])
async def test_startup_reports_incomplete_catalog(
    database: MediaDatabase, catalog: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    database.create_chunking_template(catalog[0]["name"], "{}", user_id="owner")
    monkeypatch.setattr(initialization, "_resolve_default_media_db_path", lambda: database.db_path_str)
    log = Mock()
    monkeypatch.setattr(startup_heavy_init, "logger", log)
    await startup_heavy_init._init_chunking_templates(deferred=deferred)
    log.info.assert_not_called()
    message = log.debug if deferred else log.warning
    assert "incomplete" in message.call_args.args[0]


@pytest.mark.parametrize("include_valid", [False, True])
def test_invalid_resource_does_not_publish_partial_or_fallback_catalog(
    database: MediaDatabase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_valid: bool
) -> None:
    library = tmp_path / "template_library"
    library.mkdir()
    (library / "broken.json").write_text("{", encoding="utf-8")
    if include_valid:
        (library / "valid.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    monkeypatch.setattr(initialization, "ires", SimpleNamespace(files=lambda _package: tmp_path))
    monkeypatch.setattr(initialization, "__file__", str(tmp_path / "template_initialization.py"))
    assert not initialization.ensure_templates_initialized(db=database)
    assert database.list_chunking_templates() == []


def test_failed_verification_query_is_not_ready(
    database: MediaDatabase, catalog: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(database, "list_chunking_templates", Mock(side_effect=[[], DatabaseError("read failed")]))
    assert initialization.ensure_templates_initialized(db=database) is False


def test_package_file_upgrade_persists_after_reopening_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove startup reconciles actual package resources across process lifecycles."""
    library = tmp_path / "template_library"
    library.mkdir()
    source = library / "release.json"
    spec = {"name": "release", "tags": ["guide"], "chunking": {"method": "words"}}
    monkeypatch.setattr(initialization, "ires", SimpleNamespace(files=lambda _package: tmp_path))
    path = str(tmp_path / "library.db")
    source.write_text(json.dumps(spec), encoding="utf-8")
    assert initialization.ensure_templates_initialized(db_path=path)
    spec["chunking"] = {"method": "sentences"}
    source.write_text(json.dumps(spec), encoding="utf-8")
    assert initialization.ensure_templates_initialized(db_path=path)
    assert initialization.ensure_templates_initialized(db_path=path)
    with managed_media_database(client_id="observer", db_path=path) as db:
        saved = db.get_chunking_template(name="release")
        assert saved["version"] == 2
        assert json.loads(saved["template_json"]) == spec
