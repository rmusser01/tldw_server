"""Owner-scoped audiobook identifiers on warm stores and upgraded databases."""

import json

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio.audiobooks import _resolve_project_row
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def books(request, tmp_path):
    """Share the physical store across owners and reopen it through normal bootstrap."""
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "books.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield CollectionsDatabase.from_backend("101", backend)
    finally:
        backend.get_pool().close_all()


def _create(db, settings, project_id=None):
    return db.create_audiobook_project(
        title="Book", source_ref=None, status="draft", settings_json=settings, project_id=project_id
    )


@pytest.mark.parametrize("size", [1, 10_000])
def test_first_legacy_hit_and_miss_bound_queries_and_materialized_rows(books, size, monkeypatch):
    suffix = f"{books.backend.backend_type.value}-{size}"
    hit, miss = f"oldest-{suffix}", f"absent-{suffix}"
    target = _create(books, json.dumps({"project_id": hit}))
    backend = books.backend
    if size > 1:
        backend.execute_many(
            "INSERT INTO audiobook_projects (user_id, project_id, settings_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [("101", f"book-{i}", '{"extra":"untouched"}', "2099-01-01", "2099-01-01") for i in range(size - 1)],
        )
    sizes = []
    execute = backend.execute

    def track(sql, *args, **kwargs):
        result = execute(sql, *args, **kwargs)
        if "from audiobook_projects" in sql.lower():
            sizes.append(len(result.rows))
        return result

    monkeypatch.setattr(backend, "execute", track)
    assert _resolve_project_row(books, hit).id == target.id
    with pytest.raises(KeyError, match="audiobook_project_not_found"):
        _resolve_project_row(books, miss)
    assert len(sizes) <= 4 and sum(sizes) == 1


def test_create_edit_and_owner_isolation_after_a_miss(books):
    other = CollectionsDatabase.from_backend("202", books.backend)
    _create(other, '{"project_id":"late"}')
    with pytest.raises(KeyError):
        _resolve_project_row(books, "late")
    row = _create(books, '{"project_id":"late"}')
    assert _resolve_project_row(books, "late").id == row.id
    books.update_audiobook_project_status(row.id, status="ready", settings_json='{"project_id":"edited"}')
    assert _resolve_project_row(books, "edited").status == "ready"
    with pytest.raises(KeyError):
        _resolve_project_row(books, "late")
    with pytest.raises(KeyError):
        _resolve_project_row(other, "edited")


def test_numeric_and_explicit_references_precede_settings_and_duplicates(books):
    for invalid in ("{malformed", "[]", '{"project_id":22}', '{"project_id":{}}'):
        _create(books, invalid)
    with pytest.raises(KeyError):
        _resolve_project_row(books, "22")
    canonical = _create(books, None, "canonical")
    _create(books, json.dumps({"project_id": str(canonical.id)}))
    _create(books, '{"project_id":"canonical"}')
    assert _resolve_project_row(books, str(canonical.id)).id == canonical.id
    assert _resolve_project_row(books, "canonical").id == canonical.id
    first = _create(books, '{"project_id":"duplicate"}')
    last = _create(books, '{"project_id":"duplicate"}')
    books.backend.execute(
        "UPDATE audiobook_projects SET created_at = ? WHERE id IN (?, ?)", ("2025-01-01", first.id, last.id)
    )
    assert _resolve_project_row(books, "duplicate").id == last.id


def test_warm_restore_indexes_old_settings_including_large_aliases(books):
    """A pre-index store may contain settings values wider than a PostgreSQL index entry."""
    from hashlib import sha256

    backend = books.backend
    backend.execute("DROP INDEX idx_audiobook_settings_id")
    backend.execute("ALTER TABLE audiobook_projects DROP COLUMN settings_project_key")
    alias = "".join(sha256(str(i).encode()).hexdigest() for i in range(150))
    backend.execute_many(
        "INSERT INTO audiobook_projects (user_id, project_id, settings_json, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            ("101", f"p{i}", json.dumps({"project_id": alias if i == 250 else f"old-{i}"}), "2020", "2020")
            for i in range(251)
        ],
    )
    reopened = CollectionsDatabase.from_backend("101", backend)
    assert _resolve_project_row(reopened, "old-0").project_id == "p0"
    assert _resolve_project_row(reopened, alias).project_id == "p250"


def test_existing_external_reference_and_settings_alias_survive_a_reopen(books):
    books.backend.execute(
        "INSERT INTO audiobook_projects (user_id, project_id, settings_json, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("101", "primary", r'{"project\u005fid":"alias"}', "2020-01-01", "2020-01-01"),
    )
    reopened = CollectionsDatabase.from_backend("101", books.backend)
    assert _resolve_project_row(reopened, "alias") == _resolve_project_row(reopened, "primary")
