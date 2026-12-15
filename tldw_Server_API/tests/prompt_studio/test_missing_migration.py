"""A damaged distribution must not report a usable Prompt Studio database."""

from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from shutil import copytree, ignore_patterns
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

studio = import_module("tldw_Server_API.app.core.DB_Management.PromptStudioDatabase")


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest) -> Iterator[DatabaseBackend | None]:
    """Use a fresh database and the normal backend selection."""
    if request.param == "sqlite":
        yield None
    else:
        db_backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        try:
            yield db_backend
        finally:
            db_backend.get_pool().close_all()


@pytest.mark.parametrize("existing", [False, True], ids=["fresh", "existing"])
def test_missing_required_migration_fails_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: DatabaseBackend | None,
    existing: bool,
) -> None:
    """A missing late migration must fail explicitly, including on reopen."""
    path = tmp_path / "studio.db"
    missing = "002_prompt_studio_indexes.sql"
    copytree(studio._MIGRATIONS_DIR, tmp_path / "migrations", ignore=ignore_patterns(missing))
    if existing:
        studio.PromptStudioDatabase(path, "test", backend=backend).close_connection()

    with monkeypatch.context() as patch:
        patch.setattr(studio, "_MIGRATIONS_DIR", tmp_path / "migrations")
        with pytest.raises(studio.SchemaError, match=missing):
            studio.PromptStudioDatabase(path, "test", backend=backend)

    db = studio.PromptStudioDatabase(path, "test", backend=backend)
    try:
        # SQLite uses the projects table as its bootstrap sentinel. If earlier
        # scripts committed before the failure, this retry would skip the index.
        if backend is None:
            with db.transaction() as conn:
                assert conn.execute("SELECT name FROM sqlite_master WHERE name='idx_ps_projects_user'").fetchone()  # nosec B101
        project = db.create_project("after repair", user_id="1")
        assert [p["id"] for p in db.list_projects(user_id="1")["projects"]] == [project["id"]]  # nosec B101
    finally:
        db.close_connection()


def test_postgres_checks_required_sql_before_opening_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Packaging faults are diagnosed even before a Postgres connection is available."""
    backend = Mock(spec=DatabaseBackend)
    backend.backend_type = BackendType.POSTGRESQL
    backend.transaction.side_effect = AssertionError("database accessed before checking migrations")
    missing = "005_add_chunking_templates.sql"
    copytree(studio._MIGRATIONS_DIR, tmp_path / "migrations", ignore=ignore_patterns(missing))
    monkeypatch.setattr(studio, "_MIGRATIONS_DIR", tmp_path / "migrations")
    with pytest.raises(studio.SchemaError, match=missing):
        studio.PromptStudioDatabase(tmp_path / "placeholder", "test", backend=backend)


def test_sqlite_only_requires_fts_sql_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The documented FTS opt-out excludes just the optional SQLite script."""
    missing = "004_prompt_studio_fts.sql"
    copytree(studio._MIGRATIONS_DIR, tmp_path / "migrations", ignore=ignore_patterns(missing))
    monkeypatch.setattr(studio, "_MIGRATIONS_DIR", tmp_path / "migrations")
    monkeypatch.delenv("SKIP_PROMPT_STUDIO_FTS", raising=False)
    path = tmp_path / "studio.db"
    with pytest.raises(studio.SchemaError, match=missing):
        studio.PromptStudioDatabase(path, "test")
    monkeypatch.setenv("SKIP_PROMPT_STUDIO_FTS", "true")
    db = studio.PromptStudioDatabase(path, "test")
    try:
        row = (
            db.get_connection()
            .execute("SELECT name FROM sqlite_master WHERE name='prompt_studio_projects_fts'")
            .fetchone()
        )
        assert row is None  # nosec B101
    finally:
        db.close_connection()
