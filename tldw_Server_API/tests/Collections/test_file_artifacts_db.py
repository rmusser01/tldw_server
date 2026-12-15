"""Unit tests for CollectionsDatabase file artifacts."""

import json
import shutil
from pathlib import Path

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def collections_db(monkeypatch: pytest.MonkeyPatch) -> CollectionsDatabase:
    """Provide an isolated CollectionsDatabase instance for file-artifact tests."""
    base_dir = Path.cwd() / "Databases" / "test_user_dbs_file_artifacts"
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    try:
        yield CollectionsDatabase.for_user(user_id=777)
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_create_and_update_file_artifact(collections_db: CollectionsDatabase) -> None:
    """Creates a file artifact and updates its export metadata."""
    structured = {"columns": ["Name"], "rows": [["Ada"]]}
    validation = {"ok": True, "warnings": []}
    row = collections_db.create_file_artifact(
        file_type="markdown_table",
        title="Roster",
        structured_json=json.dumps(structured),
        validation_json=json.dumps(validation),
    )
    assert row.id is not None
    assert row.file_type == "markdown_table"
    assert row.title == "Roster"

    updated = collections_db.update_file_artifact_export(
        row.id,
        export_status="ready",
        export_format="md",
        export_storage_path="file_777.md",
        export_bytes=42,
        export_content_type="text/markdown",
        export_job_id=None,
    )
    assert updated.export_status == "ready"
    assert updated.export_format == "md"
    assert Path(updated.export_storage_path).name == "file_777.md"


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_export_handoff_attaches_receipt_without_rewriting_completed_export(engine, request, tmp_path):
    """A late Jobs acknowledgement must preserve the already-published download."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import (
        DatabaseBackendFactory,
        reset_managed_sqlite_backends,
    )
    from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs

    config = request.getfixturevalue("pg_database_config") if engine == "postgres" else DatabaseConfig(
        backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "scoped.db")
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = CollectionsDatabase.from_backend(41, backend)
        store = FileExportHandoffs(db)
        artifact = {"file_type":"markdown_table","title":"title","structured_json":"{}","validation_json":"{}"}
        intent = store.reserve(artifact, request_key="test-request", request_digest="one", settings={"format":"md"})
        assert store.reserve(artifact, request_key="test-request", request_digest="one", settings={"format":"md"}).file_id == intent.file_id  # nosec B101
        assert db.get_file_artifact(intent.file_id).export_status == "pending"  # nosec B101
        db.update_file_artifact_export(intent.file_id, export_status="ready", export_format="md",
                                      export_storage_path="completed.md", export_bytes=51,
                                      export_expires_at="2030-01-02T00:00:00Z")
        store.attach_job(intent, "42")
        completed = db.get_file_artifact(intent.file_id)
        assert (completed.export_status, completed.export_storage_path, completed.export_bytes,  # nosec B101
                completed.export_expires_at, completed.export_job_id) == (
                    "ready", "completed.md", 51, "2030-01-02T00:00:00Z", "42"
                )
        assert not FileExportHandoffs(CollectionsDatabase.from_backend(42, backend)).get(intent.file_id)  # nosec B101
    finally:
        if engine == "postgres":
            backend.get_pool().close_all()
        else:
            reset_managed_sqlite_backends(backends=[backend])


def test_warm_legacy_collections_installs_intents_without_losing_files(tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import (
        DatabaseBackendFactory,
        reset_managed_sqlite_backends,
    )

    backend = DatabaseBackendFactory.create_backend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "old.db")))
    try:
        original = CollectionsDatabase.from_backend(4, backend)
        old = original.create_file_artifact(file_type="markdown_table", title="Legacy", structured_json="{}", validation_json="{}")
        backend.execute("DROP TABLE file_export_handoffs")
        reopened = CollectionsDatabase.from_backend(4, backend)
        assert reopened.get_file_artifact(old.id).title == "Legacy"  # nosec B101
        assert backend.table_exists("file_export_handoffs")  # nosec B101
    finally:
        reset_managed_sqlite_backends(backends=[backend])
