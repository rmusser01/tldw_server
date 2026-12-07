"""SQLite bootstrap and repair for Persona visual portability metadata."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
from tldw_Server_API.app.core.Persona.visual_jobs_worker import PersonaVisualPortabilityWorker

pytestmark = pytest.mark.unit


def test_independent_handles_initialize_one_schema_on_concurrent_first_use(tmp_path: Path) -> None:
    database = tmp_path / "shared.sqlite"
    handles = [CharactersRAGDB(database, f"client-{i}") for i in range(2)]
    start = Barrier(len(handles))

    def create_preview(db: CharactersRAGDB) -> list[str]:
        statements: list[str] = []
        connection = db.get_connection()
        connection.set_trace_callback(statements.append)
        try:
            start.wait(timeout=10)
            repo = PersonaVisualPortabilityRepository.initialized(db)
            repo.create_import_preview(
                owner_user_id="1", job_id=db.client_id, status="queued", archive_path="archive",
                preview_id=db.client_id,
            )
            return [sql for sql in statements if sql.startswith("CREATE ")]
        finally:
            connection.set_trace_callback(None)
            db.close_connection()

    try:
        with ThreadPoolExecutor(max_workers=len(handles)) as pool:
            ddl = [statement for trace in pool.map(create_preview, handles) for statement in trace]
        assert len(ddl) == len(set(ddl))  # Each object was created once across both connections.
        repo = PersonaVisualPortabilityRepository.initialized(handles[0])
        for handle in handles:
            assert repo.get_import_preview(handle.client_id)["job_id"] == handle.client_id
    finally:
        for handle in handles:
            handle.close_connection()


@pytest.mark.parametrize("missing_jobs_table", [False, True], ids=["missing-index", "missing-table-and-index"])
def test_worker_repairs_partial_schema_on_reopen(tmp_path: Path, missing_jobs_table: bool) -> None:
    path = tmp_path / "partial.sqlite"
    original = CharactersRAGDB(path, "original")
    try:
        repo = PersonaVisualPortabilityRepository.initialized(original)
        repo.create_import_preview(
            owner_user_id="1", job_id="job", status="queued", archive_path="retained", preview_id="saved",
        )
        with original.transaction() as conn:
            conn.execute("DROP INDEX idx_persona_visual_import_previews_job_id")
            conn.execute("CREATE INDEX custom_preview_job ON persona_visual_pack_import_previews(job_id)")
            if missing_jobs_table:
                conn.execute("DROP TABLE persona_visual_pack_portability_jobs")
    finally:
        original.close_connection()

    reopened = CharactersRAGDB(path, "reopened")
    try:
        PersonaVisualPortabilityWorker(db=reopened)
        assert reopened.backend.table_exists("persona_visual_pack_portability_jobs")
        indexes = reopened.get_connection().execute("PRAGMA index_list('persona_visual_pack_import_previews')")
        assert {"idx_persona_visual_import_previews_job_id", "custom_preview_job"} <= {row["name"] for row in indexes}
        repo = PersonaVisualPortabilityRepository.initialized(reopened)
        assert repo.get_import_preview("saved")["archive_path"] == "retained"
    finally:
        reopened.close_connection()


def test_failed_schema_creation_can_retry_and_another_file_bootstraps_independently(tmp_path: Path) -> None:
    db = CharactersRAGDB(tmp_path / "retry.sqlite", "retry")
    other = CharactersRAGDB(tmp_path / "other.sqlite", "other")
    try:
        connection = db.get_connection()
        repo = PersonaVisualPortabilityRepository(db)

        def deny_index(action, name, table, database, origin):
            if action == sqlite3.SQLITE_CREATE_INDEX and name == "idx_persona_visual_import_previews_job_id":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(deny_index)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                repo.initialize_schema()
        finally:
            connection.set_authorizer(None)
        assert not db.backend.table_exists("persona_visual_pack_import_previews")
        repo.create_import_preview(
            owner_user_id="1", job_id="job", status="queued", archive_path="retry", preview_id="saved",
        )
        assert repo.get_import_preview("saved")["archive_path"] == "retry"
        assert PersonaVisualPortabilityRepository.initialized(other).get_import_preview("saved") is None
    finally:
        other.close_connection()
        db.close_connection()


def test_postgres_rejected_before_schema_inspection() -> None:
    with pytest.raises(NotImplementedError, match="SQLite"):
        PersonaVisualPortabilityRepository.initialized(SimpleNamespace(backend_type=BackendType.POSTGRESQL))
