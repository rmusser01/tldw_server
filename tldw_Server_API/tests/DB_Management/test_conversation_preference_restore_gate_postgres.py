"""The PostgreSQL restore gate uses real supported archives and distinct disposable databases."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.DB_Backups import create_postgres_backup, restore_postgres_backup
from tldw_Server_API.app.core.Utils import recovery_fence

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
_REFUSED = "conversation_preference_restore_requires_offline_handoff"


@pytest.mark.parametrize("fenced", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name != "posix", reason="local POSIX fence"
))])
@pytest.mark.parametrize("protected", ["source", "destination", "source_constraint", "neither", "stock_extension"])
def test_managed_postgres_restore_checks_archive_and_target(
    pg_database_config: DatabaseConfig, pg_secondary_database_config: DatabaseConfig,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protected: str, fenced: bool,
) -> None:
    if not all(shutil.which(tool) for tool in ("pg_dump", "pg_restore", "psql")):
        pytest.skip("PostgreSQL client tools are required")
    assert pg_database_config.pg_database != pg_secondary_database_config.pg_database
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    source = DatabaseBackendFactory.create_backend(pg_database_config)
    target = DatabaseBackendFactory.create_backend(pg_secondary_database_config)
    try:
        for name, backend in (("source", source), ("destination", target)):
            with backend.transaction() as conn:
                conn.execute("CREATE TABLE restore_gate_sentinel (value TEXT)")
                conn.execute("INSERT INTO restore_gate_sentinel VALUES (%s)", (name,))
                if protected == name:
                    conn.execute('CREATE TABLE "Conversation_Tool_Preferences" (placeholder TEXT)')
        if protected == "source_constraint":
            with source.transaction() as conn:
                conn.execute(
                    "CREATE TABLE ordinary (id int, CONSTRAINT conversation_tool_preferences PRIMARY KEY (id))"
                )
        if protected == "stock_extension":
            with source.transaction() as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
                conn.execute("CREATE SCHEMA conversation_tool_preferences")
        archive = create_postgres_backup(source, str(tmp_path), label="owned_fixture", timeout_seconds=15)
        assert Path(archive).is_file()
        if fenced:
            controller = recovery_fence.Controller(tmp_path / "controller")
            controller.initialize(1)
            monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))
            assert restore_postgres_backup(target, archive, timeout_seconds=15) == "offline recovery fence closed"
            with target.transaction() as conn:
                assert conn.execute("SELECT value FROM restore_gate_sentinel").fetchone()["value"] == "destination"
            excluded = controller.advance(0, "excluded", "a" * 64)
            with controller.replacement(excluded["revision"]):
                result = restore_postgres_backup(target, archive, timeout_seconds=15)
        else:
            result = restore_postgres_backup(target, archive, timeout_seconds=15)
        with target.transaction() as conn:
            value = conn.execute("SELECT value FROM restore_gate_sentinel").fetchone()["value"]
        if protected in {"neither", "stock_extension"}:
            assert result == "ok"
            assert value == "source"
            if protected == "stock_extension":
                with target.transaction() as conn:
                    assert conn.execute("SELECT 1 FROM pg_catalog.pg_extension WHERE extname = 'pg_trgm'").fetchone()
        else:
            assert result == _REFUSED
            assert value == "destination"
    finally:
        source.get_pool().close_all()
        target.get_pool().close_all()
