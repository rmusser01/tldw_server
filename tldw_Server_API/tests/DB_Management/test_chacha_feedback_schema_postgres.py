"""Owner upgrades and nonowner runtime access for existing ChaCha feedback storage."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime as migrated_runtime

pytestmark = [pytest.mark.postgres, pytest.mark.integration]


def test_same_version_feedback_owner_upgrade_and_restricted_runtime(migrated_runtime, tmp_path):
    owner_config, runtime = migrated_runtime.owner.config, migrated_runtime.backend
    owner = DatabaseBackendFactory.create_backend(owner_config)
    try:
        with owner.transaction() as conn:
            conn.execute("ALTER TABLE conversation_feedback DROP COLUMN issues")
            conn.execute("DROP INDEX idx_feedback_idempotency_created")
            conn.execute("INSERT INTO feedback_idempotency(dedupe_key,user_notes) VALUES ('legacy','retained')")
    finally:
        owner.get_pool().close_all()

    with pytest.raises(CharactersRAGDBError, match="schema owner"):
        CharactersRAGDB(tmp_path / "runtime.db", client_id="101", backend=runtime)

    barrier = Barrier(2)

    def reopen(i):
        backend = DatabaseBackendFactory.create_backend(owner_config)
        try:
            barrier.wait(timeout=10)
            db = CharactersRAGDB(tmp_path / f"reopen-{i}.db", client_id=str(i + 1), backend=backend)
            try:
                return backend.execute("SELECT user_notes FROM feedback_idempotency WHERE dedupe_key='legacy'").scalar
            finally:
                db.close_connection()
        finally:
            backend.get_pool().close_all()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(reopen, range(2))) == ["retained", "retained"]
    handle = CharactersRAGDB(tmp_path / "runtime.db", client_id="101", backend=runtime)
    try:
        assert (
            runtime.execute("SELECT user_notes FROM feedback_idempotency WHERE dedupe_key='legacy'").scalar
            == "retained"
        )
        assert runtime.execute("SELECT issues FROM conversation_feedback LIMIT 0").rows == []
    finally:
        handle.close_connection()
