"""Restricted PostgreSQL runtime shares the edit outbox with the canonical media owner."""

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.tests.DB_Management.test_claim_cluster_rebuild_snapshot import seed
from tldw_Server_API.tests.MediaDB2.test_claim_cluster_rebuild_snapshot_postgres import pg_source_db as pg_source_db

pytestmark = [pytest.mark.postgres, pytest.mark.integration]


@pytest.fixture
def claims_vector_env(tmp_path, monkeypatch):
    monkeypatch.setitem(config.settings, "CLAIMS_EMBED", True)
    monkeypatch.setitem(config.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    return tmp_path


@pytest.mark.parametrize("initial_owner", [42, None])
def test_delegated_edit_and_owner_recovery_use_restricted_postgres(
    pg_source_db, claims_vector_env, monkeypatch, initial_owner
):
    db = pg_source_db
    monkeypatch.setattr(chroma, "create_embeddings_batch", lambda **kwargs: [[0.1, 0.9]])
    media, claim = seed(db, owner=42, text="original")
    with scoped_context(user_id=42, is_admin=False, team_ids=[9]):
        db.execute_query(
            "UPDATE Media SET visibility = 'team', team_id = 9, owner_user_id = ?, client_id = 'api_client', "
            "version = version + 1 WHERE id = ?",
            (initial_owner, media),
            commit=True,
        )
    with scoped_context(user_id=17, is_admin=False, team_ids=[9]):
        edited = db.update_claim_review(claim, corrected_text="corrected", expected_version=1, reconcile_vectors=True)
    with scoped_context(user_id=18, is_admin=False):
        assert repair.work.pending_claims(db, "42") == []
    with scoped_context(user_id=42, is_admin=True):
        if initial_owner is None:
            assert repair.work.pending_claims(db, "42") == []
            db.execute_query(
                "UPDATE Media SET owner_user_id = 42, version = version + 1 WHERE id = ?",
                (media,),
                commit=True,
            )
        assert repair.work.pending_claims(db, "42") == [edited["uuid"]]
        repair.reconcile_claim(db, "42", edited["uuid"])
        assert repair.work.pending_claims(db, "42") == []
