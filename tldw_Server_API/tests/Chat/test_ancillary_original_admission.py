"""Exercise the current cluster write on both official ChaCha backends."""

import pytest

from tldw_Server_API.app.core.Chat.conversation_enrichment import (
    CLUSTER_ID_UNCLUSTERED,
    cluster_conversations_for_user,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import (
    native_fork_db as native_fork_db,
)

pytestmark = pytest.mark.integration


def test_cluster_write_joins_the_callers_transaction(native_fork_db):
    db = native_fork_db
    cluster_id = "task8-current-dev-rollback"
    with pytest.raises(RuntimeError, match="abort cluster write"):
        with db.transaction():
            assert db.upsert_conversation_cluster(cluster_id, title="rollback", size=1)
            raise RuntimeError("abort cluster write")

    with db.transaction() as conn:
        assert conn.execute(
            "SELECT title FROM conversation_clusters WHERE cluster_id = ?", (cluster_id,)
        ).fetchone() is None

    with chacha_operation(independent=True):
        assert db.upsert_conversation_cluster(cluster_id, title="commit", size=2)
    with chacha_operation(independent=True), db.transaction() as conn:
        row = conn.execute(
            "SELECT title FROM conversation_clusters WHERE cluster_id = ?", (cluster_id,)
        ).fetchone()
        assert row["title"] == "commit"


def test_clustering_rerun_commits_metadata_when_membership_is_unchanged(native_fork_db):
    db = native_fork_db
    db.add_conversation(
        {
            "assistant_kind": "persona",
            "assistant_id": "fixture",
            "title": "Already clustered",
            "cluster_id": CLUSTER_ID_UNCLUSTERED,
        }
    )

    with chacha_operation(independent=True):
        result = cluster_conversations_for_user(db)
        assert result.updated_conversations == 0
        assert result.clusters_written == 1

    with chacha_operation(independent=True), db.transaction() as conn:
        row = conn.execute(
            "SELECT size FROM conversation_clusters WHERE cluster_id = ?", (CLUSTER_ID_UNCLUSTERED,)
        ).fetchone()
        assert row is not None
        assert row["size"] == 1
