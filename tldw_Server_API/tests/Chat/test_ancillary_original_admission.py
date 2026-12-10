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


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_chat", [False, True])
async def test_async_batch_worker_refuses_reopened_owner(native_fork_db, monkeypatch, replace_chat):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.DB_Management.async_db_wrapper import AsyncDatabaseWrapper
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    db = native_fork_db
    cid = db.add_conversation({"assistant_kind": "persona", "assistant_id": "fixture", "title": "Batch"})
    original = db.capture_chat_write_admission()
    db.close_connection()
    wrapper = AsyncDatabaseWrapper(db)
    scheduled, release = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(release.wait, 10)
        submit = executor.submit

        def observe_submit(*args, **kwargs):
            task = submit(*args, **kwargs)
            scheduled.set()
            return task

        monkeypatch.setattr(executor, "submit", observe_submit)
        monkeypatch.setattr(wrapper, "_executor", executor)
        messages = [{"conversation_id": cid, "sender": "user", "content": "late batch"}]
        task = asyncio.create_task(wrapper.batch_add_messages(messages))
        try:
            assert await asyncio.to_thread(scheduled.wait, 10)
            if replace_chat:
                assert db.hard_delete_conversation(cid)
                assert db.add_conversation({"id": cid, "assistant_kind": "persona", "assistant_id": "fixture", "title": "Replacement"})
            else:
                with db.transaction() as conn:
                    closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
                    db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
        finally:
            release.set()
        reason = "native_source_incarnation_stale" if replace_chat else "native_owner_epoch_stale"
        with pytest.raises(ConflictError, match=reason):
            await task
        assert db.get_messages_for_conversation(cid) == []
        assert all(await wrapper.batch_add_messages(messages))



@pytest.mark.asyncio
async def test_postgres_one_slot_async_batch_releases_preparation(pg_database_config, tmp_path):
    from dataclasses import replace

    from tldw_Server_API.app.core.DB_Management.async_db_wrapper import AsyncDatabaseWrapper
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_holds_connection
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=2.0))
    db = CharactersRAGDB(tmp_path / "batch.db", "owner", backend=backend)
    try:
        chat = db.add_conversation({"assistant_kind": "persona", "assistant_id": "p", "title": "Batch"})
        admission = db.capture_chat_write_admission()
        db.close_connection()
        wrapper = AsyncDatabaseWrapper(db)
        messages = [{"conversation_id": chat, "sender": "user", "content": "Accepted"}]
        with chacha_operation():
            assert all(await wrapper.batch_add_messages(messages))
            assert not current_operation_holds_connection(db)
            with backend.get_pool()._pool.connection(timeout=2) as waiter:
                assert waiter.execute("SELECT 1 AS n").fetchone()["n"] == 1
            db.get_connection()
            assert all(await wrapper.batch_add_messages(messages, admission=admission))
            with db.transaction() as conn:
                with pytest.raises(ConflictError, match="native_owner_admission_required"):
                    await wrapper.batch_add_messages(messages, admission=admission)
                assert conn.execute("SELECT COUNT(*) AS n FROM messages").fetchone()["n"] == 2
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
