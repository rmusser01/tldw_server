"""Local workspace auto-tag publication uses the real storage transaction boundary."""

import json
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from tldw_Server_API.app.core.Chat import conversation_enrichment as enrichment
from tldw_Server_API.app.core.DB_Management.backends.base import AuthorizationDeniedError, BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    KeywordPublicationBusyError,
)

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def tagging_db(request, tmp_path, monkeypatch):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgresql" else None
    db = CharactersRAGDB(tmp_path / "tagging.db", client_id="tag-owner", backend=backend)
    monkeypatch.setattr(enrichment, "active_coordinator", lambda *args, **kwargs: None)
    db.workspace_store.upsert_workspace("tag-workspace", "Workspace")
    conversation_id = db.add_conversation({
        "title": "Billing", "scope_type": "workspace", "workspace_id": "tag-workspace",
    })
    for content in ("billing invoice", "billing payment", "billing receipt"):
        db.add_message({"conversation_id": conversation_id, "sender": "user", "content": content})
    keyword = db.add_keyword("obsolete")
    assert db.link_conversation_to_keyword(conversation_id, keyword)
    try:
        yield db, conversation_id
    finally:
        db.close_all_connections()


def _tag(db, conversation_id, **kwargs):
    with chacha_operation(independent=True):
        return enrichment.auto_tag_conversation(
            db, conversation_id, owner_user_id=db.client_id, force=kwargs.pop("force", True),
            trigger_clustering=False, **kwargs,
        )


def _snapshot(db):
    queries = {
        "workspaces": "SELECT * FROM workspaces",
        "conversations": "SELECT * FROM conversations",
        "messages": "SELECT * FROM messages",
        "keywords": "SELECT * FROM chacha_keywords" if db.backend_type == BackendType.POSTGRESQL else "SELECT * FROM keywords",
        "conversation_keywords": "SELECT * FROM conversation_keywords",
        "sync_log": "SELECT * FROM sync_log",
    }
    with chacha_operation(independent=True):
        return {
            name: sorted(
                (dict(row) for row in db.execute_query(query, read_only=True).fetchall()),
                key=lambda row: json.dumps(row, sort_keys=True, default=str),
            )
            for name, query in queries.items()
        }


@pytest.mark.parametrize("tagging_db", ["sqlite"], indirect=True)
def test_workspace_tagging_checks_owner_not_device(tagging_db):
    db, cid = tagging_db
    other = CharactersRAGDB(db.db_path_str, client_id="second-device", owner_user_id="account")
    try:
        before = _snapshot(other)
        denied = enrichment.auto_tag_conversation(other, cid, owner_user_id=db.client_id, force=True, trigger_clustering=False)
        assert not denied.updated and denied.reason == "identity_changed"
        assert _snapshot(other) == before
        result = enrichment.auto_tag_conversation(
            other, cid, owner_user_id=other.owner_user_id, force=True, trigger_clustering=False,
        )
        assert result.updated and result.keywords
        assert db.get_keywords_for_conversation(cid)
    finally:
        other.close_all_connections()


def test_workspace_tagging_rejects_replaced_incarnation(tagging_db, monkeypatch):
    db, cid = tagging_db

    def replace_identity(*args):
        original = db.get_conversation_by_id(cid)
        assert db.hard_delete_conversation(cid)
        assert db.add_conversation({
            "id": cid, "title": "Billing", "scope_type": "workspace", "workspace_id": "tag-workspace",
        }) == cid
        for text in ("new chat", "other history", "different topic"):
            db.add_message({"conversation_id": cid, "sender": "user", "content": text})
        replacement = db.get_conversation_by_id(cid)
        assert replacement["source_incarnation_id"] != original["source_incarnation_id"]
        assert replacement["history_version"] == original["history_version"]
        assert replacement["version"] == original["version"]
        return ["stale"]

    monkeypatch.setattr(enrichment, "_extract_keywords", replace_identity)
    result = _tag(db, cid)
    assert not result.updated and result.reason == "identity_changed"
    assert db.get_conversation_by_id(cid)["topic_label_source"] is None
    assert db.get_keyword_by_text("stale") is None


def test_workspace_tagging_rejects_deleted_parent(tagging_db):
    db, conversation_id = tagging_db
    assert db.workspace_store.delete_workspace("tag-workspace", 1)
    assert db.upsert_conversation_from_sync(
        conversation_id=conversation_id, title="Retained", sync_client_id=db.client_id,
        object_revision=5, object_hash="retained", scope_type="workspace", workspace_id="tag-workspace",
    )
    before = _snapshot(db)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason == "workspace_unavailable"
    assert _snapshot(db) == before


@pytest.mark.parametrize("change", ["new_message", "edit_message", "delete_message", "title", "manual", "owner", "scope", "workspace"])
def test_workspace_tagging_drops_stale_computation(tagging_db, monkeypatch, change, request):
    db, conversation_id = tagging_db
    extract = enrichment._extract_keywords
    after_change = {}
    transfer = change == "owner" and db.backend_type == BackendType.POSTGRESQL
    if transfer:
        admin = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        request.addfinalizer(admin.get_pool().close_all)

    def change_during_compute(*args, **kwargs):
        keywords = extract(*args, **kwargs)
        # SQLite checkouts are thread-local even inside independent operations.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(independent_write).result(timeout=10)
        after_change.update(_snapshot(db))
        return keywords

    def independent_write():
        with chacha_operation(independent=True):
            if not transfer:
                change_snapshot()
                return
            # The tagger stays restricted. Only the competing transfer needs admin rights.
            from psycopg import sql

            schema = db.execute_query("SELECT current_schema() AS name", read_only=True).fetchone()["name"]
            with pytest.raises(AuthorizationDeniedError):
                change_snapshot()
            with admin.transaction() as conn:
                changed = conn.execute(
                    sql.SQL("UPDATE {}.conversations SET client_id = %s WHERE id = %s").format(sql.Identifier(schema)),
                    ("other-owner", conversation_id),
                )
                assert changed.rowcount == 1

    def change_snapshot():
        conversation = db.get_conversation_by_id(conversation_id)
        latest = db.get_latest_message_for_conversation(conversation_id)
        if change == "new_message":
            db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "new evidence"})
        elif change == "edit_message":
            assert db.update_message(latest["id"], {"content": "edited evidence"}, 1)
        elif change == "delete_message":
            assert db.soft_delete_message(latest["id"], 1)
        elif change in {"title", "manual"}:
            fields = {"title": "New title"} if change == "title" else {"topic_label": "Manual", "topic_label_source": "manual"}
            assert db.update_conversation(conversation_id, fields, conversation["version"])
        else:
            if change == "workspace":
                db.workspace_store.upsert_workspace("other-workspace", "Other")
            assert db.upsert_conversation_from_sync(
                conversation_id=conversation_id, title="Moved", object_revision=8, object_hash="moved",
                sync_client_id="other-owner" if change == "owner" else db.client_id,
                scope_type="global" if change == "scope" else "workspace",
                workspace_id=None if change == "scope" else "other-workspace" if change == "workspace" else "tag-workspace",
            )

    monkeypatch.setattr(enrichment, "_extract_keywords", change_during_compute)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason in {"stale_history", "stale_conversation", "identity_changed"}
    assert _snapshot(db) == after_change


@pytest.mark.parametrize("failure", ["link", "unlink", "keyword", "metadata", "link_false", "unlink_false", "keyword_none", "metadata_false"])
def test_workspace_tagging_failure_rolls_back_metadata_and_keywords(tagging_db, monkeypatch, failure):
    db, conversation_id = tagging_db
    before = _snapshot(db)
    method = {
        "link": "link_conversation_to_keyword", "link_false": "link_conversation_to_keyword",
        "unlink": "unlink_conversation_from_keyword", "unlink_false": "unlink_conversation_from_keyword",
        "keyword": "resolve_desired_keywords", "keyword_none": "resolve_desired_keywords",
        "metadata": "update_conversation", "metadata_false": "update_conversation",
    }[failure]

    def fail(*args, **kwargs):
        if failure.endswith("false"):
            return False
        if failure.endswith("none"):
            return None
        raise CharactersRAGDBError("injected tagging failure")

    monkeypatch.setattr(db.keyword_store if failure.startswith("keyword") else db, method, fail)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason == "publication_failed"
    assert _snapshot(db) == before


def test_workspace_tagging_manual_marker_is_fenced_without_replacing_keywords(tagging_db):
    db, conversation_id = tagging_db
    conversation = db.get_conversation_by_id(conversation_id)
    assert db.update_conversation(conversation_id, {"topic_label": "Manual", "topic_label_source": "manual"}, conversation["version"])
    before = _snapshot(db)
    result = _tag(db, conversation_id, force=False)
    assert result.updated is False
    assert result.reason == "manual_override"
    after = _snapshot(db)
    assert after["keywords"] == before["keywords"]
    assert after["conversation_keywords"] == before["conversation_keywords"]
    with chacha_operation(independent=True):
        tagged = db.get_conversation_by_id(conversation_id)
        assert tagged["topic_label"] == "Manual"
        assert tagged["topic_last_tagged_message_id"]
        assert tagged["version"] == conversation["version"] + 2


@pytest.mark.parametrize("tagging_db", ["postgresql"], indirect=True)
@pytest.mark.parametrize("ownership", ["native", "raw"])
def test_workspace_tagging_native_transaction_remains_caller_owned(tagging_db, ownership):
    db, conversation_id = tagging_db
    note = db.add_note(title="Original", content="Caller")
    before = _snapshot(db)
    with chacha_operation(independent=True):
        conn = db.get_connection()
        backend = conn._backend
        raw = conn._connection
        raw.rollback()

        @contextmanager
        def raw_transaction():
            conn.execute("BEGIN")
            try:
                yield
            finally:
                raw.rollback()

        native = backend.transaction(connection=raw) if ownership == "native" else raw_transaction()

        class RollbackCaller(Exception):
            pass

        with pytest.raises(RollbackCaller), native:
            conn.execute("UPDATE notes SET title = ? WHERE id = ?", ("Pending", note))
            result = enrichment.auto_tag_conversation(db, conversation_id, owner_user_id=db.client_id, force=True)
            assert result.updated is False
            assert result.reason == "borrowed_transaction"
            assert db.get_note_by_id(note)["title"] == "Pending"
            raise RollbackCaller()
    with chacha_operation(independent=True):
        assert db.get_note_by_id(note)["title"] == "Original"
    assert _snapshot(db) == before


def test_workspace_tagging_sql_keyword_fault_rolls_back(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    before = _snapshot(db)

    def bad_link(*args, **kwargs):
        db.execute_query("SELECT missing_tagging_fixture_column FROM conversations")

    monkeypatch.setattr(db, "link_conversation_to_keyword", bad_link)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason == "publication_failed"
    assert _snapshot(db) == before


@pytest.mark.parametrize("tagging_db", ["postgresql"], indirect=True)
def test_workspace_tagging_driver_commit_failure_rolls_back(tagging_db, monkeypatch):
    from psycopg import Connection

    db, conversation_id = tagging_db
    before = _snapshot(db)
    commit = Connection.commit
    replace = enrichment._replace_local_workspace_keywords
    published = None
    failed = False

    def mark_publication(*args, **kwargs):
        nonlocal published
        result = replace(*args, **kwargs)
        published = db._connection_state().conn
        return result

    def fail_commit(connection):
        nonlocal failed
        if connection is published and not failed:
            failed = True
            raise OSError("injected driver commit failure")
        return commit(connection)

    monkeypatch.setattr(enrichment, "_replace_local_workspace_keywords", mark_publication)
    monkeypatch.setattr(Connection, "commit", fail_commit)
    result = _tag(db, conversation_id)
    assert failed
    assert result.updated is False
    assert result.reason == "publication_failed"
    assert _snapshot(db) == before


def _publication_pid(db):
    if db.backend_type == BackendType.POSTGRESQL:
        return db.get_connection()._connection.info.backend_pid
    return None


def _submit_contender(db, monkeypatch, pool, holder, operation, *args):
    """Observe actual checkout attachment and the database lock before releasing the holder."""
    from tldw_Server_API.tests.DB_Management.test_keyword_publication import _assert_advisory_wait

    attached = Future()
    backend_pool = db.backend.get_pool()
    attach = backend_pool._attach_publication

    def observe(admission):
        if holder is None:
            admission.connection.execute("PRAGMA busy_timeout = 150")
        attach(admission)
        if holder is not None and not attached.done():
            attached.set_result(admission.connection.info.backend_pid)

    with monkeypatch.context() as patch:
        patch.setattr(backend_pool, "_attach_publication", observe)
        future = pool.submit(operation, *args)
        if holder is None:
            # SQLite exposes no wait catalog. The actual operation must hit
            # the held writer lock; retry on a fresh checkout after settlement.
            if operation is _tag:
                result = future.result(timeout=5)
                assert not result.updated and result.reason == "publication_busy"
            else:
                with pytest.raises(KeywordPublicationBusyError):
                    future.result(timeout=5)
            return None
        _assert_advisory_wait(db, attached.result(timeout=5), holder)
        assert not future.done()
        return future


@pytest.mark.parametrize("commit_delete", [True, False])
def test_workspace_tagging_waits_for_deletion_commit_or_rollback(tagging_db, monkeypatch, commit_delete):
    db, conversation_id = tagging_db
    deleted = threading.Event()
    release_delete = threading.Event()
    holder = Future()

    class RollbackDelete(Exception):
        pass

    from tldw_Server_API.app.core.DB_Management.chacha import workspace_store

    publication = workspace_store.keyword_publication

    @contextmanager
    def hold_first_fence(*args, **kwargs):
        with publication(*args, **kwargs) as conn:
            yield conn
            if not deleted.is_set():
                holder.set_result(_publication_pid(db))
                deleted.set()
                assert release_delete.wait(10)
                if not commit_delete:
                    raise RollbackDelete()

    monkeypatch.setattr(workspace_store, "keyword_publication", hold_first_fence)

    def delete():
        try:
            with chacha_operation(independent=True):
                assert db.workspace_store.delete_workspace("tag-workspace", 1)
        except RollbackDelete:
            assert not commit_delete

    with ThreadPoolExecutor(max_workers=2) as pool:
        deleting = pool.submit(delete)
        try:
            assert deleted.wait(10)
            tagging = _submit_contender(db, monkeypatch, pool, holder.result(), _tag, db, conversation_id)
        finally:
            release_delete.set()
        deleting.result(timeout=10)
        result = tagging.result(timeout=10) if tagging is not None else _tag(db, conversation_id)
    assert result.updated is not commit_delete
    if commit_delete:
        assert result.reason == ("workspace_unavailable" if tagging is not None else "missing_conversation")
        with chacha_operation(independent=True):
            assert db.get_conversation_by_id(conversation_id, include_deleted=True)["topic_label_source"] is None
    else:
        with chacha_operation(independent=True):
            assert {row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)} == {"billing", "invoice", "payment", "receipt"}


@pytest.mark.parametrize("commit_tag", [True, False])
def test_workspace_deletion_waits_for_tagging_commit_or_rollback(tagging_db, monkeypatch, commit_tag):
    db, conversation_id = tagging_db
    published = threading.Event()
    release_tag = threading.Event()
    holder = Future()
    replace = enrichment._replace_local_workspace_keywords

    def hold_publication(*args, **kwargs):
        result = replace(*args, **kwargs)
        holder.set_result(_publication_pid(db))
        published.set()
        assert release_tag.wait(10)
        if not commit_tag:
            raise CharactersRAGDBError("injected tagging rollback")
        return result

    monkeypatch.setattr(enrichment, "_replace_local_workspace_keywords", hold_publication)

    def delete():
        with chacha_operation(independent=True):
            return db.workspace_store.delete_workspace("tag-workspace", 1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tagging = pool.submit(_tag, db, conversation_id)
        try:
            assert published.wait(10)
            deleting = _submit_contender(db, monkeypatch, pool, holder.result(), delete)
        finally:
            release_tag.set()
        result = tagging.result(timeout=10)
        assert (deleting.result(timeout=10) if deleting is not None else delete())
    assert result.updated is commit_tag
    with chacha_operation(independent=True):
        assert db.workspace_store.get_workspace("tag-workspace") is None
        assert db.get_conversation_by_id(conversation_id, include_deleted=True)["topic_label_source"] == ("auto" if commit_tag else None)
        if not commit_tag:
            assert db.get_keyword_by_text("billing") is None


def test_workspace_tagging_concurrent_workers_do_not_republish_same_snapshot(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    version = db.get_conversation_by_id(conversation_id)["version"]
    barrier = threading.Barrier(2)
    extract = enrichment._extract_keywords

    def synchronize(*args, **kwargs):
        tags = extract(*args, **kwargs)
        barrier.wait(timeout=10)
        return tags

    monkeypatch.setattr(enrichment, "_extract_keywords", synchronize)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: _tag(db, conversation_id), range(2)))
    assert sorted(result.updated for result in results) == [False, True]
    assert {result.reason for result in results} == {"updated", "stale_conversation"}
    with chacha_operation(independent=True):
        assert db.get_conversation_by_id(conversation_id)["version"] == version + 1


def test_workspace_tagging_compute_precedes_parent_and_conversation_locks(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    events = []
    extract = enrichment._extract_keywords
    parent = db.workspace_store.get_workspace
    resume = db.conversation_resume_store.get_roleplay_resume_state

    def compute(*args, **kwargs):
        assert events == []
        assert getattr(db._connection_state(), "tx_depth", 0) == 0
        assert not db.get_connection().in_transaction
        events.append("compute")
        return extract(*args, **kwargs)

    def lock_parent(*args, **kwargs):
        if kwargs.get("for_update"):
            assert events == ["compute"]
            events.append("parent")
        return parent(*args, **kwargs)

    def lock_conversation(*args, **kwargs):
        if kwargs.get("lock_for_update"):
            assert events == ["compute", "parent"]
            events.append("conversation")
        return resume(*args, **kwargs)

    monkeypatch.setattr(enrichment, "_extract_keywords", compute)
    monkeypatch.setattr(db.workspace_store, "get_workspace", lock_parent)
    monkeypatch.setattr(db.conversation_resume_store, "get_roleplay_resume_state", lock_conversation)
    result = _tag(db, conversation_id)
    assert result.updated is True
    assert events == ["compute", "parent", "conversation"]
    with chacha_operation(independent=True):
        conversation = db.get_conversation_by_id(conversation_id)
        assert conversation["topic_label"] == "Billing"
        assert conversation["topic_label_source"] == "auto"
        assert {row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)} == {"billing", "invoice", "payment", "receipt"}


def test_workspace_tagging_clustering_trigger_is_postcommit_and_optional(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    observed = []

    def fail_trigger(*args, **kwargs):
        observed.append(db.get_connection().in_transaction)
        assert db.get_conversation_by_id(conversation_id)["topic_label_source"] == "auto"
        raise RuntimeError("unavailable optional scheduler")

    monkeypatch.setattr(enrichment, "schedule_conversation_clustering", fail_trigger)
    with chacha_operation(independent=True):
        result = enrichment.auto_tag_conversation(db, conversation_id, owner_user_id=db.client_id, force=True)
    assert result.updated is True
    assert result.reason == "updated"
    assert observed == [False]
    with chacha_operation(independent=True):
        assert db.get_keywords_for_conversation(conversation_id)


def test_workspace_tagging_committed_discard_schedules_once(tagging_db, monkeypatch):
    db, cid = tagging_db
    version = db.get_conversation_by_id(cid)["version"]
    manager_type = type(db.transaction())
    finish = manager_type._finish_publication
    committed = []
    scheduled = []

    def discard_committed(manager, *, discard=False):
        admission = manager._publication_admission
        if admission.native_outcome == "committed":
            committed.append(admission.connection)
            discard = True
        return finish(manager, discard=discard)

    def schedule(database):
        scheduled.append(database._connection_state().conn)

    monkeypatch.setattr(manager_type, "_finish_publication", discard_committed)
    monkeypatch.setattr(enrichment, "schedule_conversation_clustering", schedule)
    with chacha_operation(independent=True):
        result = enrichment.auto_tag_conversation(db, cid, owner_user_id=db.owner_user_id, force=True)
    assert result.updated and result.reason == "updated"
    assert len(committed) == len(scheduled) == 1
    assert scheduled[0] is not committed[0]
    with chacha_operation(independent=True):
        assert db.get_conversation_by_id(cid)["version"] == version + 1
        assert set(result.keywords) == {row["keyword"] for row in db.get_keywords_for_conversation(cid)}


def test_workspace_tagging_commit_failure_rolls_back(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    before = _snapshot(db)
    transaction = db._keyword_publication
    depth = 0
    staged = []
    replace = enrichment._replace_local_workspace_keywords

    def observe_keywords(*args, **kwargs):
        result = replace(*args, **kwargs)
        staged.append(True)
        return result

    monkeypatch.setattr(enrichment, "_replace_local_workspace_keywords", observe_keywords)

    @contextmanager
    def fail_commit(**kwargs):
        nonlocal depth
        owner = depth == 0
        depth += 1
        try:
            with transaction(**kwargs) as conn:
                yield conn
                if owner and staged:
                    raise CharactersRAGDBError("injected before-commit failure")
        finally:
            depth -= 1

    monkeypatch.setattr(db, "_keyword_publication", fail_commit)
    result = _tag(db, conversation_id)
    assert result.updated is False
    assert result.reason == "publication_failed"
    assert staged == [True]
    assert _snapshot(db) == before


@pytest.mark.parametrize("tagging_db", ["postgresql"], indirect=True)
def test_workspace_tagging_and_keyword_merge_finish_without_deadlock(tagging_db, monkeypatch):
    from tldw_Server_API.tests.DB_Management.test_keyword_publication import _assert_advisory_wait

    db, conversation_id = tagging_db
    source = db.get_keyword_by_text("obsolete")
    target_id = db.add_keyword("billing")
    locked_keywords = Future()
    attempting = Future()
    release = threading.Event()
    parent_locked = threading.Event()
    merge_links = db.keyword_store._merge_keyword_links_for_table
    admission = db._keyword_publication
    parent = db.workspace_store.get_workspace

    def wait_for_tag(*args, **kwargs):
        if kwargs["link_table"] == "conversation_keywords":
            locked_keywords.set_result(db.get_connection()._connection.info.backend_pid)
            assert release.wait(10)
        return merge_links(*args, **kwargs)

    def attempt(**kwargs):
        if not attempting.done():
            attempting.set_result(db.get_connection()._connection.info.backend_pid)
        return admission(**kwargs)

    def observe_parent(*args, **kwargs):
        if kwargs.get("for_update"):
            parent_locked.set()
        return parent(*args, **kwargs)

    monkeypatch.setattr(db.keyword_store, "_merge_keyword_links_for_table", wait_for_tag)
    monkeypatch.setattr(db, "_keyword_publication", attempt)
    monkeypatch.setattr(db.workspace_store, "get_workspace", observe_parent)

    def merge():
        with chacha_operation(independent=True):
            return db.merge_keywords(source_keyword_id=source["id"], target_keyword_id=target_id, expected_source_version=source["version"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        merging = pool.submit(merge)
        try:
            holder = locked_keywords.result(timeout=10)
            tagging = pool.submit(_tag, db, conversation_id)
            _assert_advisory_wait(db, attempting.result(timeout=10), holder)
            assert not parent_locked.is_set()
        finally:
            release.set()
        merged = merging.result(timeout=10)
        tagged = tagging.result(timeout=10)
    assert parent_locked.is_set()
    assert merged["merged_conversation_links"] == 1
    assert tagged.updated is True
    with chacha_operation(independent=True):
        assert db.get_keyword_by_id(source["id"]) is None
        assert {row["keyword"] for row in db.get_keywords_for_conversation(conversation_id)} == {"billing", "invoice", "payment", "receipt"}


@pytest.mark.parametrize("second", ["merge", "tag"])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_workspace_tagging_waiter_observes_settlement(tagging_db, monkeypatch, second, commit):
    """A queued merge migrates published links; a queued tagger revalidates its snapshot."""
    from tldw_Server_API.app.core.DB_Management.chacha import keyword_store
    from tldw_Server_API.tests.DB_Management.test_keyword_publication import _assert_advisory_wait

    db, cid = tagging_db
    source = db.add_keyword("billing")
    target = db.add_keyword("accounts")
    version = db.get_conversation_by_id(cid)["version"]
    staged = Future()
    attempting = Future()
    release = threading.Event()
    replace = enrichment._replace_local_workspace_keywords

    def pid():
        if db.backend_type == BackendType.POSTGRESQL:
            return db.get_connection()._connection.info.backend_pid
        return None

    def hold_tag(*args, **kwargs):
        result = replace(*args, **kwargs)
        if not staged.done():
            staged.set_result(pid())
            assert release.wait(10)
            if not commit:
                raise CharactersRAGDBError("rollback first tag")
        return result

    def wait_for_admission():
        with chacha_operation(independent=True):
            if second == "merge":
                return db.merge_keywords(source_keyword_id=source, target_keyword_id=target, expected_source_version=1)
            return enrichment.auto_tag_conversation(
                db, cid, owner_user_id=db.owner_user_id, force=True, trigger_clustering=False,
            )

    monkeypatch.setattr(enrichment, "_replace_local_workspace_keywords", hold_tag)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tagging = pool.submit(_tag, db, cid)
        try:
            holder = staged.result(timeout=10)
            owner, name = (keyword_store, "keyword_publication") if second == "merge" else (db, "_keyword_publication")
            admission = getattr(owner, name)

            def observed(*args, **kwargs):
                if not attempting.done():
                    attempting.set_result(pid())
                return admission(*args, **kwargs)

            monkeypatch.setattr(owner, name, observed)
            waiting = pool.submit(wait_for_admission)
            waiter = attempting.result(timeout=10)
            if holder is not None:
                _assert_advisory_wait(db, waiter, holder)
            else:
                # SQLite has no lock catalog: probe the same file on a third checkout.
                probe = db.backend.connect()
                try:
                    probe.execute("PRAGMA busy_timeout = 0")
                    with pytest.raises(sqlite3.OperationalError) as busy:
                        probe.execute("BEGIN IMMEDIATE")
                    assert busy.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
                finally:
                    probe.close()
            assert not waiting.done()
        finally:
            release.set()
        assert tagging.result(timeout=10).updated is commit
        outcome = waiting.result(timeout=10)

    if second == "merge":
        assert outcome["merged_conversation_links"] == int(commit)
        expected = {"accounts", "invoice", "payment", "receipt"} if commit else {"obsolete"}
    else:
        assert outcome.reason == ("stale_conversation" if commit else "updated")
        expected = {"billing", "invoice", "payment", "receipt"}
    with chacha_operation(independent=True):
        assert {row["keyword"] for row in db.get_keywords_for_conversation(cid)} == expected
        assert db.get_conversation_by_id(cid)["version"] == version + int(commit or second == "tag")


@pytest.mark.parametrize("first", ["tag", "merge"])
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_workspace_tagging_merge_timeout_and_retry(tagging_db, monkeypatch, first, commit):
    """Hold a real staged change; a bounded loser must retry against the settled state."""
    db, cid = tagging_db
    source = db.add_keyword("billing")
    target = db.add_keyword("accounts")
    before = _snapshot(db)
    staged = threading.Event()
    release = threading.Event()

    class Abort(CharactersRAGDBError):
        pass

    def merge():
        return db.merge_keywords(source_keyword_id=source, target_keyword_id=target, expected_source_version=1)

    def pause():
        staged.set()
        assert release.wait(10)
        if not commit:
            raise Abort("rollback first writer")

    replace = enrichment._replace_local_workspace_keywords

    def pause_tag(*args, **kwargs):
        result = replace(*args, **kwargs)
        pause()
        return result

    def hold_first():
        if first == "tag":
            tagged = _tag(db, cid)
            assert tagged.reason == ("updated" if commit else "publication_failed")
            return
        with chacha_operation(independent=True):
            try:
                with db._keyword_publication():
                    merge()
                    pause()
            except Abort:
                assert not commit

    if first == "tag":
        monkeypatch.setattr(enrichment, "_replace_local_workspace_keywords", pause_tag)
    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(hold_first)
        try:
            assert staged.wait(10)
            with chacha_operation(independent=True):
                conn = db.get_connection()
                if db.backend_type == BackendType.SQLITE:
                    conn.execute("PRAGMA busy_timeout = 150")
                else:
                    with db.transaction() as setup:
                        setup.execute("SET lock_timeout = '150ms'")
                start = time.monotonic()
                if first == "tag":
                    with pytest.raises(KeywordPublicationBusyError):
                        merge()
                else:
                    result = enrichment.auto_tag_conversation(db, cid, owner_user_id=db.owner_user_id, force=True)
                    assert not result.updated and result.reason == "publication_busy"
                assert time.monotonic() - start < 3
                assert not conn.in_transaction
                assert _snapshot(db) == before
        finally:
            release.set()
        holder.result(timeout=10)

    if not commit:
        assert _snapshot(db) == before
    if first == "tag":
        assert merge()["merged_conversation_links"] == int(commit)
    else:
        tagged = _tag(db, cid)
        assert tagged.updated
        assert tagged.keywords[0] == ("accounts" if commit else "billing")
    with chacha_operation(independent=True):
        tags = {row["keyword"] for row in db.get_keywords_for_conversation(cid)}
        if first == "tag" and not commit:
            assert tags == {"obsolete"}
        else:
            assert tags == {"invoice", "payment", "receipt", "accounts" if commit else "billing"}
        assert (db.get_keyword_by_id(source) is None) == (first == "tag" or commit)


def test_workspace_tagging_does_not_settle_borrowed_transaction(tagging_db):
    db, conversation_id = tagging_db
    note = db.add_note(title="Original", content="Caller data")
    before = _snapshot(db)

    class RollbackCaller(Exception):
        pass

    with pytest.raises(RollbackCaller), chacha_operation(independent=True), db.transaction():
        db.execute_query("UPDATE notes SET title = ? WHERE id = ?", ("Pending", note))
        result = enrichment.auto_tag_conversation(db, conversation_id, owner_user_id=db.client_id, force=True)
        assert result.updated is False
        assert result.reason == "borrowed_transaction"
        assert db.get_note_by_id(note)["title"] == "Pending"
        raise RollbackCaller()
    with chacha_operation(independent=True):
        assert db.get_note_by_id(note)["title"] == "Original"
    assert _snapshot(db) == before


def test_workspace_tagging_does_not_adopt_work_started_during_compute(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    note = db.add_note(title="Original", content="Caller")
    before = _snapshot(db)

    def start_write(*args):
        conn = db.get_connection()
        if isinstance(conn, sqlite3.Connection):
            conn.execute("BEGIN")
        conn.execute("UPDATE notes SET title = ? WHERE id = ?", ("Pending", note))
        return ["billing"]

    monkeypatch.setattr(enrichment, "_extract_keywords", start_write)
    with chacha_operation(independent=True):
        try:
            result = enrichment.auto_tag_conversation(db, conversation_id, owner_user_id=db.client_id, force=True)
            assert not result.updated and result.reason == "borrowed_transaction"
            assert db.get_connection().in_transaction
            assert db.get_note_by_id(note)["title"] == "Pending"
        finally:
            db.get_connection().rollback()
    assert db.get_note_by_id(note)["title"] == "Original"
    assert _snapshot(db) == before


def test_workspace_tagging_reports_admission_busy(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    before = _snapshot(db)

    @contextmanager
    def busy_publication(**kwargs):
        raise KeywordPublicationBusyError("Keyword publication is busy")
        yield

    monkeypatch.setattr(db, "_keyword_publication", busy_publication)
    result = _tag(db, conversation_id)
    assert not result.updated and result.reason == "publication_busy"
    assert _snapshot(db) == before


def test_global_tagging_invalid_survivor_preserves_watermark_and_links(tagging_db, monkeypatch):
    db, _ = tagging_db
    character = db.add_character_card({"name": "Global"})
    cid = db.add_conversation({"character_id": character, "title": "Global"})
    db.add_message({"conversation_id": cid, "sender": "user", "content": "billing"})
    existing = db.add_keyword("retained")
    db.link_conversation_to_keyword(cid, existing)
    former = db.add_keyword("former")
    current = db.add_keyword("current")
    db.merge_keywords(source_keyword_id=former, target_keyword_id=current, expected_source_version=1)
    db.soft_delete_keyword(current, db.get_keyword_by_id(current)["version"])
    monkeypatch.setattr(enrichment, "_extract_keywords", lambda *_: ["former"])
    before = db.get_conversation_by_id(cid)
    result = _tag(db, cid)
    assert not result.updated and result.reason == "publication_failed"
    with chacha_operation(independent=True):
        assert db.get_conversation_by_id(cid) == before
        assert [row["id"] for row in db.get_keywords_for_conversation(cid)] == [existing]


def test_workspace_tagging_returns_canonical_survivors(tagging_db, monkeypatch):
    db, conversation_id = tagging_db
    source = db.add_keyword("former")
    survivor = db.add_keyword("current")
    db.merge_keywords(source_keyword_id=source, target_keyword_id=survivor, expected_source_version=1)
    monkeypatch.setattr(enrichment, "_extract_keywords", lambda *_: ["former", "current", "Former"])
    result = _tag(db, conversation_id)
    assert result.updated and result.keywords == ["current"]
    with chacha_operation(independent=True):
        assert [row["id"] for row in db.get_keywords_for_conversation(conversation_id)] == [survivor]
