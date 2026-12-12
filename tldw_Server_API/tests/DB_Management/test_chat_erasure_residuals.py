"""Exercise closed owner chat inventories against the real ChaCha database."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt, FrozenChatSubject
from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeScopeV1
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import NativeForkStoreError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def chat_db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    db = CharactersRAGDB(str(tmp_path / "erasure.sqlite"), client_id="1", backend=backend)
    yield db
    db.close_all_connections()


def bind(db, monkeypatch):
    monkeypatch.setenv("CHAT_ERASURE_ENABLED", "true")
    token = db.capture_chat_write_admission()
    receipt = DsrExecutionReceipt(
        1, "a" * 32, FrozenChatSubject(1, "pool", db.client_id, token.owner_namespace_id),
        ("chat_messages",), 1, "executing", {"chat_messages": {"state": "running"}},
    )
    with db.transaction() as conn:
        db.native_owners.acknowledge_writer_cutover(
            owner_namespace_id=token.owner_namespace_id, expected_epoch=token.epoch, protocol_version=1, conn=conn,
        )
        return receipt, db.native_erasure.bind_request(receipt, conn=conn)


def advance(db, epoch, phase):
    with db.transaction() as conn:
        return db.native_erasure.advance_phase(
            epoch.closed_epoch, expected_revision=epoch.revision, expected_phase=epoch.phase, next_phase=phase, conn=conn,
        )


def add_chat(db, *, title="eraseownedtitle", scope_type="global", workspace_id=None):
    chat = db.add_conversation({"title": title, "scope_type": scope_type, "workspace_id": workspace_id})
    message = db.add_message({"conversation_id": chat, "sender": "user", "content": "eraseownedmessage"})
    assert chat and message
    return chat, message


def test_erasure_purges_global_and_workspace_graph_and_counts_messages(chat_db, monkeypatch):
    db = chat_db
    db.workspace_store.upsert_workspace("workspace-one", "Keep workspace")
    global_chat, _ = add_chat(db)
    workspace_chat, _ = add_chat(db, scope_type="workspace", workspace_id="workspace-one")
    _, epoch = bind(db, monkeypatch)
    store = db.native_erasure

    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 1
    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 1
    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 0
    with db.transaction() as conn:
        store.require_purge_drained(epoch.closed_epoch, conn=conn)
        assert store.get_epoch(epoch.closed_epoch, conn=conn).deleted_messages == 2
        assert conn.execute("SELECT 1 FROM messages WHERE client_id = ?", (db.client_id,)).fetchone() is None
        if db.backend_type.value == "sqlite":
            assert conn.execute(
                "SELECT 1 FROM messages_fts WHERE messages_fts MATCH 'eraseownedmessage'"
            ).fetchone() is None
            assert conn.execute(
                "SELECT 1 FROM conversations_fts WHERE conversations_fts MATCH 'eraseownedtitle'"
            ).fetchone() is None
    assert db.get_conversation_by_id(global_chat, include_deleted=True) is None
    assert db.get_conversation_by_id(workspace_chat, include_deleted=True) is None
    assert db.workspace_store.get_workspace("workspace-one")["name"] == "Keep workspace"


@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
def test_erasure_rejects_damaged_fts_delete_trigger(chat_db, monkeypatch):
    conversation, _ = add_chat(chat_db)
    with chat_db.transaction() as conn:
        conn.execute("DROP TRIGGER messages_ad")
    _, epoch = bind(chat_db, monkeypatch)
    with pytest.raises(NativeForkStoreError, match="native_erasure_catalog_unqualified"):
        chat_db.native_erasure.purge_owned_chats(epoch.closed_epoch, limit=1)
    assert chat_db.get_conversation_by_id(conversation) is not None


@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
def test_erasure_rejects_old_fts_posting_without_owned_graph(chat_db, monkeypatch):
    conversation, _ = add_chat(chat_db)
    with chat_db.transaction() as conn:
        trigger = conn.execute("SELECT sql FROM main.sqlite_master WHERE name='messages_ad'").fetchone()["sql"]
        conn.execute("DROP TRIGGER messages_ad")
    assert chat_db.hard_delete_conversation(conversation)
    with chat_db.transaction() as conn:
        conn.execute(trigger)
        assert conn.execute("SELECT 1 FROM messages_fts WHERE messages_fts MATCH 'eraseownedmessage'").fetchone()
    _, epoch = bind(chat_db, monkeypatch)
    for phase in ("redact_local", "settle_assets", "redact_settled"):
        epoch = advance(chat_db, epoch, phase)
    with chat_db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_erasure_fts_incomplete"):
        chat_db.native_erasure.require_settled_graph_redacted(epoch.closed_epoch, conn=conn)


def test_local_redaction_removes_every_historical_chat_version_after_hard_delete(chat_db, monkeypatch):
    db = chat_db
    conversation, message = add_chat(db)
    assert db.update_message(message, {"content": "anothersecretversion"}, expected_version=1)
    assert db.hard_delete_conversation(conversation)
    note = db.add_note("Keep note", "Unrelated history")
    assert note
    if db.backend_type.value == "postgresql":
        # A fresh PostgreSQL schema lacks the old chat sync-log triggers. Retain
        # the exact historical row shape that a migrated store can still hold.
        with db.transaction() as conn:
            columns = {column["name"] for column in db.backend.get_table_info("sync_log", connection=conn)}
            entity_key = "entity_id" if "entity_id" in columns else "entity_uuid"
            conn.executemany(
                f"INSERT INTO sync_log (entity,{entity_key},operation,timestamp,client_id,version,payload) "
                "VALUES (?,?,?,CURRENT_TIMESTAMP,?,?,?)",  # nosec B608 - fixed catalog spellings.
                [
                    ("messages", message, "create", db.client_id, 1, '{"content":"eraseownedmessage"}'),
                    ("messages", message, "update", db.client_id, 2, '{"content":"anothersecretversion"}'),
                    ("notes", note, "create", db.client_id, 1, '{"content":"Unrelated history"}'),
                    ("messages", message, "create", "2", 1, '{"content":"Other owner"}'),
                ],
            )
    _, epoch = bind(db, monkeypatch)
    epoch = advance(db, epoch, "redact_local")
    store = db.native_erasure
    with db.transaction() as conn:
        assert conn.execute(
            "SELECT COUNT(*) AS n FROM sync_log WHERE client_id=? AND entity='messages'", (db.client_id,),
        ).fetchone()["n"] >= 2
        assert store.redact_local_chat_content(epoch.closed_epoch, limit=1, conn=conn) == 1
        with pytest.raises(NativeForkStoreError, match="native_erasure_incomplete"):
            store.require_local_content_redacted(epoch.closed_epoch, conn=conn)
    for _ in range(20):
        with db.transaction() as conn:
            if not store.redact_local_chat_content(epoch.closed_epoch, limit=2, conn=conn):
                break
    with db.transaction() as conn:
        store.require_local_content_redacted(epoch.closed_epoch, conn=conn)
        assert conn.execute(
            "SELECT 1 FROM sync_log WHERE client_id=? AND entity='notes'", (db.client_id,),
        ).fetchone() is not None
        if db.backend_type.value == "postgresql":
            assert conn.execute(
                "SELECT 1 FROM sync_log WHERE client_id='2' AND entity='messages'",
            ).fetchone() is not None


def test_macro_copies_are_redacted_and_old_worker_cannot_write_after_reopen(chat_db, monkeypatch):
    db = chat_db
    conversation, _ = add_chat(db)
    macros = ChatMacroRepository(db)
    run = macros.create_run(
        user_id=db.client_id, macro_name="Label from template", macro_command="sample",
        conversation_id=conversation, normalized_args={"topic": "secret args"},
        context_snapshot={"messages": [{"content": "secret history"}]},
        model_selection={"model": "secret model"}, output_profile="secret profile",
        admission=db.capture_chat_write_admission(),
    )
    macros.upsert_branch(run.run_id, step_id="step", output_text="secret output", citations=[{"text": "secret citation"}])
    macros.store_final_output(run.run_id, final_output="secret final", final_output_format="markdown")
    macros.update_run_status(run.run_id, status="failed", error_message="secret error")
    macros.upsert_registry_entry(
        user_id=db.client_id, name="Keep template", command="sample", description="Author-owned",
        enabled=True, source="user", builtin_version=None, schema_version=1, digest="digest",
        validation_status="valid", validation_error=None,
    )
    assert db.hard_delete_conversation(conversation)
    _, epoch = bind(db, monkeypatch)
    with pytest.raises(ConflictError, match="native_owner"):
        macros.store_final_output(run.run_id, final_output="late output", final_output_format="markdown")
    store = db.native_erasure
    epoch = advance(db, epoch, "redact_local")
    with db.transaction() as conn:
        while store.redact_local_chat_content(epoch.closed_epoch, limit=2, conn=conn):
            pass
        store.require_local_content_redacted(epoch.closed_epoch, conn=conn)
    epoch = advance(db, epoch, "settle_assets")
    epoch = advance(db, epoch, "redact_settled")
    epoch = advance(db, epoch, "verify")
    with db.transaction() as conn:
        store.verify_epoch_ready(epoch.closed_epoch, conn=conn)
        verified = store.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)
        store.reopen_verified(epoch.closed_epoch, completion_id=verified.completion_id, conn=conn)

    redacted = macros.get_run(run.run_id)
    assert redacted.status == "cancelled"
    assert redacted.normalized_args == {}
    assert redacted.context_snapshot is redacted.model_selection is redacted.final_output is redacted.error_message is None
    with db.transaction() as conn:
        assert conn.execute(
            "SELECT 1 FROM chat_macro_run_branches WHERE run_id=?", (run.run_id,),
        ).fetchone() is None
    assert macros.list_registry_entries(db.client_id)[0]["description"] == "Author-owned"
    with pytest.raises(ConflictError, match="native_"):
        macros.upsert_branch(run.run_id, step_id="step", output_text="delayed branch")


def test_unsettled_preparation_lease_blocks_purge_until_it_expires(chat_db, monkeypatch):
    db = chat_db
    operation = AuthorizedNativeOwner(db.client_id, "operation-owner", NativeScopeV1(kind="global"))
    token = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            operation, "native_fork_v1", "operation", "digest", {"secret": "request"}, admission=token, conn=conn,
        )
        db.native_forks.claim_attempt(
            operation, "native_fork_v1", "operation", "digest", now=datetime.now(timezone.utc), conn=conn,
        )
    chat, _ = add_chat(db)
    _, epoch = bind(db, monkeypatch)
    store = db.native_erasure

    with pytest.raises(NativeForkStoreError, match="native_erasure_incomplete"):
        store.purge_owned_chats(epoch.closed_epoch, limit=1)
    assert db.get_conversation_by_id(chat) is not None
    with db.transaction() as conn:
        conn.execute(
            "UPDATE native_chat_operations SET lease_expires_at=? WHERE client_id=? AND operation_id='operation'",
            ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), db.client_id),
        )
    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 1
    with db.transaction() as conn:
        store.require_purge_drained(epoch.closed_epoch, conn=conn)


def test_candidate_free_canonical_operation_is_burned_before_completion(chat_db, monkeypatch):
    db = chat_db
    owner = AuthorizedNativeOwner(db.client_id, "operation-owner", NativeScopeV1(kind="global"))
    token = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            owner, "native_fork_v1", "operation", "digest", {"secret": "request"}, admission=token, conn=conn,
        )
    receipt, epoch = bind(db, monkeypatch)
    store = db.native_erasure
    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 0
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_erasure_request_mismatch"):
        store.get_request_epoch(receipt.execution_id, request_id=2, conn=conn)
    epoch = advance(db, epoch, "redact_local")
    epoch = advance(db, epoch, "settle_assets")
    epoch = advance(db, epoch, "redact_settled")
    with db.transaction() as conn:
        assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        assert conn.execute("SELECT 1 FROM native_chat_operations WHERE client_id=?", (db.client_id,)).fetchone() is None
        assert db.native_forks.resolve_operation(owner, "native_fork_v1", "operation", "changed", conn=conn).state == "gone"
    epoch = advance(db, epoch, "verify")
    with db.transaction() as conn:
        store.verify_epoch_ready(epoch.closed_epoch, conn=conn)


def test_operation_without_original_provenance_blocks_local_verification(chat_db, monkeypatch):
    db = chat_db
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_operations (client_id,operation_kind,operation_id,owner_key,scope_type,"
            "request_digest,canonical_request_json,projection_version,state,created_at,updated_at) "
            "VALUES (?,'native_fork_v1','copied','original','global','digest','{}','native-fork-v1','gone','old','old')",
            (db.client_id,),
        )
    _, epoch = bind(db, monkeypatch)
    store = db.native_erasure
    epoch = advance(db, epoch, "redact_local")
    epoch = advance(db, epoch, "settle_assets")
    epoch = advance(db, epoch, "redact_settled")
    with db.transaction() as conn:
        assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 0
    epoch = advance(db, epoch, "verify")
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_ownership_repair_required"):
        store.verify_epoch_ready(epoch.closed_epoch, conn=conn)


def test_unsealed_unadopted_candidate_keeps_durable_work_and_blocks_settlement(chat_db, monkeypatch):
    db = chat_db
    owner = AuthorizedNativeOwner(db.client_id, "operation-owner", NativeScopeV1(kind="global"))
    token = db.capture_chat_write_admission()
    start = datetime.now(timezone.utc) - timedelta(minutes=10)
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            owner, "native_fork_v1", "fork", "digest", {}, admission=token, conn=conn,
        )
        attempt = db.native_forks.claim_attempt(owner, "native_fork_v1", "fork", "digest", now=start, conn=conn)
        db.native_assets.reserve_candidate(
            owner, "native_fork_v1", "fork", "digest", attempt.generation, "candidate",
            "namespace", "upload", "a" * 64, 3, "image/png", "file_v1",
            now=start + timedelta(seconds=1), conn=conn,
        )
    _, epoch = bind(db, monkeypatch)
    store = db.native_erasure
    assert store.purge_owned_chats(epoch.closed_epoch, limit=1) == 0
    with db.transaction() as conn:
        store.require_purge_drained(epoch.closed_epoch, conn=conn)
        work = store.list_due_work(after_work_id="", limit=10, now=datetime.now(timezone.utc), conn=conn)
        assert any(item.candidate_id == "candidate" and item.attempt_generation == 1 for item in work)
    epoch = advance(db, epoch, "redact_local")
    epoch = advance(db, epoch, "settle_assets")
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_ownership_repair_required"):
        store.list_candidates_to_reclaim(epoch.closed_epoch, limit=1, conn=conn)



@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
def test_sqlite_writer_alias_is_resolved_from_deleted_parent_history(chat_db, monkeypatch):
    db = chat_db
    chat, _ = add_chat(db)
    assert db.add_message({
        "conversation_id": chat, "sender": "assistant", "content": "old alias text", "client_id": "legacy-writer",
    })
    assert db.hard_delete_conversation(chat)
    _, epoch = bind(db, monkeypatch)
    epoch = advance(db, epoch, "redact_local")
    with db.transaction() as conn:
        store = db.native_erasure
        for _ in range(10):
            if not store.redact_local_chat_content(epoch.closed_epoch, limit=1, conn=conn):
                break
        store.require_local_content_redacted(epoch.closed_epoch, conn=conn)
        assert conn.execute(
            "SELECT 1 FROM sync_log WHERE entity='messages' AND client_id='legacy-writer'",
        ).fetchone() is None


def test_verification_keeps_a_live_orphan_claim_for_repair(chat_db, monkeypatch):
    db = chat_db
    _, epoch = bind(db, monkeypatch)
    epoch = advance(db, epoch, "redact_local")
    epoch = advance(db, epoch, "settle_assets")
    epoch = advance(db, epoch, "redact_settled")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_asset_claims (client_id,claim_id,owner_key,conversation_id,asset_id,"
            "asset_revision,content_hash,size_bytes,mime_type,representation,state,created_at,updated_at) "
            "VALUES (?,'live-claim','original','removed-chat','asset',1,?,7,'image/png','embedded_image_v1',"
            "'live','old','old')",
            (db.client_id, "a" * 64),
        )
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn) == 0
    epoch = advance(db, epoch, "verify")
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_erasure_incomplete"):
        db.native_erasure.verify_epoch_ready(epoch.closed_epoch, conn=conn)


def test_erased_retention_key_is_read_before_request_digest(chat_db, monkeypatch):
    from tldw_Server_API.tests.DB_Management.test_native_retention_receipts import payload, request

    db = chat_db
    chat, _ = add_chat(db)
    owner = AuthorizedNativeOwner(db.client_id, "native:alice", NativeScopeV1(kind="global"))
    original = request(payload(chat, scope=owner.scope))
    token = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(
            owner, original.operation_kind, original.operation_id, original.request_digest,
            original.model_dump(mode="json"), admission=token, conn=conn,
        )
    _, epoch = bind(db, monkeypatch)
    store = db.native_erasure
    assert store.purge_owned_chats(epoch.closed_epoch, limit=2) == 1
    epoch = advance(db, epoch, "redact_local")
    epoch = advance(db, epoch, "settle_assets")
    epoch = advance(db, epoch, "redact_settled")
    with db.transaction() as conn:
        assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        replay = original.model_copy(update={"request_digest": "0" * 64})
        assert db.native_forks.reserve_retention_operation(owner, replay, conn=conn).state == "gone"


@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
def test_local_history_verification_refuses_shadow_store(chat_db, monkeypatch):
    db = chat_db
    add_chat(db)
    _, epoch = bind(db, monkeypatch)
    assert db.native_erasure.purge_owned_chats(epoch.closed_epoch, limit=1) == 1
    epoch = advance(db, epoch, "redact_local")
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_erasure_catalog_unqualified"):
        conn.execute(
            "CREATE TEMP TABLE sync_log (change_id INTEGER, client_id TEXT, entity TEXT, entity_id TEXT, payload TEXT)"
        )
        db.native_erasure.require_local_content_redacted(epoch.closed_epoch, conn=conn)


def test_verified_proof_page_closes_when_original_owner_reopens(chat_db, monkeypatch):
    db = chat_db
    _, epoch = bind(db, monkeypatch)
    for phase in ("redact_local", "settle_assets", "redact_settled", "verify"):
        epoch = advance(db, epoch, phase)
    store = db.native_erasure
    with db.transaction() as conn:
        store.verify_epoch_ready(epoch.closed_epoch, conn=conn)
        verified = store.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)
        assert store.list_settlement_proofs(epoch.closed_epoch, after_candidate_id="", limit=1, conn=conn) == ()
        store.reopen_verified(epoch.closed_epoch, completion_id=verified.completion_id, conn=conn)
    with db.transaction() as conn, pytest.raises(NativeForkStoreError, match="native_erasure_phase_stale"):
        store.list_settlement_proofs(epoch.closed_epoch, after_candidate_id="", limit=1, conn=conn)
