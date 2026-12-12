"""Caller-transaction boundaries for redacting a settled native operation."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from queue import Queue
from time import monotonic, sleep

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt, FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import NAMESPACE, _reserve, owner
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import bind, persisted_receipt, qualify
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup

pytestmark = pytest.mark.integration
CHAT_VERSION_SQL = "SELECT version FROM db_schema_version WHERE schema_name = 'rag_char_chat_schema'"


def _bind_qualified_transfer(db, request, generation, monkeypatch):
    identity = ErasedAssetIdentity(
        client_id=db.client_id,
        owner_namespace_id=request.subject.owner_namespace_id,
        candidate_id="candidate-one",
        attempt_generation=generation,
        quota_reservation_key="candidate-one",
        user_pool_id=request.subject.user_pool_id,
        pool_ids=(request.subject.user_pool_id,),
        authority_id="original-authority",
        root_generation="original-root",
        host_id="original-host",
        namespace_id=NAMESPACE,
        upload_id="upload-one",
    )
    _seed_qualified_transfer(db, identity)
    qualify(db, monkeypatch)
    return identity, bind(db, request)


def _advance_to_redaction(db, epoch, *, conn):
    for next_phase in ("redact_local", "settle_assets", "redact_settled"):
        epoch = db.native_erasure.advance_phase(
            epoch.closed_epoch, expected_revision=epoch.revision, expected_phase=epoch.phase,
            next_phase=next_phase, conn=conn,
        )
    return epoch


@pytest.mark.asyncio
async def test_redaction_requires_bound_epoch_exact_quota_ack_and_burns_only_settled_operation(
    sqlite_receipt_setup, monkeypatch,
):
    db = sqlite_receipt_setup["db"]
    _reserve(db, candidate="other-candidate", namespace="b" * 32, upload="other-upload", operation="other-fork")
    generation = _reserve(db)
    request = await persisted_receipt(sqlite_receipt_setup, db, "settled-operation")
    identity, epoch = _bind_qualified_transfer(db, request, generation, monkeypatch)
    partial = ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False)

    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_erasure_epoch_missing"):
            db.native_erasure.record_settlement(partial, closed_epoch=epoch.closed_epoch + 1, conn=conn)
        with pytest.raises(ValueError, match="native_asset_settlement_mismatch"):
            wrong = replace(partial, identity=replace(identity, root_generation="other-root"))
            db.native_erasure.record_settlement(wrong, closed_epoch=epoch.closed_epoch, conn=conn)
        with pytest.raises(ValueError, match="native_asset_settlement_mismatch"):
            wrong = replace(partial, identity=replace(identity, pool_ids=(*identity.pool_ids, "foreign-pool")))
            db.native_erasure.record_settlement(wrong, closed_epoch=epoch.closed_epoch, conn=conn)
        db.native_erasure.record_settlement(partial, closed_epoch=epoch.closed_epoch, conn=conn)
        assert db.native_erasure.get_settlement(
            epoch.closed_epoch, identity.candidate_id, generation, conn=conn,
        ) == partial
        epoch = _advance_to_redaction(db, epoch, conn=conn)
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn) == 0
        db.native_erasure.record_settlement(replace(partial, quota_erased=True), closed_epoch=epoch.closed_epoch, conn=conn)

    with db.transaction() as conn:
        with pytest.raises(sqlite3.IntegrityError, match="native_transfer_immutable"):
            conn.execute("DELETE FROM native_chat_transfers WHERE candidate_id = ?", (identity.candidate_id,))

        def refuse_operation_delete(action, name, *_args):
            if action == sqlite3.SQLITE_DELETE and name == "native_chat_operations":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(refuse_operation_delete)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn)
        finally:
            conn.set_authorizer(None)
        assert conn.execute("SELECT candidate_id FROM native_chat_transfers").fetchone()["candidate_id"] == identity.candidate_id
        assert conn.execute("SELECT operation_id FROM native_chat_erased_keys").fetchone() is None
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn) == 1
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn) == 0
        assert conn.execute("SELECT candidate_id FROM native_chat_asset_candidates").fetchone()["candidate_id"] == "other-candidate"
        assert conn.execute("SELECT operation_id FROM native_chat_operations").fetchone()["operation_id"] == "other-fork"
        assert conn.execute("SELECT operation_id FROM native_chat_erased_keys").fetchone()["operation_id"] == "fork-one"
        assert db.native_erasure.get_settlement(
            epoch.closed_epoch, identity.candidate_id, generation, conn=conn,
        ) == replace(partial, quota_erased=True)
        epoch = db.native_erasure.advance_phase(
            epoch.closed_epoch, expected_revision=epoch.revision, expected_phase=epoch.phase,
            next_phase="verify", conn=conn,
        )
        epoch = db.native_erasure.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)
        db.native_erasure.reopen_verified(epoch.closed_epoch, completion_id=epoch.completion_id, conn=conn)

    for field, original in (
        ("candidate", identity.candidate_id), ("namespace", identity.namespace_id), ("upload", identity.upload_id),
    ):
        aliases = {"candidate": "fresh-candidate", "namespace": "c" * 32, "upload": "fresh-upload", field: original}
        with pytest.raises(sqlite3.IntegrityError, match="native_asset_erased"):
            _reserve(db, operation="attempted-reuse-" + field, **aliases)


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_terminal_guard_migrates_exact_predecessor(engine, request, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.native_catalog_convergence import qualify_chat_catalogs
    from tldw_Server_API.app.core.DB_Management.chacha.native_settlement_schema import (
        POSTGRES_SETTLEMENT_VERSION,
        SQLITE_SETTLEMENT_VERSION,
    )

    pg = engine == "postgres"
    version = POSTGRES_SETTLEMENT_VERSION if pg else SQLITE_SETTLEMENT_VERSION
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config")) if pg else None
    kwargs = {"db_path": tmp_path / "predecessor.db", "client_id": "1", "owner_user_id": "1", "backend": backend}
    version_attribute = "_POSTGRES_SCHEMA_VERSION" if pg else "_CURRENT_SCHEMA_VERSION"
    current_version = getattr(CharactersRAGDB, version_attribute)
    try:
        with monkeypatch.context() as old:
            old.setattr(CharactersRAGDB, version_attribute, version - 1)
            previous = CharactersRAGDB(**kwargs)
            try:
                _reserve(previous)
                with previous.transaction() as conn:
                    candidate = dict(conn.execute("SELECT * FROM native_chat_asset_candidates").fetchone())
                    assert conn.execute(CHAT_VERSION_SQL).fetchone()["version"] == version - 1
                    assert qualify_chat_catalogs(conn, postgres=pg, require_erasure=True) == (True, True)
            finally:
                previous.close_connection()
        current = CharactersRAGDB(**kwargs)
        try:
            with current.transaction() as conn:
                assert conn.execute(CHAT_VERSION_SQL).fetchone()["version"] == current_version
                assert qualify_chat_catalogs(conn, postgres=pg, require_erasure=True, require_settlement=True) == (True, True)
                assert dict(conn.execute("SELECT * FROM native_chat_asset_candidates").fetchone()) == candidate
        finally:
            current.close_connection()
    finally:
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            "UPDATE native_chat_erased_keys SET rowid = rowid + 1 WHERE rowid = ? AND client_id = ?",
            id="immutable-rowid",
        ),
        pytest.param(
            "INSERT INTO native_chat_erased_keys (rowid,client_id,operation_kind,operation_id,created_at) "
            "VALUES (?,?,'native_fork_v1','other-key','stamp')",
            id="occupied-rowid",
        ),
    ],
)
def test_sqlite_burned_operation_key_protects_its_storage_row(sqlite_receipt_setup, statement):
    db = sqlite_receipt_setup["db"]
    with db.transaction() as conn:
        key = (db.client_id, "native_fork_v1", "burned-key")
        conn.execute(
            "INSERT INTO native_chat_erased_keys (client_id,operation_kind,operation_id,created_at) VALUES (?,?,?,'stamp')",
            key,
        )
        original = conn.execute(
            "SELECT rowid FROM native_chat_erased_keys WHERE client_id=? AND operation_kind=? AND operation_id=?", key,
        ).fetchone()["rowid"]

        with pytest.raises(sqlite3.IntegrityError, match="native_erasure_identity_immutable"):
            conn.execute(statement, (original, db.client_id))

        assert db.native_forks.resolve_operation(owner(), key[1], key[2], "retired", conn=conn).state == "gone"


def test_sqlite_refused_version_publish_rolls_back_settlement_guards(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.native_settlement_schema import SQLITE_SETTLEMENT_VERSION

    kwargs = {"db_path": tmp_path / "refused.db", "client_id": "1"}
    guard_query = "SELECT name, sql FROM main.sqlite_master WHERE type='trigger' AND name LIKE 'native_chat_%' ORDER BY name"
    with monkeypatch.context() as old:
        old.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", SQLITE_SETTLEMENT_VERSION - 1)
        previous = CharactersRAGDB(**kwargs)
        with previous.transaction() as conn:
            original_guards = tuple(map(tuple, conn.execute(guard_query)))
            conn.execute(f"""
                CREATE TRIGGER reject_settlement_publish BEFORE UPDATE ON db_schema_version
                WHEN NEW.schema_name='rag_char_chat_schema' AND NEW.version={SQLITE_SETTLEMENT_VERSION}
                BEGIN SELECT RAISE(ABORT, 'settlement publish refused'); END
            """)
        previous.close_connection()
    with pytest.raises(CharactersRAGDBError, match="settlement publish refused"):
        CharactersRAGDB(**kwargs)
    with monkeypatch.context() as old:
        old.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", SQLITE_SETTLEMENT_VERSION - 1)
        previous = CharactersRAGDB(**kwargs)
        try:
            with previous.transaction() as conn:
                assert conn.execute(CHAT_VERSION_SQL).fetchone()["version"] == SQLITE_SETTLEMENT_VERSION - 1
                assert tuple(map(tuple, conn.execute(guard_query))) == original_guards
                conn.execute("DROP TRIGGER reject_settlement_publish")
        finally:
            previous.close_connection()
    current = CharactersRAGDB(**kwargs)
    current.close_connection()


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_exact_current_marker_cannot_replace_settlement_guards(engine, request, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.native_settlement_schema import (
        POSTGRES_SETTLEMENT_VERSION,
        SQLITE_SETTLEMENT_VERSION,
    )

    pg = engine == "postgres"
    version = POSTGRES_SETTLEMENT_VERSION if pg else SQLITE_SETTLEMENT_VERSION
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config")) if pg else None
    kwargs = {"db_path": tmp_path / "damaged.db", "client_id": "1", "owner_user_id": "1", "backend": backend}
    version_attribute = "_POSTGRES_SCHEMA_VERSION" if pg else "_CURRENT_SCHEMA_VERSION"
    try:
        with monkeypatch.context() as old:
            old.setattr(CharactersRAGDB, version_attribute, version - 1)
            source = CharactersRAGDB(**kwargs)
            try:
                token = source.capture_chat_write_admission()
                note_id = source.add_note("Ordinary note", "Readable after native catalog damage")
                with source.transaction() as conn:
                    conn.execute(
                        "UPDATE db_schema_version SET version = ? WHERE schema_name = 'rag_char_chat_schema'",
                        (version,),
                    )
            finally:
                source.close_connection()
        # Exercise the original deployed exact-current path for this marker.
        monkeypatch.setattr(CharactersRAGDB, version_attribute, version)
        current = CharactersRAGDB(**kwargs)
        try:
            assert current.get_note_by_id(note_id)["title"] == "Ordinary note"
            with pytest.raises(ConflictError, match="native_erasure_catalog_unqualified"):
                current.capture_chat_write_admission()
            with current.transaction() as conn, pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
                current.native_erasure.get_settlement(1, "candidate-one", 1, conn=conn)
        finally:
            current.close_connection()
        with pytest.raises((ValueError, CharactersRAGDBError), match="chat_catalog_convergence_unqualified"):
            CharactersRAGDB(**kwargs, expected_owner_namespace_id=token.owner_namespace_id)
    finally:
        if backend is not None:
            backend.get_pool().close_all()


def test_postgres_redaction_locks_operation_before_owner(pg_database_config, tmp_path, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(tmp_path / "locks.db", "1", owner_user_id="1", backend=backend)
    redactor_pids = Queue()

    def redact():
        with chacha_operation(independent=True), db.transaction() as conn:
            redactor_pids.put(conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"])
            return db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=5, conn=conn)

    try:
        generation = _reserve(db)
        token = db.capture_chat_write_admission()
        request = DsrExecutionReceipt(
            request_id=1, execution_id="d" * 32,
            subject=FrozenChatSubject(1, "test-user-pool", db.client_id, token.owner_namespace_id),
            categories=("chat_messages",), revision=0, state="recorded",
            outcomes={"chat_messages": {"state": "pending"}},
        )
        identity, epoch = _bind_qualified_transfer(db, request, generation, monkeypatch)
        with db.transaction() as conn:
            db.native_erasure.record_settlement(ErasedAssetReceipt(identity, True, True), closed_epoch=epoch.closed_epoch, conn=conn)
            epoch = _advance_to_redaction(db, epoch, conn=conn)
        db.close_connection()

        with ThreadPoolExecutor(max_workers=1) as executor:
            with chacha_operation(independent=True), db.transaction() as holding:
                assert db.native_forks._row(owner(), "native_fork_v1", "fork-one", conn=holding) is not None
                holder_pid = holding.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
                result = executor.submit(redact)
                redactor_pid = redactor_pids.get(timeout=10)
                deadline = monotonic() + 10
                while holder_pid not in holding.execute("SELECT pg_blocking_pids(?) AS pids", (redactor_pid,)).fetchone()["pids"]:
                    assert monotonic() < deadline, "Redaction never waited for the held operation."
                    sleep(0.05)
                holding.execute("SET LOCAL lock_timeout = '1s'")
                lifecycle = db.native_owners.lock(db.client_id, conn=holding, create=False)
                assert lifecycle["state"] == "erasing"
            assert result.result(timeout=10) == 1
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def _seed_qualified_transfer(db, identity):
    """Exercise the real ChaCha transfer schema independently of the physical producer."""
    with db.transaction() as conn:
        conn.execute(
            "UPDATE native_chat_asset_candidates SET state='discarded' WHERE client_id=? AND candidate_id=?",
            (db.client_id, identity.candidate_id),
        )
        candidate = conn.execute(
            "SELECT * FROM native_chat_asset_candidates WHERE client_id=? AND candidate_id=?",
            (db.client_id, identity.candidate_id),
        ).fetchone()
        conn.execute(
            """INSERT INTO native_chat_transfers (
                client_id,candidate_id,attempt_generation,quota_user_id,quota_user_pool_id,
                physical_authority_id,root_generation,host_id,storage_namespace_id,upload_id,storage_key,
                transfer_json,transfer_digest,quota_reservation_key,authority_snapshot_json,
                authority_snapshot_digest,physical_registration_json,physical_registration_digest,
                reserve_ack_json,removal_proof_json,release_ack_json,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,'{}','fixture-transfer',?,'{}','fixture-authority','{}','fixture-registry','{}','{}',?,'stamp')""",
            (
                db.client_id, identity.candidate_id, identity.attempt_generation, int(db.client_id), identity.user_pool_id,
                identity.authority_id, identity.root_generation, identity.host_id, identity.namespace_id, identity.upload_id,
                f"blobs/v2/{identity.namespace_id}/{candidate['expected_hash']}.blob", identity.quota_reservation_key,
                json.dumps({"pool_ids": identity.pool_ids, "state": "released"}, sort_keys=True, separators=(",", ":")),
            ),
        )
