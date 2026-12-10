"""Exercise the original owner namespace and epoch on both real database backends."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
import json
from dataclasses import replace

import pytest_asyncio
from tldw_Server_API.tests.AuthNZ.conftest import isolated_test_environment as isolated_test_environment

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from datetime import datetime, timezone

import pytest

from tldw_Server_API.tests.DB_Management.test_native_fork_transactions import native_fork_db as native_fork_db, owner


def test_namespace_epoch_fences_existing_native_operation(native_fork_db):
    db = native_fork_db
    original = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_forks.reserve_operation(owner(), "native_fork_v1", "one", "digest", {}, admission=original, conn=conn)
    with db.transaction() as conn:
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
    with db.transaction() as conn:
        db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_owner_epoch_stale"):
            db.native_forks.claim_attempt(
                owner(), "native_fork_v1", "one", "digest", now=datetime.now(timezone.utc), conn=conn
            )
    assert db.capture_chat_write_admission().epoch == closed


def test_old_namespace_token_cannot_enter_sqlite_replacement(native_fork_db, tmp_path):
    db = native_fork_db
    original = db.capture_chat_write_admission()
    replacement = CharactersRAGDB(db_path=str(tmp_path / "replacement.db"), client_id="alice")
    try:
        fresh = replacement.capture_chat_write_admission()
        assert fresh.epoch == original.epoch
        assert fresh.owner_namespace_id != original.owner_namespace_id
        with replacement.transaction() as conn:
            with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
                replacement.require_chat_write_admission(original, conn=conn)
    finally:
        replacement.close_connection()


def test_namespace_survives_reopen_and_refuses_direct_replacement(native_fork_db):
    db = native_fork_db
    original = db.capture_chat_write_admission()
    with pytest.raises(
        Exception,
        match="native_owner_namespace_immutable"
        if db.backend_type.value == "sqlite"
        else "PostgreSQL query execution failed",
    ):
        with db.transaction() as conn:
            conn.execute(
                "UPDATE native_chat_owner_lifecycle SET owner_namespace_id = ? WHERE client_id = ?",
                ("b" * 32, db.client_id),
            )
    assert db.capture_chat_write_admission() == original


def test_strict_token_preserves_original_namespace(native_fork_db):
    from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
        decode_native_admission,
        encode_native_admission,
    )

    original = native_fork_db.capture_chat_write_admission()
    assert decode_native_admission(encode_native_admission(original), expected_client_id="alice") == original
    value = json.loads(encode_native_admission(original))
    assert set(value) == {"version", "client_id", "epoch", "owner_namespace_id"}
    for change in ({"epoch": True}, {"version": True}, {"owner_namespace_id": "bad"}, {"extra": 1}):
        with pytest.raises(ValueError, match="invalid_native_admission"):
            decode_native_admission(json.dumps(value | change), expected_client_id="alice")
    del value["owner_namespace_id"]
    with pytest.raises(ValueError, match="invalid_native_admission"):
        decode_native_admission(json.dumps(value), expected_client_id="alice")


def test_namespace_token_is_checked_before_epoch(native_fork_db):
    db = native_fork_db
    original = db.capture_chat_write_admission()
    with db.transaction() as conn:
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            db.require_chat_write_admission(replace(original, owner_namespace_id="b" * 32, epoch=999), conn=conn)


def test_actual_connection_catalog_damage_and_temp_shadow_refuse(native_fork_db):
    db = native_fork_db
    original = db.capture_chat_write_admission()

    class Rollback(Exception):
        pass

    for damage in ("temp", "guard"):
        with pytest.raises(Rollback):
            with db.transaction() as conn:
                if damage == "temp":
                    conn.execute("CREATE TEMP TABLE native_chat_erasure_epochs (untrusted TEXT)")
                else:
                    conn.execute(
                        "DROP TRIGGER native_chat_erasure_epochs_update_authority_guard ON native_chat_erasure_epochs"
                        if db.backend_type.value == "postgresql"
                        else "DROP TRIGGER native_chat_erasure_epochs_update_authority_guard"
                    )
                with pytest.raises(ValueError, match="(chat_catalog_convergence|native_erasure_catalog)_unqualified"):
                    db.native_owners.lock(db.client_id, conn=conn)
                raise Rollback()
    assert db.capture_chat_write_admission() == original
    if db.backend_type.value == "sqlite":
        db.execute_query("PRAGMA ignore_check_constraints=ON")
        try:
            with db.transaction() as conn:
                with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
                    db.native_owners.lock(db.client_id, conn=conn)
        finally:
            db.execute_query("PRAGMA ignore_check_constraints=OFF")
        db.execute_query("PRAGMA foreign_keys=OFF")
        try:
            with db.transaction() as conn:
                with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
                    db.native_owners.lock(db.client_id, conn=conn)
        finally:
            db.execute_query("PRAGMA foreign_keys=ON")


def test_immutable_erasure_values_refuse_coercible_and_contradictory_identity():
    from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import (
        ChatCleanupWork,
        ChatErasureEpoch,
        ErasedAssetIdentity,
        ErasedAssetReceipt,
    )

    epoch = ChatErasureEpoch("1", "a" * 32, 1, "purge", 0, None, 0)
    work = ChatCleanupWork("work", "1", "a" * 32, "epoch_phase", "purge", 1, None, None, 1, "pending", None, None)
    identity = ErasedAssetIdentity(
        "1", "a" * 32, "candidate", 1, "quota", "pool", ("pool",), "authority", "root", "host", "namespace", "upload"
    )
    for changes in (
        {"closed_epoch": True},
        {"revision": "1"},
        {"phase": "unknown"},
        {"completion_id": "b" * 32},
        {"deleted_messages": -1},
    ):
        with pytest.raises(ValueError):
            replace(epoch, **changes)
    for changes in (
        {"delivery_generation": True},
        {"candidate_id": "candidate"},
        {"kind": "unknown"},
        {"state": "blocked"},
        {"blocker_code": "raw exception"},
    ):
        with pytest.raises(ValueError):
            replace(work, **changes)
    for changes in ({"attempt_generation": True}, {"upload_id": ""}, {"pool_ids": []}, {"pool_ids": ("pool", "pool")}):
        with pytest.raises(ValueError):
            replace(identity, **changes)
    with pytest.raises(ValueError):
        ErasedAssetReceipt(identity, 1, True)
    with pytest.raises(ValueError):
        ErasedAssetReceipt(identity, True, True, "unknown")


@pytest.mark.parametrize("native_fork_db", ["sqlite"], indirect=True)
def test_sqlite_replace_cannot_steal_permanent_namespace(native_fork_db):
    db = native_fork_db
    token = db.capture_chat_write_admission()
    with pytest.raises(Exception, match="native_owner_namespace_immutable"):
        with db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO native_chat_owner_lifecycle (client_id, admission_epoch, state, created_at, updated_at, owner_namespace_id, writer_protocol_version) VALUES ('bob',0,'open','stamp','stamp',?,0)",
                (token.owner_namespace_id,),
            )
    assert db.capture_chat_write_admission() == token


async def persisted_receipt(setup, db, key):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
    from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.tests.Admin.test_dsr_execution_receipts import request_values

    token = db.capture_chat_write_admission()
    native = AuthnzNativeStorageRepo(setup["pool"])
    pool_id = await native.subject_pool_identity(setup["user_id"])
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=token.owner_namespace_id)
    repo = AuthnzDataSubjectRequestsRepo(db_pool=setup["pool"])
    await repo.ensure_schema()
    return await repo.record_erasure_request(
        request_values=request_values(setup["user_id"], key=key, categories=["chat_messages"]),
        subject=FrozenChatSubject(setup["user_id"], pool_id, str(setup["user_id"]), token.owner_namespace_id),
    )


def qualify(db, monkeypatch):
    monkeypatch.setenv("CHAT_ERASURE_ENABLED", "true")
    token = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.native_owners.acknowledge_writer_cutover(
            owner_namespace_id=token.owner_namespace_id, expected_epoch=token.epoch, protocol_version=1, conn=conn
        )


def bind(db, receipt):
    with db.transaction() as conn:
        return db.native_erasure.bind_request(receipt, conn=conn)


def complete(db, epoch):
    for phase in ("redact_local", "settle_assets", "redact_settled", "verify"):
        with db.transaction() as conn:
            epoch = db.native_erasure.advance_phase(
                epoch.closed_epoch,
                expected_revision=epoch.revision,
                expected_phase=epoch.phase,
                next_phase=phase,
                conn=conn,
            )
    with db.transaction() as conn:
        return db.native_erasure.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)


@pytest_asyncio.fixture
async def sqlite_receipt_setup(tmp_path):
    """Real Task1 SQLite pool/receipt authority without physical provisioning."""
    import os
    from unittest.mock import patch

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.DB_Management.content_backend import clear_cached_backend
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.tests.Admin.test_data_subject_requests_repo import _setup_env
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    with patch.dict(os.environ):
        _setup_env(tmp_path)
        os.environ["TLDW_CONTENT_DB_BACKEND"] = "sqlite"
        clear_cached_backend()
        await reset_db_pool()
        reset_settings()
        db = None
        try:
            pool = await get_db_pool()
            user_id = await ensure_test_user(pool, "epochs-subject", "epochs-subject@example.test")
            kwargs = {
                "db_path": str(DatabasePaths.get_chacha_db_path(user_id)),
                "client_id": str(user_id),
                "owner_user_id": str(user_id),
            }
            db = CharactersRAGDB(**kwargs)
            original = db.capture_chat_write_admission()
            native = AuthnzNativeStorageRepo(pool)
            pool_id = await native.subject_pool_identity(user_id)
            await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=original.owner_namespace_id)
            yield {"db": db, "pool": pool, "user_id": user_id, "kwargs": kwargs}
        finally:
            if db is not None:
                db.close_all_connections()
            await reset_db_pool()
            reset_settings()
            clear_cached_backend()


@pytest.mark.asyncio
async def test_sqlite_acknowledged_before_reopen_finishes_discovery(sqlite_receipt_setup, monkeypatch):
    db = sqlite_receipt_setup["db"]
    receipts = [await persisted_receipt(sqlite_receipt_setup, db, "early-ack-" + str(i)) for i in range(2)]
    qualify(db, monkeypatch)
    epoch = bind(db, receipts[0])
    assert bind(db, receipts[1]) == epoch
    completed = complete(db, epoch)
    for receipt in receipts:
        with db.transaction() as conn:
            db.native_erasure.acknowledge_request(
                receipt.execution_id, completion_id=completed.completion_id, conn=conn
            )
    with db.transaction() as conn:
        reopened = db.native_erasure.reopen_verified(
            completed.closed_epoch, completion_id=completed.completion_id, conn=conn
        )
        work = dict(
            conn.execute(
                "SELECT * FROM native_chat_cleanup_work WHERE client_id=? AND closed_epoch=? AND phase='reopened'",
                (db.client_id, reopened.closed_epoch),
            ).fetchone()
        )
        assert work["state"] == "verified"
    with db.transaction() as conn:
        assert (
            db.native_erasure.reopen_verified(reopened.closed_epoch, completion_id=reopened.completion_id, conn=conn)
            == reopened
        )
        replay = dict(
            conn.execute("SELECT * FROM native_chat_cleanup_work WHERE work_id=?", (work["work_id"],)).fetchone()
        )
        assert replay == work


def _frozen_sqlite_file_snapshot(path):
    """Read actual authority and catalog without creating or changing the file."""
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.sqlite_policy import _sqlite_readonly_uri

    with closing(sqlite3.connect(_sqlite_readonly_uri(path), uri=True)) as conn:
        return (
            conn.execute("SELECT name,type,sql FROM sqlite_master ORDER BY name").fetchall(),
            conn.execute("SELECT * FROM native_chat_owner_lifecycle ORDER BY client_id").fetchall(),
            conn.execute("SELECT * FROM db_schema_version ORDER BY schema_name").fetchall(),
        )


@pytest.mark.parametrize("target", ["replacement", "missing", "existing_pool"])
def test_frozen_sqlite_injected_backend_refuses_different_target(tmp_path, target):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    a_path, b_path = tmp_path / "original.db", tmp_path / "other.db"
    a = CharactersRAGDB(db_path=str(a_path), client_id="1", owner_user_id="1")
    b = None
    candidate = None
    supplied = None
    try:
        original = a.capture_chat_write_admission()
        before_a = _frozen_sqlite_file_snapshot(a_path)
        if target == "missing":
            supplied = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(b_path)))
            assert supplied._pool is None
            before_b = None
        else:
            b = CharactersRAGDB(db_path=str(b_path), client_id="1", owner_user_id="1")
            assert b.capture_chat_write_admission().owner_namespace_id != original.owner_namespace_id
            supplied = b.backend
            before_b = _frozen_sqlite_file_snapshot(b_path)
            if target == "existing_pool":
                assert supplied._pool.db_path == str(b_path.resolve())
                supplied.config.sqlite_path = str(a_path)
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            candidate = CharactersRAGDB(
                db_path=str(a_path),
                backend=supplied,
                client_id="1",
                owner_user_id="1",
                expected_owner_namespace_id=original.owner_namespace_id,
            )
        assert _frozen_sqlite_file_snapshot(a_path) == before_a
        if before_b is None:
            assert not b_path.exists()
            assert supplied._pool is None
        else:
            assert _frozen_sqlite_file_snapshot(b_path) == before_b
    finally:
        if candidate is not None:
            candidate.close_connection()
        if b is not None:
            b.close_all_connections()
        if supplied is not None and supplied._pool is not None:
            supplied._pool.close_all()
        a.close_all_connections()


@pytest.mark.parametrize("uri", [False, True])
def test_frozen_sqlite_injected_backend_accepts_same_file_target(tmp_path, uri):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    path = tmp_path / "qualified original.db"
    a = CharactersRAGDB(db_path=str(path), client_id="1", owner_user_id="1")
    supplied = None
    candidate = None
    try:
        original = a.capture_chat_write_admission()
        before = _frozen_sqlite_file_snapshot(path)
        target = path.as_uri() if uri else str(path)
        supplied = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=target))
        candidate = CharactersRAGDB(
            db_path=str(path),
            backend=supplied,
            client_id="1",
            owner_user_id="1",
            expected_owner_namespace_id=original.owner_namespace_id,
        )
        assert candidate.capture_chat_write_admission() == original
        assert _frozen_sqlite_file_snapshot(path) == before
    finally:
        if candidate is not None:
            candidate.close_connection()
        if supplied is not None and supplied._pool is not None:
            supplied._pool.close_all()
        a.close_all_connections()


@pytest.mark.parametrize("target", ["replacement", "missing", "existing_pool"])
def test_frozen_sqlite_literal_tilde_uri_refuses_actual_other_file(tmp_path, monkeypatch, target):
    import os
    from pathlib import Path

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    a_path = tmp_path / "expanded" / "original.db"
    relative = os.path.relpath(a_path, Path.home().resolve().parent)
    cwd = tmp_path / "literal" / "deep"
    cwd.mkdir(parents=True)
    (cwd / "~").mkdir()
    monkeypatch.chdir(cwd)
    raw_uri = "file:~/../" + relative
    b_path = (cwd / "~" / ".." / relative).resolve()
    assert tmp_path.resolve() in b_path.parents and b_path != a_path.resolve()
    b_path.parent.mkdir(parents=True, exist_ok=True)
    a = CharactersRAGDB(db_path=str(a_path), client_id="1", owner_user_id="1")
    b = candidate = supplied = None
    try:
        original = a.capture_chat_write_admission()
        before_a = _frozen_sqlite_file_snapshot(a_path)
        before_b = None
        if target != "missing":
            b = CharactersRAGDB(db_path=str(b_path), client_id="1", owner_user_id="1")
            assert b.capture_chat_write_admission().owner_namespace_id != original.owner_namespace_id
            before_b = _frozen_sqlite_file_snapshot(b_path)
        supplied = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=raw_uri))
        pool = None
        if target == "existing_pool":
            pool = supplied.get_pool()
            conn = pool.get_connection()
            assert Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve() == b_path
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            candidate = CharactersRAGDB(
                db_path=str(a_path),
                backend=supplied,
                client_id="1",
                owner_user_id="1",
                expected_owner_namespace_id=original.owner_namespace_id,
            )
        assert _frozen_sqlite_file_snapshot(a_path) == before_a
        assert supplied._pool is pool
        if before_b is None:
            assert not b_path.exists()
        else:
            assert _frozen_sqlite_file_snapshot(b_path) == before_b
    finally:
        if candidate is not None:
            candidate.close_connection()
        if supplied is not None and supplied._pool is not None:
            supplied._pool.close_all()
        if b is not None:
            b.close_all_connections()
        a.close_all_connections()


@pytest.mark.parametrize("spelling", ["invalid_utf8", "nul", "bad_percent", "query", "uppercase", "control"])
def test_frozen_sqlite_noncanonical_uri_refuses_before_pool(tmp_path, spelling):
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    path = tmp_path / "replacement-\ufffd.db"
    a = CharactersRAGDB(db_path=str(path), client_id="1", owner_user_id="1")
    supplied = candidate = None
    try:
        original = a.capture_chat_write_admission()
        before = _frozen_sqlite_file_snapshot(path)
        uri = path.as_uri()
        targets = {
            "invalid_utf8": uri.replace("%EF%BF%BD", "%FF"),
            "nul": uri + "%00",
            "bad_percent": uri + "%G0",
            "query": uri + "?mode=rw",
            "uppercase": "FILE:" + uri[5:],
            "control": "\t" + uri,
        }
        supplied = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=targets[spelling]))
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            candidate = CharactersRAGDB(
                db_path=str(path),
                backend=supplied,
                client_id="1",
                owner_user_id="1",
                expected_owner_namespace_id=original.owner_namespace_id,
            )
        assert _frozen_sqlite_file_snapshot(path) == before
        assert supplied._pool is None
    finally:
        if candidate is not None:
            candidate.close_connection()
        if supplied is not None and supplied._pool is not None:
            supplied._pool.close_all()
        a.close_all_connections()


async def test_closure_phase_work_binding_roll_back_atomically(sqlite_receipt_setup, monkeypatch):
    integrated_setup = sqlite_receipt_setup
    db = sqlite_receipt_setup["db"]
    receipt = await persisted_receipt(integrated_setup, db, "rollback")
    second = await persisted_receipt(integrated_setup, db, "simultaneous")
    original = db.capture_chat_write_admission()
    qualify(db, monkeypatch)
    with pytest.raises(RuntimeError, match="rollback"):
        with db.transaction() as conn:
            db.native_erasure.bind_request(receipt, conn=conn)
            raise RuntimeError("rollback")
    assert db.capture_chat_write_admission() == original
    with db.transaction() as conn:
        assert db.native_erasure.get_request_epoch(receipt.execution_id, conn=conn) is None
        assert (
            conn.execute(
                "SELECT COUNT(*) AS count FROM native_chat_cleanup_work WHERE client_id = ?", (db.client_id,)
            ).fetchone()["count"]
            == 0
        )
    barrier = threading.Barrier(2)

    def join(item):
        barrier.wait(timeout=30)
        try:
            return bind(db, item)
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as executor:
        a, b = [executor.submit(join, item) for item in (receipt, second)]
        first, joined = a.result(timeout=60), b.result(timeout=60)
    assert first == joined
    with db.transaction() as conn:
        assert (
            conn.execute(
                "SELECT COUNT(*) AS count FROM native_chat_cleanup_work WHERE client_id=?", (db.client_id,)
            ).fetchone()["count"]
            == 1
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) AS count FROM native_chat_asset_candidates WHERE client_id=?", (db.client_id,)
            ).fetchone()["count"]
            == 0
        )
        assert db.native_erasure.get_request_epoch(receipt.execution_id, conn=conn) == first


async def test_bound_incomplete_epoch_cannot_use_low_level_reopen(sqlite_receipt_setup, monkeypatch):
    integrated_setup = sqlite_receipt_setup
    db = sqlite_receipt_setup["db"]
    receipt = await persisted_receipt(integrated_setup, db, "no-escape")
    qualify(db, monkeypatch)
    epoch = bind(db, receipt)
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_erasure_incomplete"):
            db.native_owners.reopen_admission(db.client_id, closed_epoch=epoch.closed_epoch, conn=conn)
    with db.transaction() as conn:
        assert db.native_erasure.get_epoch(epoch.closed_epoch, conn=conn) == epoch


async def test_disabled_gate_and_missing_writer_protocol_cannot_close(sqlite_receipt_setup, monkeypatch):
    integrated_setup = sqlite_receipt_setup
    db = sqlite_receipt_setup["db"]
    receipt = await persisted_receipt(integrated_setup, db, "gate")
    original = db.capture_chat_write_admission()
    for flag in (None, "false", "unknown", "true"):
        if flag is None:
            monkeypatch.delenv("CHAT_ERASURE_ENABLED", raising=False)
        else:
            monkeypatch.setenv("CHAT_ERASURE_ENABLED", flag)
        with pytest.raises(ValueError, match="native_erasure_(disabled|writer_protocol_unqualified)"):
            bind(db, receipt)
        assert db.capture_chat_write_admission() == original


async def test_configured_sqlite_recovery_confirms_every_return(sqlite_receipt_setup, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    runtime = ChaChaRuntimeManager()
    monkeypatch.setattr(provider, "get_chacha_runtime", lambda: runtime)
    user_id = sqlite_receipt_setup["user_id"]
    namespace = (
        await provider.capture_owner_chat_write_admission(user_id, sqlite_receipt_setup["db"])
    ).owner_namespace_id
    try:
        first = await provider.get_chacha_db_for_owner(user_id, expected_owner_namespace_id=namespace)
        assert await provider.get_chacha_db_for_owner(user_id, expected_owner_namespace_id=namespace) is first
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            await provider.get_chacha_db_for_owner(user_id, expected_owner_namespace_id="0" * 32)
        missing_owner = user_id + 200
        missing_dir = DatabasePaths.resolve_user_base_directory(missing_owner)
        assert not missing_dir.exists()
        with pytest.raises(RuntimeError):
            await provider.get_chacha_db_for_owner(missing_owner, expected_owner_namespace_id=namespace)
        assert not missing_dir.exists()
    finally:
        runtime.close_all()
        runtime.shutdown_executor()


@pytest.mark.parametrize(
    "backend_version", ["sqlite-86", "sqlite-89", "sqlite-91", "postgres-91", "postgres-92", "postgres-95", "postgres-97"],
)
def test_deployed_predecessor_preserves_existing_authority(backend_version, tmp_path, monkeypatch, request):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    engine, marker = backend_version.split("-")
    kwargs = dict(db_path=tmp_path / "original.db", client_id="alice")
    pg = engine == "postgres"
    if pg:
        kwargs["backend"] = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION" if pg else "_CURRENT_SCHEMA_VERSION", int(marker))
        before = CharactersRAGDB(**kwargs)
        with before.transaction() as conn:
            conn.execute(
                "INSERT INTO native_chat_operations (client_id,operation_kind,operation_id,owner_key,scope_type,"
                "request_digest,projection_version,state,created_at,updated_at) "
                "VALUES ('alice','native_fork_v1','old','native:alice','global','digest','native-fork-v1','preparing','x','x')"
            )
            conn.execute(
                "INSERT INTO native_chat_asset_candidates (client_id,candidate_id,operation_kind,operation_id,owner_key,"
                "attempt_generation,storage_namespace_id,upload_id,expected_hash,expected_size_bytes,mime_type,"
                "representation,state,created_at,updated_at) VALUES ('alice','candidate','native_fork_v1','old','native:alice',"
                "1,'namespace','upload','original',1,'image/png','embedded_image_v1','prepared','x','x')"
            )
            conn.execute(
                "INSERT INTO native_chat_quota_intents VALUES ('alice','candidate','reserve','native:alice',1,'confirmed','x','x','original-account')"
            )
        before.close_connection()
    try:
        db = CharactersRAGDB(**kwargs)
        with db.transaction() as conn:
            row = conn.execute("SELECT * FROM native_chat_operations WHERE operation_id='old'").fetchone()
            assert row["admission_epoch"] is None and row["admission_namespace_id"] is None
            assert (
                conn.execute(
                    "SELECT quota_owner_json FROM native_chat_quota_intents WHERE client_id='alice'"
                ).fetchone()["quota_owner_json"]
                == "original-account"
            )
            assert (
                db.native_forks.resolve_operation(owner(), "native_fork_v1", "old", "digest", conn=conn).state
                == "preparing"
            )
            with pytest.raises(ValueError, match="native_ownership_repair_required"):
                db.native_forks.claim_attempt(
                    owner(), "native_fork_v1", "old", "digest", now=datetime.now(timezone.utc), conn=conn
                )
        db.close_all_connections()
    finally:
        if pg:
            kwargs["backend"].get_pool().close_all()


async def test_configured_postgres_receipt_epochs_and_tenant_isolation(
    isolated_test_environment,
    pg_database_config,
    tmp_path,
    monkeypatch,
):
    """Accept on the active account pool and recover the same configured PostgreSQL store."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
    from tldw_Server_API.app.core.DB_Management.content_backend import clear_cached_backend
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, current_operation_holds_connection

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    for key in ("host", "port", "user", "password", "database"):
        monkeypatch.setenv("TLDW_CONTENT_PG_" + key.upper(), str(getattr(pg_database_config, "pg_" + key)))
    monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    clear_cached_backend()
    runtime = ChaChaRuntimeManager()
    monkeypatch.setattr(provider, "get_chacha_runtime", lambda: runtime)
    pool = await get_db_pool()
    user_id = await ensure_test_user(pool, "epoch-recovery", "original@example.test")
    path = DatabasePaths.resolve_user_base_directory(user_id) / DatabasePaths.CHACHA_DB_NAME
    db = CharactersRAGDB(path, str(user_id), owner_user_id=str(user_id))
    try:
        db.close_connection()
        driver_pool = db.backend.get_pool()._pool
        driver_pool.resize(1, 1)
        try:
            with chacha_operation():
                assert not current_operation_holds_connection(db)
                token = await provider.capture_owner_chat_write_admission(user_id, db)
                assert not current_operation_holds_connection(db)
                # The worker releases its only slot while the empty HTTP-style parent is still open.
                with driver_pool.connection(timeout=2) as available:
                    assert available.execute("SELECT 1 AS value").fetchone()["value"] == 1
        finally:
            driver_pool.resize(1, max(1, db.backend.config.pool_size))
        setup = {"pool": pool, "user_id": user_id}
        receipts = [await persisted_receipt(setup, db, "same-store-" + str(i)) for i in range(4)]
        qualify(db, monkeypatch)
        first = bind(db, receipts[0])
        assert bind(db, receipts[1]) == first
        for item in receipts[2:]:
            with db.transaction() as conn:
                current = db.native_erasure.get_epoch(
                    db.native_owners.lock(db.client_id, conn=conn)["admission_epoch"], conn=conn
                )
            verified = complete(db, current)
            with db.transaction() as conn:
                db.native_erasure.reopen_verified(
                    verified.closed_epoch, completion_id=verified.completion_id, conn=conn
                )
            bind(db, item)
        assert bind(db, receipts[0]).closed_epoch == first.closed_epoch
        recovered = await provider.get_chacha_db_for_owner(
            user_id, expected_owner_namespace_id=token.owner_namespace_id
        )
        assert recovered.backend_type.value == "postgresql"
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            await provider.get_chacha_db_for_owner(user_id, expected_owner_namespace_id="0" * 32)

        class Done(Exception):
            pass

        with pytest.raises(Done), db.backend.transaction() as raw:
            raw.execute("CREATE ROLE native_epoch_probe NOSUPERUSER NOBYPASSRLS")
            raw.execute(
                "INSERT INTO native_chat_erased_keys VALUES (%s,'native_fork_v1','permanent','x')", (db.client_id,)
            )
            tables = ("native_chat_erasure_epochs", "native_chat_erasure_requests",
                      "native_chat_cleanup_work", "native_chat_erased_keys")
            for table in tables:
                raw.execute(f"GRANT SELECT, INSERT, UPDATE ON {table} TO native_epoch_probe")
            raw.execute("SET LOCAL ROLE native_epoch_probe")
            raw.execute("SELECT set_config('app.current_user_id', %s, true)", (db.client_id,))
            for table in tables:
                assert raw.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] > 0
            raw.execute("SELECT set_config('app.current_user_id', %s, true)", (str(user_id + 500),))
            for table in tables:
                assert raw.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0
                assert raw.execute(f"UPDATE {table} SET client_id=client_id").rowcount == 0
            foreign_writes = (
                ("INSERT INTO native_chat_erasure_epochs VALUES (%s,%s,999,'purge',0,NULL,0,'x','x')",
                 (db.client_id, token.owner_namespace_id)),
                ("INSERT INTO native_chat_erasure_requests VALUES (%s,%s,%s,999,999,'pending','x','x')",
                 (db.client_id, token.owner_namespace_id, "e" * 32)),
                ("INSERT INTO native_chat_cleanup_work VALUES ('other',%s,%s,'epoch_phase','purge',1,NULL,NULL,"
                 "999,'pending',0,NULL,NULL,NULL,'x','x')", (db.client_id, token.owner_namespace_id)),
                ("INSERT INTO native_chat_erased_keys VALUES (%s,'native_fork_v1','foreign','x')", (db.client_id,)),
            )
            from psycopg.errors import InsufficientPrivilege
            for statement, params in foreign_writes:
                raw.execute("SAVEPOINT tenant_probe")
                with pytest.raises(InsufficientPrivilege, match="row-level security"):
                    raw.execute(statement, params)
                raw.execute("ROLLBACK TO tenant_probe")
            raise Done
    finally:
        db.close_all_connections()
        runtime.close_all()
        runtime.shutdown_executor()
        clear_cached_backend()


async def test_recovery_waiter_rechecks_its_original_namespace(sqlite_receipt_setup, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager

    runtime = ChaChaRuntimeManager()
    monkeypatch.setattr(provider, "get_chacha_runtime", lambda: runtime)
    db = sqlite_receipt_setup["db"]
    token = db.capture_chat_write_admission()
    user = sqlite_receipt_setup["user_id"]
    entered, finish = threading.Event(), threading.Event()
    original = provider.create_and_prepare_chacha_db

    def delayed(*args, **kwargs):
        entered.set()
        assert finish.wait(15)
        return original(*args, **kwargs)

    monkeypatch.setattr(provider, "create_and_prepare_chacha_db", delayed)
    try:
        opener = asyncio.create_task(
            provider.get_chacha_db_for_owner(user, expected_owner_namespace_id=token.owner_namespace_id)
        )
        assert await asyncio.to_thread(entered.wait, 15)
        waiter = asyncio.create_task(provider.get_chacha_db_for_owner(user, expected_owner_namespace_id="0" * 32))
        await asyncio.sleep(0)
        finish.set()
        assert (await opener).client_id == str(user)
        with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
            await waiter
    finally:
        finish.set()
        runtime.close_all()
        runtime.shutdown_executor()


def test_sqlite_handle_replacement_refused_before_pool_tuning(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends import sqlite_backend

    path, replacement = tmp_path / "a.db", tmp_path / "b.db"
    a, b = CharactersRAGDB(path, "1"), CharactersRAGDB(replacement, "1")
    original = a.capture_chat_write_admission()
    b.capture_chat_write_admission()
    a.close_all_connections()
    b.close_all_connections()
    make_connection = sqlite_backend.SQLiteConnectionPool._create_connection
    before = _frozen_sqlite_file_snapshot(replacement)

    def swap(pool):
        replacement.replace(path)
        return make_connection(pool)

    monkeypatch.setattr(sqlite_backend.SQLiteConnectionPool, "_create_connection", swap)
    monkeypatch.setattr(sqlite_backend, "configure_sqlite_connection", lambda *a, **k: pytest.fail("tuned replacement"))
    with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
        CharactersRAGDB(path, "1", expected_owner_namespace_id=original.owner_namespace_id)
    assert _frozen_sqlite_file_snapshot(path) == before


def test_sqlite_missing_pool_or_burned_key_cannot_replace_original_operation(native_fork_db):
    if native_fork_db.backend_type.value != "sqlite":
        pytest.skip("SQLite REPLACE-specific")
    db = native_fork_db
    token = db.capture_chat_write_admission()
    key = ("alice", "native_fork_v1", "permanent")
    with db.transaction() as conn:
        db.native_forks.reserve_operation(owner(), key[1], key[2], "original", {}, admission=token, conn=conn)
        with pytest.raises(Exception, match="native_erasure_identity_immutable"):
            conn.execute(
                "DELETE FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?", key
            )
        with pytest.raises(Exception, match="native_erasure_identity_immutable"):
            conn.execute("INSERT OR REPLACE INTO native_chat_operations SELECT * FROM native_chat_operations")
        conn.execute("INSERT INTO native_chat_erased_keys VALUES (?,?,?,'stamp')", key)
        conn.execute(
            "DELETE FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?", key
        )
        for statement in (
            "UPDATE native_chat_erased_keys SET operation_id='replacement'",
            "DELETE FROM native_chat_erased_keys",
            "INSERT OR REPLACE INTO native_chat_erased_keys SELECT * FROM native_chat_erased_keys",
        ):
            with pytest.raises(Exception, match="native_erasure_identity_immutable"):
                conn.execute(statement)
        assert (
            db.native_forks.resolve_operation(owner(), key[1], key[2], "no-original-payload", conn=conn).state == "gone"
        )


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_failed_owner_migration_rolls_back_marker_and_all_new_authority(engine, request, tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha import native_erasure_schema
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    pg = engine == "postgres"
    # Start immediately before the owner migration; earlier deployed steps have their own commit boundaries.
    marker = 97 if pg else 91
    path = tmp_path / "rollback.sqlite"
    kwargs = dict(db_path=path, client_id="alice")
    failure = CharactersRAGDBError
    if pg:
        from psycopg.errors import SyntaxError as PostgresSyntaxError

        failure = PostgresSyntaxError
        kwargs["backend"] = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION" if pg else "_CURRENT_SCHEMA_VERSION", marker)
        before = CharactersRAGDB(**kwargs)
        before.close_connection()
    original = native_erasure_schema.native_erasure_schema_statements
    with monkeypatch.context() as patch:
        patch.setattr(
            native_erasure_schema,
            "native_erasure_schema_statements",
            lambda **opts: (*original(**opts), "CREATE TABLE interrupted ("),
        )
        with pytest.raises(failure):
            CharactersRAGDB(**kwargs)
    if pg:
        with kwargs["backend"].transaction() as raw:
            assert raw.execute("SELECT version FROM db_schema_version").fetchone()["version"] == marker
            assert raw.execute("SELECT to_regclass('native_chat_owner_lifecycle') AS t").fetchone()["t"] is None
        kwargs["backend"].get_pool().close_all()
    else:
        with closing(sqlite3.connect(path)) as raw:
            assert raw.execute("SELECT version FROM db_schema_version").fetchone()[0] == marker
            assert (
                raw.execute("SELECT 1 FROM sqlite_master WHERE name='native_chat_owner_lifecycle'").fetchone() is None
            )
            assert "admission_epoch" not in {row[1] for row in raw.execute("PRAGMA table_info(native_chat_operations)")}


def test_borrowed_transaction_cannot_recapture_or_be_committed(native_fork_db):
    db = native_fork_db
    original = db.capture_chat_write_admission()

    class Rollback(Exception):
        pass

    with pytest.raises(Rollback), db.transaction() as conn:
        db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
        with pytest.raises(ConflictError, match="native_owner_admission_required"):
            db.capture_chat_write_admission()
        raise Rollback
    assert db.capture_chat_write_admission() == original


def test_burn_transfers_operation_payload_but_preserves_permanent_key(native_fork_db):
    db = native_fork_db
    token = db.capture_chat_write_admission()
    key = (db.client_id, "native_fork_v1", "burn")
    with db.transaction() as conn:
        db.native_forks.reserve_operation(owner(), key[1], key[2], "original", {"text": "remove"}, admission=token, conn=conn)
        conn.execute("INSERT INTO native_chat_erased_keys VALUES (?,?,?,'burned')", key)
        changed = conn.execute("DELETE FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?", key)
        assert changed.rowcount == 1
        assert conn.execute("SELECT 1 FROM native_chat_operations WHERE client_id=? AND operation_kind=? AND operation_id=?", key).fetchone() is None
        assert db.native_forks.resolve_operation(owner(), key[1], key[2], "forgotten", conn=conn).state == "gone"


def test_postgres_same_named_sibling_cannot_supply_guard(native_fork_db):
    db = native_fork_db
    if db.backend_type.value != "postgresql":
        pytest.skip("PostgreSQL relation-local trigger identity")
    from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_schema import require_erasure_postgres_catalog

    class Rollback(Exception):
        pass

    with pytest.raises(Rollback), db.backend.transaction() as raw:
        name = "native_chat_erasure_requests_update_authority_guard"
        raw.execute("CREATE TABLE public.erasure_guard_sibling (LIKE native_chat_erasure_requests)")
        raw.execute(f"CREATE TRIGGER {name} BEFORE UPDATE ON public.erasure_guard_sibling "
                    f"FOR EACH ROW EXECUTE FUNCTION {name}()")
        require_erasure_postgres_catalog(raw, schema="public")
        raw.execute(f"DROP TRIGGER {name} ON native_chat_erasure_requests")
        with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
            require_erasure_postgres_catalog(raw, schema="public")
        raise Rollback


def test_pg18_unvalidated_not_null_refuses_erasure_authority(native_fork_db):
    db = native_fork_db
    if db.backend_type.value != "postgresql":
        pytest.skip("PostgreSQL retained NOT NULL attributes")
    token = db.capture_chat_write_admission()

    class Rollback(Exception):
        pass

    with pytest.raises(Rollback), db.transaction() as conn:
        if int(conn.execute("SHOW server_version_num").fetchone()["server_version_num"]) < 180000:
            pytest.skip("PostgreSQL 18 retains NOT NULL constraints")
        conn.execute("ALTER TABLE native_chat_erasure_epochs ALTER COLUMN phase DROP NOT NULL")
        conn.execute("ALTER TABLE native_chat_erasure_epochs ADD CONSTRAINT epoch_required NOT NULL phase NOT VALID")
        with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
            db.native_owners.require_open(token, conn=conn)
        raise Rollback


@pytest.mark.parametrize("cached", [False, True])
def test_frozen_sqlite_direct_and_cached_handles_reject_paths_after_replacement(tmp_path, cached):
    path, other = tmp_path / "owner.db", tmp_path / "other.db"
    original, replacement = CharactersRAGDB(path, "1"), CharactersRAGDB(other, "1")
    token = original.capture_chat_write_admission()
    replacement.capture_chat_write_admission()
    replacement.close_all_connections()
    original.close_all_connections()
    frozen = CharactersRAGDB(path, "1", expected_owner_namespace_id=token.owner_namespace_id)
    try:
        if cached:
            handle = frozen.get_connection()
            assert handle.execute("SELECT 1").fetchone()[0] == 1
        before = _frozen_sqlite_file_snapshot(other)
        other.replace(path)
        with pytest.raises((ConflictError, ValueError), match="native_owner_namespace_stale"):
            if cached:
                frozen.get_connection()
            else:
                frozen.backend.connect()
        assert _frozen_sqlite_file_snapshot(path) == before
        path.unlink()
        with pytest.raises((ConflictError, OSError), match="native_owner_namespace_missing|No such file"):
            frozen.backend.connect()
        assert not path.exists()
    finally:
        frozen.close_connection()


@pytest.mark.parametrize("same_namespace", [True, False])
def test_recovery_refuses_warm_checkout_of_replaced_file(tmp_path, same_namespace):
    import sqlite3
    from contextlib import closing

    path, other = tmp_path / "owner.db", tmp_path / "restored.db"
    warm = CharactersRAGDB(path, "1")
    token = warm.capture_chat_write_admission()
    try:
        if same_namespace:
            with closing(sqlite3.connect(other)) as copied:
                warm.get_connection().backup(copied)
        else:
            replacement = CharactersRAGDB(other, "1")
            token = replacement.capture_chat_write_admission()
            replacement.close_all_connections()
        with closing(sqlite3.connect(other)) as copied:
            copied.execute("PRAGMA journal_mode=DELETE")
            copied.execute("INSERT INTO native_chat_erased_keys VALUES ('1','native_fork_v1','restored','x')")
            copied.commit()
        raw = warm.get_connection()
        raw.execute("PRAGMA journal_mode=DELETE")
        raw.execute("BEGIN")
        try:
            assert raw.execute("SELECT 1 FROM native_chat_erased_keys WHERE operation_id='restored'").fetchone() is None
            other.replace(path)
            with pytest.raises(ConflictError, match="native_owner_namespace_stale"):
                warm.require_owner_namespace(token.owner_namespace_id)
            assert raw.in_transaction
        finally:
            raw.rollback()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as restored:
            assert restored.execute("SELECT operation_id FROM native_chat_erased_keys").fetchall() == [("restored",)]
    finally:
        warm.close_all_connections()


def test_configured_postgres_requires_pool_before_existing_owner_recovery(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend
    from tldw_Server_API.app.core.DB_Management.content_backend import clear_cached_backend
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(postgresql_backend, "psycopg_pool", None)
    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", staticmethod(lambda: tmp_path))
    clear_cached_backend()
    try:
        with pytest.raises(Exception, match="psycopg-pool is not installed"):
            provider.create_and_prepare_chacha_db(2, "2", expected_owner_namespace_id="1" * 32)
        assert not (tmp_path / "2").exists()
    finally:
        clear_cached_backend()


async def test_cached_recovery_verifies_within_held_transaction(sqlite_receipt_setup):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager

    runtime = ChaChaRuntimeManager()
    db = sqlite_receipt_setup["db"]
    user_id = sqlite_receipt_setup["user_id"]
    token = db.capture_chat_write_admission()
    try:
        await runtime.get_db("owner", lambda: db, user_id=user_id)
        with chacha_operation(), pytest.raises(RuntimeError, match="caller rollback"), db.transaction() as conn:
            conn.execute("INSERT INTO native_chat_erased_keys VALUES (?, 'native_fork_v1', 'probe', 'x')",
                         (db.client_id,))
            recovered = await runtime.get_db(
                "owner", lambda: db, user_id=user_id,
                verify=lambda held: held.require_owner_namespace(token.owner_namespace_id),
            )
            assert recovered is db
            assert conn.execute("SELECT 1 FROM native_chat_erased_keys WHERE operation_id='probe'").fetchone()
            raise RuntimeError("caller rollback")
        with db.transaction() as conn:
            assert conn.execute("SELECT 1 FROM native_chat_erased_keys WHERE operation_id='probe'").fetchone() is None
    finally:
        runtime.close_all()
        runtime.shutdown_executor()


def test_injected_sqlite_live_handle_survives_first_namespace_pin(tmp_path):
    from contextlib import closing
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    path = tmp_path / "injected.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    db = CharactersRAGDB(path, "1", backend=backend)
    token = db.capture_chat_write_admission()
    original = db.get_connection()
    try:
        original.execute("BEGIN")
        db.native_owners.close_admission(db.client_id, expected_epoch=token.epoch, conn=original)
        db.require_owner_namespace(token.owner_namespace_id)
        assert db.get_connection() is original and original.in_transaction
        original.rollback()
        assert db.capture_chat_write_admission() == token
        with closing(db.backend.connect()) as direct:
            assert direct.execute("SELECT owner_namespace_id FROM native_chat_owner_lifecycle").fetchone()[0] == token.owner_namespace_id
        db.close_connection()
        assert backend.get_pool().get_connection().execute("SELECT 1").fetchone()[0] == 1
        path.rename(tmp_path / "displaced.db")
        with pytest.raises(ConflictError, match="native_owner_namespace_missing"):
            db.backend.connect()
        assert not path.exists()
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


async def test_one_slot_postgres_cached_recovery_joins_borrowed_transaction(pg_database_config, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        ExternalConnection, chacha_operation, current_operation_holds_connection,
    )
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager

    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=2.0))
    db = CharactersRAGDB(tmp_path / "owner.db", "alice", backend=backend)
    token = db.capture_chat_write_admission()
    runtime = ChaChaRuntimeManager()
    try:
        await runtime.get_db("owner", lambda: db, user_id=1)
        original = db.get_connection()._connection
        assert original.info.transaction_status.name == "IDLE"
        assert await runtime.get_db(
            "owner", lambda: db, user_id=1,
            verify=lambda held: held.require_owner_namespace(token.owner_namespace_id),
        ) is db
        assert db.get_connection()._connection is original
        assert original.info.transaction_status.name == "IDLE"
        db.close_connection()
        with chacha_operation():
            assert not current_operation_holds_connection(db)
            assert await runtime.get_db(
                "owner", lambda: db, user_id=1,
                verify=lambda held: held.require_owner_namespace(token.owner_namespace_id),
            ) is db
            assert not current_operation_holds_connection(db)
            with backend.get_pool()._pool.connection(timeout=2) as available:
                assert available.execute("SELECT 1 AS value").fetchone()["value"] == 1

        class Rollback(Exception):
            pass
        with pytest.raises(Rollback), backend.transaction() as raw:
            raw.execute("SELECT set_config('app.current_user_id', 'alice', true)")
            with chacha_operation(independent=True, bindings=(ExternalConnection(db, raw, backend),)):
                with db.transaction() as conn:
                    db.native_owners.close_admission(db.client_id, expected_epoch=token.epoch, conn=conn)
                assert await runtime.get_db(
                    "owner", lambda: db, user_id=1,
                    verify=lambda held: held.require_owner_namespace(token.owner_namespace_id),
                ) is db
                assert raw.execute("SELECT state FROM native_chat_owner_lifecycle WHERE client_id='alice'").fetchone()["state"] == "erasing"
            raise Rollback
        assert db.capture_chat_write_admission() == token
    finally:
        db.close_connection()
        runtime.close_all()
        runtime.shutdown_executor()
        backend.get_pool().close_all()


async def test_configured_capture_refuses_callers_open_sqlite_transaction(sqlite_receipt_setup):
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider

    db = sqlite_receipt_setup["db"]
    user_id = sqlite_receipt_setup["user_id"]
    token = db.capture_chat_write_admission()
    class Rollback(Exception):
        pass

    with pytest.raises(Rollback), db.transaction() as conn:
        db.native_owners.close_admission(db.client_id, expected_epoch=token.epoch, conn=conn)
        with pytest.raises(ConflictError, match="native_owner_admission_required"):
            await provider.capture_owner_chat_write_admission(user_id, db)
        assert conn.in_transaction
        raise Rollback
    assert db.capture_chat_write_admission() == token


async def test_ordinary_exact_current_cold_read_preserves_unqualified_native_catalog(
    native_fork_db, sqlite_receipt_setup, monkeypatch,
):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    pool = sqlite_receipt_setup["pool"]
    user_id = await ensure_test_user(pool, "cold-native-owner", "cold-native-owner@example.test")
    pg = native_fork_db.backend_type.value == "postgresql"
    kwargs = {"db_path": native_fork_db.db_path, "client_id": str(user_id)}
    if pg:
        kwargs["backend"] = native_fork_db.backend
    source = CharactersRAGDB(**kwargs)
    token = source.capture_chat_write_admission()
    receipt = await persisted_receipt({"user_id": user_id, "pool": pool}, source, "cold-native-guard")
    qualify(source, monkeypatch)
    note_id = source.add_note("Ordinary note", "Readable while native authority is unavailable")
    guard = "native_chat_erasure_epochs_update_authority_guard"
    with source.transaction() as conn:
        conn.execute(f"DROP TRIGGER {guard} ON native_chat_erasure_epochs" if pg else f"DROP TRIGGER {guard}")
        original = dict(conn.execute("SELECT * FROM native_chat_owner_lifecycle").fetchone())
    source.close_connection()
    monkeypatch.setattr(
        CharactersRAGDB, "repair_conversation_assistant_identity",
        lambda *args: pytest.fail("unqualified native catalog must skip identity repair"),
    )
    db = CharactersRAGDB(**kwargs)
    try:
        assert db.get_note_by_id(note_id)["title"] == "Ordinary note"
        with pytest.raises(ConflictError, match="native_erasure_catalog_unqualified"):
            db.capture_chat_write_admission()
        with db.transaction() as conn:
            with pytest.raises(ConflictError, match="native_erasure_catalog_unqualified"):
                db.require_chat_write_admission(token, conn=conn)
            with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
                db.native_erasure.bind_request(receipt, conn=conn)
            for table in ("native_chat_erasure_requests", "native_chat_erasure_epochs", "native_chat_cleanup_work"):
                assert conn.execute(f"SELECT 1 FROM {table} WHERE client_id=?", (db.client_id,)).fetchone() is None
            assert dict(conn.execute("SELECT * FROM native_chat_owner_lifecycle").fetchone()) == original
            query = (
                "SELECT 1 FROM pg_trigger WHERE tgrelid='native_chat_erasure_epochs'::regclass AND tgname=?"
                if pg else "SELECT 1 FROM main.sqlite_master WHERE type='trigger' AND name=?"
            )
            assert conn.execute(query, (guard,)).fetchone() is None
        db.close_connection()
        with pytest.raises((ValueError, CharactersRAGDBError), match="(chat_catalog_convergence|native_erasure_catalog)_unqualified"):
            CharactersRAGDB(**kwargs, expected_owner_namespace_id=token.owner_namespace_id)
        with db.transaction() as conn:
            conn.execute("ALTER TABLE notes RENAME TO displaced_ordinary_notes")
            conn.execute("CREATE VIEW notes AS SELECT * FROM displaced_ordinary_notes")
        db.close_connection()
        with pytest.raises(CharactersRAGDBError, match="required tables are missing|missing required ordinary core"):
            CharactersRAGDB(**kwargs)
    finally:
        db.close_connection()
