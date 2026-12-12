"""An enrolled registry authority retains only its original owner and physical identity."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.tests.Chat.test_native_asset_quota_erasure import _postgres_quota_pool
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.integration
HOST = "disposable-storage-host"
PERMANENT_IDENTITIES = (
    (".native", 17, 1001),
    (".native/authority.json", 17, 1002),
    (".native/root.lock", 17, 1003),
    ("_uploads", 17, 1004),
)


def _inventory(db, *, host, root, subject, backend="sqlite", catalog_identity=None):
    """Use the actual disposable Chat catalog and its physical-transfer count."""
    with db.transaction() as conn:
        count = conn.execute("SELECT COUNT(*) AS files FROM native_chat_transfers").fetchone()["files"]
    return execution_json({
        "inventory_version": "native-catalog-inventory-v1",
        "user_id": subject.user_id,
        "user_pool_id": subject.user_pool_id,
        "host_id": host,
        "canonical_root": root,
        "catalogs": [{
            "descriptor": {
                "catalog_identity": catalog_identity or str(Path(db.db_path).resolve()),
                "backend": backend,
                "owner_user_id": subject.user_id,
                "owner_user_pool_id": subject.user_pool_id,
            },
            "native_table_counts": {"native_chat_transfers": count},
            "target_count": count,
            "unknown_count": 0,
            "non_file_count": 0,
            "proven_other": [],
        }],
    })


async def _scope(setup):
    db, pool = setup["db"], setup["pool"]
    namespace = db.capture_chat_write_admission().owner_namespace_id
    calls = AuthnzNativeStorageRepo(pool)
    subject = await calls.resolve_original_chat_subject(client_id=db.client_id, owner_namespace_id=namespace)
    root = str(db.db_path.parent / "chat_assets")
    location = {"host_id": HOST, "canonical_root": root, "subject": subject}
    return calls, location, _inventory(db, host=HOST, root=root, subject=subject)


async def _finish(repo, subject, ids, **facts):
    values = {"filesystem_type": "apfs", "root_device": 17, "root_inode": 1000,
              "permanent_identities": PERMANENT_IDENTITIES}
    return await repo.finish_authority_provisioning(
        subject=subject, authority_id=ids[0], root_generation=ids[1], **(values | facts),
    )


@pytest.mark.asyncio
async def test_sqlite_pending_is_retained_and_ready_replays_the_original_snapshot(sqlite_receipt_setup):
    repo, location, inventory = await _scope(sqlite_receipt_setup)
    assert await repo.find_ready_authority(**location) is None
    ids = await repo.begin_authority_provisioning(**location, inventory_json=inventory)

    # A fresh repository instance observes the committed intent before file work.
    restarted = AuthnzNativeStorageRepo(repo.db_pool)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_not_ready"):
        await restarted.find_ready_authority(**location)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_blocked"):
        await restarted.begin_authority_provisioning(**location, inventory_json=inventory)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_conflict"):
        await _finish(restarted, location["subject"], (ids[0], "b" * 32))

    authority = await _finish(restarted, location["subject"], ids)
    assert authority == await restarted.read_ready_authority(**location)
    assert authority == await _finish(restarted, location["subject"], ids)
    assert ids == await restarted.begin_authority_provisioning(**location, inventory_json=inventory)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_blocked"):
        await restarted.begin_authority_provisioning(**location, inventory_json=inventory, require_new=True)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_conflict"):
        await _finish(restarted, location["subject"], ids, root_inode=1009)
    assert authority == await restarted.read_ready_authority(**location)
    assert not authority.root.exists()

    from tldw_Server_API.app.core.Storage.native_storage_authority import (
        native_authority_snapshot_digest,
        native_authority_snapshot_json,
    )

    assert authority.inventory_digest == hashlib.sha256(inventory.encode("utf-8")).hexdigest()
    assert native_authority_snapshot_digest(authority) == hashlib.sha256(
        native_authority_snapshot_json(authority).encode("utf-8")
    ).hexdigest()


@pytest.mark.asyncio
async def test_sqlite_original_scope_cannot_retarget_and_retirement_preserves_ready_read(sqlite_receipt_setup):
    repo, location, inventory = await _scope(sqlite_receipt_setup)
    subject = location["subject"]
    ids = await repo.begin_authority_provisioning(**location, inventory_json=inventory)
    authority = await _finish(repo, subject, ids)

    for changed in (
        {"host_id": "different-host"},
        {"canonical_root": location["canonical_root"] + "-replacement"},
        {"subject": replace(subject, user_pool_id="different-pool")},
        {"subject": replace(subject, owner_namespace_id="b" * 32)},
    ):
        with pytest.raises(NativeStorageUnavailable):
            await repo.find_ready_authority(**(location | changed))

    async with repo.db_pool.transaction() as conn:
        await conn.execute(
            "UPDATE native_storage_pools SET user_id=NULL,retired_at=? WHERE pool_id=?",
            ("retired-original-account", subject.user_pool_id),
        )
    assert authority == await repo.read_ready_authority(**location)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_subject_not_live"):
        await repo.begin_authority_provisioning(**location, inventory_json=inventory)

    replacement_pool = "a" * 32
    async with repo.db_pool.transaction() as conn:
        await conn.execute(
            "INSERT INTO native_storage_pools (pool_id,kind,original_entity_id,user_id) VALUES (?,'user',?,?)",
            (replacement_pool, subject.user_id, subject.user_id),
        )
    replacement = FrozenChatSubject(subject.user_id, replacement_pool, subject.client_id, "b" * 32)
    await repo.bind_chat_store_namespace(user_pool_id=replacement_pool, owner_namespace_id=replacement.owner_namespace_id)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_conflict"):
        await repo.find_ready_authority(**(location | {"subject": replacement}))
    assert authority == await repo.read_ready_authority(**location)

    await repo.block_authority(subject=subject, authority_id=ids[0], code="native_authority_unavailable")
    with pytest.raises(NativeStorageUnavailable, match="native_authority_not_ready"):
        await repo.read_ready_authority(**location)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_conflict"):
        await _finish(repo, subject, ids)


@pytest.mark.asyncio
async def test_sqlite_registry_refuses_empty_inventory_and_noncanonical_location(sqlite_receipt_setup):
    repo, location, inventory = await _scope(sqlite_receipt_setup)
    empty = execution_json(json.loads(inventory) | {"catalogs": []})
    with pytest.raises(NativeStorageUnavailable, match="invalid_native_inventory"):
        await repo.begin_authority_provisioning(**location, inventory_json=empty)
    with pytest.raises(NativeStorageUnavailable, match="invalid_native_authority_location"):
        await repo.begin_authority_provisioning(
            **(location | {"canonical_root": location["canonical_root"] + "/../different"}),
            inventory_json=inventory,
        )
    assert await repo.find_ready_authority(**location) is None


@pytest.mark.asyncio
async def test_sqlite_registry_retains_pending_after_failed_seal(sqlite_receipt_setup, monkeypatch):
    repo, location, inventory = await _scope(sqlite_receipt_setup)
    ids = await repo.begin_authority_provisioning(**location, inventory_json=inventory)
    execute = repo._execute
    entered_seal = []

    async def interrupted(conn, query, *args, **kwargs):
        await execute(conn, query, *args, **kwargs)
        if query.startswith("UPDATE native_storage_authorities SET state='ready'"):
            row = await repo._row(
                conn, "SELECT authority_id,state FROM native_storage_authorities WHERE authority_id=?", ids[0],
            )
            assert row["authority_id"] == ids[0] and row["state"] == "ready"
            entered_seal.append(ids[0])
            raise RuntimeError("interrupted registry seal")

    monkeypatch.setattr(repo, "_execute", interrupted)
    with pytest.raises(NativeStorageUnavailable, match="native_storage_transaction_unavailable"):
        await _finish(repo, location["subject"], ids)
    assert entered_seal == [ids[0]]

    restarted = AuthnzNativeStorageRepo(repo.db_pool)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_not_ready"):
        await restarted.find_ready_authority(**location)
    assert (await _finish(restarted, location["subject"], ids)).authority_id == ids[0]


@pytest.mark.asyncio
async def test_sqlite_direct_registry_mutations_refuse_and_damaged_catalog_cannot_grant(sqlite_receipt_setup):
    repo, location, inventory = await _scope(sqlite_receipt_setup)
    ids = await repo.begin_authority_provisioning(**location, inventory_json=inventory)
    authority = await _finish(repo, location["subject"], ids)
    with closing(sqlite3.connect(repo.db_pool.db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        for query, params in (
            ("UPDATE native_storage_authorities SET root_inode=? WHERE authority_id=?", (1020, ids[0])),
            ("UPDATE native_storage_authorities SET inventory_digest=? WHERE authority_id=?", ("c" * 64, ids[0])),
            ("DELETE FROM native_storage_authorities WHERE authority_id=?", (ids[0],)),
            (
                "INSERT OR REPLACE INTO native_storage_authorities "
                "(authority_id,root_generation,host_id,canonical_root,user_pool_id,state,inventory_json,inventory_digest) "
                "VALUES (?, ?, ?, ?, ?, 'provisioning', ?, ?)",
                ("a" * 32, "b" * 32, HOST, location["canonical_root"], location["subject"].user_pool_id,
                 inventory, authority.inventory_digest),
            ),
        ):
            with pytest.raises(sqlite3.IntegrityError, match="native_storage_authority_immutable"):
                conn.execute(query, params)
        conn.execute("DROP TRIGGER native_storage_authority_update_guard")

    ordinary = DatabasePool(repo.db_pool.settings)
    try:
        await ordinary.initialize()
        with pytest.raises(NativeStorageUnavailable, match="native_storage_authority_catalog_unqualified"):
            await AuthnzNativeStorageRepo(ordinary).read_ready_authority(**location)
        assert await ordinary.fetchval("SELECT COUNT(*) FROM users") > 0
    finally:
        await ordinary.close()


@pytest.mark.asyncio
async def test_postgres_original_root_registry_retains_routing(pg_database_config, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "chat-users"))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    pool = _postgres_quota_pool(pg_database_config)
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = None
    try:
        await pool.initialize()
        assert await pool.fetchval(
            "SELECT to_regclass('public.native_chat_quota_reservations') IS NOT NULL "
            "AND to_regclass('public.native_chat_quota_erased_reservations') IS NOT NULL"
        )
        user_id = await ensure_test_user(pool, "root-registry", "root-registry@example.test")
        db = CharactersRAGDB(tmp_path / "chat-catalog", client_id=str(user_id), owner_user_id=str(user_id), backend=backend)
        namespace = db.capture_chat_write_admission().owner_namespace_id
        native = AuthnzNativeStorageRepo(pool)
        pool_id = await native.subject_pool_identity(user_id)
        await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=namespace)
        subject = await native.resolve_original_chat_subject(client_id=str(user_id), owner_namespace_id=namespace)
        root = str(managed_native_root(user_id))
        location = {"host_id": HOST, "canonical_root": root, "subject": subject}
        inventory = _inventory(
            db, host=HOST, root=root, subject=subject, backend="postgres",
            catalog_identity=f"postgresql:///{pg_database_config.pg_database}",
        )
        assert await native.find_ready_authority(**location) is None
        ids = await native.begin_authority_provisioning(**location, inventory_json=inventory)
        with pytest.raises(NativeStorageUnavailable, match="native_authority_not_ready"):
            await native.read_ready_authority(**location)
        authority = await _finish(native, subject, ids)
        assert authority == await AuthnzNativeStorageRepo(pool).read_ready_authority(**location)
        assert authority == await _finish(native, subject, ids)
        with pytest.raises(NativeStorageUnavailable, match="native_authority_provisioning_conflict"):
            await native.find_ready_authority(**(location | {"host_id": "other-storage-host"}))
        with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
            with db.transaction() as conn:
                conn.execute("CREATE TABLE native_chat_unknown_fixture (id INTEGER)")
                db.native_owners._qualify(conn)
    finally:
        if db is not None:
            db.close_connection()
        backend.get_pool().close_all()
        await pool.close()


def test_sqlite_registry_migration_preserves_113_through_115(tmp_path):
    path = tmp_path / "authnz.db"
    apply_authnz_migrations(path, target_version=115)
    with closing(sqlite3.connect(path)) as conn, conn:
        previous = conn.execute(
            "SELECT * FROM schema_migrations WHERE version BETWEEN 113 AND 115 ORDER BY version"
        ).fetchall()
        conn.execute(
            "INSERT INTO native_chat_quota_reservations "
            "(user_id,user_uuid,owner_key,candidate_key,scope_type,size_bytes,state) VALUES (?,?,?,?,?,?,?)",
            (23, "older-account", "native:older", "older-candidate", "global", 57, "active"),
        )
    apply_authnz_migrations(path, target_version=116)
    apply_authnz_migrations(path, target_version=116)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone() == (116,)
        assert conn.execute(
            "SELECT * FROM schema_migrations WHERE version BETWEEN 113 AND 115 ORDER BY version"
        ).fetchall() == previous
        assert conn.execute(
            "SELECT user_uuid,owner_key,size_bytes,state,original_quota_json FROM native_chat_quota_reservations"
        ).fetchone() == ("older-account", "native:older", 57, "active", None)
        assert conn.execute("SELECT COUNT(*) FROM native_storage_authorities").fetchone() == (0,)
