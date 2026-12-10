"""Exercise actual original-root metadata on the qualified filesystem."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.tests.Chat.test_native_storage_authority_registry import _scope
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "darwin", reason="native root physical qualification covers local Darwin APFS"),
]


def _fresh_root(root: Path):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import _create_native_storage_root

    return _create_native_storage_root(
        root=root, subject=FrozenChatSubject(1, "original-pool", "1", "1" * 32),
        host_id="test-storage-host", authority_id="2" * 32, root_generation="3" * 32, inventory_digest="4" * 64,
    )


def test_provisioned_root_contains_original_marker_and_existing_candidate_guard(tmp_path):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import verify_native_storage_root

    root = tmp_path / "chat_assets"
    original = _fresh_root(root)
    verify_native_storage_root(original)
    marker = root / ".native" / "authority.json"
    contents = json.loads(marker.read_bytes())
    assert contents["authority_id"] == original.authority_id and contents["root_generation"] == original.root_generation
    assert contents["user_pool_id"] == original.user_pool_id and contents["inventory_digest"] == original.inventory_digest
    pins = {name: (device, inode) for name, device, inode in original.permanent_identities}
    assert pins[".native/authority.json"] == (marker.stat().st_dev, marker.stat().st_ino)
    assert "_locks/native-candidates" in pins
    assert not list((root / "_locks" / "native-candidates").iterdir())


@pytest.mark.parametrize("changed", ["missing_marker", "moved_root", "replaced_guard_directory"])
def test_verify_original_root_never_recreates_missing_or_replaced_entries(tmp_path, changed):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import verify_native_storage_root

    root = tmp_path / "chat_assets"
    original = _fresh_root(root)
    if changed == "missing_marker":
        entry = root / ".native" / "authority.json"
        entry.rename(tmp_path / "retained-marker")
    elif changed == "moved_root":
        entry = root
        root.rename(tmp_path / "retained-chat-assets")
    else:
        entry = root / "_locks" / "native-candidates"
        entry.rename(tmp_path / "retained-guard-directory")
        entry.mkdir()
    start = entry.stat().st_ino if entry.exists() else None
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        verify_native_storage_root(original)
    assert (entry.stat().st_ino if entry.exists() else None) == start


def test_existing_nonempty_unenrolled_root_is_preserved(tmp_path):
    root = tmp_path / "chat_assets"
    root.mkdir()
    retained = root / "retained.txt"
    retained.write_bytes(b"existing local data")
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        _fresh_root(root)
    assert list(root.iterdir()) == [retained]
    assert retained.read_bytes() == b"existing local data"


def test_provisioning_requires_marker_flush_before_acknowledgment(tmp_path, monkeypatch):
    root = tmp_path / "chat_assets"
    real_fsync = os.fsync
    marker = root / ".native" / "authority.json"
    observed = []

    def interrupt_marker(fd: int):
        if marker.exists() and os.fstat(fd).st_ino == marker.stat().st_ino:
            observed.append(json.loads(marker.read_bytes())["root_generation"])
            raise OSError("disposable marker flush interrupted")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", interrupt_marker)
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        _fresh_root(root)
    assert observed == ["3" * 32]


async def test_ready_replay_verifies_the_marker_and_retains_a_blocker_on_loss(sqlite_receipt_setup):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import (
        _create_native_storage_root,
        provision_native_storage,
    )

    repo, location, inventory = await _scope(sqlite_receipt_setup)
    root = Path(location["canonical_root"])
    authority_id, root_generation = await repo.begin_authority_provisioning(**location, inventory_json=inventory)
    created = _create_native_storage_root(
        root=root, subject=location["subject"], host_id=location["host_id"],
        authority_id=authority_id, root_generation=root_generation,
        inventory_digest=hashlib.sha256(inventory.encode("utf-8")).hexdigest(),
    )
    authority = await repo.finish_authority_provisioning(
        subject=location["subject"], authority_id=authority_id, root_generation=root_generation,
        filesystem_type=created.filesystem_type, root_device=created.root_device, root_inode=created.root_inode,
        permanent_identities=created.permanent_identities,
    )
    options = dict(subject=location["subject"], host_id=location["host_id"], native=repo)
    assert await provision_native_storage(**options) == authority

    marker = root / ".native" / "authority.json"
    marker.rename(marker.with_name("retained-marker.json"))
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        await provision_native_storage(**options)
    row = await repo.db_pool.fetchone(
        "SELECT authority_id,root_generation,state,blocker_code FROM native_storage_authorities",
    )
    assert dict(row) == {
        "authority_id": authority_id, "root_generation": root_generation, "state": "blocked",
        "blocker_code": "native_storage_identity_mismatch",
    }
    with pytest.raises(NativeStorageUnavailable, match="native_authority_not_ready"):
        await provision_native_storage(**options, confirm_drained=True)
    assert not marker.exists()


async def test_fresh_provisioning_requires_operator_drain(sqlite_receipt_setup):
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import provision_native_storage

    repo, location, _inventory = await _scope(sqlite_receipt_setup)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        await provision_native_storage(subject=location["subject"], host_id=location["host_id"], native=repo)
    assert not Path(location["canonical_root"]).exists()
    assert await repo.db_pool.fetchval("SELECT COUNT(*) FROM native_storage_authorities") == 0


async def test_cancelled_root_setup_drains_its_filesystem_worker(sqlite_receipt_setup, monkeypatch):
    from tldw_Server_API.app.core.Chat import native_storage_provisioning as provisioning

    repo, location, inventory = await _scope(sqlite_receipt_setup)
    root = Path(location["canonical_root"])
    authority_id, generation = await repo.begin_authority_provisioning(**location, inventory_json=inventory)
    entered = asyncio.Event()
    resume = Event()
    loop = asyncio.get_running_loop()
    create = provisioning._create_native_storage_root

    def delay_before_create(**options):
        loop.call_soon_threadsafe(entered.set)
        if not resume.wait(5):
            raise RuntimeError("disposable worker was not resumed")
        return create(**options)

    monkeypatch.setattr(provisioning, "_create_native_storage_root", delay_before_create)
    setup = asyncio.create_task(provisioning._create_after_intent(
        root, location["subject"], location["host_id"], authority_id, generation,
        hashlib.sha256(inventory.encode("utf-8")).hexdigest(), lambda: None,
    ))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        setup.cancel()
        await asyncio.sleep(0)
        assert not setup.done() and not root.exists()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await setup
    assert (root / ".native" / "authority.json").is_file()
    assert await repo.db_pool.fetchval("SELECT state FROM native_storage_authorities") == "provisioning"


async def test_postgres_configured_provisioning_uses_original_catalog_and_read_role(
    pg_database_config, pg_restricted_backend, pg_secondary_database_config, tmp_path, monkeypatch,
):
    from psycopg.conninfo import make_conninfo

    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import provision_native_storage
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.tests.Chat.test_native_asset_quota_erasure import _postgres_quota_pool
    from tldw_Server_API.tests.DB_Management.test_native_catalog_inventory import configured_pg_inventory_role
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    config = pg_restricted_backend.config
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", make_conninfo(
        host=config.pg_host, port=config.pg_port, dbname=config.pg_database,
        user=config.pg_user, password=config.pg_password,
    ))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owner-stores"))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    content = get_content_backend(load_comprehensive_config())
    auth = _postgres_quota_pool(pg_secondary_database_config)
    admin = DatabaseBackendFactory.create_backend(pg_database_config)
    db = None
    try:
        await auth.initialize()
        user = await ensure_test_user(auth, "provisioned-original", "provisioned-original@example.test")
        db = CharactersRAGDB(
            DatabasePaths.get_chacha_db_path(user), client_id=str(user), owner_user_id=str(user), backend=content,
        )
        admission = db.capture_chat_write_admission()
        native = AuthnzNativeStorageRepo(auth)
        pool_id = await native.subject_pool_identity(user)
        await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=admission.owner_namespace_id)
        subject = await native.resolve_original_chat_subject(
            client_id=admission.client_id, owner_namespace_id=admission.owner_namespace_id,
        )
        db.close_connection()
        setup = dict(subject=subject, host_id="postgres-provisioning-host", native=native)
        with configured_pg_inventory_role(admin, pg_restricted_backend, monkeypatch) as role:
            ready = await provision_native_storage(**setup, confirm_drained=True, inventory_role=role)
            assert db.capture_chat_write_admission() == admission
        stored = await auth.fetchval("SELECT inventory_json FROM native_storage_authorities WHERE authority_id=?",
                                     ready.authority_id)
        catalogs = json.loads(stored)["catalogs"]
        assert any(catalog["descriptor"]["backend"] == "postgres" for catalog in catalogs)
        assert await provision_native_storage(**setup) == ready
        assert (ready.root / ".native" / "authority.json").is_file()
    finally:
        if db is not None:
            db.close_connection()
        if content is not None:
            content.get_pool().close_all()
        admin.get_pool().close_all()
        await auth.close()
