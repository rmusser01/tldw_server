"""Configured native inventory qualifies actual catalog routing and bounded absence."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from io import BytesIO

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.integration
HOST = "disposable-inventory-host"


async def _subject(native, db):
    namespace = db.capture_chat_write_admission().owner_namespace_id
    return await native.resolve_original_chat_subject(client_id=db.client_id, owner_namespace_id=namespace)


async def _inventory(native, subject):
    from tldw_Server_API.app.core.Chat.native_storage_inventory import inventory_native_catalogs_for_provisioning

    encoded, require_current_configuration = await inventory_native_catalogs_for_provisioning(
        host_id=HOST, native=native, subject=subject,
    )
    require_current_configuration()
    return encoded


def _create_plain_catalog(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY)")


async def _enroll(native, db):
    subject = await _subject(native, db)
    encoded = await _inventory(native, subject)
    authority_id, generation = await native.begin_authority_provisioning(
        host_id=HOST, canonical_root=str(managed_native_root(subject.user_id)), subject=subject,
        inventory_json=encoded,
    )
    return await native.finish_authority_provisioning(
        subject=subject, authority_id=authority_id, root_generation=generation,
        filesystem_type="apfs", root_device=17, root_inode=1000,
        permanent_identities=((".native", 17, 1001),),
    )


async def _read_enrolled(native, subject):
    return await native.read_ready_authority(
        host_id=HOST, canonical_root=str(managed_native_root(subject.user_id)), subject=subject,
    )


async def _other_catalog(native, *, name):
    user = await ensure_test_user(native.db_pool, name, f"{name}@example.test")
    db = CharactersRAGDB(
        db_path=DatabasePaths.get_chacha_db_path(user), client_id=str(user), owner_user_id=str(user),
    )
    namespace = db.capture_chat_write_admission().owner_namespace_id
    pool = await native.subject_pool_identity(user)
    await native.bind_chat_store_namespace(user_pool_id=pool, owner_namespace_id=namespace)
    return db


@pytest.mark.asyncio
async def test_configured_sqlite_inventory_is_canonical_for_real_catalogs(sqlite_receipt_setup):
    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, db)
    directory = db.db_path.parent
    audit = directory / DatabasePaths.AUDIT_SUBDIR / DatabasePaths.AUDIT_DB_NAME
    media = directory / DatabasePaths.MEDIA_DB_NAME
    _create_plain_catalog(media)
    _create_plain_catalog(audit)

    encoded = await _inventory(native, subject)
    payload = json.loads(encoded)
    assert encoded == await _inventory(native, subject) == execution_json(payload)
    assert payload["inventory_version"] == "native-catalog-inventory-v1"
    assert payload["canonical_root"] == str(managed_native_root(subject.user_id))
    assert [catalog["descriptor"]["catalog_identity"] for catalog in payload["catalogs"]] == sorted(
        str(path) for path in (db.db_path, audit, media)
    )
    assert all(
        (catalog["descriptor"]["owner_user_id"], catalog["descriptor"]["owner_user_pool_id"])
        == (subject.user_id, subject.user_pool_id)
        for catalog in payload["catalogs"]
    )
    chat = next(catalog for catalog in payload["catalogs"] if catalog["descriptor"]["catalog_identity"] == str(db.db_path))
    assert chat["native_table_counts"]["native_chat_transfers"] == 0
    assert not managed_native_root(subject.user_id).exists()


@pytest.mark.asyncio
async def test_shared_document_catalog_qualifies_and_remains_required_on_later_inventory(sqlite_receipt_setup):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.document_upload_drafts import DocumentUploadDraftStore

    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    shared = DocumentUploadDraftStore().db_path
    first = await _enroll(native, db)
    second_db = await _other_catalog(native, name="shared-document-inventory")
    try:
        second = await _subject(native, second_db)
        inventory = json.loads(await _inventory(native, second))
        descriptor = next(
            catalog["descriptor"] for catalog in inventory["catalogs"]
            if catalog["descriptor"]["catalog_identity"] == str(shared)
        )
        assert (descriptor["owner_user_id"], descriptor["owner_user_pool_id"]) == (None, None)
        assert (await _read_enrolled(native, await _subject(native, db))) == first
        moved = shared.with_name("removed-shared-catalog")
        shared.rename(moved)
        with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
            await _inventory(native, second)
        moved.rename(shared)
        with closing(sqlite3.connect(shared)) as conn, conn:
            conn.execute("CREATE TABLE native_chat_unknown_shared (id INTEGER PRIMARY KEY)")
        with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
            await _inventory(native, second)
    finally:
        second_db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["missing", "blank", "different_namespace"])
async def test_sqlite_requires_the_selected_configured_chat_owner(sqlite_receipt_setup, replacement):
    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, db)
    db.close_all_connections()
    db.db_path.unlink()
    if replacement == "blank":
        _create_plain_catalog(db.db_path)
    elif replacement == "different_namespace":
        replacement_db = CharactersRAGDB(**sqlite_receipt_setup["kwargs"])
        try:
            assert replacement_db.capture_chat_write_admission().owner_namespace_id != subject.owner_namespace_id
        finally:
            replacement_db.close_all_connections()

    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        await _inventory(native, subject)


@pytest.mark.asyncio
async def test_unknown_sqlite_catalog_blocks_even_with_a_non_database_extension(sqlite_receipt_setup):
    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, db)
    _create_plain_catalog(db.db_path.parent / "archived-custom-catalog.backup")

    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        await _inventory(native, subject)


@pytest.mark.asyncio
async def test_registry_routing_retains_retired_and_recorded_missing_catalogs(sqlite_receipt_setup):
    db = sqlite_receipt_setup["db"]
    pool = sqlite_receipt_setup["pool"]
    native = AuthnzNativeStorageRepo(pool)
    subject = await _subject(native, db)
    other_db = await _other_catalog(native, name="inventory-original")
    try:
        original = await _subject(native, other_db)
        expected = await _enroll(native, other_db)
        assert await _inventory(native, subject)
        other_db.close_all_connections()
        other_db.db_path.unlink()
        with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
            await _inventory(native, subject)

        async with pool.transaction() as conn:
            await conn.execute(
                "UPDATE native_storage_pools SET user_id=NULL,retired_at=? WHERE pool_id=?",
                ("retired-original-account", original.user_pool_id),
            )
        routing = await native.read_native_catalog_owner_inventory()
        retired = next(owner for owner in routing["owners"] if owner["user_pool_id"] == original.user_pool_id)
        assert (retired["live_user_id"], retired["owner_namespace_id"]) == (None, original.owner_namespace_id)
        assert await _read_enrolled(native, original) == expected
    finally:
        other_db.close_all_connections()


@pytest.mark.asyncio
async def test_ready_other_root_cannot_explain_unsealed_file_metadata(sqlite_receipt_setup):
    from tldw_Server_API.app.api.v1.schemas.native_fork_schemas import NativeScopeV1
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeRetentionStorage
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner
    from tldw_Server_API.tests.DB_Management.test_native_retention_candidates import reserve
    from tldw_Server_API.tests.DB_Management.test_native_retention_receipts import payload, request

    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, db)
    other_db = await _other_catalog(native, name="unsealed-inventory-owner")
    try:
        original = await _subject(native, other_db)
        authority = await _enroll(native, other_db)
        owner = AuthorizedNativeOwner(original.client_id, f"native:{original.user_id}", NativeScopeV1(kind="global"))
        source = other_db.add_conversation({"character_id": None, "title": "Reviewed source"})
        admission = other_db.capture_chat_write_admission()
        with other_db.transaction() as conn:
            revision = other_db.native_forks.read_retention_source_revision(owner, source, conn=conn)
            value = request(payload(source) | {
                "owner_key": owner.owner_key, "expected_asset_manifest_revision": revision,
            })
            attempt = other_db.native_forks.claim_retention_attempt(owner, value, admission=admission, conn=conn)
        user_uuid = await native.db_pool.fetchval("SELECT uuid FROM users WHERE id=?", original.user_id)
        storage = NativeRetentionStorage(original, authority, NativeQuotaOwner(original.user_id, owner.owner_key, user_uuid))
        reserve(other_db, value, attempt.generation, authorized=owner, storage=storage)
        assert await _read_enrolled(native, original) == authority
        assert not authority.root.exists()

        with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
            await _inventory(native, subject)
    finally:
        other_db.close_all_connections()


@pytest.mark.asyncio
async def test_sqlite_inventory_refuses_a_configuration_change_during_inspection(sqlite_receipt_setup, monkeypatch):
    from tldw_Server_API.app.core.Chat import native_storage_inventory

    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, sqlite_receipt_setup["db"])
    inspect_catalogs = native_storage_inventory._inspect_configured_catalogs
    inspections = []

    def inspect_before_reconfigure(*args, **kwargs):
        result = inspect_catalogs(*args, **kwargs)
        inspections.extend(result)
        monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "unconfigured")
        return result

    monkeypatch.setattr(native_storage_inventory, "_inspect_configured_catalogs", inspect_before_reconfigure)
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        await _inventory(native, subject)
    assert len(inspections) == 1


@pytest.mark.asyncio
async def test_inventory_witness_rejects_later_backend_change_at_the_same_root(sqlite_receipt_setup, monkeypatch):
    from tldw_Server_API.app.core.Chat.native_storage_inventory import inventory_native_catalogs_for_provisioning

    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, sqlite_receipt_setup["db"])
    encoded, require_current_configuration = await inventory_native_catalogs_for_provisioning(
        host_id=HOST, native=native, subject=subject,
    )
    require_current_configuration()

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    assert str(managed_native_root(subject.user_id)) == json.loads(encoded)["canonical_root"]
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        require_current_configuration()


@pytest.mark.asyncio
async def test_configured_sqlite_inventory_reads_original_registry_from_postgres(pg_database_config, tmp_path, monkeypatch):
    from tldw_Server_API.tests.Chat.test_native_asset_quota_erasure import _postgres_quota_pool

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "chat-users"))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    pool = _postgres_quota_pool(pg_database_config)
    chat = None
    try:
        await pool.initialize()
        native = AuthnzNativeStorageRepo(pool)
        chat = await _other_catalog(native, name="configured-inventory-postgres")
        subject = await _subject(native, chat)
        expected = await _enroll(native, chat)
        assert json.loads(await _inventory(native, subject))["user_pool_id"] == subject.user_pool_id
        assert await _read_enrolled(native, subject) == expected
    finally:
        if chat is not None:
            chat.close_all_connections()
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="native root physical qualification covers local Darwin APFS")
async def test_configured_postgres_seals_original_retention_candidate(
    pg_database_config, pg_restricted_backend, pg_secondary_database_config, tmp_path, monkeypatch,
):
    from PIL import Image
    from psycopg.conninfo import make_conninfo
    from starlette.datastructures import UploadFile

    from tldw_Server_API.app.api.v1.schemas.native_fork_schemas import NativeScopeV1
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import original_quota_json
    from tldw_Server_API.app.core.Chat.native_chat_assets import NativeChatAssetIO
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.Chat.native_storage_provisioning import provision_native_storage
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
        NativeQuotaOwner,
        NativeQuotaReservation,
        NativeQuotaReservationStore,
    )
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
    from tldw_Server_API.tests.Chat.test_native_asset_quota_erasure import _postgres_quota_pool
    from tldw_Server_API.tests.DB_Management.test_native_catalog_inventory import configured_pg_inventory_role
    from tldw_Server_API.tests.DB_Management.test_native_retention_receipts import payload, request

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
        assert await auth.fetchval("SELECT current_database()") == pg_secondary_database_config.pg_database
        assert pg_secondary_database_config.pg_database != config.pg_database
        user = await ensure_test_user(auth, "retention-original", "retention-original@example.test")
        with chacha_operation(independent=True):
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
        with configured_pg_inventory_role(admin, pg_restricted_backend, monkeypatch) as inventory_role:
            ready = await provision_native_storage(
                subject=subject, host_id=HOST, native=native, confirm_drained=True, inventory_role=inventory_role,
            )
        assert ready.filesystem_type == "apfs"

        owner = AuthorizedNativeOwner(str(user), f"native:{user}", NativeScopeV1(kind="global"))
        user_uuid = await auth.fetchval("SELECT uuid FROM users WHERE id=?", user)
        quota_owner = NativeQuotaOwner(user, owner.owner_key, str(user_uuid))
        quota = StorageQuotaService(auth)
        adapter = NativeChatAssetIO(db, user_id=user)
        with BytesIO() as image:
            Image.new("RGB", (1, 1), "red").save(image, format="PNG")
            original_bytes = image.getvalue()
        digest = hashlib.sha256(original_bytes).hexdigest()
        with chacha_operation(independent=True), db.transaction() as conn:
            source = db.add_conversation({"character_id": None, "title": "Reviewed source"}, conn=conn)
            revision = db.native_forks.read_retention_source_revision(owner, source, conn=conn)
            raw = payload(source) | {"owner_key": owner.owner_key, "expected_asset_manifest_revision": revision}
            for reference in raw["asset_manifest"]:
                reference["hash"] = digest
            value = request(raw)
            attempt = db.native_forks.claim_retention_attempt(owner, value, admission=admission, conn=conn)

        async def register():
            return await adapter.register_retention_candidate(
                owner, value, attempt.generation, reference_id="ref-a", candidate_id="candidate-one",
                namespace_id="a" * 32, upload_id="upload-one", size_bytes=len(original_bytes), mime_type="image/png",
                quota_owner=quota_owner, native=native, host_id=HOST,
            )

        async def seal():
            return await adapter.seal_retention_candidate(
                owner, value, attempt.generation, "candidate-one", quota_owner=quota_owner,
                quota_service=quota, host_id=HOST,
            )

        async def publish():
            with BytesIO(original_bytes) as stream:
                return await adapter.publish_registered_retention_upload(
                    owner, value, attempt.generation, "candidate-one",
                    upload=UploadFile(stream, filename="reviewed.png"),
                    quota_owner=quota_owner, quota_service=quota, host_id=HOST,
                )

        def retention_rows():
            with chacha_operation(independent=True), db.transaction() as conn:
                assert conn.execute("SELECT current_user AS role").fetchone()["role"] == config.pg_user
                transfer = dict(conn.execute("SELECT * FROM native_chat_transfers").fetchone())
                intent = dict(conn.execute("SELECT * FROM native_chat_quota_intents").fetchone())
                candidate = dict(conn.execute("SELECT * FROM native_chat_asset_candidates").fetchone())
                live_claims = conn.execute(
                    "SELECT COUNT(*) AS count FROM native_chat_asset_claims WHERE state='live'"
                ).fetchone()["count"]
                return transfer, intent, candidate, live_claims

        registered = await register()
        assert registered.state == "reserved"
        pending = retention_rows()
        assert pending[0]["reserve_ack_json"] is None and pending[0]["physical_registration_json"] is None
        assert pending[1]["state"] == "pending"

        async def require_refusal(checkout):
            assert checkout.info.user == config.pg_user
            assert checkout.info.transaction_status.name == "IDLE"
            for call in (register, seal):
                with pytest.raises(ValueError, match="native_assets_outermost_required"):
                    await call()
                assert checkout.info.transaction_status.name == "IDLE"

        with chacha_operation():
            ambient = db.get_connection()._connection
            await require_refusal(ambient)
            assert db._connection_state().conn is ambient
        legacy = db.get_connection()._connection
        try:
            await require_refusal(legacy)
            assert db._connection_state().conn is legacy
            with chacha_operation():
                await require_refusal(legacy)
                assert db._connection_state().conn is None
            assert db._connection_state().conn is legacy
        finally:
            db.close_connection()
        assert not quota._initialized
        assert await quota.native_usage(user) == {"bytes": 0, "count": 0}
        assert retention_rows() == pending

        locks = ready.root / "_locks" / "native-candidates"
        upload = ready.root / "_uploads" / "upload-one"
        namespace = ready.root / "blobs" / "v2" / ("a" * 32)
        receipt = upload / ".native-registration.json"
        assert not list(locks.iterdir()) and not upload.exists() and not namespace.exists()

        assert await seal() == registered
        sealed = retention_rows()
        assert sealed[1]["state"] == "confirmed" and sealed[0]["reserve_ack_json"]
        assert sealed[0]["physical_registration_json"] == receipt.read_text()
        receipt_bytes = receipt.read_bytes()
        assert sealed[0]["physical_registration_digest"] == hashlib.sha256(receipt_bytes).hexdigest()
        (guard,) = locks.iterdir()
        assert list(upload.iterdir()) == [receipt] and not list(namespace.iterdir())
        paths = (guard, upload, namespace, receipt)
        inodes = tuple(path.stat().st_ino for path in paths)

        assert await register() == registered
        assert await seal() == registered
        assert retention_rows() == sealed
        assert set(locks.iterdir()) == {guard}
        assert tuple(path.stat().st_ino for path in paths) == inodes
        expected_usage = {"bytes": len(original_bytes), "count": 1}
        assert await quota.native_usage(user) == expected_usage
        ledger = NativeQuotaReservationStore(auth)
        original_charge = (
            NativeQuotaReservation(quota_owner, "candidate-one", len(original_bytes), "active"),
            original_quota_json(subject.owner_namespace_id, pool_id, (pool_id,)),
        )
        assert await ledger.resolve_registered(quota_owner, "candidate-one", subject) == original_charge

        prepared = await publish()
        assert (prepared.candidate_id, prepared.generation, prepared.state) == ("candidate-one", attempt.generation, "prepared")
        published = retention_rows()
        transfer, intent, candidate, live_claims = published
        final = namespace / f"{digest}.blob"
        storage_key = final.relative_to(ready.root).as_posix()
        assert final.read_bytes() == original_bytes
        identity = final.stat()
        assert (candidate["candidate_id"], candidate["attempt_generation"], candidate["state"], candidate["storage_key"]) == (
            "candidate-one", attempt.generation, "prepared", storage_key,
        )
        assert json.loads(transfer["prepared_proof_json"]) == {
            "version": 1,
            "transfer_digest": sealed[0]["transfer_digest"],
            "physical_registration_digest": sealed[0]["physical_registration_digest"],
            "storage_key": storage_key,
            "device": identity.st_dev,
            "inode": identity.st_ino,
        }
        assert transfer["physical_registration_json"] == sealed[0]["physical_registration_json"]
        assert intent == sealed[1]
        assert live_claims == 0

        assert await publish() == prepared
        assert retention_rows() == published
        assert final.read_bytes() == original_bytes
        assert final.stat().st_ino == identity.st_ino
        assert receipt.read_bytes() == receipt_bytes
        assert tuple(path.stat().st_ino for path in paths) == inodes
        assert await ledger.resolve_registered(quota_owner, "candidate-one", subject) == original_charge
        assert await quota.native_usage(user) == expected_usage
    finally:
        if db is not None:
            db.close_connection()
        if content is not None:
            content.get_pool().close_all()
        admin.get_pool().close_all()
        await auth.close()


@pytest.mark.asyncio
async def test_standard_builtin_catalogs_are_inspected_without_unblocking_unknown_native_rows(
    sqlite_receipt_setup, monkeypatch,
):
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SYNC_DB_FILENAME
    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    subject = await _subject(native, sqlite_receipt_setup["db"])
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    scheduler = WorkflowsSchedulerDB(user_id=subject.user_id)
    scheduler.backend.get_pool().close_all()
    scheduler_path = DatabasePaths.get_workflows_scheduler_db_path(subject.user_id)

    prompts_path = DatabasePaths.get_prompts_db_path(subject.user_id)
    prompts = PromptsDatabase(prompts_path, subject.client_id)
    prompts.close()

    sync = DatabasePaths.resolve_user_base_directory(subject.user_id) / SYNC_DB_FILENAME
    chroma = DatabasePaths.resolve_user_chroma_directory(subject.user_id) / "chroma.sqlite3"
    evaluations = DatabasePaths.resolve_evaluations_db_path(subject.user_id)
    for path in (sync, chroma, evaluations):
        _create_plain_catalog(path)

    payload = json.loads(await _inventory(native, subject))
    inspected = {catalog["descriptor"]["catalog_identity"] for catalog in payload["catalogs"]}
    assert {str(path) for path in (scheduler_path, prompts_path, sync, chroma, evaluations)} <= inspected

    with closing(sqlite3.connect(scheduler_path)) as conn, conn:
        conn.execute("CREATE TABLE native_chat_unknown_store (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO native_chat_unknown_store VALUES (1)")
    with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
        await _inventory(native, subject)


@pytest.mark.asyncio
async def test_retained_catalog_routes_share_exact_descriptor_groups(sqlite_receipt_setup, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.repos import native_storage_repo

    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(sqlite_receipt_setup["pool"])
    other_db = await _other_catalog(native, name="inventory-route-intern")
    try:
        first = await _enroll(native, db)
        second = await _enroll(native, other_db)
        routing = await native.read_native_catalog_owner_inventory()
        matching = {item["authority_id"]: item["catalog_descriptors"] for item in routing["authority_locations"]}
        assert matching[first.authority_id] is matching[second.authority_id]
        assert len(matching[first.authority_id]) == 2

        monkeypatch.setattr(native_storage_repo, "_MAX_RETAINED_CATALOG_DESCRIPTORS", 1)
        with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
            await native.read_native_catalog_owner_inventory()
    finally:
        other_db.close_all_connections()
