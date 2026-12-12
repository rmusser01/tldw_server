"""Exercise owner- and epoch-bound erasure of durable Sync chat copies."""

import asyncio
from dataclasses import asdict, replace
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import encode_native_admission
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import SyncConflictCreate, SyncDatasetCreate, SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup


@pytest.fixture(params=["sqlite", "postgres"])
def copy_stores(request, tmp_path):
    chat = CharactersRAGDB(tmp_path / "chats.db", client_id="41")
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    sync = SyncV2Store(SyncDatabase(backend, sqlite_path=tmp_path / "sync.db"))
    admission = chat.capture_chat_write_admission()
    subject = FrozenChatSubject(41, "old-pool", "41", admission.owner_namespace_id)
    sync.enroll_dataset(
        SyncDatasetCreate(
            dataset_id="owner-archived",
            owner_user_id="41",
            scope_type="personal",
            domains=["chat.conversation", "notes.note"],
            archived_at="2026-12-11T00:00:00Z",
        ),
    )
    sync.enroll_dataset(
        SyncDatasetCreate(dataset_id="other", owner_user_id="42", scope_type="personal", domains=["chat.conversation"]),
    )
    yield chat, sync, subject, admission
    chat.close_connection()


def _envelope(envelope_id, *, dataset_id="owner-archived", **changes):
    return SyncEnvelopeCreate(
        **(
            {
                "dataset_id": dataset_id,
                "client_envelope_id": envelope_id,
                "domain": "chat.conversation",
                "operation": "upsert",
                "object_id": f"absent-{envelope_id}",
                "payload": {"title": "erasure-sensitive text"},
                "payload_hash": f"sha256:{envelope_id}",
                "object_revision": 1,
                "device_id": "server-origin",
            }
            | changes
        ),
    )


async def test_verify_requires_exact_closed_fence(copy_stores):
    _, sync, subject, _ = copy_stores
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_transition_stale"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)

    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_authority_mismatch"):
        await sync.close_owner_chat_copy_fence(replace(subject, user_pool_id="wrong-pool"), closed_epoch=1)
    await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    await sync.reopen_owner_chat_copy_fence(subject, closed_epoch=1)
    await sync.reopen_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_transition_stale"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)

    await sync.close_owner_chat_copy_fence(subject, closed_epoch=2)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_transition_stale"):
        await sync.reopen_owner_chat_copy_fence(subject, closed_epoch=1)
    await sync.verify_owner_chat_copy_fence(subject, closed_epoch=2)


async def test_sweep_archived_copies_without_live_graph_and_burns_replay_keys(copy_stores):
    chat, sync, subject, admission = copy_stores
    authority = ChatCopyAuthority(subject, admission)
    originals = [_envelope(f"archived-{i}", object_id="already-deleted-chat") for i in range(2)]
    originals[1] = replace(
        originals[1],
        base_server_cursor=1,
        base_object_revision=1,
        base_object_hash=originals[0].payload_hash,
        object_revision=2,
    )
    first, second = (sync.insert_envelope(item, chat_authority=authority) for item in originals)
    notes = sync.insert_envelope(
        _envelope("note", domain="notes.note", payload={"title": "independent note", "body": "retained"}),
    )
    other = sync.insert_envelope(_envelope("other", dataset_id="other"))
    assert chat.get_conversation_by_id("already-deleted-chat") is None

    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_payloads_remaining"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 1
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 1
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 0
    await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    await sync.reopen_owner_chat_copy_fence(subject, closed_epoch=1)

    for item in (first, second):
        stored = sync.get_envelope_by_server_cursor(item.server_cursor)
        assert stored.client_envelope_id == item.client_envelope_id
        assert stored.payload == stored.payload_clear == {}
        assert stored.apply_status == "superseded"
    assert sync.list_accepted_envelopes_for_replay("owner-archived") == [notes]
    assert sync.get_envelope_by_server_cursor(other.server_cursor) == other
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_erased"):
        sync.insert_envelope(originals[0], chat_authority=ChatCopyAuthority(subject, replace(admission, epoch=1)))


async def test_missing_original_legacy_authority_remains_a_blocker(copy_stores):
    _, sync, subject, _ = copy_stores
    unknown = sync.insert_envelope(_envelope("old-version"))
    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_authority_required"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    assert sync.get_envelope_by_server_cursor(unknown.server_cursor).payload == unknown.payload


async def test_held_copy_commits_before_close_and_late_original_refuses(copy_stores, monkeypatch):
    _, sync, subject, admission = copy_stores
    authority = ChatCopyAuthority(subject, admission)
    writer_locked, allow_writer, closer_started = Event(), Event(), Event()
    original_require = sync.db.chat_copies.require_write
    original_close = sync.db.chat_copies.close

    def held_require(*args, **kwargs):
        encoded = original_require(*args, **kwargs)
        writer_locked.set()
        assert allow_writer.wait(10)
        return encoded

    def close_after_signal(*args):
        closer_started.set()
        return original_close(*args)

    monkeypatch.setattr(sync.db.chat_copies, "require_write", held_require)
    monkeypatch.setattr(sync.db.chat_copies, "close", close_after_signal)
    writer = asyncio.create_task(asyncio.to_thread(sync.insert_envelope, _envelope("held"), chat_authority=authority))
    try:
        assert await asyncio.to_thread(writer_locked.wait, 10)
        closer = asyncio.create_task(sync.close_owner_chat_copy_fence(subject, closed_epoch=1))
        assert await asyncio.to_thread(closer_started.wait, 10)
    finally:
        allow_writer.set()
    await writer
    await closer
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_fence_closed"):
        sync.insert_envelope(_envelope("blocked"), chat_authority=authority)
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=10) == 1
    await sync.reopen_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_epoch_stale"):
        sync.insert_envelope(_envelope("stale"), chat_authority=authority)
    fresh = ChatCopyAuthority(subject, replace(admission, epoch=1))
    assert sync.insert_envelope(_envelope("fresh"), chat_authority=fresh).payload == _envelope("fresh").payload


async def test_sweep_clears_conflict_metadata_and_detached_keyword_repair(copy_stores):
    _, sync, subject, admission = copy_stores
    authority = ChatCopyAuthority(subject, admission)
    envelope = sync.insert_envelope(_envelope("conflict", status="conflict"), chat_authority=authority)
    sync.insert_conflict(
        SyncConflictCreate(
            conflict_id="repair-record",
            dataset_id=envelope.dataset_id,
            domain=envelope.domain,
            entity_id=envelope.entity_id,
            conflict_type="whole_object_conflict",
            local_envelope_id=envelope.client_envelope_id,
            server_sequence=envelope.server_sequence,
            metadata={"revision_payload": "erasure-sensitive conflict text"},
        ),
    )
    with sync.db.backend.transaction() as connection:
        sync.db.put_conversation_keyword_intent(
            envelope.dataset_id,
            "detached-repair-group",
            {
                "chat_admission": encode_native_admission(admission),
                "fields": {"title": "erasure-sensitive repair text"},
            },
            connection=connection,
            chat_authority=authority,
        )

    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 1
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_payloads_remaining"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    assert await sync.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 1
    await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    assert sync.get_conflict("repair-record").metadata == {}
    assert sync.get_conversation_keyword_intent(envelope.dataset_id, "detached-repair-group") is None


async def test_repair_admission_is_original_and_rejects_later_epoch(copy_stores):
    chat, sync, subject, admission = copy_stores
    original = ChatCopyAuthority(subject, admission)
    queued = sync.insert_envelope(_envelope("queued-repair"), chat_authority=original)
    with chat.transaction() as connection:
        closed = chat.native_owners.close_admission(subject.client_id, expected_epoch=admission.epoch, conn=connection)
    with chat.transaction() as connection:
        chat.native_owners.reopen_admission(subject.client_id, closed_epoch=closed, conn=connection)
    scoped = sync.for_chat_owner(chat, ChatCopyAuthority(subject, chat.capture_chat_write_admission()))
    with pytest.raises(SyncStoreError, match="native_owner_sync_epoch_stale"):
        with scoped.materialization_guard([queued]):
            pytest.fail("An old repair became a fresh write")
    assert scoped.get_envelope_by_server_cursor(queued.server_cursor).apply_status == "pending"


async def test_h4_copy_blocks_completed_verification(copy_stores, tmp_path):
    from tldw_Server_API.app.core.Sync.v2.chat_h4_continuity import ChatSyncH4Service

    chat, sync, subject, _ = copy_stores
    sync._chat_h4_path = tmp_path / "h4" / "sync_v2_chat_h4.db"
    h4 = ChatSyncH4Service(sync._chat_h4_path, chat, subject.client_id, copy_store=sync)
    h4.register_manifest(
        dataset_id="owner-archived",
        expected_consent_revision=1,
        manifest_id="old-settings",
        conversation_id="absent",
        required_blobs=[],
        settings={"prompt": "retained H4 text"},
    )
    await sync.close_owner_chat_copy_fence(subject, closed_epoch=1)
    with pytest.raises(SyncStoreError, match="native_owner_sync_h4_copy_store_unqualified"):
        await sync.verify_owner_chat_copy_fence(subject, closed_epoch=1)


async def test_configured_resolver_refuses_missing_or_displaced_journal(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.factory import (
        configured_sync_v2_copy_store_for_owner,
        configured_sync_v2_store_for_user,
    )

    path = tmp_path / "configured.db"
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(path))
    subject = FrozenChatSubject(41, "pool", "41", "a" * 32)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_store_unavailable"):
        await configured_sync_v2_copy_store_for_owner(subject)
    assert not path.exists()
    configured_sync_v2_store_for_user(subject.client_id)
    store = await configured_sync_v2_copy_store_for_owner(subject)
    await store.close_owner_chat_copy_fence(subject, closed_epoch=1)
    path.rename(tmp_path / "displaced.db")
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_store_unavailable"):
        await configured_sync_v2_copy_store_for_owner(subject)
    assert not path.exists()


async def test_erasure_never_recreates_missing_conflict_inventory(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import factory

    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(tmp_path / "renamed-conflicts.db"))
    subject = FrozenChatSubject(41, "pool", "41", "a" * 32)
    base = factory.configured_sync_v2_store_for_user(subject.client_id)
    base.enroll_dataset(
        SyncDatasetCreate(
            dataset_id="archive",
            owner_user_id=subject.client_id,
            domains=["chat.conversation"],
        )
    )
    base.insert_conflict(
        SyncConflictCreate(
            conflict_id="orphan",
            dataset_id="archive",
            domain="chat.conversation",
            entity_id="absent",
            conflict_type="whole_object_conflict",
            metadata={"chat": "old residual copy"},
        )
    )
    store = await factory.configured_sync_v2_copy_store_for_owner(subject)
    await store.close_owner_chat_copy_fence(subject, closed_epoch=1)
    with base.db.backend.transaction() as connection:
        base.db.execute("ALTER TABLE sync_conflicts RENAME TO displaced_sync_conflicts", connection=connection)

    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_catalog_invalid"):
        await store.verify_owner_chat_copy_fence(subject, closed_epoch=1)
    factory._sync_v2_store_for_user.cache_clear()
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_catalog_invalid"):
        await factory.configured_sync_v2_copy_store_for_owner(subject)
    with pytest.raises(SyncStoreError, match="native_owner_sync_copy_catalog_invalid"):
        factory.configured_sync_v2_store_for_user(subject.client_id)
    assert not base.db.backend.table_exists("sync_conflicts")
    assert base.db.execute("SELECT COUNT(*) FROM displaced_sync_conflicts").scalar == 1


async def test_erasure_rejects_case_insensitive_residual_catalog_shadow(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import factory

    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(tmp_path / "shadowed-copy.db"))
    store = factory.configured_sync_v2_store_for_user("41")
    with store.db.backend.transaction() as connection:
        store.db.execute(
            "CREATE TEMP TABLE SyNc_CoNfLiCtS AS SELECT * FROM main.sync_conflicts WHERE 0", connection=connection,
        )
        with pytest.raises(SyncStoreError, match="native_owner_sync_copy_catalog_invalid"):
            store.db.chat_copies.require_residual_catalog(connection=connection)


@pytest.mark.parametrize("sync_backend", ["sqlite", "postgres"])
async def test_configured_device_push_persists_original_server_authority(
    sync_backend,
    request,
    sqlite_receipt_setup,
    monkeypatch,
    tmp_path,
):
    from urllib.parse import quote

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
    from tldw_Server_API.app.api.v1.endpoints import sync as endpoint
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.Sync.v2 import factory
    from tldw_Server_API.tests.Sync.test_sync_v2_chat_materializer import _ready_encryption

    if sync_backend == "postgres":
        config = request.getfixturevalue("pg_restricted_backend").config
        uri = "postgresql://{}:{}@{}:{}/{}".format(
            quote(config.pg_user, safe=""),
            quote(config.pg_password, safe=""),
            config.pg_host,
            config.pg_port,
            quote(config.pg_database, safe=""),
        )
        monkeypatch.setenv("SYNC_V2_DATABASE_URL", uri)
    else:
        monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(tmp_path / "configured-push.db"))
    setup = sqlite_receipt_setup
    db, owner = setup["db"], str(setup["user_id"])
    service = factory.sync_v2_service_for_user(owner)
    service.settings = replace(service.settings, server_trusted_encryption=_ready_encryption())
    service.register_device(user_id=owner, display_name="Device", client_type="chatbook", device_id="device")
    dataset = service.enroll_dataset(user_id=owner, dataset_id="push", domains=["chat.conversation"]).dataset
    env = _envelope(
        "trusted-device-push",
        dataset_id=dataset.dataset_id,
        device_id="device",
        client_sequence=1,
    )
    app = FastAPI()
    app.include_router(endpoint.router, prefix="/sync")
    app.dependency_overrides[endpoint.get_request_user] = lambda: User(id=setup["user_id"], username="epochs-subject")
    app.dependency_overrides[endpoint.get_sync_v2_service] = lambda: service
    admission = db.capture_chat_write_admission()
    subject = await AuthnzNativeStorageRepo(setup["pool"]).resolve_original_chat_subject(
        client_id=owner,
        owner_namespace_id=admission.owner_namespace_id,
    )
    payload = {"dataset_id": dataset.dataset_id, "device_id": "device", "envelopes": [asdict(env)]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        accepted = await client.post("/sync/push", json=payload)
        assert accepted.status_code == 200, accepted.text
        assert len(accepted.json()["accepted"]) == 1, accepted.text
        stored = service.store.get_envelope_by_client_id(dataset.dataset_id, env.client_envelope_id)
        assert service.store.db.chat_envelope_original(stored.server_cursor) == (
            owner,
            ChatCopyAuthority(subject, admission),
        )
        assert db.get_conversation_by_id(env.object_id)["title"] == env.payload["title"]

        recovery = await factory.configured_sync_v2_copy_store_for_owner(subject)
        await recovery.close_owner_chat_copy_fence(subject, closed_epoch=1)
        await recovery.redact_owner_chat_payloads(subject, closed_epoch=1, limit=10)
        await recovery.verify_owner_chat_copy_fence(subject, closed_epoch=1)
        replay = await client.post("/sync/push", json=payload)
        assert replay.status_code == 409, replay.text
        assert replay.json()["detail"]["error_code"] == "native_owner_sync_copy_erased"


async def test_configured_server_origin_chat_lifecycle_copies_keep_original_admission(
    sqlite_receipt_setup,
    monkeypatch,
    tmp_path,
):
    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
    from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions
    from tldw_Server_API.app.api.v1.endpoints import character_messages as messages
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.Sync.v2.factory import sync_v2_service_for_user
    from tldw_Server_API.tests.Sync.test_sync_v2_chat_materializer import _ready_encryption
    from tldw_Server_API.tests.Sync.test_sync_v2_server_origin_capture import _NoopCharacterRateLimiter

    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(tmp_path / "server-origin.db"))
    setup = sqlite_receipt_setup
    db, owner = setup["db"], str(setup["user_id"])
    service = sync_v2_service_for_user(owner)
    service.settings = replace(service.settings, server_trusted_encryption=_ready_encryption())
    profile = service.bootstrap_profile(
        user_id=owner,
        mode="server_frontend",
        device_id="server-origin-test",
        device_name="Configured server",
    )
    character_id = db.add_character_card({"name": "Configured assistant"})
    original = db.capture_chat_write_admission()
    subject = await AuthnzNativeStorageRepo(setup["pool"]).resolve_original_chat_subject(
        client_id=owner,
        owner_namespace_id=original.owner_namespace_id,
    )
    app = FastAPI()
    app.include_router(sessions.router, prefix="/api/v1/chats")
    app.include_router(messages.router, prefix="/api/v1")
    for endpoint in (sessions, messages):
        app.dependency_overrides[endpoint.get_request_user] = lambda: User(
            id=setup["user_id"],
            username="epochs-subject",
            is_admin=True,
        )
        app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: db
        monkeypatch.setattr(endpoint, "get_character_rate_limiter", lambda: _NoopCharacterRateLimiter())

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post("/api/v1/chats/", json={"character_id": character_id, "title": "Configured API"})
        assert created.status_code == 201, created.text
        chat_id = created.json()["id"]
        updated = await client.put(
            f"/api/v1/chats/{chat_id}",
            params={"expected_version": created.json()["version"]},
            json={"title": "Configured rename"},
        )
        assert updated.status_code == 200, updated.text
        message = await client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={"role": "user", "content": "Configured copy"},
        )
        assert message.status_code == 201, message.text
        deleted = await client.delete(
            f"/api/v1/chats/{chat_id}",
            params={"expected_version": updated.json()["version"]},
        )
        assert deleted.status_code == 204, deleted.text

    envelopes = service.store.list_envelopes_after(
        profile.active_dataset_id,
        0,
        domains=["chat.conversation", "chat.message"],
        limit=10,
    )
    assert [(entry.domain, entry.operation) for entry in envelopes] == [
        ("chat.conversation", "upsert"),
        ("chat.conversation", "upsert"),
        ("chat.message", "append"),
        ("chat.message", "tombstone"),
        ("chat.conversation", "tombstone"),
    ]
    assert all(
        service.store.db.chat_envelope_original(entry.server_cursor) == (owner, ChatCopyAuthority(subject, original))
        and entry.apply_status == "applied"
        for entry in envelopes
    )
