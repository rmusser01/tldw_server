"""Original files survive both the saved Chat API and the personal Sync journal."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import uuid
from dataclasses import replace

import pytest
from PIL import Image

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelopeCreate
from tldw_Server_API.tests.Sync import test_sync_v2_native_history_capture as native
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import (
    CHAT_DOMAINS,
    CHAT_ID,
    INPUT_ID,
    USER,
    _active_profile,
    _client,
    _create_chat,
    _dataset_id,
    _envelopes,
    _selection,
)

chacha_db = native.chacha_db
projection_db = native.projection_db

pytestmark = pytest.mark.integration


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _descriptor(dataset, message, pos, raw, mime, name):
    digest = _sha(raw)
    key = json.dumps([dataset, "chat.message", message, pos, digest], ensure_ascii=False, separators=(",", ":"))
    return {
        "attachment_id": str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
        "display_name": name,
        "mime_type": mime,
        "size_bytes": len(raw),
        "sha256": digest,
    }


@pytest.fixture
def service(tmp_path, projection_db):
    return _binary_service(SyncDatabase(sqlite_path=tmp_path / "Sync.db"), projection_db, tmp_path)


def _binary_service(sync_db, projection_db, tmp_path):
    svc = _active_profile(sync_db, projection_db, requested_domains=CHAT_DOMAINS)
    svc.blob_store = LocalSyncBlobStore(tmp_path / "blobs")
    svc.id_factory = lambda prefix: f"{prefix}-{uuid.uuid4()}"
    svc.settings = replace(
        svc.settings,
        supports_attachments=True,
        blob_upload_session_ttl_seconds=0,
        pull_token_signing_secret="isolated-test-secret",
    )
    svc.adapters.get("chat.message").supported_adapter_versions.add(2)
    svc.register_device(
        user_id=USER,
        device_id="binary",
        display_name="Chatbook",
        client_type="chatbook",
        capabilities={
            "requested_domains": CHAT_DOMAINS,
            "supported_adapter_versions": {"chat.message": [1, 2], "chat.conversation": [1]},
        },
    )
    return svc


@pytest.fixture
def client(monkeypatch, chacha_db, service):
    return _client(monkeypatch, chacha_db, service)


def _png(color="navy"):
    out = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(out, "PNG")
    return out.getvalue()


def _open(svc, msg, desc, key=None):
    return svc.create_blob_upload_session(
        user_id=USER,
        dataset_id=_dataset_id(svc),
        device_id="binary",
        domain="chat.message",
        entity_id=msg,
        attachment_id=desc["attachment_id"],
        content_type=desc["mime_type"],
        size_bytes=desc["size_bytes"],
        payload_hash="sha256:" + desc["sha256"],
        chunk_size=4096,
        chunk_count=1,
        idempotency_key=key or desc["attachment_id"],
    )


def _finish(svc, session, raw):
    scope = {"user_id": USER, "dataset_id": _dataset_id(svc), "upload_id": session.upload_id}
    svc.upload_blob_chunk(**scope, chunk_index=0, offset_bytes=0, chunk_payload=raw, chunk_hash="sha256:" + _sha(raw))
    return svc.complete_blob_upload(**scope)


def test_m2_alias_uses_bound_parent_type_and_replays_full_reservation(service):
    dataset = _dataset_id(service)
    raw = b"original"
    service.settings = replace(service.settings, user_blob_quota_bytes=len(raw))
    first = _descriptor(dataset, "one", 0, raw, "text/plain", "a.txt")
    session = _open(service, "one", first)
    assert _open(service, "one", first).upload_id == session.upload_id
    _finish(service, session, raw)
    second = _descriptor(dataset, "two", 0, raw, "application/octet-stream", "b.bin")
    alias = _finish(service, _open(service, "two", second), raw)
    assert (alias.attachment_id, alias.content_type) == (second["attachment_id"], second["mime_type"])
    manifest = service.blob_download_manifest(user_id=USER, dataset_id=dataset, attachment_id=second["attachment_id"])
    assert (manifest.attachment_id, manifest.content_type) == (second["attachment_id"], second["mime_type"])
    assert service.read_blob_bytes(user_id=USER, dataset_id=dataset, attachment_id=second["attachment_id"]) == raw


def test_empty_regular_file_m2_manifest_round_trip(service):
    desc = _descriptor(_dataset_id(service), "empty", 0, b"", "text/plain", "empty.txt")
    session = _open(service, "empty", desc)
    scope = {"user_id": USER, "dataset_id": _dataset_id(service), "upload_id": session.upload_id}
    empty = service.get_blob_upload_session(**scope)
    assert (empty.uploaded_chunks, empty.missing_chunks) == ([], [0])
    _finish(service, session, b"")
    complete = service.get_blob_upload_session(**scope)
    assert (complete.uploaded_chunks, complete.missing_chunks) == ([0], [])
    manifest = service.blob_download_manifest(
        user_id=USER, dataset_id=_dataset_id(service), attachment_id=desc["attachment_id"]
    )
    assert manifest.chunks == [] and manifest.size_bytes == 0


def _push(svc, message, descs, seq=1):
    from tldw_Server_API.app.core.Sync.v2.server_origin import canonical_payload_hash

    payload = {
        "conversation_id": CHAT_ID,
        "sender": "user",
        "content": "",
        "timestamp": "2026-12-02T00:00:00Z",
        "attachments": descs,
    }
    digest, size = canonical_payload_hash(payload)
    return svc.push(
        user_id=USER,
        dataset_id=_dataset_id(svc),
        device_id="binary",
        envelopes=[
            SyncEnvelopeCreate(
                dataset_id=_dataset_id(svc),
                domain="chat.message",
                device_id="binary",
                client_sequence=seq,
                client_envelope_id="append-" + message,
                object_id=message,
                parent_id=CHAT_ID,
                operation="append",
                schema_version=2,
                adapter_version=2,
                object_revision=1,
                payload=payload,
                payload_hash=digest,
                payload_size_bytes=size,
                encryption_metadata={"policy": "server_trusted_v1"},
            )
        ],
    )


def test_peer_append_materializes_ordered_files_images_and_rejects_wrong_parent(service, client):
    assert _create_chat(client).status_code == 201
    raw = [(b"first", "text/plain", "notes.txt"), (_png(), "image/png", "map.png"), (b"", "text/plain", "empty.txt")]
    ds = _dataset_id(service)
    descs = [_descriptor(ds, INPUT_ID, i, *entry) for i, entry in enumerate(raw)]
    for i, desc in enumerate(descs):
        _finish(service, _open(service, INPUT_ID, desc), raw[i][0])
    accepted = _push(service, INPUT_ID, descs)
    assert accepted.accepted and accepted.accepted[0].apply_status == "applied", accepted
    listed = client.get(f"/api/v1/chats/{CHAT_ID}/messages", params={"include_images": "true"}).json()["messages"][0]
    assert listed["content"] == ""
    assert listed["images"] == ["data:image/png;base64," + base64.b64encode(raw[1][0]).decode()]
    assert [r["display_name"] for r in listed["attachments"]] == [r[2] for r in raw]
    simple = client.get(f"/api/v1/chats/{CHAT_ID}/messages").json()["messages"][0]
    assert simple["attachments"] == listed["attachments"]
    for i, entry in enumerate(raw):
        downloaded = client.get(f"/api/v1/chats/{CHAT_ID}/messages/{INPUT_ID}/attachments/{i}")
        assert downloaded.status_code == 200 and downloaded.content == entry[0]
    assert client.get(f"/api/v1/chats/other/messages/{INPUT_ID}/attachments/0").status_code == 404
    assert _push(service, str(uuid.uuid4()), descs, 2).rejected


@pytest.mark.parametrize("versioned", [False, True])
def test_native_multi_image_message_publishes_every_original_in_order(service, client, versioned):
    assert _create_chat(client).status_code == 201
    images = [_png("red"), _png("navy")]
    body = {
        "id": INPUT_ID, "role": "user", "content": "Both images",
        "images_base64": [base64.b64encode(image).decode() for image in images],
    }
    if versioned:
        body["tldw_history_selection_v1"] = _selection(client, CHAT_ID)
    route = f"/api/v1/chats/{CHAT_ID}/messages"
    result = client.post(route, json=body)
    assert result.status_code == 201, result.text
    row = client.get(route, params={"include_images": "true"}).json()["messages"][0]
    assert row["images"] == ["data:image/png;base64," + entry for entry in body["images_base64"]]
    assert [file["sha256"] for file in row["attachments"]] == [_sha(image) for image in images]
    manifest = _envelopes(service)[-1].payload["attachments"]
    assert [file["sha256"] for file in manifest] == [_sha(image) for image in images]
    for file, image in zip(manifest, images, strict=True):
        assert service.read_blob_bytes(
            user_id=USER, dataset_id=_dataset_id(service), attachment_id=file["attachment_id"]
        ) == image


def test_native_saved_file_append_publishes_bytes_and_versioned_history(service, client):
    assert _create_chat(client).status_code == 201
    raw = [(b"original", "application/octet-stream", "read me.bin"), (_png(), "image/png", None)]
    result = client.post(
        f"/api/v1/chats/{CHAT_ID}/messages",
        json={
            "id": INPUT_ID,
            "role": "user",
            "content": "",
            "tldw_history_selection_v1": _selection(client, CHAT_ID),
            "attachments": [
                {"mime_type": mime, "display_name": name, "data_base64": base64.b64encode(data).decode()}
                for data, mime, name in raw
            ],
        },
    )
    assert result.status_code == 201, result.text
    events = _envelopes(service)
    assert len(events) == 2 and events[1].adapter_version == events[1].schema_version == 2
    descriptors = [_descriptor(_dataset_id(service), INPUT_ID, i, *entry) for i, entry in enumerate(raw)]
    assert events[1].payload["attachments"] == descriptors
    for desc, item in zip(descriptors, raw, strict=True):
        assert (
            service.read_blob_bytes(user_id=USER, dataset_id=_dataset_id(service), attachment_id=desc["attachment_id"])
            == item[0]
        )


def test_retained_native_files_are_rescanned_once_and_plain_client_gets_upgrade(service, chacha_db, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.chat_first_link import capture_page, chat_frontier

    inactive = _client(monkeypatch, chacha_db, None)
    assert _create_chat(inactive).status_code == 201
    png = _png()
    saved = inactive.post(
        f"/api/v1/chats/{CHAT_ID}/messages",
        json={
            "role": "user",
            "image_base64": base64.b64encode(png).decode(),
        },
    )
    assert saved.status_code == 201, saved.text
    scope = {"user_id": USER, "dataset_id": _dataset_id(service), "device_id": "binary"}
    assert capture_page(service, **scope, phase="conversations", after_id=None, limit=3)["counts"]["captured"] == 1
    page = capture_page(service, **scope, phase="messages", after_id=None, limit=3)
    assert page["counts"]["captured"] == 1
    assert capture_page(service, **scope, phase="messages", after_id=None, limit=3)["counts"]["projected"] == 1
    events = _envelopes(service)
    assert events[1].object_id == saved.json()["id"] and events[1].adapter_version == 2
    frontier = chat_frontier(service, **scope)
    assert frontier["through_server_cursor"] == events[1].server_cursor
    first_page = service.pull(**scope, domains=CHAT_DOMAINS, cursor=frontier["initial_pull_cursor"])
    replayed = service.pull(**scope, domains=CHAT_DOMAINS, cursor=frontier["initial_pull_cursor"])
    assert (
        [x.object_id for x in first_page.envelopes]
        == [x.object_id for x in replayed.envelopes]
        == [CHAT_ID, saved.json()["id"]]
    )
    with pytest.raises(SyncStoreError, match="chat_attachment_upgrade_required"):
        service.pull(user_id=USER, dataset_id=scope["dataset_id"], device_id="offline-device", domains=CHAT_DOMAINS)


def test_completed_alias_and_expired_upload_retry_preserve_binding(service):
    from tldw_Server_API.app.core.Sync.v2.product_blobs import require_product_blob

    raw = b"same"
    dataset = _dataset_id(service)
    desc = _descriptor(dataset, "a", 0, raw, "text/plain", "a")
    first = _open(service, "a", desc)
    service.store.db.execute(
        "UPDATE sync_blob_upload_sessions SET expires_at=? WHERE upload_id=?", ("2000-01-01T00:00:00Z", first.upload_id)
    )
    second = _open(service, "a", desc)
    assert first.upload_id != second.upload_id
    _finish(service, second, raw)
    clone = _descriptor(dataset, "b", 0, raw, "application/octet-stream", "b")
    alias = _open(service, "b", clone)
    _finish(service, alias, raw)
    assert _open(service, "b", clone).status == "complete"
    bound = {
        "dataset_id": dataset,
        "user_id": USER,
        "domain": "chat.message",
        "entity_id": "a",
        "attachment_id": desc["attachment_id"],
        "content_type": "text/plain",
        "size_bytes": len(raw),
        "payload_hash": "sha256:" + _sha(raw),
    }
    assert require_product_blob(service, **bound, upload_id=second.upload_id).status == "available"
    for replacements in (
        {"user_id": "other"},
        {"domain": "media.item"},
        {"entity_id": "b"},
        {"upload_id": alias.upload_id},
    ):
        with pytest.raises(SyncStoreError):
            require_product_blob(service, **(bound | replacements))


def test_corrupt_parent_bound_blob_never_materializes_partial_message(service, client, chacha_db):
    assert _create_chat(client).status_code == 201
    ds = _dataset_id(service)
    desc = _descriptor(ds, INPUT_ID, 0, b"file", "text/plain", "read.txt")
    _finish(service, _open(service, "other-message", desc), b"file")
    assert _push(service, INPUT_ID, [desc]).rejected
    mid = str(uuid.uuid4())
    pair = [_descriptor(ds, mid, i, item, "text/plain", str(i)) for i, item in enumerate([b"one", b"two"])]
    for entry, raw in zip(pair, [b"one", b"two"], strict=True):
        blob = _finish(service, _open(service, mid, entry), raw)
    service.blob_store.resolve_storage_key(blob.storage_key).write_bytes(b"bad")
    result = _push(service, mid, pair, 2)
    assert result.rejected or not any(r.apply_status == "applied" for r in result.accepted)
    assert not chacha_db.get_message_by_id(mid)


@pytest.mark.postgres
def test_postgres_binary_capture_and_peer_apply(pg_database_config, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    product = CharactersRAGDB(
        ":memory:", client_id=USER, backend=DatabaseBackendFactory.create_backend(pg_database_config)
    )
    journal = SyncDatabase(backend=DatabaseBackendFactory.create_backend(pg_database_config))
    try:
        svc = _binary_service(journal, product, tmp_path)
        client = _client(monkeypatch, product, svc)
        test_peer_append_materializes_ordered_files_images_and_rejects_wrong_parent(svc, client)
    finally:
        product.close_all_connections()
        journal.backend.get_pool().close_all()


def test_settlement_captures_binary_input_admitted_before_link(service, chacha_db, monkeypatch):
    active = _client(monkeypatch, chacha_db, service)
    assert _create_chat(active).status_code == 201
    inactive = _client(monkeypatch, chacha_db, None)
    selection = _selection(inactive, CHAT_ID)
    posted = inactive.post(
        f"/api/v1/chats/{CHAT_ID}/messages",
        json={
            "id": INPUT_ID,
            "role": "user",
            "content": "",
            "tldw_history_selection_v1": selection,
            "attachments": [{"mime_type": "text/plain", "display_name": "saved.txt", "data_base64": "aGk="}],
        },
    )
    assert posted.status_code == 201, posted.text
    active = _client(monkeypatch, chacha_db, service)
    answer = native._settle(active, CHAT_ID, native._reference(posted.json()["tldw_history_admission_v1"]))
    assert answer.status_code == 201, answer.text
    events = _envelopes(service)
    assert [e.object_id for e in events] == [CHAT_ID, INPUT_ID, native.REPLY_ID]
    desc = events[1].payload["attachments"][0]
    assert (
        service.read_blob_bytes(user_id=USER, dataset_id=_dataset_id(service), attachment_id=desc["attachment_id"])
        == b"hi"
    )


def test_m2_rejects_unbounded_upload_and_download_manifests(service):
    raw = bytes(65537)
    desc = _descriptor(_dataset_id(service), INPUT_ID, 0, raw, "application/octet-stream", "data.bin")
    scope = {"user_id": USER, "dataset_id": _dataset_id(service)}
    with pytest.raises(SyncStoreError, match="chunk count"):
        service.create_blob_upload_session(
            **scope,
            device_id=None,
            domain="chat.message",
            entity_id=INPUT_ID,
            attachment_id=desc["attachment_id"],
            content_type=desc["mime_type"],
            size_bytes=len(raw),
            payload_hash="sha256:" + _sha(raw),
            chunk_size=1,
            chunk_count=len(raw),
            idempotency_key="many",
        )
    from tldw_Server_API.app.core.Sync.v2.product_blobs import publish_product_blob

    publish_product_blob(
        service,
        io.BytesIO(raw),
        **scope,
        domain="chat.message",
        entity_id=INPUT_ID,
        attachment_id=desc["attachment_id"],
        content_type=desc["mime_type"],
        size_bytes=len(raw),
        payload_hash="sha256:" + _sha(raw),
    )
    with pytest.raises(SyncStoreError, match="chunk count"):
        service.blob_download_manifest(**scope, attachment_id=desc["attachment_id"], chunk_size=1)
