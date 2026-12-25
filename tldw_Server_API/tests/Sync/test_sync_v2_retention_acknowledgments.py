"""Native retention reads and the mounted mixed device acknowledgment contract."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from threading import Event
from time import monotonic, sleep

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.models import SyncBlobObjectCreate, SyncDeviceUpsert
from tldw_Server_API.tests.Sync.test_sync_v2_retention import (
    _ATTACHMENT_A,
    _attachment_ref_envelope,
    _client_for_service,
    _namespaced_storage_key,
    _sha256,
    _store_v2_blob,
    _tombstone_v2_attachment,
    _v2_attachment_envelope,
    _v2_retention_service,
)

ACK = "/api/v1/sync/device-acknowledgments"
DRY_RUN = "/api/v1/sync/retention/dry-run"
COMPACT = "/api/v1/sync/retention/compact"
DATASET = "dataset-v2"
APPLIED = "2026-05-23T12:00:00+00:00"
VERIFIED = "2026-05-23T13:00:00+00:00"


@pytest.fixture(params=["sqlite", "postgres"])
def native_service(request, tmp_path):
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = SyncDatabase(user_id="user-1", backend=backend)
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "acks.db")
    try:
        yield _v2_retention_service(tmp_path, db)
    finally:
        db.backend.get_pool().close_all()


def _published_batch(service):
    digest = _sha256(b"x")
    _store_v2_blob(service, blob_id="blob-native", blob_hash=digest)
    record = service.push(
        user_id="user-1",
        dataset_id=DATASET,
        device_id="device-v2",
        envelopes=[_v2_attachment_envelope(digest)],
    ).accepted[0]
    tombstone = _tombstone_v2_attachment(service, blob_hash=digest, head=record, revision=2)
    service.pull(user_id="user-1", dataset_id=DATASET, device_id="device-v2", include_own_changes=True)
    return {
        "dataset_id": DATASET,
        "device_id": "device-v2",
        "domain_acks": [
            {
                "domain": "attachment.ref",
                "adapter_version": 2,
                "through_server_sequence": tombstone.server_sequence,
                "applied_at": APPLIED,
            }
        ],
        "blob_acks": [{"attachment_id": _ATTACHMENT_A, "payload_hash": digest, "verified_at": APPLIED}],
        "blob_id_acks": [{"blob_id": "blob-native", "payload_hash": digest, "verified_at": VERIFIED}],
    }


def _evidence(response):
    assert response.status_code == 200, response.text
    return {
        (item["candidate_type"], item["object_id"], item.get("attachment_revision")): (
            item["unacknowledged_device_ids"],
            item["blockers"],
        )
        for item in response.json()["candidates"]
    }


def _dry_run(client, **kwargs):
    return client.post(DRY_RUN, json={"dataset_id": DATASET, "audit_mode": False, **kwargs})


def test_mixed_ack_rollback_retry_and_individual_timestamps(native_service, monkeypatch):
    service = native_service
    batch = _published_batch(service)
    with _client_for_service(service) as client:
        before = _evidence(_dry_run(client))
        for invalid in ("domain", "blob", "database"):
            request = deepcopy(batch)
            with monkeypatch.context() as patch:
                if invalid == "domain":
                    request["domain_acks"].append({**request["domain_acks"][0], "domain": "media.item"})
                elif invalid == "blob":
                    request["blob_id_acks"][0]["payload_hash"] = _sha256(b"wrong")
                else:
                    # Exercise a native late statement error on the actual writer connection.
                    def fail(acknowledgment, *, connection):
                        service.store.db.execute("SELECT * FROM absent_ack_test_table", connection=connection)

                    patch.setattr(service.store.db, "upsert_device_blob_id_ack", fail)
                failed = client.post(ACK, json=request)
                assert failed.status_code == (500 if invalid == "database" else 400), failed.text
            state = service.store.list_device_acknowledgments(DATASET, "device-v2")
            assert (state.version_acks, state.blob_acks, state.blob_id_acks) == ([], [], [])
            assert _evidence(_dry_run(client)) == before

        for _ in range(2):
            accepted = client.post(ACK, json=batch)
            assert accepted.status_code == 200, accepted.text
            body = accepted.json()
            assert len(body["version_acks"]) == len(body["blob_acks"]) == len(body["blob_id_acks"]) == 1
            assert body["domain_acks"] == {}
            assert body["version_acks"][0]["applied_at"] == APPLIED
            assert body["blob_acks"][0]["verified_at"] == APPLIED
            assert body["blob_id_acks"][0]["verified_at"] == VERIFIED

        older = deepcopy(batch["domain_acks"][0])
        older.update(through_server_sequence=1, applied_at=VERIFIED)
        replay = client.post(ACK, json={"dataset_id": DATASET, "device_id": "device-v2", "domain_acks": [older]})
        assert replay.status_code == 200
        saved = replay.json()["version_acks"][0]
        assert (saved["through_server_sequence"], saved["applied_at"]) == (
            batch["domain_acks"][0]["through_server_sequence"],
            APPLIED,
        )
        assert all(not unacked for unacked, _ in _evidence(_dry_run(client)).values())


def test_retention_cannot_split_one_committed_request_between_candidates(native_service, monkeypatch):
    service = native_service
    batch = _published_batch(service)
    with _client_for_service(service) as client:
        before = _evidence(_dry_run(client))
        evaluated_domain, committed = Event(), Event()
        original = service._retention_unacknowledged_devices

        def pause_after_first_domain(**kwargs):
            result = original(**kwargs)
            if not evaluated_domain.is_set():
                evaluated_domain.set()
                assert committed.wait(15)
            return result

        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as executor:
            patch.setattr(service, "_retention_unacknowledged_devices", pause_after_first_domain)
            reader = executor.submit(_dry_run, client)
            try:
                assert evaluated_domain.wait(15)
                write = client.post(ACK, json=batch)
                assert write.status_code == 200, write.text
            finally:
                committed.set()
            observed = _evidence(reader.result())
        after = _evidence(_dry_run(client))
        assert before != after
        assert observed == before


def test_ack_reads_are_bounded_by_scanned_candidates(native_service, monkeypatch):
    service = native_service
    batch = _published_batch(service)
    with _client_for_service(service) as client:
        assert client.post(ACK, json=batch).status_code == 200
        stale = [
            {"attachment_id": f"old-{i}", "payload_hash": _sha256(b"old"), "verified_at": VERIFIED} for i in range(40)
        ]
        assert (
            client.post(ACK, json={"dataset_id": DATASET, "device_id": "device-v1", "blob_acks": stale}).status_code
            == 200
        )
        for i in range(10):
            service.store.insert_envelope(
                _attachment_ref_envelope(
                    dataset_id=DATASET,
                    device_id="device-v1",
                    object_id=f"history-{i}",
                    client_envelope_id=f"history-{i}",
                    client_sequence=50 + i,
                    operation="tombstone",
                    deleted=True,
                    status="accepted",
                    apply_status="applied",
                )
            )
            digest = _sha256(bytes([i]))
            service.store.complete_blob_upload(
                SyncBlobObjectCreate(
                    blob_id=f"new-{i}",
                    dataset_id=DATASET,
                    owner_user_id="user-1",
                    attachment_id=f"att-{i}",
                    payload_hash=digest,
                    content_type="application/octet-stream",
                    size_bytes=1,
                    storage_backend="local_fs",
                    storage_key=_namespaced_storage_key(
                        service, dataset_id=DATASET, owner_user_id="user-1", payload_hash=digest
                    ),
                )
            )

        reads = []
        execute = service.store.db.execute

        def measure(query, *args, **kwargs):
            result = execute(query, *args, **kwargs)
            if "sync_device_" in query and "_acks" in query:
                reads.append(len(result.rows))
            return result

        monkeypatch.setattr(service.store.db, "execute", measure)
        for limit in (2, 100):
            reads.clear()
            evidence = _evidence(_dry_run(client, limit=limit))
            if limit == 100:
                assert sum(key[0] == "tombstone_prune" for key in evidence) == 11
                assert sum(key[0] == "blob_gc" for key in evidence) == 11
                assert evidence["blob_gc", "att-0", None][0] == ["device-v1", "device-v2"]
            assert 0 < len(reads) <= 2, (limit, len(reads), sum(reads))
            assert sum(reads) <= 5, (limit, len(reads), sum(reads))


def test_reader_sees_no_ack_while_mixed_writer_is_between_upserts(native_service, monkeypatch):
    service = native_service
    batch = _published_batch(service)
    with _client_for_service(service) as client:
        before = _evidence(_dry_run(client, limit=2))
        assert before and all(unacked == ["device-v2"] for unacked, _ in before.values())
        domain_written, release = Event(), Event()
        write_blob = service.store.db.upsert_device_blob_ack

        def pause_before_blob(acknowledgment, *, connection):
            domain_written.set()
            assert release.wait(15)
            return write_blob(acknowledgment, connection=connection)

        monkeypatch.setattr(service.store.db, "upsert_device_blob_ack", pause_before_blob)
        with ThreadPoolExecutor(max_workers=1) as executor:
            request = executor.submit(client.post, ACK, json=batch)
            try:
                assert domain_written.wait(15)
                assert _evidence(_dry_run(client, limit=2)) == before
            finally:
                release.set()
            assert request.result().status_code == 200
        assert all(not unacked for unacked, _ in _evidence(_dry_run(client, limit=2)).values())


def test_confirmed_compact_rechecks_new_device_and_diagnostics_matches_preview(native_service, monkeypatch):
    service = native_service
    batch = _published_batch(service)
    compact = {"dataset_id": DATASET, "confirm": True, "apply_blob_gc": False, "apply_binding_release": False}
    with _client_for_service(service) as client:
        assert client.post(ACK, json=batch).status_code == 200
        preview = _dry_run(client, audit_mode=True).json()
        diagnostics = client.get("/api/v1/sync/diagnostics", params={"dataset_id": DATASET})
        assert diagnostics.status_code == 200, diagnostics.text
        summary = diagnostics.json()["retention"]
        assert summary == {key: preview[key] for key in summary}

        def checkpoint():
            return service.store.get_domain_compaction_sequence(DATASET, "attachment.ref")

        assert checkpoint() == 0
        guard = service.store.retention_domain_guard

        @contextmanager
        def register_then_guard(*args):
            service.register_device(
                user_id="user-1",
                device_id="arriving",
                display_name="arriving",
                client_type="chatbook",
                capabilities={
                    "requested_domains": ["attachment.ref"],
                    "supported_adapter_versions": {"attachment.ref": [2]},
                },
            )
            with guard(*args) as guarded:
                yield guarded

        with monkeypatch.context() as patch:
            patch.setattr(service.store, "retention_domain_guard", register_then_guard)
            result = client.post(COMPACT, json=compact)
        assert result.status_code == 200, result.text
        assert result.json()["blocker_counts"] == {"retention_unacknowledged_device": 1}
        assert checkpoint() == 0
        service.store.revoke_device(user_id="user-1", device_id="arriving")
        result = client.post(COMPACT, json=compact)
        assert result.status_code == 200 and result.json()["applied_count"] == 1, result.text
        assert checkpoint() == batch["domain_acks"][0]["through_server_sequence"]


def test_v1_legacy_watermark_and_digest_are_scoped_to_dataset_and_current_owner(native_service):
    service = native_service
    data = b"legacy"
    digest = _sha256(data)
    envelope = service.store.insert_envelope(
        _attachment_ref_envelope(
            dataset_id=DATASET,
            device_id="device-v1",
            client_envelope_id="historic",
            operation="tombstone",
            deleted=True,
            status="accepted",
            apply_status="applied",
        )
    )
    service.store.complete_blob_upload(
        SyncBlobObjectCreate(
            blob_id="v1",
            dataset_id=DATASET,
            owner_user_id="user-1",
            attachment_id="attachment-1",
            payload_hash=digest,
            content_type="application/octet-stream",
            size_bytes=len(data),
            storage_backend="local_fs",
            storage_key=_namespaced_storage_key(
                service,
                dataset_id=DATASET,
                owner_user_id="user-1",
                payload_hash=digest,
            ),
        )
    )
    other_dataset = "second"
    service.enroll_dataset(user_id="user-1", dataset_id=other_dataset, domains=["attachment.ref"])
    with _client_for_service(service) as client:
        # A correct receipt in another dataset and a digest mismatch locally both block v1 GC.
        for dataset_id, payload_hash in ((other_dataset, digest), (DATASET, _sha256(b"older version"))):
            assert (
                client.post(
                    ACK,
                    json={
                        "dataset_id": dataset_id,
                        "device_id": "device-v1",
                        "blob_acks": [
                            {"attachment_id": "attachment-1", "payload_hash": payload_hash, "verified_at": VERIFIED}
                        ],
                    },
                ).status_code
                == 200
            )
        service.pull(user_id="user-1", dataset_id=DATASET, device_id="device-v1", include_own_changes=True)
        assert (
            client.post(
                ACK,
                json={
                    "dataset_id": DATASET,
                    "device_id": "device-v1",
                    "domain_acks": [{"domain": "attachment.ref", "through_server_sequence": 0, "applied_at": APPLIED}],
                },
            ).status_code
            == 200
        )
        before = _evidence(_dry_run(client))
        assert before["tombstone_prune", "attachment-1", None][0] == ["device-v1"]
        assert before["blob_gc", "attachment-1", None][0] == ["device-v1", "device-v2"]
        # Emulate a historical v1 client advancing its original row independently of the newer table.
        service.store.db.execute(
            "UPDATE sync_device_domain_acks SET through_server_sequence = ? WHERE dataset_id = ? AND device_id = ?",
            (envelope.server_sequence, DATASET, "device-v1"),
        )
        assert (
            client.post(
                ACK,
                json={
                    "dataset_id": DATASET,
                    "device_id": "device-v1",
                    "blob_acks": [{"attachment_id": "attachment-1", "payload_hash": digest, "verified_at": VERIFIED}],
                },
            ).status_code
            == 200
        )
        after = _evidence(_dry_run(client))
        assert after["tombstone_prune", "attachment-1", None][0] == []
        assert after["blob_gc", "attachment-1", None][0] == ["device-v2"]
        service.store.revoke_device(user_id="user-1", device_id="device-v2")
        service.register_device(
            user_id="other-owner",
            device_id="second-owner",
            display_name="unrelated",
            client_type="chatbook",
        )
        final = _evidence(_dry_run(client))
        assert final["blob_gc", "attachment-1", None][0] == []


def _wait_for_native_lock(db, holder_pid, contender):
    """Wait for PostgreSQL to report this exact lock, or for the unfenced writer to finish."""

    deadline = monotonic() + 10
    while not contender.done():
        blocked = db.execute(
            "SELECT EXISTS (SELECT FROM pg_stat_activity WHERE ? = ANY(pg_blocking_pids(pid))) AS waiting",
            (holder_pid,),
        ).rows[0]["waiting"]
        if blocked:
            return
        assert monotonic() < deadline
        sleep(0.01)


@pytest.mark.parametrize("edge", ["before_evidence", "after_evidence"])
@pytest.mark.parametrize("admission", ["register", "refresh", "approve"])
def test_device_admission_and_confirmed_compaction_have_one_commit_order(native_service, monkeypatch, admission, edge):
    service = native_service
    db = service.store.db
    batch = _published_batch(service)
    pg = db.backend_type.value == "postgresql"
    with _client_for_service(service) as client:
        assert client.post(ACK, json=batch).status_code == 200
        device_id = "device-v1" if admission == "refresh" else "arriving"
        request = {
            "device_id": device_id,
            "display_name": device_id,
            "client_type": "chatbook",
            "supported_domains": ["attachment.ref"],
            "supported_adapter_versions": {"attachment.ref": [1, 2]},
        }
        url = "/api/v1/sync/devices/register"
        storage_method = "upsert_device"
        if admission == "approve":
            service.store.upsert_device(
                SyncDeviceUpsert(
                    device_id=device_id,
                    user_id="user-1",
                    display_name=device_id,
                    client_type="chatbook",
                    status="pending_authorization",
                    capabilities={"supported_adapter_versions": {"attachment.ref": [2]}},
                )
            )
            pending = client.post(
                "/api/v1/sync/device-authorizations",
                json={"dataset_id": DATASET, "device_id": device_id, "authorization_method": "owner_approval"},
            )
            assert pending.status_code == 200, pending.text
            url = f"/api/v1/sync/device-authorizations/{pending.json()['authorization_id']}/approve"
            request = {"dataset_id": DATASET}
            storage_method = "approve_device_authorization"

        at_fence, release, admission_started = Event(), Event(), Event()
        guard_pid = []
        read = db.retention_acknowledgments
        admit = getattr(db, storage_method)

        def pause(dataset_id, owner_user_id, *, connection=None, **kwargs):
            if connection is None or at_fence.is_set():
                return read(dataset_id, owner_user_id, connection=connection, **kwargs)
            if pg:
                guard_pid.append(db.execute("SELECT pg_backend_pid() AS pid", connection=connection).rows[0]["pid"])
            if edge == "after_evidence":
                evidence = read(dataset_id, owner_user_id, connection=connection, **kwargs)
            at_fence.set()
            assert release.wait(15)
            if edge == "after_evidence":
                return evidence
            return read(dataset_id, owner_user_id, connection=connection, **kwargs)

        def watch_admission(*args, **kwargs):
            if pg:
                admission_started.set()
                return admit(*args, **kwargs)
            conn = db.backend.get_pool().get_connection()
            conn.set_trace_callback(lambda sql: admission_started.set() if sql == "BEGIN IMMEDIATE" else None)
            try:
                return admit(*args, **kwargs)
            finally:
                conn.set_trace_callback(None)

        monkeypatch.setattr(db, "retention_acknowledgments", pause)
        monkeypatch.setattr(db, storage_method, watch_admission)
        with ThreadPoolExecutor(max_workers=2) as executor:
            compact = executor.submit(
                client.post,
                COMPACT,
                json={"dataset_id": DATASET, "confirm": True, "apply_binding_release": False, "apply_blob_gc": False},
            )
            try:
                assert at_fence.wait(10)
                admitted = executor.submit(client.post, url, json=request)
                assert admission_started.wait(10)
                if pg:
                    _wait_for_native_lock(db, guard_pid[0], admitted)
                assert not admitted.done(), "device admission committed inside the retention transaction"
            finally:
                release.set()
            result = compact.result()
            assert result.status_code == 200 and result.json()["applied_count"] == 1, result.text
            registration = admitted.result()
            assert registration.status_code == 200, registration.text
        assert (
            service.store.get_domain_compaction_sequence(DATASET, "attachment.ref")
            == batch["domain_acks"][0]["through_server_sequence"]
        )
        assert device_id in _evidence(_dry_run(client))["tombstone_prune", _ATTACHMENT_A, None][0]


def test_admission_already_in_flight_is_visible_to_advancing_checkpoint(native_service, monkeypatch):
    service = native_service
    db = service.store.db
    batch = _published_batch(service)
    pg = db.backend_type.value == "postgresql"
    inserted, applying, release = Event(), Event(), Event()
    pid = []
    execute = db.execute
    guard = db.materialization_transaction

    def pause_insert(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        if "INSERT INTO sync_devices (" in query:
            if pg:
                pid.append(execute("SELECT pg_backend_pid() AS pid", connection=kwargs["connection"]).rows[0]["pid"])
            inserted.set()
            assert release.wait(15)
        return result

    @contextmanager
    def observe_guard(*args, **kwargs):
        applying.set()
        with guard(*args, **kwargs) as guarded:
            yield guarded

    with _client_for_service(service) as client, ThreadPoolExecutor(max_workers=2) as executor:
        assert client.post(ACK, json=batch).status_code == 200
        monkeypatch.setattr(db, "execute", pause_insert)
        monkeypatch.setattr(db, "materialization_transaction", observe_guard)
        admission = executor.submit(
            client.post,
            "/api/v1/sync/devices/register",
            json={
                "device_id": "arriving",
                "display_name": "arriving",
                "supported_domains": ["attachment.ref"],
                "supported_adapter_versions": {"attachment.ref": [2]},
            },
        )
        try:
            assert inserted.wait(10)
            compact = executor.submit(
                client.post,
                COMPACT,
                json={
                    "dataset_id": DATASET,
                    "limit": 2,
                    "confirm": True,
                    "apply_binding_release": False,
                    "apply_blob_gc": False,
                },
            )
            assert applying.wait(10)
            if pg:
                _wait_for_native_lock(db, pid[0], compact)
            assert not compact.done()
        finally:
            release.set()
        assert admission.result().status_code == 200
        result = compact.result()
        assert result.status_code == 200 and result.json()["blocker_counts"] == {
            "retention_unacknowledged_device": 1
        }, result.text
        assert service.store.get_domain_compaction_sequence(DATASET, "attachment.ref") == 0


def test_distinct_postgres_datasets_can_compact_in_parallel_for_one_owner(pg_database_config, tmp_path):
    db = SyncDatabase(user_id="user-1", backend=DatabaseBackendFactory.create_backend(pg_database_config))
    try:
        service = _v2_retention_service(tmp_path, db)
        second = service.enroll_dataset(user_id="user-1", dataset_id="second", domains=["attachment.ref"])
        with ThreadPoolExecutor(max_workers=2) as executor:

            def guard_second():
                with service.store.retention_guard(second.dataset.dataset_id, "other-blob"):
                    return True

            with service.store.retention_guard(DATASET, "first-blob"):
                assert executor.submit(guard_second).result(timeout=5)
                assert (
                    executor.submit(
                        service.register_device,
                        user_id="another-owner",
                        device_id="other",
                        display_name="other",
                        client_type="chatbook",
                    )
                    .result(timeout=5)
                    .device.device_id
                    == "other"
                )
    finally:
        db.backend.get_pool().close_all()


def test_v1_receipt_replacement_cannot_commit_ahead_of_the_blob_deletion_fence(native_service, monkeypatch):
    service = native_service
    db = service.store.db
    data = b"stored"
    digest = _sha256(data)
    key = _namespaced_storage_key(
        service, dataset_id=DATASET, owner_user_id="user-1", payload_hash=digest, payload=data
    )
    service.store.complete_blob_upload(
        SyncBlobObjectCreate(
            blob_id="v1",
            dataset_id=DATASET,
            owner_user_id="user-1",
            attachment_id="att",
            payload_hash=digest,
            content_type="application/octet-stream",
            size_bytes=len(data),
            storage_backend="local_fs",
            storage_key=key,
        )
    )
    with _client_for_service(service) as client, ThreadPoolExecutor(max_workers=2) as executor:

        def ack(device, checksum):
            return client.post(
                ACK,
                json={
                    "dataset_id": DATASET,
                    "device_id": device,
                    "blob_acks": [{"attachment_id": "att", "payload_hash": checksum, "verified_at": VERIFIED}],
                },
            )

        assert ack("device-v1", digest).status_code == 200 and ack("device-v2", digest).status_code == 200
        at_fence, release, attempting = Event(), Event(), Event()
        pid = []
        pg = db.backend_type.value == "postgresql"
        fence = db.retention_acknowledgments

        def pause(*args, connection=None, **kwargs):
            result = fence(*args, connection=connection, **kwargs)
            if connection is not None and not at_fence.is_set():
                if pg:
                    pid.append(db.execute("SELECT pg_backend_pid() AS pid", connection=connection).rows[0]["pid"])
                at_fence.set()
                assert release.wait(15)
            return result

        writer = db.acknowledge_device_state_atomic

        def observe(*args, **kwargs):
            attempting.set()
            return writer(*args, **kwargs)

        monkeypatch.setattr(db, "retention_acknowledgments", pause)
        monkeypatch.setattr(db, "acknowledge_device_state_atomic", observe)
        compact = executor.submit(client.post, COMPACT, json={"dataset_id": DATASET, "confirm": True})
        try:
            assert at_fence.wait(10)
            replacement = executor.submit(ack, "device-v1", _sha256(b"updated"))
            assert attempting.wait(10)
            if pg:
                _wait_for_native_lock(db, pid[0], replacement)
            assert not replacement.done(), "mutable v1 receipt committed before the available-to-deleting fence"
        finally:
            release.set()
        assert compact.result().json()["applied_count"] == 1
        assert replacement.result().status_code == 200
        assert not service.blob_store.resolve_storage_key(key).exists()
