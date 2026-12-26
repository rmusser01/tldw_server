"""Prove signed purge replay, lineage, and deferred cleanup at the canonical owner."""

from base64 import urlsafe_b64encode
from dataclasses import replace
from hashlib import sha256

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from tldw_Server_API.app.core.DB_Management import Personal_Context_Repository as owner
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.Personalization.personal_context_service import (
    PersonalContextService,
    ProfileConflictError,
)
from tldw_Server_API.tests.Personalization.personal_context_test_support import encoded_master_key

pytestmark = pytest.mark.unit

_DIGEST = sha256(b"verified signature fixture").hexdigest()
_OTHER_DIGEST = sha256(b"another signature").hexdigest()


@pytest.fixture
def canonical(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_PERSONAL_CONTEXT_MASTER_KEY", encoded_master_key())
    db = PersonalizationDB.for_path(tmp_path / "personalization.db")
    repository = owner.PersonalContextRepository(db)
    service = PersonalContextService(repository)
    service.create_profile()
    return db, repository, service


def _identity(service):
    manifest = service.get_manifest()
    return owner.PurgeRequestIdentity(
        dataset_id="dataset-a",
        device_id="device-a",
        request_id="request-0123456789",
        expected_purge_generation=manifest.purge_generation,
        expected_manifest_version=manifest.current_version_id,
        idempotency_key="idempotency-0123456789",
    )


def test_wire_signature_binds_each_of_the_six_fields():
    from tldw_Server_API.app.core.Sync.v2.personal_context_purge_signature import (
        purge_signature_message,
        verify_purge_signature,
    )

    identity = owner.PurgeRequestIdentity("dataset", "device", "request", 2, "manifest", "idem")
    expected = (
        b'tldw:personal-context:purge:v1\n{"dataset_id":"dataset","device_id":"device",'
        b'"expected_manifest_version":"manifest","expected_purge_generation":2,'
        b'"idempotency_key":"idem","request_id":"request"}'
    )
    assert purge_signature_message(identity) == expected
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    signature = "rsa-pss-sha256:" + urlsafe_b64encode(private_key.sign(
        expected,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256(),
    )).decode()

    verify_purge_signature(identity, signature, public_pem)
    for field in ("dataset_id", "device_id", "request_id", "expected_manifest_version", "idempotency_key"):
        with pytest.raises(ValueError, match="signature_invalid"):
            verify_purge_signature(replace(identity, **{field: "changed"}), signature, public_pem)
    with pytest.raises(ValueError, match="signature_invalid"):
        verify_purge_signature(replace(identity, expected_purge_generation=3), signature, public_pem)
    with pytest.raises(ValueError, match="signature_invalid"):
        verify_purge_signature(identity, signature[:-2] + "!!", public_pem)
    with pytest.raises(ValueError, match="signature_invalid"):
        verify_purge_signature(identity, signature, "not a public key")


def test_wire_ack_signature_binds_each_field_and_uses_a_separate_domain():
    from tldw_Server_API.app.core.Sync.v2.personal_context_purge_signature import (
        purge_ack_signature_message,
        verify_purge_ack_signature,
    )

    fields = {
        "dataset_id": "dataset",
        "device_id": "device",
        "client_envelope_id": "barrier",
        "server_cursor": 42,
        "idempotency_key": "idem",
        "applied_at": "2026-12-04T20:00:00+00:00",
    }
    expected = (
        b'tldw:personal-context:purge-ack:v1\n{"applied_at":"2026-12-04T20:00:00+00:00",'
        b'"client_envelope_id":"barrier","dataset_id":"dataset","device_id":"device",'
        b'"idempotency_key":"idem","server_cursor":42}'
    )
    assert purge_ack_signature_message(**fields) == expected

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()

    def sign(message, *, salt_length=32):
        return "rsa-pss-sha256:" + urlsafe_b64encode(key.sign(
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=salt_length),
            hashes.SHA256(),
        )).decode()

    signature = sign(expected)
    verify_purge_ack_signature(signature, public_pem, **fields)
    for field, original in fields.items():
        changed = {
            **fields, field: original + 1 if isinstance(original, int) else original + "-changed",
        }
        with pytest.raises(ValueError, match="^personal_context_purge_ack_signature_invalid$"):
            verify_purge_ack_signature(signature, public_pem, **changed)
    for invalid in (
        sign(expected.replace(b"purge-ack:", b"purge:")),
        sign(expected, salt_length=20),
        signature[:-2] + "!!",
    ):
        with pytest.raises(ValueError, match="^personal_context_purge_ack_signature_invalid$"):
            verify_purge_ack_signature(invalid, public_pem, **fields)


def test_signed_purge_replays_exactly_after_reopen_without_direct_cleanup(canonical):
    db, repository, service = canonical
    identity = _identity(service)
    direct_calls = []
    generic_relay_calls = []
    service.set_after_commit_purge_cleanup(direct_calls.append)
    service.set_after_commit_relay(generic_relay_calls.append)

    receipt = service.purge_verified_request(identity, verified_signature_digest=_DIGEST)
    assert receipt.state == "barrier_pending"
    assert not service.list_scopes()
    assert repository.direct_purge_cleanup(receipt.profile_id, purge_generation=1) is None
    assert direct_calls == []
    assert generic_relay_calls == []
    with db.transaction() as connection:
        rows = connection.execute(
            "SELECT * FROM personal_context_publication_rows WHERE purge_generation = 1"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["deterministic_envelope_id"] == receipt.barrier_envelope_id
        assert (rows[0]["role"], rows[0]["operation"]) == ("purge_barrier", "tombstone")
        assert connection.execute(
            "SELECT COUNT(*) FROM personal_context_publication_rows "
            "WHERE purge_generation = 0 AND row_state != 'shredded'"
        ).fetchone()[0] == 0

    restarted = PersonalContextService(owner.PersonalContextRepository(PersonalizationDB.for_path(db.db_path)))
    assert restarted.matches_purge_request_signature(identity, _DIGEST)
    assert not restarted.matches_purge_request_signature(identity, _OTHER_DIGEST)
    assert restarted.purge_verified_request(identity, verified_signature_digest=_DIGEST) == receipt
    for changed in (
        identity,
        replace(identity, dataset_id="wrong-dataset"),
        replace(identity, request_id="other-request-0123456789"),
    ):
        with pytest.raises(owner.PurgeIdentityConflictError):
            restarted.purge_verified_request(changed, verified_signature_digest=_OTHER_DIGEST)


def test_revision_one_database_gains_signed_receipt_journal_without_losing_profile(canonical):
    db, _repository, service = canonical
    identity = _identity(service)
    with db.transaction(immediate=True) as connection:
        connection.execute("DROP TABLE personal_context_purge_requests")
        connection.execute("DELETE FROM personalization_schema_migrations WHERE revision = 2")
        connection.execute("INSERT OR IGNORE INTO personalization_schema_migrations VALUES (1)")

    migrated = PersonalContextService(owner.PersonalContextRepository(PersonalizationDB.for_path(db.db_path)))
    assert migrated.get_manifest().current_version_id == identity.expected_manifest_version
    receipt = migrated.purge_verified_request(identity, verified_signature_digest=_DIGEST)
    assert receipt.purge_generation == 1


def test_signed_purge_rechecks_manifest_after_a_concurrent_owner_write(canonical, monkeypatch):
    _db, repository, service = canonical
    identity = _identity(service)
    original_next = service._next_manifest

    def race(manifest):
        concurrent_manifest = original_next(manifest)
        repository.commit_manifest_version(concurrent_manifest, expected_version_id=manifest.current_version_id)
        return original_next(manifest)

    monkeypatch.setattr(service, "_next_manifest", race)
    with pytest.raises(ProfileConflictError, match="purge_reconfirmation_required"):
        service.purge_verified_request(identity, verified_signature_digest=_DIGEST)
    assert service.get_manifest().purge_generation == 0
    assert service.list_scopes()


def test_signed_purge_refuses_wrong_generation_even_with_current_manifest(canonical):
    _db, _repository, service = canonical
    identity = replace(_identity(service), expected_purge_generation=1)
    with pytest.raises(ProfileConflictError, match="purge_generation_stale"):
        service.purge_verified_request(identity, verified_signature_digest=_DIGEST)
    assert service.get_manifest().purge_generation == 0


def test_signed_cleanup_binds_exact_relayed_barrier_and_scope(canonical):
    db, _repository, service = canonical
    identity = _identity(service)
    receipt = service.purge_verified_request(identity, verified_signature_digest=_DIGEST)
    profile_id = receipt.profile_id
    pending = service.current_signed_purge_barrier(profile_id, purge_generation=1)
    assert pending is not None and pending.server_cursor is None
    store, database = object(), object()
    executions = []

    def cleanup(claim):
        executions.append(owner._validate_direct_purge_cleanup_claim(
            claim, expected_store=store, expected_database=database
        ))
        altered = replace(claim, _signed_barrier=replace(claim._signed_barrier, server_cursor=99))
        with pytest.raises(PermissionError, match="was modified"):
            owner._validate_direct_purge_cleanup_claim(altered)

    def finish(barrier, *, dataset_id=identity.dataset_id, digest=_DIGEST, cleanup_callback=cleanup):
        return service.finish_signed_purge_cleanup(
            identity,
            verified_signature_digest=digest,
            barrier=barrier,
            user_id="user-a",
            dataset_id=dataset_id,
            store=store,
            database=database,
            cleanup=cleanup_callback,
        )

    with pytest.raises(PermissionError):
        finish(pending)
    # Simulate the transport owner's canonical relay receipt.
    with db.transaction(immediate=True) as connection:
        connection.execute(
            "UPDATE personal_context_publication_rows SET row_state = 'acknowledged', "
            "sync_server_cursor = 42 WHERE deterministic_envelope_id = ?",
            (receipt.barrier_envelope_id,),
        )
    barrier = service.current_signed_purge_barrier(profile_id, purge_generation=1)
    assert barrier is not None and barrier.server_cursor == 42
    with pytest.raises(PermissionError):
        finish(barrier, dataset_id="wrong-dataset")
    with pytest.raises(PermissionError):
        finish(replace(barrier, server_cursor=43))
    with pytest.raises(PermissionError):
        finish(replace(barrier, profile_id="wrong-profile"))
    with pytest.raises(owner.PurgeIdentityConflictError):
        finish(barrier, digest=_OTHER_DIGEST)
    assert executions == []

    assert finish(barrier, cleanup_callback=lambda _claim: False) == receipt
    complete = finish(barrier)
    assert complete.state == "acknowledged"
    assert executions[0].signed_barrier == barrier
    assert finish(barrier) == complete
    assert service.purge_verified_request(identity, verified_signature_digest=_DIGEST) == complete
    assert len(executions) == 1
