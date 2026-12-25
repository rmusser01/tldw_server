"""Retention boundaries for authorized Personal Context global purge."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.personal_context_deps import (
    get_personal_context_service,
)
from tldw_Server_API.app.api.v1.endpoints.personal_context import router
from tldw_Server_API.app.api.v1.endpoints.sync import _safe_sync_v2_http_error
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Personal_Context_Repository import (
    DirectPurgeCleanupIntent,
    PurgeRequestIdentity,
    _VerifiedDirectPurgeCleanupClaim,
)
from tldw_Server_API.app.core.DB_Management.Personalization_DB import (
    PersonalizationDB,
)
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.exceptions import PersonalContextError, ProfileUnsupportedOperationError
from tldw_Server_API.app.core.Personalization import personal_context_publication as publication_module
from tldw_Server_API.app.core.Personalization.personal_context_crypto import (
    EnvelopeAuthenticationError,
)
from tldw_Server_API.app.core.Personalization.personal_context_publication import (
    PersonalContextPublicationJournal,
)
from tldw_Server_API.app.core.Personalization.personal_context_repository import (
    PersonalContextRepository,
)
from tldw_Server_API.app.core.Personalization.personal_context_repository_models import (
    ProfileIntegrityError,
)
from tldw_Server_API.app.core.Personalization.personal_context_service import (
    PersonalContextService,
)
from tldw_Server_API.app.core.Sync.v2 import service as sync_service_module
from tldw_Server_API.app.core.Sync.v2.models import (
    SyncConflictCreate,
    SyncDatasetCreate,
    SyncDeviceDomainAckCreate,
    SyncEnvelopeCreate,
    SyncKeyRecordCreate,
)
from tldw_Server_API.app.core.Sync.v2.personal_context_ongoing_contract import (
    PersonalContextAuthorityMetadata,
)
from tldw_Server_API.app.core.Sync.v2.personal_context_purge_signature import (
    purge_ack_signature_message,
    purge_signature_message,
    purge_signing_key_fingerprint,
)
from tldw_Server_API.app.core.Sync.v2.personal_context_relay import (
    PersonalContextRelay,
)
from tldw_Server_API.app.core.Sync.v2.profile import PersonalContextBootstrapError
from tldw_Server_API.app.core.Sync.v2.store import SyncStoreError, SyncV2Store
from tldw_Server_API.tests.Sync import test_sync_v2_personal_context_authority_identity as authority_identity
from tldw_Server_API.tests.Sync.test_sync_v2_personal_context_authority_identity import (
    AuthorityHarness,
)

pytestmark = pytest.mark.unit


_AUTHORITY_CANARY = "authority-retention-canary-8e531c31"
_INGRESS_CANARY = "ingress-retention-canary-c94fe170"
_CONFLICT_CANARY = "conflict-retention-canary-771c341a"
_KEY_CANARY = "key-retention-canary-d158e4bb"
_ORPHAN_CANARY = "orphan-retention-canary-e2e81718"
_RECEIPT_CANARY = "receipt-retention-canary-8251be46"
_CANONICAL_RECEIPT_CANARY = "canonical-receipt-retention-canary-b819d05a"
_FREELIST_CANARY = "freelist-retention-canary-1d9a967c"
_SECOND_DATASET_CANARY = "second-dataset-retention-canary-f3f319ad"
_SOURCE_CANARY = "source-retention-canary-70eaf67d"


def _matches_canary(value: str | None, canary: str) -> bool:
    """Compare secret test markers without exposing them in assertion output."""

    if value is None:
        return False
    return hashlib.sha256(value.encode()).digest() == hashlib.sha256(
        canary.encode()
    ).digest()


def _drain(runtime: AuthorityHarness) -> None:
    relay = PersonalContextRelay(
        publications=runtime.publications,
        stage_authority=runtime.service.stage_personal_context_authority,
        finalize_authority=runtime.service.finalize_personal_context_authority,
        cancel_authority=runtime.service.cancel_personal_context_authority,
    )
    for _attempt in range(20):
        result = relay.relay_profile(
            user_id="user-a",
            profile_id=runtime.manifest.profile_id,
            dataset_id="dataset-a",
            after_server_cursor=None,
            wall_time_ms=5_000,
        )
        if result.continuation == "complete":
            return
    raise AssertionError("authority relay did not drain")


def _intent_rows(database: PersonalizationDB) -> list[sqlite3.Row]:
    with database.transaction() as connection:
        return connection.execute(
            "SELECT * FROM personal_context_purge_cleanup_intents ORDER BY created_at"
        ).fetchall()


def _sqlite_artifact_bytes(*database_paths: Path) -> bytes:
    """Read active application-owned SQLite artifacts for opaque canary checks."""

    return b"".join(
        artifact.read_bytes()
        for database_path in database_paths
        for artifact in (
            database_path,
            Path(f"{database_path}-wal"),
            Path(f"{database_path}-shm"),
        )
        if artifact.exists()
    )


def _sqlite_artifacts_contain(database_path: Path, canary: str) -> bool:
    """Check opaque marker presence without exposing its value on assertion failure."""

    return canary.encode() in _sqlite_artifact_bytes(database_path)


def _install_cleanup_callback(runtime: AuthorityHarness) -> None:
    def cleanup(intent: DirectPurgeCleanupIntent) -> None:
        claim = runtime.canonical._repository.verify_direct_purge_cleanup_claim(
            intent,
            user_id="user-a",
            dataset_id="dataset-a",
            store=runtime.store,
            database=runtime.store.db,
        )
        runtime.service.shred_authorized_personal_context_history(claim)

    runtime.canonical.set_after_commit_purge_cleanup(cleanup)


def _execute_cleanup_layer(
    runtime: AuthorityHarness,
    layer: str,
    claim: object,
) -> object:
    """Invoke one destructive boundary directly for authorization negatives."""

    if layer == "service":
        return runtime.service.shred_authorized_personal_context_history(claim)
    if layer == "store":
        return runtime.store._shred_authorized_personal_context_history(claim)
    if layer == "database":
        return runtime.store.db._shred_authorized_personal_context_profile_history(
            claim
        )
    raise AssertionError("unknown cleanup layer")


def _issue_cleanup_capability(
    runtime: AuthorityHarness,
    *,
    owner_token: str = "verified-owner",
) -> tuple[object, DirectPurgeCleanupIntent, object]:
    """Create one direct purge and issue its target-bound cleanup capability."""

    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    repository = runtime.canonical._repository
    intent = repository.claim_direct_purge_cleanup(owner_token=owner_token)
    assert intent is not None
    capability = repository.verify_direct_purge_cleanup_claim(
        intent,
        user_id="user-a",
        dataset_id="dataset-a",
        store=runtime.store,
        database=runtime.store.db,
    )
    return repository, intent, capability


def _enroll_matching_dataset(runtime: AuthorityHarness, dataset_id: str) -> None:
    """Enroll another dataset for the same user and Personal Context profile."""

    original = runtime.store.get_dataset("dataset-a")
    runtime.store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id=dataset_id,
            owner_user_id="user-a",
            encryption_policy="server_trusted_v1",
            domains=list(original.domains),
            metadata={
                "personal_context": {
                    **original.metadata["personal_context"],
                    "profile_id": runtime.manifest.profile_id,
                    "purge_generation": 0,
                }
            },
        )
    )


def _stage_retention_canaries(runtime: AuthorityHarness) -> tuple[int, int, sqlite3.Row]:
    """Install one old authority, ingress, conflict, and recovery-key package."""

    scope_id = runtime.canonical.list_scopes()[0].scope_id
    runtime.canonical.create_manual_record(
        scope_id=scope_id,
        payload={
            "kind": "preference",
            "subject": "purge.retention",
            "polarity": "like",
            "value": _SOURCE_CANARY,
        },
        semantic_key={"namespace": "preference", "subject": "purge.retention"},
        controls={"sync_mode": "syncable", "agent_visibility": "agent_visible"},
    )
    keys = runtime.canonical._repository.key_material_for_test(runtime.manifest.profile_id)
    with runtime.personal_db.transaction() as connection:
        source_before = connection.execute(
            """SELECT rows.* FROM personal_context_publication_rows rows
               JOIN personal_context_publication_batches batches
                 ON batches.profile_id = rows.profile_id
                AND batches.profile_publication_sequence = rows.profile_publication_sequence
               WHERE rows.profile_id = ? AND rows.role = 'semantic'
                 AND batches.purge_generation = 0
               ORDER BY rows.profile_publication_sequence DESC LIMIT 1""",
            (runtime.manifest.profile_id,),
        ).fetchone()
        source_manifest_row = connection.execute(
            """SELECT * FROM personal_context_publication_rows
               WHERE profile_id = ? AND profile_publication_sequence = ?
                 AND publication_batch_id = ? AND role = 'manifest'""",
            (
                runtime.manifest.profile_id,
                source_before["profile_publication_sequence"],
                source_before["publication_batch_id"],
            ),
        ).fetchone()
    assert source_before is not None
    assert source_manifest_row is not None
    assert PersonalContextPublicationJournal(keys).decrypt_row(source_before)[0] == "personal_context.record"
    with runtime.personal_db.transaction() as connection:
        connection.execute(
            """
            INSERT INTO personal_context_ingress_receipts(
                dataset_id, device_id, client_envelope_id,
                canonical_payload_digest, purge_generation, wire_entity_version,
                resulting_object_id, resulting_version_id,
                resulting_manifest_revision, resulting_manifest_version_id,
                publication_batch_id, profile_publication_sequence,
                receipt_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "dataset-a",
                "device-a",
                "canonical-old-ingress",
                _CANONICAL_RECEIPT_CANARY,
                0,
                "canonical-old-wire-version",
                str(source_before["opaque_object_id"]),
                str(source_before["opaque_version_id"]),
                1,
                str(source_manifest_row["opaque_version_id"]),
                str(source_before["publication_batch_id"]),
                int(source_before["profile_publication_sequence"]),
                "canonical-old-receipt",
                "2026-09-04T00:00:00Z",
            ),
        )

    _drain(runtime)
    authority = runtime.store.list_envelopes_for_entity(
        "dataset-a",
        "personal_context.record",
        entity_id="record-1",
        limit=10,
    )
    if not authority:
        authority = runtime.store.list_envelopes_after(
            "dataset-a",
            0,
            limit=100,
            domains=["personal_context.record"],
        )
    authority_cursor = authority[-1].server_sequence

    dataset = runtime.store.get_dataset("dataset-a")
    ingress = SyncEnvelopeCreate(
        dataset_id="dataset-a",
        client_envelope_id="old-client-ingress",
        device_id="device-a",
        domain="personal_context.record",
        operation="upsert",
        object_id="old-ingress-object",
        object_revision=1,
        schema_version=1,
        adapter_version=1,
        payload={"opaque": "placeholder"},
        payload_hash="hmac-sha256-v1:" + "0" * 64,
        payload_size_bytes=24,
        entity_version="old-ingress-version",
        encryption_metadata={"policy": "server_trusted_v1"},
        routing_metadata={
            "profile_id": runtime.manifest.profile_id,
            "integrity_key_id": dataset.metadata["personal_context"]["integrity_key_id"],
            "purge_generation": 0,
            "personal_context_authority": PersonalContextAuthorityMetadata(
                role="client_ingress"
            ).model_dump(mode="json"),
        },
    )
    ingress = runtime.service._protect_personal_context_for_storage(dataset, ingress)
    stored_ingress = runtime.store.insert_envelope(ingress)
    orphan = runtime.store.insert_envelope(
        replace(
            ingress,
            client_envelope_id="old-orphan",
            object_id="old-orphan-object",
            entity_version="old-orphan-version",
        )
    )

    runtime.store.insert_conflict(
        SyncConflictCreate(
            conflict_id="old-personal-context-conflict",
            dataset_id="dataset-a",
            domain="personal_context.record",
            entity_id="old-ingress-object",
            conflict_type="personal_context_base_conflict",
            local_envelope_id="old-client-ingress",
            server_sequence=stored_ingress.server_sequence,
            metadata={"protected_candidate": _CONFLICT_CANARY},
        )
    )
    runtime.store.store_key_record(
        SyncKeyRecordCreate(
            key_record_id="old-personal-context-key",
            dataset_id="dataset-a",
            user_id="user-a",
            device_id="device-a",
            key_purpose="personal_context_integrity",
            wrapped_key_blob=_KEY_CANARY,
            kdf_metadata={"algorithm": "test"},
            encryption_policy="server_trusted_v1",
            key_epoch=1,
        )
    )
    runtime.store.store_key_record(
        SyncKeyRecordCreate(
            key_record_id="rotated-personal-context-key",
            dataset_id="dataset-a",
            user_id="user-a",
            device_id="device-a",
            key_purpose="personal_context_integrity",
            wrapped_key_blob=_KEY_CANARY + "-rotated",
            kdf_metadata={"algorithm": "test"},
            encryption_policy="server_trusted_v1",
            key_epoch=2,
            rotation_of_key_record_id="old-personal-context-key",
            rotation_source_key_record_ids=("old-personal-context-key",),
        )
    )
    with runtime.store.db.backend.transaction() as connection:
        for cursor, canary in (
            (authority_cursor, _AUTHORITY_CANARY),
            (stored_ingress.server_sequence, _INGRESS_CANARY),
            (orphan.server_sequence, _ORPHAN_CANARY),
        ):
            runtime.store.db.execute(
                """UPDATE sync_envelopes
                   SET payload_ciphertext = ?, encryption_metadata_json = ?
                   WHERE dataset_id = ? AND server_sequence = ?""",
                (
                    canary,
                    json.dumps(
                        {
                            "personal_context_at_rest": {
                                "version": 1,
                                "algorithm": "AES-256-GCM",
                                "nonce": canary + "-nonce",
                                "wrapped_dek": canary + "-dek",
                                "wrapped_dek_nonce": canary + "-dek-nonce",
                                "key_version": 1,
                            }
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "dataset-a",
                    cursor,
                ),
                connection=connection,
            )
        runtime.store.db.execute(
            """UPDATE sync_envelopes SET apply_status = 'superseded'
               WHERE dataset_id = ? AND server_sequence = ?""",
            ("dataset-a", orphan.server_sequence),
            connection=connection,
        )
        runtime.store.db.execute(
            """
            INSERT INTO sync_personal_context_ingress_receipts(
                server_sequence, dataset_id, device_id, client_envelope_id,
                canonical_payload_digest, purge_generation, resulting_object_id,
                resulting_internal_version_id, manifest_revision,
                manifest_version_id, publication_batch_id,
                profile_publication_sequence, receipt_id, wire_entity_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                stored_ingress.server_sequence,
                "dataset-a",
                "device-a",
                stored_ingress.client_envelope_id,
                _RECEIPT_CANARY,
                0,
                "old-ingress-object",
                "old-internal-version",
                1,
                "old-manifest-version",
                "old-publication-batch",
                1,
                "old-receipt",
                "old-wire-version",
            ),
            connection=connection,
        )
    return authority_cursor, stored_ingress.server_sequence, source_before


def _stage_dataset_canary(
    runtime: AuthorityHarness,
    *,
    dataset_id: str,
    client_envelope_id: str,
    canary: str,
) -> int:
    """Stage one protected old-generation envelope in an enrolled dataset."""

    dataset = runtime.store.get_dataset(dataset_id)
    envelope = SyncEnvelopeCreate(
        dataset_id=dataset_id,
        client_envelope_id=client_envelope_id,
        device_id="device-a",
        domain="personal_context.record",
        operation="upsert",
        object_id=f"{client_envelope_id}-object",
        object_revision=1,
        schema_version=1,
        adapter_version=1,
        payload={"opaque": "placeholder"},
        payload_hash="hmac-sha256-v1:" + "0" * 64,
        payload_size_bytes=24,
        entity_version=f"{client_envelope_id}-version",
        encryption_metadata={"policy": "server_trusted_v1"},
        routing_metadata={
            "profile_id": runtime.manifest.profile_id,
            "integrity_key_id": dataset.metadata["personal_context"][
                "integrity_key_id"
            ],
            "purge_generation": 0,
            "personal_context_authority": PersonalContextAuthorityMetadata(
                role="client_ingress"
            ).model_dump(mode="json"),
        },
    )
    protected = runtime.service._protect_personal_context_for_storage(dataset, envelope)
    stored = runtime.store.insert_envelope(protected)
    with runtime.store.db.backend.transaction() as connection:
        updated = runtime.store.db.execute(
            """UPDATE sync_envelopes
               SET payload_ciphertext = ?, encryption_metadata_json = ?
               WHERE dataset_id = ? AND server_sequence = ?""",
            (
                canary,
                json.dumps(
                    {
                        "personal_context_at_rest": {
                            "version": 1,
                            "algorithm": "AES-256-GCM",
                            "nonce": canary + "-nonce",
                            "wrapped_dek": canary + "-dek",
                            "wrapped_dek_nonce": canary + "-dek-nonce",
                            "key_version": 1,
                        }
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                dataset_id,
                stored.server_sequence,
            ),
            connection=connection,
        )
        assert updated.rowcount == 1
    return stored.server_sequence


def test_only_confirmed_direct_purge_mints_cleanup_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="confirmation"):
        runtime.canonical.purge_profile(
            mode="everywhere",
            confirmation="delete",
            expected_purge_generation=0,
        )
    assert _intent_rows(runtime.personal_db) == []

    runtime.canonical.create_manual_record(
        scope_id=runtime.canonical.list_scopes()[0].scope_id,
        payload={
            "kind": "preference",
            "subject": "non.purge",
            "polarity": "like",
            "value": "ordinary mutation",
        },
        semantic_key=None,
        controls={"sync_mode": "syncable", "agent_visibility": "agent_visible"},
    )
    runtime.canonical._repository.compact_pre_activation(
        runtime.manifest.profile_id,
        through_sequence=2,
    )
    assert _intent_rows(runtime.personal_db) == []

    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    intents = _intent_rows(runtime.personal_db)
    assert len(intents) == 1
    assert (
        intents[0]["profile_id"],
        intents[0]["old_generation_through"],
        intents[0]["purge_generation"],
        intents[0]["state"],
    ) == (runtime.manifest.profile_id, 0, 1, "pending")
    repository = runtime.canonical._repository
    claimed = repository.claim_direct_purge_cleanup(owner_token="owner-a")
    assert claimed is not None
    claimed_again = repository.claim_direct_purge_cleanup(owner_token="owner-a")
    assert claimed_again == claimed
    with pytest.raises(ProfileIntegrityError):
        repository.complete_direct_purge_cleanup(
            replace(claimed, owner_token="owner-b")
        )
    repository.complete_direct_purge_cleanup(claimed)
    repository.complete_direct_purge_cleanup(claimed)


def test_confirmed_direct_purge_relays_one_applied_control_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _install_cleanup_callback(runtime)
    _drain(runtime)

    options = {"mode": "everywhere", "confirmation": "DELETE EVERYWHERE", "expected_purge_generation": 0}
    manifest = runtime.canonical.purge_profile(**options)
    _drain(runtime)
    barrier = runtime.store.get_current_head(
        "dataset-a", "personal_context.purge", manifest.profile_id
    )
    assert barrier is not None
    assert barrier.apply_status == "applied"
    assert barrier.routing_metadata["purge_generation"] == 1
    assert barrier.authority.role == "home_authority"

    assert runtime.canonical.purge_profile(**options) == manifest
    _drain(runtime)
    assert runtime.store.get_current_head(
        "dataset-a", "personal_context.purge", manifest.profile_id
    ) == barrier


@pytest.mark.parametrize("archived", [False, True])
def test_confirmed_purge_control_delivery_and_ack_without_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    archived: bool,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    for device_id in ("linked-device", "unlinked-device"):
        runtime.service.register_device(
            user_id="user-a", device_id=device_id, display_name=device_id, client_type="chatbook",
            capabilities={"supported_adapter_versions": {"personal_context.purge": [1]}},
        )
    runtime.store.complete_personal_context_link_receipt(
        user_id="user-a", dataset_id="dataset-a", device_id="linked-device",
        profile_id=runtime.manifest.profile_id, integrity_key_id=runtime.integrity_key_id,
        purge_generation=0, bootstrap_cursor="fixture-cursor",
    )
    _install_cleanup_callback(runtime)
    _drain(runtime)
    manifest = runtime.canonical.purge_profile(
        mode="everywhere", confirmation="DELETE EVERYWHERE", expected_purge_generation=0,
    )
    _drain(runtime)
    if archived:
        with runtime.store.db.backend.transaction() as connection:
            runtime.store.db.execute(
                "UPDATE sync_datasets SET archived_at = ? WHERE dataset_id = ?",
                ("2026-09-03T12:00:00+00:00", "dataset-a"),
                connection=connection,
            )
    barrier = runtime.store.get_current_head(
        "dataset-a", "personal_context.purge", manifest.profile_id
    )
    assert barrier is not None and barrier.server_cursor is not None
    scope = {"user_id": "user-a", "dataset_id": "dataset-a", "device_id": "linked-device"}
    ack = SyncDeviceDomainAckCreate(
        dataset_id="dataset-a",
        device_id="linked-device",
        domain="personal_context.purge",
        through_server_sequence=barrier.server_cursor,
        applied_at="2026-09-03T12:00:00+00:00",
        idempotency_key="confirmed-purge-ack",
    )
    with pytest.raises(SyncStoreError):
        runtime.service.acknowledge_device_state(**scope, domain_acks=[ack])

    result = runtime.service.pull(**scope, domains=["personal_context.purge"], cursor="0")
    assert result.next_cursor == "0"
    [delivered] = result.envelopes
    assert delivered.server_cursor == barrier.server_cursor
    assert delivered.payload == {
        "schema_version": 1, "profile_id": manifest.profile_id, "purge_generation": 1,
    }
    assert result.personal_context_exchange is None
    with pytest.raises(SyncStoreError):
        runtime.service.pull(
            **{**scope, "device_id": "unlinked-device"}, domains=["personal_context.purge"],
        )
    with pytest.raises(SyncStoreError):
        runtime.service.pull(**scope, domains=["personal_context.purge", "personal_context.record"])
    with pytest.raises(SyncStoreError):
        runtime.service.acknowledge_device_state(
            **scope, domain_acks=[replace(ack, through_server_sequence=barrier.server_cursor + 1)],
        )
    summary = runtime.service.acknowledge_device_state(**scope, domain_acks=[ack])
    assert set(summary.domain_acks) == {"personal_context.purge"}
    assert summary.version_acks == [summary.domain_acks["personal_context.purge"]]
    assert runtime.service.acknowledge_device_state(**scope, domain_acks=[ack]) == summary
    assert runtime.service.pull(**scope, domains=["personal_context.purge"]).envelopes == []


@pytest.mark.parametrize("scenario", [
    "active", "archived", "multiple-bindings", "signer-revoked", "all-revoked",
    "bootstrap-interruption", "equal-generation-interruption", "equal-generation-relinked", "concurrent-acks",
    "replica-missing-capability", "replica-boolean-capability", "replica-unreviewed-key",
])
def test_signed_purge_requires_both_linked_replicas_before_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    relay = PersonalContextRelay(
        publications=runtime.publications,
        stage_authority=runtime.service.stage_personal_context_authority,
        finalize_authority=runtime.service.finalize_personal_context_authority,
        cancel_authority=runtime.service.cancel_personal_context_authority,
    )
    device_keys = {
        device_id: rsa.generate_private_key(public_exponent=65537, key_size=2048)
        for device_id in ("signer", "second")
    }
    private_key = device_keys["signer"]
    manifest = runtime.canonical.get_manifest()
    for device_id, key in device_keys.items():
        public_key = key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode()
        capabilities = {
            "supported_adapter_versions": {"personal_context.purge": [1]},
            "personal_context_wrapping_public_key": public_key,
        }
        if device_id != "second" or scenario != "replica-missing-capability":
            capabilities["personal_context_signed_purge_ack_version"] = (
                True if device_id == "second" and scenario == "replica-boolean-capability" else 1
            )
        runtime.service.register_device(
            user_id="user-a", device_id=device_id, display_name=device_id, client_type="chatbook",
            capabilities=capabilities,
        )
        runtime.store.complete_personal_context_link_receipt(
            user_id="user-a", dataset_id="dataset-a", device_id=device_id,
            profile_id=manifest.profile_id, integrity_key_id=runtime.integrity_key_id,
            purge_generation=0, bootstrap_cursor="fixture-cursor",
        )
        runtime.store.store_key_record(SyncKeyRecordCreate(
            key_record_id=f"bootstrap-key-{device_id}",
            user_id="user-a", dataset_id="dataset-a", device_id=device_id,
            key_purpose="personal_context_integrity", wrapped_key_blob="test-wrapped-key",
            encryption_policy="device_wrapped_v1", wrapped_for="device", rewrap_status="complete",
            kdf_metadata={
                "bootstrap_cursor": "fixture-cursor",
                "integrity_key_id": runtime.integrity_key_id,
                "wrapping_key_fingerprint": (
                    "unreviewed" if device_id == "second" and scenario == "replica-unreviewed-key"
                    else purge_signing_key_fingerprint(public_key)
                ),
            },
        ))
    _drain(runtime)
    original = runtime.store.get_current_head("dataset-a", "personal_context.manifest", manifest.profile_id)
    assert original is not None
    identity = PurgeRequestIdentity(
        dataset_id="dataset-a", device_id="signer", request_id="signed-purge",
        expected_purge_generation=0, expected_manifest_version=manifest.current_version_id,
        idempotency_key="signed-purge-owner-intent",
    )
    def sign_with(key):
        return "rsa-pss-sha256:" + base64.urlsafe_b64encode(key.sign(
            purge_signature_message(identity),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )).decode()

    def ack_signature(key, candidate, envelope_id):
        message = purge_ack_signature_message(
            dataset_id=candidate.dataset_id, device_id=candidate.device_id,
            client_envelope_id=envelope_id, server_cursor=candidate.through_server_sequence,
            idempotency_key=candidate.idempotency_key, applied_at=candidate.applied_at,
        )
        return "rsa-pss-sha256:" + base64.urlsafe_b64encode(key.sign(
            message, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )).decode()

    def race_acks(ack, envelope_id):
        verified = Barrier(2)
        verify = runtime.service._require_signed_purge_ack

        def verify_together(**kwargs):
            result = verify(**kwargs)
            verified.wait(timeout=10)
            return result

        def apply(candidate):
            try:
                runtime.service.acknowledge_device_state(
                    user_id="user-a", dataset_id=candidate.dataset_id, device_id=candidate.device_id,
                    domain_acks=[candidate], purge_signature=ack_signature(private_key, candidate, envelope_id),
                )
            except SyncStoreError as exc:
                assert str(exc) == "Personal Context purge acknowledgment identity changed"
                return None
            return candidate

        with monkeypatch.context() as scoped, ThreadPoolExecutor(max_workers=2) as executor:
            scoped.setattr(runtime.service, "_require_signed_purge_ack", verify_together)
            winners = list(filter(None, executor.map(apply, [
                ack, replace(ack, idempotency_key="other-ack", applied_at="2026-09-03T12:00:01+00:00"),
            ])))
        assert len(winners) == 1
        return winners[0]

    signature = sign_with(private_key)
    with pytest.raises(SyncStoreError, match="signature_invalid"):
        runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=replace(identity, device_id="second"), signature=signature,
        )

    def register_signer(key):
        runtime.service.register_device(
            user_id="user-a", device_id="signer", display_name="signer", client_type="chatbook",
            capabilities={
                "supported_adapter_versions": {"personal_context.purge": [1]},
                "personal_context_signed_purge_ack_version": 1,
                "personal_context_wrapping_public_key": key.public_key().public_bytes(
                    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
                ).decode(),
            },
        )

    rotated = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    register_signer(rotated)
    with pytest.raises(SyncStoreError, match="device_not_linked"):
        runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=identity, signature=sign_with(rotated),
        )
    register_signer(private_key)

    def submit():
        return runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=identity, signature=signature,
        )

    if scenario.startswith("replica-"):
        with pytest.raises(SyncStoreError, match="personal_context_purge_replica_upgrade_required"):
            submit()
        assert runtime.canonical.get_manifest() == manifest
        assert runtime.store.get_current_head("dataset-a", "personal_context.manifest", manifest.profile_id) == original
        return

    if scenario == "multiple-bindings":
        _enroll_matching_dataset(runtime, "other-retained-dataset")
        with pytest.raises(SyncStoreError, match="personal_context_purge_multiple_bindings"):
            submit()
        assert runtime.canonical.get_manifest() == manifest
        return

    if scenario != "archived":
        runtime.service.personal_context_relay = relay
    devices = ("signer", "second")
    if scenario in {
        "signer-revoked", "all-revoked", "bootstrap-interruption",
        "equal-generation-interruption", "equal-generation-relinked",
    }:
        def interrupt_fence(**_kwargs):
            raise RuntimeError("interrupted after canonical commit")

        with monkeypatch.context() as scoped:
            scoped.setattr(runtime.store.db, "_fence_signed_personal_context_purge", interrupt_fence)
            with pytest.raises(RuntimeError, match="interrupted after canonical commit"):
                submit()
        if scenario in {"signer-revoked", "all-revoked"}:
            runtime.service.revoke_device(user_id="user-a", device_id="signer", revoke_key_records=True)
            devices = ("second",)
        receipt = runtime.canonical._repository.read_verified_purge_request(
            manifest.profile_id, identity, hashlib.sha256(signature.encode()).hexdigest(),
        )
        assert receipt is not None
        if scenario == "all-revoked":
            # Commit only the revocation, as if the process died before it resumed the cleanup.
            runtime.store.revoke_device(user_id="user-a", device_id="second", revoke_key_records=True)
            with pytest.raises(SyncStoreError, match="personal_context_purge_dataset_invalid"):
                runtime.service.purge_personal_context_everywhere(
                    user_id="other-user", identity=identity, signature=signature,
                )
            for changed_identity, changed_signature in (
                (replace(identity, request_id="another-request"), signature),
                (identity, sign_with(private_key)),
            ):
                with pytest.raises(SyncStoreError):
                    runtime.service.purge_personal_context_everywhere(
                        user_id="user-a", identity=changed_identity, signature=changed_signature,
                    )
            assert runtime.store.get_envelope_by_client_id("dataset-a", original.client_envelope_id).payload_ciphertext
            for _attempt in range(10):
                resumed = submit()
                assert resumed.barrier_envelope_id == receipt.barrier_envelope_id
                if resumed.state == "acknowledged":
                    break
            else:
                pytest.fail("Exact owner retry did not settle the durable signed barrier.")
            assert submit().state == "acknowledged"
            assert not runtime.store.get_envelope_by_client_id(
                "dataset-a", original.client_envelope_id,
            ).payload_ciphertext
            return
        if scenario.startswith("equal-generation-"):
            dataset = runtime.store.get_dataset("dataset-a")
            # Simulate a bootstrap from before the recovery guard was added.
            with runtime.store.db.backend.transaction() as connection:
                runtime.store.db.execute(
                    "UPDATE sync_datasets SET metadata_json = ? WHERE dataset_id = ?",
                    (json.dumps({"personal_context": {
                        **dataset.metadata["personal_context"], "purge_generation": 1,
                    }}), "dataset-a"),
                    connection=connection,
                )
                if scenario == "equal-generation-relinked":
                    runtime.store.db.execute(
                        """UPDATE sync_personal_context_link_receipts SET purge_generation = 1
                           WHERE dataset_id = 'dataset-a' AND device_id = 'second'""",
                        connection=connection,
                    )
        if scenario.endswith("-interruption") or scenario == "equal-generation-relinked":
            manager = runtime.service._profile_manager()
            monkeypatch.setattr(manager, "capabilities_factory", lambda: SimpleNamespace(
                personal_context=SimpleNamespace(available=True, min_schema_version=1, max_schema_version=1),
            ))
            monkeypatch.setattr(runtime.service, "_personal_context_domains_ready", lambda: True)
            with pytest.raises(PersonalContextBootstrapError, match="personal_context_purge_acknowledgment_required"):
                manager.bootstrap_personal_context(
                    user_id="user-a", device_id="signer", authority_id=runtime.service.personal_context_authority_id,
                )
            binding = runtime.store.get_dataset("dataset-a").metadata["personal_context"]
            if scenario == "equal-generation-relinked":
                assert "signed_purge_fence" not in binding
                with pytest.raises(SyncStoreError, match="personal_context_purge_acknowledgment_required"):
                    submit()
                assert runtime.store.get_envelope_by_client_id(
                    "dataset-a", original.client_envelope_id,
                ).payload_ciphertext
                return
            assert binding["purge_generation"] == receipt.purge_generation
            assert binding["link_state"] == "bootstrap_pending"
            assert binding["ongoing_sync_version"] == 0
            assert binding["signed_purge_fence"] == {
                "barrier_envelope_id": receipt.barrier_envelope_id, "history_shredded": False,
            }
            with pytest.raises(SyncStoreError, match="personal_context_purge_acknowledgment_required"):
                runtime.store.complete_personal_context_link_receipt(
                    user_id="user-a", dataset_id="dataset-a", device_id="second",
                    profile_id=manifest.profile_id, integrity_key_id=runtime.integrity_key_id,
                    purge_generation=receipt.purge_generation, bootstrap_cursor="premature-link",
                )
    else:
        receipt = submit()
    assert receipt is not None and receipt.state == "barrier_pending"
    if scenario == "archived":
        with runtime.store.db.backend.transaction() as connection:
            runtime.store.db.execute(
                "UPDATE sync_datasets SET archived_at = ? WHERE dataset_id = ?",
                ("2026-09-03T12:00:00+00:00", "dataset-a"),
                connection=connection,
            )
        runtime.service.personal_context_relay = relay
    for device_id in devices:
        if scenario != "signer-revoked":
            assert submit().state == "barrier_pending"
        retained = runtime.store.get_envelope_by_client_id("dataset-a", original.client_envelope_id)
        assert retained is not None and retained.payload_ciphertext
        scope = {"user_id": "user-a", "dataset_id": "dataset-a", "device_id": device_id}
        for _attempt in range(10):
            try:
                [barrier] = runtime.service.pull(**scope, domains=["personal_context.purge"]).envelopes
                break
            except SyncStoreError as exc:
                if str(exc) != "personal_context_purge_barrier_unavailable":
                    raise
        else:
            pytest.fail("The durable signed barrier did not settle within ten bounded pulls.")
        assert barrier.client_envelope_id == receipt.barrier_envelope_id
        ack = SyncDeviceDomainAckCreate(
            dataset_id="dataset-a", device_id=device_id, domain="personal_context.purge",
            through_server_sequence=barrier.server_cursor,
            applied_at="2026-09-03T12:00:00+00:00", idempotency_key=f"ack-{device_id}",
        )
        with pytest.raises(SyncStoreError, match="signature_required"):
            runtime.service.acknowledge_device_state(**scope, domain_acks=[ack])
        other = "second" if device_id == "signer" else "signer"
        with pytest.raises(SyncStoreError, match="signature_invalid"):
            runtime.service.acknowledge_device_state(
                **scope, domain_acks=[ack], purge_signature=ack_signature(device_keys[other], ack, barrier.client_envelope_id),
            )
        if scenario == "concurrent-acks" and device_id == "signer":
            ack = race_acks(ack, barrier.client_envelope_id)
        proof = ack_signature(device_keys[device_id], ack, barrier.client_envelope_id)
        expected = runtime.service.acknowledge_device_state(
            **scope, domain_acks=[ack], purge_signature=proof,
        )
        assert runtime.service.acknowledge_device_state(
            **scope, domain_acks=[ack], purge_signature=proof,
        ) == expected
    retained = runtime.store.get_envelope_by_client_id("dataset-a", original.client_envelope_id)
    assert retained is not None and not retained.payload_ciphertext
    if scenario != "signer-revoked":
        assert submit().state == "acknowledged"


def test_remote_purge_application_never_mints_cleanup_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)

    runtime.canonical.apply_sync_object(
        domain="personal_context.purge",
        value={
            "schema_version": 1,
            "profile_id": runtime.manifest.profile_id,
            "purge_generation": 1,
        },
        actor_type="sync",
        actor_id="device-a",
    )

    assert _intent_rows(runtime.personal_db) == []


def test_expired_verified_claim_cannot_execute_or_complete_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    repository = runtime.canonical._repository
    intent = repository.claim_direct_purge_cleanup(owner_token="expired-owner")
    assert intent is not None
    claim = repository.verify_direct_purge_cleanup_claim(
        intent,
        user_id="user-a",
        dataset_id="dataset-a",
        store=runtime.store,
        database=runtime.store.db,
    )
    with runtime.personal_db.transaction(immediate=True) as connection:
        connection.execute(
            """UPDATE personal_context_purge_cleanup_intents
               SET claim_expires_at_ns = 0 WHERE intent_id = ?""",
            (intent.intent_id,),
        )

    with pytest.raises(SyncStoreError, match="unauthorized"):
        runtime.service.shred_authorized_personal_context_history(claim)
    with pytest.raises(ProfileIntegrityError, match="lost ownership"):
        repository.complete_direct_purge_cleanup(intent)


def test_forged_same_profile_claim_cannot_execute_remote_purge_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    runtime.canonical.apply_sync_object(
        domain="personal_context.purge",
        value={
            "schema_version": 1,
            "profile_id": runtime.manifest.profile_id,
            "purge_generation": 1,
        },
        actor_type="sync",
        actor_id="future-signed-purge",
    )
    assert _intent_rows(runtime.personal_db) == []

    forged = DirectPurgeCleanupIntent(
        intent_id="forged-remote-cleanup",
        profile_id=runtime.manifest.profile_id,
        old_generation_through=0,
        purge_generation=1,
        state="claimed",
        owner_token="forged-owner",
    )
    with pytest.raises(SyncStoreError, match="unauthorized"):
        runtime.service.shred_authorized_personal_context_history(forged)

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


@pytest.mark.parametrize("layer", ["store", "database"])
def test_lower_cleanup_layers_reject_duck_typed_same_profile_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    runtime.canonical.apply_sync_object(
        domain="personal_context.purge",
        value={
            "schema_version": 1,
            "profile_id": runtime.manifest.profile_id,
            "purge_generation": 1,
        },
        actor_type="sync",
        actor_id="future-signed-purge",
    )
    assert _intent_rows(runtime.personal_db) == []

    class ForgedCleanupClaim:
        dataset_id = "dataset-a"
        user_id = "user-a"
        profile_id = runtime.manifest.profile_id
        old_generation_through = 0
        purge_generation = 1

        @staticmethod
        def _require_live_execution(*, store: object, database: object) -> None:
            return None

        @staticmethod
        def _require_database_execution(database: object) -> None:
            return None

    with pytest.raises(SyncStoreError, match="unauthorized|authority is invalid"):
        _execute_cleanup_layer(runtime, layer, ForgedCleanupClaim())

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


def test_cleanup_capability_rejects_normal_target_field_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    repository, intent, capability = _issue_cleanup_capability(runtime)
    replacements = {
        "_dataset_id": "dataset-b",
        "_user_id": "user-b",
        "_store": object(),
        "_database": object(),
        "_repository": object(),
        "_intent": replace(intent, owner_token="other-owner"),
        "_provenance": object(),
        "_authentication_tag": b"other-tag",
    }

    for attribute, value in replacements.items():
        fresh = repository.verify_direct_purge_cleanup_claim(
            intent,
            user_id="user-a",
            dataset_id="dataset-a",
            store=runtime.store,
            database=runtime.store.db,
        )
        with pytest.raises((AttributeError, TypeError)):
            setattr(fresh, attribute, value)

    for field_name, value in {
        "profile_id": "other-profile",
        "old_generation_through": 1,
        "purge_generation": 2,
        "intent_id": "other-intent",
        "owner_token": "other-owner",
    }.items():
        with pytest.raises((AttributeError, TypeError)):
            setattr(intent, field_name, value)

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


@pytest.mark.parametrize("layer", ["service", "store", "database"])
def test_forced_cleanup_capability_dataset_retarget_is_rejected_at_every_layer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _stage_retention_canaries(runtime)
    _enroll_matching_dataset(runtime, "dataset-b")
    second_cursor = _stage_dataset_canary(
        runtime,
        dataset_id="dataset-b",
        client_envelope_id="retargeted-dataset-envelope",
        canary=_SECOND_DATASET_CANARY,
    )
    _repository, _intent, capability = _issue_cleanup_capability(runtime)
    object.__setattr__(capability, "_dataset_id", "dataset-b")

    with pytest.raises(SyncStoreError, match="unauthorized|authority is invalid"):
        _execute_cleanup_layer(runtime, layer, capability)

    retained = runtime.store.get_envelope_by_server_cursor(second_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _SECOND_DATASET_CANARY)


@pytest.mark.parametrize(
    "mutation",
    [
        "user",
        "store",
        "database",
        "repository",
        "provenance",
        "authentication_tag",
        "profile",
        "old_generation",
        "purge_generation",
        "intent_id",
        "owner",
    ],
)
def test_forced_cleanup_capability_identity_tampering_is_rejected_by_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    _repository, intent, capability = _issue_cleanup_capability(runtime)

    class ForgedRepository:
        @staticmethod
        def _require_live_direct_purge_cleanup_claim(
            cleanup_intent: DirectPurgeCleanupIntent,
        ) -> None:
            return None

    if mutation == "user":
        attribute, value = "_user_id", "user-b"
    elif mutation == "store":
        attribute, value = "_store", object()
    elif mutation == "database":
        attribute, value = "_database", object()
    elif mutation == "repository":
        attribute, value = "_repository", ForgedRepository()
    elif mutation == "provenance":
        attribute, value = "_provenance", object()
    elif mutation == "authentication_tag":
        attribute, value = "_authentication_tag", b"other-tag"
    else:
        intent_changes = {
            "profile": {"profile_id": "other-profile"},
            "old_generation": {"old_generation_through": 1},
            "purge_generation": {"purge_generation": 2},
            "intent_id": {"intent_id": "other-intent"},
            "owner": {"owner_token": "other-owner"},
        }
        attribute, value = "_intent", replace(intent, **intent_changes[mutation])
    object.__setattr__(capability, attribute, value)

    with pytest.raises(SyncStoreError, match="unauthorized|authority is invalid"):
        _execute_cleanup_layer(runtime, "database", capability)

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


@pytest.mark.parametrize("layer", ["service", "store", "database"])
def test_cleanup_layers_reject_subclass_without_invoking_spoofed_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    validator_calls: list[str] = []

    class SpoofedCapability(_VerifiedDirectPurgeCleanupClaim):
        @property
        def dataset_id(self) -> str:
            return "dataset-a"

        @property
        def user_id(self) -> str:
            return "user-a"

        @property
        def profile_id(self) -> str:
            return runtime.manifest.profile_id

        @property
        def old_generation_through(self) -> int:
            return 0

        @property
        def purge_generation(self) -> int:
            return 1

        @staticmethod
        def _require_live_execution(*, store: object, database: object) -> None:
            validator_calls.append("store")

        @staticmethod
        def _require_database_execution(database: object) -> None:
            validator_calls.append("database")

    spoofed = object.__new__(SpoofedCapability)
    with pytest.raises(SyncStoreError, match="unauthorized|authority is invalid"):
        _execute_cleanup_layer(runtime, layer, spoofed)
    assert validator_calls == []

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


@pytest.mark.parametrize("claim_state", ["expired", "complete"])
@pytest.mark.parametrize("layer", ["service", "store", "database"])
def test_cleanup_layers_reject_capability_after_live_claim_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claim_state: str,
    layer: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    repository, intent, capability = _issue_cleanup_capability(runtime)
    if claim_state == "expired":
        with runtime.personal_db.transaction(immediate=True) as connection:
            connection.execute(
                """UPDATE personal_context_purge_cleanup_intents
                   SET claim_expires_at_ns = 0 WHERE intent_id = ?""",
                (intent.intent_id,),
            )
    else:
        repository.complete_direct_purge_cleanup(intent)

    with pytest.raises(SyncStoreError, match="unauthorized|authority is invalid"):
        _execute_cleanup_layer(runtime, layer, capability)

    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)


def test_cleanup_failure_is_restartable_but_generic_relay_and_scan_are_non_destructive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)

    def fail_cleanup(_intent: object) -> None:
        raise RuntimeError("simulated cleanup failure")

    runtime.canonical.set_after_commit_purge_cleanup(fail_cleanup)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"

    before = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert before is not None
    assert _matches_canary(before.payload_ciphertext, _AUTHORITY_CANARY)
    runtime.resume_relay(row_budget=10)
    runtime.store.scan_personal_context_authority(
        "dataset-a",
        after_server_cursor=0,
        limit=10,
        profile_id=runtime.manifest.profile_id,
        integrity_key_id=runtime.store.get_dataset("dataset-a").metadata[
            "personal_context"
        ]["integrity_key_id"],
        purge_generation=1,
    )
    after = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert after is not None
    assert _matches_canary(after.payload_ciphertext, _AUTHORITY_CANARY)

    restarted = PersonalContextService(
        PersonalContextRepository(PersonalizationDB.for_path(runtime.personal_db.db_path))
    )

    def cleanup(intent: DirectPurgeCleanupIntent) -> None:
        claim = restarted._repository.verify_direct_purge_cleanup_claim(
            intent,
            user_id="user-a",
            dataset_id="dataset-a",
            store=runtime.store,
            database=runtime.store.db,
        )
        runtime.service.shred_authorized_personal_context_history(claim)

    restarted.set_after_commit_purge_cleanup(cleanup)
    recovered = restarted.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert recovered.purge_generation == 1
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"


def test_restarted_endpoint_exact_direct_purge_retry_reclaims_expired_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _stage_retention_canaries(runtime)

    def fail_cleanup(_intent: DirectPurgeCleanupIntent) -> None:
        raise RuntimeError("cleanup unavailable")

    runtime.canonical.set_after_commit_purge_cleanup(fail_cleanup)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personal-context")
    app.dependency_overrides[get_personal_context_service] = lambda: runtime.canonical
    request = {
        "mode": "everywhere",
        "confirmation": "DELETE EVERYWHERE",
        "expected_purge_generation": 0,
    }

    with TestClient(app) as client:
        first = client.post("/api/v1/personal-context/purge", json=request)
        assert first.status_code == 200
        abandoned = runtime.canonical._repository.claim_direct_purge_cleanup(
            owner_token="abandoned-owner"
        )
        assert abandoned is not None
        with runtime.personal_db.transaction(immediate=True) as connection:
            connection.execute(
                """UPDATE personal_context_purge_cleanup_intents
                   SET claim_expires_at_ns = 0 WHERE intent_id = ?""",
                (abandoned.intent_id,),
            )

        restarted = PersonalContextService(
            PersonalContextRepository(
                PersonalizationDB.for_path(runtime.personal_db.db_path)
            )
        )

        def cleanup(intent: DirectPurgeCleanupIntent) -> None:
            claim = restarted._repository.verify_direct_purge_cleanup_claim(
                intent,
                user_id="user-a",
                dataset_id="dataset-a",
                store=runtime.store,
                database=runtime.store.db,
            )
            runtime.service.shred_authorized_personal_context_history(claim)

        restarted.set_after_commit_purge_cleanup(cleanup)
        app.dependency_overrides[get_personal_context_service] = lambda: restarted
        wrong_confirmation = client.post(
            "/api/v1/personal-context/purge",
            json={**request, "confirmation": "delete"},
        )
        assert wrong_confirmation.status_code == 422
        different_generation = client.post(
            "/api/v1/personal-context/purge",
            json={**request, "expected_purge_generation": 1},
        )
        assert different_generation.status_code == 409

        retried = client.post("/api/v1/personal-context/purge", json=request)

    assert retried.status_code == 200
    assert retried.json()["purge_generation"] == 1
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"


@pytest.mark.parametrize("failure", ["non_wal", "secure_delete_unavailable"])
def test_direct_purge_refuses_unverified_canonical_sqlite_retention_prerequisites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _stage_retention_canaries(runtime)
    _install_cleanup_callback(runtime)
    original_connect = runtime.personal_db._connect

    def restricted_connect() -> sqlite3.Connection:
        connection = original_connect()
        if failure == "non_wal":
            connection.execute("PRAGMA journal_mode=DELETE")
        else:
            connection.set_authorizer(
                lambda action, name, _argument, _database, _source: (
                    sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_PRAGMA
                    and str(name).lower() == "secure_delete"
                    else sqlite3.SQLITE_OK
                )
            )
        return connection

    monkeypatch.setattr(runtime.personal_db, "_connect", restricted_connect)
    with pytest.raises(ProfileIntegrityError, match="retention prerequisites"):
        runtime.canonical.purge_profile(
            mode="everywhere",
            confirmation="DELETE EVERYWHERE",
            expected_purge_generation=0,
        )

    assert runtime.canonical.get_manifest().purge_generation == 0
    assert _intent_rows(runtime.personal_db) == []


@pytest.mark.parametrize("failure", ["non_wal", "secure_delete_unavailable"])
def test_unverified_sync_retention_prerequisite_leaves_cleanup_pending_until_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    _install_cleanup_callback(runtime)
    connection = runtime.store.db.backend.get_pool().get_connection()
    if failure == "non_wal":
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        assert connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    else:
        connection.set_authorizer(
            lambda action, name, _argument, _database, _source: (
                sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_PRAGMA
                and str(name).lower() == "secure_delete"
                else sqlite3.SQLITE_OK
            )
        )

    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )

    assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"
    retained = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert retained is not None
    assert _matches_canary(retained.payload_ciphertext, _AUTHORITY_CANARY)

    if failure == "non_wal":
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    else:
        connection.set_authorizer(None)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"


def test_busy_wal_checkpoint_leaves_intent_pending_until_reader_releases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _stage_retention_canaries(runtime)
    _install_cleanup_callback(runtime)
    sync_path = Path(runtime.store.db.backend.config.sqlite_path)
    reader = sqlite3.connect(sync_path, isolation_level=None)
    reader.execute("PRAGMA journal_mode=WAL")
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM sync_envelopes").fetchone()
    try:
        runtime.canonical.purge_profile(
            mode="everywhere",
            confirmation="DELETE EVERYWHERE",
            expected_purge_generation=0,
        )
        assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"
    finally:
        reader.rollback()
        reader.close()

    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"


def test_restart_recovery_rewrites_main_database_freelist_residue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _stage_retention_canaries(runtime)
    sync_path = Path(runtime.store.db.backend.config.sqlite_path)

    def cleanup_then_leave_residue(intent: DirectPurgeCleanupIntent) -> None:
        claim = runtime.canonical._repository.verify_direct_purge_cleanup_claim(
            intent,
            user_id="user-a",
            dataset_id="dataset-a",
            store=runtime.store,
            database=runtime.store.db,
        )
        runtime.service.shred_authorized_personal_context_history(claim)
        connection = runtime.store.db.backend.get_pool().get_connection()
        connection.execute("PRAGMA secure_delete=OFF")
        runtime.store.store_key_record(
            SyncKeyRecordCreate(
                key_record_id="freelist-residue",
                dataset_id="dataset-a",
                user_id="user-a",
                device_id="device-a",
                key_purpose="personal_context_integrity",
                wrapped_key_blob=_FREELIST_CANARY * 8_192,
                kdf_metadata={"algorithm": "test"},
                encryption_policy="server_trusted_v1",
                key_epoch=3,
            )
        )
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with runtime.store.db.backend.transaction(connection) as transaction:
            runtime.store.db.execute(
                "DELETE FROM sync_key_records WHERE key_record_id = ?",
                ("freelist-residue",),
                connection=transaction,
            )
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("PRAGMA secure_delete=ON")
        raise RuntimeError("maintenance interrupted after logical deletion")

    runtime.canonical.set_after_commit_purge_cleanup(cleanup_then_leave_residue)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"
    assert _sqlite_artifacts_contain(sync_path, _FREELIST_CANARY)

    restarted = PersonalContextService(
        PersonalContextRepository(PersonalizationDB.for_path(runtime.personal_db.db_path))
    )

    def recover_cleanup(intent: DirectPurgeCleanupIntent) -> None:
        claim = restarted._repository.verify_direct_purge_cleanup_claim(
            intent,
            user_id="user-a",
            dataset_id="dataset-a",
            store=runtime.store,
            database=runtime.store.db,
        )
        runtime.service.shred_authorized_personal_context_history(claim)

    restarted.set_after_commit_purge_cleanup(recover_cleanup)
    restarted.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"
    assert runtime.store.db.backend.get_pool().get_connection().execute(
        "PRAGMA freelist_count"
    ).fetchone()[0] == 0
    assert not _sqlite_artifacts_contain(sync_path, _FREELIST_CANARY)


def test_core_cleanup_scrubs_matching_active_and_archived_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core orchestration verifies each dataset and includes archived profile history."""

    runtime = AuthorityHarness(tmp_path, monkeypatch)
    first_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    _enroll_matching_dataset(runtime, "dataset-b")
    second_cursor = _stage_dataset_canary(
        runtime, dataset_id="dataset-b", client_envelope_id="archived-cleanup",
        canary=_SECOND_DATASET_CANARY,
    )
    with runtime.store.db.backend.transaction() as connection:
        runtime.store.db.execute(
            "UPDATE sync_datasets SET archived_at = ? WHERE dataset_id = ?",
            ("2026-09-05T00:00:00Z", "dataset-b"), connection=connection,
        )
    repository, intent, _claim = _issue_cleanup_capability(runtime)
    cleanup = getattr(runtime.canonical, "cleanup_sync_history", None)
    assert callable(cleanup), "Core service must own cross-dataset cleanup"
    cleanup(intent, user_id="user-a", sync=runtime.service)
    for cursor in (first_cursor, second_cursor):
        envelope = runtime.store.get_envelope_by_server_cursor(cursor)
        assert envelope is not None and envelope.payload_ciphertext is None
    repository.release_direct_purge_cleanup(intent)


def test_core_cleanup_rejects_unverified_intent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving orchestration into core never bypasses the repository capability check."""

    runtime = AuthorityHarness(tmp_path, monkeypatch)
    cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    _repository, intent, _claim = _issue_cleanup_capability(runtime)
    cleanup = getattr(runtime.canonical, "cleanup_sync_history", None)
    assert callable(cleanup), "Core service must own cross-dataset cleanup"
    with pytest.raises(PermissionError, match="claim is not live"):
        cleanup(replace(intent, owner_token="forged-owner"), user_id="user-a", sync=runtime.service)
    envelope = runtime.store.get_envelope_by_server_cursor(cursor)
    assert envelope is not None and envelope.payload_ciphertext is not None


def test_checkpoint_failure_uses_domain_error_and_retains_retry_debt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incomplete canonical checkpoint releases ownership for a later purge retry."""

    runtime = AuthorityHarness(tmp_path, monkeypatch)
    _install_cleanup_callback(runtime)
    repository = runtime.canonical._repository
    original = repository.release_direct_purge_cleanup
    errors: list[BaseException | None] = []

    def release(intent: DirectPurgeCleanupIntent) -> None:
        """Observe the failure classification while preserving actual lease release."""

        errors.append(sys.exception())
        original(intent)

    monkeypatch.setattr(repository, "release_direct_purge_cleanup", release)
    monkeypatch.setattr(repository, "checkpoint_direct_purge_storage", lambda: False)
    runtime.canonical.purge_profile(
        mode="everywhere", confirmation="DELETE EVERYWHERE", expected_purge_generation=0,
    )
    assert len(errors) == 1 and isinstance(errors[0], PersonalContextError)
    assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"


def test_partial_multi_dataset_cleanup_is_retry_safe_and_converges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    first_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    original_dataset = runtime.store.get_dataset("dataset-a")
    runtime.store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id="dataset-b",
            owner_user_id="user-a",
            encryption_policy="server_trusted_v1",
            domains=list(original_dataset.domains),
            metadata={
                "personal_context": {
                    **original_dataset.metadata["personal_context"],
                    "profile_id": runtime.manifest.profile_id,
                    "purge_generation": 0,
                }
            },
        )
    )
    second_cursor = _stage_dataset_canary(
        runtime,
        dataset_id="dataset-b",
        client_envelope_id="second-dataset-old-envelope",
        canary=_SECOND_DATASET_CANARY,
    )
    fail_after_first = True

    def cleanup(intent: DirectPurgeCleanupIntent) -> None:
        nonlocal fail_after_first
        for dataset_id in ("dataset-a", "dataset-b"):
            claim = runtime.canonical._repository.verify_direct_purge_cleanup_claim(
                intent,
                user_id="user-a",
                dataset_id=dataset_id,
                store=runtime.store,
                database=runtime.store.db,
            )
            runtime.service.shred_authorized_personal_context_history(claim)
            if fail_after_first:
                fail_after_first = False
                raise RuntimeError("second dataset unavailable")

    runtime.canonical.set_after_commit_purge_cleanup(cleanup)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "pending"
    first = runtime.store.get_envelope_by_server_cursor(first_cursor)
    second = runtime.store.get_envelope_by_server_cursor(second_cursor)
    assert first is not None and first.payload_ciphertext is None
    assert second is not None
    assert _matches_canary(second.payload_ciphertext, _SECOND_DATASET_CANARY)

    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"
    second = runtime.store.get_envelope_by_server_cursor(second_cursor)
    assert second is not None and second.payload_ciphertext is None


def test_authorized_cleanup_scrubs_old_material_and_preserves_unrelated_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, ingress_cursor, source_before = _stage_retention_canaries(runtime)
    keys = runtime.canonical._repository.key_material_for_test(runtime.manifest.profile_id)
    runtime.store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id="dataset-b",
            owner_user_id="user-a",
            encryption_policy="server_trusted_v1",
            domains=list(runtime.store.get_dataset("dataset-a").domains),
            metadata={
                "personal_context": {
                    "profile_id": "other-profile",
                    "integrity_key_id": "other-key",
                    "purge_generation": 0,
                    "ongoing_sync_version": 1,
                }
            },
        )
    )
    with runtime.store.db.backend.transaction() as connection:
        runtime.store.db.execute(
            """INSERT INTO sync_envelopes(
                   dataset_id, domain, entity_id, operation, client_envelope_id,
                   server_timestamp, payload_json, payload_clear_json,
                   routing_metadata_json, encryption_metadata_json,
                   adapter_version, status, apply_status
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "dataset-a",
                "notes.note",
                "unrelated-note",
                "upsert",
                "unrelated-note-envelope",
                "2026-09-04T00:00:00Z",
                '{"body":"unchanged"}',
                '{"body":"unchanged"}',
                "{}",
                "{}",
                1,
                "accepted",
                "applied",
            ),
            connection=connection,
        )
        unrelated_before = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("unrelated-note-envelope",),
            connection=connection,
        ).rows[0]
        runtime.store.db.execute(
            """INSERT INTO sync_envelopes(
                   dataset_id, domain, entity_id, operation, client_envelope_id,
                   server_timestamp, payload_json, payload_clear_json,
                   routing_metadata_json, encryption_metadata_json,
                   adapter_version, status, apply_status
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "dataset-a",
                "personal_context.record",
                "current-record",
                "upsert",
                "current-generation-envelope",
                "2026-09-04T00:00:01Z",
                '{"body":"current"}',
                '{"body":"current"}',
                json.dumps(
                    {
                        "profile_id": runtime.manifest.profile_id,
                        "purge_generation": 1,
                    }
                ),
                "{}",
                1,
                "accepted",
                "applied",
            ),
            connection=connection,
        )
        runtime.store.db.execute(
            """INSERT INTO sync_envelopes(
                   dataset_id, domain, entity_id, operation, client_envelope_id,
                   server_timestamp, payload_json, payload_clear_json,
                   routing_metadata_json, encryption_metadata_json,
                   adapter_version, status, apply_status
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "dataset-b",
                "personal_context.record",
                "other-profile-record",
                "upsert",
                "other-profile-envelope",
                "2026-09-04T00:00:02Z",
                '{"body":"other"}',
                '{"body":"other"}',
                '{"profile_id":"other-profile","purge_generation":0}',
                "{}",
                1,
                "accepted",
                "applied",
            ),
            connection=connection,
        )
        current_before = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("current-generation-envelope",),
            connection=connection,
        ).rows[0]
        other_profile_before = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("other-profile-envelope",),
            connection=connection,
        ).rows[0]

    with runtime.personal_db.transaction() as connection:
        connection.execute(
            """
            INSERT INTO personal_context_ingress_receipts(
                dataset_id, device_id, client_envelope_id,
                canonical_payload_digest, purge_generation, wire_entity_version,
                resulting_object_id, resulting_version_id,
                resulting_manifest_revision, resulting_manifest_version_id,
                publication_batch_id, profile_publication_sequence,
                receipt_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "unrelated-dataset",
                "unrelated-device",
                "unrelated-ingress",
                "unrelated-digest",
                0,
                "unrelated-wire-version",
                "unrelated-object",
                "unrelated-version",
                1,
                "unrelated-manifest-version",
                "unrelated-batch",
                1,
                "unrelated-receipt",
                "2026-09-04T00:00:00Z",
            ),
        )
        unrelated_receipt_before = connection.execute(
            """SELECT * FROM personal_context_ingress_receipts
               WHERE receipt_id = ?""",
            ("unrelated-receipt",),
        ).fetchone()

    _install_cleanup_callback(runtime)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )

    assert _intent_rows(runtime.personal_db)[0]["state"] == "complete"
    for cursor in (authority_cursor, ingress_cursor):
        stored = runtime.store.get_envelope_by_server_cursor(cursor)
        assert stored is not None
        assert stored.payload_ciphertext is None
        assert stored.payload == {}
        assert stored.encryption_metadata == {}
        assert stored.routing_metadata == {
            "profile_id": runtime.manifest.profile_id,
            "purge_generation": 0,
            "retention_state": "shredded",
        }
    conflict = runtime.store.get_conflict("old-personal-context-conflict")
    assert conflict is not None and conflict.status == "superseded"
    assert conflict.metadata == {}
    assert runtime.store.list_key_records(
        "dataset-a",
        user_id="user-a",
        key_purpose="personal_context_integrity",
    ) == []
    receipt = runtime.store.get_personal_context_ingress_receipt(ingress_cursor)
    assert receipt is not None and receipt["canonical_payload_digest"] == "shredded"
    with runtime.personal_db.transaction() as connection:
        source_after = connection.execute(
            """SELECT * FROM personal_context_publication_rows
               WHERE profile_id = ? AND profile_publication_sequence = ?
                 AND batch_ordinal = ?""",
            (
                source_before["profile_id"],
                source_before["profile_publication_sequence"],
                source_before["batch_ordinal"],
            ),
        ).fetchone()
        old_canonical_receipt = connection.execute(
            """SELECT * FROM personal_context_ingress_receipts
               WHERE receipt_id = ?""",
            ("canonical-old-receipt",),
        ).fetchone()
        unrelated_receipt_after = connection.execute(
            """SELECT * FROM personal_context_ingress_receipts
               WHERE receipt_id = ?""",
            ("unrelated-receipt",),
        ).fetchone()
    assert old_canonical_receipt is None
    assert unrelated_receipt_after == unrelated_receipt_before
    with pytest.raises(EnvelopeAuthenticationError):
        PersonalContextPublicationJournal(keys).decrypt_row(source_after)

    with runtime.store.db.backend.transaction() as connection:
        unrelated_after = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("unrelated-note-envelope",),
            connection=connection,
        ).rows[0]
        current_after = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("current-generation-envelope",),
            connection=connection,
        ).rows[0]
        other_profile_after = runtime.store.db.execute(
            "SELECT * FROM sync_envelopes WHERE client_envelope_id = ?",
            ("other-profile-envelope",),
            connection=connection,
        ).rows[0]
    assert unrelated_after == unrelated_before
    assert current_after == current_before
    assert other_profile_after == other_profile_before
    state = runtime.store.get_dataset("dataset-a").metadata["personal_context"]
    assert state["purge_generation"] == 1
    assert state["ongoing_sync_version"] == 1

    sync_path = Path(runtime.store.db.backend.config.sqlite_path)
    personalization_path = Path(runtime.personal_db.db_path)
    artifact_bytes = b"".join(
        path.read_bytes()
        for path in (
            sync_path,
            Path(f"{sync_path}-wal"),
            Path(f"{sync_path}-shm"),
            personalization_path,
            Path(f"{personalization_path}-wal"),
            Path(f"{personalization_path}-shm"),
        )
        if path.exists()
    )
    assert not any(
        token.encode("utf-8") in artifact_bytes
        for token in (
            _AUTHORITY_CANARY,
            _INGRESS_CANARY,
            _CONFLICT_CANARY,
            _KEY_CANARY,
            _ORPHAN_CANARY,
            _RECEIPT_CANARY,
            _CANONICAL_RECEIPT_CANARY,
            _SOURCE_CANARY,
        )
    )


def test_cleanup_is_idempotent_and_rejects_wrong_profile_or_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    authority_cursor, _ingress_cursor, _source = _stage_retention_canaries(runtime)
    _install_cleanup_callback(runtime)
    runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    intent = runtime.canonical._repository.claim_direct_purge_cleanup(
        owner_token="replay-owner"
    )
    assert intent is None

    completed = runtime.canonical._repository.completed_direct_purge_cleanup(
        runtime.manifest.profile_id,
        purge_generation=1,
    )
    assert completed is not None
    first = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    repeated = runtime.canonical.purge_profile(
        mode="everywhere",
        confirmation="DELETE EVERYWHERE",
        expected_purge_generation=0,
    )
    second = runtime.store.get_envelope_by_server_cursor(authority_cursor)
    assert repeated.purge_generation == 1
    assert first == second
    with pytest.raises(SyncStoreError, match="unauthorized"):
        runtime.service.shred_authorized_personal_context_history(completed)

    wrong = completed.__class__(
        intent_id=completed.intent_id,
        profile_id="other-profile",
        old_generation_through=completed.old_generation_through,
        purge_generation=completed.purge_generation,
        state=completed.state,
        owner_token=completed.owner_token,
    )
    with pytest.raises(SyncStoreError):
        runtime.service.shred_authorized_personal_context_history(wrong)

    sync_db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    assert SyncV2Store(sync_db).get_dataset("dataset-a").metadata[
        "personal_context"
    ]["purge_generation"] == 1


def test_bootstrap_releases_completed_signed_purge_fence_after_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = AuthorityHarness(tmp_path, monkeypatch)
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    manifest = runtime.canonical.get_manifest()
    runtime.service.register_device(
        user_id="user-a",
        device_id="signer",
        display_name="signer",
        client_type="chatbook",
        capabilities={
            "supported_adapter_versions": {"personal_context.purge": [1]},
            "personal_context_wrapping_public_key": public_key,
            "personal_context_signed_purge_ack_version": 1,
        },
    )
    runtime.store.complete_personal_context_link_receipt(
        user_id="user-a",
        dataset_id="dataset-a",
        device_id="signer",
        profile_id=manifest.profile_id,
        integrity_key_id=runtime.integrity_key_id,
        purge_generation=0,
        bootstrap_cursor="fixture-cursor",
    )
    runtime.store.store_key_record(
        SyncKeyRecordCreate(
            key_record_id="bootstrap-key-signer",
            user_id="user-a",
            dataset_id="dataset-a",
            device_id="signer",
            key_purpose="personal_context_integrity",
            wrapped_key_blob="test-wrapped-key",
            encryption_policy="device_wrapped_v1",
            wrapped_for="device",
            rewrap_status="complete",
            kdf_metadata={
                "bootstrap_cursor": "fixture-cursor",
                "integrity_key_id": runtime.integrity_key_id,
                "wrapping_key_fingerprint": purge_signing_key_fingerprint(public_key),
            },
        )
    )
    _drain(runtime)
    identity = PurgeRequestIdentity(
        dataset_id="dataset-a",
        device_id="signer",
        request_id="signed-purge-crash",
        expected_purge_generation=0,
        expected_manifest_version=manifest.current_version_id,
        idempotency_key="signed-purge-crash-key",
    )
    signature = "rsa-pss-sha256:" + base64.urlsafe_b64encode(
        private_key.sign(
            purge_signature_message(identity),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )
    ).decode()
    receipt = runtime.service.purge_personal_context_everywhere(
        user_id="user-a", identity=identity, signature=signature,
    )
    assert receipt.state == "barrier_pending"
    _drain(runtime)
    # Commit only the revocation so owner retry completes cleanup, then simulate crash
    # right between canonical cleanup settlement and Sync fence release.
    runtime.store.revoke_device(user_id="user-a", device_id="signer", revoke_key_records=True)
    with monkeypatch.context() as crash_scope:
        def fail_release(**_kwargs):
            raise RuntimeError("simulated crash before Sync fence release")

        crash_scope.setattr(
            runtime.store.db, "_release_completed_signed_personal_context_fence", fail_release
        )
        with pytest.raises(RuntimeError, match="simulated crash"):
            runtime.service.purge_personal_context_everywhere(
                user_id="user-a", identity=identity, signature=signature,
            )

    signed = runtime.canonical.current_signed_purge_barrier(
        manifest.profile_id, purge_generation=1
    )
    assert signed is not None and signed.cleanup_completed is True
    fence = runtime.store.get_dataset("dataset-a").metadata["personal_context"]["signed_purge_fence"]
    assert fence["history_shredded"] is False

    # A brand new device should now be able to bootstrap because cleanup already completed.
    new_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    new_pub = new_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    runtime.service.register_device(
        user_id="user-a",
        device_id="recovered-device",
        display_name="recovered",
        client_type="chatbook",
        capabilities={
            "supported_adapter_versions": {
                "personal_context.scope": [1],
                "personal_context.record": [1],
                "personal_context.proposal": [1],
                "personal_context.manifest": [1],
                "personal_context.purge": [1],
            },
            "personal_context_wrapping_public_key": new_pub,
            "personal_context_signed_purge_ack_version": 1,
        },
    )
    manager = runtime.service._profile_manager()
    monkeypatch.setattr(
        manager,
        "capabilities_factory",
        lambda: SimpleNamespace(
            personal_context=SimpleNamespace(available=True, min_schema_version=1, max_schema_version=1),
        ),
    )
    monkeypatch.setattr(runtime.service, "_personal_context_domains_ready", lambda: True)
    monkeypatch.setattr(
        runtime.service,
        "personal_context_key_fingerprint",
        lambda *, device: purge_signing_key_fingerprint(new_pub),
    )
    monkeypatch.setattr(
        runtime.service,
        "personal_context_key_wrapper",
        lambda *, device, integrity_key, integrity_key_id: "wrapped-recovered-key",
    )
    monkeypatch.setattr(
        runtime.service,
        "_pull_token_secret",
        lambda: b"test-pull-token-secret-32-bytes!",
    )
    bootstrapped = manager.bootstrap_personal_context(
        user_id="user-a",
        device_id="recovered-device",
        authority_id=runtime.service.personal_context_authority_id,
    )
    assert bootstrapped.purge_generation == 1
    rebound = runtime.store.get_dataset("dataset-a").metadata["personal_context"]
    assert rebound["purge_generation"] == 1
    assert "signed_purge_fence" not in rebound


def test_purge_personal_context_everywhere_translates_cleanup_personal_context_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.exceptions import PersonalContextError

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    assert purge.submit().state == "barrier_pending"

    def raise_pc_error(*_args, **_kwargs):
        raise PersonalContextError("checkpoint busy")

    # Cleanup starts only once every device has acknowledged, so let the signer do that first.
    with monkeypatch.context() as scoped:
        scoped.setattr(purge.runtime.canonical, "finish_signed_purge_cleanup", raise_pc_error)
        with pytest.raises(SyncStoreError, match="personal_context_purge_retention_pending"):
            purge.acknowledge("signer")
        with pytest.raises(SyncStoreError, match="personal_context_purge_retention_pending"):
            purge.submit()
    assert purge.history_is_readable()

    assert purge.submit().state == "acknowledged"
    assert not purge.history_is_readable()


class _SignedPurge:
    """Two reviewed replicas around one signed delete-everywhere request."""

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: tuple[str, ...] = ("signer", "second"),
    ) -> None:
        self.runtime = runtime = AuthorityHarness(tmp_path, monkeypatch)
        runtime.service.personal_context_relay = PersonalContextRelay(
            publications=runtime.publications,
            stage_authority=runtime.service.stage_personal_context_authority,
            finalize_authority=runtime.service.finalize_personal_context_authority,
            cancel_authority=runtime.service.cancel_personal_context_authority,
        )
        self.manifest = manifest = runtime.canonical.get_manifest()
        self.keys = {}
        for device_id in devices:
            key = self.keys[device_id] = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            public_key = key.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            ).decode()
            runtime.service.register_device(
                user_id="user-a", device_id=device_id, display_name=device_id, client_type="chatbook",
                capabilities={
                    "supported_adapter_versions": {"personal_context.purge": [1]},
                    "personal_context_wrapping_public_key": public_key,
                    "personal_context_signed_purge_ack_version": 1,
                },
            )
            runtime.store.complete_personal_context_link_receipt(
                user_id="user-a", dataset_id="dataset-a", device_id=device_id,
                profile_id=manifest.profile_id, integrity_key_id=runtime.integrity_key_id,
                purge_generation=0, bootstrap_cursor="fixture-cursor",
            )
            runtime.store.store_key_record(SyncKeyRecordCreate(
                key_record_id=f"bootstrap-key-{device_id}",
                user_id="user-a", dataset_id="dataset-a", device_id=device_id,
                key_purpose="personal_context_integrity", wrapped_key_blob="test-wrapped-key",
                encryption_policy="device_wrapped_v1", wrapped_for="device", rewrap_status="complete",
                kdf_metadata={
                    "bootstrap_cursor": "fixture-cursor",
                    "integrity_key_id": runtime.integrity_key_id,
                    "wrapping_key_fingerprint": purge_signing_key_fingerprint(public_key),
                },
            ))
        _drain(runtime)
        original = runtime.store.get_current_head("dataset-a", "personal_context.manifest", manifest.profile_id)
        assert original is not None
        self.original_envelope_id = original.client_envelope_id
        self.identity = PurgeRequestIdentity(
            dataset_id="dataset-a", device_id="signer", request_id="signed-purge",
            expected_purge_generation=0, expected_manifest_version=manifest.current_version_id,
            idempotency_key="signed-purge-owner-intent",
        )
        self.signature = self._sign("signer", purge_signature_message(self.identity))

    def _sign(self, device_id: str, message: bytes) -> str:
        return "rsa-pss-sha256:" + base64.urlsafe_b64encode(self.keys[device_id].sign(
            message, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256(),
        )).decode()

    def submit(self):
        return self.runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=self.identity, signature=self.signature,
        )

    def acknowledge(self, device_id: str) -> None:
        scope = {"user_id": "user-a", "dataset_id": "dataset-a", "device_id": device_id}
        for _attempt in range(50):
            try:
                [barrier] = self.runtime.service.pull(**scope, domains=["personal_context.purge"]).envelopes
                break
            except SyncStoreError as exc:
                if str(exc) != "personal_context_purge_barrier_unavailable":
                    raise
        else:
            pytest.fail("The signed barrier was not delivered.")
        ack = SyncDeviceDomainAckCreate(
            dataset_id="dataset-a", device_id=device_id, domain="personal_context.purge",
            through_server_sequence=barrier.server_cursor,
            applied_at="2026-09-03T12:00:00+00:00", idempotency_key=f"ack-{device_id}",
        )
        self.runtime.service.acknowledge_device_state(
            **scope, domain_acks=[ack],
            purge_signature=self._sign(device_id, purge_ack_signature_message(
                dataset_id=ack.dataset_id, device_id=device_id,
                client_envelope_id=barrier.client_envelope_id, server_cursor=ack.through_server_sequence,
                idempotency_key=ack.idempotency_key, applied_at=ack.applied_at,
            )),
        )

    def history_is_readable(self) -> bool:
        retained = self.runtime.store.get_envelope_by_client_id("dataset-a", self.original_envelope_id)
        return bool(retained is not None and retained.payload_ciphertext)

    def fence_released(self) -> bool:
        state = self.runtime.store.get_dataset("dataset-a").metadata["personal_context"]
        return state["signed_purge_fence"]["history_shredded"] is True


@pytest.mark.parametrize("survivor", ["acknowledged", "revoked-first"])
def test_revoking_the_last_unacknowledged_device_finishes_the_signed_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, survivor: str,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch)
    assert purge.submit().state == "barrier_pending"
    _drain(purge.runtime)
    if survivor == "acknowledged":
        purge.acknowledge("second")
    else:
        purge.runtime.service.revoke_device(user_id="user-a", device_id="second", revoke_key_records=True)
    assert purge.history_is_readable()

    revoked = purge.runtime.service.revoke_device(user_id="user-a", device_id="signer", revoke_key_records=True)

    assert revoked.status == "revoked"
    assert not purge.history_is_readable()
    assert purge.fence_released()


def test_revoking_one_device_keeps_history_until_the_other_acknowledges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch)
    purge.submit()

    purge.runtime.service.revoke_device(user_id="user-a", device_id="signer")

    assert purge.history_is_readable()
    assert not purge.fence_released()
    purge.acknowledge("second")
    assert not purge.history_is_readable()


def test_device_revocation_survives_a_failed_purge_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    purge.submit()
    _drain(purge.runtime)
    with monkeypatch.context() as scoped:
        def fail(_claim: object) -> object:
            raise SyncStoreError("Personal Context cleanup WAL checkpoint is incomplete")

        scoped.setattr(purge.runtime.service, "shred_authorized_personal_context_history", fail)
        revoked = purge.runtime.service.revoke_device(user_id="user-a", device_id="signer")
    assert revoked.status == "revoked"
    assert purge.history_is_readable()

    assert purge.submit().state == "acknowledged"
    assert not purge.history_is_readable()


@pytest.mark.parametrize("expected_generation", [0, 1])
def test_typed_confirmation_resumes_a_pending_signed_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected_generation: int,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch)
    runtime = purge.runtime
    runtime.canonical.set_signed_purge_resume(
        lambda: runtime.service.resume_signed_personal_context_purge(user_id="user-a")
    )
    purge.submit()
    purge.acknowledge("second")

    def confirm():
        return runtime.canonical.purge_profile(
            mode="everywhere", confirmation="DELETE EVERYWHERE",
            expected_purge_generation=expected_generation,
        )

    # A device that still owes its acknowledgment keeps the purge pending.
    with pytest.raises(ProfileUnsupportedOperationError, match="profile_purge_pending"):
        confirm()
    assert purge.history_is_readable()

    # Revocation committed, but the process died before it could finish the cleanup.
    runtime.store.revoke_device(user_id="user-a", device_id="signer")
    assert confirm().purge_generation == 1
    assert not purge.history_is_readable()
    assert purge.fence_released()


def test_authenticated_service_can_resume_a_signed_purge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import personal_context_deps
    from tldw_Server_API.app.core.Sync.v2 import factory

    resumed: list[str] = []
    monkeypatch.setattr(factory, "sync_v2_service_for_user", lambda user_id: SimpleNamespace(
        resume_signed_personal_context_purge=lambda *, user_id: resumed.append(user_id) or True,
    ))
    service = personal_context_deps.personal_context_service_for_user(
        "user-a", database=PersonalizationDB(str(tmp_path / "personalization.db")),
    )

    assert service._resume_signed_purge is not None and service._resume_signed_purge() is True
    assert resumed == ["user-a"]


def test_active_relay_lease_is_a_retryable_signed_purge_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch)
    with (
        purge.runtime.publications.profile_lease(purge.manifest.profile_id),
        pytest.raises(SyncStoreError) as refused,
    ):
        purge.submit()
    assert str(refused.value) == "personal_context_purge_relay_active"
    assert purge.runtime.canonical.get_manifest() == purge.manifest
    response = _safe_sync_v2_http_error(refused.value)
    assert (response.status_code, response.detail) == (
        503, {"code": "personal_context_purge_relay_active", "retryable": True},
    )

    assert purge.submit().state == "barrier_pending"


@pytest.mark.parametrize("trigger", ["acknowledgment", "replay"])
def test_open_sync_reader_makes_signed_purge_cleanup_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    purge.submit()
    _drain(purge.runtime)
    reader = sqlite3.connect(tmp_path / "sync.db")
    try:
        if trigger == "replay":
            # Relay the barrier, then remove the only replica without finishing the cleanup.
            purge.runtime.service.pull(
                user_id="user-a", dataset_id="dataset-a", device_id="signer", domains=["personal_context.purge"],
            )
            purge.runtime.store.revoke_device(user_id="user-a", device_id="signer")
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM sync_envelopes").fetchone()
            with pytest.raises(SyncStoreError) as refused:
                purge.submit()
        else:
            shred = purge.runtime.service.shred_authorized_personal_context_history

            def shred_with_open_reader(claim: object) -> object:
                reader.execute("BEGIN")
                reader.execute("SELECT count(*) FROM sync_envelopes").fetchone()
                return shred(claim)

            with monkeypatch.context() as scoped:
                scoped.setattr(
                    purge.runtime.service, "shred_authorized_personal_context_history", shred_with_open_reader,
                )
                with pytest.raises(SyncStoreError) as refused:
                    purge.acknowledge("signer")
    finally:
        reader.rollback()
        reader.close()
    assert str(refused.value) == "personal_context_purge_retention_pending"
    response = _safe_sync_v2_http_error(refused.value)
    assert (response.status_code, response.detail["retryable"]) == (503, True)

    assert purge.submit().state == "acknowledged"
    assert not purge.history_is_readable()


def test_linked_device_with_an_old_generation_is_told_its_request_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch)
    purge.submit()
    late = replace(purge.identity, device_id="second", request_id="late", idempotency_key="late-intent")

    with pytest.raises(SyncStoreError, match="^personal_context_purge_generation_stale$"):
        purge.runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=late,
            signature=purge._sign("second", purge_signature_message(late)),
        )
    with pytest.raises(SyncStoreError, match="^personal_context_purge_generation_stale$"):
        purge.runtime.service.purge_personal_context_everywhere(
            user_id="user-a", identity=purge.identity,
            signature=purge._sign("signer", purge_signature_message(purge.identity)),
        )


def test_completed_signed_purge_does_not_pin_its_barrier_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The relay may retire the old barrier row, and an exact replay stays answerable."""

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    purge.submit()
    purge.acknowledge("signer")
    with purge.runtime.personal_db.transaction() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        deleted = connection.execute(
            "DELETE FROM personal_context_publication_rows WHERE role = 'purge_barrier'"
        )
        assert deleted.rowcount == 1

    assert purge.submit().state == "acknowledged"


def test_revocation_finishes_a_purge_behind_a_long_publication_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One bounded relay pass retires at most 100 old rows, so revocation must keep going."""

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    monkeypatch.setattr(runtime.canonical, "_workspace_access", lambda _workspace_id: True)
    for index in range(55):
        runtime.canonical.create_workspace_scope(f"workspace-{index}", f"label {index}")
    _drain(runtime)
    with runtime.personal_db.transaction() as connection:
        assert connection.execute(
            "SELECT count(*) FROM personal_context_publication_rows"
        ).fetchone()[0] > 100
    purge.identity = replace(
        purge.identity, expected_manifest_version=runtime.canonical.get_manifest().current_version_id,
    )
    purge.signature = purge._sign("signer", purge_signature_message(purge.identity))
    monkeypatch.setattr(sync_service_module, "_SIGNED_PURGE_RESUME_SECONDS", 60)
    assert purge.submit().state == "barrier_pending"

    runtime.service.revoke_device(user_id="user-a", device_id="signer")

    assert not purge.history_is_readable()
    assert purge.fence_released()


@pytest.mark.parametrize("trigger", ["revocation", "replay"])
def test_signed_purge_finishes_when_each_relay_step_is_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str,
) -> None:
    """On an overloaded host a 100 ms pass ends before its first row, so repeating it never progresses."""

    purge = _SignedPurge(tmp_path, monkeypatch)
    runtime = purge.runtime
    now = 0

    def slow_clock() -> int:
        nonlocal now
        now += 60_000_000  # Every look at the clock costs 60 ms.
        return now

    monkeypatch.setattr(sync_service_module, "monotonic_ns", slow_clock)
    monkeypatch.setattr(sync_service_module, "_SIGNED_PURGE_RESUME_SECONDS", 60)
    assert purge.submit().state == "barrier_pending"
    runtime.service.revoke_device(user_id="user-a", device_id="second")
    assert purge.history_is_readable()

    if trigger == "revocation":
        runtime.service.revoke_device(user_id="user-a", device_id="signer")
    else:
        runtime.store.revoke_device(user_id="user-a", device_id="signer")
        assert purge.submit().state == "acknowledged"

    assert not purge.history_is_readable()
    assert purge.fence_released()


def test_revocation_retries_a_barrier_that_was_staged_but_not_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    monkeypatch.setattr(sync_service_module, "_SIGNED_PURGE_RESUME_SECONDS", 60)
    relay = runtime.service.personal_context_relay
    finalize = relay.finalize_authority
    failures = 1_000

    def fail_the_barrier(row: object, *args: object) -> object:
        nonlocal failures
        if row.role == "purge_barrier" and failures:
            failures -= 1
            raise RuntimeError("synthetic finalize failure")
        return finalize(row, *args)

    monkeypatch.setattr(relay, "finalize_authority", fail_the_barrier)
    assert purge.submit().state == "barrier_pending"
    failures = 1

    runtime.service.revoke_device(user_id="user-a", device_id="signer")

    assert failures == 0
    assert not purge.history_is_readable()
    assert purge.fence_released()


def test_retiring_old_rows_keeps_the_relay_lease_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow run of old rows may outlast the one-second lease it started with."""

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    with monkeypatch.context() as scoped:
        scoped.setattr(
            runtime.service, "_coordinate_personal_context_recovery",
            lambda **_kwargs: SimpleNamespace(relay=None),
        )
        assert purge.submit().state == "barrier_pending"
    retire = runtime.publications.retire_terminal_stage_identity
    now = time.time_ns()
    retired = 0

    def retire_slowly(*args: object, **kwargs: object) -> None:
        nonlocal now, retired
        now += 600_000_000
        retire(*args, **kwargs)
        retired += 1

    monkeypatch.setattr(publication_module, "time", SimpleNamespace(time_ns=lambda: now))
    monkeypatch.setattr(runtime.publications, "retire_terminal_stage_identity", retire_slowly)

    result = runtime.service.personal_context_relay.relay_profile(
        user_id="user-a", profile_id=purge.manifest.profile_id, dataset_id="dataset-a",
        after_server_cursor=None, wall_time_ms=60_000,
    )

    assert retired > 1
    assert result.continuation == "complete"


@pytest.mark.parametrize("trigger", ["acknowledgment", "replay", "confirmation"])
def test_sync_writer_makes_signed_purge_cleanup_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    purge.submit()
    _drain(runtime)
    if trigger != "acknowledgment":
        runtime.store.revoke_device(user_id="user-a", device_id="signer")
    writer = sqlite3.connect(tmp_path / "sync.db", isolation_level=None)
    shred = runtime.service.shred_authorized_personal_context_history

    def shred_behind_a_writer(claim: object) -> object:
        runtime.store.db.backend.get_pool().get_connection().execute("PRAGMA busy_timeout = 100")
        writer.execute("BEGIN IMMEDIATE")
        return shred(claim)

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(runtime.service, "shred_authorized_personal_context_history", shred_behind_a_writer)
            with pytest.raises(SyncStoreError, match="^personal_context_purge_retention_pending$"):
                if trigger == "acknowledgment":
                    purge.acknowledge("signer")
                elif trigger == "replay":
                    purge.submit()
                else:
                    runtime.service.resume_signed_personal_context_purge(user_id="user-a")
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    assert purge.submit().state == "acknowledged"
    assert not purge.history_is_readable()


@pytest.mark.parametrize("trigger", ["request", "acknowledgment", "replay"])
def test_signed_purge_behind_an_earlier_sync_writer_is_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    if trigger != "request":
        purge.submit()
        _drain(runtime)
    writer = sqlite3.connect(tmp_path / "sync.db", isolation_level=None)
    acknowledge = runtime.service.acknowledge_device_state

    def hold_the_lock() -> None:
        runtime.store.db.backend.get_pool().get_connection().execute("PRAGMA busy_timeout = 100")
        writer.execute("BEGIN IMMEDIATE")

    def acknowledge_behind_a_writer(**kwargs):
        hold_the_lock()
        return acknowledge(**kwargs)

    try:
        with monkeypatch.context() as scoped, pytest.raises(
            SyncStoreError, match="^personal_context_purge_retention_pending$",
        ):
            if trigger == "acknowledgment":
                scoped.setattr(runtime.service, "acknowledge_device_state", acknowledge_behind_a_writer)
                purge.acknowledge("signer")
            else:
                hold_the_lock()
                purge.submit()
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    assert purge.history_is_readable()
    purge.submit()
    purge.acknowledge("signer")
    assert not purge.history_is_readable()


@pytest.mark.parametrize("continuation", ["personal_context_relay_pending", "relay_poisoned"])
@pytest.mark.parametrize("trigger", ["resume", "replay"])
def test_resume_reports_an_unrelayed_barrier_only_when_no_device_blocks_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, continuation: str, trigger: str,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    service = purge.runtime.service
    passes: list[None] = []

    def relay_nothing(**_kwargs):
        passes.append(None)
        return SimpleNamespace(relay=SimpleNamespace(continuation=continuation))

    def finished() -> bool:
        if trigger == "replay":
            return purge.submit().state == "acknowledged"
        return service.resume_signed_personal_context_purge(user_id="user-a")

    with monkeypatch.context() as scoped:
        scoped.setattr(service, "_coordinate_personal_context_recovery", relay_nothing)
        purge.submit()
        passes.clear()
        assert finished() is False
        assert len(passes) == 1

        scoped.setattr(sync_service_module, "_SIGNED_PURGE_RESUME_SECONDS", 0.05)
        assert service.revoke_device(user_id="user-a", device_id="signer").status == "revoked"
        with pytest.raises(SyncStoreError, match="^personal_context_purge_retention_pending$"):
            finished()
    assert purge.history_is_readable()

    assert finished() is True
    assert not purge.history_is_readable()


def test_notes_recovery_pause_holds_the_relay_without_losing_a_signed_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active datasets keep the shared access check; only an archive gets the narrow signed exception."""

    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime

    class Paused:
        def require_ready(self, *_args, **_kwargs) -> None:
            raise LedgerUnavailable("paused")

    row = SimpleNamespace(profile_id=purge.manifest.profile_id, domain="personal_context.record")
    with monkeypatch.context() as scoped:
        scoped.setattr(runtime.service, "notes_deletion_home", Paused())
        with pytest.raises(LedgerUnavailable):
            runtime.service._personal_context_relay_dataset(
                user_id="user-a", dataset_id="dataset-a", row=row,
            )
        assert purge.submit().state == "barrier_pending"
        assert purge.history_is_readable()

    purge.acknowledge("signer")
    assert not purge.history_is_readable()


def test_overlapping_revocations_still_finish_the_signed_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt that is not ready must not hold the cleanup claim another one needs."""

    purge = _SignedPurge(tmp_path, monkeypatch)
    runtime = purge.runtime
    purge.submit()
    _drain(runtime)
    finish = runtime.canonical.finish_signed_purge_cleanup
    is_ready = runtime.store.db._signed_personal_context_purge_ready
    overlapped = []

    def revoke_the_other_once() -> None:
        if not overlapped:
            overlapped.append(True)
            runtime.service.revoke_device(user_id="user-a", device_id="second")

    def ready_then_overlap(**kwargs: object) -> bool:
        ready = is_ready(**kwargs)
        revoke_the_other_once()
        return ready

    def finish_with_overlap(*args: object, cleanup, **kwargs: object) -> object:
        def shred(claim: object) -> object:
            result = cleanup(claim)
            revoke_the_other_once()
            return result

        return finish(*args, cleanup=shred, **kwargs)

    monkeypatch.setattr(runtime.store.db, "_signed_personal_context_purge_ready", ready_then_overlap)
    monkeypatch.setattr(runtime.canonical, "finish_signed_purge_cleanup", finish_with_overlap)

    runtime.service.revoke_device(user_id="user-a", device_id="signer")

    assert overlapped
    assert not purge.history_is_readable()
    assert purge.fence_released()


def test_unexpected_resume_failure_never_fails_a_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    purge.submit()

    def fail(*, user_id: str) -> bool:
        raise RuntimeError(f"unexpected failure for {user_id}")

    monkeypatch.setattr(purge.runtime.service, "resume_signed_personal_context_purge", fail)

    revoked = purge.runtime.service.revoke_device(user_id="user-a", device_id="signer")

    assert revoked.status == "revoked"


def test_confirmed_purge_endpoint_resumes_and_explains_a_signed_purge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import personal_context_deps
    from tldw_Server_API.app.core.Sync.v2 import factory

    purge = _SignedPurge(tmp_path, monkeypatch, devices=("signer",))
    runtime = purge.runtime
    purge.submit()
    _drain(runtime)
    monkeypatch.setattr(factory, "sync_v2_service_for_user", lambda _user_id: runtime.service)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personal-context")
    app.dependency_overrides[get_personal_context_service] = lambda: (
        personal_context_deps.personal_context_service_for_user("user-a", database=runtime.personal_db)
    )
    request = {"mode": "everywhere", "confirmation": "DELETE EVERYWHERE", "expected_purge_generation": 1}

    def busy(_claim: object) -> object:
        raise SyncStoreError("Personal Context cleanup WAL checkpoint is incomplete")

    with TestClient(app) as client:
        waiting = client.post("/api/v1/personal-context/purge", json=request)
        assert (waiting.status_code, waiting.json()["detail"]) == (409, {"code": "profile_purge_pending"})
        runtime.store.revoke_device(user_id="user-a", device_id="signer")
        with monkeypatch.context() as scoped:
            scoped.setattr(runtime.service, "shred_authorized_personal_context_history", busy)
            retry = client.post("/api/v1/personal-context/purge", json=request)
        assert (retry.status_code, retry.json()["detail"]) == (
            409, {"code": "personal_context_purge_retention_pending"},
        )
        done = client.post("/api/v1/personal-context/purge", json=request)
    assert done.status_code == 200
    assert done.json()["purge_generation"] == 1
    assert not purge.history_is_readable()


@pytest.mark.parametrize(("message", "status_code", "code"), [
    ("Personal Context purge acknowledgment does not match a barrier", 409, "personal_context_purge_ack_mismatch"),
    ("Personal Context purge acknowledgment identity changed", 409, "personal_context_purge_ack_identity_changed"),
    ("Personal Context purge requires an isolated acknowledgment", 400, "personal_context_purge_ack_not_isolated"),
    ("personal_context_purge_backend_unsupported", 409, "personal_context_purge_backend_unsupported"),
])
def test_signed_purge_refusals_are_not_reported_as_server_faults(
    message: str, status_code: int, code: str,
) -> None:
    response = _safe_sync_v2_http_error(SyncStoreError(message))
    assert (response.status_code, response.detail) == (status_code, {"code": code})


@pytest.mark.integration
def test_postgres_refuses_a_signed_purge_before_deleting_and_still_revokes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_database_config,
) -> None:
    """Signed erasure is qualified for SQLite only, so PostgreSQL must change nothing."""

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        monkeypatch.setattr(authority_identity, "SyncDatabase", lambda **_kwargs: SyncDatabase(backend=backend))
        purge = _SignedPurge(tmp_path, monkeypatch)
        canonical = purge.runtime.canonical
        scopes = canonical.list_scopes()
        assert scopes

        with pytest.raises(SyncStoreError, match="^personal_context_purge_backend_unsupported$"):
            purge.submit()
        for device_id in ("signer", "second"):
            assert purge.runtime.service.revoke_device(user_id="user-a", device_id=device_id).status == "revoked"

        assert canonical.get_manifest() == purge.manifest
        assert canonical.list_scopes() == scopes
        assert purge.history_is_readable()
    finally:
        backend.get_pool().close_all()
