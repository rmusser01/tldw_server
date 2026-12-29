from __future__ import annotations

"""Materialize Sync v2 notes envelopes into ChaChaNotes."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.note_store import (
    CapturedNoteSourceChanged,
    NoteAdoptionRequired,
    SyncNoteSourceChanged,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, NoteAlreadyExistsError

from ..errors import SyncMaterializationContractError, SyncNoteAlreadyExistsError
from ..models import (
    NotesNoteUpsertPayload,
    SyncDataset,
    SyncDomain,
    SyncEnvelope,
    SyncEnvelopeCreate,
    SyncObjectState,
    is_server_note_create_command,
    validate_notes_note_upsert_payload,
)
from ..store import SyncV2Store
from .base import MaterializationResult
from .guarded_product_mutation import (
    GuardedProductMutation,
    ResearchNoteMembershipConflict,
    has_guard_required_routing_key,
)
from .satisfied_tombstone import (
    held_by_another_dataset,
    is_foreign_device_tombstone,
    satisfied_result,
    unheld_tombstone_outcome,
)

NOTES_EXPECTED_PRODUCT_VERSION_KEY = "notes_ingestion_expected_product_version"
NOTES_WIKILINK_REWRITE_SOURCE = "notes-wikilink-rewrite"
_SERVER_ORIGIN_DEVICE_ID = "server-origin"


def is_first_link_peer_create(dataset: SyncDataset | None, envelope: SyncEnvelope | SyncEnvelopeCreate) -> bool:
    """Whether this upsert can claim an initial server product row only by creating it."""
    return (
        dataset is not None
        and dataset.scope_type == "personal"
        and dataset.metadata.get("default_personal") is True
        and dataset.metadata.get("client_family") == "chatbook"
        and dataset.encryption_policy == "server_trusted_v1"
        and envelope.domain == "notes.note"
        and envelope.operation == "upsert"
        and envelope.device_id != _SERVER_ORIGIN_DEVICE_ID
        and envelope.base_server_cursor is None
    )


def _trusted_expected_product_version(
    envelope: SyncEnvelope,
    note_db: CharactersRAGDB,
) -> int | None:
    """Return the owner-bound atomic precondition for ingestion or wikilink edits."""

    routing = envelope.routing_metadata
    wikilink_guard = (
        envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
        and routing.get("source") == NOTES_WIKILINK_REWRITE_SOURCE
    )
    if (
        envelope.domain != "notes.note"
        or envelope.operation != "upsert"
        or envelope.device_id != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("source") not in ("notes-ingestion", NOTES_WIKILINK_REWRITE_SOURCE)
        or routing.get("origin") != "server"
        or routing.get("server_device_id") != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("server_owner_user_id") != str(note_db.client_id)
    ):
        if wikilink_guard:
            raise ValueError("Trusted wikilink product version guard identity is invalid")
        return None
    expected_version = routing.get(NOTES_EXPECTED_PRODUCT_VERSION_KEY)
    if (
        isinstance(expected_version, bool)
        or not isinstance(expected_version, int)
        or expected_version < 0
        or (wikilink_guard and expected_version == 0)
    ):
        if wikilink_guard:
            raise ValueError("Trusted wikilink mutation requires a positive product version")
        return None
    return expected_version


@dataclass(slots=True)
class NotesMaterializer:
    """Apply `notes.note` upserts and tombstones to the ChaChaNotes note store."""

    note_db: CharactersRAGDB
    domain: SyncDomain = "notes.note"

    def requires_first_link_review(self, store: SyncV2Store, dataset_id: str, object_id: str) -> bool:
        """Retained foreign history reserves its identity even when the product row is absent."""
        return self.note_db.note_store.owns_note_id(object_id.strip()) or held_by_another_dataset(
            store, dataset_id=dataset_id, domain="notes.note", object_id=object_id
        )

    def foreign_device_tombstone(self, store: SyncV2Store, envelope: SyncEnvelopeCreate) -> bool:
        """Return whether the push must refuse this device tombstone without blocking the dataset.

        True for a note another dataset of the owner holds. Read-only.
        """

        return is_foreign_device_tombstone(store, envelope, check_other_datasets=True)

    def apply(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
        conflict_resolution_overwrite: bool = False,
    ) -> MaterializationResult:
        """Project one accepted note envelope and record apply status."""

        if guarded_mutation is None and has_guard_required_routing_key(envelope.routing_metadata):
            raise SyncMaterializationContractError()
        if guarded_mutation is not None:
            if envelope.object_id is None or not guarded_mutation.supports_step(envelope.domain, envelope.operation, envelope.routing_metadata):
                raise SyncMaterializationContractError()
            guarded_mutation.require_identity(envelope.domain, envelope.object_id)
        if envelope.domain != self.domain:
            return MaterializationResult(status="skipped")
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code="notes_projection_failed",
                message="Stored Sync envelope is missing a server cursor",
            )

        object_id = envelope.object_id
        if not isinstance(object_id, str) or not object_id:
            message = "Stored notes.note envelope requires a non-empty string object ID"
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code="notes_projection_failed",
                apply_error_message=message,
            )
            return MaterializationResult(
                status="failed",
                error_code="notes_projection_failed",
                message=message,
            )

        current_state = store.get_object_state(
            envelope.dataset_id,
            envelope.domain,
            object_id,
        )
        if current_state is not None and current_state.latest_server_cursor > envelope.server_cursor:
            # Repair may have selected this envelope before a different worker
            # finalized it and projected the next edit under the dataset fence.
            stored = store.get_envelope_by_server_cursor(envelope.server_cursor)
            if stored is not None and stored.apply_status == "applied":
                return MaterializationResult(status="applied")
            if stored is not None and stored.apply_status == "superseded":
                return MaterializationResult(status="skipped")
        if self._is_already_materialized(envelope, current_state):
            try:
                store.mark_envelope_apply_status(
                    envelope.server_cursor,
                    apply_status="applied",
                )
            except Exception as exc:  # noqa: BLE001 - projection state must record every backend failure
                logger.warning(
                    "Failed to complete notes.note apply status for envelope {} "
                    "on object {}: {}",
                    envelope.client_envelope_id,
                    envelope.object_id,
                    type(exc).__name__,
                )
                store.mark_envelope_apply_status(
                    envelope.server_cursor,
                    apply_status="failed",
                    apply_error_code="notes_projection_failed",
                    apply_error_message=_safe_error_message(exc),
                )
                return MaterializationResult(
                    status="failed",
                    error_code="notes_projection_failed",
                    message=_safe_error_message(exc),
                )
            return MaterializationResult(status="applied")
        if envelope.operation == "tombstone" and current_state is None:
            return self._apply_unheld_tombstone(
                envelope, object_id=object_id, server_cursor=envelope.server_cursor, store=store
            )

        conflict = self._detect_conflict(envelope, current_state)
        if conflict is not None:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="whole_object_conflict",
                apply_error_message=conflict.message,
            )
            return conflict

        object_revision = self._next_object_revision(envelope, current_state)
        object_hash = envelope.payload_hash or ""
        try:
            first_create_receipt = self.first_create_receipt(envelope, store, object_revision) if current_state is None else None
            if guarded_mutation is None:
                self.project_product(
                    envelope,
                    object_revision=object_revision,
                    conn=None,
                    store=store,
                    first_create_receipt=first_create_receipt,
                    conflict_resolution_overwrite=conflict_resolution_overwrite,
                )
            else:
                with self.note_db.savepoint_transaction() as conn:
                    guarded_mutation.before(conn)
                    if not self.verify_research_receipt(conn, envelope, object_revision, guarded_mutation):
                        self.project_product(
                            envelope,
                            object_revision=object_revision,
                            conn=conn,
                            store=store,
                            first_create_receipt=first_create_receipt,
                            conflict_resolution_overwrite=conflict_resolution_overwrite,
                        )
                        if guarded_mutation.after is not None:
                            guarded_mutation.after(conn, object_id)
            deleted = envelope.operation == "tombstone"

            store.upsert_object_state(
                SyncObjectState(
                    dataset_id=envelope.dataset_id,
                    domain=envelope.domain,
                    object_id=object_id,
                    object_revision=object_revision,
                    object_hash=object_hash,
                    latest_server_cursor=envelope.server_cursor,
                    deleted=deleted,
                )
            )
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="applied",
            )
        except SyncNoteAlreadyExistsError as exc:
            store.mark_envelope_apply_status(
                envelope.server_cursor, apply_status="conflict",
                apply_error_code=exc.error_code, apply_error_message="Note already exists.",
            )
            return MaterializationResult(status="conflict", error_code=exc.error_code, message="Note already exists.")
        except ResearchNoteMembershipConflict:
            store.mark_envelope_apply_status(
                envelope.server_cursor, apply_status="conflict", apply_error_code="research_note_membership_changed",
                apply_error_message="The Research Note membership changed",
            )
            return MaterializationResult(status="conflict", error_code="research_note_membership_changed")
        except (CapturedNoteSourceChanged, SyncNoteSourceChanged) as exc:
            reason = (
                "notes_first_link_source_changed" if isinstance(exc, CapturedNoteSourceChanged) else "stale_base_state"
            )
            result = _conflict_result(reason=reason, envelope=envelope, current_state=current_state)
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="whole_object_conflict",
                apply_error_message=result.message,
            )
            return result
        except NoteAdoptionRequired:
            result = _conflict_result(reason="notes_adoption_required", envelope=envelope, current_state=None)
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="notes_adoption_required",
                apply_error_message="An existing Note requires first-link review",
            )
            return result
        except Exception as exc:  # noqa: BLE001 - projection failures are persisted for replay
            if (
                isinstance(exc, ConflictError)
                and envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
                and envelope.routing_metadata.get("source") == NOTES_WIKILINK_REWRITE_SOURCE
            ):
                conflict = _conflict_result(
                    reason="product_version_changed", envelope=envelope, current_state=current_state
                )
                conflict.metadata["expected_product_version"] = envelope.routing_metadata.get(
                    NOTES_EXPECTED_PRODUCT_VERSION_KEY
                )
                store.mark_envelope_apply_status(
                    envelope.server_cursor,
                    apply_status="conflict",
                    apply_error_code="whole_object_conflict",
                    apply_error_message=conflict.message,
                )
                return conflict
            logger.warning(
                "Failed to materialize notes.note envelope {} for object {}: {}",
                envelope.client_envelope_id,
                envelope.object_id,
                type(exc).__name__,
            )
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code="notes_projection_failed",
                apply_error_message=_safe_error_message(exc),
            )
            return MaterializationResult(
                status="failed",
                error_code="notes_projection_failed",
                message=_safe_error_message(exc),
            )

        return MaterializationResult(status="applied")

    @staticmethod
    def verify_research_receipt(conn, envelope, revision, guard):
        """A lost checkpoint can publish an exact committed Note without rewriting its body."""
        if guard.committed_receipt is None or not guard.committed_receipt(conn):
            return False
        if not (envelope.operation == "upsert" and envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
                and envelope.routing_metadata.get("source") in {"notes-api", "research-workspace-note-edit"}):
            raise SyncMaterializationContractError()
        current = conn.execute(
            "SELECT version,title,content,conversation_id,message_id FROM notes WHERE id=? AND NOT deleted",
            (envelope.object_id,),
        ).fetchone()
        if (not current or current["version"] != revision or any(
            current[field] != envelope.payload.get(field) for field in ("title", "content", "conversation_id", "message_id")
        )):
            raise CapturedNoteSourceChanged("The committed Research Note changed", entity="notes")
        return True

    def first_create_receipt(self, envelope: SyncEnvelope, store: SyncV2Store, revision: int) -> str | None:
        """Bind an initial native or peer creation to the durable journal identity."""
        native_create = (
            envelope.device_id == _SERVER_ORIGIN_DEVICE_ID and envelope.operation == "upsert"
            and envelope.base_server_cursor is None
            and (envelope.routing_metadata.get("source") == "server_api" or (
                envelope.routing_metadata.get("source") == "notes-api" and envelope.mutation_group_id is not None
            ))
            and envelope.routing_metadata.get("server_owner_user_id") == str(self.note_db.owner_user_id)
        )
        if not (native_create or is_first_link_peer_create(store.get_dataset(envelope.dataset_id), envelope)):
            return None
        if envelope.object_id is None:
            raise SyncMaterializationContractError()
        if held_by_another_dataset(store, dataset_id=envelope.dataset_id, domain=self.domain, object_id=envelope.object_id):
            raise NoteAdoptionRequired("Another dataset holds this Notes identity", entity="notes")
        identity = [envelope.dataset_id, envelope.object_id, envelope.device_id, envelope.client_envelope_id,
                    envelope.server_cursor, revision, envelope.payload_hash or ""]
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()

    def _apply_unheld_tombstone(
        self,
        envelope: SyncEnvelope,
        *,
        object_id: str,
        server_cursor: int,
        store: SyncV2Store,
    ) -> MaterializationResult:
        """Apply a tombstone of a note the dataset holds no state for as already satisfied (§5.4).

        The note is gone for this dataset, which is all the tombstone asks for.
        It is recorded as tombstoned and a copy the owner kept outside Sync is
        soft-deleted, with what an ordinary Sync delete does to a note. A base,
        if the tombstone names one, refers to history that never reached a
        projection here, so it changes nothing. A note that other Sync history
        holds is a conflict.
        """

        object_revision = self._next_object_revision(envelope, None)
        object_hash = envelope.payload_hash or ""
        try:
            outcome = unheld_tombstone_outcome(
                store,
                envelope,
                delete_copy=lambda: self.note_db.tombstone_unsynced_note_from_sync(
                    note_id=object_id,
                    sync_client_id=_projection_client_id(self.note_db),
                    object_revision=object_revision,
                    object_hash=object_hash,
                ),
            )
            if outcome == "foreign":
                conflict = _conflict_result(reason="missing_server_object", envelope=envelope, current_state=None)
                store.mark_envelope_apply_status(
                    server_cursor,
                    apply_status="conflict",
                    apply_error_code="whole_object_conflict",
                    apply_error_message=conflict.message,
                )
                return conflict
            store.upsert_object_state(
                SyncObjectState(
                    dataset_id=envelope.dataset_id,
                    domain=envelope.domain,
                    object_id=object_id,
                    object_revision=object_revision,
                    object_hash=object_hash,
                    latest_server_cursor=server_cursor,
                    deleted=True,
                )
            )
            store.mark_envelope_apply_status(server_cursor, apply_status="applied")
        except Exception as exc:  # noqa: BLE001 - projection failures are persisted for replay
            logger.warning(
                "Failed to apply notes.note tombstone {} for object {} without Sync state: {}",
                envelope.client_envelope_id,
                envelope.object_id,
                type(exc).__name__,
            )
            store.mark_envelope_apply_status(
                server_cursor,
                apply_status="failed",
                apply_error_code="notes_projection_failed",
                apply_error_message=_safe_error_message(exc),
            )
            return MaterializationResult(
                status="failed",
                error_code="notes_projection_failed",
                message=_safe_error_message(exc),
            )
        return satisfied_result(envelope)

    def project_product(
        self,
        envelope: SyncEnvelope,
        *,
        object_revision: int,
        conn: Any | None,
        store: SyncV2Store | None = None,
        first_create_receipt: str | None = None,
        conflict_resolution_overwrite: bool = False,
    ) -> None:
        """Check the product parent and commit successor receipts with the Note write."""
        from ..notes_provenance import is_notes_provenance_bootstrap

        if not isinstance(envelope.object_id, str) or not envelope.object_id:
            raise ValueError("Stored notes.note envelope requires a non-empty string object ID")
        if envelope.base_server_cursor is not None and store is None:
            raise ValueError("A stored Notes successor requires its source journal")
        parent = (
            store.get_envelope_by_server_cursor(envelope.base_server_cursor)
            if store is not None and envelope.base_server_cursor is not None
            else None
        )
        identity = (
            envelope.dataset_id,
            envelope.domain,
            envelope.object_id,
            envelope.device_id,
            envelope.client_envelope_id,
            envelope.server_cursor,
            envelope.operation,
            object_revision,
            envelope.payload_hash,
            envelope.base_server_cursor,
            envelope.base_object_hash,
        )
        native_restore = (
            envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
            and envelope.operation == "upsert"
            and envelope.routing_metadata.get("restore_intent") is True
        )
        if native_restore:
            owner = str(self.note_db.owner_user_id)
            dataset = store.get_dataset(envelope.dataset_id, owner_user_id=owner) if store else None
            if (
                dataset is None or dataset.archived_at is not None
                or envelope.routing_metadata.get("server_owner_user_id") != owner
                or envelope.base_object_revision is None
                or object_revision != envelope.base_object_revision + 1
            ):
                raise SyncMaterializationContractError()
        if parent is None or not is_notes_provenance_bootstrap(parent, str(self.note_db.owner_user_id)):
            if native_restore:
                # Ordinary tombstones have no first-link receipt. Never use the
                # insert arm of an upsert to restore a physically purged Note.
                stamp = envelope.server_timestamp or envelope.received_at_server
                if not stamp:
                    raise SyncMaterializationContractError()
                with nullcontext(conn) if conn is not None else self.note_db.transaction() as transaction:
                    if self.note_db.note_store.require_restore_source(
                        transaction, note_id=envelope.object_id, version=object_revision - 1,
                        payload=envelope.payload, replay_timestamp=stamp,
                    ):
                        self._project_product_bytes(
                            envelope, object_revision, transaction, first_create_receipt, restore_timestamp=stamp,
                        )
                return
            # Paired and guarded writes own their product transaction. Ingestion
            # and wikilink rewrites already check a distinct product version.
            if (
                conn is not None
                or envelope.base_object_revision is None
                or _trusted_expected_product_version(envelope, self.note_db) is not None
            ):
                self._project_product_bytes(envelope, object_revision, conn, first_create_receipt)
                return
            parent_deleted = parent is not None and parent.operation == "tombstone"
            allow_satisfied_tombstone_restore = (
                envelope.operation == "upsert"
                and envelope.routing_metadata.get("restore_intent") is True
                and parent_deleted
                and parent is not None
                and parent.base_server_cursor is None
            )
            tombstone_parent_payload: NotesNoteUpsertPayload | None = None
            if (
                parent_deleted
                and parent is not None
                and parent.base_server_cursor is not None
                and store is not None
            ):
                grandparent = store.get_envelope_by_server_cursor(parent.base_server_cursor)
                if grandparent is not None and grandparent.operation == "upsert":
                    tombstone_parent_payload = _note_payload(grandparent.payload)
            with self.note_db.transaction() as transaction:
                with self.note_db.note_store.guard_sync_note_successor(
                    transaction,
                    dataset_id=envelope.dataset_id,
                    note_id=envelope.object_id,
                    parent_version=envelope.base_object_revision,
                    parent_deleted=parent_deleted,
                    active_parent_payload=(
                        _note_payload(parent.payload) if parent is not None and parent.operation == "upsert" else None
                    ),
                    tombstone_parent_payload=tombstone_parent_payload,
                    allow_product_overwrite=conflict_resolution_overwrite,
                    allow_satisfied_tombstone_restore=allow_satisfied_tombstone_restore,
                    successor_identity=identity,
                ) as needs_write:
                    if needs_write:
                        self._project_product_bytes(envelope, object_revision, transaction, first_create_receipt)
            return
        if (
            parent.domain != "notes.note"
            or parent.object_id != envelope.object_id
            or not parent.object_id
            or parent.dataset_id != envelope.dataset_id
            or parent.base_server_cursor is not None
            or parent.object_revision is None
            or parent.object_revision != envelope.base_object_revision
            or parent.object_revision != parent.routing_metadata.get("notes_provenance_parent_version")
            or parent.payload_hash != envelope.base_object_hash
            or parent.apply_status != "applied"
        ):
            raise CapturedNoteSourceChanged("Captured parent differs from this Note's base", entity="notes")
        first_link = parent.routing_metadata.get("bootstrap_id") == f"notes-first-link:{envelope.dataset_id}"
        with nullcontext(conn) if conn is not None else self.note_db.transaction() as transaction:
            with self.note_db.note_store.guard_captured_note_successor(
                transaction,
                note_id=parent.object_id,
                parent_version=parent.object_revision,
                parent_deleted=parent.operation == "tombstone",
                parent_payload=parent.payload,
                first_link_dataset_id=envelope.dataset_id if first_link else None,
                successor_identity=identity,
            ) as needs_write:
                if needs_write:
                    self._project_product_bytes(envelope, object_revision, transaction, first_create_receipt)

    def _project_product_bytes(
        self,
        envelope: SyncEnvelope,
        object_revision: int,
        conn: Any | None,
        first_create_receipt: str | None,
        *,
        restore_timestamp: str | None = None,
    ) -> None:
        """Project core bytes using the caller transaction when a sidecar is paired."""

        object_id = envelope.object_id
        if object_id is None:
            raise SyncMaterializationContractError()
        object_hash = envelope.payload_hash or ""
        if envelope.operation == "upsert":
            payload = _note_payload(envelope.payload)
            create_only = is_server_note_create_command(envelope)
            if create_only and envelope.routing_metadata.get("server_owner_user_id") != self.note_db.owner_user_id:
                raise SyncMaterializationContractError()
            expected_product_version = 0 if create_only else _trusted_expected_product_version(envelope, self.note_db)
            projection_timestamp = restore_timestamp
            if expected_product_version is not None:
                if (
                    (create_only or envelope.routing_metadata.get("source") == "notes-ingestion")
                    and object_revision != expected_product_version + 1
                ):
                    raise ValueError(
                        "Trusted ingestion product revision is inconsistent"
                    )
                projection_timestamp = (
                    envelope.server_timestamp or envelope.received_at_server
                )
                if not projection_timestamp:
                    raise ValueError(
                        "Trusted ingestion envelope is missing a server timestamp"
                    )
            try:
                self.note_db.upsert_note_from_sync(
                    note_id=object_id,
                    title=payload["title"],
                    content=payload["content"],
                    conversation_id=payload.get("conversation_id"),
                    message_id=payload.get("message_id"),
                    sync_client_id=_projection_client_id(self.note_db),
                    object_revision=object_revision,
                    object_hash=object_hash,
                    first_create_receipt=first_create_receipt,
                    expected_product_version=expected_product_version,
                    projection_timestamp=projection_timestamp,
                    semantic_dataset_id=envelope.dataset_id,
                    create_envelope_id=envelope.client_envelope_id if create_only else None,
                    conn=conn,
                )
            except NoteAlreadyExistsError as exc:
                if create_only:
                    raise SyncNoteAlreadyExistsError() from exc
                raise

        elif envelope.operation == "tombstone":
            self.note_db.tombstone_note_from_sync(
                note_id=object_id,
                sync_client_id=_projection_client_id(self.note_db),
                object_revision=object_revision,
                object_hash=object_hash,
                semantic_dataset_id=envelope.dataset_id,
                conn=conn,
            )

        else:
            raise ValueError(f"Unsupported notes.note operation: {envelope.operation}")

    def _detect_conflict(
        self,
        envelope: SyncEnvelope,
        current_state: SyncObjectState | None,
    ) -> MaterializationResult | None:
        base_values = (
            envelope.base_server_cursor,
            envelope.base_object_revision,
            envelope.base_object_hash,
        )
        has_base = all(value is not None for value in base_values)
        restore_requested = (
            envelope.operation == "upsert"
            and envelope.routing_metadata.get("restore_intent") is True
        )
        if current_state is None:
            if restore_requested or any(value is not None for value in base_values):
                return _conflict_result(
                    reason="missing_server_object",
                    envelope=envelope,
                    current_state=None,
                )
            return None

        if not has_base:
            return _conflict_result(
                reason="missing_base_state",
                envelope=envelope,
                current_state=current_state,
            )
        base_matches = (
            envelope.base_server_cursor == current_state.latest_server_cursor
            and envelope.base_object_revision == current_state.object_revision
            and envelope.base_object_hash == current_state.object_hash
        )
        if restore_requested and not current_state.deleted:
            return _conflict_result(
                reason="restore_target_not_deleted",
                envelope=envelope,
                current_state=current_state,
            )
        if restore_requested and current_state.deleted and base_matches:
            return None
        if envelope.operation == "upsert" and current_state.deleted:
            return _conflict_result(
                reason="server_object_deleted",
                envelope=envelope,
                current_state=current_state,
            )
        if not base_matches:
            return _conflict_result(
                reason="stale_base_state",
                envelope=envelope,
                current_state=current_state,
            )
        return None

    @staticmethod
    def _next_object_revision(
        envelope: SyncEnvelope,
        current_state: SyncObjectState | None,
    ) -> int:
        if envelope.object_revision is not None:
            return envelope.object_revision
        if current_state is None:
            return 1
        return current_state.object_revision + 1

    @staticmethod
    def _is_already_materialized(
        envelope: SyncEnvelope,
        current_state: SyncObjectState | None,
    ) -> bool:
        if envelope.server_cursor is None or current_state is None:
            return False
        if current_state.latest_server_cursor != envelope.server_cursor:
            return False
        if (
            envelope.object_revision is not None
            and current_state.object_revision != envelope.object_revision
        ):
            return False
        if current_state.object_hash != (envelope.payload_hash or ""):
            return False
        return current_state.deleted == (envelope.operation == "tombstone")


def _note_payload(payload: dict[str, Any]) -> NotesNoteUpsertPayload:
    return validate_notes_note_upsert_payload(payload)


def _projection_client_id(note_db: CharactersRAGDB) -> str:
    return str(note_db.client_id)


def _conflict_result(
    *,
    reason: str,
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
) -> MaterializationResult:
    metadata: dict[str, object] = {
        "reason": reason,
        "client_base_object_revision": envelope.base_object_revision,
        "client_base_object_hash": envelope.base_object_hash,
        "client_base_server_cursor": envelope.base_server_cursor,
    }
    if current_state is not None:
        metadata.update(
            {
                "server_object_revision": current_state.object_revision,
                "server_object_hash": current_state.object_hash,
                "server_cursor": current_state.latest_server_cursor,
                "server_deleted": current_state.deleted,
            }
        )
    return MaterializationResult(
        status="conflict",
        conflict_type="whole_object_conflict",
        product_unchanged=True,
        message=(
            "notes.note product version changed before projection"
            if reason == "product_version_changed"
            else "notes.note base state does not match the current server projection"
        ),
        metadata=metadata,
    )


def _safe_error_message(exc: Exception) -> str:
    message = str(exc).strip()
    return message[:200] if message else type(exc).__name__


__all__ = ["NotesMaterializer"]
