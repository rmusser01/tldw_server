from __future__ import annotations

"""Materialize Notes organization Sync envelopes into one user's ChaChaNotes DB."""

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    ConversationWriteTarget,
    decode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
    GuardedKeywordIdentityCollision,
    NotesOrganizationSyncStore,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)

from ..models import (
    NOTES_ORGANIZATION_DOMAINS,
    SyncDomain,
    SyncEnvelope,
    SyncObjectState,
)
from ..notes_organization import (
    NotesOrganizationValidationError,
    parse_notes_organization_payload,
    validate_organization_object_id,
)
from ..store import SyncV2Store
from .base import MaterializationResult
from .guarded_product_mutation import GuardedProductMutation

_RESOURCE_DOMAINS = frozenset(
    {"notes.keyword", "notes.keyword_collection", "notes.folder"}
)
_ERROR_CODE = "notes_organization_projection_failed"
_FOLDER_PROVENANCE_KEY = "notes_folder_origin_provenance"
_KEYWORD_MERGE_PRECONDITION_KEY = "notes_keyword_merge_precondition"
_SERVER_ORIGIN_DEVICE_ID = "server-origin"


def _is_notes_conversation_keyword_link(envelope: SyncEnvelope) -> bool:
    routing = envelope.routing_metadata
    if (
        routing.get("source") != "notes-api"
        or envelope.domain != "notes.keyword_link"
        or envelope.payload.get("subject_type") != "conversation"
        or envelope.mutation_step_count != 1
    ):
        return False
    if routing.get("notes_conversation_keyword_link") is True:
        return True

    # Older direct requests have this fingerprint. Other Notes groups may
    # include an identical relationship step as part of a different command.
    from ..notes_organization_coordinator import NotesOrganizationCoordinator

    fingerprint = NotesOrganizationCoordinator.request_fingerprint(
        "relationship.set",
        {
            "domain": envelope.domain,
            "members": {
                name: envelope.payload.get(name)
                for name in ("subject_type", "subject_id", "keyword_sync_id")
            },
            "present": envelope.operation == "upsert",
        },
    )
    return routing.get("notes_organization_request_fingerprint") == fingerprint


def _trusted_folder_origin_provenance(
    envelope: SyncEnvelope,
    note_db: CharactersRAGDB,
) -> dict[str, object] | None:
    """Return safe owner-bound local provenance; ignore every other origin."""

    routing = envelope.routing_metadata
    if (
        envelope.domain != "notes.folder_link"
        or envelope.device_id != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("origin") != "server"
        or routing.get("server_device_id") != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("server_owner_user_id") != str(note_db.client_id)
    ):
        return None
    raw = routing.get(_FOLDER_PROVENANCE_KEY)
    if not isinstance(raw, Mapping) or set(raw) not in (
        {"operation", "source_id"},
        {"operation", "source_id", "read_set_hash"},
        {"operation", "source_id", "pre_state_hash", "post_state_hash"},
    ):
        return None
    operation = raw.get("operation")
    source_id = raw.get("source_id")
    if operation not in {"source_upsert", "source_delete"}:
        return None
    if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id <= 0:
        return None
    provenance: dict[str, object] = {"operation": operation, "source_id": source_id}
    for key in ("read_set_hash", "pre_state_hash", "post_state_hash"):
        state_hash = raw.get(key)
        if state_hash is None:
            continue
        if (
            not isinstance(state_hash, str)
            or len(state_hash) != 64
            or any(character not in "0123456789abcdef" for character in state_hash)
        ):
            return None
        provenance[key] = state_hash
    return provenance


def _trusted_keyword_merge_precondition(
    envelope: SyncEnvelope,
    note_db: CharactersRAGDB,
) -> str | None:
    """Return an owner-bound local merge-final relationship token."""

    routing = envelope.routing_metadata
    if (
        envelope.domain != "notes.keyword"
        or envelope.operation != "tombstone"
        or envelope.device_id != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("origin") != "server"
        or routing.get("server_device_id") != _SERVER_ORIGIN_DEVICE_ID
        or routing.get("server_owner_user_id") != str(note_db.client_id)
    ):
        return None
    raw = routing.get(_KEYWORD_MERGE_PRECONDITION_KEY)
    if not isinstance(raw, Mapping) or set(raw) != {"relationship_set_hash"}:
        return None
    relationship_set_hash = raw.get("relationship_set_hash")
    if (
        not isinstance(relationship_set_hash, str)
        or len(relationship_set_hash) != 64
        or any(
            character not in "0123456789abcdef"
            for character in relationship_set_hash
        )
    ):
        return None
    return relationship_set_hash


@dataclass(slots=True)
class NotesOrganizationMaterializer:
    """Apply one Notes organization domain into a user-bound product database."""

    note_db: CharactersRAGDB
    domain: SyncDomain

    def __post_init__(self) -> None:
        if self.domain not in NOTES_ORGANIZATION_DOMAINS:
            raise ValueError(f"Unsupported Notes organization materializer domain: {self.domain}")

    def apply(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
    ) -> MaterializationResult:
        """Project one accepted organization envelope and record apply state."""
        group_id = envelope.mutation_group_id
        direct_link = _is_notes_conversation_keyword_link(envelope)
        if (
            group_id
            and not store.projection_checkpoints_deferred
            and envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
            and envelope.routing_metadata.get("origin") == "server"
            and (direct_link or envelope.routing_metadata.get("source") == "conversation-keyword-update")
            and envelope.routing_metadata.get("server_owner_user_id") == str(self.note_db.client_id)
        ):
            intent = store.get_conversation_keyword_intent(envelope.dataset_id, group_id)
            if intent is None:
                state = store.get_object_state(envelope.dataset_id, envelope.domain, envelope.object_id)
                if self._is_already_materialized(envelope, state):
                    return self._mark_applied(envelope, store=store)
            return self._recover_conversation_update(envelope, group_id, intent, store, direct_link=direct_link)
        return self._apply_envelope(envelope, store=store, guarded_mutation=guarded_mutation)

    def _recover_conversation_update(
        self, envelope: SyncEnvelope, group_id: str, intent: Mapping[str, Any] | None, store: SyncV2Store,
        *,
        direct_link: bool,
    ) -> MaterializationResult:
        """Recover one product CAS and every link, or acknowledge its already committed state."""
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code=_ERROR_CODE,
                message="Stored Sync envelope is missing a server cursor",
            )
        try:
            if intent is None:
                raise ConflictError("native_owner_admission_required", entity="conversations")
            group = store.list_mutation_group(envelope.dataset_id, group_id)
            cid = intent["conversation_id"]
            with store.conflict_resolution_savepoint(), self.note_db.savepoint_transaction() as conn:
                try:
                    admission = decode_native_admission(
                        intent.get("chat_admission"), expected_client_id=self.note_db.client_id,
                    )
                except ValueError as exc:
                    raise ConflictError("native_owner_admission_required", entity="conversations") from exc
                self.note_db.require_chat_write_admission(admission, conn=conn)
                target = ConversationWriteTarget(cid, intent.get("source_incarnation_id"))
                self.note_db.conversation_store.require_write_target(target, conn=conn)
                if direct_link:
                    if len(group) != 1 or envelope.payload.get("subject_id") != cid:
                        raise InputError("Unexpected conversation keyword link recovery")
                else:
                    self._recover_conversation_keyword_fields(cid, intent)

                for part in group:
                    if part.domain not in {"notes.keyword", "notes.keyword_link"}:
                        raise InputError("Unexpected conversation keyword recovery domain")
                    outcome = replace(self, domain=part.domain)._apply_envelope(part, store=store)
                    if outcome.status == "conflict":
                        raise ConflictError(outcome.message or "Conversation keyword recovery conflicted")
                    if outcome.status != "applied":
                        raise CharactersRAGDBError("Conversation keyword recovery failed")
                store.clear_conversation_keyword_intent(envelope.dataset_id, group_id)
        except ConflictError as exc:
            if exc.args and exc.args[0] in {
                "native_owner_admission_required", "native_owner_namespace_stale",
                "native_owner_epoch_stale", "native_source_incarnation_stale",
            }:
                if not self._acknowledge_committed_keyword_create(envelope, store):
                    store.mark_envelope_apply_status(
                        envelope.server_cursor, apply_status="superseded", apply_error_code="chat_keyword_target_obsolete",
                    )
                members = store.list_mutation_group(envelope.dataset_id, group_id)
                if all(member.apply_status in {"applied", "superseded"} for member in members):
                    store.clear_conversation_keyword_intent(envelope.dataset_id, group_id)
                return MaterializationResult(status="applied")
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="whole_object_conflict",
                apply_error_message="Conversation changed before keyword recovery",
            )
            return MaterializationResult(
                status="conflict",
                conflict_type="whole_object_conflict",
                error_code="whole_object_conflict",
            )
        except Exception as exc:  # noqa: BLE001 - every projection failure is replayable state.
            return self._record_projection_failure(envelope, exc, store=store)
        return MaterializationResult(status="applied")

    def _recover_conversation_keyword_fields(self, cid: str, intent: Mapping[str, Any]) -> None:
        version = intent["expected_version"]
        row = self.note_db.get_conversation_by_id(cid)
        if not row or str(row.get("client_id")) != str(self.note_db.client_id):
            raise ConflictError("Conversation missing or owner changed")
        if row["version"] == version:
            if not self.note_db.update_conversation(cid, intent["fields"], version):
                raise ConflictError("Conversation version changed")
            return

        # Only acknowledge the complete committed set after a later scalar edit.
        active = self.note_db.get_keywords_for_conversation(cid)
        linked_ids = sorted(str(item["sync_id"]) for item in active)
        actual_fields = {
            name: str(row[name]) if isinstance(row[name], datetime) else row[name]
            for name in intent["fields"]
        }
        if row["version"] <= version or linked_ids != intent["keyword_ids"] or actual_fields != intent["fields"]:
            raise ConflictError("Conversation changed before keyword recovery")

    def _record_projection_failure(
        self,
        envelope: SyncEnvelope,
        exc: Exception,
        *,
        store: SyncV2Store,
    ) -> MaterializationResult:
        message = _safe_error_message(exc)
        logger.warning(
            "Failed to materialize {} envelope {} for object {}: {}",
            envelope.domain,
            envelope.client_envelope_id,
            envelope.object_id,
            type(exc).__name__,
        )
        store.mark_envelope_apply_status(
            envelope.server_cursor,
            apply_status="failed",
            apply_error_code=_ERROR_CODE,
            apply_error_message=message,
        )
        return MaterializationResult(
            status="failed",
            error_code=_ERROR_CODE,
            message=message,
        )

    def _apply_envelope(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
    ) -> MaterializationResult:
        if envelope.domain != self.domain:
            return MaterializationResult(status="skipped")
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code=_ERROR_CODE,
                message="Stored Sync envelope is missing a server cursor",
            )
        if guarded_mutation is not None:
            guarded_mutation.require_identity(envelope.domain, envelope.object_id)
            if envelope.operation != "upsert":
                raise ValueError("Guarded Notes organization mutation must be an upsert")

        current_state = store.get_object_state(
            envelope.dataset_id,
            envelope.domain,
            envelope.object_id,
        )
        already_materialized = self._is_already_materialized(envelope, current_state)
        if guarded_mutation is None and already_materialized:
            return self._mark_applied(envelope, store=store)

        conflict = None if already_materialized else self._detect_conflict(envelope, current_state)
        if conflict is not None:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="whole_object_conflict",
                apply_error_message=conflict.message,
            )
            return conflict

        try:
            if envelope.schema_version != 1:
                raise ValueError("Notes organization schema version must be 1")
            payload = parse_notes_organization_payload(
                envelope.domain,
                envelope.operation,
                envelope.payload,
            )
            validate_organization_object_id(envelope.domain, envelope.object_id, payload)

            projection = NotesOrganizationSyncStore(self.note_db)
            if envelope.domain in _RESOURCE_DOMAINS:
                projection.apply_resource(
                    domain=envelope.domain,
                    object_id=envelope.object_id,
                    operation=envelope.operation,
                    payload=payload,
                    merge_relationship_set_hash=(
                        _trusted_keyword_merge_precondition(envelope, self.note_db)
                    ),
                    before=(
                        guarded_mutation.before
                        if guarded_mutation is not None
                        else None
                    ),
                    after=(
                        guarded_mutation.after
                        if guarded_mutation is not None
                        and envelope.domain != "notes.keyword"
                        else None
                    ),
                )
            else:
                projection.apply_relationship(
                    domain=envelope.domain,
                    object_id=envelope.object_id,
                    operation=envelope.operation,
                    payload=payload,
                    routing_metadata=envelope.routing_metadata,
                    origin_provenance=_trusted_folder_origin_provenance(
                        envelope, self.note_db
                    ),
                    source_transition_identity=envelope.mutation_group_id,
                    before=(
                        guarded_mutation.before
                        if guarded_mutation is not None
                        else None
                    ),
                    after=(
                        guarded_mutation.after
                        if guarded_mutation is not None
                        else None
                    ),
                )

            self._checkpoint_projection(envelope, current_state, store)
        except GuardedKeywordIdentityCollision:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="superseded",
            )
            return MaterializationResult(status="applied")
        except Exception as exc:  # noqa: BLE001 - every projection failure is replayable state.
            return self._record_projection_failure(envelope, exc, store=store)
        return MaterializationResult(status="applied")

    def _acknowledge_committed_keyword_create(self, envelope: SyncEnvelope, store: SyncV2Store) -> bool:
        """Checkpoint an independently surviving keyword after its originating chat became stale."""
        if (
            envelope.domain != "notes.keyword" or envelope.operation != "upsert" or envelope.schema_version != 1
            or envelope.base_server_cursor is not None or envelope.base_object_revision is not None
            or envelope.base_object_hash is not None or envelope.object_revision not in (None, 1)
        ):
            return False
        with self.note_db.savepoint_transaction() as conn:
            keyword = NotesOrganizationSyncStore(self.note_db).get_resource(
                "notes.keyword", envelope.object_id, conn=conn, for_update=True,
            )
            if not keyword or keyword.deleted or keyword.version != 1 or envelope.payload != {"keyword": keyword.name}:
                return False
            state = store.get_object_state(envelope.dataset_id, envelope.domain, envelope.object_id)
            if state is not None and not self._is_already_materialized(envelope, state):
                return False
            if state is None:
                self._checkpoint_projection(envelope, state, store)
            else:
                store.mark_envelope_apply_status(envelope.server_cursor, apply_status="applied")
            return True

    def _checkpoint_projection(
        self, envelope: SyncEnvelope, current_state: SyncObjectState | None, store: SyncV2Store,
    ) -> None:
        """Record an established product projection in the journal transaction."""
        object_revision = self._next_object_revision(envelope, current_state)
        store.upsert_object_state(
            SyncObjectState(
                dataset_id=envelope.dataset_id,
                domain=envelope.domain,
                object_id=envelope.object_id,
                object_revision=object_revision,
                object_hash=envelope.payload_hash or "",
                latest_server_cursor=envelope.server_cursor,
                deleted=envelope.operation == "tombstone",
            )
        )
        store.mark_envelope_apply_status(
            envelope.server_cursor,
            apply_status="applied",
        )

    def _mark_applied(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
    ) -> MaterializationResult:
        try:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="applied",
            )
        except Exception as exc:  # noqa: BLE001 - apply state failures must remain replayable.
            message = _safe_error_message(exc)
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code=_ERROR_CODE,
                apply_error_message=message,
            )
            return MaterializationResult(
                status="failed",
                error_code=_ERROR_CODE,
                message=message,
            )
        return MaterializationResult(status="applied")

    @staticmethod
    def _next_object_revision(
        envelope: SyncEnvelope,
        current_state: SyncObjectState | None,
    ) -> int:
        if envelope.object_revision is not None:
            return envelope.object_revision
        return 1 if current_state is None else current_state.object_revision + 1

    @staticmethod
    def _is_already_materialized(
        envelope: SyncEnvelope,
        current_state: SyncObjectState | None,
    ) -> bool:
        if current_state is None or current_state.latest_server_cursor != envelope.server_cursor:
            return False
        if (
            envelope.object_revision is not None
            and current_state.object_revision != envelope.object_revision
        ):
            return False
        return (
            current_state.object_hash == (envelope.payload_hash or "")
            and current_state.deleted == (envelope.operation == "tombstone")
        )

    @staticmethod
    def _detect_conflict(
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
                return _conflict_result("missing_server_object", envelope, None)
            return None
        if not has_base:
            return _conflict_result("missing_base_state", envelope, current_state)
        base_matches = (
            envelope.base_server_cursor == current_state.latest_server_cursor
            and envelope.base_object_revision == current_state.object_revision
            and envelope.base_object_hash == current_state.object_hash
        )
        if restore_requested and not current_state.deleted:
            return _conflict_result("restore_target_not_deleted", envelope, current_state)
        if restore_requested and current_state.deleted and base_matches:
            return None
        if envelope.operation == "upsert" and current_state.deleted:
            return _conflict_result("server_object_deleted", envelope, current_state)
        if not base_matches:
            return _conflict_result("stale_base_state", envelope, current_state)
        return None


def _conflict_result(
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
        message=f"{envelope.domain} base state does not match the current server projection",
        metadata=metadata,
    )


def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, NotesOrganizationValidationError):
        return "Notes organization envelope validation failed"
    if isinstance(exc, InputError):
        return "Notes organization dependency or hierarchy validation failed"
    if isinstance(exc, ConflictError):
        return "Notes organization projection conflicts with existing state"
    if isinstance(
        exc,
        (CharactersRAGDBError, BackendDatabaseError, sqlite3.DatabaseError),
    ):
        return "Notes organization product database operation failed"
    return "Notes organization projection failed"


__all__ = ["NotesOrganizationMaterializer"]
