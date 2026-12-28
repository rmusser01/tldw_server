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
from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
    GuardedKeywordIdentityCollision,
    NotesOrganizationSyncStore,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationBusyError,
    KeywordPublicationCommittedCleanupError,
    MergedKeywordIdentityConflict,
)

from ..models import (
    NOTES_ORGANIZATION_DOMAINS,
    SyncDomain,
    SyncEnvelope,
    SyncObjectState,
    workspace_tags_ready,
)
from ..notes_organization import (
    NotesOrganizationValidationError,
    parse_notes_organization_payload,
    validate_organization_object_id,
)
from ..store import SyncV2Store
from .base import MaterializationResult, require_outside_product_publication
from .guarded_product_mutation import GuardedProductMutation

_RESOURCE_DOMAINS = frozenset(
    {"notes.keyword", "notes.keyword_collection", "notes.folder"}
)
_ERROR_CODE = "notes_organization_projection_failed"
_FOLDER_PROVENANCE_KEY = "notes_folder_origin_provenance"
_KEYWORD_MERGE_PRECONDITION_KEY = "notes_keyword_merge_precondition"
_SERVER_ORIGIN_DEVICE_ID = "server-origin"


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
        if (
            group_id
            and not store.projection_checkpoints_deferred
            and envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
            and envelope.routing_metadata.get("origin") == "server"
            and envelope.routing_metadata.get("source") == "conversation-keyword-update"
            and envelope.routing_metadata.get("server_owner_user_id") == str(self.note_db.client_id)
        ):
            intent = store.get_conversation_keyword_intent(envelope.dataset_id, group_id)
            if intent is not None:
                return self._recover_conversation_update(envelope, group_id, intent, store)
        return self._apply_envelope(envelope, store=store, guarded_mutation=guarded_mutation)

    def _recover_conversation_update(
        self, envelope: SyncEnvelope, group_id: str, intent: Mapping[str, Any], store: SyncV2Store,
    ) -> MaterializationResult:
        """Recover one product CAS and every link, or acknowledge its already committed state."""
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code=_ERROR_CODE,
                message="Stored Sync envelope is missing a server cursor",
            )
        try:
            group = store.list_mutation_group(envelope.dataset_id, group_id)
            cid = intent["conversation_id"]
            version = intent["expected_version"]
            with store.conflict_resolution_savepoint(), self.note_db._keyword_publication():
                row = self.note_db.conversation_store.get_conversation_by_id(cid)
                if not row or str(row.get("client_id")) != str(self.note_db.client_id):
                    raise ConflictError("Conversation missing or owner changed")
                if row["version"] == version:
                    if not self.note_db.conversation_store.update_conversation(cid, intent["fields"], version):
                        raise ConflictError("Conversation version changed")
                else:
                    # A later scalar edit may already have followed a committed keyword
                    # update. Only acknowledge the complete committed set at a newer version.
                    active = self.note_db.keyword_store.get_keywords_for_conversation(cid)
                    linked_ids = sorted(str(item["sync_id"]) for item in active)
                    actual_fields = {
                        name: str(row[name]) if isinstance(row[name], datetime) else row[name]
                        for name in intent["fields"]
                    }
                    fields_match = actual_fields == intent["fields"]
                    if row["version"] <= version or linked_ids != intent["keyword_ids"] or not fields_match:
                        raise ConflictError("Conversation changed before keyword recovery")

                for part in group:
                    if part.domain not in {"notes.keyword", "notes.keyword_link"}:
                        raise InputError("Unexpected conversation keyword recovery domain")
                    outcome = replace(self, domain=part.domain)._apply_envelope(part, store=store, recovering=True)
                    if outcome.status == "conflict":
                        raise ConflictError(outcome.message or "Conversation keyword recovery conflicted")
                    if outcome.status != "applied":
                        raise CharactersRAGDBError("Conversation keyword recovery failed")
                store.clear_conversation_keyword_intent(envelope.dataset_id, group_id)
        except KeywordPublicationBusyError as exc:  # A lock timeout is replayable, not a changed conversation.
            return self._record_projection_failure(envelope, exc, store=store)
        except ConflictError:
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
        recovering: bool = False,
    ) -> MaterializationResult:
        if envelope.domain != self.domain:
            return MaterializationResult(status="skipped")
        if not recovering and not (
            store.projection_checkpoints_deferred
            and envelope.device_id == _SERVER_ORIGIN_DEVICE_ID
            and envelope.routing_metadata.get("source") == "conversation-keyword-update"
        ):
            require_outside_product_publication(self.note_db)
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code=_ERROR_CODE,
                message="Stored Sync envelope is missing a server cursor",
            )
        if envelope.object_id is None:
            return MaterializationResult(status="failed", error_code=_ERROR_CODE, message="Missing organization object ID")
        if guarded_mutation is not None:
            guarded_mutation.require_identity(envelope.domain, envelope.object_id)
            if envelope.operation != "upsert":
                raise ValueError("Guarded Notes organization mutation must be an upsert")
        # The input may have been scanned before the Sync authority was acquired.
        stored = store.get_envelope_by_server_cursor(envelope.server_cursor)
        already_applied = (stored or envelope).apply_status == "applied"
        if guarded_mutation is None and already_applied:
            return MaterializationResult(status="applied")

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
            if not already_applied:
                store.mark_envelope_apply_status(
                    envelope.server_cursor,
                    apply_status="conflict",
                    apply_error_code="whole_object_conflict",
                    apply_error_message=conflict.message,
                )
            return conflict

        object_id = envelope.object_id
        if object_id is None:
            return self._mark_projection_failed(
                envelope,
                store=store,
                exc=ValueError("Stored Sync envelope is missing an object ID"),
                record_status=not already_applied,
            )
        try:
            if envelope.schema_version != 1:
                raise ValueError("Notes organization schema version must be 1")
            payload = parse_notes_organization_payload(
                envelope.domain,
                envelope.operation,
                envelope.payload,
            )
            validate_organization_object_id(envelope.domain, object_id, payload)

            if envelope.device_id == "server-origin" and envelope.routing_metadata.get("source") == "workspace-auto-tag":
                dataset = store.get_dataset(envelope.dataset_id)
                if (
                    dataset is None or not workspace_tags_ready(dataset)
                    or dataset.owner_user_id != self.note_db.owner_user_id
                    or (envelope.domain == "notes.keyword_link"
                        and dataset.workspace_id != envelope.routing_metadata.get("workspace_id"))
                ):
                    raise InputError("Invalid Workspace tag projection")
                projection = NotesOrganizationSyncStore(self.note_db, workspace_tag=envelope.routing_metadata)
            else:
                projection = NotesOrganizationSyncStore(self.note_db)
            before = guarded_mutation.before if guarded_mutation is not None else None
            if already_applied and before is not None:
                guard_before = before

                def recheck_before(conn: Any) -> None:
                    guard_before(conn)
                    # Recheck under the same product locks without repairing newer local state.
                    if envelope.domain == "notes.keyword":
                        resource = projection.get_resource(envelope.domain, object_id, conn=conn)
                        matches = resource is not None and not resource.deleted and resource.name == payload["keyword"]
                    else:
                        matches = projection.relationship_present(
                            domain=envelope.domain, object_id=object_id, payload=payload,
                        )
                    if not matches:
                        raise ConflictError("Applied Notes organization projection no longer matches")

                before = recheck_before
            if envelope.domain in _RESOURCE_DOMAINS:
                projection.apply_resource(
                    domain=envelope.domain,
                    object_id=object_id,
                    operation=envelope.operation,
                    payload=payload,
                    merge_relationship_set_hash=(
                        _trusted_keyword_merge_precondition(envelope, self.note_db)
                    ),
                    before=before,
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
                    object_id=object_id,
                    operation=envelope.operation,
                    payload=payload,
                    routing_metadata=envelope.routing_metadata,
                    origin_provenance=_trusted_folder_origin_provenance(
                        envelope, self.note_db
                    ),
                    source_transition_identity=envelope.mutation_group_id,
                    before=before,
                    after=(
                        guarded_mutation.after
                        if guarded_mutation is not None
                        else None
                    ),
                )
        except GuardedKeywordIdentityCollision as exc:
            if already_applied:
                return self._mark_projection_failed(envelope, store=store, exc=exc, record_status=False)
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="superseded",
            )
            return MaterializationResult(status="applied")
        except MergedKeywordIdentityConflict:
            result = MaterializationResult(
                status="conflict",
                conflict_type="whole_object_conflict",
                message="Keyword identity was merged",
                metadata={"reason": "keyword_merged"},
            )
            if not already_applied:
                store.mark_envelope_apply_status(
                    envelope.server_cursor,
                    apply_status="conflict",
                    apply_error_code="whole_object_conflict",
                    apply_error_message=result.message,
                )
            return result
        except KeywordPublicationCommittedCleanupError:
            logger.warning("Notes organization product projection committed but checkout cleanup failed")
        except Exception as exc:  # noqa: BLE001 - product failures remain replayable.
            return self._mark_projection_failed(envelope, store=store, exc=exc, record_status=not already_applied)

        if already_applied:
            return MaterializationResult(status="applied")
        try:
            object_revision = self._next_object_revision(envelope, current_state)
            store.upsert_object_state(
                SyncObjectState(
                    dataset_id=envelope.dataset_id,
                    domain=envelope.domain,
                    object_id=object_id,
                    object_revision=object_revision,
                    object_hash=envelope.payload_hash or "",
                    latest_server_cursor=envelope.server_cursor,
                    deleted=envelope.operation == "tombstone",
                )
            )
            store.mark_envelope_apply_status(envelope.server_cursor, apply_status="applied")
        except Exception as exc:  # noqa: BLE001 - checkpoint failures remain replayable.
            return self._mark_projection_failed(envelope, store=store, exc=exc)
        return MaterializationResult(status="applied")

    @staticmethod
    def _mark_projection_failed(
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        exc: Exception,
        record_status: bool = True,
    ) -> MaterializationResult:
        message = _safe_error_message(exc)
        logger.warning(
            "Failed to materialize {} envelope {} for object {}: {}",
            envelope.domain,
            envelope.client_envelope_id,
            envelope.object_id,
            type(exc).__name__,
        )
        if record_status and envelope.server_cursor is not None:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code=_ERROR_CODE,
                apply_error_message=message,
            )
        return MaterializationResult(status="failed", error_code=_ERROR_CODE, message=message)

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
    if isinstance(exc, KeywordPublicationBusyError):
        return "Notes organization projection is busy; retry later"
    if isinstance(exc, ConflictError):
        return "Notes organization projection conflicts with existing state"
    if isinstance(
        exc,
        (CharactersRAGDBError, BackendDatabaseError, sqlite3.DatabaseError),
    ):
        return "Notes organization product database operation failed"
    return "Notes organization projection failed"


__all__ = ["NotesOrganizationMaterializer"]
