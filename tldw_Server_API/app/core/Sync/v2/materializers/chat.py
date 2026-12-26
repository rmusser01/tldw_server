from __future__ import annotations

"""Materialize Sync v2 chat envelopes into ChaChaNotes conversations and messages."""

from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    KeywordPublicationBusyError,
    KeywordPublicationCommittedCleanupError,
)

from ..errors import SyncMaterializationContractError
from ..models import SyncDomain, SyncEnvelope, SyncEnvelopeCreate, SyncObjectState, workspace_tags_ready
from ..store import SyncV2Store
from .base import MaterializationResult, require_outside_product_publication
from .guarded_product_mutation import GuardedProductMutation
from .satisfied_tombstone import is_foreign_device_tombstone, satisfied_result, unheld_tombstone_outcome

# Recorded on a conflict that is closed because its tombstone turned out to be satisfied.
SATISFIED_TOMBSTONE_NOTE = "tombstone_of_message_the_dataset_never_held"


@dataclass(slots=True)
class ChatConversationMaterializer:
    """Apply `chat.conversation` upserts and tombstones to ChaChaNotes."""

    note_db: CharactersRAGDB
    domain: SyncDomain = "chat.conversation"

    def foreign_device_tombstone(self, store: SyncV2Store, envelope: SyncEnvelopeCreate) -> bool:
        """Return whether the push must refuse this device tombstone without blocking the dataset.

        True for a chat another dataset of the owner holds, or a native chat
        Sync cannot carry. Read-only.
        """

        return is_foreign_device_tombstone(
            store,
            envelope,
            check_other_datasets=True,
            product_is_foreign=lambda: self.note_db.unsynced_conversation_is_foreign(
                conversation_id=str(envelope.object_id),
                sync_client_id=_projection_client_id(self.note_db),
            ),
        )

    def apply(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
    ) -> MaterializationResult:
        """Project one accepted conversation envelope and record apply status."""

        if guarded_mutation is not None:
            raise SyncMaterializationContractError()
        if envelope.domain != self.domain:
            return MaterializationResult(status="skipped")
        require_outside_product_publication(self.note_db)
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code="chat_projection_failed",
                message="Stored Sync envelope is missing a server cursor",
            )

        object_id = envelope.object_id
        if not isinstance(object_id, str) or not object_id:
            message = f"Stored {self.domain} envelope requires a non-empty string object ID"
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code="chat_projection_failed",
                apply_error_message=message,
            )
            return MaterializationResult(
                status="failed",
                error_code="chat_projection_failed",
                message=message,
            )

        current_state = store.get_object_state(envelope.dataset_id, envelope.domain, object_id)
        if _is_already_materialized(envelope, current_state):
            return _complete_already_materialized(
                envelope,
                store=store,
                error_code="chat_projection_failed",
            )
        if envelope.operation == "tombstone" and current_state is None:
            return self._apply_unheld_tombstone(
                envelope, object_id=object_id, server_cursor=envelope.server_cursor, store=store
            )

        conflict = _detect_whole_object_conflict(
            envelope,
            current_state,
            conflict_message="chat.conversation base state does not match the current server projection",
        )
        if conflict is not None:
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="conflict",
                apply_error_code="whole_object_conflict",
                apply_error_message=conflict.message,
            )
            return conflict

        object_revision = _next_object_revision(envelope, current_state)
        object_hash = envelope.payload_hash or ""
        try:
            try:
                if envelope.device_id == "server-origin" and envelope.routing_metadata.get("source") == "workspace-auto-tag":
                    # A dependency witness, never authority to reconstruct a native chat.
                    dataset = store.get_dataset(envelope.dataset_id)
                    if (dataset is None or not workspace_tags_ready(dataset)
                            or dataset.owner_user_id != self.note_db.owner_user_id
                            or envelope.operation != "upsert" or envelope.payload.get("workspace_id") != dataset.workspace_id):
                        raise ValueError("Workspace tag parent changed")
                    with self.note_db._keyword_publication() as conn:
                        NotesOrganizationSyncStore(self.note_db).require_workspace_tag_subject(
                            conn, object_id, envelope.payload,
                        )
                elif envelope.operation == "upsert":
                    # The payload is the whole chat. One that names no assistant is a plain
                    # chat and is stored as one: an invented persona would not exist, and
                    # every persona check on the chat would then answer ``persona_not_found``.
                    payload = _conversation_payload(envelope.payload, self.note_db)
                    self.note_db.upsert_conversation_from_sync(
                        conversation_id=object_id,
                        title=payload.get("title"),
                        created_at=payload.get("created_at"),
                        sync_client_id=_projection_client_id(self.note_db),
                        object_revision=object_revision,
                        object_hash=object_hash,
                        root_id=payload.get("root_id"),
                        assistant_kind=payload.get("assistant_kind"),
                        assistant_id=payload.get("assistant_id"),
                        character_id=payload.get("character_id"),
                        persona_memory_mode=payload.get("persona_memory_mode"),
                        state=payload.get("state"),
                        topic_label=payload.get("topic_label"),
                        cluster_id=payload.get("cluster_id"),
                        source=payload.get("source"),
                        external_ref=payload.get("external_ref"),
                        rating=payload.get("rating"),
                        scope_type=payload.get("scope_type"),
                        workspace_id=payload.get("workspace_id"),
                    )
                elif envelope.operation == "tombstone":
                    self.note_db.tombstone_conversation_from_sync(
                        conversation_id=object_id,
                        sync_client_id=_projection_client_id(self.note_db),
                        object_revision=object_revision,
                        object_hash=object_hash,
                    )
                else:
                    raise ValueError(f"Unsupported chat.conversation operation: {envelope.operation}")
            except KeywordPublicationCommittedCleanupError:
                logger.warning("Chat conversation product projection committed but checkout cleanup failed")

            _record_applied_state(
                store=store,
                envelope=envelope,
                object_id=object_id,
                server_cursor=envelope.server_cursor,
                object_revision=object_revision,
                object_hash=object_hash,
                deleted=envelope.operation == "tombstone",
            )
        except Exception as exc:
            logger.warning(
                "Failed to materialize chat.conversation envelope {} for object {}: {}",
                envelope.client_envelope_id,
                envelope.object_id,
                type(exc).__name__,
            )
            error_code = "sync_projection_busy" if isinstance(exc, KeywordPublicationBusyError) else "chat_projection_failed"
            error_message = _safe_error_message(exc)
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code=error_code,
                apply_error_message=error_message,
            )
            return MaterializationResult(
                status="failed",
                error_code=error_code,
                message=error_message,
            )

        return MaterializationResult(status="applied")

    def _apply_unheld_tombstone(
        self,
        envelope: SyncEnvelope,
        *,
        object_id: str,
        server_cursor: int,
        store: SyncV2Store,
    ) -> MaterializationResult:
        """Apply a tombstone of a chat the dataset holds no state for as already satisfied (§5.4).

        The chat is gone for this dataset, which is all the tombstone asks for.
        It is recorded as tombstoned and a copy the owner kept outside Sync is
        soft-deleted. A base, if the tombstone names one, refers to history that
        never reached a projection here, so it changes nothing. A chat that other
        Sync history holds, or that Sync cannot carry, is a conflict.
        """

        object_revision = _next_object_revision(envelope, None)
        object_hash = envelope.payload_hash or ""

        def delete_copy() -> str:
            # Keep the actual outcome even if the confirmed product commit's cleanup fails.
            outcome = None
            try:
                with self.note_db._keyword_publication():
                    outcome = self.note_db.tombstone_unsynced_conversation_from_sync(
                        conversation_id=object_id,
                        sync_client_id=_projection_client_id(self.note_db),
                        object_revision=object_revision,
                        object_hash=object_hash,
                    )
            except KeywordPublicationCommittedCleanupError:
                if outcome is None:
                    raise
                logger.warning("Chat conversation tombstone product transaction committed but checkout cleanup failed")
            return outcome

        try:
            outcome = unheld_tombstone_outcome(store, envelope, delete_copy=delete_copy)
            if outcome == "foreign":
                conflict = _conflict_result(
                    reason="missing_server_object",
                    envelope=envelope,
                    current_state=None,
                    conflict_type="whole_object_conflict",
                    message="chat.conversation tombstone names a chat that other Sync history holds",
                )
                store.mark_envelope_apply_status(
                    server_cursor,
                    apply_status="conflict",
                    apply_error_code="whole_object_conflict",
                    apply_error_message=conflict.message,
                )
                return conflict
            _record_applied_state(
                store=store,
                envelope=envelope,
                object_id=object_id,
                server_cursor=server_cursor,
                object_revision=object_revision,
                object_hash=object_hash,
                deleted=True,
            )
        except Exception as exc:  # noqa: BLE001 - projection failures are persisted for replay
            logger.warning(
                "Failed to apply chat.conversation tombstone {} for object {} without Sync state: {}",
                envelope.client_envelope_id,
                envelope.object_id,
                type(exc).__name__,
            )
            error_code = "sync_projection_busy" if isinstance(exc, KeywordPublicationBusyError) else "chat_projection_failed"
            error_message = _safe_error_message(exc)
            store.mark_envelope_apply_status(
                server_cursor,
                apply_status="failed",
                apply_error_code=error_code,
                apply_error_message=error_message,
            )
            return MaterializationResult(
                status="failed",
                error_code=error_code,
                message=error_message,
            )
        return satisfied_result(envelope)


@dataclass(slots=True)
class ChatMessageMaterializer:
    """Apply `chat.message` appends and tombstones to ChaChaNotes."""

    note_db: CharactersRAGDB
    domain: SyncDomain = "chat.message"
    file_service: Any = None

    def foreign_device_tombstone(self, store: SyncV2Store, envelope: SyncEnvelopeCreate) -> bool:
        """Return whether the push must refuse this device tombstone without blocking the dataset.

        True for a message row that carries other Sync history, as the apply
        rule (#3198) decides from the row's own metadata. Read-only.
        """

        return is_foreign_device_tombstone(
            store,
            envelope,
            check_other_datasets=False,
            product_is_foreign=lambda: self.note_db.unsynced_message_is_foreign(
                stable_message_id=str(envelope.object_id),
                sync_client_id=_projection_client_id(self.note_db),
                object_hash=envelope.payload_hash or "",
            ),
        )

    def apply(
        self,
        envelope: SyncEnvelope,
        *,
        store: SyncV2Store,
        guarded_mutation: GuardedProductMutation | None = None,
    ) -> MaterializationResult:
        """Project one accepted message envelope and record apply status."""

        if guarded_mutation is not None:
            raise SyncMaterializationContractError()
        if envelope.domain != self.domain:
            return MaterializationResult(status="skipped")
        if envelope.server_cursor is None:
            return MaterializationResult(
                status="failed",
                error_code="chat_projection_failed",
                message="Stored Sync envelope is missing a server cursor",
            )

        object_id = envelope.object_id
        if not isinstance(object_id, str) or not object_id:
            message = f"Stored {self.domain} envelope requires a non-empty string object ID"
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code="chat_projection_failed",
                apply_error_message=message,
            )
            return MaterializationResult(
                status="failed",
                error_code="chat_projection_failed",
                message=message,
            )

        current_state = store.get_object_state(envelope.dataset_id, envelope.domain, object_id)
        # A recorded conflict stands when the envelope is projected again. The one exception
        # is a tombstone of a message the dataset still holds no state for: that conflict
        # came from the rule this materializer no longer applies, so it is settled below.
        if envelope.apply_status == "conflict" and not (
            envelope.operation == "tombstone" and current_state is None
        ):
            return _message_conflict_result(envelope, current_state=current_state)
        if _is_already_materialized(envelope, current_state):
            return _complete_already_materialized(
                envelope,
                store=store,
                error_code="chat_projection_failed",
            )

        object_revision = _next_object_revision(envelope, current_state)
        object_hash = envelope.payload_hash or ""
        try:
            if envelope.operation == "append":
                if current_state is not None and current_state.deleted:
                    result = _message_conflict_result(
                        envelope,
                        current_state=current_state,
                        conflict_type="message_deleted_conflict",
                        message="chat.message append cannot resurrect a tombstoned message",
                    )
                    store.mark_envelope_apply_status(
                        envelope.server_cursor,
                        apply_status="conflict",
                        apply_error_code="message_deleted_conflict",
                        apply_error_message=result.message,
                    )
                    return result
                payload = _message_payload(envelope.payload)
                file_kwargs = {}
                if envelope.adapter_version == 2:
                    from ..chat_files import bound_files
                    dataset = store.get_dataset(envelope.dataset_id)
                    file_kwargs["original_files"] = bound_files(
                        self.file_service, store, dataset, object_id, payload, read=True,
                    )
                elif "attachments" in payload:
                    raise ValueError("Chat originals require adapter version 2")
                divergent_stable_id = current_state is not None and current_state.object_hash != object_hash
                append_result = self.note_db.append_message_from_sync(
                    stable_message_id=object_id,
                    conversation_id=payload["conversation_id"],
                    sender=payload["sender"],
                    content=payload.get("content"),
                    timestamp=payload.get("timestamp"),
                    sync_client_id=_projection_client_id(self.note_db),
                    object_revision=object_revision,
                    payload_hash=object_hash,
                    parent_message_id=payload.get("parent_message_id"),
                    ranking=payload.get("ranking"),
                    projection_message_id=_conflict_projection_id(envelope) if divergent_stable_id else None,
                    **file_kwargs,
                )
                if divergent_stable_id or append_result["conflict"]:
                    result = _message_conflict_result(
                        envelope,
                        current_state=current_state,
                        projection_message_id=str(append_result["message_id"]),
                    )
                    store.mark_envelope_apply_status(
                        envelope.server_cursor,
                        apply_status="conflict",
                        apply_error_code="message_stable_id_conflict",
                        apply_error_message=result.message,
                    )
                    return result
                deleted = False
            elif envelope.operation == "tombstone":
                # A message the dataset holds no state for is already gone, which is all a
                # tombstone asks for. It is applied as a no-op (and a copy kept outside Sync
                # is deleted with it) instead of being rejected: a rejection blocks the
                # dataset and keeps the delete from every other device.
                satisfied = current_state is None and (
                    self.note_db.tombstone_unsynced_message_from_sync(
                        stable_message_id=object_id,
                        sync_client_id=_projection_client_id(self.note_db),
                        object_revision=object_revision,
                        object_hash=object_hash,
                    )
                    != "foreign"
                )
                if not satisfied:
                    conflict = _detect_message_tombstone_conflict(envelope, current_state)
                    if conflict is not None:
                        store.mark_envelope_apply_status(
                            envelope.server_cursor,
                            apply_status="conflict",
                            apply_error_code=conflict.conflict_type or "message_base_conflict",
                            apply_error_message=conflict.message,
                        )
                        return conflict
                    self.note_db.tombstone_message_from_sync(
                        stable_message_id=object_id,
                        sync_client_id=_projection_client_id(self.note_db),
                        object_revision=object_revision,
                        object_hash=current_state.object_hash if current_state is not None else object_hash,
                    )
                deleted = True
            else:
                raise ValueError(f"Unsupported chat.message operation: {envelope.operation}")

            _record_applied_state(
                store=store,
                envelope=envelope,
                object_id=object_id,
                server_cursor=envelope.server_cursor,
                object_revision=object_revision,
                object_hash=object_hash,
                deleted=deleted,
            )
        except Exception as exc:
            logger.warning(
                "Failed to materialize chat.message envelope {} for object {}: {}",
                envelope.client_envelope_id,
                envelope.object_id,
                type(exc).__name__,
            )
            store.mark_envelope_apply_status(
                envelope.server_cursor,
                apply_status="failed",
                apply_error_code="chat_projection_failed",
                apply_error_message=_safe_error_message(exc),
            )
            return MaterializationResult(
                status="failed",
                error_code="chat_projection_failed",
                message=_safe_error_message(exc),
            )

        if envelope.apply_status == "conflict":
            # Only the satisfied tombstone gets this far with a recorded conflict.
            return MaterializationResult(status="applied", metadata={"settles_conflict": SATISFIED_TOMBSTONE_NOTE})
        return MaterializationResult(status="applied")


def _record_applied_state(
    *,
    store: SyncV2Store,
    envelope: SyncEnvelope,
    object_id: str,
    server_cursor: int,
    object_revision: int,
    object_hash: str,
    deleted: bool,
) -> None:
    store.upsert_object_state(
        SyncObjectState(
            dataset_id=envelope.dataset_id,
            domain=envelope.domain,
            object_id=object_id,
            object_revision=object_revision,
            object_hash=object_hash,
            latest_server_cursor=server_cursor,
            deleted=deleted,
        )
    )
    store.mark_envelope_apply_status(server_cursor, apply_status="applied")


def _complete_already_materialized(
    envelope: SyncEnvelope,
    *,
    store: SyncV2Store,
    error_code: str,
) -> MaterializationResult:
    try:
        store.mark_envelope_apply_status(envelope.server_cursor or 0, apply_status="applied")
    except Exception as exc:
        logger.warning(
            "Failed to complete chat apply status for envelope {} on object {}: {}",
            envelope.client_envelope_id,
            envelope.object_id,
            type(exc).__name__,
        )
        store.mark_envelope_apply_status(
            envelope.server_cursor or 0,
            apply_status="failed",
            apply_error_code=error_code,
            apply_error_message=_safe_error_message(exc),
        )
        return MaterializationResult(
            status="failed",
            error_code=error_code,
            message=_safe_error_message(exc),
        )
    return MaterializationResult(status="applied")


def _detect_whole_object_conflict(
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
    *,
    conflict_message: str,
) -> MaterializationResult | None:
    base_values = (
        envelope.base_server_cursor,
        envelope.base_object_revision,
        envelope.base_object_hash,
    )
    has_base = all(value is not None for value in base_values)
    if current_state is None:
        if any(value is not None for value in base_values):
            return _conflict_result(
                reason="missing_server_object",
                envelope=envelope,
                current_state=None,
                conflict_type="whole_object_conflict",
                message=conflict_message,
            )
        return None
    if not has_base:
        return _conflict_result(
            reason="missing_base_state",
            envelope=envelope,
            current_state=current_state,
            conflict_type="whole_object_conflict",
            message=conflict_message,
        )
    if envelope.operation == "upsert" and current_state.deleted:
        return _conflict_result(
            reason="server_object_deleted",
            envelope=envelope,
            current_state=current_state,
            conflict_type="whole_object_conflict",
            message=conflict_message,
        )
    if (
        envelope.base_server_cursor != current_state.latest_server_cursor
        or envelope.base_object_revision != current_state.object_revision
        or envelope.base_object_hash != current_state.object_hash
    ):
        return _conflict_result(
            reason="stale_base_state",
            envelope=envelope,
            current_state=current_state,
            conflict_type="whole_object_conflict",
            message=conflict_message,
        )
    return None


def _detect_message_tombstone_conflict(
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
) -> MaterializationResult | None:
    base_values = (
        envelope.base_server_cursor,
        envelope.base_object_revision,
        envelope.base_object_hash,
    )
    has_base = all(value is not None for value in base_values)
    if current_state is None:
        return _conflict_result(
            reason="missing_server_message",
            envelope=envelope,
            current_state=None,
            conflict_type="message_base_conflict",
            message="chat.message tombstone requires an existing server message base state",
        )
    if not has_base:
        return _conflict_result(
            reason="missing_base_state",
            envelope=envelope,
            current_state=current_state,
            conflict_type="message_base_conflict",
            message="chat.message tombstone requires base server cursor, revision, and hash",
        )
    if (
        envelope.base_server_cursor != current_state.latest_server_cursor
        or envelope.base_object_revision != current_state.object_revision
        or envelope.base_object_hash != current_state.object_hash
    ):
        return _conflict_result(
            reason="stale_base_state",
            envelope=envelope,
            current_state=current_state,
            conflict_type="message_base_conflict",
            message="chat.message tombstone base state does not match the current server projection",
        )
    return None


def _message_conflict_result(
    envelope: SyncEnvelope,
    *,
    current_state: SyncObjectState | None,
    projection_message_id: str | None = None,
    conflict_type: str = "message_stable_id_conflict",
    message: str = "chat.message stable message ID was reused with a different payload hash",
) -> MaterializationResult:
    metadata: dict[str, object] = {
        "stable_message_id": envelope.object_id,
        "incoming_payload_hash": envelope.payload_hash or "",
    }
    if projection_message_id is not None:
        metadata["projection_message_id"] = projection_message_id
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
        conflict_type=conflict_type,
        message=message,
        metadata=metadata,
    )


def _conflict_result(
    *,
    reason: str,
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
    conflict_type: str,
    message: str,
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
        conflict_type=conflict_type,
        message=message,
        metadata=metadata,
    )


def _conversation_payload(payload: dict[str, Any], note_db: CharactersRAGDB) -> dict[str, Any]:
    """Read the retired Sync placeholder persona in a payload as no assistant.

    Older projections stored a chat with no assistant as persona ``sync-v2``, and
    an upsert built from such a row put that identity in the log. A device can
    echo it and a replay meets it again. Stored as sent it would bring back the
    placeholder the ChaChaNotes migration cleared, so it is projected as a plain
    chat, unless the owner really has a persona with that id.
    """
    if not note_db.conversation_store.is_retired_sync_placeholder_assistant(
        assistant_kind=payload.get("assistant_kind"),
        assistant_id=payload.get("assistant_id"),
        character_id=payload.get("character_id"),
    ):
        return payload
    return {**payload, "assistant_kind": None, "assistant_id": None, "persona_memory_mode": None}


def _message_payload(payload: dict[str, Any]) -> dict[str, Any]:
    conversation_id = payload.get("conversation_id")
    sender = payload.get("sender")
    content = payload.get("content", payload.get("body", ""))
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("chat.message payload requires a non-empty conversation_id")
    if not isinstance(sender, str) or not sender.strip():
        raise ValueError("chat.message payload requires a non-empty sender")
    if not isinstance(content, str):
        raise ValueError("chat.message payload content must be a string")
    return {
        **payload,
        "conversation_id": conversation_id,
        "sender": sender,
        "content": content,
    }


def _projection_client_id(note_db: CharactersRAGDB) -> str:
    return str(note_db.client_id)


def _next_object_revision(envelope: SyncEnvelope, current_state: SyncObjectState | None) -> int:
    if envelope.object_revision is not None:
        return envelope.object_revision
    if current_state is None:
        return 1
    return current_state.object_revision + 1


def _is_already_materialized(
    envelope: SyncEnvelope,
    current_state: SyncObjectState | None,
) -> bool:
    if envelope.server_cursor is None or current_state is None:
        return False
    if current_state.latest_server_cursor != envelope.server_cursor:
        return False
    if envelope.object_revision is not None and current_state.object_revision != envelope.object_revision:
        return False
    if current_state.object_hash != (envelope.payload_hash or ""):
        return False
    return current_state.deleted == (envelope.operation == "tombstone")


def _conflict_projection_id(envelope: SyncEnvelope) -> str:
    return f"{envelope.object_id}__sync_conflict__{envelope.server_cursor}"


def _safe_error_message(exc: Exception) -> str:
    message = str(exc).strip()
    return message[:200] if message else type(exc).__name__


__all__ = ["ChatConversationMaterializer", "ChatMessageMaterializer"]
