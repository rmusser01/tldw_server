"""First-link capture for explicitly selected personal Chat conversations and messages."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from tldw_Server_API.app.core.Sync_Contracts.manual_products import selected_for_device
from tldw_Server_API.app.core.Sync_Contracts.models import normalize_sync_timestamp

from . import chat_files
from .adapters import AdapterRejected, SyncAdapterContext
from .errors import SyncStoreError
from .materializers.satisfied_tombstone import held_by_another_dataset, other_datasets_of_owner
from .models import (
    SyncDataset,
    SyncDevice,
    SyncDomain,
    SyncEnvelope,
    SyncEnvelopeCreate,
    SyncObjectState,
)

if TYPE_CHECKING:
    from .service import SyncV2Service

CHAT_DOMAINS: tuple[SyncDomain, ...] = ("chat.conversation", "chat.message")
ChatPhase = Literal["conversations", "messages"]
_CONVERSATION_FIELDS = (
    "title",
    "assistant_kind",
    "assistant_id",
    "character_id",
    "persona_memory_mode",
    "state",
    "topic_label",
    "cluster_id",
    "source",
    "external_ref",
    "rating",
    "client_id",
    "workspace_id",
)
_CONVERSATION_WIRE_FIELDS = {*_CONVERSATION_FIELDS, "created_at", "root_id", "scope_type"}

# IDs are paged independently of mutable timestamps and message bodies. Snapshot
# reads never fetch image bytes or native fork bundle contents.
_CONVERSATIONS = """
    SELECT c.id, c.root_id, c.title, c.state, c.topic_label, c.cluster_id, c.source, c.external_ref,
           c.rating, c.created_at, c.client_id, c.version, c.deleted, c.assistant_kind, c.assistant_id,
           c.persona_memory_mode, c.character_id, c.scope_type, c.workspace_id,
           (c.parent_conversation_id IS NOT NULL OR c.forked_from_message_id IS NOT NULL
            OR c.required_projection_version IS NOT NULL OR c.native_bundle_json IS NOT NULL
            OR c.native_creation_operation_kind IS NOT NULL OR c.native_creation_operation_id IS NOT NULL
            OR c.assistant_startup_json IS NOT NULL
            OR EXISTS (SELECT 1 FROM conversation_behavior_snapshots b WHERE b.conversation_id=c.id)
            OR EXISTS (SELECT 1 FROM conversation_history_projections p WHERE p.conversation_id=c.id)
            OR EXISTS (SELECT 1 FROM document_chat_links d WHERE d.conversation_id=c.id)
            OR EXISTS (SELECT 1 FROM conversation_keywords k WHERE k.conversation_id=c.id)
            OR EXISTS (SELECT 1 FROM conversation_settings s WHERE s.conversation_id=c.id
                       AND s.settings_json IS NOT NULL AND s.settings_json NOT IN ('', '{}'))) AS has_sidecar
      FROM conversations c
     WHERE c.client_id=? AND c.scope_type='global' AND c.id>?
     ORDER BY c.id LIMIT ?
"""
_MESSAGES = """
    SELECT m.id, m.conversation_id, m.parent_message_id, m.sender, m.content, m.timestamp, m.ranking,
           m.client_id, m.version, m.deleted, c.deleted AS conversation_deleted, c.client_id AS owner_id,
           (m.image_data IS NOT NULL OR m.image_mime_type IS NOT NULL
            OR EXISTS (SELECT 1 FROM message_images i WHERE i.message_id=m.id)) AS has_image,
           EXISTS (SELECT 1 FROM message_files f WHERE f.message_id=m.id) AS has_files,
           meta.tool_calls_json, meta.extra_json
      FROM messages m JOIN conversations c ON c.id=m.conversation_id
      LEFT JOIN message_metadata meta ON meta.message_id=m.id
     WHERE c.client_id=? AND c.scope_type='global' AND m.id>?
     ORDER BY m.id LIMIT ?
"""


def conversation_payload(row: Mapping[str, Any]) -> dict[str, object]:
    """Describe the canonical whole conversation shared by the native and first-link writers."""
    payload = {field: row.get(field) for field in _CONVERSATION_FIELDS}
    payload.update(root_id=row.get("root_id") or row.get("id"), scope_type=row.get("scope_type") or "global")
    if row.get("created_at") is not None:
        payload["created_at"] = normalize_sync_timestamp(row["created_at"])
    return payload


def message_payload(row: Mapping[str, Any], owner_id: str) -> dict[str, object]:
    """Describe one plaintext message, retaining its parent, timestamp and optional rank."""
    timestamp = row.get("timestamp")
    payload: dict[str, object] = {
        "conversation_id": row["conversation_id"],
        "parent_message_id": row.get("parent_message_id"),
        "sender": row["sender"],
        "content": row.get("content") or "",
        "timestamp": timestamp if isinstance(timestamp, str) else normalize_sync_timestamp(timestamp),
        "client_id": owner_id,
    }
    if row.get("ranking") is not None:
        payload["ranking"] = row["ranking"]
    return payload


def _selected(device: SyncDevice) -> bool:
    return device.client_type == "chatbook" and set(CHAT_DOMAINS).issubset(
        device.capabilities.get("requested_domains", [])
    )


def available(service: SyncV2Service, dataset: SyncDataset | None) -> bool:
    """Advertise only qualified materializers, writable v1 adapters and a server-trusted personal library."""
    from .materializers.chat import ChatConversationMaterializer, ChatMessageMaterializer

    db = getattr(service.materializers.get("chat.conversation"), "note_db", None)
    messages = service.materializers.get("chat.message")
    return (
        service.settings.server_trusted_encryption.ready
        and "server_trusted_v1" in service.settings.encryption_policies
        and set(CHAT_DOMAINS).issubset(service.settings.supported_domains)
        and {"upsert", "tombstone"}.issubset(service.settings.operations.get("chat.conversation", ()))
        and {"append", "tombstone"}.issubset(service.settings.operations.get("chat.message", ()))
        and isinstance(service.materializers.get("chat.conversation"), ChatConversationMaterializer)
        and isinstance(messages, ChatMessageMaterializer)
        and messages.note_db is db
        and all(service.adapters.has_domain(d) and service.adapters.supports_version(d, 1) for d in CHAT_DOMAINS)
        and (
            dataset is None
            or (
                dataset.scope_type == "personal"
                and dataset.encryption_policy == "server_trusted_v1"
                and dataset.metadata.get("default_personal") is True
                and dataset.metadata.get("client_family") == "chatbook"
                and set(CHAT_DOMAINS).issubset(dataset.domains)
                and str(db.owner_user_id) == dataset.owner_user_id
            )
        )
    )


def qualify_peer_chat_write(
    service: SyncV2Service,
    dataset: SyncDataset,
    device: SyncDevice,
    envelope: SyncEnvelopeCreate,
    *,
    replay: bool,
) -> AdapterRejected | None:
    """Refuse lossy v1 projections and independent native IDs before accepting a peer write."""
    binary = envelope.domain == "chat.message" and (envelope.adapter_version == 2 or "attachments" in envelope.payload)
    if binary:
        try:
            if not (envelope.operation == "append" and envelope.schema_version == envelope.adapter_version == 2
                    and _selected(device) and chat_files.selected(device, dataset) and chat_files.available(service, dataset)
                    and envelope.parent_id == envelope.payload.get("conversation_id")):
                raise ValueError("Chat files require a negotiated adapter")
            from .server_origin import canonical_payload_hash
            digest, size = canonical_payload_hash(envelope.payload)
            if envelope.payload_hash != digest or envelope.payload_size_bytes not in (None, size):
                raise ValueError("Chat attachment envelope hash is invalid")
            chat_files.bound_files(service, service.store, dataset, envelope.object_id, envelope.payload, read=False)
        except (ValueError, SyncStoreError):
            return AdapterRejected(client_envelope_id=envelope.client_envelope_id, error_code="chat_attachment_unavailable",
                                   message="Chat original or its product parent is unavailable", retryable=True)
    if replay or envelope.domain not in CHAT_DOMAINS or not _selected(device) or not available(service, dataset):
        return None
    payload = envelope.payload
    unsupported = False
    if envelope.domain == "chat.conversation" and envelope.operation == "upsert":
        unsupported = bool(payload.keys() - _CONVERSATION_WIRE_FIELDS) or (
            payload.get("scope_type", "global") != "global"
            or any(
                payload.get(key) is not None
                for key in (
                    "workspace_id",
                    "assistant_kind",
                    "assistant_id",
                    "character_id",
                    "persona_memory_mode",
                )
            )
        )
    elif envelope.domain == "chat.message" and envelope.operation == "append":
        allowed = {"conversation_id", "parent_message_id", "sender", "content", "timestamp", "ranking", "client_id"}
        if binary:
            allowed.add("attachments")
        unsupported = bool(payload.keys() - allowed) or (
            envelope.parent_id != payload.get("conversation_id")
            or str(payload.get("sender")).casefold() not in {"user", "assistant", "system"}
            or not isinstance(payload.get("content"), str)
        )
    if unsupported or envelope.object_id is None:
        return AdapterRejected(
            client_envelope_id=envelope.client_envelope_id,
            error_code="chat_content_unsupported",
            message="This Chat record contains fields outside the personal plaintext contract",
        )
    if service.store.get_object_state(dataset.dataset_id, envelope.domain, envelope.object_id) is not None:
        return None
    from .materializers.chat import ChatConversationMaterializer, ChatMessageMaterializer

    materializer = service.materializers[envelope.domain]
    if not isinstance(materializer, (ChatConversationMaterializer, ChatMessageMaterializer)):
        raise SyncStoreError("Chat materializer unavailable")
    db = materializer.note_db
    sql = (
        "SELECT id FROM conversations WHERE id=?"
        if envelope.domain == "chat.conversation"
        else "SELECT id FROM messages WHERE id=?"
    )
    if db.execute_query(sql, (envelope.object_id,), read_only=True).fetchone() or held_by_another_dataset(
        service.store, dataset_id=dataset.dataset_id, domain=envelope.domain, object_id=envelope.object_id
    ):
        return AdapterRejected(
            client_envelope_id=envelope.client_envelope_id,
            error_code="chat_adoption_required",
            message="An existing chat record requires first-link review",
        )
    return None


def _has_authored_message_sidecar(row: Mapping[str, Any], *, allow_files: bool = False) -> bool:
    if ((row["has_image"] or row["has_files"]) and not allow_files) or str(row["sender"]).lower() not in {"user", "assistant", "system"}:
        return True
    try:
        tools = json.loads(row["tool_calls_json"] or "null")
        extra = json.loads(row["extra_json"] or "{}")
    except (TypeError, ValueError):
        return True
    return bool(tools) or not isinstance(extra, dict) or bool(extra.keys() - {"sync_v2"})


def _same_projection(
    row: Mapping[str, Any],
    head: SyncEnvelope | None,
    state: SyncObjectState | None,
    payload: Mapping[str, object],
) -> bool:
    if (
        head is None
        or state is None
        or head.apply_status != "applied"
        or state.latest_server_cursor != head.server_cursor
        or state.object_revision != row["version"]
        or state.object_hash != head.payload_hash
        or state.deleted != bool(row["deleted"])
    ):
        return False
    if state.deleted:
        return head.operation == "tombstone"
    # An older device create may omit native defaults and client_id is local provenance.
    for key, value in head.payload.items():
        actual = payload.get(key)
        if key in {"created_at", "timestamp"}:
            if normalize_sync_timestamp(actual) != normalize_sync_timestamp(value):
                return False
        elif key != "client_id" and actual != value:
            return False
    return True


def _require_chat_binding(service: SyncV2Service, user_id: str, dataset_id: str, device_id: str) -> SyncDataset:
    device = service._require_registered_device(user_id, device_id)
    dataset = service._require_dataset_access(user_id=user_id, dataset_id=dataset_id)
    default = service._profile_manager()._default_personal_dataset(user_id)
    if (not _selected(device) or not selected_for_device(dataset.metadata, device_id, CHAT_DOMAINS)
            or not available(service, dataset) or default is None or default.dataset_id != dataset_id):
        raise SyncStoreError("Chat library was not found or is not accessible")
    return dataset


def chat_frontier(
    service: SyncV2Service,
    *,
    user_id: str,
    dataset_id: str,
    device_id: str,
    witness_cursor: int | None = None,
) -> dict[str, object]:
    """Return the non-echo Chat frontier and, when requested, verify an exact prior own write."""
    dataset = _require_chat_binding(service, user_id, dataset_id, device_id)
    with service.store.projection_fence(dataset_id, CHAT_DOMAINS) as guarded:
        device = guarded.get_device(user_id, device_id)
        if device is None or device.status != "active" or not _selected(device):
            raise SyncStoreError("Chat library was not found or is not accessible")
        result = {
            "dataset_id": dataset_id,
            "device_id": device_id,
            "through_server_cursor": guarded.get_chat_first_link_frontier(dataset_id, device_id),
        }
        if chat_files.selected(device, dataset) and chat_files.available(service, dataset):
            result["initial_pull_cursor"] = service._encode_pull_token(
                dataset_id=dataset_id, device_id=device_id, version_set=service._pull_version_set(device),
                watermarks=dict.fromkeys(service._pull_adapter_streams(device, CHAT_DOMAINS), 0),
            )
        if witness_cursor is not None:
            witness = guarded.get_envelope_by_server_cursor(witness_cursor)
            own_write = (
                witness is not None
                and witness.dataset_id == dataset_id
                and witness.device_id == device_id
                and witness.domain in CHAT_DOMAINS
                and (witness.adapter_version == 1 or (witness.adapter_version == 2 and chat_files.selected(device, dataset)))
                and witness.status == "accepted"
                and witness.apply_status == "applied"
            )
            result["witness_envelope_id"] = witness.client_envelope_id if own_write and witness is not None else None
        return result


def capture_page(
    service: SyncV2Service,
    *,
    user_id: str,
    dataset_id: str,
    device_id: str,
    phase: ChatPhase,
    after_id: str | None,
    limit: int,
) -> dict[str, object]:
    """Publish a bounded owner snapshot in parent-first order under the journal projection fence."""
    from .server_origin import AppliedServerOriginObject, record_applied_server_origin_object

    if phase not in {"conversations", "messages"} or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid Chat capture page")
    dataset = _require_chat_binding(service, user_id, dataset_id, device_id)
    from .materializers.chat import ChatConversationMaterializer

    materializer = service.materializers["chat.conversation"]
    if not isinstance(materializer, ChatConversationMaterializer):
        raise SyncStoreError("Chat materializer unavailable")
    db = materializer.note_db
    domain: SyncDomain = "chat.conversation" if phase == "conversations" else "chat.message"
    counts = dict.fromkeys(("captured", "projected", "held", "waiting"), 0)
    binary = chat_files.available(service, dataset) and chat_files.selected(service.store.get_device(user_id, device_id), dataset)
    prepared = {}
    pending_files = set()
    if binary and phase == "messages":
        # Byte I/O uses the ordinary quota-checked M2 transaction outside the journal fence.
        # Re-read originals below before claiming the journal snapshot.
        from tldw_Server_API.app.core.DB_Management.chacha.chat_files import read_files
        with db.transaction() as conn:
            candidates = conn.execute(_MESSAGES, (user_id, after_id or "", limit + 1)).fetchall()
        # A page may scan many plain IDs, or one native message with up to 32 MiB of originals.
        limit = next((i + 1 for i, row in enumerate(candidates[:limit]) if row["has_files"] or row["has_image"]), limit)
        for row in candidates[:limit]:
            if (row["deleted"] or row["conversation_deleted"] or not (row["has_files"] or row["has_image"])
                    or _has_authored_message_sidecar(row, allow_files=True)
                    or held_by_another_dataset(service.store, dataset_id=dataset_id, domain="chat.message", object_id=row["id"])
                    or not (parent := service.store.get_object_state(dataset_id, "chat.conversation", row["conversation_id"]))
                    or parent.deleted):
                continue
            try:
                with db.transaction() as conn:
                    files = read_files(conn, row["id"])
                prepared[row["id"]] = chat_files.publish_files(service, dataset_id, user_id, row["id"], files)
            except ValueError:
                continue
            except SyncStoreError:
                pending_files.add(row["id"])
    with service.store.projection_fence(dataset_id, CHAT_DOMAINS) as guarded:
        current_device = guarded.get_device(user_id, device_id)
        if current_device is None or current_device.status != "active" or not _selected(current_device):
            raise SyncStoreError("Chat library was not found or is not accessible")
        binary = binary and chat_files.selected(current_device, dataset)
        others = other_datasets_of_owner(guarded, dataset_id)
        context = SyncAdapterContext(
            get_head=lambda domain, object_id: guarded.get_current_head(dataset_id, domain, object_id),
            list_heads=lambda domain: service._list_current_heads_for_adapter(dataset_id, domain, store=guarded),
        )
        with db.transaction() as conn:
            rows = conn.execute(
                _CONVERSATIONS if phase == "conversations" else _MESSAGES, (user_id, after_id or "", limit + 1)
            ).fetchall()
            for raw in rows[:limit]:
                row = dict(raw)
                object_id = row["id"]
                parent_id = row.get("conversation_id")
                head = guarded.get_current_head(dataset_id, domain, object_id)
                state = guarded.get_object_state(dataset_id, domain, object_id)
                if (
                    not isinstance(object_id, str)
                    or not object_id.strip()
                    or held_by_another_dataset(
                        guarded, dataset_id=dataset_id, domain=domain, object_id=object_id, others=others
                    )
                ):
                    counts["held"] += 1
                    continue
                if phase == "conversations":
                    unsupported = row["has_sidecar"] or any(
                        row.get(k) is not None
                        for k in (
                            "assistant_kind",
                            "assistant_id",
                            "character_id",
                            "persona_memory_mode",
                            "workspace_id",
                        )
                    )
                    payload = conversation_payload(row)
                else:
                    unsupported = _has_authored_message_sidecar(row, allow_files=binary)
                    payload = message_payload(row, user_id)
                    if binary and object_id in pending_files:
                        counts["waiting"] += 1
                        continue
                    if binary and (row["has_files"] or row["has_image"]):
                        from tldw_Server_API.app.core.Sync_Contracts.chat_files import descriptors
                        try:
                            current = descriptors(dataset_id, object_id, read_files(conn, object_id))
                        except ValueError:
                            current = None
                        if not current or prepared.get(object_id) != current:
                            unsupported = True
                        else:
                            payload["attachments"] = current
                if unsupported:
                    counts["held"] += 1
                    continue
                if head is not None or state is not None:
                    counts["projected" if _same_projection(row, head, state, payload) else "held"] += 1
                    continue
                if row["deleted"] or row.get("conversation_deleted"):
                    counts["held"] += 1
                    continue
                if phase == "messages":
                    if parent_id is None:
                        counts["waiting"] += 1
                        continue
                    parents: list[tuple[SyncDomain, str]] = [("chat.conversation", parent_id)]
                    if row["parent_message_id"]:
                        parent = conn.execute(
                            "SELECT conversation_id FROM messages WHERE id=?", (row["parent_message_id"],)
                        ).fetchone()
                        if parent is None or parent["conversation_id"] != parent_id:
                            counts["held"] += 1
                            continue
                        parents.append(("chat.message", row["parent_message_id"]))
                    if any(
                        not (record := guarded.get_object_state(dataset_id, kind, key)) or record.deleted
                        for kind, key in parents
                    ):
                        counts["waiting"] += 1
                        continue
                record_applied_server_origin_object(
                    service,
                    guarded,
                    dataset,
                    AppliedServerOriginObject(
                        domain=domain,
                        operation="upsert" if phase == "conversations" else "append",
                        object_id=object_id,
                        parent_id=parent_id,
                        payload=payload,
                    ),
                    user_id=user_id,
                    source="chat-first-link",
                    context=context,
                    object_revision=row["version"],
                )
                counts["captured"] += 1
        frontier = guarded.get_chat_first_link_frontier(dataset_id, device_id)
    more = len(rows) > limit
    return {
        "dataset_id": dataset_id,
        "device_id": device_id,
        "counts": counts,
        "through_server_cursor": frontier,
        "next_phase": phase if more else ("messages" if phase == "conversations" else None),
        "next_after_id": rows[limit - 1]["id"] if more else None,
        "scan_complete": phase == "messages" and not more,
    }
