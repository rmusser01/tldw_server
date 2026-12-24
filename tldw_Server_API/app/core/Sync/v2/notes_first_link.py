"""Compare and explicitly capture retained Notes in the enrolled personal library."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

from .errors import SyncStoreError
from .materializers.satisfied_tombstone import held_by_another_dataset, other_datasets_of_owner
from .models import SyncDataset, SyncEnvelope, SyncEnvelopeCreate, SyncObjectState, validate_notes_note_upsert_payload
from .notes_provenance import (
    is_notes_provenance_bootstrap,
    notes_provenance_bootstrap_matches_source,
    source_note_payload,
)
from .store import SyncV2Store

if TYPE_CHECKING:
    from .service import SyncV2Service


def capture_existing_note_head(
    *,
    service: SyncV2Service,
    note_db: CharactersRAGDB,
    dataset: SyncDataset,
    user_id: str,
    note: Mapping[str, Any],
) -> str:
    """Record an inspected source revision without projecting it back onto the source."""
    from .server_origin_batch import ServerOriginMutationStep, capture_server_origin_mutation_batch

    if (
        dataset.owner_user_id != user_id
        or str(note_db.owner_user_id) != user_id
        or dataset.scope_type != "personal"
        or dataset.metadata.get("default_personal") is not True
        or dataset.metadata.get("client_family") != "chatbook"
        or dataset.encryption_policy != "server_trusted_v1"
        or "notes.note" not in dataset.domains
    ):
        raise SyncStoreError("notes_first_link_owner_mismatch")
    note_id = note["id"]
    if not isinstance(note_id, str) or not note_id.strip() or note_id != note_id.strip():
        return "divergent"
    if str(note.get("client_id")) != user_id or held_by_another_dataset(
        service.store, dataset_id=dataset.dataset_id, domain="notes.note", object_id=note_id
    ):
        return "held"
    try:
        payload = source_note_payload(note)
    except (ValueError, TypeError):
        return "divergent"

    head = service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
    state = service.store.get_object_state(dataset.dataset_id, "notes.note", note_id)
    if head is not None or state is not None:
        # A verified snapshot can be visible in the log after append and before its
        # checkpoint. Retry the stored snapshot, never reapply its old product bytes.
        if (
            head is not None
            and head.apply_status in {"pending", "failed"}
            and is_notes_provenance_bootstrap(head, user_id)
            and notes_provenance_bootstrap_matches_source(note_db, head)
        ):
            if service._materialize_envelope(head).status != "applied":
                raise SyncStoreError("notes_first_link_unavailable")
            head = service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
            state = service.store.get_object_state(dataset.dataset_id, "notes.note", note_id)
        if head is None or state is None or not _matches_product(note_db, note, head, state):
            return "divergent"
        if head.operation == "upsert" or is_notes_provenance_bootstrap(head, user_id):
            if validate_notes_note_upsert_payload(head.payload) != payload:
                return "divergent"
        return "projected"

    # Use the same server-authored parent snapshot as Knowledge provenance.
    # This single-member group needs only the core Notes domain.
    bootstrap_id = f"notes-first-link:{dataset.dataset_id}"
    revision = note["version"]
    step = ServerOriginMutationStep(
        domain="notes.note",
        operation="tombstone" if note["deleted"] else "upsert",
        object_id=note_id,
        payload=payload,
        object_revision=revision,
        routing_metadata={"bootstrap_id": bootstrap_id, "notes_provenance_parent_version": revision},
    )

    def verify(item: SyncEnvelope | SyncEnvelopeCreate) -> bool:
        return (
            item.dataset_id == dataset.dataset_id
            and item.object_id == note_id
            and item.base_server_cursor is None
            and item.base_object_revision is None
            and item.base_object_hash is None
            and not held_by_another_dataset(
                service.store, dataset_id=dataset.dataset_id, domain="notes.note", object_id=note_id
            )
            and notes_provenance_bootstrap_matches_source(note_db, item, claim_first_link=True)
        )

    try:
        capture_server_origin_mutation_batch(
            service=service,
            user_id=user_id,
            steps=(step,),
            source="notes-provenance-bootstrap",
            idempotency_key=f"{bootstrap_id}:{note_id}",
            trusted_notes_provenance_bootstrap_id=bootstrap_id,
            bootstrap_step_verifier=verify,
        )
    except SyncStoreError as exc:
        # A changed source/competing initial head is reviewable; preserve storage
        # and recovery errors so the ordinary transport can report unavailability.
        current = note_db.note_store.get_note_by_id(note_id, include_deleted=True)
        current_head = service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
        if (
            current != note
            or (current_head and not notes_provenance_bootstrap_matches_source(note_db, current_head))
            or str(exc.__cause__) == "notes_provenance_bootstrap_source_changed"
            or held_by_another_dataset(
                service.store, dataset_id=dataset.dataset_id, domain="notes.note", object_id=note_id
            )
        ):
            raise SyncStoreError("notes_first_link_source_changed") from exc
        raise SyncStoreError("notes_first_link_unavailable") from exc
    return "captured"


def _matches_product(db: CharactersRAGDB, row: Mapping[str, Any], head: SyncEnvelope, state: SyncObjectState) -> bool:
    """Verify physical version, lifecycle, current head, and active portable bytes."""
    deleted = bool(row["deleted"])
    if (
        head.apply_status != "applied"
        or state.latest_server_cursor != head.server_cursor
        or state.object_hash != head.payload_hash
        or state.object_revision != row["version"]
        or state.deleted != deleted
        or head.operation != ("tombstone" if deleted else "upsert")
    ):
        return False
    if is_notes_provenance_bootstrap(head, str(db.owner_user_id)):
        return notes_provenance_bootstrap_matches_source(db, head)
    if deleted:
        return True
    note = db.note_store.get_note_by_id(row["id"])
    if note is None or note["version"] != row["version"]:
        return False
    try:
        portable = validate_notes_note_upsert_payload(head.payload)
    except (ValueError, TypeError):
        return False
    return all(note.get(field) == value for field, value in portable.items())


def observe_notes_page(
    store: SyncV2Store, db: CharactersRAGDB, dataset_id: str, device_id: str, *, offset: int, limit: int
) -> dict[str, object]:
    """Count existing rows without enrolling or rewriting them, advancing a cursor or exporting IDs."""
    if not 1 <= limit <= 100 or not 0 <= offset <= 2**63 - 1:
        raise ValueError("invalid Notes inventory page")

    through = store.get_notes_first_link_frontier(dataset_id)
    rows = db.note_store.first_link_inventory_rows(offset=offset, limit=limit + 1)
    counts = dict.fromkeys(("untracked", "divergent", "projected", "held", "trashed"), 0)
    others = other_datasets_of_owner(store, dataset_id)
    for row in rows[:limit]:
        note_id = row["id"]
        counts["trashed"] += int(bool(row["deleted"]))
        if held_by_another_dataset(store, dataset_id=dataset_id, domain="notes.note", object_id=note_id, others=others):
            counts["held"] += 1
            continue
        head = store.get_current_head(dataset_id, "notes.note", note_id)
        state = store.get_object_state(dataset_id, "notes.note", note_id)
        if head is None and state is None:
            counts["untracked"] += 1
        elif head is not None and state is not None and _matches_product(db, row, head, state):
            counts["projected"] += 1
        else:
            counts["divergent"] += 1

    if store.get_notes_first_link_frontier(dataset_id) != through:
        raise SyncStoreError("notes_inventory_unavailable")
    complete = len(rows) <= limit
    return {
        "dataset_id": dataset_id,
        "device_id": device_id,
        "through_server_cursor": through,
        "counts": counts,
        "next_offset": None if complete else offset + limit,
        "scan_complete": complete,
    }
