"""Shared active-Sync capture seam for non-Notes mutation surfaces."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import is_dataclass, replace
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import GuardedProductMutation
from tldw_Server_API.app.core.Sync.v2.models import NOTE_CREATE_ONLY_ROUTING_KEY, SyncDomain
from tldw_Server_API.app.core.Sync.v2.notes_first_link import capture_existing_note_head
from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import (
    NotesOrganizationCoordinator,
    PlannedNotesMutation,
)
from tldw_Server_API.app.core.Sync.v2.notes_provenance import (
    ensure_notes_provenance_ready,
    provenance_step,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import server_origin_stable_key
from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
    ServerOriginMutationStep,
    SyncServerOriginBatchIdempotencyConflictError,
    resume_server_origin_mutation_group,
    server_origin_mutation_batch_group_id,
)
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.sync_outbox_arming import SyncOutboxArming

_MAX_SERVER_ROUTING_METADATA_BYTES = 1_024


def active_coordinator(
    db: CharactersRAGDB,
    *,
    user_id: int | str,
) -> NotesOrganizationCoordinator | None:
    """Return a ready owner-bound coordinator, or ``None`` when Sync is inactive."""

    owner = str(user_id or "").strip()
    if not owner:
        raise SyncStoreError("An authenticated owner is required for Notes mutation capture")
    service = server_origin.get_active_server_origin_sync_service_for_user(owner)
    if service is None:
        return None
    coordinator = NotesOrganizationCoordinator(service=service, note_db=db, user_id=owner)
    coordinator.require_ready()
    return coordinator


def stable_note_id(source: str, key: str) -> str:
    """Derive an opaque stable note id for a capture request."""

    digest = hashlib.sha256(f"{source}:notes.note:{key}".encode()).hexdigest()
    return str(UUID(digest[:32], version=4))


def compound_note_id(request_key: str) -> str:
    """Derive the stable note identity for one compound Notes API request."""

    digest = hashlib.sha256(f"notes.note:{request_key}".encode()).hexdigest()
    return str(UUID(digest[:32], version=4))


def compound_note_request_fingerprint(
    coordinator: NotesOrganizationCoordinator,
    *,
    operation: str,
    note_id: str,
    note_fields: Mapping[str, object],
    keywords: Sequence[str] | None,
    folder_paths: Sequence[str] | None,
    expected_version: int | None = None,
    provenance: Mapping[str, object] | None = None,
    expected_provenance_version: int | None = None,
) -> str:
    """Hash the immutable inputs for one compound Notes API request."""

    provenance_fields = (
        {}
        if provenance is None
        else {
            "knowledge_provenance": dict(provenance),
            "expected_provenance_version": expected_provenance_version,
        }
    )
    return coordinator.request_fingerprint(
        operation,
        {
            "note_id": note_id,
            "note_fields": dict(note_fields),
            "keywords": list(keywords) if keywords is not None else None,
            "folder_paths": list(folder_paths) if folder_paths is not None else None,
            "expected_version": expected_version,
            **provenance_fields,
        },
    )


def plan_compound_note(
    coordinator: NotesOrganizationCoordinator,
    *,
    note_id: str,
    note_payload: Mapping[str, object],
    keywords: Sequence[str] | None,
    folder_paths: Sequence[str] | None,
    request_key: str,
    request_fingerprint: str,
    response_status: int | None = None,
    provenance: Mapping[str, object] | None = None,
    expected_provenance_version: int | None = None,
    expected_note_version: int = 0,
    restore: bool = False,
    create_only: bool = False,
    note_client_envelope_id: str | None = None,
) -> PlannedNotesMutation:
    """Build one request-bound note-and-organization mutation plan."""

    dataset = coordinator.require_ready() if keywords is not None or folder_paths is not None else None
    parent_revision = parent_hash = None
    child_step = None
    if expected_note_version:
        dataset = dataset or coordinator.active_dataset()
        note = coordinator.note_db.get_note_by_id(note_id, include_deleted=True)
        if note is None or note["version"] != expected_note_version:
            raise ConflictError("Note version mismatch")
        outcome = capture_existing_note_head(
            service=coordinator.service, note_db=coordinator.note_db, dataset=dataset,
            user_id=coordinator.user_id, note=note,
        )
        if outcome not in {"captured", "projected"}:
            raise ConflictError("The Note changed or requires first-link review")
    if provenance is not None:
        dataset = ensure_notes_provenance_ready(
            service=coordinator.service,
            note_db=coordinator.note_db,
            user_id=coordinator.user_id,
            required_note_id=note_id,
        )
    if expected_note_version or provenance is not None:
        if dataset is None:
            raise SyncStoreError("Missing Notes mutation dataset")
        parent = coordinator.service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
        if (parent.object_revision if parent else 0) != expected_note_version:
            raise ConflictError("Note version mismatch")
        parent_revision = expected_note_version + 1
        parent_hash = parent.payload_hash if parent else None
    if provenance is not None and dataset is not None:
        child_head = coordinator.service.store.get_current_head(dataset.dataset_id, "notes.provenance", note_id)
        if child_head is not None and child_head.operation == "tombstone" and not restore:
            raise ConflictError("Explicit Knowledge provenance restore required")
        if expected_provenance_version is None:
            raise SyncStoreError("notes_provenance_expected_version_invalid")
        child_step = provenance_step(
            service=coordinator.service,
            dataset=dataset,
            note_id=note_id,
            payload=provenance,
            expected_version=expected_provenance_version,
            restore=restore,
        )
    plan = coordinator.plan_note_with_organization(
        note_step=ServerOriginMutationStep(
            domain="notes.note",
            operation="upsert",
            object_id=note_id,
            payload=dict(note_payload),
            object_revision=parent_revision,
            base_object_revision=expected_note_version or None,
            base_object_hash=parent_hash,
            client_envelope_id=note_client_envelope_id,
            routing_metadata={NOTE_CREATE_ONLY_ROUTING_KEY: True} if create_only else {},
            stable_key=server_origin_stable_key(
                source="notes-api",
                domain="notes.note",
                operation="upsert",
                idempotency_key=request_key,
            ),
        ),
        keywords=keywords,
        folder_paths=folder_paths,
    )
    if child_step is not None:
        plan = replace(plan, steps=(plan.steps[0], child_step, *plan.steps[1:]))
    plan = coordinator.bind_request(plan, request_fingerprint)
    if response_status is not None:
        plan = coordinator.bind_response_status(plan, response_status)
    return plan


def capture_plan(
    coordinator: NotesOrganizationCoordinator,
    plan: PlannedNotesMutation,
    *,
    source: str,
    key: str,
    guarded_mutation: GuardedProductMutation | None = None,
) -> object:
    """Append a complete plan before loading its materialized product result."""

    if plan.steps:
        result = coordinator.capture(
            steps=plan.steps, source=source, idempotency_key=key, guarded_mutation=guarded_mutation
        )
        if not result.fully_applied:
            raise SyncStoreError("Notes organization projection is incomplete")
    return plan.load_result()


def capture_note_upsert(
    coordinator: NotesOrganizationCoordinator,
    *,
    note_id: str,
    title: str,
    content: str,
    source: str,
    keywords: Sequence[str] | None = None,
    folder_paths: Sequence[str] | None = None,
    conversation_id: object = None,
    message_id: object = None,
    expected_version: int | None = None,
    key: str | None = None,
    request_fingerprint: str | None = None,
    server_routing_metadata: Mapping[str, object] | None = None,
    guarded_mutation: GuardedProductMutation | None = None,
) -> dict[str, object]:
    """Capture a note and its requested organization state as one batch."""

    fields: dict[str, object] = {
        "note_id": note_id,
        "title": title,
        "content": content,
        "conversation_id": conversation_id,
        "message_id": message_id,
        "keywords": list(keywords) if keywords is not None else None,
        "folder_paths": list(folder_paths) if folder_paths is not None else None,
        "expected_version": expected_version,
    }
    fingerprint = request_fingerprint or coordinator.request_fingerprint("note.upsert", fields)
    capture_key = key or fingerprint
    replay = coordinator.replay_request_plan(
        source=source,
        idempotency_key=capture_key,
        request_fingerprint=fingerprint,
        result_domain="notes.note",
    )
    if replay is not None:
        result = capture_plan(coordinator, replay, source=source, key=capture_key, guarded_mutation=guarded_mutation)
        if not isinstance(result, dict):
            raise SyncStoreError("Note projection did not return a note")
        return result

    existing = coordinator.note_db.get_note_by_id(note_id)
    if expected_version is not None:
        if existing is None or int(existing.get("version") or 0) != int(expected_version):
            raise ConflictError(
                f"Note ID {note_id} update failed: version mismatch.",
                entity="notes",
                entity_id=note_id,
            )
    routing_metadata = dict(server_routing_metadata or {})
    if any(not isinstance(key, str) for key in routing_metadata):
        raise InputError("Server routing metadata keys must be strings")
    try:
        encoded_routing_metadata = json.dumps(
            routing_metadata,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputError("Server routing metadata must be JSON serializable") from exc
    if len(encoded_routing_metadata) > _MAX_SERVER_ROUTING_METADATA_BYTES:
        raise InputError("Server routing metadata exceeds the 1024-byte limit")
    plan = coordinator.plan_note_with_organization(
        note_step=ServerOriginMutationStep(
            domain="notes.note",
            operation="upsert",
            object_id=note_id,
            payload={
                "title": title,
                "content": content,
                "conversation_id": conversation_id,
                "message_id": message_id,
            },
            routing_metadata=routing_metadata,
            # A guarded local sidecar was planned against this exact product revision.
            object_revision=(
                expected_version + 1 if guarded_mutation is not None and expected_version is not None else None
            ),
            stable_key=capture_key,
        ),
        keywords=keywords,
        folder_paths=folder_paths,
    )
    plan = coordinator.bind_request(plan, fingerprint)
    result = capture_plan(coordinator, plan, source=source, key=capture_key, guarded_mutation=guarded_mutation)
    if not isinstance(result, dict):
        raise SyncStoreError("Note projection did not return a note")
    return result


@contextmanager
def _conversation_keyword_transaction(
    db: CharactersRAGDB,
    coordinator: NotesOrganizationCoordinator | None,
    source: str,
    key: str,
    intent: dict[str, Any],
) -> Iterator[tuple[NotesOrganizationCoordinator | None, Any]]:
    """Serialize the product CAS and all keyword projections under the owner's existing authority."""
    if coordinator is None:
        with db.transaction() as conn:
            yield None, conn
        return
    dataset = coordinator.require_ready()
    domains: tuple[SyncDomain, ...] = ("notes.keyword", "notes.keyword_link")
    group_id = server_origin_mutation_batch_group_id(dataset_id=dataset.dataset_id, source=source, idempotency_key=key)
    service = copy(coordinator.service)
    # The factory may open another product handle for the same owner. All projections
    # must join the transaction that owns this conversation's checked version.
    service.materializers = dict(service.materializers)
    for domain, materializer in service.materializers.items():
        if domain in domains:
            if not is_dataclass(materializer):
                raise SyncStoreError("Cannot bind keyword materializer to the product transaction")
            service.materializers[domain] = replace(materializer, note_db=db)
    try:
        with ExitStack() as product:
            # Acquire Sync before the product writer. Keep the product transaction open
            # until Sync has durably accepted a replayable group with pending checkpoints.
            with service.store.projection_fence(
                dataset.dataset_id, domains, defer_projection_checkpoints=True,
            ) as guarded_store:
                conn = product.enter_context(db.transaction())
                previous = guarded_store.get_conversation_keyword_intent(dataset.dataset_id, group_id)
                if previous is not None:
                    # An exact retry uses the original generated timestamp. The stored
                    # request fingerprint still checks the incoming caller's actual fields.
                    intent["fields"] = previous["fields"]
                    intent["queue_chat_update"] = previous.get("queue_chat_update", False)
                staged = copy(service)
                staged.store = guarded_store
                yield replace(coordinator, service=staged), conn
                has_group = bool(guarded_store.list_mutation_group(dataset.dataset_id, group_id))
                if has_group:
                    # Record the stored form, including DB-normalized nullable fields
                    # and timestamps returned by the active backend.
                    row = db.conversation_store.get_conversation_by_id(intent["conversation_id"])
                    if row is None:
                        raise ConflictError("Conversation changed during keyword replacement")
                    intent["fields"] = {name: row[name] for name in intent["fields"]}
                    intent["keyword_ids"] = sorted(
                        str(row["sync_id"]) for row in db.keyword_store.get_keywords_for_conversation(intent["conversation_id"])
                    )
                    guarded_store.put_conversation_keyword_intent(dataset.dataset_id, group_id, intent)
    except SyncServerOriginBatchIdempotencyConflictError as exc:
        if intent["source"] != "conversation-enrichment":
            raise
        if not service.store.get_conversation_keyword_intent(dataset.dataset_id, group_id):
            raise
        # More turns arrived before the interrupted automatic write was retried.
        # Recover its frozen cutoff and let the caller derive again from fresh rows.
        resume_server_origin_mutation_group(service=service, dataset_id=dataset.dataset_id, mutation_group_id=group_id)
        raise ConflictError("Conversation recovered an earlier keyword update") from exc

    if has_group:
        # Product commit succeeded. Ordinary journal replay also finishes this step
        # if the process stops between the product commit and the acknowledgement.
        resume_server_origin_mutation_group(service=service, dataset_id=dataset.dataset_id, mutation_group_id=group_id)


def replace_conversation_keywords(
    db: CharactersRAGDB,
    conversation_id: str,
    keywords: Sequence[str],
    *,
    coordinator: NotesOrganizationCoordinator | None,
    source: str,
    key: str | None = None,
    request_fields: Mapping[str, object] | None = None,
) -> None:
    """Apply a complete replacement using the active authority or the local keyword store."""
    if coordinator is not None:
        replace_keywords(
            coordinator, subject_type="conversation", subject_id=conversation_id,
            keywords=keywords, source=source, key=key, request_fields=request_fields,
        )
        return
    desired: dict[str, str] = {}
    for keyword in keywords:
        if keyword and keyword.strip():
            desired.setdefault(normalize_keyword_identity(keyword), keyword.strip())
    # Older or renamed keywords can have separate IDs with the same Unicode identity.
    # Keep the lowest linked keyword ID for each desired identity and remove the rest.
    for row in sorted(db.keyword_store.get_keywords_for_conversation(conversation_id), key=lambda row: row["id"]):
        folded = normalize_keyword_identity(row["keyword"])
        if folded in desired:
            del desired[folded]
        elif not db.keyword_store.unlink_conversation_from_keyword(conversation_id, row["id"]):
            raise ConflictError("Conversation keyword changed during replacement")
    for value in desired.values():
        keyword_row = db.keyword_store.get_keyword_by_text(value)
        keyword_id = keyword_row["id"] if keyword_row else db.keyword_store.add_keyword(value)
        if keyword_id is None or not db.keyword_store.link_conversation_to_keyword(conversation_id, keyword_id):
            raise ConflictError("Conversation keyword changed during replacement")


@contextmanager
def conversation_keyword_update(
    db: CharactersRAGDB,
    conversation_id: str,
    fields: dict[str, Any],
    expected_version: int,
    keywords: Sequence[str],
    *,
    owner_user_id: int | str,
    source: str,
    arming: SyncOutboxArming | None = None,
) -> Iterator[None]:
    """Commit a versioned edit, keyword replacement and optional global chat update together."""
    coordinator = active_coordinator(db, user_id=owner_user_id)
    key = f"{conversation_id}:{expected_version}"
    # Both automatic and manual edits compete for the same conversation version.
    journal_source = "conversation-keyword-update"
    intent: dict[str, Any] = {
        "conversation_id": conversation_id,
        "expected_version": expected_version,
        "fields": fields,
        "source": source,
        # Private journal state, not part of the device payload or the request fingerprint.
        "queue_chat_update": arming is not None and arming.owner_id == str(owner_user_id),
    }
    with _conversation_keyword_transaction(db, coordinator, journal_source, key, intent) as (scoped, conn):
        if not db.conversation_store.update_conversation(conversation_id, intent["fields"], expected_version):
            raise ConflictError("Conversation changed during keyword replacement")
        replace_conversation_keywords(
            db, conversation_id, keywords, coordinator=scoped, source=journal_source, key=key,
            request_fields={
                "source": source,
                **{name: value for name, value in fields.items() if name != "topic_last_tagged_at"},
            },
        )
        if intent["queue_chat_update"] is True and db.conversation_store.lock_owned_global_conversation(
            conversation_id, str(owner_user_id), conn=conn
        ):
            db.sync_outbox.enqueue(
                conn, owner_id=str(owner_user_id), domain="chat.conversation", object_id=conversation_id, kind="update"
            )
        yield


def replace_keywords(
    coordinator: NotesOrganizationCoordinator,
    *,
    subject_type: Literal["note", "conversation"],
    subject_id: str,
    keywords: Sequence[str],
    source: str,
    key: str | None = None,
    request_fields: Mapping[str, object] | None = None,
) -> None:
    """Capture replacement of a note or conversation keyword set."""

    desired: list[tuple[str, str]] = []
    seen: set[str] = set()
    for value in keywords:
        normalized = str(value or "").strip()
        folded = normalize_keyword_identity(normalized)
        if normalized and folded not in seen:
            seen.add(folded)
            desired.append((folded, normalized))
    fields: dict[str, object] = {
        "subject_type": subject_type,
        "subject_id": subject_id,
        "keywords": [value for _, value in desired],
    }
    if request_fields is not None:
        fields["conversation_update"] = dict(request_fields)
    fingerprint = coordinator.request_fingerprint("keywords.replace", fields)
    capture_key = key or fingerprint
    replay = coordinator.replay_request_plan(
        source=source,
        idempotency_key=capture_key,
        request_fingerprint=fingerprint,
        result_domain=None,
    )
    if replay is not None:
        capture_plan(coordinator, replay, source=source, key=capture_key)
        return

    current_rows = (
        coordinator.note_db.get_keywords_for_note(subject_id)
        if subject_type == "note"
        else coordinator.note_db.keyword_store.get_keywords_for_conversation(subject_id)
    )
    current_ids = {str(row["sync_id"]) for row in current_rows}
    first_link: dict[str, str] = {}
    for row in sorted(current_rows, key=lambda row: row["id"]):
        first_link.setdefault(normalize_keyword_identity(str(row["keyword"])), str(row["sync_id"]))
    desired_ids: dict[str, str] = {}
    steps: list[ServerOriginMutationStep] = []
    for folded, value in desired:
        if folded in first_link:
            desired_ids[folded] = first_link[folded]
            continue
        keyword_row = coordinator.note_db.keyword_store.get_keyword_by_text(value)
        if keyword_row is None:
            keyword_plan = coordinator.plan_keyword_create(
                value,
                idempotency_key=f"{capture_key}:keyword:{folded}",
            )
            steps.extend(keyword_plan.steps)
            desired_ids[folded] = keyword_plan.steps[0].object_id
        else:
            desired_ids[folded] = str(keyword_row["sync_id"])
    for keyword_sync_id in sorted(current_ids - set(desired_ids.values())):
        steps.extend(
            coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": subject_type,
                    "subject_id": subject_id,
                    "keyword_sync_id": keyword_sync_id,
                },
                False,
            ).steps
        )
    for folded, _ in desired:
        if desired_ids[folded] in current_ids:
            continue
        steps.extend(
            coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": subject_type,
                    "subject_id": subject_id,
                    "keyword_sync_id": desired_ids[folded],
                },
                True,
            ).steps
        )
    plan = coordinator.bind_request(
        PlannedNotesMutation(steps=tuple(steps), load_result=lambda: None),
        fingerprint,
    )
    capture_plan(coordinator, plan, source=source, key=capture_key)


def capture_note_tombstone(
    coordinator: NotesOrganizationCoordinator,
    *,
    note_id: str,
    expected_version: int,
    source: str,
    key: str | None = None,
) -> None:
    """Capture a version-checked note tombstone."""

    fields = {"note_id": note_id, "expected_version": expected_version}
    fingerprint = coordinator.request_fingerprint("note.tombstone", fields)
    capture_key = key or fingerprint
    replay = coordinator.replay_request_plan(
        source=source,
        idempotency_key=capture_key,
        request_fingerprint=fingerprint,
        result_domain=None,
    )
    if replay is not None:
        capture_plan(coordinator, replay, source=source, key=capture_key)
        return
    note = coordinator.note_db.get_note_by_id(note_id)
    if note is None or int(note.get("version") or 0) != int(expected_version):
        raise ConflictError(
            f"Note ID {note_id} delete failed: version mismatch.",
            entity="notes",
            entity_id=note_id,
        )
    plan = coordinator.bind_request(
        PlannedNotesMutation(
            steps=(
                ServerOriginMutationStep(
                    domain="notes.note",
                    operation="tombstone",
                    object_id=note_id,
                    payload={},
                    stable_key=capture_key,
                ),
            ),
            load_result=lambda: None,
        ),
        fingerprint,
    )
    capture_plan(coordinator, plan, source=source, key=capture_key)
