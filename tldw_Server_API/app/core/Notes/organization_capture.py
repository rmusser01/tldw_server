"""Shared active-Sync capture seam for non-Notes mutation surfaces."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import replace
from typing import Any, Literal
from uuid import UUID

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    ConversationWriteTarget,
    NativeAdmission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import GuardedProductMutation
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
) -> PlannedNotesMutation:
    """Build one request-bound note-and-organization mutation plan."""

    if keywords is not None or folder_paths is not None:
        coordinator.require_ready()
    parent_base = {}
    child_step = None
    if provenance is not None:
        dataset = ensure_notes_provenance_ready(
            service=coordinator.service,
            note_db=coordinator.note_db,
            user_id=coordinator.user_id,
            required_note_id=note_id,
        )
        parent = coordinator.service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
        if (parent.object_revision if parent else 0) != expected_note_version:
            raise ConflictError("Note version mismatch")
        parent_base = {
            "object_revision": expected_note_version + 1,
            "base_object_revision": expected_note_version or None,
            "base_object_hash": parent.payload_hash if parent else None,
        }
        child_head = coordinator.service.store.get_current_head(dataset.dataset_id, "notes.provenance", note_id)
        if child_head is not None and child_head.operation == "tombstone" and not restore:
            raise ConflictError("Explicit Knowledge provenance restore required")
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
            **parent_base,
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
    admission: NativeAdmission,
    target: ConversationWriteTarget,
) -> Iterator[NotesOrganizationCoordinator | None]:
    """Serialize the product CAS and all keyword projections under the owner's existing authority."""
    if coordinator is None:
        with db.savepoint_transaction() as conn:
            db.require_chat_write_admission(admission, conn=conn)
            db.conversation_store.require_write_target(target, conn=conn)
            yield None
        return
    dataset = coordinator.require_ready()
    domains = ("notes.keyword", "notes.keyword_link")
    group_id = server_origin_mutation_batch_group_id(dataset_id=dataset.dataset_id, source=source, idempotency_key=key)
    service = copy(coordinator.service)
    service.store = service.store.for_chat_owner(db, admission)
    # The factory may open another product handle for the same owner. All projections
    # must join the transaction that owns this conversation's checked version.
    service.materializers = {
        domain: replace(materializer, note_db=db) if domain in domains else materializer
        for domain, materializer in service.materializers.items()
    }
    try:
        with ExitStack() as product:
            # Keep the original product admission through Sync acceptance and commit
            # the product only once the pending group is recoverable.
            conn = product.enter_context(db.savepoint_transaction())
            db.require_chat_write_admission(admission, conn=conn)
            db.conversation_store.require_write_target(target, conn=conn)
            with service.store.projection_fence(
                dataset.dataset_id, domains, defer_projection_checkpoints=True,
            ) as guarded_store:
                existing_group = guarded_store.list_mutation_group(dataset.dataset_id, group_id)
                if any(
                    member.apply_status == "superseded" and member.apply_error_code == "chat_keyword_target_obsolete"
                    for member in existing_group
                ):
                    raise ConflictError("native_chat_keyword_request_obsolete", entity="conversations")
                previous = guarded_store.get_conversation_keyword_intent(dataset.dataset_id, group_id)
                if previous is not None:
                    if (
                        previous.get("chat_admission") != intent["chat_admission"]
                        or previous.get("source_incarnation_id") != target.source_incarnation_id
                    ):
                        raise ConflictError("native_owner_admission_required", entity="conversations")
                    # An exact retry uses the original generated timestamp. The stored
                    # request fingerprint still checks the incoming caller's actual fields.
                    if "fields" in intent:
                        intent["fields"] = previous["fields"]
                staged = copy(service)
                staged.store = guarded_store
                yield replace(coordinator, service=staged)
                group = guarded_store.list_mutation_group(dataset.dataset_id, group_id)
                needs_checkpoint = any(member.apply_status not in {"applied", "superseded"} for member in group)
                if needs_checkpoint and "fields" in intent:
                    # Record the stored form, including DB-normalized nullable fields
                    # and timestamps returned by the active backend.
                    row = db.get_conversation_by_id(intent["conversation_id"])
                    intent["fields"] = {name: row[name] for name in intent["fields"]}
                    intent["keyword_ids"] = sorted(
                        str(row["sync_id"]) for row in db.get_keywords_for_conversation(intent["conversation_id"])
                    )
                if needs_checkpoint:
                    guarded_store.put_conversation_keyword_intent(dataset.dataset_id, group_id, intent)
                elif previous is not None:
                    guarded_store.clear_conversation_keyword_intent(dataset.dataset_id, group_id)
    except SyncServerOriginBatchIdempotencyConflictError as exc:
        if intent["source"] != "conversation-enrichment":
            raise
        if not service.store.get_conversation_keyword_intent(dataset.dataset_id, group_id):
            raise
        # More turns arrived before the interrupted automatic write was retried.
        # Recover its frozen cutoff and let the caller derive again from fresh rows.
        resume_server_origin_mutation_group(service=service, dataset_id=dataset.dataset_id, mutation_group_id=group_id)
        raise ConflictError("Conversation recovered an earlier keyword update") from exc

    if needs_checkpoint:
        # Product commit succeeded. Ordinary journal replay also finishes this step
        # if the process stops between the product commit and the acknowledgement.
        resume_server_origin_mutation_group(service=service, dataset_id=dataset.dataset_id, mutation_group_id=group_id)


@contextmanager
def conversation_keyword_link_transaction(
    db: CharactersRAGDB,
    coordinator: NotesOrganizationCoordinator | None,
    *,
    target: ConversationWriteTarget,
    admission: NativeAdmission,
    key: str,
) -> Iterator[NotesOrganizationCoordinator | None]:
    """Apply one Notes keyword link under the original live conversation."""
    source = "notes-api"
    intent = {
        "chat_admission": encode_native_admission(admission),
        "conversation_id": target.conversation_id,
        "source_incarnation_id": target.source_incarnation_id,
        "source": source,
    }
    with _conversation_keyword_transaction(db, coordinator, source, key, intent, admission, target) as scoped:
        yield scoped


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
    for row in sorted(db.get_keywords_for_conversation(conversation_id), key=lambda row: row["id"]):
        folded = normalize_keyword_identity(row["keyword"])
        if folded in desired:
            del desired[folded]
        elif not db.unlink_conversation_from_keyword(conversation_id, row["id"]):
            raise ConflictError("Conversation keyword changed during replacement")
    for value in desired.values():
        row = db.get_keyword_by_text(value)
        keyword_id = row["id"] if row else db.add_keyword(value)
        if keyword_id is None or not db.link_conversation_to_keyword(conversation_id, keyword_id):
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
    admission: NativeAdmission | None = None,
    target: ConversationWriteTarget | None = None,
) -> Iterator[None]:
    """Apply a versioned edit and keep its complete result readable until commit."""
    if admission is None:
        admission = db.capture_chat_write_admission()
    if target is None:
        target = db.conversation_store.capture_write_target(conversation_id)
    if target.conversation_id != conversation_id or not target.source_incarnation_id:
        raise ConflictError("native_source_incarnation_stale", entity="conversations")
    coordinator = active_coordinator(db, user_id=owner_user_id)
    authority = encode_native_admission(admission)
    key = hashlib.sha256(json.dumps(
        [authority, conversation_id, target.source_incarnation_id, expected_version],
        separators=(",", ":"),
    ).encode()).hexdigest()
    # Both automatic and manual edits compete for the same conversation version.
    journal_source = "conversation-keyword-update"
    intent = {
        "chat_admission": authority,
        "source_incarnation_id": target.source_incarnation_id,
        "conversation_id": conversation_id,
        "expected_version": expected_version,
        "fields": fields,
        "source": source,
    }
    with _conversation_keyword_transaction(db, coordinator, journal_source, key, intent, admission, target) as scoped:
        if not db.update_conversation(conversation_id, intent["fields"], expected_version):
            raise ConflictError("Conversation changed during keyword replacement")
        replace_conversation_keywords(
            db, conversation_id, keywords, coordinator=scoped, source=journal_source, key=key,
            request_fields={
                "source": source,
                **{name: value for name, value in fields.items() if name != "topic_last_tagged_at"},
            },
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
        else coordinator.note_db.get_keywords_for_conversation(subject_id)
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
        row = coordinator.note_db.get_keyword_by_text(value)
        if row is None:
            keyword_plan = coordinator.plan_keyword_create(
                value,
                idempotency_key=f"{capture_key}:keyword:{folded}",
            )
            steps.extend(keyword_plan.steps)
            desired_ids[folded] = keyword_plan.steps[0].object_id
        else:
            desired_ids[folded] = str(row["sync_id"])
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
