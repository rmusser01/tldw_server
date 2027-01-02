from __future__ import annotations

"""Server-origin Sync v2 capture helpers for normal Notes/Chat API writes."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeVar
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.Sync_Contracts.manual_products import PRODUCT_SELECTIONS, selected_for_device
from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import READING_ONLY_DATASET

from .adapters import (
    AdapterAccepted,
    AdapterConflict,
    AdapterDeferred,
    AdapterRejected,
    SyncAdapterContext,
)
from .errors import (
    SyncMaterializationBusyError,
    SyncMaterializationPredecessorError,
    SyncNoteAlreadyExistsError,
    SyncStoreError,
)
from .materializers.notes import (
    NOTES_EXPECTED_PRODUCT_VERSION_KEY,
    NOTES_WIKILINK_REWRITE_SOURCE,
    NotesMaterializer,
)
from .materializers.satisfied_tombstone import held_by_another_dataset, other_datasets_of_owner
from .models import (
    CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE,
    CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_MESSAGE,
    DEFAULT_M1_ENCRYPTION_POLICY,
    SyncConflict,
    SyncDataset,
    SyncDomain,
    SyncEnvelope,
    SyncEnvelopeCreate,
    SyncObjectState,
    SyncOperation,
    is_server_note_create,
    server_frontend_mutation_enabled_for_policy,
)
from .personal_context_ongoing_contract import PersonalContextAuthorityMetadata
from .service import STRANDED_TOMBSTONE_RESOLUTION_NOTE, SyncV2Service, is_default_personal_dataset
from .store import SyncV2Store

SERVER_ORIGIN_DEVICE_ID = "server-origin"
_APPLIED_CAPTURE_ADAPTER_VERSION = 1
_APPLIED_CAPTURE_OPERATIONS: frozenset[SyncOperation] = frozenset({"upsert", "append"})

_WriteResult = TypeVar("_WriteResult")


def insert_personal_context_authority(
    service: SyncV2Service,
    *,
    envelope: SyncEnvelopeCreate,
    authority: PersonalContextAuthorityMetadata,
    sync_store: SyncV2Store | None = None,
) -> SyncEnvelope:
    """Insert one internal-only already-canonical Personal Context egress row."""

    if authority.role != "home_authority":
        raise SyncStoreError("Personal Context authority role is required")
    store = service.store if sync_store is None else sync_store
    stored = store.insert_envelope(
        replace(
            envelope,
            device_id=SERVER_ORIGIN_DEVICE_ID,
            status="accepted",
            apply_status="pending",
            routing_metadata={
                **envelope.routing_metadata,
                "personal_context_authority": authority.model_dump(mode="json"),
            },
        )
    )
    if stored.server_cursor is None:
        raise SyncStoreError("Personal Context authority receipt is unavailable")
    return stored


class SyncServerOriginMaterializationError(SyncStoreError):
    """Raised when an accepted server-origin envelope is not applied cleanly."""

    def __init__(self, envelope: SyncEnvelope) -> None:
        super().__init__("sync_server_origin_materialization_failed")
        self.envelope = envelope


class SyncServerOriginIdempotencyConflictError(SyncStoreError):
    """Raised when an idempotency key is reused for a different mutation."""

    def __init__(self, envelope: SyncEnvelope) -> None:
        super().__init__("sync_server_origin_idempotency_conflict")
        self.envelope = envelope


class SyncServerOriginMutationNotSupportedError(SyncStoreError):
    """Raised when a dataset policy cannot support trusted server-origin writes."""

    def __init__(self, dataset: SyncDataset, domain: SyncDomain) -> None:
        super().__init__(CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_MESSAGE)
        self.dataset = dataset
        self.domain = domain
        self.error_code = CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE


class SyncServerOriginRestoreConflictError(SyncStoreError):
    """Raised when a server-origin restore does not target the current tombstone."""

    def __init__(self, object_id: str) -> None:
        super().__init__("Note restore requires the current deleted note version.")
        self.object_id = object_id
        self.error_code = "sync_server_origin_restore_conflict"


class SyncServerOriginBaseChangedError(SyncStoreError):
    """Raised when the object changed in the log after the caller read the state a capture must build on."""

    def __init__(self, object_id: str) -> None:
        super().__init__("The Sync object changed since its state was read.")
        self.object_id = object_id
        self.error_code = "sync_server_origin_base_changed"


class SyncServerOriginRefusedError(SyncStoreError):
    """Raised when the domain adapter refuses an applied capture, before anything is stored.

    ``retryable`` is set for an adapter that asks to be retried later (deferred,
    or a rejection it marks retryable); any other refusal stands.
    """

    def __init__(self, outcome: AdapterRejected | AdapterDeferred | AdapterConflict | object) -> None:
        if isinstance(outcome, (AdapterRejected, AdapterDeferred)):
            message = outcome.message
        elif isinstance(outcome, AdapterConflict):
            message = outcome.message or "Sync server-origin mutation conflicted"
        else:
            message = "Sync server-origin mutation was not accepted"
        super().__init__(message)
        if isinstance(outcome, AdapterRejected):
            self.error_code = outcome.error_code
        elif isinstance(outcome, AdapterConflict):
            self.error_code = outcome.conflict_type
        elif isinstance(outcome, AdapterDeferred):
            self.error_code = "sync_adapter_deferred"
        else:
            self.error_code = "sync_adapter_not_accepted"
        self.retryable = isinstance(outcome, AdapterDeferred) or (
            isinstance(outcome, AdapterRejected) and outcome.retryable
        )


# A message create whose chat Sync does not hold: no device could apply it without the chat.
PARENT_NOT_PUBLISHED_CODE = "sync_parent_not_published"
# A delete of an object whose history in the log has not applied (yet): no tombstone can build on it.
HISTORY_NOT_APPLIED_CODE = "sync_object_history_not_applied"


class SyncUnpublishedObjectError(SyncStoreError):
    """Raised by :func:`publish_unpublished_server_origin_objects` when publishing one object raised.

    Nothing of the pass was published. ``index`` is that object's position in
    the objects passed, and ``error_code`` names the error it raised (its own
    ``error_code``, or its class name). The original error is chained.
    """

    def __init__(self, index: int, cause: BaseException) -> None:
        super().__init__("Sync could not publish the unpublished objects")
        self.index = index
        self.error_code = str(getattr(cause, "error_code", None) or type(cause).__name__)


@dataclass(frozen=True, slots=True)
class ServerOriginCaptureResult:
    """Result of accepting and materializing a server-origin mutation."""

    dataset: SyncDataset
    envelope: SyncEnvelope


def capture_server_origin_mutation(
    service: SyncV2Service,
    *,
    user_id: str,
    domain: SyncDomain,
    operation: SyncOperation,
    object_id: str,
    payload: dict[str, object],
    source: str,
    parent_id: str | None = None,
    stable_key: str | None = None,
    routing_metadata: Mapping[str, object] | None = None,
    expected_product_version: int | None = None,
    expected_base_server_cursor: int | None = None,
    existing_note: Mapping[str, object] | None = None,
) -> ServerOriginCaptureResult:
    """Append and materialize one trusted server-origin Sync v2 mutation.

    A dataset that refuses the append because of a stranded tombstone of an
    object without Sync state (see ``SyncV2Service.settle_stranded_tombstones``)
    is unblocked first, and the append is tried once more. Every other
    unresolved conflict still refuses it.

    Wikilink edits require a server-supplied product version. The persisted,
    owner-bound guard also checks the atomic product write on every replay.

    ``expected_base_server_cursor`` pins the state the mutation builds on: unless
    the dataset's object state is still at that cursor, nothing is appended and
    ``SyncServerOriginBaseChangedError`` is raised. A change that lands between
    that check and the insert is refused by the insert's head check
    (``SyncHeadConflictError``).
    """

    if source == NOTES_WIKILINK_REWRITE_SOURCE:
        if (
            domain != "notes.note"
            or operation != "upsert"
            or isinstance(expected_product_version, bool)
            or not isinstance(expected_product_version, int)
            or expected_product_version < 1
        ):
            raise SyncStoreError("Wikilink capture requires a positive Notes product version")
    elif expected_product_version is not None:
        raise SyncStoreError("Product version capture is restricted to wikilink edits")
    dataset = _active_default_personal_dataset(service, user_id, chat_only=domain in {"chat.conversation", "chat.message"})
    if domain not in dataset.domains:
        raise SyncStoreError(f"Sync domain is not enrolled for this dataset: {domain}")
    if not server_frontend_mutation_enabled_for_policy(dataset.encryption_policy):
        raise SyncServerOriginMutationNotSupportedError(dataset, domain)

    note_version = existing_note["version"] if existing_note is not None else None
    if note_version is not None and not isinstance(note_version, int):
        raise SyncStoreError("notes_first_link_source_changed")
    if existing_note is not None:
        from .materializers.notes import NotesMaterializer
        from .notes_first_link import capture_existing_note_head

        materializer = service.materializers.get("notes.note")
        if (domain != "notes.note" or existing_note.get("id") != object_id
                or not isinstance(materializer, NotesMaterializer)):
            raise SyncStoreError("notes_first_link_owner_mismatch")
        outcome = capture_existing_note_head(
            service=service, note_db=materializer.note_db, dataset=dataset, user_id=user_id, note=existing_note,
        )
        if outcome not in {"captured", "projected"}:
            raise SyncStoreError("notes_first_link_source_changed")

    def append() -> ServerOriginCaptureResult:
        return _append_server_origin_mutation(
            service,
            dataset,
            user_id=user_id,
            domain=domain,
            operation=operation,
            object_id=object_id,
            payload=payload,
            source=source,
            parent_id=parent_id,
            stable_key=stable_key,
            routing_metadata=routing_metadata,
            expected_product_version=expected_product_version,
            expected_base_server_cursor=expected_base_server_cursor,
            expected_note_version=note_version,
        )

    try:
        return append()
    except SyncMaterializationPredecessorError:
        # The refusal comes from the envelope insert, so nothing was appended.
        if not service.recover_stranded_tombstones(user_id=user_id, dataset_id=dataset.dataset_id):
            raise
    return append()


def _append_server_origin_mutation(
    service: SyncV2Service,
    dataset: SyncDataset,
    *,
    user_id: str,
    domain: SyncDomain,
    operation: SyncOperation,
    object_id: str,
    payload: dict[str, object],
    source: str,
    parent_id: str | None,
    stable_key: str | None,
    routing_metadata: Mapping[str, object] | None,
    expected_product_version: int | None,
    expected_base_server_cursor: int | None = None,
    expected_note_version: int | None,
) -> ServerOriginCaptureResult:
    """Append one server-origin envelope to ``dataset`` and require its projection."""

    payload_hash, payload_size = canonical_payload_hash(payload)
    if domain == "notes.provenance":
        from .notes_provenance_contract import notes_provenance_object_hash
        payload_hash = notes_provenance_object_hash(payload, deleted=operation == "tombstone")
    if stable_key:
        existing = service.store.list_envelopes_for_entity(
            dataset.dataset_id,
            domain,
            stable_key=stable_key,
            limit=1,
        )
        if existing:
            accepted = existing[0]
            if (
                accepted.operation != operation
                or accepted.object_id != object_id
                or accepted.parent_id != parent_id
                or not _payload_matches_idempotent_replay(accepted, payload, payload_hash)
                or (
                    source == NOTES_WIKILINK_REWRITE_SOURCE
                    and (
                        accepted.routing_metadata.get("source") != source
                        or accepted.routing_metadata.get(NOTES_EXPECTED_PRODUCT_VERSION_KEY) != expected_product_version
                    )
                )
            ):
                raise SyncServerOriginIdempotencyConflictError(accepted)
            accepted = _require_capture_applied(service, accepted)
            return ServerOriginCaptureResult(dataset=dataset, envelope=accepted)

    state = service.store.get_object_state(dataset.dataset_id, domain, object_id)
    if expected_base_server_cursor is not None and (
        state is None or state.latest_server_cursor != expected_base_server_cursor
    ):
        raise SyncServerOriginBaseChangedError(object_id)
    if expected_note_version is not None and (state is None or state.object_revision != expected_note_version):
        raise SyncStoreError("notes_first_link_source_changed")
    object_revision = 1 if state is None else state.object_revision + 1
    if expected_product_version is not None:
        materializer = service.materializers.get(domain)
        if not isinstance(materializer, NotesMaterializer) or str(materializer.note_db.client_id) != user_id:
            raise SyncStoreError("Owner-bound Notes materializer is required for wikilink capture")
        current = materializer.note_db.note_store.get_note_by_id(object_id)
        if current is None or int(current["version"]) != expected_product_version:
            raise ConflictError("Note changed before wikilink capture", entity="notes", entity_id=object_id)
        # Keep product and Sync revisions monotonic after a local product edit.
        object_revision = max(object_revision, expected_product_version + 1)
    now = service.clock() or None
    client_envelope_id = (
        stable_server_origin_envelope_id(dataset.dataset_id, domain, stable_key)
        if stable_key
        else f"server-origin-{uuid4().hex}"
    )
    canonical_routing_metadata = dict(routing_metadata or {})
    if expected_product_version is not None:
        canonical_routing_metadata[NOTES_EXPECTED_PRODUCT_VERSION_KEY] = expected_product_version
    canonical_routing_metadata.update(
        {
            "source": source,
            "origin": "server",
            "server_device_id": SERVER_ORIGIN_DEVICE_ID,
            "server_owner_user_id": user_id,
        }
    )
    envelope = SyncEnvelopeCreate(
        dataset_id=dataset.dataset_id,
        client_envelope_id=client_envelope_id,
        domain=domain,
        operation=operation,
        object_id=object_id,
        device_id=SERVER_ORIGIN_DEVICE_ID,
        client_sequence=None,
        base_server_cursor=state.latest_server_cursor if state is not None else None,
        base_object_revision=state.object_revision if state is not None else None,
        base_object_hash=state.object_hash if state is not None else None,
        object_revision=object_revision,
        parent_id=parent_id,
        schema_version=2 if domain == "chat.message" and "attachments" in payload else 1,
        adapter_version=2 if domain == "chat.message" and "attachments" in payload else 1,
        payload=dict(payload),
        payload_hash=payload_hash,
        payload_size_bytes=payload_size,
        created_at_client=now,
        deleted=operation == "tombstone",
        encryption_metadata={"policy": DEFAULT_M1_ENCRYPTION_POLICY},
        routing_metadata=canonical_routing_metadata,
        stable_key=stable_key,
    )

    outcome = service._evaluate_envelope(dataset, envelope)
    if isinstance(outcome, AdapterRejected):
        raise SyncStoreError(outcome.message)
    if isinstance(outcome, AdapterDeferred):
        raise SyncStoreError(outcome.message)
    if isinstance(outcome, AdapterConflict):
        if is_server_note_create(envelope, dataset.owner_user_id) and service.store.get_current_head(
            dataset.dataset_id, domain, object_id
        ) is not None:
            raise SyncNoteAlreadyExistsError()
        raise SyncStoreError(outcome.message or "Sync server-origin mutation conflicted")
    if not isinstance(outcome, AdapterAccepted):
        raise SyncStoreError("Sync server-origin mutation was not accepted")

    if domain == "notes.note" and canonical_routing_metadata.get("restore_intent") is True:
        from ...DB_Management.chacha.note_store import CapturedNoteSourceChanged

        materializer = service.materializers.get(domain)
        if (
            not isinstance(materializer, NotesMaterializer)
            or str(materializer.note_db.owner_user_id) != user_id
            or state is None or not state.deleted
        ):
            raise SyncServerOriginRestoreConflictError(object_id)
        with service.store.projection_fence(dataset.dataset_id, [domain]) as guarded:
            _require_active_notes_dataset(guarded, dataset.dataset_id, user_id)
            try:
                with materializer.note_db.transaction() as conn:
                    materializer.note_db.note_store.require_restore_source(
                        conn, note_id=object_id, version=state.object_revision, payload=payload,
                    )
                    inserted = guarded.insert_envelope(envelope)
            except CapturedNoteSourceChanged as exc:
                raise SyncServerOriginRestoreConflictError(object_id) from exc
    else:
        inserted = service.store.insert_envelope(envelope)
    inserted = _require_capture_applied(service, inserted)
    return ServerOriginCaptureResult(dataset=dataset, envelope=inserted)


def _require_active_notes_dataset(store: SyncV2Store, dataset_id: str, owner: str) -> None:
    """Recheck the selected dataset inside its projection fence."""
    dataset = store.get_dataset(dataset_id, owner_user_id=owner)
    if (
        dataset is None or dataset.archived_at is not None
        or not is_default_personal_dataset(dataset)
        or dataset.metadata.get(READING_ONLY_DATASET) is True
        or "notes.note" not in dataset.domains
        or not server_frontend_mutation_enabled_for_policy(dataset.encryption_policy)
    ):
        raise SyncStoreError("Notes dataset is not active")


def _require_capture_applied(
    service: SyncV2Service,
    envelope: SyncEnvelope,
) -> SyncEnvelope:
    """Retry replayable capture debt and return only a durably applied envelope."""

    if envelope.domain == "notes.note" and envelope.apply_status in {"pending", "failed"}:
        # An earlier caller may already have completed this capture and a
        # successor. Never project the caller's pre-lock snapshot.
        owner = envelope.routing_metadata.get("server_owner_user_id")
        if not isinstance(owner, str) or not owner or envelope.server_cursor is None:
            raise SyncServerOriginMaterializationError(envelope)
        with service.store.projection_fence(envelope.dataset_id, [envelope.domain]) as guarded:
            _require_active_notes_dataset(guarded, envelope.dataset_id, owner)
            stored = guarded.get_envelope_by_server_cursor(envelope.server_cursor)
            if (
                stored is None or stored.object_id is None or stored.dataset_id != envelope.dataset_id
                or stored.domain != envelope.domain or stored.object_id != envelope.object_id
                or stored.client_envelope_id != envelope.client_envelope_id
                or stored.device_id != SERVER_ORIGIN_DEVICE_ID
                or stored.routing_metadata.get("server_owner_user_id") != owner
            ):
                raise SyncServerOriginMaterializationError(envelope)
            envelope = stored
            if stored.apply_status in {"pending", "failed"}:
                head = guarded.get_current_head(stored.dataset_id, stored.domain, stored.object_id)
                if head is None or head.server_cursor != stored.server_cursor:
                    raise SyncServerOriginBaseChangedError(stored.object_id)
                unit = (
                    guarded.list_mutation_group(stored.dataset_id, stored.mutation_group_id)
                    if stored.mutation_group_id else [stored]
                )
                with guarded.materialization_guard(unit) as locked:
                    service._materialize_envelope(stored, store=locked)
                    envelope = service._envelope_snapshot(stored, store=locked)
        if envelope.apply_status != "applied":
            raise SyncServerOriginMaterializationError(envelope)
        return envelope

    if envelope.apply_status in {"conflict", "superseded"}:
        raise SyncServerOriginMaterializationError(envelope)
    if envelope.apply_status != "applied":
        service._materialize_envelope(envelope)
        envelope = service._envelope_snapshot(envelope)
    if envelope.apply_status != "applied":
        raise SyncServerOriginMaterializationError(envelope)
    return envelope


@dataclass(frozen=True, slots=True)
class AppliedServerOriginObject:
    """One new Sync object whose server projection the caller has already committed."""

    domain: SyncDomain
    operation: SyncOperation
    object_id: str
    payload: dict[str, object]
    parent_id: str | None = None


def capture_applied_server_origin_write(
    service: SyncV2Service,
    *,
    user_id: str,
    source: str,
    claims: Sequence[tuple[SyncDomain, str]],
    write: Callable[[], _WriteResult],
    describe: Callable[[_WriteResult], Sequence[AppliedServerOriginObject]],
) -> _WriteResult:
    """Run a product write inside the Sync projection fence and publish what it created.

    ``capture_server_origin_mutation`` appends an envelope and lets a
    materializer write the projection. That cannot carry a write that must
    validate and commit under the product owner's own transaction, such as a
    versioned chat history admission. Here the order is reversed: the caller's
    ``write`` commits the projection, then each object it created is recorded as
    an accepted envelope that is already applied, with matching object state.
    No materializer runs, so the caller's rows are never rewritten.

    Everything on the Sync side happens in one transaction that holds the
    dataset projection fence, so no other envelope can be accepted or projected
    for the dataset in between. A ``write`` that raises records nothing. The
    product commit and the Sync commit are still two commits: if the second is
    lost, the object exists on the server without an envelope. ``write`` must
    therefore be idempotent, because the retried request is what publishes it.

    Args:
        service: The owner's active Sync service.
        user_id: The authenticated owner.
        source: Routing label for the envelopes, such as ``server_api``.
        claims: The ``(domain, object_id)`` pairs known before the write: what it
            may create, and anything else ``describe`` may report. Their domains
            are the ones fenced. A claimed id whose Sync history is not yet
            applied refuses before the write.
        write: The idempotent product write. It runs at most once per call.
        describe: Maps the write's result to the objects to publish, parents
            first. Only a first-revision create (``upsert`` or ``append``) can be
            published. An object that already has Sync history is skipped, so a
            replayed write publishes nothing twice.

    Returns:
        Whatever ``write`` returned.

    Raises:
        SyncServerOriginMutationNotSupportedError: The dataset policy does not
            allow server-origin writes. Raised before the write.
        SyncMaterializationPredecessorError: An unresolved projection conflict
            blocks new history in the dataset and a claimed id is not published
            yet. Raised before the write.
        SyncServerOriginMaterializationError: A claimed id has Sync history that
            is not applied. Raised before the write.
        SyncStoreError: The dataset, domain or fence is unavailable (before the
            write), or the committed write could not be recorded. Every failure
            after the write is raised as this error and leaves the Sync log
            unchanged. An error raised by ``write`` itself propagates as is.
    """

    domains = list(dict.fromkeys(domain for domain, _object_id in claims))
    if not domains:
        raise SyncStoreError("Sync applied capture requires at least one claimed object")
    dataset = _active_default_personal_dataset(service, user_id, chat_only=set(domains) <= {"chat.conversation", "chat.message"})
    if not server_frontend_mutation_enabled_for_policy(dataset.encryption_policy):
        raise SyncServerOriginMutationNotSupportedError(dataset, domains[0])
    for domain in domains:
        if domain not in dataset.domains:
            raise SyncStoreError(f"Sync domain is not enrolled for this dataset: {domain}")
        if not service.adapters.has_domain(domain) or not service.adapters.supports_version(
            domain, _APPLIED_CAPTURE_ADAPTER_VERSION
        ):
            raise SyncStoreError(f"Adapter version is not supported for {domain}")

    # Only a failure of the product write itself is the caller's to interpret. A failure
    # before it means nothing was written; a failure after it, including the Sync commit,
    # means the write stands unpublished. Both are Sync failures and are raised as such.
    phase = "fence"
    try:
        with service.store.projection_fence(dataset.dataset_id, domains) as guarded:
            _require_claims_publishable(service, guarded, dataset, claims, user_id=user_id)
            phase = "write"
            result = write()
            phase = "record"
            context = SyncAdapterContext(
                get_head=lambda domain, object_id: guarded.get_current_head(dataset.dataset_id, domain, object_id),
                list_heads=lambda domain: service._list_current_heads_for_adapter(
                    dataset.dataset_id, domain, store=guarded
                ),
            )
            for item in describe(result):
                if item.operation not in _APPLIED_CAPTURE_OPERATIONS:
                    raise SyncStoreError("Sync applied capture records only newly created objects")
                if (
                    guarded.get_current_head(dataset.dataset_id, item.domain, item.object_id) is not None
                    or guarded.get_object_state(dataset.dataset_id, item.domain, item.object_id) is not None
                ):
                    continue
                record_applied_server_origin_object(
                    service, guarded, dataset, item, user_id=user_id, source=source, context=context
                )
    except Exception as exc:
        if phase == "write":
            raise
        if phase == "record":
            logger.warning(
                "Sync capture failed after a server-origin write committed; retrying the request publishes it. "
                "dataset={} claims={} error={}",
                dataset.dataset_id,
                list(claims),
                type(exc).__name__,
            )
        if isinstance(exc, SyncStoreError):
            raise
        raise SyncStoreError(
            "Sync could not record the applied server-origin write"
            if phase == "record"
            else "Sync projection fence is unavailable"
        ) from exc
    return result


def _require_claims_publishable(
    service: SyncV2Service,
    guarded: SyncV2Store,
    dataset: SyncDataset,
    claims: Sequence[tuple[SyncDomain, str]],
    *,
    user_id: str,
) -> None:
    """Refuse, before the product write, a claim the dataset could not accept afterwards."""

    def current_heads() -> list[SyncEnvelope | None]:
        return [guarded.get_current_head(dataset.dataset_id, domain, object_id) for domain, object_id in claims]

    heads = current_heads()
    # A pure replay publishes nothing, so it keeps working whatever blocks the dataset.
    if all(head is not None and head.apply_status == "applied" for head in heads):
        return
    # A dataset blocked by a projection conflict accepts no new history. A stranded
    # tombstone of an object without Sync state is settled here; any other conflict
    # refuses the write.
    blocker, settled = service.settle_stranded_tombstones(
        user_id=user_id, dataset_id=dataset.dataset_id, store=guarded
    )
    if settled:
        heads = current_heads()
    for head in heads:
        if head is not None and head.apply_status != "applied":
            raise SyncServerOriginMaterializationError(head)
    if blocker is not None and any(head is None for head in heads):
        raise SyncMaterializationPredecessorError(
            apply_status="conflict",
            conflict_id=blocker.conflict_id,
            domain=blocker.domain,
            entity_id=blocker.entity_id,
            server_sequence=blocker.server_sequence,
        )


def delete_unenrolled_server_origin_objects(
    service: SyncV2Service,
    *,
    user_id: str,
    objects: Sequence[tuple[SyncDomain, str]],
    delete: Callable[[Sequence[tuple[SyncDomain, str]]], None],
    tombstones: Sequence[AppliedServerOriginObject] = (),
    source: str = "server_api",
    published_out: list[tuple[SyncDomain, str]] | None = None,
    refuse_while_blocked: bool = False,
    retention_note_version: int | None = None,
    held_elsewhere_out: list[tuple[SyncDomain, str]] | None = None,
) -> list[tuple[SyncDomain, str]]:
    """Delete, outside the log, the objects the dataset has never held, publish them by id, and return the rest.

    An object is enrolled when the dataset holds Sync history for it: a current
    head or object state. A chat that predates the profile, a row written by a
    path that publishes nothing, and a row whose capture was lost have neither.
    No device received such a row through this dataset, so its delete is not
    sent through the log: ``delete`` removes it from the owner's database, the
    same write the route makes when no profile is active.

    A device can still hold a copy by another route (§5.2 of the D7 note: an
    adopted row, or a chat both sides had before the profile). So each object in
    ``tombstones`` that ``delete`` removed is then published as a tombstone that
    carries its id and no content, recorded as already applied, as an applied
    capture records a create (owner decision Q8). A device that holds a copy
    deletes it, and one that never had the row applies it as a no-op (§5.4).
    Publishing is skipped while an unresolved conflict blocks the dataset (the
    direct delete must keep working then, as it did before), and for a row
    another dataset of the owner holds (its history is that dataset's).

    The check, ``delete`` and the publication run inside the dataset projection
    fence, so no envelope for one of these ids can be accepted or projected in
    between. An object whose history is accepted but not applied yet is not
    "never seen" (a device may already have pulled it); it is returned with the
    enrolled ones and the tombstone append then settles or refuses it.

    A request that names both kinds is refused as a whole when the dataset cannot
    take the tombstones: nothing is deleted directly if an unresolved conflict
    blocks the dataset and an enrolled object is among ``objects``.

    Args:
        service: The owner's active Sync service.
        user_id: The authenticated owner.
        objects: The ``(domain, object_id)`` pairs the route is about to delete.
        delete: Removes the given objects from the owner's database. Called at
            most once, with the objects that have no Sync history, in order. It
            may leave some of them for a later call (the chat route deletes a
            chat after its messages).
        tombstones: The id-only tombstone to publish for each object ``delete``
            removes, in publication order: ``operation = "tombstone"``, its
            ``parent_id`` and a payload with no content. An object without one,
            or that turns out to be enrolled, is not published here.
        source: Routing label for the published envelopes.
        published_out: When given, receives the ``(domain, object_id)`` of each
            id-only tombstone that was published and committed. It stays
            unchanged when nothing was published (a blocked dataset, a row
            another dataset holds, or a Sync transaction that rolled back).
        refuse_while_blocked: For a caller that can come back later (the Notes
            Trash retention job): while an unresolved conflict blocks the
            dataset, objects without Sync history are refused too, before
            any delete, instead of deleted directly with nothing published.
        retention_note_version: Trash version verified by the guarded delete
            of a single note. Preserve it as the initial tombstone revision
            while the retention caller still holds the product transaction.
        held_elsewhere_out: When given, receives the ``(domain, object_id)`` of
            each object ``delete`` removed whose tombstone is not published
            because another dataset of the owner holds it, now or later (Q9).

    Returns:
        The objects that have Sync history, in the given order. The caller
        tombstones them through ``capture_server_origin_mutation``.

    Raises:
        SyncServerOriginMutationNotSupportedError: The dataset policy does not
            allow server-origin writes. Raised before any delete.
        SyncMaterializationPredecessorError: An enrolled object needs a tombstone
            and an unresolved projection conflict blocks the dataset, or, with
            ``refuse_while_blocked``, any object while it is blocked. Raised
            before any delete.
        SyncStoreError: The dataset, a domain or the fence is unavailable, or a
            tombstone is not an id-only delete of one of ``objects``. Raised
            before any delete. An error raised by ``delete`` itself propagates as
            is. A publication or fence that fails after ``delete`` returned is
            logged and not raised: the rows are deleted, and the log records
            nothing (the Sync transaction rolls back as a whole).
    """

    targets = list(objects)
    if retention_note_version is not None and (
        not refuse_while_blocked or len(targets) != 1 or targets[0][0] != "notes.note"
        or isinstance(retention_note_version, bool) or not isinstance(retention_note_version, int)
        or retention_note_version < 1
    ):
        raise SyncStoreError("Retention requires a single note with a positive Trash version")
    domains = list(dict.fromkeys(domain for domain, _object_id in targets))
    if not domains:
        return []
    dataset = _active_default_personal_dataset(service, user_id, chat_only=set(domains) <= {"chat.conversation", "chat.message"})
    if not server_frontend_mutation_enabled_for_policy(dataset.encryption_policy):
        raise SyncServerOriginMutationNotSupportedError(dataset, domains[0])
    for domain in domains:
        if domain not in dataset.domains:
            raise SyncStoreError(f"Sync domain is not enrolled for this dataset: {domain}")
    _require_publishable_tombstones(service, tombstones, targets)

    enrolled: list[tuple[SyncDomain, str]] = []
    unenrolled: list[tuple[SyncDomain, str]] = []
    published: list[tuple[SyncDomain, str]] = []
    phase = "fence"
    try:
        with service.store.projection_fence(dataset.dataset_id, domains) as guarded:
            # A delete that ran before this rule existed may have left its tombstone as the
            # head of one of these objects. Settling it first lets the retry go through.
            blocker, _settled = service.settle_stranded_tombstones(
                user_id=user_id, dataset_id=dataset.dataset_id, store=guarded
            )
            for domain, object_id in targets:
                has_history = (
                    guarded.get_current_head(dataset.dataset_id, domain, object_id) is not None
                    or guarded.get_object_state(dataset.dataset_id, domain, object_id) is not None
                )
                (enrolled if has_history else unenrolled).append((domain, object_id))
            if blocker is not None and (enrolled or (refuse_while_blocked and unenrolled)):
                raise SyncMaterializationPredecessorError(
                    apply_status="conflict",
                    conflict_id=blocker.conflict_id,
                    domain=blocker.domain,
                    entity_id=blocker.entity_id,
                    server_sequence=blocker.server_sequence,
                )
            if unenrolled:
                phase = "delete"
                delete(unenrolled)
                phase = "publish"
                # A row another dataset of the owner holds came from that dataset's history
                # (route 3 in §5.2). A replica holding it there would read a tombstone of it in
                # this dataset as not its own to apply, and record a conflict, so none is sent.
                deleted_now = set(unenrolled)
                others = other_datasets_of_owner(guarded, dataset.dataset_id)
                to_publish: list[AppliedServerOriginObject] = []
                for item in tombstones:
                    if (item.domain, item.object_id) not in deleted_now:
                        continue
                    if held_by_another_dataset(
                        guarded,
                        dataset_id=dataset.dataset_id,
                        domain=item.domain,
                        object_id=item.object_id,
                        others=others,
                    ):
                        if held_elsewhere_out is not None:
                            held_elsewhere_out.append((item.domain, item.object_id))
                        continue
                    to_publish.append(item)
                if to_publish and blocker is not None:
                    logger.info(
                        "Sync deleted objects without Sync history while the dataset is blocked; "
                        "their tombstones are not published. dataset={} objects={} conflict={}",
                        dataset.dataset_id,
                        [(item.domain, item.object_id) for item in to_publish],
                        blocker.conflict_id,
                    )
                elif to_publish:
                    context = SyncAdapterContext(
                        get_head=lambda domain, object_id: guarded.get_current_head(
                            dataset.dataset_id, domain, object_id
                        ),
                        list_heads=lambda domain: service._list_current_heads_for_adapter(
                            dataset.dataset_id, domain, store=guarded
                        ),
                    )
                    for item in to_publish:
                        record_applied_server_origin_object(
                            service, guarded, dataset, item, user_id=user_id, source=source, context=context,
                            object_revision=retention_note_version if retention_note_version is not None else 1,
                        )
                        published.append((item.domain, item.object_id))
                phase = "deleted"
    except Exception as exc:
        if phase == "delete":
            raise
        if phase in {"publish", "deleted"}:
            # The rows are deleted in the owner's database. The Sync transaction held the
            # fence, at most a settlement that the next write repeats, and the id-only
            # tombstones; it rolled back as a whole, so nothing the caller relies on changed.
            # A device holding a copy outside Sync is not told: the delete behaves as before Q8.
            logger.warning(
                "Sync did not record the id-only tombstones of a direct delete of objects without Sync history. "
                "dataset={} objects={} error={}",
                dataset.dataset_id,
                unenrolled,
                type(exc).__name__,
            )
            return enrolled
        if isinstance(exc, SyncStoreError):
            raise
        raise SyncStoreError("Sync projection fence is unavailable") from exc
    if published:
        logger.info(
            "Sync published id-only tombstones of a direct delete. dataset={} objects={}",
            dataset.dataset_id,
            published,
        )
        if published_out is not None:
            published_out.extend(published)
    return enrolled


@dataclass(frozen=True, slots=True)
class UnpublishedServerOriginObject:
    """An object the owner's database holds, or held, that Sync may never have recorded.

    Attributes:
        domain: The object's domain.
        object_id: The object's id.
        parent_id: The chat of a ``chat.message``.
        deleted: The owner deleted it: only its id may be published (#3198).
        update: Refresh existing applied history without enrolling an unseen object.
        edited_create: A create also carries an edit; refresh it if already enrolled.
    """

    domain: SyncDomain
    object_id: str
    parent_id: str | None = None
    deleted: bool = False
    update: bool = False
    edited_create: bool = False


UnpublishedObjectOutcome = Literal[
    "published",
    "already_published",
    "held_by_another_dataset",
    "withheld",
    "refused",
    "blocked",
]


@dataclass(frozen=True, slots=True)
class UnpublishedObjectResult:
    """What :func:`publish_unpublished_server_origin_objects` did with one object.

    ``outcome`` is one of:

    * ``published``: recorded in the log, already applied.
    * ``already_published``: the log already holds it (a create that has any
      history, or a delete that is already a tombstone there). Nothing new.
    * ``held_by_another_dataset``: another dataset of the owner holds it, or
      the chat of a message (Q9). Nothing is published.
    * ``withheld``: ``describe`` returned nothing to publish.
    * ``refused``: it cannot be published as it stands; ``error_code`` says
      why (the adapter refused it).
    * ``blocked``: it needs new history and the dataset cannot take any now
      (an unresolved conflict, an adapter that asks to retry, or a delete of
      an object whose history is not applied yet, which may still apply).
      ``error_code`` says which. Nothing after it was looked at.
    """

    item: UnpublishedServerOriginObject
    outcome: UnpublishedObjectOutcome
    error_code: str | None = None


def applied_capture_refusal(service: SyncV2Service, dataset: SyncDataset, domain: SyncDomain) -> str | None:
    """Return why an applied capture can never publish ``domain`` into ``dataset``, or ``None`` if it can.

    These hold for as long as the dataset's policy, enrollment and adapters do,
    so waiting does not help.
    """

    if not server_frontend_mutation_enabled_for_policy(dataset.encryption_policy):
        return CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE
    if domain not in dataset.domains:
        return "sync_domain_not_enrolled"
    if not service.adapters.has_domain(domain) or not service.adapters.supports_version(
        domain, _APPLIED_CAPTURE_ADAPTER_VERSION
    ):
        return "unsupported_adapter_version"
    return None


def publish_unpublished_server_origin_objects(
    service: SyncV2Service,
    *,
    user_id: str,
    source: str,
    objects: Sequence[UnpublishedServerOriginObject],
    describe: Callable[[UnpublishedServerOriginObject], AppliedServerOriginObject | None],
) -> list[UnpublishedObjectResult]:
    """Publish, in order, objects the owner saved or deleted outside the log, as already applied.

    This is the outbox drain's half of an applied capture (sync doc §4.2): the
    owner write committed earlier, in its own transaction, and here each object
    is recorded as the envelope a routed write would have produced, with object
    state, already applied. No materializer runs, so the owner's rows are never
    rewritten.

    Everything happens in one Sync transaction that holds the dataset projection
    fence. ``describe`` reads the owner's row inside it, so a routed delete or
    rename of the same id is serialized against the publication. Per object:

    * **Update.** Never enroll a new object or revive a tombstone. Wait for
      unapplied history and publish only if the live payload has changed.
    * **It has Sync history** (a head or object state). A create is
      ``already_published``: the object id is the identity, so nothing is
      published twice. A delete whose object is already a tombstone in the log
      is ``already_published`` too. A delete of an object the log still holds
      live (it was published, then the owner deleted it) is recorded as a
      tombstone on that applied state; if that history is not applied, it is
      ``blocked`` (``sync_object_history_not_applied``): it may apply yet.
    * **It has none.** If another dataset of the owner holds it, or the chat
      of a message, it is ``held_by_another_dataset`` (Q9, §5.2 route 3). A
      message create whose chat has no history in the dataset (refused
      earlier in this pass, failed before, or never recorded) is ``refused``
      with ``PARENT_NOT_PUBLISHED_CODE``: no device could apply it without
      its chat. Otherwise ``describe`` returns what to publish: the create read back from
      the stored row, or, for a row deleted since, its id-only tombstone, never
      its content (#3198, §5.4). It is recorded as the object's first revision.

    Before anything, a stranded tombstone that blocks the dataset is settled (as
    ``_require_claims_publishable`` does). While another unresolved conflict
    blocks it, objects that need new history are not published: the first such
    object is ``blocked`` and the pass stops there, so a message never goes
    ahead of its chat. Objects before it that need nothing new still settle.

    Args:
        service: The owner's active Sync service.
        user_id: The owner.
        source: Routing label of the envelopes; it also keys their ids.
        objects: The objects, parents first.
        describe: Builds the object to publish from the owner's database:
            ``upsert`` or ``append`` for a live row, ``tombstone`` with an
            id-only payload for a deleted one, or ``None`` to publish nothing.
            For an object marked ``deleted`` only a tombstone is accepted.

    Returns:
        One result per object looked at, in order. After a ``blocked`` result
        the remaining objects were not looked at.

    Raises:
        SyncUnpublishedObjectError: Publishing one object raised (``describe``
            included); its ``index`` names the object and the error is
            chained. Nothing was published.
        SyncStoreError: No active default personal dataset, a domain that is
            not enrolled or a policy that refuses server-origin writes (check
            :func:`applied_capture_refusal` first), the fence is unavailable or
            busy (``SyncMaterializationBusyError``, also when an object meets
            the busy error), or the Sync transaction failed. Nothing was
            published.
    """

    items = list(objects)
    if not items:
        return []
    domains = list(dict.fromkeys(item.domain for item in items))
    dataset = _active_default_personal_dataset(
        service, user_id, chat_only=set(domains) <= {"chat.conversation", "chat.message"}
    )
    for domain in domains:
        refusal = applied_capture_refusal(service, dataset, domain)
        if refusal == CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE:
            raise SyncServerOriginMutationNotSupportedError(dataset, domain)
        if refusal is not None:
            raise SyncStoreError(f"Sync cannot publish {domain} into this dataset: {refusal}")

    results: list[UnpublishedObjectResult] = []
    published: list[tuple[SyncDomain, str]] = []
    phase = "fence"
    try:
        with service.store.projection_fence(dataset.dataset_id, domains) as guarded:
            phase = "publish"
            blocker, _settled = service.settle_stranded_tombstones(
                user_id=user_id, dataset_id=dataset.dataset_id, store=guarded
            )
            others = other_datasets_of_owner(guarded, dataset.dataset_id)
            context = SyncAdapterContext(
                get_head=lambda domain, object_id: guarded.get_current_head(dataset.dataset_id, domain, object_id),
                list_heads=lambda domain: service._list_current_heads_for_adapter(
                    dataset.dataset_id, domain, store=guarded
                ),
            )
            for index, item in enumerate(items):
                try:
                    result = _publish_one_unpublished_object(
                        service,
                        guarded,
                        dataset,
                        item,
                        user_id=user_id,
                        source=source,
                        blocker=blocker,
                        others=others,
                        context=context,
                        describe=describe,
                    )
                except SyncMaterializationBusyError:
                    raise  # contention, not this object's own failure
                except Exception as exc:
                    raise SyncUnpublishedObjectError(index, exc) from exc
                results.append(result)
                if result.outcome == "published":
                    published.append((item.domain, item.object_id))
                if result.outcome == "blocked":
                    break
    except Exception as exc:
        # The Sync transaction rolled back as a whole: nothing in it was published.
        if isinstance(exc, SyncStoreError):
            raise
        raise SyncStoreError(
            "Sync could not publish the unpublished objects" if phase == "publish" else "Sync projection fence is unavailable"
        ) from exc
    if published:
        logger.info(
            "Sync published objects saved outside the log, as already applied. dataset={} source={} objects={}",
            dataset.dataset_id,
            source,
            published,
        )
    return results


def _publish_one_unpublished_object(
    service: SyncV2Service,
    guarded: SyncV2Store,
    dataset: SyncDataset,
    item: UnpublishedServerOriginObject,
    *,
    user_id: str,
    source: str,
    blocker: SyncConflict | None,
    others: Sequence[SyncDataset],
    context: SyncAdapterContext,
    describe: Callable[[UnpublishedServerOriginObject], AppliedServerOriginObject | None],
) -> UnpublishedObjectResult:
    """Decide and record one object inside the fence of :func:`publish_unpublished_server_origin_objects`."""

    refresh = item.update or item.edited_create
    if refresh and (item.deleted or item.domain not in {"chat.conversation", "notes.note"}):
        raise SyncStoreError("Only live conversations and notes can be updated from the outbox")
    head = guarded.get_current_head(dataset.dataset_id, item.domain, item.object_id)
    state = guarded.get_object_state(dataset.dataset_id, item.domain, item.object_id)
    base: SyncObjectState | None = None
    known = head is not None or state is not None
    if (refresh or not known) and _held_by_another_dataset(guarded, dataset, item, others):
        return UnpublishedObjectResult(item, "held_by_another_dataset")
    if known:
        if not refresh and (not item.deleted or _is_tombstoned(head, state)):
            return UnpublishedObjectResult(item, "already_published")
        if (
            head is None
            or state is None
            or head.apply_status != "applied"
            or head.server_cursor != state.latest_server_cursor
        ):
            # Neither an update nor a tombstone can build on history that may still apply.
            return UnpublishedObjectResult(item, "blocked", HISTORY_NOT_APPLIED_CODE)
        if refresh and _is_tombstoned(head, state):
            return UnpublishedObjectResult(item, "already_published")
        if refresh and state.deleted:
            return UnpublishedObjectResult(item, "withheld")
        base = state
    elif item.update:
        return UnpublishedObjectResult(item, "withheld")
    if blocker is not None:
        return UnpublishedObjectResult(item, "blocked", SyncMaterializationPredecessorError.error_code)
    described = describe(item)
    if described is None:
        if item.domain == "notes.note" and not (item.deleted or item.update):
            return UnpublishedObjectResult(item, "refused", "sync_outbox_create_unsupported")
        return UnpublishedObjectResult(item, "withheld")
    if (described.domain, described.object_id) != (item.domain, item.object_id):
        raise SyncStoreError("Sync can publish only the object it was asked about")
    # The fence covers only this dataset. A peer dataset can be enrolled
    # and project into the shared row during describe. Device history is
    # committed before projection, so check again against the frozen payload.
    if refresh and held_by_another_dataset(
        guarded, dataset_id=dataset.dataset_id, domain=item.domain, object_id=item.object_id
    ):
        return UnpublishedObjectResult(item, "held_by_another_dataset")
    if _chat_not_published(guarded, dataset, described):
        return UnpublishedObjectResult(item, "refused", PARENT_NOT_PUBLISHED_CODE)
    updating = refresh and base is not None
    if updating:
        if head is None or described.operation != "upsert":
            raise SyncStoreError("An outbox update requires an applied upsert base")
        if canonical_payload_hash(described.payload)[0] == head.payload_hash:
            return UnpublishedObjectResult(item, "already_published")
    if item.deleted and described.operation != "tombstone":
        raise SyncStoreError("Sync publishes only the id-only tombstone of an object the owner deleted")
    if base is None and described.operation not in {*_APPLIED_CAPTURE_OPERATIONS, "tombstone"}:
        raise SyncStoreError("Sync applied capture records only newly created or deleted objects")
    try:
        record_applied_server_origin_object(
            service, guarded, dataset, described, user_id=user_id, source=source, context=context, base=base,
            update=updating,
        )
    except SyncServerOriginRefusedError as exc:
        if item.domain == "notes.note" and not (item.deleted or updating) and exc.error_code == "notes_note_already_exists":
            return UnpublishedObjectResult(item, "already_published")
        return UnpublishedObjectResult(item, "blocked" if exc.retryable else "refused", exc.error_code)
    return UnpublishedObjectResult(item, "published")


def _chat_not_published(guarded: SyncV2Store, dataset: SyncDataset, described: AppliedServerOriginObject) -> bool:
    """Whether ``described`` is a message create whose chat the dataset holds no history of.

    History is a head or an object state, as for the object being published
    (:func:`_publish_one_unpublished_object`). The chat was refused or failed,
    earlier in this pass or before, or never recorded. A tombstone needs no
    chat (a device holding a copy outside Sync applies it), and a dataset that
    does not enrol chats has none to wait for.
    """
    if (
        described.domain != "chat.message"
        or described.operation == "tombstone"
        or described.parent_id is None
        or "chat.conversation" not in dataset.domains
    ):
        return False
    chat: tuple[SyncDomain, str] = ("chat.conversation", described.parent_id)
    return (
        guarded.get_current_head(dataset.dataset_id, *chat) is None
        and guarded.get_object_state(dataset.dataset_id, *chat) is None
    )


def _is_tombstoned(head: SyncEnvelope | None, state: SyncObjectState | None) -> bool:
    if head is not None:
        return head.deleted or head.operation == "tombstone"
    return state is not None and state.deleted


def _held_by_another_dataset(
    guarded: SyncV2Store,
    dataset: SyncDataset,
    item: UnpublishedServerOriginObject,
    others: Sequence[SyncDataset],
) -> bool:
    """Q9: the object, or the chat of a message, came from another dataset of the owner."""

    if held_by_another_dataset(
        guarded, dataset_id=dataset.dataset_id, domain=item.domain, object_id=item.object_id, others=others
    ):
        return True
    return (
        item.domain == "chat.message"
        and item.parent_id is not None
        and held_by_another_dataset(
            guarded,
            dataset_id=dataset.dataset_id,
            domain="chat.conversation",
            object_id=item.parent_id,
            others=others,
        )
    )


def default_dataset_object_state(
    service: SyncV2Service,
    *,
    user_id: str,
    domain: SyncDomain,
    object_id: str,
) -> SyncObjectState | None:
    """Return the object state the owner's default personal dataset holds for one object.

    Server-origin writes go to that dataset, so this is the state a server-origin
    tombstone would build on. ``None`` means the dataset never applied an
    envelope for the object.

    Raises:
        SyncStoreError: The default personal dataset is not found.
    """

    dataset = _active_default_personal_dataset(
        service, user_id, chat_only=domain in {"chat.conversation", "chat.message"}
    )
    return service.store.get_object_state(dataset.dataset_id, domain, object_id)


def default_dataset_object_head(
    service: SyncV2Service,
    *,
    user_id: str,
    domain: SyncDomain,
    object_id: str,
) -> SyncEnvelope | None:
    """Return the latest envelope the owner's default personal dataset accepted for one object.

    The head runs ahead of :func:`default_dataset_object_state` while that
    envelope is not applied: its projection is pending, or failed. A new
    envelope must build on the head, so nothing can be appended for the object
    until it applies.

    Raises:
        SyncStoreError: The default personal dataset is not found.
    """

    dataset = _active_default_personal_dataset(
        service, user_id, chat_only=domain in {"chat.conversation", "chat.message"}
    )
    return service.store.get_current_head(dataset.dataset_id, domain, object_id)


def complete_server_origin_capture(service: SyncV2Service, envelope: SyncEnvelope) -> SyncEnvelope:
    """Apply a server-origin envelope accepted earlier whose projection did not finish, and return it applied.

    An envelope that applied meanwhile is returned as it is. Projection is
    idempotent and runs under the dataset's projection lock, so a concurrent
    caller completing the same envelope is safe.

    Raises:
        SyncServerOriginMaterializationError: It still does not apply, or it
            conflicted.
        SyncStoreError: The envelope is not a server-origin one.
    """

    if envelope.device_id != SERVER_ORIGIN_DEVICE_ID:
        raise SyncStoreError("Only a server-origin envelope can be completed by the server")
    return _require_capture_applied(service, envelope)


def _require_publishable_tombstones(
    service: SyncV2Service,
    tombstones: Sequence[AppliedServerOriginObject],
    targets: Sequence[tuple[SyncDomain, str]],
) -> None:
    """Refuse, before any delete, a tombstone the direct delete could not publish."""

    target_set = set(targets)
    for item in tombstones:
        if item.operation != "tombstone" or (item.domain, item.object_id) not in target_set:
            raise SyncStoreError("Sync publishes only the id-only tombstone of an object it deletes directly")
        if not service.adapters.has_domain(item.domain) or not service.adapters.supports_version(
            item.domain, _APPLIED_CAPTURE_ADAPTER_VERSION
        ):
            raise SyncStoreError(f"Adapter version is not supported for {item.domain}")


def record_applied_server_origin_object(
    service: SyncV2Service,
    guarded: SyncV2Store,
    dataset: SyncDataset,
    item: AppliedServerOriginObject,
    *,
    user_id: str,
    source: str,
    context: SyncAdapterContext,
    base: SyncObjectState | None = None,
    object_revision: int = 1,
    update: bool = False,
) -> SyncEnvelope:
    """Append one envelope the server already projected and mark it applied in the guarded transaction.

    Without ``base`` the object has no Sync history, so the envelope is its
    initial revision, preserving the native revision of first-link snapshots. A tombstone (the id-only delete of a row the
    server deleted directly) is recorded as a deleted object.

    With ``base``, record a tombstone or an explicit outbox update on the
    applied state. Each update needs a distinct key, even when the owner
    restores an old value. Keep existing snapshot and tombstone ids stable.

    Raises:
        SyncServerOriginRefusedError: The domain adapter refused the envelope.
            Nothing was stored.
    """

    deleted = item.operation == "tombstone"
    if update:
        if (
            item.operation != "upsert"
            or item.domain not in {"chat.conversation", "notes.note"}
            or base is None
            or base.deleted
            or (base.dataset_id, base.domain, base.object_id) != (dataset.dataset_id, item.domain, item.object_id)
        ):
            raise SyncStoreError("An outbox update requires the live applied state of the same object")
    elif base is not None and not deleted:
        raise SyncStoreError("Sync records only a tombstone on top of an object's applied state")
    if base is not None:
        object_revision = base.object_revision + 1
    if item.domain == "chat.message" and "attachments" in item.payload:
        from .chat_files import bound_files
        bound_files(service, guarded, dataset, item.object_id, item.payload, read=True)
    payload_hash, payload_size = canonical_payload_hash(item.payload)
    stable_key = _applied_server_origin_stable_key(
        source=source, domain=item.domain, operation=item.operation, object_id=item.object_id
    )
    if update:
        stable_key = f"{stable_key}:revision:{object_revision}"
    envelope = SyncEnvelopeCreate(
        dataset_id=dataset.dataset_id,
        client_envelope_id=stable_server_origin_envelope_id(dataset.dataset_id, item.domain, stable_key),
        domain=item.domain,
        operation=item.operation,
        object_id=item.object_id,
        device_id=SERVER_ORIGIN_DEVICE_ID,
        client_sequence=None,
        base_server_cursor=None if base is None else base.latest_server_cursor,
        base_object_revision=None if base is None else base.object_revision,
        base_object_hash=None if base is None else base.object_hash,
        object_revision=object_revision,
        parent_id=item.parent_id,
        schema_version=2 if item.domain == "chat.message" and "attachments" in item.payload else 1,
        adapter_version=2 if item.domain == "chat.message" and "attachments" in item.payload else 1,
        payload=dict(item.payload),
        payload_hash=payload_hash,
        payload_size_bytes=payload_size,
        created_at_client=service.clock() or None,
        deleted=deleted,
        encryption_metadata={"policy": DEFAULT_M1_ENCRYPTION_POLICY},
        routing_metadata={
            "source": source,
            "origin": "server",
            "server_device_id": SERVER_ORIGIN_DEVICE_ID,
            "server_owner_user_id": user_id,
        },
        stable_key=stable_key,
    )
    outcome = service._evaluate_envelope(dataset, envelope, context=context)
    if not isinstance(outcome, AdapterAccepted):
        raise SyncServerOriginRefusedError(outcome)

    inserted = (
        guarded.insert_chat_source_snapshot(envelope, user_id)
        if source == "chat-first-link" else guarded.insert_envelope(envelope)
    )
    if inserted.server_cursor is None:
        raise SyncStoreError("Stored Sync envelope is missing a server cursor")
    guarded.upsert_object_state(
        SyncObjectState(
            dataset_id=dataset.dataset_id,
            domain=item.domain,
            object_id=item.object_id,
            object_revision=object_revision,
            object_hash=payload_hash,
            latest_server_cursor=inserted.server_cursor,
            deleted=deleted,
        )
    )
    return guarded.mark_envelope_apply_status(inserted.server_cursor, apply_status="applied")


def _applied_server_origin_stable_key(
    *,
    source: str,
    domain: SyncDomain,
    operation: SyncOperation,
    object_id: str,
) -> str:
    """Key an applied capture by object id, apart from ``Idempotency-Key`` stable keys."""

    digest = hashlib.sha256(object_id.encode("utf-8")).hexdigest()
    return f"{source}:{domain}:{operation}:applied:{digest}"


def applied_server_origin_envelope_id(
    dataset_id: str,
    *,
    source: str,
    domain: SyncDomain,
    operation: SyncOperation,
    object_id: str,
) -> str:
    """Return the deterministic envelope id of an object's applied capture."""

    return stable_server_origin_envelope_id(
        dataset_id,
        domain,
        _applied_server_origin_stable_key(source=source, domain=domain, operation=operation, object_id=object_id),
    )


def capture_server_origin_note_restore(
    service: SyncV2Service,
    *,
    user_id: str,
    object_id: str,
    note: Mapping[str, object],
    expected_version: int,
    source: str,
) -> ServerOriginCaptureResult:
    """Validate and capture a restore of the current Notes tombstone."""

    current_version = note.get("version")
    try:
        version_matches = int(current_version) == int(expected_version)
    except (TypeError, ValueError):
        version_matches = False
    if not bool(note.get("deleted")) or not version_matches:
        raise SyncServerOriginRestoreConflictError(object_id)

    return capture_server_origin_mutation(
        service,
        user_id=user_id,
        domain="notes.note",
        operation="upsert",
        object_id=object_id,
        payload={
            "title": str(note.get("title") or ""),
            "content": str(note.get("content") or ""),
            "conversation_id": note.get("conversation_id"),
            "message_id": note.get("message_id"),
        },
        source=source,
        routing_metadata={"restore_intent": True},
        existing_note=note,
    )


def server_origin_stable_key(
    *,
    source: str,
    domain: SyncDomain,
    operation: SyncOperation,
    idempotency_key: str | None,
) -> str | None:
    """Return a privacy-preserving stable key for API idempotency."""

    if idempotency_key is None:
        return None
    normalized = idempotency_key.strip()
    if not normalized:
        return None
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"{source}:{domain}:{operation}:{digest}"


def server_origin_object_id(domain: SyncDomain, idempotency_key: str | None) -> str | None:
    """Return a deterministic object id for active-Sync create retries."""

    if idempotency_key is None:
        return None
    normalized = idempotency_key.strip()
    if not normalized:
        return None
    digest = hashlib.sha256(f"{domain}:{normalized}".encode()).hexdigest()
    return f"{domain.replace('.', '-')}-{digest[:32]}"


def stable_server_origin_envelope_id(
    dataset_id: str,
    domain: SyncDomain,
    stable_key: str | None,
) -> str:
    """Return a deterministic client envelope id for active-Sync API retries."""

    digest = hashlib.sha256(f"{dataset_id}:{domain}:{stable_key}".encode()).hexdigest()
    return f"server-origin-{digest[:32]}"


def get_active_server_origin_sync_service_for_user(user_id: str) -> SyncV2Service | None:
    """Return the active personal service subject to the Notes restore barrier."""
    return _get_active_server_origin_sync_service(user_id, product="notes")


def get_active_chat_server_origin_sync_service_for_user(user_id: str) -> SyncV2Service | None:
    """Return the personal Chat service only when a device has selected both Chat domains."""
    return _get_active_server_origin_sync_service(user_id, product="chat")


def get_active_outbox_sync_service_for_user(user_id: str) -> SyncV2Service | None:
    """Discover either product for the sweep. Batches containing Notes still check the restore barrier at publish."""
    return _get_active_server_origin_sync_service(user_id, product="outbox")


def _get_active_server_origin_sync_service(
    user_id: str, *, product: Literal["notes", "chat", "outbox"]
) -> SyncV2Service | None:
    """Select the active personal service and enforce the relevant product's enrollment."""
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_unconfigured_default

    from .factory import existing_sync_v2_service_for_user

    service = existing_sync_v2_service_for_user(user_id)
    if service is None:
        if product != "chat":
            require_unconfigured_default(user_id)
        return None
    default = service._profile_manager()._default_personal_dataset(user_id, check_notes=False)
    if product == "notes" and service.notes_deletion_home is not None:
        service.notes_deletion_home.require_default_selection(user_id, default.dataset_id if default else None)
    if default is None or default.metadata.get(READING_ONLY_DATASET) is True:
        return None
    selected = selected_server_origin_products(service, default, user_id, product=product)
    return service if selected else None


def selected_server_origin_products(
    service: SyncV2Service,
    dataset: SyncDataset,
    user_id: str,
    *,
    product: Literal["notes", "chat", "outbox"] = "outbox",
) -> set[str]:
    """Return the selected products, keeping pre-selection homes' existing outbox behavior."""
    from .chat_first_link import CHAT_DOMAINS

    selected: set[str] = set()
    if product != "chat" and PRODUCT_SELECTIONS not in dataset.metadata:
        selected.add("notes")
        if product == "notes":
            return selected
    candidates = {"chat": CHAT_DOMAINS, "notes": ("notes.note",)}
    eligible = {
        name: domains
        for name, domains in candidates.items()
        if name not in selected
        and product in (name, "outbox")
        and (
            set(domains).issubset(dataset.domains)
            or (product == "outbox" and PRODUCT_SELECTIONS not in dataset.metadata)
        )
    }
    if not eligible:
        return selected
    # The dataset's default schema covers all M1 domains even when a device selected only Notes.
    # An offline or paused enrolled device still needs writes that happen while it is away.
    return selected | {
        name
        for dev in service.store.list_devices_for_user(user_id)
        if dev.client_type == "chatbook" and dev.status in {"active", "paused"}
        for name, domains in eligible.items()
        if set(domains).issubset(dev.capabilities.get("requested_domains", []))
        and selected_for_device(dataset.metadata, dev.device_id, domains)
    }


def canonical_payload_hash(payload: dict[str, object]) -> tuple[str, int]:
    """Return the canonical server-trusted payload hash and encoded size."""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}", len(encoded)


def _payload_matches_idempotent_replay(
    accepted: SyncEnvelope,
    payload: dict[str, object],
    payload_hash: str,
) -> bool:
    if accepted.payload_hash == payload_hash:
        return True
    if accepted.domain != "chat.message" or accepted.operation != "append":
        return False

    accepted_payload = dict(accepted.payload)
    replay_payload = dict(payload)
    accepted_payload.pop("timestamp", None)
    replay_payload.pop("timestamp", None)
    accepted_without_timestamp, _ = canonical_payload_hash(accepted_payload)
    replay_without_timestamp, _ = canonical_payload_hash(replay_payload)
    return accepted_without_timestamp == replay_without_timestamp


def find_default_personal_dataset(service: SyncV2Service, user_id: str) -> SyncDataset | None:
    """Return the owner's active default personal dataset, the one server-origin writes go to.

    ``None`` means the owner has no active profile: no such dataset, or it is
    archived. A Sync store that cannot be read raises.
    """

    for dataset in service.store.list_datasets_for_user(user_id):
        if is_default_personal_dataset(dataset) and dataset.metadata.get(READING_ONLY_DATASET) is not True:
            return dataset
    return None


def _active_default_personal_dataset(service: SyncV2Service, user_id: str, *, chat_only: bool = False) -> SyncDataset:
    dataset = find_default_personal_dataset(service, user_id)
    if not chat_only and service.notes_deletion_home is not None:
        service.notes_deletion_home.require_default_selection(user_id, dataset.dataset_id if dataset else None)
    if dataset is None:
        raise SyncStoreError("Sync default personal dataset was not found or is not accessible")
    return dataset


__all__ = [
    "SERVER_ORIGIN_DEVICE_ID",
    "STRANDED_TOMBSTONE_RESOLUTION_NOTE",
    "AppliedServerOriginObject",
    "ServerOriginCaptureResult",
    "CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE",
    "SyncServerOriginBaseChangedError",
    "SyncServerOriginRefusedError",
    "SyncUnpublishedObjectError",
    "HISTORY_NOT_APPLIED_CODE",
    "PARENT_NOT_PUBLISHED_CODE",
    "UnpublishedObjectOutcome",
    "UnpublishedObjectResult",
    "UnpublishedServerOriginObject",
    "applied_capture_refusal",
    "complete_server_origin_capture",
    "find_default_personal_dataset",
    "publish_unpublished_server_origin_objects",
    "default_dataset_object_head",
    "SyncServerOriginMaterializationError",
    "SyncServerOriginMutationNotSupportedError",
    "SyncServerOriginRestoreConflictError",
    "applied_server_origin_envelope_id",
    "canonical_payload_hash",
    "insert_personal_context_authority",
    "capture_applied_server_origin_write",
    "capture_server_origin_note_restore",
    "capture_server_origin_mutation",
    "default_dataset_object_state",
    "delete_unenrolled_server_origin_objects",
    "get_active_chat_server_origin_sync_service_for_user",
    "get_active_outbox_sync_service_for_user",
    "get_active_server_origin_sync_service_for_user",
    "selected_server_origin_products",
]
