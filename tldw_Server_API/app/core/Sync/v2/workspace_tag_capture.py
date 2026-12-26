"""Owner-only server-origin batches for native Workspace conversation tags."""

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

from . import server_origin
from .errors import SyncStoreError
from .models import WORKSPACE_TAG_DOMAINS, SyncDataset, SyncDatasetCreate, workspace_tags_ready
from .notes_organization import organization_link_id
from .notes_organization_coordinator import NotesOrganizationCoordinator, NotesOrganizationPreflightError
from .server_origin_batch import (
    ServerOriginMutationStep,
    capture_server_origin_mutation_batch,
    load_server_origin_mutation_batch_manifest,
    resume_server_origin_mutation_group,
    server_origin_mutation_batch_group_id,
)
from .service import SyncV2Service

_SOURCE = "workspace-auto-tag"


def _dataset_id(user_id: str, workspace_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"tldw:workspace-tags:v1:{len(user_id)}:{user_id}:{workspace_id}"))


def enroll_workspace_tags(service: SyncV2Service, *, user_id: str, workspace_id: str) -> SyncDataset:
    """Provision a separate capture history from trusted server code, never from a client profile."""
    service._require_server_trusted_encryption_ready()
    service._require_workspace_sync_access(user_id=user_id, workspace_id=workspace_id)
    key = _dataset_id(user_id, workspace_id)
    existing = service.store.get_dataset(key)
    if existing is not None:
        if (
            existing.owner_user_id != user_id
            or existing.workspace_id != workspace_id
            or not workspace_tags_ready(existing)
        ):
            raise SyncStoreError("workspace_tag_capture_not_ready")
        return existing
    return service.store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id=key,
            owner_user_id=user_id,
            scope_type="workspace",
            workspace_id=workspace_id,
            domains=list(WORKSPACE_TAG_DOMAINS),
            metadata={"workspace_tag_capture_v1": {"state": "ready"}},
        )
    )


def capture_workspace_tags(
    db: CharactersRAGDB,
    user_id: str,
    chat: dict[str, Any],
    keywords: list[str],
) -> set[str] | None:
    """Return the projected identities, or None only for an inactive profile."""
    workspace_id = chat["workspace_id"]
    if chat["scope_type"] != "workspace" or user_id != db.owner_user_id:
        raise SyncStoreError("workspace_tag_capture_scope_mismatch")
    key = _dataset_id(user_id, workspace_id)
    service = server_origin.get_active_server_origin_sync_service_for_user(user_id, workspace_tag_dataset_id=key)
    if service is None:
        return None
    service._require_outside_product_publication(WORKSPACE_TAG_DOMAINS)
    service._require_server_trusted_encryption_ready()
    if service.store.get_dataset(key) is None:
        raise NotesOrganizationPreflightError() from SyncStoreError("workspace_tag_capture_not_ready")
    dataset = service._require_dataset_access(user_id=user_id, dataset_id=key)
    if dataset.workspace_id != workspace_id or not workspace_tags_ready(dataset):
        raise SyncStoreError("workspace_tag_capture_not_ready")

    # Resume the accepted plan, not a new diff against a partially projected product.
    token, _ = server_origin.canonical_payload_hash(
        {
            "id": chat["id"],
            "incarnation": chat["source_incarnation_id"],
            "version": chat["version"],
            "history": chat["history_version"],
            "keywords": keywords,
        }
    )
    manifest = load_server_origin_mutation_batch_manifest(
        service=service,
        dataset_id=key,
        source=_SOURCE,
        idempotency_key=token,
    )
    if manifest is not None:
        keyword_ids = manifest[0].payload["keyword_sync_ids"]
        if not isinstance(keyword_ids, list) or not all(isinstance(sid, str) for sid in keyword_ids):
            raise SyncStoreError("workspace_tag_capture_not_ready")
        resume_server_origin_mutation_group(
            service=service,
            dataset_id=key,
            mutation_group_id=server_origin_mutation_batch_group_id(
                dataset_id=key,
                source=_SOURCE,
                idempotency_key=token,
            ),
        )
        return set(keyword_ids)

    steps, desired = _plan(db, service, dataset, chat, keywords)
    if steps:
        capture_server_origin_mutation_batch(
            service=service,
            user_id=user_id,
            workspace_tag_dataset_id=key,
            steps=steps,
            source=_SOURCE,
            idempotency_key=token,
        )
    return desired


def _plan(
    db: CharactersRAGDB,
    service: SyncV2Service,
    dataset: SyncDataset,
    chat: dict[str, Any],
    keywords: list[str],
) -> tuple[list[ServerOriginMutationStep], set[str]]:
    """Plan against the previous witness as well as native links, without scanning other chats."""
    key, cid = dataset.dataset_id, chat["id"]
    store = service.store
    parent = store.get_current_head(key, "chat.conversation", cid)
    if parent and (parent.deleted or parent.payload.get("source_incarnation_id") != chat["source_incarnation_id"]):
        raise SyncStoreError("workspace_tag_capture_parent_changed")
    previous = set(parent.payload["keyword_sync_ids"]) if parent else set()
    native = {row["sync_id"]: row for row in db.keyword_store.get_keywords_for_conversation(cid)}
    current = {sid: row["keyword"] for sid, row in native.items()}
    desired: dict[str, str] = {}
    for name in keywords:
        existing = db.keyword_store.get_keyword_by_text(name)
        if existing:
            native[existing["sync_id"]] = existing
            desired[existing["sync_id"]] = existing["keyword"]
        else:
            sid = NotesOrganizationCoordinator._create_sync_id("notes.keyword", f"{key}:keyword:{name}")
            desired[sid] = name

    witness = {
        name: chat[name]
        for name in (
            "scope_type",
            "workspace_id",
            "source_incarnation_id",
            "history_version",
            "version",
        )
    }
    steps = [
        ServerOriginMutationStep(
            "chat.conversation",
            "upsert",
            cid,
            {**witness, "keyword_sync_ids": sorted(desired)},
        )
    ]
    # A tombstone for a native link predating enrollment also needs its keyword dependency.
    for sid, name in sorted((current | desired).items()):
        head = store.get_current_head(key, "notes.keyword", sid)
        if head is None:
            steps.append(
                ServerOriginMutationStep(
                    "notes.keyword",
                    "upsert",
                    sid,
                    {"keyword": name},
                    routing_metadata={"native_keyword_version": native[sid]["version"] if sid in native else None},
                )
            )
        elif head.deleted or head.payload.get("keyword") != name:
            raise SyncStoreError("workspace_tag_capture_keyword_changed")

    for sid in sorted(previous | current.keys() | desired.keys()):
        oid = organization_link_id("notes.keyword_link", ["conversation", cid, sid])
        head = store.get_current_head(key, "notes.keyword_link", oid)
        present = sid in desired
        if (sid in current) == present and head is not None and head.deleted != present:
            continue
        routing = dict(witness)
        if present and head and head.deleted:
            routing["restore_intent"] = True
        steps.append(
            ServerOriginMutationStep(
                "notes.keyword_link",
                "upsert" if present else "tombstone",
                oid,
                {"subject_type": "conversation", "subject_id": cid, "keyword_sync_id": sid},
                routing_metadata=routing,
            )
        )
    unchanged = parent is not None and previous == desired.keys() and len(steps) == 1
    return ([] if unchanged else steps), set(desired)
