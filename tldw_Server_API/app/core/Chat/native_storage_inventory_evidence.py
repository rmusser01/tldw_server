"""Prove configured other-root inventory using existing read-only storage authority."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.chacha.native_catalog_inventory import PreparedCatalogChain
from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import (
    NativeChatAssetStore,
    NativeRetentionStorage,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaConflictError,
    NativeQuotaOwner,
    NativeQuotaReservationStore,
)
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeCatalogDescriptor,
    NativeStorageAuthority,
    managed_native_root,
)

from .native_fork_projection import AuthorizedNativeOwner
from .native_storage_candidate import _open_sealed_native_candidate, candidate_guard_name
from .native_storage_provisioning import _open_verified_native_storage_root, _require_contents
from .native_storage_publication import _read_publication, _require_publication_contents, _verify_exact_payload

_UNPROVEN = "native_authority_inventory_unproven"


@dataclass(frozen=True, slots=True)
class _OriginalRoot:
    subject: FrozenChatSubject
    authority: NativeStorageAuthority
    catalogs: tuple[NativeCatalogDescriptor, ...]


async def _original_roots(
    paths: set[Path], locations: tuple[dict[str, Any], ...], native: AuthnzNativeStorageRepo, host_id: str,
) -> dict[str, _OriginalRoot]:
    routed = {Path(location["canonical_root"]): location for location in locations if location["host_id"] == host_id}
    if paths != routed.keys():
        raise NativeStorageUnavailable(_UNPROVEN)
    roots = {}
    for path, location in sorted(routed.items()):
        if location["state"] != "ready" or path != managed_native_root(location["user_id"]):
            raise NativeStorageUnavailable(_UNPROVEN)
        subject = FrozenChatSubject(
            location["user_id"], location["user_pool_id"], str(location["user_id"]), location["owner_namespace_id"],
        )
        authority = await native.read_ready_authority(host_id=host_id, canonical_root=str(path), subject=subject)
        if (authority.authority_id, authority.root_generation, authority.inventory_digest) != (
            location["authority_id"], location["root_generation"], location["inventory_digest"],
        ):
            raise NativeStorageUnavailable(_UNPROVEN)
        roots[authority.authority_id] = _OriginalRoot(subject, authority, location["catalog_descriptors"])
    return roots


async def _prove_chain(
    root: _OriginalRoot, chain: PreparedCatalogChain, descriptor: NativeCatalogDescriptor, ledger: NativeQuotaReservationStore,
) -> dict[str, Any]:
    subject, authority = root.subject, root.authority
    candidate, transfer, intent = chain.candidate, chain.transfer, chain.intent
    if descriptor not in root.catalogs or (
        descriptor.backend == "sqlite" and (
            descriptor.catalog_identity, descriptor.owner_user_id, descriptor.owner_user_pool_id,
        ) != (str(authority.root.parent / DatabasePaths.CHACHA_DB_NAME), subject.user_id, subject.user_pool_id)
    ):
        raise NativeStorageUnavailable(_UNPROVEN)
    owner = AuthorizedNativeOwner(candidate["client_id"], candidate["owner_key"], chain.scope)
    quota_owner = NativeQuotaOwner(**json.loads(intent["quota_owner_json"]))
    storage = NativeRetentionStorage(subject, authority, quota_owner)
    binding = NativeChatAssetStore._retention_transfer_binding(
        owner, chain.owner_namespace_id, candidate, chain.request_digest, storage,
    )
    if (
        any(transfer[key] != value for key, value in binding.items())
        or candidate["storage_key"] != binding["storage_key"]
        or intent["quota_owner_json"] != NativeChatAssetStore._quota_identity(owner, quota_owner)
        or transfer["physical_registration_digest"]
        != NativeChatAssetStore._physical_registration_digest(transfer["physical_registration_json"])
    ):
        raise NativeStorageUnavailable(_UNPROVEN)
    NativeChatAssetStore._require_registered_prepared_proof(transfer["prepared_proof_json"], transfer, authority.root_device)
    original = await ledger.resolve_registered(quota_owner, transfer["quota_reservation_key"], subject)
    if original is None:
        raise NativeStorageUnavailable(_UNPROVEN)
    reservation, stamp = original
    if (
        reservation.state != "active" or reservation.size_bytes != candidate["expected_size_bytes"]
        or transfer["reserve_ack_json"] != NativeChatAssetStore._registered_reserve_ack(
            transfer["transfer_digest"], reservation, stamp,
        )
    ):
        raise NativeStorageUnavailable(_UNPROVEN)
    return {
        "authority_id": authority.authority_id,
        "root_generation": authority.root_generation,
        "user_id": subject.user_id,
        "user_pool_id": subject.user_pool_id,
        "host_id": authority.host_id,
        "canonical_root": str(authority.root),
        "authority_snapshot_digest": transfer["authority_snapshot_digest"],
        "transfer_digest": transfer["transfer_digest"],
        "count": 1,
    }


def _verify_prepared_file(
    authority: NativeStorageAuthority, chain: PreparedCatalogChain, *, check: Callable[[], None],
) -> str:
    candidate, transfer = chain.candidate, chain.transfer
    check()
    with _open_sealed_native_candidate(
        authority, client_id=candidate["client_id"], candidate_id=candidate["candidate_id"],
        namespace_id=candidate["storage_namespace_id"], upload_id=candidate["upload_id"],
        transfer_digest=transfer["transfer_digest"], on_mismatch=lambda: None,
        read_recorded=lambda: (transfer["physical_registration_json"], transfer["prepared_proof_json"]),
    ) as (layout, (_, prepared)):
        record = _read_publication(
            layout.tree, layout.upload, namespace_id=candidate["storage_namespace_id"], device=authority.root_device,
            transfer_digest=transfer["transfer_digest"], registration_digest=layout.registration_digest,
        )
        if (
            record is None or record.proof != prepared or record.size != candidate["expected_size_bytes"]
            or record.storage_key != candidate["storage_key"]
        ):
            raise NativeStorageUnavailable(_UNPROVEN)
        _require_publication_contents(layout.upload, layout.namespace, record, published=True)
        final = layout.tree.open_file(layout.namespace, record.final_name).fileno()
        _verify_exact_payload(final, layout.namespace, record.final_name, record, candidate["expected_hash"], check=check)
        _require_publication_contents(layout.upload, layout.namespace, record, published=True)
        layout.check_seal()
        return hashlib.sha256(record.body).hexdigest()


def _verify_root_contents(
    authority: NativeStorageAuthority, chains: list[PreparedCatalogChain], *, deadline: float,
) -> tuple[str, ...]:
    def check_time() -> None:
        if time.monotonic() >= deadline:
            raise NativeStorageUnavailable(_UNPROVEN)

    guards = [candidate_guard_name(chain.candidate["client_id"], chain.candidate["candidate_id"]) for chain in chains]
    uploads = [chain.candidate["upload_id"] for chain in chains]
    namespaces = [chain.candidate["storage_namespace_id"] for chain in chains]
    if any(len(set(names)) != len(chains) for names in (guards, uploads, namespaces)):
        raise NativeStorageUnavailable(_UNPROVEN)
    contents = {
        "": (".native", "_locks", "_uploads", "blobs"),
        ".native": ("authority.json",),
        "_locks": ("native-candidates",),
        "_locks/native-candidates": guards,
        "_uploads": uploads,
        "blobs": ("v2",),
        "blobs/v2": namespaces,
    }
    with _open_verified_native_storage_root(authority) as (_, directories, check_root):
        def check_layout() -> None:
            check_time()
            check_root()
            for path, names in contents.items():
                _require_contents(directories[path], *names)

        check_layout()
        sealed = tuple(_verify_prepared_file(authority, chain, check=check_time) for chain in chains)
        check_layout()
        return sealed


async def prove_other_root_inventory(
    inspections: list[dict[str, Any]], paths: set[Path], locations: tuple[dict[str, Any], ...],
    *, native: AuthnzNativeStorageRepo, host_id: str, deadline: float,
) -> tuple[list[list[dict[str, Any]]], dict[str, tuple[str, ...]]]:
    """Account for every observed old layout through its original registered rows and ledger."""
    try:
        if any(inspection["unqualified_file_count"] for inspection in inspections):
            raise NativeStorageUnavailable(_UNPROVEN)
        roots = await _original_roots(paths, locations, native, host_id)
        ledger = NativeQuotaReservationStore(native.db_pool)
        proofs = []
        by_root = defaultdict(list)
        for inspection in inspections:
            descriptor = NativeCatalogDescriptor(**inspection["descriptor"])
            matched = []
            for chain in inspection["chains"]:
                authority_id = chain.transfer["physical_authority_id"]
                size = chain.candidate["expected_size_bytes"]
                if type(size) is not int or not 0 <= size < 2**63:
                    raise NativeStorageUnavailable(_UNPROVEN)
                matched.append(await _prove_chain(roots[authority_id], chain, descriptor, ledger))
                by_root[authority_id].append(chain)
            proofs.append(sorted(matched, key=lambda proof: (
                proof["authority_id"], proof["root_generation"], proof["transfer_digest"],
            )))
        evidence = {}
        for authority_id, root in roots.items():
            evidence[authority_id] = await asyncio.to_thread(
                _verify_root_contents, root.authority, by_root[authority_id], deadline=deadline,
            )
        return proofs, evidence
    except (OSError, ValueError, KeyError, TypeError, NativeQuotaConflictError, NativeStorageUnavailable):
        raise NativeStorageUnavailable(_UNPROVEN) from None
