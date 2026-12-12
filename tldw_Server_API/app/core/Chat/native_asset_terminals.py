"""Content-free native asset terminals on an already anchored storage root."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    SyncBlobStoreError,
    _MissingBlobDirectoryError,
    _open_directory_chain,
    _open_target_at,
    _publish_native_file_at,
    _same_inode,
    _temporary_file_at,
)
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import _storage_namespace_id

_ANCHOR_PATH = (".native", "erased")
_ANCHOR_LIMIT = 8192
_REGISTERED_ANCHOR_VERSION = "native-erased-v2"
_Inode = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _RetiredIdentities:
    """Only the fixed retirement paths' original device and inode pairs."""

    upload: _Inode
    namespace: _Inode
    registration: _Inode
    publication: _Inode | None
    removal: _Inode


@dataclass(frozen=True, slots=True)
class _RegisteredAnchor:
    """Content-free authority to finish retiring the named metadata."""

    identity: ErasedAssetIdentity
    guard_identity: _Inode
    anchor_identity: _Inode
    directory_identity: _Inode
    retired: _RetiredIdentities


def _inode_pair(pair: Any) -> _Inode:
    """Read one strictly qualified device and inode pair."""
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("native_storage_identity_mismatch")
    device, inode = pair
    if type(device) is not int or not 0 <= device < 2**64 or type(inode) is not int or not 0 < inode < 2**64:
        raise ValueError("native_storage_identity_mismatch")
    return (device, inode)


def _registered_anchor_bytes(anchor: _RegisteredAnchor) -> bytes:
    return json.dumps(
        {"version": _REGISTERED_ANCHOR_VERSION, "state": "removed", **asdict(anchor)},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _parse_registered_anchor(
    body: bytes, namespace_id: str, *, inode: _Inode, directory: _Inode,
) -> _RegisteredAnchor:
    """Qualify the canonical v2 envelope and its original anchor file and directory."""
    if not 1 <= len(body) <= _ANCHOR_LIMIT:
        raise ValueError("native_storage_identity_mismatch")
    try:
        value = json.loads(body)
        recorded = value["identity"]
        if type(recorded["pool_ids"]) is not list:
            raise ValueError("native_storage_identity_mismatch")
        recorded["pool_ids"] = tuple(recorded["pool_ids"])
        identity = ErasedAssetIdentity(**recorded)
        retired = value["retired"]
        publication = retired["publication"]
        evidence = _RegisteredAnchor(
            identity, _inode_pair(value["guard_identity"]), inode, directory,
            _RetiredIdentities(
                _inode_pair(retired["upload"]), _inode_pair(retired["namespace"]),
                _inode_pair(retired["registration"]), None if publication is None else _inode_pair(publication),
                _inode_pair(retired["removal"]),
            ),
        )
    except (TypeError, KeyError, RecursionError):
        raise ValueError("native_storage_identity_mismatch") from None
    entries = (inode, directory, evidence.guard_identity, *(
        pair for pair in asdict(evidence.retired).values() if pair is not None
    ))
    if (
        identity.namespace_id != namespace_id or len(set(entries)) != len(entries)
        or any(device != inode[0] for device, _ in entries) or body != _registered_anchor_bytes(evidence)
    ):
        raise ValueError("native_storage_identity_mismatch")
    return evidence


def _anchor_bytes(identity: ErasedAssetIdentity, guard_identity: tuple[int, int]) -> bytes:
    return json.dumps(
        {
            "version": "native-erased-v1",
            "state": "removed",
            "identity": asdict(identity),
            "guard_identity": guard_identity,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def read_erased_asset_anchor(
    root: int, namespace_id: str, *, legacy_only: bool = False,
) -> tuple[ErasedAssetIdentity, tuple[int, int]] | None:
    """Read an exact terminal or prove absence without creating any path."""
    name = _storage_namespace_id(namespace_id) + ".json"
    try:
        with _open_directory_chain(root, _ANCHOR_PATH, create=False) as directory:
            try:
                named = os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return None
            with _open_target_at(directory, name) as handle:
                body = handle.read(_ANCHOR_LIMIT + 1)
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if not _same_inode(named, os.fstat(handle.fileno())) or not _same_inode(named, current):
                    raise ValueError
            directory_stat = os.fstat(directory)
        if len(body) > _ANCHOR_LIMIT:
            raise ValueError
        value = json.loads(body)
        if value["version"] == _REGISTERED_ANCHOR_VERSION:
            if legacy_only:
                raise ValueError
            anchor = _parse_registered_anchor(
                body, namespace_id, inode=(named.st_dev, named.st_ino),
                directory=(directory_stat.st_dev, directory_stat.st_ino),
            )
            return anchor.identity, anchor.guard_identity
        recorded = value["identity"]
        if type(recorded["pool_ids"]) is not list:
            raise ValueError
        recorded["pool_ids"] = tuple(recorded["pool_ids"])
        identity = ErasedAssetIdentity(**recorded)
        device, inode = value["guard_identity"]
        if (
            identity.namespace_id != namespace_id
            or type(device) is not int
            or type(inode) is not int
            or device < 0
            or inode <= 0
            or body != _anchor_bytes(identity, (device, inode))
        ):
            raise ValueError
        return identity, (device, inode)
    except _MissingBlobDirectoryError:
        return None
    except (OSError, SyncBlobStoreError, ValueError, TypeError, KeyError, RecursionError):
        raise SyncBlobStoreError("native_storage_identity_mismatch") from None


def _require_path_absent(root: int, parents: tuple[str, ...], name: str) -> None:
    try:
        with _open_directory_chain(root, parents, create=False) as directory:
            try:
                os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return
            raise SyncBlobStoreError("native_asset_removal_unconfirmed")
    except _MissingBlobDirectoryError:
        return


def seal_erased_asset_anchor(
    root: int, identity: ErasedAssetIdentity, check_guard: Callable[[], tuple[int, int]],
) -> None:
    """Publish a terminal identity only beneath the pinned guard and absent payload paths."""
    namespace = _storage_namespace_id(identity.namespace_id)
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,255}", identity.upload_id) is None:
        raise SyncBlobStoreError("native_storage_identity_mismatch")

    def require_absence() -> None:
        _require_path_absent(root, ("blobs", "v2"), namespace)
        _require_path_absent(root, ("_uploads",), identity.upload_id)

    require_absence()
    guard = check_guard()
    expected = (identity, guard)
    found = read_erased_asset_anchor(root, namespace, legacy_only=True)
    if found is not None and found != expected:
        raise SyncBlobStoreError("native_storage_identity_mismatch")
    create = found is None
    with _open_directory_chain(root, (_ANCHOR_PATH[0],), create=create) as native:
        with _open_directory_chain(native, (_ANCHOR_PATH[1],), create=create) as directory:
            if create:
                body = _anchor_bytes(*expected)
                if len(body) > _ANCHOR_LIMIT:
                    raise SyncBlobStoreError("native_storage_identity_mismatch")
                with _temporary_file_at(directory, prefix="erased-") as (temporary, handle):
                    handle.write(body)
                    handle.flush()
                    os.fsync(handle.fileno())
                    check_guard()
                    _publish_native_file_at(
                        handle,
                        directory=directory,
                        temporary=temporary,
                        name=namespace + ".json",
                        payload_hash="sha256:" + hashlib.sha256(body).hexdigest(),
                        expected_size=len(body),
                    )
            # An interrupted publication may have linked the anchor before syncing it.
            os.fsync(directory)
        os.fsync(native)
    os.fsync(root)
    if read_erased_asset_anchor(root, namespace, legacy_only=True) != expected:
        raise SyncBlobStoreError("native_storage_identity_mismatch")
    require_absence()
    if check_guard() != guard:
        raise SyncBlobStoreError("native_storage_identity_mismatch")
