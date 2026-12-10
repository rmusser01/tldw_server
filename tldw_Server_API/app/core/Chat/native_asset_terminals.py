"""Content-free native asset terminals on an already anchored storage root."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict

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


def read_erased_asset_anchor(root: int, namespace_id: str) -> tuple[ErasedAssetIdentity, tuple[int, int]] | None:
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
        if len(body) > _ANCHOR_LIMIT:
            raise ValueError
        value = json.loads(body)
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
    found = read_erased_asset_anchor(root, namespace)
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
    if read_erased_asset_anchor(root, namespace) != expected:
        raise SyncBlobStoreError("native_storage_identity_mismatch")
    require_absence()
    if check_guard() != guard:
        raise SyncBlobStoreError("native_storage_identity_mismatch")
