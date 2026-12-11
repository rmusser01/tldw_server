"""Seal the original staging and namespace directories for a quota-confirmed candidate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Infrastructure.distributed_lock import LockAcquisitionError, _acquire_platform_file_lock
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeStorageAuthority,
    native_authority_snapshot_digest,
)

from .native_asset_terminals import read_erased_asset_anchor
from .native_storage_provisioning import (
    _IDENTITY_MISMATCH,
    _UNAVAILABLE,
    _identity,
    _open_verified_native_storage_root,
    _physical_errors,
    _PinnedTree,
    _require_contents,
)

_RECEIPT_NAME = ".native-registration.json"
_MAX_RECEIPT_BYTES = 4096


def candidate_guard_name(client_id: str, candidate_id: str) -> str:
    """Derive the stable guard name shared with the byte writer and cleaner."""
    key = json.dumps([client_id, candidate_id], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(key).hexdigest() + ".lock"


def _lock_registration_directory(directory: int) -> None:
    """Serialize registration until the pinned tree closes its independent directory fd."""
    deadline = time.monotonic() + 10
    while True:
        try:
            _acquire_platform_file_lock(directory)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise NativeStorageUnavailable(_UNAVAILABLE) from None
            time.sleep(min(remaining, 0.1))
        except OSError:
            raise NativeStorageUnavailable(_UNAVAILABLE) from None


def _flush(fd: int) -> None:
    """Leave a complete receipt eligible for retry after an unacknowledged flush."""
    try:
        os.fsync(fd)
    except OSError:
        raise NativeStorageUnavailable(_UNAVAILABLE) from None


def _candidate_guard(
    tree: _PinnedTree, directories: dict[str, int], name: str, *, upload_id: str, namespace_id: str,
    device: int, allow_new: bool,
) -> tuple[int, bool]:
    """Only the exclusive guard creator may initialize an entirely fresh layout."""
    locks = directories["_locks/native-candidates"]
    fresh = False
    try:
        original = tree.open_file(locks, name).fileno()
    except FileNotFoundError:
        if not allow_new:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None
        for parent, child in (("_uploads", upload_id), ("blobs/v2", namespace_id)):
            try:
                os.stat(child, dir_fd=directories[parent], follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None
        try:
            original = tree.create_file(locks, name)
            fresh = True
        except FileExistsError:
            original = tree.open_file(locks, name).fileno()
    identity = _identity(original, device, directory=False)
    try:
        guard = tree.lock_existing(locks, name)
    except LockAcquisitionError:
        raise NativeStorageUnavailable(_UNAVAILABLE) from None
    if _identity(guard, device, directory=False) != identity or os.fstat(guard).st_size:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    tree.recheck()
    return guard, fresh


@contextmanager
def _check_candidate_storage(on_mismatch: Callable[[], None]) -> Iterator[None]:
    """Record a physical mismatch before releasing the per-root registration lock."""
    try:
        with _physical_errors():
            yield
    except NativeStorageUnavailable as exc:
        if str(exc) == _IDENTITY_MISMATCH:
            on_mismatch()
        raise


@contextmanager
def open_native_candidate_registration(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str,
    namespace_id: str, upload_id: str, transfer_digest: str, read_recorded: Callable[[], str | None],
    admit: Callable[[], None], on_mismatch: Callable[[], None],
) -> Iterator[str]:
    """Pin exact candidate evidence under the original guard across the caller's DB seal.

    Read the latest committed DB receipt under the per-root registration lock.
    Recheck admission under the candidate guard. A pending DB receipt can recover
    a fully matching on-disk receipt or initialize an entirely fresh layout.
    """
    if (
        not isinstance(authority, NativeStorageAuthority) or client_id != str(authority.user_id)
        or not isinstance(candidate_id, str) or not 1 <= len(candidate_id) <= 256
        or not isinstance(namespace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", namespace_id)
        or not isinstance(upload_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,254}", upload_id)
        or not isinstance(transfer_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", transfer_digest)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

    device = authority.root_device
    name = candidate_guard_name(client_id, candidate_id)
    with _open_verified_native_storage_root(authority) as (tree, directories, check_root):
        locks = directories["_locks/native-candidates"]
        uploads = directories["_uploads"]
        blobs = directories["blobs/v2"]

        def require_unerased_namespace() -> None:
            if read_erased_asset_anchor(directories[""], namespace_id) is not None:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

        _lock_registration_directory(locks)
        with _check_candidate_storage(on_mismatch):
            check_root()
        recorded = read_recorded()
        if recorded is not None and (
            type(recorded) is not str or not 1 <= len(recorded) <= _MAX_RECEIPT_BYTES or not recorded.isascii()
        ):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        with _check_candidate_storage(on_mismatch):
            check_root()
            require_unerased_namespace()
            guard, fresh = _candidate_guard(
                tree, directories, name, upload_id=upload_id, namespace_id=namespace_id,
                device=device, allow_new=recorded is None,
            )
        admit()
        with _check_candidate_storage(on_mismatch):
            check_root()
            require_unerased_namespace()
            guard_identity = _identity(guard, device, directory=False)
            if os.fstat(guard).st_size:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            if fresh:
                os.mkdir(upload_id, 0o700, dir_fd=uploads)
            upload = tree.directory(uploads, upload_id)
            upload_identity = _identity(upload, device, directory=True)
            if fresh:
                os.mkdir(namespace_id, 0o700, dir_fd=blobs)
            namespace = tree.directory(blobs, namespace_id)
            namespace_identity = _identity(namespace, device, directory=True)
            if fresh:
                _require_contents(upload)
                _require_contents(namespace)
                receipt = tree.create_file(upload, _RECEIPT_NAME)
            else:
                receipt = tree.open_file(upload, _RECEIPT_NAME).fileno()
            entries = {
                f"_locks/native-candidates/{name}": guard_identity,
                f"_uploads/{upload_id}": upload_identity,
                f"blobs/v2/{namespace_id}": namespace_identity,
                f"_uploads/{upload_id}/{_RECEIPT_NAME}": _identity(receipt, device, directory=False),
            }
            proof = execution_json({
                "version": 1, "authority_snapshot_digest": native_authority_snapshot_digest(authority),
                "transfer_digest": transfer_digest, "entries": entries,
            })
            expected = proof.encode("utf-8")
            if len(expected) > _MAX_RECEIPT_BYTES or (recorded is not None and proof != recorded):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

            def check_layout() -> None:
                """Check ownership, modes, bytes and original path bindings under the guard."""
                for fd, is_directory in ((guard, False), (upload, True), (namespace, True), (receipt, False)):
                    _identity(fd, device, directory=is_directory)
                if os.fstat(guard).st_size or os.pread(receipt, len(expected) + 1, 0) != expected:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                _require_contents(upload, _RECEIPT_NAME)
                _require_contents(namespace)
                require_unerased_namespace()
                check_root()

            if not fresh:
                check_layout()
            # Flush the physical identities before writing their proof. Repeat on
            # replay in case the previous process lost its final acknowledgment.
            for fd in (guard, locks, namespace, blobs, upload, uploads):
                _flush(fd)
            if fresh:
                remaining = memoryview(expected)
                while remaining:
                    written = os.write(receipt, remaining)
                    if not written:
                        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                    remaining = remaining[written:]
            _flush(receipt)
            _flush(upload)
            check_layout()
        yield proof
        with _check_candidate_storage(on_mismatch):
            check_layout()
