"""Seal and reopen the original storage layout of a quota-confirmed candidate."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeVar

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    LockAcquisitionError,
    _acquire_platform_file_lock,
    _release_platform_file_lock,
)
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
_RecordedProofs = TypeVar("_RecordedProofs", bound=tuple[str | None, ...])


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
    """Record a physical mismatch before releasing the storage lock."""
    try:
        with _physical_errors():
            yield
    except NativeStorageUnavailable as exc:
        if str(exc) == _IDENTITY_MISMATCH:
            on_mismatch()
        raise


def _require_candidate_path_ids(
    authority: NativeStorageAuthority, client_id: str, candidate_id: str, namespace_id: str, upload_id: str,
) -> None:
    """Require canonical path segments and the enrolled client before filesystem access."""
    if (
        not isinstance(authority, NativeStorageAuthority) or client_id != str(authority.user_id)
        or not isinstance(candidate_id, str) or not 1 <= len(candidate_id) <= 256
        or not isinstance(namespace_id, str) or not re.fullmatch(r"[0-9a-f]{32}", namespace_id)
        or not isinstance(upload_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,254}", upload_id)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _require_candidate_ids(
    authority: NativeStorageAuthority, client_id: str, candidate_id: str,
    namespace_id: str, upload_id: str, transfer_digest: str,
) -> None:
    _require_candidate_path_ids(authority, client_id, candidate_id, namespace_id, upload_id)
    if not isinstance(transfer_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", transfer_digest):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _require_unerased_namespace(root: int, namespace_id: str) -> None:
    """Refuse a namespace with a verified or malformed erasure anchor."""
    if read_erased_asset_anchor(root, namespace_id) is not None:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _candidate_registration_proof(
    authority: NativeStorageAuthority, transfer_digest: str, *,
    guard: tuple[str, int], upload: tuple[str, int], namespace: tuple[str, int], receipt: int,
) -> str:
    """Build the canonical seal from the currently pinned descriptors."""
    device = authority.root_device
    entries = {
        guard[0]: _identity(guard[1], device, directory=False),
        upload[0]: _identity(upload[1], device, directory=True),
        namespace[0]: _identity(namespace[1], device, directory=True),
        f"{upload[0]}/{_RECEIPT_NAME}": _identity(receipt, device, directory=False),
    }
    return execution_json({
        "version": 1, "authority_snapshot_digest": native_authority_snapshot_digest(authority),
        "transfer_digest": transfer_digest, "entries": entries,
    })


def _require_registration_receipt(guard: int, receipt: int, expected: bytes) -> None:
    """Verify the empty guard and exact bounded registration receipt."""
    if (
        os.fstat(guard).st_size or not 1 <= len(expected) <= _MAX_RECEIPT_BYTES
        or os.pread(receipt, len(expected) + 1, 0) != expected
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


@dataclass(frozen=True, slots=True)
class _SealedCandidate:
    """Pinned layout and verification function for a previously committed seal."""

    tree: _PinnedTree
    directories: dict[str, int]
    upload: int
    namespace: int
    registration_digest: str
    check_seal: Callable[[], None]


@dataclass(frozen=True, slots=True)
class _GuardedCandidate:
    """Keep the original candidate guard bound to the enrolled directory chain."""

    tree: _PinnedTree
    directories: dict[str, int]
    check_root: Callable[[], None]
    guard: int
    name: str
    device: int

    def check_guard(self) -> tuple[int, int]:
        self.check_root()
        if os.fstat(self.guard).st_size:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        return _identity(self.guard, self.device, directory=False)


@contextmanager
def _open_existing_native_candidate_guard(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str, namespace_id: str,
    upload_id: str, on_mismatch: Callable[[], None],
) -> Iterator[_GuardedCandidate]:
    """Acquire the candidate's existing lock without requiring either payload directory."""
    _require_candidate_path_ids(authority, client_id, candidate_id, namespace_id, upload_id)
    name = candidate_guard_name(client_id, candidate_id)
    with _open_verified_native_storage_root(authority) as (tree, directories, check_root):
        locks = directories["_locks/native-candidates"]
        # Serialize any missing-guard observation with registration.
        _lock_registration_directory(locks)
        try:
            with _check_candidate_storage(on_mismatch):
                guard, _ = _candidate_guard(
                    tree, directories, name, upload_id=upload_id, namespace_id=namespace_id,
                    device=authority.root_device, allow_new=False,
                )
        finally:
            _release_platform_file_lock(locks)
        yield _GuardedCandidate(tree, directories, check_root, guard, name, authority.root_device)


@contextmanager
def _open_sealed_native_candidate(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str, namespace_id: str,
    upload_id: str, transfer_digest: str, on_mismatch: Callable[[], None],
    read_recorded: Callable[[], _RecordedProofs],
) -> Iterator[tuple[_SealedCandidate, _RecordedProofs]]:
    """Open existing paths and check the latest committed seal under the candidate guard."""
    _require_candidate_ids(authority, client_id, candidate_id, namespace_id, upload_id, transfer_digest)
    with _open_existing_native_candidate_guard(
        authority, client_id=client_id, candidate_id=candidate_id, namespace_id=namespace_id,
        upload_id=upload_id, on_mismatch=on_mismatch,
    ) as original:
        recorded = read_recorded()
        sealed = recorded[0]
        tree, directories = original.tree, original.directories
        guard, name = original.guard, original.name
        with _check_candidate_storage(on_mismatch):
            if type(sealed) is not str:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            _require_unerased_namespace(directories[""], namespace_id)
            upload = tree.directory(directories["_uploads"], upload_id)
            namespace = tree.directory(directories["blobs/v2"], namespace_id)
            registration = tree.open_file(upload, _RECEIPT_NAME).fileno()

            def check_seal() -> None:
                original.check_root()
                _require_unerased_namespace(directories[""], namespace_id)
                proof = _candidate_registration_proof(
                    authority, transfer_digest, guard=(f"_locks/native-candidates/{name}", guard),
                    upload=(f"_uploads/{upload_id}", upload), namespace=(f"blobs/v2/{namespace_id}", namespace),
                    receipt=registration,
                )
                if proof != sealed:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                _require_registration_receipt(guard, registration, proof.encode("utf-8"))

            check_seal()
        digest = hashlib.sha256(sealed.encode("utf-8")).hexdigest()
        yield _SealedCandidate(tree, directories, upload, namespace, digest, check_seal), recorded


@contextmanager
def open_native_candidate_registration(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str,
    namespace_id: str, upload_id: str, transfer_digest: str, read_recorded: Callable[[], str | None],
    admit: Callable[[], None], on_mismatch: Callable[[], None], expected_size: int | None = None,
    expected_key: str | None = None,
) -> Iterator[str]:
    """Pin exact candidate evidence under the original guard across the caller's DB seal.

    Read the latest committed DB receipt under the per-root registration lock.
    Recheck admission under the candidate guard. A pending DB receipt can recover
    a fully matching on-disk receipt or initialize an entirely fresh layout.
    A committed seal can also verify publication artifacts for its original key and size.
    """
    from .native_storage_publication import _require_registered_publication_layout

    _require_candidate_ids(authority, client_id, candidate_id, namespace_id, upload_id, transfer_digest)

    device = authority.root_device
    name = candidate_guard_name(client_id, candidate_id)
    with _open_verified_native_storage_root(authority) as (tree, directories, check_root):
        locks = directories["_locks/native-candidates"]
        uploads = directories["_uploads"]
        blobs = directories["blobs/v2"]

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
            _require_unerased_namespace(directories[""], namespace_id)
            guard, fresh = _candidate_guard(
                tree, directories, name, upload_id=upload_id, namespace_id=namespace_id,
                device=device, allow_new=recorded is None,
            )
        admit()
        with _check_candidate_storage(on_mismatch):
            check_root()
            _require_unerased_namespace(directories[""], namespace_id)
            _identity(guard, device, directory=False)
            if os.fstat(guard).st_size:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            if fresh:
                os.mkdir(upload_id, 0o700, dir_fd=uploads)
            upload = tree.directory(uploads, upload_id)
            _identity(upload, device, directory=True)
            if fresh:
                os.mkdir(namespace_id, 0o700, dir_fd=blobs)
            namespace = tree.directory(blobs, namespace_id)
            _identity(namespace, device, directory=True)
            if fresh:
                _require_contents(upload)
                _require_contents(namespace)
                receipt = tree.create_file(upload, _RECEIPT_NAME)
            else:
                receipt = tree.open_file(upload, _RECEIPT_NAME).fileno()
            proof = _candidate_registration_proof(
                authority, transfer_digest, guard=(f"_locks/native-candidates/{name}", guard),
                upload=(f"_uploads/{upload_id}", upload), namespace=(f"blobs/v2/{namespace_id}", namespace),
                receipt=receipt,
            )
            expected = proof.encode("utf-8")
            registration_digest = hashlib.sha256(expected).hexdigest()
            if len(expected) > _MAX_RECEIPT_BYTES or (recorded is not None and proof != recorded):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

            def check_layout() -> None:
                """Check ownership, modes, bytes and original path bindings under the guard."""
                for fd, is_directory in ((guard, False), (upload, True), (namespace, True), (receipt, False)):
                    _identity(fd, device, directory=is_directory)
                _require_registration_receipt(guard, receipt, expected)
                if recorded is None:
                    _require_contents(upload, _RECEIPT_NAME)
                    _require_contents(namespace)
                else:
                    _require_registered_publication_layout(
                        tree, upload, namespace, namespace_id=namespace_id, device=device,
                        transfer_digest=transfer_digest, registration_digest=registration_digest,
                        expected_size=expected_size, expected_key=expected_key,
                    )
                _require_unerased_namespace(directories[""], namespace_id)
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
