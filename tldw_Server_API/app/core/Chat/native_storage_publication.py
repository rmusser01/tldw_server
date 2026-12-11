"""Recover and publish one registered native payload on its original APFS root."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Infrastructure.distributed_lock import _release_platform_file_lock
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeStorageAuthority
from tldw_Server_API.app.core.Sync.v2.blob_store import STREAM_CHUNK_SIZE, _same_inode
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import namespace_storage_key

from .native_storage_candidate import (
    _MAX_RECEIPT_BYTES,
    _RECEIPT_NAME,
    _candidate_guard,
    _candidate_registration_proof,
    _check_candidate_storage,
    _flush,
    _lock_registration_directory,
    _require_candidate_ids,
    _require_registration_receipt,
    _require_unerased_namespace,
    candidate_guard_name,
)
from .native_storage_provisioning import (
    _IDENTITY_MISMATCH,
    _UNAVAILABLE,
    _identity,
    _open_verified_native_storage_root,
    _PinnedTree,
    _require_contents,
    _require_owned,
)

_PUBLICATION_RECEIPT = ".native-publication.json"
_SCRATCH = ".native-payload.tmp"


@dataclass(frozen=True, slots=True)
class _Publication:
    """Original inode evidence shared by scratch recovery and final verification."""

    receipt: int
    body: bytes
    proof: str
    storage_key: str
    identity: tuple[int, int]
    size: int

    @property
    def final_name(self) -> str:
        """Return the final leaf of the canonical storage key."""
        return self.storage_key.rsplit("/", 1)[1]

    def check_receipt(self) -> None:
        """Recheck the pinned receipt's ownership and exact bytes."""
        _identity(self.receipt, self.identity[0], directory=False)
        if os.pread(self.receipt, len(self.body) + 1, 0) != self.body:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _publication(
    receipt: int, identity: tuple[int, int], size: int, storage_key: str,
    transfer_digest: str, registration_digest: str,
) -> _Publication:
    """Bind the original payload and receipt inodes to the sealed transfer."""
    proof = {
        "version": 1,
        "transfer_digest": transfer_digest,
        "physical_registration_digest": registration_digest,
        "storage_key": storage_key,
        "device": identity[0],
        "inode": identity[1],
    }
    body = execution_json({
        "proof": proof, "size_bytes": size, "receipt_identity": _identity(receipt, identity[0], directory=False),
    }).encode("utf-8")
    return _Publication(receipt, body, execution_json(proof), storage_key, identity, size)


def _read_publication(
    tree: _PinnedTree, upload: int, *, namespace_id: str, device: int,
    transfer_digest: str, registration_digest: str,
) -> _Publication | None:
    """Accept only a bounded canonical receipt matching its original identity."""
    try:
        receipt = tree.open_file(upload, _PUBLICATION_RECEIPT).fileno()
    except FileNotFoundError:
        return None
    body = os.pread(receipt, _MAX_RECEIPT_BYTES + 1, 0)
    if not 1 <= len(body) <= _MAX_RECEIPT_BYTES:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    try:
        stored = json.loads(body)
        proof = stored["proof"]
        inode, size, key = proof["inode"], stored["size_bytes"], proof["storage_key"]
    except (KeyError, TypeError, RecursionError):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None
    if (
        type(inode) is not int or not 0 < inode < 2**64
        or type(size) is not int or not 0 <= size < 2**63
        or not isinstance(key, str) or not re.fullmatch(rf"blobs/v2/{namespace_id}/[0-9a-f]{{64}}\.blob", key)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    record = _publication(receipt, (device, inode), size, key, transfer_digest, registration_digest)
    if body != record.body:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    return record


def _require_publication_contents(upload: int, namespace: int, record: _Publication, *, published: bool) -> None:
    """Validate both inventories without removing unexpected entries."""
    record.check_receipt()
    if published:
        _require_contents(upload, _RECEIPT_NAME, _PUBLICATION_RECEIPT)
        _require_contents(namespace, record.final_name)
    else:
        _require_contents(upload, _RECEIPT_NAME, _PUBLICATION_RECEIPT, _SCRATCH)
        _require_contents(namespace)


def _has_final(namespace: int, record: _Publication) -> bool:
    """Distinguish a missing final name from an entry requiring verification."""
    try:
        os.stat(record.final_name, dir_fd=namespace, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _payload_size(fd: int, parent: int, name: str, record: _Publication) -> int:
    """Inspect only the regular file still bound to its recorded inode and path."""
    opened = os.fstat(fd)
    _require_owned(opened, directory=False)
    if (opened.st_dev, opened.st_ino) != record.identity or not _same_inode(
        opened, os.stat(name, dir_fd=parent, follow_symlinks=False),
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    return opened.st_size


def _require_registered_publication_layout(
    tree: _PinnedTree, upload: int, namespace: int, *, namespace_id: str, device: int,
    transfer_digest: str, registration_digest: str, expected_size: int | None, expected_key: str | None,
) -> None:
    """On seal replay recognize only the empty layout or its recorded publication inode."""
    record = _read_publication(
        tree, upload, namespace_id=namespace_id, device=device,
        transfer_digest=transfer_digest, registration_digest=registration_digest,
    )
    if record is None:
        _require_contents(upload, _RECEIPT_NAME)
        _require_contents(namespace)
        return
    if record.size != expected_size or record.storage_key != expected_key:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    published = _has_final(namespace, record)
    _require_publication_contents(upload, namespace, record, published=published)
    if published:
        fd = tree.open_file(namespace, record.final_name).fileno()
        _verify_exact_payload(fd, namespace, record.final_name, record, record.final_name.removesuffix(".blob"))
    else:
        fd = tree.open_file(upload, _SCRATCH).fileno()
        if _payload_size(fd, upload, _SCRATCH, record) > record.size:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _write_at(fd: int, payload: bytes, offset: int) -> None:
    """Finish a bounded slice even if a positional write is short."""
    remaining = memoryview(payload)
    while remaining:
        try:
            written = os.pwrite(fd, remaining, offset)
        except OSError:
            raise NativeStorageUnavailable(_UNAVAILABLE) from None
        if written <= 0:
            raise NativeStorageUnavailable(_UNAVAILABLE)
        remaining = remaining[written:]
        offset += written


def _resume_scratch(
    fd: int, upload: int, record: _Publication, payload: bytes, check_paths: Callable[[], None],
) -> None:
    """Compare the existing prefix before writing any missing slices."""
    size = _payload_size(fd, upload, _SCRATCH, record)
    if size > record.size:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    for offset in range(0, size, STREAM_CHUNK_SIZE):
        end = min(offset + STREAM_CHUNK_SIZE, size)
        if os.pread(fd, end - offset, offset) != payload[offset:end]:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    # Recover a completed receipt whose fsync acknowledgement was lost.
    for pinned in (fd, record.receipt, upload):
        _flush(pinned)
    offset = size
    while offset < record.size:
        check_paths()
        record.check_receipt()
        if _payload_size(fd, upload, _SCRATCH, record) != offset:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        end = min((offset // STREAM_CHUNK_SIZE + 1) * STREAM_CHUNK_SIZE, record.size)
        _write_at(fd, payload[offset:end], offset)
        offset = end
    _flush(fd)


def _verify_exact_payload(fd: int, parent: int, name: str, record: _Publication, expected_hash: str) -> None:
    """Verify the complete bounded file and recheck its named inode."""
    if _payload_size(fd, parent, name, record) != record.size:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    digest = hashlib.sha256()
    for offset in range(0, record.size, STREAM_CHUNK_SIZE):
        length = min(STREAM_CHUNK_SIZE, record.size - offset)
        chunk = os.pread(fd, length, offset)
        if len(chunk) != length:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        digest.update(chunk)
    if digest.hexdigest() != expected_hash or _payload_size(fd, parent, name, record) != record.size:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _publish_scratch(upload: int, namespace: int, name: str) -> None:
    """Move the verified inode across pinned APFS directories without replacing an entry."""
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameatx_np
    except AttributeError:
        raise NativeStorageUnavailable(_UNAVAILABLE) from None
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    if rename(upload, os.fsencode(_SCRATCH), namespace, os.fsencode(name), 0x4) != 0:  # RENAME_EXCL
        if ctypes.get_errno() in (errno.EEXIST, errno.ENOENT, errno.ENOTDIR):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        raise NativeStorageUnavailable(_UNAVAILABLE)


@contextmanager
def publish_sealed_native_candidate(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str, namespace_id: str,
    upload_id: str, transfer_digest: str, storage_key: str, payload: bytes, expected_hash: str,
    on_mismatch: Callable[[], None], read_recorded: Callable[[], tuple[str, str | None]], admit: Callable[[], None],
) -> Iterator[str]:
    """Publish already validated bytes and hold the original guard across the caller's prepared CAS."""
    _require_candidate_ids(authority, client_id, candidate_id, namespace_id, upload_id, transfer_digest)
    if not isinstance(payload, bytes) or hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("native_asset_content_mismatch")
    if storage_key != namespace_storage_key(namespace_id, "sha256:" + expected_hash):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    name = candidate_guard_name(client_id, candidate_id)
    device = authority.root_device
    with _open_verified_native_storage_root(authority) as (tree, directories, check_root), ExitStack() as files:
        locks = directories["_locks/native-candidates"]
        # A missing original guard is a layout failure. Serialize that observation
        # with registration, then let independent candidates publish concurrently.
        _lock_registration_directory(locks)
        try:
            with _check_candidate_storage(on_mismatch):
                guard, _ = _candidate_guard(
                    tree, directories, name, upload_id=upload_id, namespace_id=namespace_id,
                    device=device, allow_new=False,
                )
        finally:
            _release_platform_file_lock(locks)

        sealed, prepared = read_recorded()
        with _check_candidate_storage(on_mismatch):
            upload = tree.directory(directories["_uploads"], upload_id)
            namespace = tree.directory(directories["blobs/v2"], namespace_id)
            registration = tree.open_file(upload, _RECEIPT_NAME).fileno()

            def check_seal() -> None:
                check_root()
                _require_unerased_namespace(directories[""], namespace_id)
                proof = _candidate_registration_proof(
                    authority, transfer_digest, guard=(f"_locks/native-candidates/{name}", guard),
                    upload=(f"_uploads/{upload_id}", upload), namespace=(f"blobs/v2/{namespace_id}", namespace),
                    receipt=registration,
                )
                if type(sealed) is not str or proof != sealed:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                _require_registration_receipt(guard, registration, proof.encode("utf-8"))

            check_seal()
        admit()
        with _check_candidate_storage(on_mismatch):
            check_seal()
            registration_digest = hashlib.sha256(sealed.encode("utf-8")).hexdigest()
            record = _read_publication(
                tree, upload, namespace_id=namespace_id, device=device,
                transfer_digest=transfer_digest, registration_digest=registration_digest,
            )
            flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            scratch = None
            checked_scratch_times = None
            if record is None:
                if prepared is not None:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                _require_contents(upload, _RECEIPT_NAME)
                _require_contents(namespace)
                scratch = os.open(_SCRATCH, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=upload)
                files.callback(os.close, scratch)
                receipt = tree.create_file(upload, _PUBLICATION_RECEIPT)
                record = _publication(
                    receipt, _identity(scratch, device, directory=False), len(payload), storage_key,
                    transfer_digest, registration_digest,
                )
                _write_at(receipt, record.body, 0)
            published = scratch is None and _has_final(namespace, record)
            if (
                record.storage_key != storage_key or record.size != len(payload)
                or (prepared is not None and (prepared != record.proof or not published))
            ):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            _require_publication_contents(upload, namespace, record, published=published)
            if not published:
                if scratch is None:
                    scratch = os.open(_SCRATCH, flags, dir_fd=upload)
                    files.callback(os.close, scratch)
                _resume_scratch(scratch, upload, record, payload, tree.recheck)
                before_hash = os.fstat(scratch)
                _verify_exact_payload(scratch, upload, _SCRATCH, record, expected_hash)
                checked_scratch_times = before_hash.st_mtime_ns, before_hash.st_ctime_ns

        if prepared is None:
            admit()
        with _check_candidate_storage(on_mismatch):
            check_seal()
            if scratch is not None:
                _require_publication_contents(upload, namespace, record, published=False)
                tree.recheck()
                current = os.fstat(scratch)
                if (
                    (current.st_mtime_ns, current.st_ctime_ns) != checked_scratch_times
                    or _payload_size(scratch, upload, _SCRATCH, record) != record.size
                ):
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                _publish_scratch(upload, namespace, record.final_name)
            final = tree.open_file(namespace, record.final_name).fileno()

            def check_final() -> None:
                _require_publication_contents(upload, namespace, record, published=True)
                _verify_exact_payload(final, namespace, record.final_name, record, expected_hash)
                check_seal()

            check_final()
            if prepared is None:
                for pinned in (final, namespace, upload, directories["blobs/v2"], directories["blobs"],
                               directories["_uploads"], directories[""]):
                    _flush(pinned)
                check_final()
        yield record.proof
        with _check_candidate_storage(on_mismatch):
            check_final()
