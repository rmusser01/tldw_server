"""Local filesystem blob storage for Sync v2 M2."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, NamedTuple

from loguru import logger

from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    LockAcquisitionError,
    _acquire_platform_file_lock,
    _release_platform_file_lock,
)
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import (
    SyncBlobStoreError,
    _hash_digest,
    _storage_namespace_id,
    legacy_storage_key,
    namespace_storage_key,
)
from tldw_Server_API.app.core.Sync_Contracts.models import SYNC_BLOB_MAX_CHUNKS
from tldw_Server_API.app.core.Utils.path_utils import safe_join

STREAM_CHUNK_SIZE = 64 * 1024


class SyncBlobIntegrityError(SyncBlobStoreError):
    """A committed blob no longer matches its verified content or identity."""


class _MissingBlobDirectoryError(SyncBlobStoreError):
    """Raised when a no-create directory chain is absent."""


@dataclass(frozen=True)
class StagedUploadChunk:
    """A private, hash-verified candidate for one upload slot."""

    storage_key: str
    temporary: Path
    target: Path
    expected_hash: str

    def publish(self, new_record: bool) -> None:
        """Replace uncommitted bytes only while holding a newly inserted receipt."""
        try:
            if new_record:
                # A process interruption or failed COMMIT can leave an unclaimed part.
                # The session lock and unique receipt establish exclusive ownership.
                self.temporary.replace(self.target)
            else:
                # Replays may repair a missing file but never replace an accepted one.
                os.link(self.temporary, self.target)
        except FileExistsError:
            if _sha256_file(self.target) != self.expected_hash:
                raise SyncBlobStoreError(
                    "Sync blob chunk storage key already contains different content"
                ) from None
        except OSError as exc:
            raise SyncBlobStoreError("Sync blob chunk write failed") from exc


class LocalSyncBlobStore:
    """Path-contained local blob store rooted under a user's sync blob directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def write_upload_chunk(
        self,
        *,
        upload_id: str,
        chunk_index: int,
        payload: bytes,
        expected_hash: str,
    ) -> str:
        """Write one verified upload chunk and return its relative storage key."""

        with self.stage_upload_chunk(
            upload_id=upload_id, chunk_index=chunk_index, payload=payload, expected_hash=expected_hash
        ) as staged:
            staged.publish(new_record=False)
            return staged.storage_key

    @contextmanager
    def stage_upload_chunk(
        self,
        *,
        upload_id: str,
        chunk_index: int,
        payload: bytes,
        expected_hash: str,
    ) -> Iterator[StagedUploadChunk]:
        """Write a verified candidate outside the database lock and clean it on exit."""
        if _sha256(payload) != expected_hash:
            raise SyncBlobStoreError("Sync blob chunk hash does not match payload")
        upload_segment = _safe_segment(upload_id, field_name="upload_id")
        if chunk_index < 0:
            raise SyncBlobStoreError("chunk_index must be non-negative")
        storage_key = f"_uploads/{upload_segment}/{chunk_index}.part"
        target = self.resolve_storage_key(storage_key)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = _chunk_temp_path(target, chunk_index=chunk_index)
        except OSError as exc:
            raise SyncBlobStoreError("Sync blob chunk staging failed") from exc
        try:
            try:
                temporary.write_bytes(payload)
            except OSError as exc:
                raise SyncBlobStoreError("Sync blob chunk write failed") from exc
            yield StagedUploadChunk(storage_key, temporary, target, expected_hash)
        finally:
            _discard_temp_path(temporary)

    def commit_upload(
        self,
        *,
        upload_id: str,
        payload_hash: str,
        chunk_indexes: list[int],
        storage_namespace_id: str | None = None,
    ) -> str:
        """Assemble verified chunks into a committed blob path atomically."""

        digest = _hash_digest(payload_hash)
        upload_segment = _safe_segment(upload_id, field_name="upload_id")
        final_key = (
            self.legacy_storage_key(payload_hash)
            if storage_namespace_id is None
            else self.namespace_storage_key(storage_namespace_id, payload_hash)
        )
        final_path = self.resolve_storage_key(final_key)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = _commit_temp_path(final_path, digest=digest, upload_segment=upload_segment)
        hasher = hashlib.sha256()
        try:
            with temp_path.open("wb") as output:
                for chunk_index in chunk_indexes:
                    chunk_path = self.resolve_storage_key(
                        f"_uploads/{upload_segment}/{chunk_index}.part"
                    )
                    # lgtm[py/path-injection]: chunk_path is constrained by resolve_storage_key.
                    if not chunk_path.exists():
                        raise SyncBlobStoreError(f"Missing upload chunk: {chunk_index}")
                    # lgtm[py/path-injection]: chunk_path is constrained by resolve_storage_key.
                    with chunk_path.open("rb") as chunk_file:
                        while chunk := chunk_file.read(STREAM_CHUNK_SIZE):
                            hasher.update(chunk)
                            output.write(chunk)
            actual_hash = "sha256:" + hasher.hexdigest()
            if actual_hash != payload_hash:
                raise SyncBlobStoreError("Sync blob payload hash does not match chunks")
        except SyncBlobStoreError:
            _discard_temp_path(temp_path)
            raise
        except OSError as exc:
            _discard_temp_path(temp_path)
            raise SyncBlobStoreError("Sync blob upload commit failed") from exc
        try:
            temp_path.replace(final_path)
        except OSError as exc:
            _discard_temp_path(temp_path)
            raise SyncBlobStoreError("Sync blob upload commit failed") from exc
        return final_key

    @staticmethod
    def _write_native_chunk(
        *,
        root_directory: int,
        upload_id: str,
        chunk_index: int,
        payload: bytes,
        expected_hash: str,
        expected_total_size: int,
    ) -> str:
        """Write one bounded native chunk through no-follow directory descriptors."""
        _require_native_storage_capabilities()
        upload = _safe_segment(upload_id, field_name="upload_id")
        if (
            type(expected_total_size) is not int
            or expected_total_size < 1
            or type(chunk_index) is not int
            or chunk_index < 0
            or chunk_index * STREAM_CHUNK_SIZE >= expected_total_size
            or len(payload) != min(STREAM_CHUNK_SIZE, expected_total_size - chunk_index * STREAM_CHUNK_SIZE)
        ):
            raise SyncBlobStoreError("Native chunk layout does not match reserved size")
        if _sha256(payload) != expected_hash:
            raise SyncBlobStoreError("Native chunk hash does not match payload")
        name = f"{chunk_index}.part"
        with _open_directory_chain(root_directory, ("_uploads", upload), create=True) as directory:
            with _temporary_file_at(directory, prefix=f"{chunk_index}.") as (temporary, handle):
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
                _publish_native_file_at(
                    handle,
                    directory=directory,
                    temporary=temporary,
                    name=name,
                    payload_hash=expected_hash,
                    expected_size=len(payload),
                )
        return f"_uploads/{upload}/{name}"

    @staticmethod
    def _commit_native_upload(
        *,
        root_directory: int,
        upload_id: str,
        storage_namespace_id: str,
        payload_hash: str,
        expected_size: int,
        chunk_indexes: list[int],
    ) -> str:
        """Assemble and durably publish exact native bytes without pathname traversal."""
        _require_native_storage_capabilities()
        upload = _safe_segment(upload_id, field_name="upload_id")
        namespace = _storage_namespace_id(storage_namespace_id)
        digest = _hash_digest(payload_hash)
        if (
            type(expected_size) is not int
            or expected_size < 1
            or type(chunk_indexes) is not list
            or len(chunk_indexes) != (expected_size + STREAM_CHUNK_SIZE - 1) // STREAM_CHUNK_SIZE
            or any(type(index) is not int or index != position for position, index in enumerate(chunk_indexes))
        ):
            raise SyncBlobStoreError("Native upload layout does not match reserved size")
        name = f"{digest}.blob"
        with _open_directory_chain(root_directory, ("blobs", "v2", namespace), create=True) as directory:
            try:
                existing = _open_target_at(directory, name)
            except FileNotFoundError:
                existing = None
            if existing is not None:
                with existing:
                    _verify_named_open_blob(
                        existing, directory=directory, name=name, payload_hash=payload_hash, expected_size=expected_size
                    )
                    os.fsync(existing.fileno())
                    os.fsync(directory)
                return LocalSyncBlobStore.namespace_storage_key(namespace, payload_hash)
            with _temporary_file_at(directory, prefix=f"{digest}.{upload}.") as (temporary, output):
                with _open_directory_chain(root_directory, ("_uploads", upload), create=False) as chunks:
                    for index in chunk_indexes:
                        with _open_target_at(chunks, f"{index}.part") as source:
                            expected_chunk = min(STREAM_CHUNK_SIZE, expected_size - index * STREAM_CHUNK_SIZE)
                            if os.fstat(source.fileno()).st_size != expected_chunk:
                                raise SyncBlobStoreError("Native chunk size does not match reservation")
                            while chunk := source.read(STREAM_CHUNK_SIZE):
                                output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
                _publish_native_file_at(
                    output,
                    directory=directory,
                    temporary=temporary,
                    name=name,
                    payload_hash=payload_hash,
                    expected_size=expected_size,
                )
        return LocalSyncBlobStore.namespace_storage_key(namespace, payload_hash)

    legacy_storage_key = staticmethod(legacy_storage_key)
    namespace_storage_key = staticmethod(namespace_storage_key)

    def verify_blob(
        self,
        storage_key: str,
        *,
        payload_hash: str,
        expected_size: int,
    ) -> None:
        """Verify one contained blob's exact logical size and lowercase digest."""

        if isinstance(expected_size, bool) or expected_size < 1:
            raise SyncBlobStoreError("expected_size must be positive")
        _hash_digest(payload_hash)
        try:
            _require_secure_relocation_capabilities()
            with _open_contained_regular_file(
                self.root,
                storage_key,
                error_message="Sync blob verification failed",
                recheck_name=True,
            ) as handle:
                _verify_open_blob(
                    handle,
                    payload_hash=payload_hash,
                    expected_size=expected_size,
                )
        except SyncBlobStoreError:
            raise
        except OSError as exc:
            raise SyncBlobStoreError("Sync blob verification failed") from exc

    def relocate_legacy_blob(
        self,
        *,
        legacy_storage_key: str,
        storage_namespace_id: str,
        payload_hash: str,
        expected_size: int,
    ) -> str:
        """Verify/copy/reverify a global key without ever unlinking the source."""

        canonical_legacy_key = self.legacy_storage_key(payload_hash)
        if legacy_storage_key != canonical_legacy_key:
            raise SyncBlobStoreError("Sync legacy blob storage key is not canonical")
        target_key = self.namespace_storage_key(storage_namespace_id, payload_hash)
        digest = _hash_digest(payload_hash)
        namespace = _storage_namespace_id(storage_namespace_id)
        try:
            _require_secure_relocation_capabilities()
            with _open_directory_chain(
                self.root,
                ("_locks", "legacy-relocation"),
                create=True,
            ) as lock_directory:
                with _lock_file_at(
                    lock_directory,
                    f"{namespace}.{digest}.lock",
                    timeout=10,
                ):
                    try:
                        with _open_contained_regular_file(
                            self.root,
                            canonical_legacy_key,
                            error_message=(
                                "Sync legacy blob relocation source failed verification"
                            ),
                        ) as source_handle:
                            try:
                                _verify_open_blob(
                                    source_handle,
                                    payload_hash=payload_hash,
                                    expected_size=expected_size,
                                )
                            except SyncBlobStoreError as exc:
                                raise SyncBlobStoreError(
                                    "Sync legacy blob relocation source failed verification"
                                ) from exc
                            source_handle.seek(0)
                            with _open_directory_chain(
                                self.root,
                                ("blobs", "v2", namespace),
                                create=True,
                            ) as target_directory:
                                _relocate_open_blob(
                                    source_handle,
                                    target_directory=target_directory,
                                    target_name=f"{digest}.blob",
                                    digest=digest,
                                    namespace=namespace,
                                    payload_hash=payload_hash,
                                    expected_size=expected_size,
                                )
                    except SyncBlobStoreError:
                        raise
                    except OSError as exc:
                        raise SyncBlobStoreError(
                            "Sync legacy blob relocation failed"
                        ) from exc
                    return target_key
        except NotImplementedError as exc:
            raise SyncBlobStoreError(
                "Sync legacy blob relocation has an unsupported platform"
            ) from exc
        except LockAcquisitionError as exc:
            raise SyncBlobStoreError("Sync legacy blob relocation lock is unavailable") from exc

    def delete_namespace_blob(
        self,
        *,
        storage_key: str,
        storage_namespace_id: str,
        payload_hash: str,
        expected_size: int,
    ) -> bool:
        """Verify and unlink one exact dataset-namespace blob.

        Returns ``False`` when the exact target is already absent. Global legacy
        keys and namespace mismatches fail closed.
        """

        namespace = _storage_namespace_id(storage_namespace_id)
        digest = _hash_digest(payload_hash)
        expected_key = self.namespace_storage_key(namespace, payload_hash)
        if storage_key != expected_key:
            raise SyncBlobStoreError(
                "Sync blob deletion requires the exact storage namespace key"
            )
        if isinstance(expected_size, bool) or expected_size < 1:
            raise SyncBlobStoreError("expected_size must be positive")
        try:
            _require_secure_relocation_capabilities()
            with _open_directory_chain(
                self.root,
                ("_locks", "blob-gc"),
                create=True,
            ) as lock_directory:
                with _lock_file_at(
                    lock_directory,
                    f"{namespace}.{digest}.lock",
                    timeout=10,
                ):
                    with _open_directory_chain(
                        self.root,
                        ("blobs", "v2", namespace),
                        create=False,
                    ) as target_directory:
                        target_name = f"{digest}.blob"
                        try:
                            target = _open_target_at(target_directory, target_name)
                        except FileNotFoundError:
                            return False
                        except OSError as exc:
                            raise SyncBlobStoreError(
                                "Sync namespace blob could not be opened safely"
                            ) from exc
                        with target:
                            opened = _verify_named_open_blob(
                                target,
                                directory=target_directory,
                                name=target_name,
                                payload_hash=payload_hash,
                                expected_size=expected_size,
                            )
                            try:
                                named = os.stat(
                                    target_name,
                                    dir_fd=target_directory,
                                    follow_symlinks=False,
                                )
                                if not _same_inode(opened, named):
                                    raise SyncBlobStoreError(
                                        "Sync namespace blob identity changed"
                                    )
                                os.unlink(target_name, dir_fd=target_directory)
                                os.fsync(target_directory)
                            except FileNotFoundError:
                                return False
                            except SyncBlobStoreError:
                                raise
                            except OSError as exc:
                                raise SyncBlobStoreError(
                                    "Sync namespace blob deletion failed"
                                ) from exc
                        return True
        except NotImplementedError as exc:
            raise SyncBlobStoreError(
                "Sync namespace blob deletion has an unsupported platform"
            ) from exc
        except LockAcquisitionError as exc:
            raise SyncBlobStoreError(
                "Sync namespace blob deletion lock is unavailable"
            ) from exc
        except _MissingBlobDirectoryError:
            return False

    def read_blob(self, storage_key: str) -> bytes:
        """Read a committed blob by storage key after path-containment checks."""

        return b"".join(self.iter_blob(storage_key))

    def iter_blob(
        self,
        storage_key: str,
        *,
        offset: int = 0,
        size: int | None = None,
        chunk_size: int = STREAM_CHUNK_SIZE,
    ) -> Iterator[bytes]:
        """Yield a committed blob or byte range in bounded chunks."""

        if offset < 0:
            raise SyncBlobStoreError("offset must be non-negative")
        if size is not None and size < 0:
            raise SyncBlobStoreError("size must be non-negative")
        if chunk_size < 1:
            raise SyncBlobStoreError("chunk_size must be positive")

        remaining = size
        with self.resolve_storage_key(storage_key).open("rb") as blob_file:
            if offset:
                blob_file.seek(offset)
            while remaining is None or remaining > 0:
                read_size = chunk_size if remaining is None else min(chunk_size, remaining)
                chunk = blob_file.read(read_size)
                if not chunk:
                    break
                yield chunk
                if remaining is not None:
                    remaining -= len(chunk)

    def manifest_chunk_hashes(
        self, storage_key: str, *, payload_hash: str, expected_size: int, chunk_size: int
    ) -> Iterator[str]:
        """Reuse verified hashes only while the committed file and layout are unchanged."""
        path = self.resolve_storage_key(storage_key)
        identity = _blob_identity(path.stat())
        if identity.size != expected_size or chunk_size < 1 or expected_size > chunk_size * SYNC_BLOB_MAX_CHUNKS:
            raise SyncBlobIntegrityError("Sync blob layout is invalid")
        digests = _verified_chunk_digests(path, identity, payload_hash, chunk_size)
        digest_size = hashlib.sha256().digest_size
        for start in range(0, len(digests), digest_size):
            yield "sha256:" + digests[start : start + digest_size].hex()
        if _blob_identity(path.stat()) != identity:
            raise SyncBlobIntegrityError("Sync blob changed during verification")

    def blob_size(self, storage_key: str) -> int:
        """Return the size of a committed blob after path-containment checks."""

        return self.resolve_storage_key(storage_key).stat().st_size

    def discard_upload(self, upload_id: str) -> None:
        """Remove staged chunks for an upload if present."""

        upload_segment = _safe_segment(upload_id, field_name="upload_id")
        # lgtm[py/path-injection]: upload_segment is sanitized and resolve_storage_key enforces root containment.
        shutil.rmtree(
            self.resolve_storage_key(f"_uploads/{upload_segment}"),
            ignore_errors=True,
        )

    def resolve_storage_key(self, storage_key: str) -> Path:
        """Return a contained filesystem path for a relative storage key."""

        if not storage_key or Path(storage_key).is_absolute():
            raise SyncBlobStoreError("storage_key must be relative")
        target = safe_join(
            str(self.root),
            storage_key,
            error_factory=lambda _exc: SyncBlobStoreError("storage_key escapes blob store root"),
        )
        return Path(target)


class _BlobIdentity(NamedTuple):
    """Cache key for one committed file revision."""

    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def _blob_identity(info: os.stat_result) -> _BlobIdentity:
    """Identify replacements and in-place changes without using access time."""
    if not stat.S_ISREG(info.st_mode):
        raise SyncBlobStoreError("Sync blob must be a regular file")
    return _BlobIdentity(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@lru_cache(maxsize=16)
def _verified_chunk_digests(
    path: Path, identity: _BlobIdentity, payload_hash: str, chunk_size: int
) -> bytes:
    """Keep 16 layouts of up to 65,536 packed SHA-256 digests each (32 MiB per process)."""
    hasher = hashlib.sha256()
    digests = bytearray()
    with _open_regular_file_no_follow(path, error_message="Sync blob could not be opened") as handle:
        if _blob_identity(os.fstat(handle.fileno())) != identity:
            raise SyncBlobIntegrityError("Sync blob changed before verification")
        remaining = identity.size
        while remaining:
            size = min(chunk_size, remaining)
            chunk = handle.read(size)
            if len(chunk) != size:
                raise SyncBlobIntegrityError("Sync blob was truncated during verification")
            hasher.update(chunk)
            digests.extend(hashlib.sha256(chunk).digest())
            remaining -= size
        if _blob_identity(os.fstat(handle.fileno())) != identity or "sha256:" + hasher.hexdigest() != payload_hash:
            raise SyncBlobIntegrityError("Sync blob storage integrity check failed")
    return bytes(digests)


def _sha256(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for a file without loading it all into memory."""

    hasher = hashlib.sha256()
    with _open_regular_file_no_follow(
        path,
        error_message="Sync blob path could not be opened safely",
    ) as handle:
        while chunk := handle.read(STREAM_CHUNK_SIZE):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def _open_regular_file_no_follow(path: Path, *, error_message: str) -> BinaryIO:
    """Open a regular file without following a last-component symlink race."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise SyncBlobStoreError(error_message) from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SyncBlobStoreError(error_message)
        return os.fdopen(descriptor, "rb")
    except Exception:
        os.close(descriptor)
        raise


def _require_secure_relocation_capabilities() -> None:
    """Reject platforms lacking the descriptor-relative primitives we rely on."""

    supported_dir_fd = {
        getattr(function, "__name__", "")
        for function in getattr(os, "supports_dir_fd", set())
    }
    supported_follow = {
        getattr(function, "__name__", "")
        for function in getattr(os, "supports_follow_symlinks", set())
    }
    if (
        not getattr(os, "O_DIRECTORY", 0)
        or not getattr(os, "O_NOFOLLOW", 0)
        or not {"open", "stat", "mkdir"}.issubset(supported_dir_fd)
        or "stat" not in supported_follow
    ):
        raise SyncBlobStoreError(
            "Sync legacy blob relocation has an unsupported platform"
        )


@contextmanager
def _open_directory_chain(
    root: Path | int,
    segments: tuple[str, ...],
    *,
    create: bool,
) -> Iterator[int]:
    """Open a directory chain through anchored, no-follow descriptors."""

    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        current = os.dup(root) if type(root) is int else os.open(root, flags)
    except OSError as exc:
        raise SyncBlobStoreError("Sync blob root could not be opened safely") from exc
    try:
        for raw_segment in segments:
            segment = _safe_segment(raw_segment, field_name="storage path segment")
            try:
                expected = os.stat(segment, dir_fd=current, follow_symlinks=False)
                child = os.open(segment, flags, dir_fd=current)
            except FileNotFoundError:
                if not create:
                    raise _MissingBlobDirectoryError(
                        "Sync blob directory path does not exist"
                    ) from None
                try:
                    os.mkdir(segment, mode=0o700, dir_fd=current)
                except FileExistsError:
                    pass
                except OSError as exc:
                    raise SyncBlobStoreError(
                        "Sync blob directory could not be created safely"
                    ) from exc
                try:
                    expected = os.stat(
                        segment,
                        dir_fd=current,
                        follow_symlinks=False,
                    )
                    child = os.open(segment, flags, dir_fd=current)
                except OSError as exc:
                    raise SyncBlobStoreError(
                        "Sync blob directory could not be opened safely"
                    ) from exc
            except OSError as exc:
                raise SyncBlobStoreError(
                    "Sync blob directory could not be opened safely"
                ) from exc
            opened = os.fstat(child)
            if (
                not stat.S_ISDIR(expected.st_mode)
                or opened.st_dev != expected.st_dev
                or opened.st_ino != expected.st_ino
            ):
                os.close(child)
                raise SyncBlobStoreError("Sync blob directory identity changed")
            os.close(current)
            current = child
        yield current
    finally:
        os.close(current)


def _require_native_storage_capabilities() -> None:
    """Native publication/cleanup has no pathname fallback on unsupported platforms."""
    _require_secure_relocation_capabilities()
    supported = {function.__name__ for function in getattr(os, "supports_dir_fd", set())}
    followed = {function.__name__ for function in getattr(os, "supports_follow_symlinks", set())}
    if (
        not {"link", "rename", "unlink", "rmdir"}.issubset(supported)
        or "link" not in followed
        or not getattr(os, "O_CLOEXEC", 0)
        or not getattr(shutil.rmtree, "avoids_symlink_attacks", False)
    ):
        raise SyncBlobStoreError("Native secure storage primitives are unavailable")


def _publish_native_file_at(
    handle: BinaryIO, *, directory: int, temporary: str, name: str, payload_hash: str, expected_size: int
) -> None:
    """Atomically publish a verified inode; an existing different file is never replaced."""
    expected = os.fstat(handle.fileno())
    _verify_named_open_blob(
        handle,
        directory=directory,
        name=temporary,
        payload_hash=payload_hash,
        expected_size=expected_size,
        expected_inode=expected,
    )
    try:
        os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
    except FileExistsError:
        with _open_target_at(directory, name) as existing:
            _verify_named_open_blob(
                existing, directory=directory, name=name, payload_hash=payload_hash, expected_size=expected_size
            )
    else:
        with _open_target_at(directory, name) as published:
            _verify_named_open_blob(
                published,
                directory=directory,
                name=name,
                payload_hash=payload_hash,
                expected_size=expected_size,
                expected_inode=expected,
            )
    os.fsync(directory)


@contextmanager
def _temporary_file_at(directory: int, *, prefix: str) -> Iterator[tuple[str, BinaryIO]]:
    """Own a no-follow temporary file in an already anchored directory."""
    name = _safe_segment(prefix + uuid.uuid4().hex + ".tmp", field_name="temporary file name")
    descriptor = os.open(
        name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=directory
    )
    try:
        with os.fdopen(descriptor, "w+b") as handle:
            yield name, handle
    finally:
        try:
            os.unlink(name, dir_fd=directory)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Failed to remove temporary native blob {}: {}", name, exc)


def _open_lock_file_at(directory: int, name: str) -> int:
    """Open a stable regular lock file relative to an anchored directory."""

    lock_name = _safe_segment(name, field_name="lock file name")
    flags = (
        os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    for _attempt in range(16):
        try:
            expected = os.stat(lock_name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            try:
                descriptor = os.open(
                    lock_name,
                    flags | os.O_CREAT | os.O_EXCL,
                    0o600,
                    dir_fd=directory,
                )
            except FileExistsError:
                continue
            except OSError as exc:
                raise SyncBlobStoreError(
                    "Sync legacy blob relocation lock file could not be created safely"
                ) from exc
            try:
                expected = os.fstat(descriptor)
            except OSError as exc:
                os.close(descriptor)
                raise SyncBlobStoreError(
                    "Sync legacy blob relocation lock file could not be inspected safely"
                ) from exc
        except OSError as exc:
            raise SyncBlobStoreError(
                "Sync legacy blob relocation lock file could not be inspected safely"
            ) from exc
        else:
            try:
                descriptor = os.open(lock_name, flags, dir_fd=directory)
            except OSError as exc:
                raise SyncBlobStoreError(
                    "Sync legacy blob relocation lock file could not be opened safely"
                ) from exc

        try:
            opened = os.fstat(descriptor)
            named = os.stat(lock_name, dir_fd=directory, follow_symlinks=False)
            if (
                not stat.S_ISREG(expected.st_mode)
                or not stat.S_ISREG(opened.st_mode)
                or not stat.S_ISREG(named.st_mode)
                or opened.st_dev != expected.st_dev
                or opened.st_ino != expected.st_ino
                or named.st_dev != opened.st_dev
                or named.st_ino != opened.st_ino
            ):
                raise SyncBlobStoreError(
                    "Sync legacy blob relocation lock file identity changed"
                )
            return descriptor
        except Exception:
            os.close(descriptor)
            raise
    raise SyncBlobStoreError(
        "Sync legacy blob relocation lock file could not be created safely"
    )


@contextmanager
def _lock_file_at(directory: int, name: str, *, timeout: float) -> Iterator[int]:
    """Lock a no-follow file descriptor without reopening its pathname."""

    descriptor = _open_lock_file_at(directory, name)
    deadline = time.monotonic() + timeout
    acquired = False
    try:
        while True:
            try:
                _acquire_platform_file_lock(descriptor)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise LockAcquisitionError(
                        f"Failed to acquire sync relocation lock within {timeout}s"
                    ) from None
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        yield descriptor
    finally:
        if acquired:
            try:
                _release_platform_file_lock(descriptor)
            except OSError:
                pass
        os.close(descriptor)


@contextmanager
def _open_contained_regular_file(
    root: Path,
    storage_key: str,
    *,
    error_message: str,
    recheck_name: bool = False,
) -> Iterator[BinaryIO]:
    """Open one contained regular file without following any path symlink."""

    path = Path(storage_key)
    if not storage_key or path.is_absolute() or len(path.parts) < 2:
        raise SyncBlobStoreError(error_message)
    segments = tuple(
        _safe_segment(part, field_name="storage path segment") for part in path.parts
    )
    with _open_directory_chain(root, segments[:-1], create=False) as directory:
        flags = (
            os.O_RDONLY
            | os.O_NONBLOCK
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            descriptor = os.open(segments[-1], flags, dir_fd=directory)
        except OSError as exc:
            raise SyncBlobStoreError(error_message) from exc
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                raise SyncBlobStoreError(error_message)
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = -1
                yield handle
                if recheck_name:
                    try:
                        named = os.stat(
                            segments[-1],
                            dir_fd=directory,
                            follow_symlinks=False,
                        )
                    except OSError as exc:
                        raise SyncBlobStoreError(
                            "Sync blob path identity changed"
                        ) from exc
                    if not stat.S_ISREG(named.st_mode) or not _same_inode(
                        opened, named
                    ):
                        raise SyncBlobStoreError("Sync blob path identity changed")
        finally:
            if descriptor >= 0:
                os.close(descriptor)


def _verify_open_blob(
    handle: BinaryIO,
    *,
    payload_hash: str,
    expected_size: int,
) -> None:
    """Verify size and digest through an already anchored regular-file handle."""

    if type(expected_size) is not int or expected_size < 0:
        raise SyncBlobStoreError("expected_size must be a nonnegative integer")
    _hash_digest(payload_hash)
    try:
        metadata = os.fstat(handle.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != expected_size:
            raise SyncBlobStoreError("Sync blob size does not match expected bytes")
        handle.seek(0)
        hasher = hashlib.sha256()
        while chunk := handle.read(STREAM_CHUNK_SIZE):
            hasher.update(chunk)
        if "sha256:" + hasher.hexdigest() != payload_hash:
            raise SyncBlobStoreError("Sync blob digest does not match expected bytes")
        handle.seek(0)
    except SyncBlobStoreError:
        raise
    except (OSError, ValueError) as exc:
        raise SyncBlobStoreError("Sync blob verification failed") from exc


def _open_target_at(directory: int, name: str) -> BinaryIO:
    flags = (
        os.O_RDONLY
        | os.O_NONBLOCK
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(name, flags, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise SyncBlobStoreError("Sync relocated blob target is not a regular file")
        return os.fdopen(descriptor, "rb")
    except Exception:
        os.close(descriptor)
        raise


def _same_inode(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _verify_named_open_blob(
    handle: BinaryIO,
    *,
    directory: int,
    name: str,
    payload_hash: str,
    expected_size: int,
    expected_inode: os.stat_result | None = None,
) -> os.stat_result:
    """Verify bytes and then prove the directory name still names this inode."""

    opened = os.fstat(handle.fileno())
    if expected_inode is not None and not _same_inode(opened, expected_inode):
        raise SyncBlobStoreError("Sync relocated blob target inode changed")
    _verify_open_blob(
        handle,
        payload_hash=payload_hash,
        expected_size=expected_size,
    )
    try:
        named = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except OSError as exc:
        raise SyncBlobStoreError("Sync relocated blob target identity changed") from exc
    if not stat.S_ISREG(named.st_mode) or not _same_inode(opened, named):
        raise SyncBlobStoreError("Sync relocated blob target identity changed")
    return opened


def _relocate_open_blob(
    source: BinaryIO,
    *,
    target_directory: int,
    target_name: str,
    digest: str,
    namespace: str,
    payload_hash: str,
    expected_size: int,
) -> None:
    """Publish one verified blob through directory-relative, no-follow handles."""

    expected_digest = _hash_digest(payload_hash)
    if target_name != f"{expected_digest}.blob" or digest != expected_digest:
        raise SyncBlobStoreError("Sync relocated blob target identity is invalid")
    _storage_namespace_id(namespace)
    flags = (
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(target_name, flags, 0o600, dir_fd=target_directory)
    except FileExistsError:
        try:
            existing = _open_target_at(target_directory, target_name)
        except OSError as exc:
            raise SyncBlobStoreError(
                "Sync relocated blob target could not be opened safely"
            ) from exc
        with existing:
            _verify_named_open_blob(
                existing,
                directory=target_directory,
                name=target_name,
                payload_hash=payload_hash,
                expected_size=expected_size,
            )
        return
    except OSError as exc:
        raise SyncBlobStoreError(
            "Sync relocated blob target could not be created safely"
        ) from exc

    try:
        expected = os.fstat(descriptor)
        with os.fdopen(descriptor, "r+b", closefd=False) as target:
            source.seek(0)
            while chunk := source.read(STREAM_CHUNK_SIZE):
                target.write(chunk)
            target.flush()
            os.fsync(descriptor)
            _verify_named_open_blob(
                target,
                directory=target_directory,
                name=target_name,
                payload_hash=payload_hash,
                expected_size=expected_size,
                expected_inode=expected,
            )
    except SyncBlobStoreError:
        raise
    except OSError as exc:
        raise SyncBlobStoreError("Sync legacy blob relocation failed") from exc
    finally:
        os.close(descriptor)


def _safe_segment(value: str, *, field_name: str) -> str:
    if not value or any(char in value for char in {"/", "\\", "\x00"}):
        raise SyncBlobStoreError(f"{field_name} contains unsafe path characters")
    if value in {".", ".."}:
        raise SyncBlobStoreError(f"{field_name} contains unsafe path characters")
    return value


def _discard_temp_path(temp_path: Path) -> None:
    try:
        temp_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to remove temporary Sync blob path {}: {}", temp_path, exc)


def _commit_temp_path(final_path: Path, *, digest: str, upload_segment: str) -> Path:
    if len(digest) != 64:
        raise SyncBlobStoreError("digest must be 64 hex chars")
    try:
        bytes.fromhex(digest)
    except ValueError as exc:
        raise SyncBlobStoreError("digest must be hex") from exc
    safe_upload_segment = _safe_segment(upload_segment, field_name="upload_segment")
    # lgtm[py/path-injection]: final_path is constrained by resolve_storage_key.
    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        dir=final_path.parent,
        # lgtm[py/path-injection]: digest and upload_segment are validated before temp path creation.
        prefix=f"{digest}.{safe_upload_segment}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_file.name)
    temp_file.close()
    return temp_path


def _chunk_temp_path(target: Path, *, chunk_index: int) -> Path:
    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        dir=target.parent,
        prefix=f"{chunk_index}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_file.name)
    temp_file.close()
    return temp_path


__all__ = ["LocalSyncBlobStore", "STREAM_CHUNK_SIZE", "SyncBlobStoreError"]
