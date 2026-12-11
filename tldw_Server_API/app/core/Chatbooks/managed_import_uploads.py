"""Private Chatbook staging with leased readers and verified removal."""

from __future__ import annotations

import os
import re
import shutil
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Chat.native_storage_provisioning import _PinnedTree
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    SyncBlobStoreError,
    _MissingBlobDirectoryError,
    _open_directory_chain,
    _open_target_at,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_DIRECTORY = "managed-imports"
MANAGED_IMPORT_PREFIX = f"temp/{_DIRECTORY}/"
MANAGED_UPLOAD_KEY = "managed_upload"
RETIRED_UPLOAD_ROOT_KEY = "managed_upload_root"
UPLOAD_STAGING_KIND = "managed_upload_staging"
UPLOAD_STAGING_ID_PREFIX = "staging:"
_SOURCE = "source"
_SOURCE_FORMATS = frozenset({"chatbook", "openwebui_json", "openwebui_db"})
_MISMATCH = "native_erasure_import_upload_identity_mismatch"
_UNAVAILABLE = "native_erasure_import_upload_unavailable"


class ManagedImportUploadError(ValueError):
    """A staged upload could not be safely read or settled."""


def managed_import_supported() -> bool:
    """Use secure descriptor operations where the platform provides them."""
    return (
        os.name == "posix" and bool(getattr(os, "O_NOFOLLOW", 0))
        and os.scandir in os.supports_fd and shutil.rmtree.avoids_symlink_attacks
    )


def _directory_path(user_id: str) -> Path:
    return (
        DatabasePaths.resolve_user_base_directory(user_id)
        / DatabasePaths.CHATBOOKS_SUBDIR / DatabasePaths.CHATBOOKS_TEMP_SUBDIR / _DIRECTORY
    )


def _signature(node: os.stat_result) -> tuple[int, int, int, int]:
    return node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns


@dataclass(frozen=True)
class ManagedImportUpload:
    """Identity captured from a server-created staging descriptor."""

    name: str
    directory: tuple[int, int]
    slot_inode: int
    file: tuple[int, int, int, int]
    source_format: str

    @property
    def token(self) -> str:
        return f"{MANAGED_IMPORT_PREFIX}{self.name}/{_SOURCE}"

    @property
    def staging_job_id(self) -> str:
        return UPLOAD_STAGING_ID_PREFIX + self.name

    @property
    def bound(self) -> bool:
        return self.slot_inode != 0

    def same_slot(self, other: ManagedImportUpload) -> bool:
        """Compare the immutable reservation fields before and after a copy."""
        return (
            self.name, self.directory, self.slot_inode, self.file[0], self.source_format,
        ) == (
            other.name, other.directory, other.slot_inode, other.file[0], other.source_format,
        )

    def to_metadata(self) -> dict:
        return {
            "name": self.name, "directory": list(self.directory), "slot_inode": self.slot_inode,
            "file": list(self.file), "source_format": self.source_format,
        }

    @classmethod
    def from_metadata(cls, raw: object, *, token: str, allow_unbound: bool = False) -> ManagedImportUpload:
        if type(raw) is not dict or set(raw) != {"name", "directory", "slot_inode", "file", "source_format"}:
            raise ManagedImportUploadError(_MISMATCH)
        name, directory, file = raw["name"], raw["directory"], raw["file"]
        if not isinstance(name, str) or re.fullmatch(r"[a-f0-9]{32}", name) is None:
            raise ManagedImportUploadError(_MISMATCH)
        if token != f"{MANAGED_IMPORT_PREFIX}{name}/{_SOURCE}" or any(
            type(values) is not list or len(values) != size
            or any(type(value) is not int or value < 0 for value in values)
            for values, size in ((directory, 2), (file, 4))
        ):
            raise ManagedImportUploadError(_MISMATCH)
        inode = raw["slot_inode"]
        if (
            directory[1] == 0 or type(inode) is not int or inode < 0
            or not isinstance(raw["source_format"], str) or raw["source_format"] not in _SOURCE_FORMATS
        ):
            raise ManagedImportUploadError(_MISMATCH)
        if (inode == 0 and (not allow_unbound or any(file))) or (inode > 0 and file[0] == 0):
            raise ManagedImportUploadError(_MISMATCH)
        return cls(name, tuple(directory), inode, tuple(file), raw["source_format"])


@dataclass(frozen=True)
class ManagedImportDirectory:
    """Pin the configured directory while verifying or settling its entries."""

    tree: _PinnedTree
    path: Path
    fd: int
    identity: tuple[int, int]

    def recheck(self) -> None:
        self.tree.recheck()
        node = os.fstat(self.fd)
        if node.st_uid != os.geteuid() or node.st_mode & 0o077:
            raise ManagedImportUploadError(_MISMATCH)

    def require_empty(self) -> None:
        self.recheck()
        with os.scandir(self.fd) as entries:
            if next(entries, None) is not None:
                raise ManagedImportUploadError("native_erasure_import_upload_inventory_unproven")
        self.recheck()

    def _require_slot(self, upload: ManagedImportUpload, slot: int) -> None:
        self.recheck()
        named = os.stat(upload.name, dir_fd=self.fd, follow_symlinks=False)
        node = os.fstat(slot)
        if (
            not stat.S_ISDIR(named.st_mode) or node.st_uid != os.geteuid() or node.st_mode & 0o077
            or named.st_dev != self.identity[0] or node.st_dev != self.identity[0]
            or named.st_ino != node.st_ino or (upload.bound and node.st_ino != upload.slot_inode)
        ):
            raise ManagedImportUploadError(_MISMATCH)

    def _require_file(self, upload: ManagedImportUpload, slot: int, fd: int, *, partial: bool = False) -> None:
        self._require_slot(upload, slot)
        node = os.fstat(fd)
        named = os.stat(_SOURCE, dir_fd=slot, follow_symlinks=False)
        if (
            not stat.S_ISREG(named.st_mode) or node.st_uid != os.geteuid() or node.st_mode & 0o077
            or named.st_nlink != 1 or node.st_nlink != 1
            or named.st_dev != self.identity[0] or node.st_dev != self.identity[0]
            or named.st_ino != node.st_ino or (upload.bound and node.st_ino != upload.file[0])
            or (not upload.bound and (not partial or named.st_size != 0 or node.st_size != 0))
            or (not partial and (_signature(named) != upload.file or _signature(node) != upload.file))
        ):
            raise ManagedImportUploadError(_MISMATCH)

    @contextmanager
    def target(
        self, upload: ManagedImportUpload, *, remove: bool = False, partial: bool = False,
    ) -> Iterator[int | None]:
        import fcntl

        self.recheck()
        if upload.directory != self.identity or (not upload.bound and not partial):
            raise ManagedImportUploadError(_MISMATCH)
        with ExitStack() as stack:
            try:
                slot = stack.enter_context(_open_directory_chain(self.fd, (upload.name,), create=False))
            except _MissingBlobDirectoryError:
                if not remove:
                    raise ManagedImportUploadError(_MISMATCH) from None
                yield None
                return
            self._require_slot(upload, slot)
            try:
                file = stack.enter_context(_open_target_at(slot, _SOURCE))
            except FileNotFoundError:
                # Recovery may find the source already removed from its original slot.
                if not remove:
                    raise ManagedImportUploadError(_MISMATCH) from None
            else:
                operation = fcntl.LOCK_EX if remove else fcntl.LOCK_SH
                try:
                    fcntl.flock(file.fileno(), operation | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ManagedImportUploadError("native_erasure_import_upload_busy") from None
                self._require_file(upload, slot, file.fileno(), partial=partial)
            yield slot

    def remove(self, upload: ManagedImportUpload, *, partial: bool = False) -> int:
        with self.target(upload, remove=True, partial=partial) as slot:
            if slot is not None:
                allowed = {_SOURCE}
                if upload.source_format == "chatbook" and not partial:
                    allowed.add("unpacked")
                if upload.source_format == "openwebui_db" and not partial:
                    allowed.update({"source-shm", "source-wal", "source-journal"})
                with os.scandir(slot) as entries:
                    for entry in entries:
                        if entry.name not in allowed or entry.is_symlink():
                            raise ManagedImportUploadError("native_erasure_import_upload_inventory_unproven")
                        if entry.name != "unpacked" and (
                            not entry.is_file(follow_symlinks=False) or entry.stat(follow_symlinks=False).st_nlink != 1
                        ):
                            raise ManagedImportUploadError(_MISMATCH)
                        if entry.name == "unpacked" and not entry.is_dir(follow_symlinks=False):
                            raise ManagedImportUploadError(_MISMATCH)
                self._require_slot(upload, slot)
                shutil.rmtree(upload.name, dir_fd=self.fd)
            os.fsync(self.fd)
            self.recheck()
            try:
                os.stat(upload.name, dir_fd=self.fd, follow_symlinks=False)
            except FileNotFoundError:
                return int(slot is not None)
            raise ManagedImportUploadError(_MISMATCH)


@contextmanager
def managed_import_directory(user_id: str, *, create: bool = False) -> Iterator[ManagedImportDirectory | None]:
    """Open the existing staging directory without following path links."""
    path = _directory_path(user_id)
    with ExitStack() as stack:
        try:
            if not managed_import_supported():
                path.lstat()
                raise ManagedImportUploadError(_UNAVAILABLE)
            tree = _PinnedTree(stack, path.parent)
            try:
                fd = tree.directory(tree.parent, path.name)
            except _MissingBlobDirectoryError:
                if not create:
                    raise
                os.mkdir(path.name, mode=0o700, dir_fd=tree.parent)
                os.fsync(tree.parent)
                fd = tree.directory(tree.parent, path.name)
        except (FileNotFoundError, _MissingBlobDirectoryError):
            if create:
                raise ManagedImportUploadError(_UNAVAILABLE) from None
            yield None
            return
        except (NativeStorageUnavailable, SyncBlobStoreError, OSError):
            raise ManagedImportUploadError(_UNAVAILABLE) from None
        try:
            node = os.fstat(fd)
            directory = ManagedImportDirectory(tree, path, fd, (node.st_dev, node.st_ino))
            directory.recheck()
            yield directory
        except (NativeStorageUnavailable, SyncBlobStoreError, OSError):
            raise ManagedImportUploadError(_UNAVAILABLE) from None


@contextmanager
def read_managed_import(user_id: str, upload: ManagedImportUpload) -> Iterator[Path]:
    """Keep the original upload leased through the synchronous reader."""
    with managed_import_directory(user_id) as directory:
        if directory is None:
            raise ManagedImportUploadError(_MISMATCH)
        with directory.target(upload):
            yield directory.path / upload.name / _SOURCE


def stage_managed_import(
    db: CharactersRAGDB, admission: NativeAdmission, source: BinaryIO, *, source_format: str,
) -> tuple[Path, ManagedImportUpload]:
    """Commit an original-owner staging receipt before copying any upload bytes."""
    import fcntl

    from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
        bind_import_upload_reservation,
        require_import_upload_reservation,
        reserve_import_upload,
    )

    if source_format not in _SOURCE_FORMATS:
        raise ManagedImportUploadError(_MISMATCH)
    db.require_idle_chat_write_connection()
    name = uuid4().hex
    with ExitStack() as stack:
        with db.transaction(preserve_existing=True) as conn:
            db.require_chat_write_admission(admission, conn=conn)
            directory = stack.enter_context(managed_import_directory(db.client_id, create=True))
            if directory is None:
                raise ManagedImportUploadError(_UNAVAILABLE)
            unbound = ManagedImportUpload(name, directory.identity, 0, (0, 0, 0, 0), source_format)
            reserve_import_upload(db, admission, unbound, conn=conn)
        with db.transaction(preserve_existing=True) as conn:
            db.require_chat_write_admission(admission, conn=conn)
            require_import_upload_reservation(db, admission, unbound, conn=conn)
            directory.recheck()
            os.mkdir(name, mode=0o700, dir_fd=directory.fd)
            slot = stack.enter_context(_open_directory_chain(directory.fd, (name,), create=False))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(_SOURCE, flags, 0o600, dir_fd=slot)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reserved = ManagedImportUpload(
                name, directory.identity, os.fstat(slot).st_ino, _signature(os.fstat(fd)), source_format,
            )
            directory._require_file(reserved, slot, fd)
            os.fsync(slot)
            os.fsync(directory.fd)
            bind_import_upload_reservation(admission, unbound, reserved, conn=conn)
        try:
            with os.fdopen(fd, "wb", closefd=False) as file:
                shutil.copyfileobj(source, file)
                file.flush()
                os.fsync(fd)
            upload = ManagedImportUpload(
                name, directory.identity, reserved.slot_inode, _signature(os.fstat(fd)), source_format,
            )
            directory._require_file(upload, slot, fd)
            return directory.path / name / _SOURCE, upload
        except BaseException:
            from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
                discard_unaccepted_import_upload,
            )

            fcntl.flock(fd, fcntl.LOCK_UN)
            with suppress(ManagedImportUploadError, NativeStorageUnavailable, SyncBlobStoreError, OSError, ValueError):
                discard_unaccepted_import_upload(db, admission, reserved)
            logger.debug("Managed import upload did not finish copying")
            raise
