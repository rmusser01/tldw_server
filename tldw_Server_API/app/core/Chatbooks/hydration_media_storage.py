"""Bind OpenWebUI attachment bytes and MediaDB history to their original stores."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import sys
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO
from uuid import UUID

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Chat.native_storage_provisioning import (
    _PinnedTree,
    _qualified_filesystem,
    _require_contents,
    _require_owned,
    _require_supported_root,
)
from tldw_Server_API.app.core.Chatbooks.hydration_embedding_storage import guard_hydration_embeddings
from tldw_Server_API.app.core.config import ACTUAL_PROJECT_ROOT
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.hydration_media_cleanup import (
    IDENTITY_MISMATCH,
    RETAINED,
    UNQUALIFIED,
    RetainedHydrationMetadataProof,
    capture_hydration_history,
    hydration_history_for_retirement,
    hydration_media_catalog,
    hydration_media_has_library_alias,
    hydration_media_has_ready_embeddings,
    hydration_media_is_retained,
    hydration_media_references,
    prepare_detached_hydration_metadata,
    prepare_retained_hydration_metadata,
    retire_hydration_history,
    settle_retained_hydration_metadata,
    verify_hydration_metadata_provenance,
)
from tldw_Server_API.app.core.Storage import FileSystemStorage, get_storage_backend
from tldw_Server_API.app.core.Sync.v2.blob_store import SyncBlobStoreError, _MissingBlobDirectoryError, _open_target_at

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.media_database_impl import MediaDatabase


_CAPTURE_ERRORS = (DatabaseError, NativeStorageUnavailable, SyncBlobStoreError, OSError, sqlite3.Error, ValueError)
_NAME = re.compile(r"original-[0-9a-f]{32}(?:\.[a-zA-Z0-9_-]{1,32})?")
_IDENTITY = tuple[int, int]
_STAGED_ORIGINAL = "original"
_STAGED_RECEIPT = "receipt"


def supports_hydration_media_cleanup() -> bool:
    """Use the same host profile as the qualified native byte lifecycle."""
    return sys.platform == "darwin"


def configured_hydration_media_root() -> Path:
    """Resolve the production writer's location without creating it."""
    configured = (os.getenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH") or os.getenv("MEDIA_STORAGE_PATH") or "").strip()
    path = Path(configured).expanduser() if configured else Path("Databases") / "media_storage"
    return (ACTUAL_PROJECT_ROOT / path).resolve()


def _inode(info: os.stat_result) -> _IDENTITY:
    return info.st_dev, info.st_ino


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return (*_inode(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _identity_values(raw: Any, length: int) -> tuple[int, ...]:
    if type(raw) is not list or len(raw) != length or any(type(item) is not int or item < 0 for item in raw):
        raise ValueError(UNQUALIFIED)
    if raw[1] == 0:
        raise ValueError(UNQUALIFIED)
    return tuple(raw)


@dataclass(frozen=True)
class HydratedOriginal:
    """Opaque path and descriptor identities captured while writing the original."""

    name: str
    directories: tuple[tuple[int, ...], ...]
    signature: tuple[int, ...]


@dataclass(frozen=True)
class HydrationMediaCopy:
    """A confirmed registration and its initial, content-free cleanup evidence."""

    media_id: int
    identities: tuple[str, str, str]
    original: HydratedOriginal
    database: tuple[int, ...]
    catalog_digest: str
    history_digest: str

    def storage_path(self, owner: str) -> str:
        """Return the generated MediaFiles path under the qualified owner."""
        return f"{owner}/media/{self.media_id}/{self.original.name}"

    def to_metadata(self) -> dict[str, Any]:
        """Encode portable primitive values for the private import receipt."""
        return {
            "media_id": self.media_id,
            "identities": list(self.identities),
            "name": self.original.name,
            "directories": [list(identity) for identity in self.original.directories],
            "file": list(self.original.signature),
            "database": list(self.database),
            "catalog_digest": self.catalog_digest,
            "history_digest": self.history_digest,
        }

    @classmethod
    def from_metadata(cls, raw: Any) -> HydrationMediaCopy:
        """Reject malformed or incomplete opaque file and store proofs."""
        if type(raw) is not dict or raw.keys() != {
            "media_id", "identities", "name", "directories", "file", "database", "catalog_digest", "history_digest",
        }:
            raise ValueError(UNQUALIFIED)
        media_id, names, name, directories = raw["media_id"], raw["identities"], raw["name"], raw["directories"]
        digests = raw["catalog_digest"], raw["history_digest"]
        if (
            type(media_id) is not int or not 0 < media_id < 2**63
            or type(name) is not str or _NAME.fullmatch(name) is None
            or type(names) is not list or len(names) != 3
            or any(type(uid) is not str or len(uid) != 36 or str(UUID(uid)) != uid for uid in names)
            or len(set(names)) != 3
            or type(directories) is not list or len(directories) != 4
            or any(type(digest) is not str or re.fullmatch(r"[a-f0-9]{64}", digest) is None for digest in digests)
        ):
            raise ValueError(UNQUALIFIED)
        original = HydratedOriginal(
            name, tuple(_identity_values(item, 2) for item in directories), _identity_values(raw["file"], 5),
        )
        media_uuid, version_uuid, file_uuid = names
        return cls(
            media_id, (media_uuid, version_uuid, file_uuid), original, _identity_values(raw["database"], 2), *digests,
        )


def _storage_slot(tree: _PinnedTree, owner: str, media_id: int) -> tuple[int, tuple[_IDENTITY, ...]]:
    """Pin the configured root, user, media, and numbered item directory."""
    folders = [tree.parent]
    for name in (owner, "media", str(media_id)):
        folders.append(tree.directory(folders[-1], name))
    identities = tuple(_inode(_require_owned(fd, directory=True)) for fd in folders)
    if any(device != identities[0][0] for device, _ in identities):
        raise ValueError(IDENTITY_MISMATCH)
    return folders[-1], identities


def observe_hydrated_original(
    root: Path, *, owner: str, media_id: int, name: str, file: BinaryIO,
) -> HydratedOriginal | None:
    """Qualify the newly written file using the exclusive writer's descriptor."""
    if not supports_hydration_media_cleanup() or _NAME.fullmatch(name) is None:
        return None
    try:
        _require_supported_root()
        file.flush()
        os.fsync(file.fileno())
        with ExitStack() as stack:
            tree = _PinnedTree(stack, root)
            _qualified_filesystem(root, tree.parent)
            slot, directories = _storage_slot(tree, owner, media_id)
            info = _require_owned(file.fileno(), directory=False)
            signature = _signature(info)
            if info.st_dev != directories[0][0] or signature != _signature(
                os.stat(name, dir_fd=slot, follow_symlinks=False),
            ):
                return None
            os.fsync(slot)
            tree.recheck()
            return HydratedOriginal(name, directories, signature)
    except _CAPTURE_ERRORS:
        # An unobserved attachment remains usable and blocks destructive cleanup.
        return None


@contextmanager
def _existing_media_database(owner: str) -> Iterator[tuple[MediaDatabase, _IDENTITY, Callable[[], None]]]:
    """Open only the configured existing SQLite catalog, bound to its current inode."""
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database

    root = DatabasePaths.resolve_user_base_directory(owner)
    path = root / DatabasePaths.MEDIA_DB_NAME
    with ExitStack() as stack:
        base = DatabasePaths.resolve_user_db_base_dir()
        if root != base / owner:
            raise ValueError(UNQUALIFIED)
        tree = _PinnedTree(stack, base)
        owner_fd = tree.directory(tree.parent, owner)
        handle = tree.open_file(owner_fd, path.name)
        identity = _inode(_require_owned(handle.fileno(), directory=False))

        def recheck() -> None:
            tree.recheck()
            _require_owned(handle.fileno(), directory=False)
            with os.scandir(tree.parent) as entries:
                if any(item.name.isdecimal() and item.name != owner for item in entries):
                    raise ValueError(RETAINED)

        recheck()
        with managed_media_database(owner, db_path=str(path), existing_only=True) as db:
            if db.backend_type != BackendType.SQLITE:
                raise ValueError(UNQUALIFIED)
            recheck()
            yield db, identity, recheck
            recheck()


def capture_hydration_media_copy(
    owner: str, media_id: int, identities: tuple[str, str, str], original: HydratedOriginal, *,
    writer_identity: _IDENTITY,
) -> HydrationMediaCopy | None:
    """Observe the initial SQLite journal after the MediaFiles writer commits."""
    try:
        with _existing_media_database(owner) as (db, database, recheck):
            with db.read_transaction() as conn:
                _require_database_handle(conn, database, recheck)
                if database != writer_identity:
                    raise ValueError(IDENTITY_MISMATCH)
                catalog = hydration_media_catalog(conn)
                digest = capture_hydration_history(conn, owner=owner, media_id=media_id, identities=identities)
        return HydrationMediaCopy(media_id, identities, original, database, catalog, digest)
    except _CAPTURE_ERRORS:
        return None


def _require_database_handle(
    conn: sqlite3.Connection, database: _IDENTITY, recheck: Callable[[], None],
) -> None:
    recheck()
    if getattr(conn, "file_identity", None) != database:
        raise ValueError(IDENTITY_MISMATCH)


def _stage_removal_original(
    tree: _PinnedTree, stack: ExitStack, slot: int, copy: HydrationMediaCopy, name: str, *, remove: bool,
) -> int:
    """Move the verified original into a private slot before attempting removal."""
    try:
        directory = tree.directory(slot, name)
    except _MissingBlobDirectoryError:
        directory = None
    source_name = copy.original.name
    try:
        file = stack.enter_context(_open_target_at(slot, source_name))
    except FileNotFoundError:
        if directory is None:
            raise ValueError(IDENTITY_MISMATCH) from None
    else:
        if not remove or _signature(_require_owned(file.fileno(), directory=False)) != copy.original.signature:
            raise ValueError(IDENTITY_MISMATCH)
        if directory is None:
            _require_contents(slot, source_name)
            os.mkdir(name, mode=0o700, dir_fd=slot)
            directory = tree.directory(slot, name)
        _require_owned(directory, directory=True)
        _require_contents(slot, source_name, name)
        _require_contents(directory)
        tree.recheck()
        if _signature(os.stat(source_name, dir_fd=slot, follow_symlinks=False)) != copy.original.signature:
            raise ValueError(IDENTITY_MISMATCH)
        os.rename(source_name, _STAGED_ORIGINAL, src_dir_fd=slot, dst_dir_fd=directory)
    _require_owned(directory, directory=True)
    _require_contents(slot, name)
    os.fsync(directory)
    os.fsync(slot)
    return directory


def _replace_staged_original(
    tree: _PinnedTree, directory: int, original: BinaryIO, copy: HydrationMediaCopy, witness: bytes,
) -> None:
    """Replace the exact original with its durable content-free marker in one rename."""
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(_STAGED_RECEIPT, flags, mode=0o600, dir_fd=directory)
    try:
        _require_owned(fd, directory=False)
        prefix = os.read(fd, len(witness) + 1)
        if not witness.startswith(prefix):
            raise ValueError(IDENTITY_MISMATCH)
        if os.write(fd, witness[len(prefix):]) != len(witness) - len(prefix):
            raise ValueError(IDENTITY_MISMATCH)
        os.fsync(fd)
        os.fsync(directory)
        _require_contents(directory, _STAGED_ORIGINAL, _STAGED_RECEIPT)
        tree.recheck()
        if (
            _signature(_require_owned(original.fileno(), directory=False))[:4] != copy.original.signature[:4]
            or _signature(os.stat(_STAGED_ORIGINAL, dir_fd=directory, follow_symlinks=False))[:4]
            != copy.original.signature[:4]
            or _inode(os.fstat(fd)) != _inode(os.stat(_STAGED_RECEIPT, dir_fd=directory, follow_symlinks=False))
        ):
            raise ValueError(IDENTITY_MISMATCH)
        os.replace(_STAGED_RECEIPT, _STAGED_ORIGINAL, src_dir_fd=directory, dst_dir_fd=directory)
        if os.fstat(original.fileno()).st_nlink != 0:
            raise ValueError(IDENTITY_MISMATCH)
        os.fsync(directory)
    finally:
        os.close(fd)


def _settle_original(root: Path, owner: str, copy: HydrationMediaCopy, *, remove: bool) -> None:
    """Remove or verify absence of one original while its storage path remains pinned."""
    with ExitStack() as stack:
        tree = _PinnedTree(stack, root)
        _qualified_filesystem(root, tree.parent)
        slot, directories = _storage_slot(tree, owner, copy.media_id)
        if directories != copy.original.directories:
            raise ValueError(IDENTITY_MISMATCH)
        identity = execution_json([owner, copy.to_metadata()]).encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()
        name = ".hydration-media-removal-" + digest
        witness = b"removed:" + digest.encode("ascii")
        directory = _stage_removal_original(tree, stack, slot, copy, name, remove=remove)
        with _open_target_at(directory, _STAGED_ORIGINAL) as original:
            observed = _require_owned(original.fileno(), directory=False)
            if _inode(observed) == copy.original.signature[:2]:
                if not remove:
                    raise ValueError(IDENTITY_MISMATCH)
                _replace_staged_original(tree, directory, original, copy, witness)
        with _open_target_at(directory, _STAGED_ORIGINAL) as receipt:
            _require_owned(receipt.fileno(), directory=False)
            if receipt.read(len(witness) + 1) != witness:
                raise ValueError(IDENTITY_MISMATCH)
        tree.recheck()
        _require_contents(slot, name)
        _require_contents(directory, _STAGED_ORIGINAL)


def _storage_key(path: Path) -> str:
    return unicodedata.normalize("NFC", str(path)).casefold()


def _registered_file_identities(
    root: Path, owner: str, paths: set[str],
) -> tuple[set[str], set[_IDENTITY]]:
    """Check retained aliases through the writer and configured ordinary readers."""
    backend = get_storage_backend()
    if not isinstance(backend, FileSystemStorage):
        raise ValueError(UNQUALIFIED)
    roots = {root, backend.base_path, DatabasePaths.resolve_user_base_directory(owner)}
    registered_paths, registered_inodes = set(), set()
    for base in roots:
        for relative in paths:
            resolved = (base / relative).resolve()
            if not resolved.is_relative_to(base):
                raise ValueError(UNQUALIFIED)
            registered_paths.add(_storage_key(resolved))
            try:
                registered_inodes.add(_inode(resolved.stat()))
            except FileNotFoundError:
                continue
    return registered_paths, registered_inodes


@contextmanager
def _hydration_writer(
    owner: str, copies: tuple[HydrationMediaCopy, ...],
) -> Iterator[tuple[MediaDatabase, sqlite3.Connection, Callable[[], None]]]:
    """Bind the writer to the original qualified SQLite catalog."""
    try:
        _require_supported_root()
        with _existing_media_database(owner) as (db, database, recheck), db.transaction() as conn:
            _require_database_handle(conn, database, recheck)
            catalog = hydration_media_catalog(conn)
            if any(copy.database != database or copy.catalog_digest != catalog for copy in copies):
                raise ValueError(IDENTITY_MISMATCH)
            yield db, conn, recheck
            recheck()
    except (NativeStorageUnavailable, SyncBlobStoreError, OSError) as exc:
        raise ValueError(IDENTITY_MISMATCH) from exc
    except (DatabaseError, sqlite3.Error) as exc:
        raise ValueError(UNQUALIFIED) from exc


def _verify_retained_original(root: Path, owner: str, copy: HydrationMediaCopy) -> None:
    """Verify that the recorded library file is still present under the pinned root."""
    with ExitStack() as stack:
        tree = _PinnedTree(stack, root)
        _qualified_filesystem(root, tree.parent)
        slot, directories = _storage_slot(tree, owner, copy.media_id)
        if directories != copy.original.directories:
            raise ValueError(IDENTITY_MISMATCH)
        with _open_target_at(slot, copy.original.name) as original:
            if _signature(_require_owned(original.fileno(), directory=False)) != copy.original.signature:
                raise ValueError(IDENTITY_MISMATCH)
            tree.recheck()
            if _signature(os.stat(copy.original.name, dir_fd=slot, follow_symlinks=False)) != copy.original.signature:
                raise ValueError(IDENTITY_MISMATCH)


def _has_library_alias(conn: sqlite3.Connection, root: Path, owner: str, copy: HydrationMediaCopy) -> bool:
    """Require the ordinary library reader to resolve the observed original path."""
    backend = get_storage_backend()
    return (
        isinstance(backend, FileSystemStorage)
        and backend.base_path == root == configured_hydration_media_root()
        and hydration_media_has_library_alias(
            conn, owner=owner, media_id=copy.media_id, storage_path=copy.storage_path(owner),
            file_size=copy.original.signature[2],
        )
    )


def prepare_hydration_metadata(
    owner: str, copies: tuple[HydrationMediaCopy, ...], *, planned: dict[str, RetainedHydrationMetadataProof],
) -> dict[str, RetainedHydrationMetadataProof]:
    """Compute content-free expected changes for qualified retained originals."""
    root = configured_hydration_media_root()
    prepared = {}
    with (
        guard_hydration_embeddings(owner, tuple(copy.media_id for copy in copies)) as audit,
        _hydration_writer(owner, copies) as (_, conn, _),
    ):
        for copy in copies:
            media_uuid = copy.identities[0]
            if media_uuid in planned:
                continue
            if not hydration_media_is_retained(conn, media_id=copy.media_id, identities=copy.identities):
                proof = prepare_detached_hydration_metadata(
                    conn, owner=owner, media_id=copy.media_id, identities=copy.identities,
                    creation_digest=copy.history_digest,
                )
                if proof is not None:
                    prepared[media_uuid] = proof
                continue
            embedding = None
            if hydration_media_has_ready_embeddings(conn, owner=owner, media_id=copy.media_id, uuid=media_uuid):
                try:
                    embedding = audit.projection_digest(copy.media_id)
                except ChromaStorageError:
                    continue
            elif audit.has_media_projection(copy.media_id):
                continue
            if proof := _prepare_metadata(conn, root, owner, copy, embedding=embedding):
                prepared[media_uuid] = proof
    return prepared


def _prepare_metadata(
    conn: sqlite3.Connection, root: Path, owner: str, copy: HydrationMediaCopy, *, embedding: str | None = None,
) -> RetainedHydrationMetadataProof | None:
    proof = prepare_retained_hydration_metadata(
        conn, owner=owner, media_id=copy.media_id, identities=copy.identities,
        storage_path=copy.storage_path(owner), creation_digest=copy.history_digest, embedding=embedding,
    )
    if proof is not None:
        try:
            _verify_retained_original(root, owner, copy)
        except _CAPTURE_ERRORS:
            return None
    return proof


_HydrationInventory = tuple[tuple[HydrationMediaCopy, ...], dict[str, RetainedHydrationMetadataProof]]


@dataclass(frozen=True)
class HydrationMediaSettlement:
    """Prepared catalog evidence and actions under the acquired storage guards."""

    embedding_updates: dict[str, str]
    finish: Callable[[], None]
    recheck: Callable[[], None]


def settle_hydration_media(
    owner: str, copies: tuple[HydrationMediaCopy, ...], *,
    metadata_proofs: dict[str, RetainedHydrationMetadataProof] | None = None, verify: bool = False,
) -> None:
    """Verify the original library files and settle the exact local copies."""
    with _hydration_media_settlement(owner, ((copies, metadata_proofs or {}),), verify=verify) as settlement:
        settlement.finish()


@contextmanager
def guard_verified_hydration_media(
    owner: str, inventories: tuple[_HydrationInventory, ...], *, clean_chroma: bool,
) -> Iterator[HydrationMediaSettlement]:
    """Hold the qualified storage scopes through the caller's local transition."""
    with _hydration_media_settlement(owner, inventories, verify=True, clean_chroma=clean_chroma) as settlement:
        yield settlement


@contextmanager
def _hydration_media_settlement(
    owner: str, inventories: tuple[_HydrationInventory, ...], *, verify: bool, clean_chroma: bool = False,
) -> Iterator[HydrationMediaSettlement]:
    root = configured_hydration_media_root()
    retained = False
    all_copies = tuple(copy for copies, _ in inventories for copy in copies)
    provenance = {value for _, proofs in inventories for proof in proofs.values() for value in proof.provenance}
    embedding_updates: dict[str, str] = {}
    expected_projections: dict[int, str] = {}
    retained_aliases: list[HydrationMediaCopy] = []
    with (
        guard_hydration_embeddings(owner, tuple(copy.media_id for copy in all_copies)) as audit,
        _hydration_writer(owner, all_copies) as (db, conn, recheck_media),
    ):
        recheck_embeddings = audit.recheck

        def recheck_stores() -> None:
            recheck_media()
            recheck_embeddings()

        def recheck() -> None:
            recheck_stores()
            for copy in retained_aliases:
                if (
                    not _has_library_alias(conn, root, owner, copy)
                    or hydration_media_is_retained(conn, media_id=copy.media_id, identities=copy.identities)
                ):
                    raise ValueError(RETAINED)
                _verify_retained_original(root, owner, copy)

        paths, inodes = _registered_file_identities(root, owner, hydration_media_references(db, conn))
        for copies, proofs in inventories:
            for copy in copies:
                proof = proofs.get(copy.identities[0])
                exists = hydration_media_is_retained(conn, media_id=copy.media_id, identities=copy.identities)
                if proof is not None and proof.embedding is not None:
                    if not exists:
                        raise ValueError(RETAINED)
                    current, projected = audit.projection_digests(copy.media_id, provenance if clean_chroma else None)
                    expected = proof.embedding_after or proof.embedding
                    if current != expected and (
                        not clean_chroma or current != proof.embedding or projected != expected
                    ):
                        raise ValueError(RETAINED)
                    if clean_chroma and current != projected:
                        if proof.embedding_after is None:
                            embedding_updates[copy.identities[0]] = projected
                        elif projected != expected:
                            raise ValueError(RETAINED)
                    expected_projections[copy.media_id] = projected
                elif audit.has_media_projection(copy.media_id):
                    retained = True
                    continue
                if (proof is None and audit.snapshot is not None) or (
                    exists and proof is not None and proof.detached
                ):
                    retained = True
                    continue
                if exists and proof is not None:
                    _verify_retained_original(root, owner, copy)
                    settle_retained_hydration_metadata(
                        db, conn, owner=owner, media_id=copy.media_id, identities=copy.identities,
                        storage_path=copy.storage_path(owner), creation_digest=copy.history_digest,
                        proof=proof, verify=verify,
                    )
                    _verify_retained_original(root, owner, copy)
                    continue
                shared = (
                    _storage_key(root / copy.storage_path(owner)) in paths or copy.original.signature[:2] in inodes
                )
                if exists or (
                    shared and (proof is None or not proof.detached or not _has_library_alias(conn, root, owner, copy))
                ):
                    retained = True
                    continue
                entries = hydration_history_for_retirement(
                    conn, owner=owner, media_id=copy.media_id, identities=copy.identities,
                    creation_digest=copy.history_digest, verify=verify, retained_metadata=proof,
                )
                recheck_stores()
                if shared:
                    _verify_retained_original(root, owner, copy)
                    retained_aliases.append(copy)
                else:
                    _settle_original(root, owner, copy, remove=bool(entries))
                if entries:
                    retire_hydration_history(conn, entries)
        if verify and retained:
            raise ValueError(RETAINED)
        if verify and provenance:
            verify_hydration_metadata_provenance(conn, provenance)

        def finish() -> None:
            nonlocal recheck_embeddings
            if not verify:
                return
            if embedding_updates:
                raise ValueError(UNQUALIFIED)
            if clean_chroma and audit.settle_provenance(provenance):
                for media_id, projected in expected_projections.items():
                    if audit.projection_digest(media_id) != projected:
                        raise ValueError(RETAINED)
            recheck_embeddings = audit.verify_provenance(provenance)

        recheck()
        yield HydrationMediaSettlement(embedding_updates, finish, recheck)
    # Commit verified sibling removals before leaving the job pending on retained copies.
    if retained:
        raise ValueError(RETAINED)
