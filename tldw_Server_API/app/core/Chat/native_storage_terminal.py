"""Retire verified registration metadata under a content-free native terminal."""

from __future__ import annotations

import errno
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeChatAssetStore
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity
from tldw_Server_API.app.core.Storage.native_storage_authority import (
    NativeStorageAuthority,
    native_authority_snapshot_digest,
)
from tldw_Server_API.app.core.Sync.v2.blob_store import (
    _MissingBlobDirectoryError,
    _open_directory_chain,
    _open_target_at,
)
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import namespace_storage_key

from .native_asset_terminals import (
    _ANCHOR_LIMIT,
    _ANCHOR_PATH,
    _Inode,
    _inode_pair,
    _parse_registered_anchor,
    _registered_anchor_bytes,
    _RegisteredAnchor,
    _RetiredIdentities,
)
from .native_storage_candidate import (
    _RECEIPT_NAME,
    _check_candidate_storage,
    _flush,
    _GuardedCandidate,
    _open_existing_native_candidate_guard,
    _require_candidate_ids,
    _require_registration_receipt,
)
from .native_storage_provisioning import _IDENTITY_MISMATCH, _UNAVAILABLE, _identity, _require_contents
from .native_storage_publication import _PUBLICATION_RECEIPT, _publication, _rename_exclusive_at, _write_at
from .native_storage_reclamation import _REMOVAL_RECEIPT, _verify_removal_intent


@dataclass(frozen=True, slots=True)
class _RemovalEvidence:
    """The detached discarded transfer needed while any old metadata still exists."""

    seal: bytes
    guard: _Inode
    upload: _Inode
    namespace: _Inode
    registration: _Inode
    transfer_digest: str
    registration_digest: str
    storage_key: str
    size: int
    removal: dict[str, Any]
    prepared: bool


def _removal_evidence(
    authority: NativeStorageAuthority, identity: ErasedAssetIdentity, original: _GuardedCandidate,
    transfer: dict[str, Any],
) -> _RemovalEvidence:
    """Require the exact canonical seal and completed removal evidence."""
    try:
        transfer_digest = transfer["transfer_digest"]
        _require_candidate_ids(
            authority, identity.client_id, identity.candidate_id, identity.namespace_id, identity.upload_id, transfer_digest,
        )
        seal = transfer["physical_registration_json"]
        registration_digest = NativeChatAssetStore._physical_registration_digest(seal)
        if transfer["physical_registration_digest"] != registration_digest:
            raise ValueError
        size, key, digest = transfer["expected_size_bytes"], transfer["storage_key"], transfer["expected_hash"]
        if (
            transfer["state"] != "discarded" or type(size) is not int or not 0 <= size < 2**63
            or type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or key != namespace_storage_key(identity.namespace_id, "sha256:" + digest)
        ):
            raise ValueError
        guard_path = f"_locks/native-candidates/{original.name}"
        upload_path = f"_uploads/{identity.upload_id}"
        namespace_path = f"blobs/v2/{identity.namespace_id}"
        registration_path = f"{upload_path}/{_RECEIPT_NAME}"
        recorded = json.loads(seal)["entries"]
        entries = {
            name: _inode_pair(recorded[name]) for name in (guard_path, upload_path, namespace_path, registration_path)
        }
        if (
            entries[guard_path] != original.check_guard()
            or any(device != original.device for device, _ in entries.values())
            or seal != execution_json({
                "version": 1, "authority_snapshot_digest": native_authority_snapshot_digest(authority),
                "transfer_digest": transfer_digest, "entries": entries,
            })
        ):
            raise ValueError
        removed = transfer["removal_proof_json"]
        NativeChatAssetStore._require_registered_removal_proof(removed, transfer, original.device)
        return _RemovalEvidence(
            seal.encode("utf-8"), entries[guard_path], entries[upload_path], entries[namespace_path],
            entries[registration_path], transfer_digest, registration_digest, key, size,
            json.loads(removed), transfer["prepared_proof_json"] is not None,
        )
    except (TypeError, ValueError, KeyError, RecursionError):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None


@dataclass(frozen=True, slots=True)
class _NamedEntry:
    """Hold an original, removable name independently of the permanent pinned tree."""

    parent: int
    name: str
    fd: int
    identity: _Inode
    directory: bool

    def recheck(self) -> None:
        named = os.stat(self.name, dir_fd=self.parent, follow_symlinks=False)
        if (
            (named.st_dev, named.st_ino) != self.identity
            or _identity(self.fd, self.identity[0], directory=self.directory) != self.identity
        ):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

    def remove(self) -> None:
        """Remove only the verified name from its pinned parent."""
        self.recheck()
        if self.directory:
            _require_contents(self.fd)
        try:
            if self.directory:
                os.rmdir(self.name, dir_fd=self.parent)
            else:
                os.unlink(self.name, dir_fd=self.parent)
        except OSError as exc:
            code = _IDENTITY_MISMATCH if exc.errno in (
                errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.ENOTEMPTY,
            ) else _UNAVAILABLE
            raise NativeStorageUnavailable(code) from None
        if not self.directory and os.fstat(self.fd).st_nlink != 0:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _open_entry(
    files: ExitStack, parent: int, name: str, device: int, *, directory: bool,
    expected: _Inode | None, required: bool,
) -> _NamedEntry | None:
    """Open a known metadata name without following links or creating anything."""
    try:
        if directory:
            fd = files.enter_context(_open_directory_chain(parent, (name,), create=False))
        else:
            fd = files.enter_context(_open_target_at(parent, name)).fileno()
    except (FileNotFoundError, _MissingBlobDirectoryError):
        if required:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH) from None
        return None
    entry = _NamedEntry(parent, name, fd, _identity(fd, device, directory=directory), directory)
    if expected is not None and entry.identity != expected:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    entry.recheck()
    return entry


@dataclass(frozen=True, slots=True)
class _Retirement:
    """An exact snapshot of the remaining removable metadata."""

    retired: _RetiredIdentities
    upload: _NamedEntry | None
    namespace: _NamedEntry | None
    receipts: tuple[_NamedEntry, ...]

    def remove(self) -> None:
        for receipt in self.receipts:
            if self.upload is not None:
                self.upload.recheck()
            receipt.remove()
        if self.upload is not None:
            _flush(self.upload.fd)
            self.upload.remove()
        if self.namespace is not None:
            self.namespace.remove()


def _require_retired_bindings(evidence: _RemovalEvidence, retired: _RetiredIdentities) -> None:
    """Verify the anchor bindings that the original seal and removal proof still prove."""
    if (
        (retired.upload, retired.namespace, retired.registration) != (
            evidence.upload, evidence.namespace, evidence.registration,
        )
        or (retired.publication is None) != (evidence.removal["publication_proof"] is None)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _inspect_retirement(
    files: ExitStack, original: _GuardedCandidate, identity: ErasedAssetIdentity, evidence: _RemovalEvidence,
    retired: _RetiredIdentities | None,
) -> _Retirement:
    """Require exact remaining receipts and prove payload absence before removing metadata."""
    if retired is not None:
        _require_retired_bindings(evidence, retired)
    device = original.device
    publication_proof = evidence.removal["publication_proof"]
    required = retired is None
    directories = original.directories
    upload = _open_entry(
        files, directories["_uploads"], identity.upload_id, device,
        directory=True, expected=evidence.upload, required=required,
    )
    namespace = _open_entry(
        files, directories["blobs/v2"], identity.namespace_id, device,
        directory=True, expected=evidence.namespace, required=required,
    )
    if namespace is not None:
        _require_contents(namespace.fd)
    if upload is None:
        if retired is None:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        return _Retirement(retired, None, namespace, ())

    registration = _open_entry(
        files, upload.fd, _RECEIPT_NAME, device, directory=False, expected=evidence.registration, required=required,
    )
    if registration is not None:
        _require_registration_receipt(original.guard, registration.fd, evidence.seal)
    publication = None
    publication_identity = None if retired is None else retired.publication
    locations = ("empty",)
    if publication_proof is not None:
        publication = _open_entry(
            files, upload.fd, _PUBLICATION_RECEIPT, device,
            directory=False, expected=publication_identity, required=required,
        )
        if publication is not None:
            publication_identity = publication.identity
            original_publication = _publication(
                publication.fd, (device, publication_proof["inode"]), evidence.size, evidence.storage_key,
                evidence.transfer_digest, evidence.registration_digest,
            )
            original_publication.check_receipt()
        locations = ("final",) if evidence.prepared else ("final", "scratch")
    removal = _open_entry(
        files, upload.fd, _REMOVAL_RECEIPT, device,
        directory=False, expected=None if retired is None else retired.removal, required=required,
    )
    if removal is not None:
        _verify_removal_intent(removal.fd, device, evidence.removal, publication_identity, locations)
    receipts = tuple(entry for entry in (registration, publication, removal) if entry is not None)
    _require_contents(upload.fd, *(entry.name for entry in receipts))
    if retired is None:
        if removal is None:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        retired = _RetiredIdentities(
            evidence.upload, evidence.namespace, evidence.registration, publication_identity, removal.identity,
        )
    return _Retirement(retired, upload, namespace, receipts)


@dataclass(frozen=True, slots=True)
class _TerminalFile:
    """Pinned canonical terminal and its parent directory from the enrolled tree."""

    directory: int
    fd: int
    evidence: _RegisteredAnchor
    body: bytes

    def recheck(self, original: _GuardedCandidate) -> None:
        if (
            original.check_guard() != self.evidence.guard_identity
            or _identity(self.fd, original.device, directory=False) != self.evidence.anchor_identity
            or _identity(self.directory, original.device, directory=True) != self.evidence.directory_identity
            or os.pread(self.fd, len(self.body) + 1, 0) != self.body
        ):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        _require_name_absent(self.directory, self.evidence.identity.namespace_id + ".json.tmp")


def _terminal_directory(original: _GuardedCandidate, *, create: bool = False) -> int | None:
    parent = original.directories[_ANCHOR_PATH[0]]
    name = _ANCHOR_PATH[1]
    try:
        directory = original.tree.directory(parent, name)
    except _MissingBlobDirectoryError:
        if not create:
            return None
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
        except OSError:
            raise NativeStorageUnavailable(_UNAVAILABLE) from None
        directory = original.tree.directory(parent, name)
    _identity(directory, original.device, directory=True)
    return directory


def _read_terminal(
    original: _GuardedCandidate, identity: ErasedAssetIdentity, directory: int | None,
) -> _TerminalFile | None:
    if directory is None:
        return None
    try:
        fd = original.tree.open_file(directory, identity.namespace_id + ".json").fileno()
    except FileNotFoundError:
        return None
    body = os.pread(fd, _ANCHOR_LIMIT + 1, 0)
    evidence = _parse_registered_anchor(
        body, identity.namespace_id, inode=_identity(fd, original.device, directory=False),
        directory=_identity(directory, original.device, directory=True),
    )
    if evidence.identity != identity:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    terminal = _TerminalFile(directory, fd, evidence, body)
    terminal.recheck(original)
    return terminal


def _write_terminal(
    original: _GuardedCandidate, identity: ErasedAssetIdentity, directory: int | None, retired: _RetiredIdentities,
) -> _TerminalFile:
    """Publish an fsynced, inode-bound staging receipt without replacing a terminal."""
    guard = original.check_guard()
    max_pair = original.device, 2**64 - 1
    evidence = _RegisteredAnchor(identity, guard, max_pair, max_pair, retired)
    if len(_registered_anchor_bytes(evidence)) > _ANCHOR_LIMIT:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    dirs = original.directories
    for pinned in (original.guard, dirs["_locks/native-candidates"], dirs["_locks"], dirs[""]):
        _flush(pinned)
    if directory is None:
        directory = _terminal_directory(original, create=True)
        if directory is None:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    name = identity.namespace_id + ".json"
    scratch = name + ".tmp"
    with ExitStack() as files:
        stage = _open_entry(
            files, directory, scratch, original.device, directory=False, expected=None, required=False,
        )
        fresh = stage is None
        if stage is None:
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(scratch, flags, 0o600, dir_fd=directory)
            files.callback(os.close, fd)
            stage = _NamedEntry(directory, scratch, fd, _identity(fd, original.device, directory=False), False)
        evidence = replace(
            evidence, anchor_identity=stage.identity,
            directory_identity=_identity(directory, original.device, directory=True),
        )
        body = _registered_anchor_bytes(evidence)
        stage.recheck()
        if fresh:
            try:
                _write_at(stage.fd, body, 0)
                _flush(stage.fd)
            except NativeStorageUnavailable:
                original.check_guard()
                stage.remove()
                _flush(directory)
                raise
        if os.pread(stage.fd, len(body) + 1, 0) != body:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        if not fresh:
            _flush(stage.fd)
        original.check_guard()
        if _identity(directory, original.device, directory=True) != evidence.directory_identity:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        stage.recheck()
        _rename_exclusive_at(directory, scratch, directory, name)
    terminal = _read_terminal(original, identity, directory)
    if terminal is None or terminal.body != body:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    return terminal


def _require_name_absent(parent: int, name: str) -> None:
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _require_absent(original: _GuardedCandidate, identity: ErasedAssetIdentity, terminal: _TerminalFile) -> None:
    for parent, leaf in (("_uploads", identity.upload_id), ("blobs/v2", identity.namespace_id)):
        _require_name_absent(original.directories[parent], leaf)
    terminal.recheck(original)


@contextmanager
def _guard_terminal(
    authority: NativeStorageAuthority, identity: ErasedAssetIdentity, on_mismatch: Callable[[], None],
) -> Iterator[_GuardedCandidate]:
    if (
        not isinstance(authority, NativeStorageAuthority) or not isinstance(identity, ErasedAssetIdentity)
        or (identity.authority_id, identity.root_generation, identity.host_id, identity.user_pool_id)
        != (authority.authority_id, authority.root_generation, authority.host_id, authority.user_pool_id)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
    with _open_existing_native_candidate_guard(
        authority, client_id=identity.client_id, candidate_id=identity.candidate_id,
        namespace_id=identity.namespace_id, upload_id=identity.upload_id, on_mismatch=on_mismatch,
    ) as original:
        yield original


@contextmanager
def erase_registered_native_candidate_metadata(
    authority: NativeStorageAuthority, identity: ErasedAssetIdentity, *,
    read_recorded: Callable[[], dict[str, Any] | None], admit: Callable[[], None],
    on_mismatch: Callable[[], None], require_terminal: bool = False,
) -> Iterator[bytes]:
    """Retire receipt-bound metadata and yield canonical terminal bytes under the original guard."""
    with _guard_terminal(authority, identity, on_mismatch) as original:
        transfer = read_recorded()
        admit()
        evidence = None
        with _check_candidate_storage(on_mismatch):
            directory = _terminal_directory(original)
            terminal = _read_terminal(original, identity, directory)
            if require_terminal or transfer is None:
                if terminal is None:
                    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
                if transfer is not None:
                    retained = _removal_evidence(authority, identity, original, transfer)
                    _require_retired_bindings(retained, terminal.evidence.retired)
                _require_absent(original, identity, terminal)
            else:
                evidence = _removal_evidence(authority, identity, original, transfer)
                if terminal is None:
                    with ExitStack() as files:
                        before = _inspect_retirement(files, original, identity, evidence, retired=None)
                        terminal = _write_terminal(original, identity, directory, before.retired)
            dirs = original.directories
            for fd in (terminal.fd, terminal.directory, dirs[".native"], dirs[""]):
                _flush(fd)
            terminal.recheck(original)
        if evidence is not None:
            admit()
            with _check_candidate_storage(on_mismatch), ExitStack() as files:
                terminal.recheck(original)
                remaining = _inspect_retirement(files, original, identity, evidence, terminal.evidence.retired)
                remaining.remove()
        with _check_candidate_storage(on_mismatch):
            for parent in ("_uploads", "blobs/v2", "blobs", ""):
                _flush(dirs[parent])
            _require_absent(original, identity, terminal)
        yield terminal.body
        with _check_candidate_storage(on_mismatch):
            _require_absent(original, identity, terminal)


def verify_registered_erased_asset(authority: NativeStorageAuthority, identity: ErasedAssetIdentity) -> str:
    """Read exact content-free evidence for a fully retired candidate under its original guard."""
    def ignore_mismatch() -> None:
        pass

    with _guard_terminal(authority, identity, ignore_mismatch) as original:
        with _check_candidate_storage(ignore_mismatch):
            terminal = _read_terminal(original, identity, _terminal_directory(original))
            if terminal is None:
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            _require_absent(original, identity, terminal)
            return terminal.body.decode("utf-8")
