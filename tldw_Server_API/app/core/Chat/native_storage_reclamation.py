"""Verify and remove only the recorded bytes of a sealed native candidate."""

from __future__ import annotations

import errno
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeStorageAuthority
from tldw_Server_API.app.core.Sync.v2.blob_store import _open_target_at
from tldw_Server_API.app.core.Sync_Contracts.blob_keys import namespace_storage_key

from .native_storage_candidate import (
    _MAX_RECEIPT_BYTES,
    _RECEIPT_NAME,
    _check_candidate_storage,
    _flush,
    _open_sealed_native_candidate,
    _require_candidate_ids,
    _SealedCandidate,
)
from .native_storage_provisioning import _IDENTITY_MISMATCH, _UNAVAILABLE, _identity, _require_contents
from .native_storage_publication import (
    _PUBLICATION_RECEIPT,
    _SCRATCH,
    _payload_size,
    _Publication,
    _read_publication,
    _verify_exact_payload,
    _write_at,
)

_REMOVAL_RECEIPT = ".native-removal.json"


@dataclass(frozen=True, slots=True)
class _PayloadTarget:
    """Keep the original open inode through its intentional unlink."""

    fd: int
    parent: int
    name: str
    location: str
    observed: os.stat_result

    def recheck(self, record: _Publication) -> None:
        """Require the named inode and observed contents to remain unchanged."""
        size = _payload_size(self.fd, self.parent, self.name, record)
        current = os.fstat(self.fd)
        if (
            size != self.observed.st_size
            or current.st_ctime_ns != self.observed.st_ctime_ns
            or current.st_mtime_ns != self.observed.st_mtime_ns
        ):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


@dataclass(frozen=True, slots=True)
class _RemovalIntent:
    """The original removal receipt and its exact canonical contents."""

    fd: int
    body: bytes

    def recheck(self, device: int) -> None:
        """Check that the pinned receipt still contains the original proof."""
        _identity(self.fd, device, directory=False)
        if os.pread(self.fd, len(self.body) + 1, 0) != self.body:
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _find_payload(
    files: ExitStack, layout: _SealedCandidate, record: _Publication, expected_hash: str,
) -> _PayloadTarget | None:
    """Verify the recorded inode as either a bounded scratch or a complete final."""
    for location, parent, name in (
        ("final", layout.namespace, record.final_name),
        ("scratch", layout.upload, _SCRATCH),
    ):
        try:
            fd = files.enter_context(_open_target_at(parent, name)).fileno()
        except FileNotFoundError:
            continue
        target = _PayloadTarget(fd, parent, name, location, os.fstat(fd))
        size = _payload_size(fd, parent, name, record)
        if size > record.size or (location == "final" and size != record.size):
            raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
        if size == record.size:
            _verify_exact_payload(fd, parent, name, record, expected_hash)
        target.recheck(record)
        return target
    return None


def _intent_body(
    fd: int, device: int, proof: dict[str, Any], publication_receipt: tuple[int, int] | None, location: str,
) -> bytes:
    """Bind the removal intent to its original inode and publication receipt."""
    return execution_json({
        "proof": proof,
        "receipt_identity": _identity(fd, device, directory=False),
        "publication_receipt_identity": publication_receipt,
        "location": location,
    }).encode("utf-8")


def _read_removal_intent(
    layout: _SealedCandidate, device: int, proof: dict[str, Any],
    publication_receipt: tuple[int, int] | None, locations: tuple[str, ...],
) -> _RemovalIntent | None:
    """Read an existing receipt without accepting replacement or malformed evidence."""
    try:
        fd = layout.tree.open_file(layout.upload, _REMOVAL_RECEIPT).fileno()
    except FileNotFoundError:
        return None
    return _verify_removal_intent(fd, device, proof, publication_receipt, locations)


def _verify_removal_intent(
    fd: int, device: int, proof: dict[str, Any],
    publication_receipt: tuple[int, int] | None, locations: tuple[str, ...],
) -> _RemovalIntent:
    """Match the original inode-bound receipt on its open descriptor."""
    body = os.pread(fd, _MAX_RECEIPT_BYTES + 1, 0)
    for location in locations:
        if body == _intent_body(fd, device, proof, publication_receipt, location):
            return _RemovalIntent(fd, body)
    raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


def _check_removal_layout(
    layout: _SealedCandidate, device: int, record: _Publication | None, target: _PayloadTarget | None,
    intent: _RemovalIntent | None,
) -> None:
    """Require exactly the original receipts and the expected payload presence."""
    upload_names = [_RECEIPT_NAME]
    namespace_names = []
    if record is not None:
        record.check_receipt()
        upload_names.append(_PUBLICATION_RECEIPT)
    if intent is not None:
        intent.recheck(device)
        upload_names.append(_REMOVAL_RECEIPT)
    if target is not None:
        names = upload_names if target.location == "scratch" else namespace_names
        names.append(target.name)
    _require_contents(layout.upload, *upload_names)
    _require_contents(layout.namespace, *namespace_names)
    layout.check_seal()


def _unlink_payload(target: _PayloadTarget, record: _Publication) -> None:
    """Unlink the verified name and observe that its original inode has no links."""
    target.recheck(record)
    try:
        os.unlink(target.name, dir_fd=target.parent)
    except OSError as exc:
        code = _IDENTITY_MISMATCH if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR) else _UNAVAILABLE
        raise NativeStorageUnavailable(code) from None
    if os.fstat(target.fd).st_nlink != 0:
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)


@contextmanager
def reclaim_sealed_native_candidate(
    authority: NativeStorageAuthority, *, client_id: str, candidate_id: str, namespace_id: str,
    upload_id: str, transfer_digest: str, storage_key: str, expected_size: int, expected_hash: str,
    on_mismatch: Callable[[], None], read_recorded: Callable[[], tuple[str, str | None, str | None]],
    admit: Callable[[], None],
) -> Iterator[str]:
    """Prove removal under the original guard and retain it through the caller's CAS."""
    _require_candidate_ids(authority, client_id, candidate_id, namespace_id, upload_id, transfer_digest)
    if (
        type(expected_size) is not int or not 0 <= expected_size < 2**63
        or type(expected_hash) is not str or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
        or storage_key != namespace_storage_key(namespace_id, "sha256:" + expected_hash)
    ):
        raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

    with _open_sealed_native_candidate(
        authority, client_id=client_id, candidate_id=candidate_id, namespace_id=namespace_id,
        upload_id=upload_id, transfer_digest=transfer_digest, on_mismatch=on_mismatch, read_recorded=read_recorded,
    ) as (layout, (_, prepared, removed)), ExitStack() as files:
        device = authority.root_device
        admit()
        with _check_candidate_storage(on_mismatch):
            layout.check_seal()
            record = _read_publication(
                layout.tree, layout.upload, namespace_id=namespace_id, device=device,
                transfer_digest=transfer_digest, registration_digest=layout.registration_digest,
            )
            if record is not None and (record.size != expected_size or record.storage_key != storage_key):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            if prepared is not None and (record is None or prepared != record.proof):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

            target = _find_payload(files, layout, record, expected_hash) if record is not None else None
            if prepared is not None and target is not None and target.location != "final":
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            proof = {
                "version": 1,
                "transfer_digest": transfer_digest,
                "physical_registration_digest": layout.registration_digest,
                "publication_proof": None if record is None else json.loads(record.proof),
            }
            proof_json = execution_json(proof)
            if removed is not None and (removed != proof_json or target is not None):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)

            publication_receipt = None if record is None else _identity(record.receipt, device, directory=False)
            if target is not None:
                locations = (target.location,)
            elif record is None:
                locations = ("empty",)
            else:
                locations = ("final",) if prepared is not None else ("final", "scratch")
            intent = _read_removal_intent(layout, device, proof, publication_receipt, locations)
            _check_removal_layout(layout, device, record, target, intent)
            if intent is None and (removed is not None or (record is not None and target is None)):
                raise NativeStorageUnavailable(_IDENTITY_MISMATCH)
            # The publisher may have stopped before flushing its receipt or final name.
            if record is not None:
                _flush(record.receipt)
            if target is not None:
                _flush(target.parent)
            if intent is None:
                fd = layout.tree.create_file(layout.upload, _REMOVAL_RECEIPT)
                intent = _RemovalIntent(fd, _intent_body(fd, device, proof, publication_receipt, locations[0]))
                _write_at(fd, intent.body, 0)
            _flush(intent.fd)
            _flush(layout.upload)

        if target is not None:
            admit()
        with _check_candidate_storage(on_mismatch):
            _check_removal_layout(layout, device, record, target, intent)
            if target is not None and record is not None:
                _unlink_payload(target, record)
            directories = layout.directories
            for directory in (
                layout.namespace, layout.upload, directories["blobs/v2"], directories["blobs"],
                directories["_uploads"], directories[""],
            ):
                _flush(directory)
            _check_removal_layout(layout, device, record, None, intent)
        yield proof_json
        with _check_candidate_storage(on_mismatch):
            _check_removal_layout(layout, device, record, None, intent)
