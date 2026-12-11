"""Exercise registered terminal metadata retirement on original APFS inodes."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity
from tldw_Server_API.app.core.Sync.v2.blob_store import SyncBlobStoreError
from tldw_Server_API.tests.Chat.test_native_storage_candidate import _GUARD, _NAMESPACE, _RECEIPT, _UPLOAD
from tldw_Server_API.tests.Chat.test_native_storage_publication import (
    _HASH,
    _KEY,
    _MISMATCH,
    _PAYLOAD,
    _PUBLICATION,
    _SCRATCH,
    _UNAVAILABLE,
    _guard_is_locked,
    _publish,
)
from tldw_Server_API.tests.Chat.test_native_storage_publication import pytestmark as pytestmark
from tldw_Server_API.tests.Chat.test_native_storage_publication import sealed_root as sealed_root
from tldw_Server_API.tests.Chat.test_native_storage_reclamation import _REMOVAL, _reclaim

_ANCHOR = ".native/erased/" + "a" * 32 + ".json"
_STAGED_ANCHOR = _ANCHOR + ".tmp"
_ERASABLE = (_RECEIPT, _PUBLICATION, _REMOVAL, _UPLOAD, _NAMESPACE)


@pytest.fixture
def discarded(sealed_root):
    authority, seal = sealed_root
    identity = ErasedAssetIdentity(
        "1", "1" * 32, "candidate-A", 1, "candidate-A", authority.user_pool_id,
        (authority.user_pool_id,), authority.authority_id, authority.root_generation,
        authority.host_id, "a" * 32, "upload-1",
    )

    def detach(*, prepared=True):
        publication = None
        if prepared:
            with _publish(authority, seal) as publication:
                pass
        with _reclaim(authority, seal, publication) as removed:
            pass
        return authority, identity, {
            "state": "discarded",
            "transfer_digest": "b" * 64,
            "physical_registration_json": seal,
            "physical_registration_digest": hashlib.sha256(seal.encode()).hexdigest(),
            "prepared_proof_json": publication,
            "removal_proof_json": removed,
            "expected_hash": _HASH,
            "expected_size_bytes": len(_PAYLOAD),
            "storage_key": _KEY,
        }

    return detach


def _erase(authority, identity, transfer, **overrides):
    from tldw_Server_API.app.core.Chat.native_storage_terminal import erase_registered_native_candidate_metadata

    return erase_registered_native_candidate_metadata(authority, identity, **{
        "read_recorded": lambda: transfer,
        "admit": lambda: None,
        "on_mismatch": lambda: pytest.fail("unexpected physical mismatch"),
        **overrides,
    })


def _verify(authority, identity):
    from tldw_Server_API.app.core.Chat.native_storage_terminal import verify_registered_erased_asset

    return verify_registered_erased_asset(authority, identity)


@pytest.mark.parametrize("prepared", [False, True])
def test_metadata_retires_to_stable_content_free_terminal(discarded, monkeypatch, prepared):
    authority, identity, transfer = discarded(prepared=prepared)
    root = authority.root
    original_guard = (root / _GUARD).stat()
    extra = root / "_uploads" / "unrelated"
    extra.mkdir()
    (extra / "data").write_bytes(b"other candidate")

    def read_recorded():
        _guard_is_locked(authority)
        return transfer

    with _erase(authority, identity, transfer, read_recorded=read_recorded) as guarded_body:
        _guard_is_locked(authority)
        assert not (root / _UPLOAD).exists() and not (root / _NAMESPACE).exists()
        assert (extra / "data").read_bytes() == b"other candidate"
        assert guarded_body == (root / _ANCHOR).read_bytes()
    assert os.path.samestat(original_guard, (root / _GUARD).stat())
    anchor = root / _ANCHOR
    snapshot = anchor.stat().st_ino, anchor.read_text()
    assert json.loads(snapshot[1])["version"] == "native-erased-v2"
    for value in (_HASH, _KEY, transfer["transfer_digest"], transfer["physical_registration_digest"]):
        assert value not in snapshot[1]

    with _erase(authority, identity, None, require_terminal=True):
        pass
    with _erase(authority, identity, transfer):
        pass
    assert (anchor.stat().st_ino, anchor.read_text()) == snapshot

    def unexpected_mutation(*args, **kwargs):
        pytest.fail("read-only terminal verification attempted to mutate or flush")

    with monkeypatch.context() as patch:
        for operation in ("mkdir", "pwrite", "fsync", "unlink", "rmdir"):
            patch.setattr(os, operation, unexpected_mutation)
        assert _verify(authority, identity) == snapshot[1]


def test_durable_terminal_precedes_every_metadata_unlink(discarded, monkeypatch):
    authority, identity, transfer = discarded()
    root = authority.root
    anchor = root / _ANCHOR
    before = {name: (root / name).stat().st_ino for name in _ERASABLE}
    original_fsync = os.fsync

    def interrupt(fd):
        if anchor.exists() and os.path.samestat(os.fstat(fd), anchor.parent.stat()):
            raise OSError(errno.EIO, "lost terminal directory flush")
        original_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupt)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _erase(authority, identity, transfer):
                pytest.fail("lost marker durability was acknowledged")
    assert {name: (root / name).stat().st_ino for name in _ERASABLE} == before
    original_anchor = anchor.stat().st_ino, anchor.read_bytes()
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        _verify(authority, identity)
    with _erase(authority, identity, transfer):
        pass
    assert (anchor.stat().st_ino, anchor.read_bytes()) == original_anchor


def test_failed_terminal_write_keeps_public_name_absent_and_original_metadata(discarded, monkeypatch):
    authority, identity, transfer = discarded()
    root = authority.root
    anchor = root / _ANCHOR
    prior = {name: (root / name).stat().st_ino for name in _ERASABLE}
    original_write = os.pwrite

    def short_write(fd, data, offset):
        assert not anchor.exists(), "partial terminal became visible"
        original_write(fd, data[:19], offset)
        raise OSError(errno.EIO, "interrupted terminal write")

    with monkeypatch.context() as patch:
        patch.setattr(os, "pwrite", short_write)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _erase(authority, identity, transfer):
                pytest.fail("failed marker write acknowledged")
    assert not anchor.exists() and not (root / _STAGED_ANCHOR).exists()
    assert {name: (root / name).stat().st_ino for name in _ERASABLE} == prior
    with _erase(authority, identity, transfer):
        pass


def test_complete_staged_terminal_recovers_original_inode_after_lost_publish(discarded, monkeypatch):
    from tldw_Server_API.app.core.Chat import native_storage_terminal

    authority, identity, transfer = discarded()
    root = authority.root
    anchor = root / _ANCHOR
    scratch = root / _STAGED_ANCHOR

    def interrupt(*args):
        assert scratch.exists() and not anchor.exists()
        raise NativeStorageUnavailable(_UNAVAILABLE)

    with monkeypatch.context() as patch:
        patch.setattr(native_storage_terminal, "_rename_exclusive_at", interrupt, raising=False)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _erase(authority, identity, transfer):
                pytest.fail("interrupted marker publication acknowledged")
    original = scratch.stat().st_ino, scratch.read_bytes()
    assert (root / _REMOVAL).exists()
    with _erase(authority, identity, transfer):
        pass
    assert (anchor.stat().st_ino, anchor.read_bytes()) == original
    assert not scratch.exists()


def test_unqualified_staged_terminal_does_not_authorize_metadata_removal(discarded):
    authority, identity, transfer = discarded()
    root = authority.root
    scratch = root / _STAGED_ANCHOR
    scratch.parent.mkdir()
    scratch.write_bytes(b"unfinished")
    inode = scratch.stat().st_ino
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, on_mismatch=lambda: reports.append(True)):
            pytest.fail("unqualified staged marker accepted")
    assert reports == [True]
    assert not (root / _ANCHOR).exists()
    assert (scratch.stat().st_ino, scratch.read_bytes()) == (inode, b"unfinished")
    assert (root / _REMOVAL).exists()


def _interrupt_metadata(authority, identity, transfer, monkeypatch, stop):
    unlink = os.unlink
    rmdir = os.rmdir
    anchor = authority.root / _ANCHOR
    interrupted = []

    def cut(operation, name, *, dir_fd):
        assert anchor.exists()
        operation(name, dir_fd=dir_fd)
        if name == stop.rsplit("/", 1)[-1]:
            interrupted.append(name)
            raise OSError(errno.EIO, "lost metadata unlink acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", lambda name, *, dir_fd: cut(unlink, name, dir_fd=dir_fd))
        patch.setattr(os, "rmdir", lambda name, *, dir_fd: cut(rmdir, name, dir_fd=dir_fd))
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _erase(authority, identity, transfer):
                pytest.fail("interrupted metadata retirement was acknowledged")
    assert interrupted
    assert not (authority.root / stop).exists()
    return anchor


@pytest.mark.parametrize("stop", _ERASABLE)
def test_interrupted_metadata_removal_replays_using_the_same_anchor(discarded, monkeypatch, stop):
    authority, identity, transfer = discarded()
    anchor = _interrupt_metadata(authority, identity, transfer, monkeypatch, stop)
    original_anchor = anchor.stat().st_ino, anchor.read_bytes()
    with _erase(authority, identity, transfer):
        pass
    assert (anchor.stat().st_ino, anchor.read_bytes()) == original_anchor
    assert not (authority.root / _UPLOAD).exists()
    assert not (authority.root / _NAMESPACE).exists()


@pytest.mark.parametrize("missing", [_RECEIPT, _REMOVAL, _NAMESPACE])
def test_absence_without_a_terminal_does_not_replace_missing_reclamation_evidence(discarded, tmp_path, missing):
    authority, identity, transfer = discarded()
    displaced = tmp_path / "displaced"
    (authority.root / missing).rename(displaced)
    facts = displaced.stat()
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, on_mismatch=lambda: reports.append(True)):
            pytest.fail("missing evidence was converted into a terminal")
    assert reports == [True]
    assert os.path.samestat(displaced.stat(), facts)
    assert not (authority.root / _ANCHOR).exists()


@pytest.mark.parametrize("payload", [_KEY, _SCRATCH])
def test_metadata_retirement_never_removes_payload_bytes(discarded, payload):
    authority, identity, transfer = discarded()
    appeared = authority.root / payload
    appeared.write_bytes(_PAYLOAD)
    inode = appeared.stat().st_ino
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, on_mismatch=lambda: reports.append(True)):
            pytest.fail("metadata erasure accepted live payload")
    assert reports == [True]
    assert appeared.read_bytes() == _PAYLOAD and appeared.stat().st_ino == inode
    assert not (authority.root / _ANCHOR).exists()


def test_retry_rejects_replaced_metadata_even_with_unchanged_bytes(discarded, monkeypatch, tmp_path):
    authority, identity, transfer = discarded()
    anchor = _interrupt_metadata(authority, identity, transfer, monkeypatch, _RECEIPT)
    removal = authority.root / _REMOVAL
    original = tmp_path / "retained"
    removal.rename(original)
    removal.write_bytes(original.read_bytes())
    replacement = removal.stat().st_ino
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, on_mismatch=lambda: reports.append(True)):
            pytest.fail("replaced metadata retired")
    assert reports == [True]
    assert removal.stat().st_ino == replacement
    assert anchor.exists()


@pytest.mark.parametrize("has_transfer", [False, True])
def test_persisted_acknowledgement_requires_an_existing_terminal(discarded, has_transfer):
    authority, identity, transfer = discarded()
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(
            authority, identity, transfer if has_transfer else None, require_terminal=has_transfer,
            on_mismatch=lambda: reports.append(True),
        ):
            pytest.fail("an absent physical terminal was synthesized")
    assert reports == [True]
    assert (authority.root / _REMOVAL).exists()
    assert not (authority.root / _ANCHOR).exists()


def test_terminal_replay_with_persisted_ack_cannot_finish_a_partial_tree(discarded, monkeypatch):
    authority, identity, transfer = discarded()
    _interrupt_metadata(authority, identity, transfer, monkeypatch, _RECEIPT)
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, require_terminal=True, on_mismatch=lambda: reports.append(True)):
            pytest.fail("persisted ack was used to mutate incomplete metadata")
    assert reports == [True]
    assert (authority.root / _REMOVAL).exists()


def test_persisted_ack_checks_anchor_against_still_available_original_seal(discarded):
    authority, identity, transfer = discarded()
    with _erase(authority, identity, transfer):
        pass
    anchor = authority.root / _ANCHOR
    before = anchor.stat()
    value = json.loads(anchor.read_bytes())
    value["retired"]["namespace"][1] += 1000
    anchor.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))
    assert os.path.samestat(before, anchor.stat())
    reports = []

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, require_terminal=True, on_mismatch=lambda: reports.append(True)):
            pytest.fail("same-inode anchor drift disagreed with the retained seal")
    assert reports == [True]


@pytest.mark.parametrize("changed", ["anchor", "anchor-directory", "guard", "namespace"])
def test_qualified_terminal_refuses_replaced_inode_or_retired_path(discarded, tmp_path, changed):
    authority, identity, transfer = discarded()
    root = authority.root
    with _erase(authority, identity, transfer):
        pass
    terminal = root / _ANCHOR
    kept = tmp_path / "kept"
    if changed == "anchor-directory":
        terminal.parent.rename(kept)
        terminal.parent.mkdir()
        (kept / terminal.name).rename(terminal)
    elif changed == "anchor":
        terminal.rename(kept)
        terminal.write_bytes(kept.read_bytes())
    elif changed == "guard":
        guard = root / _GUARD
        guard.rename(kept)
        guard.touch(mode=0o600)
    else:
        (root / _NAMESPACE).mkdir()
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        _verify(authority, identity)


def test_legacy_anchor_reader_stays_compatible_and_registered_terminal_refuses_v1(discarded):
    from tldw_Server_API.app.core.Chat.native_asset_terminals import (
        read_erased_asset_anchor,
        seal_erased_asset_anchor,
    )

    authority, identity, transfer = discarded()
    root = authority.root
    with _erase(authority, identity, transfer):
        pass
    guard = (root / _GUARD).stat()
    guard_identity = guard.st_dev, guard.st_ino
    anchor = root / _ANCHOR
    intact = anchor.read_bytes()
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert read_erased_asset_anchor(fd, identity.namespace_id) == (identity, guard_identity)
        with pytest.raises(SyncBlobStoreError, match=_MISMATCH):
            seal_erased_asset_anchor(fd, identity, lambda: guard_identity)
        assert anchor.read_bytes() == intact
        anchor.write_text(json.dumps({
            "version": "native-erased-v1", "state": "removed", "identity": asdict(identity),
            "guard_identity": guard_identity,
        }, sort_keys=True, separators=(",", ":")))
        assert read_erased_asset_anchor(fd, identity.namespace_id) == (identity, guard_identity)
    finally:
        os.close(fd)
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        _verify(authority, identity)


def test_post_commit_retired_path_drift_reports_under_original_guard(discarded):
    authority, identity, transfer = discarded()
    path = authority.root / _NAMESPACE
    reports = []

    def record_mismatch():
        _guard_is_locked(authority)
        reports.append(True)

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _erase(authority, identity, transfer, on_mismatch=record_mismatch):
            path.mkdir()
    assert reports == [True]
    assert path.is_dir()


@pytest.mark.parametrize("phase", ["read_recorded", "admit", "commit"])
def test_db_callback_failures_are_not_recorded_as_physical_drift(discarded, phase):
    authority, identity, transfer = discarded()
    db_error = NativeStorageUnavailable(_MISMATCH)

    def fail():
        _guard_is_locked(authority)
        raise db_error

    overrides = {} if phase == "commit" else {phase: fail}
    with pytest.raises(NativeStorageUnavailable) as caught:
        with _erase(authority, identity, transfer, **overrides):
            fail()
    assert caught.value is db_error
    assert (authority.root / _ANCHOR).exists() == (phase == "commit")
