"""Verify guarded registered reclamation of exact APFS payload inodes."""

from __future__ import annotations

import errno
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.tests.Chat.test_native_storage_candidate import (
    _GUARD,
    _NAMESPACE,
    _RECEIPT,
    _UPLOAD,
    _registration,
)
from tldw_Server_API.tests.Chat.test_native_storage_provisioning import _fresh_root
from tldw_Server_API.tests.Chat.test_native_storage_publication import (
    _HASH,
    _KEY,
    _MISMATCH,
    _PAYLOAD,
    _PUBLICATION,
    _SCRATCH,
    _UNAVAILABLE,
    _guard_is_locked,
    _interrupt_payload,
    _publish,
)
from tldw_Server_API.tests.Chat.test_native_storage_publication import pytestmark as pytestmark
from tldw_Server_API.tests.Chat.test_native_storage_publication import sealed_root as sealed_root

_REMOVAL = _UPLOAD + "/.native-removal.json"


def _reclaim(authority, sealed, prepared=None, removed=None, *, payload=_PAYLOAD, **changes):
    from tldw_Server_API.app.core.Chat.native_storage_reclamation import reclaim_sealed_native_candidate

    digest = hashlib.sha256(payload).hexdigest()
    return reclaim_sealed_native_candidate(authority, **{
        "client_id": "1", "candidate_id": "candidate-A", "upload_id": "upload-1",
        "namespace_id": "a" * 32, "transfer_digest": "b" * 64, "expected_hash": digest,
        "expected_size": len(payload), "storage_key": f"{_NAMESPACE}/{digest}.blob",
        "read_recorded": lambda: (sealed, prepared, removed), "admit": lambda: None,
        "on_mismatch": lambda: pytest.fail("unexpected physical mismatch"), **changes,
    })


def _identities(root, relative_paths):
    return {path: (root / path).stat().st_ino for path in relative_paths}


@pytest.mark.parametrize("layout", ["empty", "partial", "unacknowledged-final", "prepared", "zero"])
def test_reclamation_retains_original_evidence_and_replays_identical_proof(sealed_root, monkeypatch, layout):
    authority, sealed = sealed_root
    root = authority.root
    payload = b"" if layout == "zero" else _PAYLOAD
    key = f"{_NAMESPACE}/{hashlib.sha256(payload).hexdigest()}.blob"
    prepared = publication = None
    evidence_paths = [_GUARD, _UPLOAD, _NAMESPACE, _RECEIPT]
    if layout == "partial":
        original = _interrupt_payload(authority, sealed, monkeypatch)
        inode = original.stat()
        publication = {
            "version": 1, "transfer_digest": "b" * 64, "storage_key": key,
            "physical_registration_digest": hashlib.sha256(sealed.encode()).hexdigest(),
            "device": inode.st_dev, "inode": inode.st_ino,
        }
    elif layout != "empty":
        with _publish(authority, sealed, payload=payload) as proof:
            publication = json.loads(proof)
        if layout in ("prepared", "zero"):
            prepared = proof
    if publication is not None:
        evidence_paths.append(_PUBLICATION)
    original_ids = _identities(root, evidence_paths)

    def read_recorded():
        _guard_is_locked(authority)
        return sealed, prepared, None

    with _reclaim(authority, sealed, prepared, payload=payload, read_recorded=read_recorded) as result:
        _guard_is_locked(authority)
        assert json.loads(result) == {
            "version": 1, "transfer_digest": "b" * 64,
            "physical_registration_digest": hashlib.sha256(sealed.encode()).hexdigest(),
            "publication_proof": publication,
        }
        assert not (root / key).exists()
        assert not (root / _SCRATCH).exists()
    original_ids[_REMOVAL] = (root / _REMOVAL).stat().st_ino
    for removed in (None, result):
        with _reclaim(authority, sealed, prepared, removed, payload=payload) as replay:
            assert replay == result
            assert _identities(root, original_ids) == original_ids


@pytest.mark.parametrize("stop_at", ["flush-intent", "after-unlink", "flush-namespace", "commit"])
def test_removal_recovers_only_through_its_durable_intent(sealed_root, monkeypatch, stop_at):
    authority, sealed = sealed_root
    root = authority.root
    final = root / _KEY
    intent = root / _REMOVAL
    with _publish(authority, sealed) as prepared:
        pass
    fsync = os.fsync
    unlink = os.unlink
    publication_flushed = False
    target_flushed = False
    intent_flushed = False
    upload_flushed = False

    def fail_sync(fd):
        nonlocal publication_flushed, target_flushed, intent_flushed, upload_flushed
        inode = os.fstat(fd).st_ino
        if inode == (root / _PUBLICATION).stat().st_ino:
            publication_flushed = True
        if final.exists() and inode == final.parent.stat().st_ino:
            target_flushed = True
        if intent.exists() and inode == intent.stat().st_ino:
            assert publication_flushed and target_flushed
            if stop_at == "flush-intent":
                raise OSError(errno.EIO, "lost intent flush")
            intent_flushed = True
        if intent_flushed and inode == (root / _UPLOAD).stat().st_ino:
            upload_flushed = True
        if stop_at == "flush-namespace" and not final.exists() and inode == final.parent.stat().st_ino:
            raise OSError(errno.EIO, "lost namespace flush")
        fsync(fd)

    def fail_unlink(name, *, dir_fd):
        assert intent_flushed and upload_flushed
        _guard_is_locked(authority)
        unlink(name, dir_fd=dir_fd)
        if stop_at == "after-unlink":
            raise OSError(errno.EIO, "lost unlink acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        patch.setattr(os, "unlink", fail_unlink)
        if stop_at == "commit":
            with pytest.raises(OSError, match="lost removal commit"):
                with _reclaim(authority, sealed, prepared):
                    raise OSError("lost removal commit")
        else:
            with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
                with _reclaim(authority, sealed, prepared):
                    pytest.fail("incomplete removal acknowledged")
    removal_inode = intent.stat().st_ino
    assert final.exists() == (stop_at == "flush-intent")

    with _reclaim(authority, sealed, prepared) as result:
        assert json.loads(result)["publication_proof"] == json.loads(prepared)
        assert intent.stat().st_ino == removal_inode
        assert not final.exists()


def test_removal_refuses_unlink_when_the_original_publication_receipt_cannot_flush(sealed_root, monkeypatch):
    authority, sealed = sealed_root
    root = authority.root
    scratch = root / _SCRATCH
    publication = root / _PUBLICATION
    sync = os.fsync

    def fail_first_scratch_flush(fd):
        if scratch.exists() and os.fstat(fd).st_ino == scratch.stat().st_ino:
            assert publication.exists()
            raise OSError(errno.EIO, "interrupted before the publication receipt flush")
        sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_first_scratch_flush)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _publish(authority, sealed):
                pytest.fail("unfinished upload acknowledged")
    inode = scratch.stat().st_ino

    def fail_publication_flush(fd):
        if os.fstat(fd).st_ino == publication.stat().st_ino:
            raise OSError(errno.EIO, "unflushed original publication receipt")
        sync(fd)

    def unexpected_unlink(*args, **kwargs):
        pytest.fail("payload unlink began before the original publication receipt was durable")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_publication_flush)
        patch.setattr(os, "unlink", unexpected_unlink)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _reclaim(authority, sealed):
                pytest.fail("removal acknowledged without the original durable receipt")
    assert scratch.stat().st_ino == inode
    assert not (root / _REMOVAL).exists()

    with _reclaim(authority, sealed) as removed:
        assert json.loads(removed)["publication_proof"]["inode"] == inode
        assert not scratch.exists()


@pytest.mark.parametrize("changed", [
    "absent", "different-bytes", "different-inode", "hardlink", "symlink", "extra-staging", "wrong-prepared",
])
def test_reclamation_preserves_untrusted_final_and_extra_entries(sealed_root, tmp_path, changed):
    authority, sealed = sealed_root
    root = authority.root
    final = root / _KEY
    retained = tmp_path / "retained"
    with _publish(authority, sealed) as prepared:
        pass
    if changed == "absent":
        final.rename(retained)
    elif changed == "different-bytes":
        final.write_bytes(b"z" * len(_PAYLOAD))
    elif changed == "different-inode":
        final.rename(retained)
        final.write_bytes(_PAYLOAD)
    elif changed == "hardlink":
        os.link(final, retained)
    elif changed == "symlink":
        final.rename(retained)
        final.symlink_to(retained)
    elif changed == "extra-staging":
        (root / _SCRATCH).write_bytes(b"extra")
    else:
        prepared = prepared.replace(_HASH, "c" * 64)
    before = {path: path.lstat().st_ino for path in (final, retained, root / _SCRATCH) if path.exists()}
    reports = []

    def record_mismatch():
        _guard_is_locked(authority)
        reports.append(True)

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, sealed, prepared, on_mismatch=record_mismatch):
            pytest.fail("unknown evidence was accepted")
    assert reports == [True]
    assert {path: path.lstat().st_ino for path in before} == before
    assert not (root / _REMOVAL).exists()


@pytest.mark.parametrize("changed", ["unrecorded", "complete-but-corrupt", "oversize"])
def test_reclamation_preserves_untrusted_scratch(sealed_root, monkeypatch, changed):
    authority, sealed = sealed_root
    scratch = authority.root / _SCRATCH
    if changed == "unrecorded":
        scratch.write_bytes(b"unknown")
    else:
        _interrupt_payload(authority, sealed, monkeypatch)
        scratch.write_bytes(b"z" * (len(_PAYLOAD) + (changed == "oversize")))
    before = (scratch.stat().st_ino, scratch.read_bytes())
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("unknown scratch was accepted")
    assert reports == [True]
    assert (scratch.stat().st_ino, scratch.read_bytes()) == before
    assert not (authority.root / _REMOVAL).exists()


@pytest.mark.parametrize("changed", ["missing-intent", "copied-intent", "missing-publication", "malformed-intent"])
def test_reclamation_replay_refuses_missing_or_replaced_evidence(sealed_root, tmp_path, changed):
    authority, sealed = sealed_root
    root = authority.root
    with _publish(authority, sealed):
        pass
    with _reclaim(authority, sealed) as removed:
        pass
    intent = root / _REMOVAL
    if changed == "missing-intent":
        intent.unlink()
    elif changed == "copied-intent":
        retained = tmp_path / "retained"
        intent.rename(retained)
        intent.write_bytes(retained.read_bytes())
    elif changed == "missing-publication":
        (root / _PUBLICATION).unlink()
    else:
        intent.write_bytes(b"{}")
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, sealed, removed=removed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("changed evidence was accepted")
    assert reports == [True]


@pytest.mark.parametrize("changed", ["unsealed", "foreign-root", "missing-directory", "swapped-receipt"])
def test_reclamation_never_repairs_the_original_seal(sealed_root, tmp_path, changed):
    authority, sealed = sealed_root
    if changed == "unsealed":
        sealed = None
    elif changed == "foreign-root":
        authority = _fresh_root(tmp_path / "unrelated")
        with _registration(authority):
            pass
    elif changed == "missing-directory":
        (authority.root / _NAMESPACE).rename(tmp_path / "retained")
    else:
        receipt = authority.root / _RECEIPT
        retained = tmp_path / "retained"
        receipt.rename(retained)
        receipt.write_bytes(retained.read_bytes())
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("missing original seal was repaired")
    assert reports == [True]
    assert not (authority.root / _REMOVAL).exists()
    if changed == "missing-directory":
        assert not (authority.root / _NAMESPACE).exists()


def test_reclamation_reports_drift_after_db_commit_under_original_guard(sealed_root):
    authority, sealed = sealed_root
    reports = []

    def record_mismatch():
        _guard_is_locked(authority)
        reports.append(True)

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _reclaim(authority, sealed, on_mismatch=record_mismatch):
            (authority.root / _SCRATCH).write_bytes(b"unrelated")
    assert reports == [True]
    assert (authority.root / _SCRATCH).read_bytes() == b"unrelated"


@pytest.mark.parametrize("stage", ["read_recorded", "admit", "commit"])
def test_db_errors_do_not_report_false_removal_mismatches(sealed_root, stage):
    authority, sealed = sealed_root
    with _publish(authority, sealed) as prepared:
        pass
    db_error = NativeStorageUnavailable(_MISMATCH)

    def db_failure():
        _guard_is_locked(authority)
        raise db_error

    callbacks = {} if stage == "commit" else {stage: db_failure}
    with pytest.raises(NativeStorageUnavailable) as caught:
        with _reclaim(authority, sealed, prepared, **callbacks):
            db_failure()
    assert caught.value is db_error
    assert (authority.root / _KEY).exists() == (stage != "commit")


def test_reclaimer_rechecks_committed_proof_after_publisher_leaves_guard(sealed_root, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import blob_store

    authority, sealed = sealed_root
    blocked = Event()
    checked = Event()
    latest = None
    acquire = blob_store._acquire_platform_file_lock

    def read_recorded():
        _guard_is_locked(authority)
        checked.set()
        return sealed, latest, None

    removal = _reclaim(authority, sealed, read_recorded=read_recorded)

    def reclaim():
        with removal as removed:
            return removed

    def observe_lock(fd):
        try:
            acquire(fd)
        except BlockingIOError:
            blocked.set()
            raise

    monkeypatch.setattr(blob_store, "_acquire_platform_file_lock", observe_lock)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with _publish(authority, sealed) as prepared:
            pending = executor.submit(reclaim)
            assert blocked.wait(5)
            assert not checked.is_set()
            latest = prepared
        removed = pending.result(timeout=10)
    assert checked.is_set()
    assert json.loads(removed)["publication_proof"] == json.loads(prepared)
    assert not (authority.root / _KEY).exists()
