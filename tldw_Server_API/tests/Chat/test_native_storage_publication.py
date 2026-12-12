"""Exercise the original staged and published inodes on a qualified APFS root."""

from __future__ import annotations

import errno
import hashlib
import json
import os

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.app.core.Sync.v2.blob_store import STREAM_CHUNK_SIZE
from tldw_Server_API.tests.Chat.test_native_storage_candidate import (
    _GUARD,
    _NAMESPACE,
    _UPLOAD,
    _registration,
)
from tldw_Server_API.tests.Chat.test_native_storage_candidate import (
    pytestmark as pytestmark,
)
from tldw_Server_API.tests.Chat.test_native_storage_provisioning import _fresh_root

_SCRATCH = _UPLOAD + "/.native-payload.tmp"
_PUBLICATION = _UPLOAD + "/.native-publication.json"
_PAYLOAD = b"a" * STREAM_CHUNK_SIZE + b"b" * STREAM_CHUNK_SIZE + b"tail"
_HASH = hashlib.sha256(_PAYLOAD).hexdigest()
_KEY = _NAMESPACE + "/" + _HASH + ".blob"
_MISMATCH = "native_storage_identity_mismatch"
_UNAVAILABLE = "native_authority_unavailable"


@pytest.fixture
def sealed_root(tmp_path):
    authority = _fresh_root(tmp_path / "root")
    with _registration(authority) as sealed:
        return authority, sealed


def _publish(authority, sealed, prepared=None, *, payload=_PAYLOAD, **changes):
    from tldw_Server_API.app.core.Chat.native_storage_publication import publish_sealed_native_candidate

    digest = hashlib.sha256(payload).hexdigest()
    return publish_sealed_native_candidate(authority, **{
        "client_id": "1", "candidate_id": "candidate-A", "upload_id": "upload-1",
        "namespace_id": "a" * 32, "transfer_digest": "b" * 64, "expected_hash": digest,
        "payload": payload, "storage_key": _NAMESPACE + "/" + digest + ".blob",
        "read_recorded": lambda: (sealed, prepared), "admit": lambda: None,
        "on_mismatch": lambda: pytest.fail("unexpected physical mismatch"), **changes,
    })


def _guard_is_locked(authority):
    import fcntl

    with (authority.root / _GUARD).open("rb") as guard, pytest.raises(BlockingIOError):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("payload", [b"", _PAYLOAD], ids=["empty", "multiple-slices"])
def test_published_inode_survives_lost_db_ack_and_prepared_replay(sealed_root, monkeypatch, payload):
    authority, sealed = sealed_root
    digest = hashlib.sha256(payload).hexdigest()
    key = f"{_NAMESPACE}/{digest}.blob"
    final = authority.root / key

    def read_recorded():
        _guard_is_locked(authority)
        return sealed, None

    with pytest.raises(OSError, match="lost prepared commit"):
        with _publish(authority, sealed, payload=payload, read_recorded=read_recorded) as proof:
            _guard_is_locked(authority)
            inode = final.stat().st_ino
            assert json.loads(proof) == {
                "version": 1, "transfer_digest": "b" * 64, "storage_key": key,
                "physical_registration_digest": hashlib.sha256(sealed.encode()).hexdigest(),
                "device": final.stat().st_dev, "inode": inode,
            }
            assert final.read_bytes() == payload
            raise OSError("lost prepared commit")
    assert not (authority.root / _SCRATCH).exists()
    with _publish(authority, sealed, payload=payload) as retry:
        assert retry == proof
        assert final.stat().st_ino == inode

    def unexpected_write(*args, **kwargs):
        pytest.fail("prepared replay attempted file mutation or flushing")

    monkeypatch.setattr(os, "pwrite", unexpected_write)
    monkeypatch.setattr(os, "fsync", unexpected_write)
    with _publish(authority, sealed, proof, payload=payload) as replay:
        assert replay == proof
        assert final.stat().st_ino == inode


def _interrupt_payload(authority, sealed, monkeypatch):
    scratch = authority.root / _SCRATCH
    receipt = authority.root / _PUBLICATION
    original_pwrite = os.pwrite

    def short_then_interrupt(fd, data, offset):
        if os.fstat(fd).st_ino == scratch.stat().st_ino:
            assert 0 < len(data) <= STREAM_CHUNK_SIZE
            assert receipt.stat().st_size > 0
            assert not (authority.root / _KEY).exists()
            if offset == 0:
                return original_pwrite(fd, data[:123], offset)
            raise OSError(errno.ENOSPC, "interrupted after partial progress")
        return original_pwrite(fd, data, offset)

    with monkeypatch.context() as patch:
        patch.setattr(os, "pwrite", short_then_interrupt)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _publish(authority, sealed):
                pytest.fail("interrupted file was acknowledged")
    assert scratch.read_bytes() == _PAYLOAD[:123]
    return scratch


def test_partial_write_reuses_recorded_inode_and_allows_seal_replay(sealed_root, monkeypatch):
    authority, sealed = sealed_root
    scratch = _interrupt_payload(authority, sealed, monkeypatch)
    inode = scratch.stat().st_ino
    with _registration(authority, sealed, expected_size=len(_PAYLOAD), expected_key=_KEY) as replay:
        assert replay == sealed

    with _publish(authority, sealed) as proof:
        assert json.loads(proof)["inode"] == inode
        assert (authority.root / _KEY).read_bytes() == _PAYLOAD
    with _registration(authority, sealed, expected_size=len(_PAYLOAD), expected_key=_KEY) as replay:
        assert replay == sealed


@pytest.mark.parametrize("change", ["wrong-prefix", "replaced-scratch", "replaced-receipt", "malformed-receipt"])
def test_interrupted_write_preserves_untrusted_artifacts(sealed_root, monkeypatch, tmp_path, change):
    authority, sealed = sealed_root
    scratch = _interrupt_payload(authority, sealed, monkeypatch)
    receipt = authority.root / _PUBLICATION
    if change == "wrong-prefix":
        scratch.write_bytes(b"x" * 123)
    elif change == "malformed-receipt":
        receipt.write_bytes(b"invalid")
    else:
        target = scratch if change == "replaced-scratch" else receipt
        target.rename(tmp_path / "displaced")
        target.write_bytes((tmp_path / "displaced").read_bytes())
    before = [(path.stat().st_ino, path.read_bytes()) for path in (scratch, receipt)]
    reports = []

    def record_mismatch():
        _guard_is_locked(authority)
        reports.append(True)

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=record_mismatch):
            pytest.fail("untrusted staging was acknowledged")
    assert reports == [True]
    assert [(path.stat().st_ino, path.read_bytes()) for path in (scratch, receipt)] == before
    assert not (authority.root / _KEY).exists()


@pytest.mark.parametrize("surplus", [_SCRATCH, _KEY, _UPLOAD + "/0.part", _NAMESPACE + "/other.blob"])
def test_publisher_preserves_unrecorded_entries(sealed_root, surplus):
    authority, sealed = sealed_root
    path = authority.root / surplus
    path.write_bytes(_PAYLOAD)
    inode = path.stat().st_ino
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("unrecorded contents were acknowledged")
    assert reports == [True]
    assert path.stat().st_ino == inode
    assert path.read_bytes() == _PAYLOAD
    assert not (authority.root / _PUBLICATION).exists()


def test_retry_flushes_existing_final_after_filesystem_interruption(sealed_root, monkeypatch):
    authority, sealed = sealed_root
    final = authority.root / _KEY
    namespace = final.parent
    original_fsync = os.fsync

    def fail_after_publish(fd):
        if final.exists() and os.fstat(fd).st_ino == namespace.stat().st_ino:
            raise OSError(errno.EIO, "lost namespace durability acknowledgement")
        original_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_after_publish)
        with pytest.raises(NativeStorageUnavailable, match=_UNAVAILABLE):
            with _publish(authority, sealed):
                pytest.fail("unflushed final was acknowledged")
    inode = final.stat().st_ino
    with _publish(authority, sealed) as proof:
        assert json.loads(proof)["inode"] == inode
    assert final.read_bytes() == _PAYLOAD


def test_publish_preserves_an_unknown_final_inserted_at_rename(sealed_root, monkeypatch):
    from tldw_Server_API.app.core.Chat import native_storage_publication

    authority, sealed = sealed_root
    final = authority.root / _KEY
    publish_scratch = native_storage_publication._publish_scratch
    inserted = []
    reports = []

    def race(upload, namespace, name):
        final.write_bytes(b"unrecorded file")
        inserted.append(final.stat().st_ino)
        publish_scratch(upload, namespace, name)

    monkeypatch.setattr(native_storage_publication, "_publish_scratch", race)
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("collision was acknowledged")
    assert reports == [True]
    assert [final.stat().st_ino] == inserted
    assert final.read_bytes() == b"unrecorded file"
    assert (authority.root / _SCRATCH).read_bytes() == _PAYLOAD


def test_publisher_rechecks_admission_after_hashing_scratch(sealed_root, monkeypatch):
    from tldw_Server_API.app.core.Chat import native_storage_publication

    authority, sealed = sealed_root
    verify = native_storage_publication._verify_exact_payload
    lease_expired = False

    def verify_and_expire(fd, parent, name, record, expected_hash):
        nonlocal lease_expired
        verify(fd, parent, name, record, expected_hash)
        if name == ".native-payload.tmp":
            lease_expired = True

    def admit():
        if lease_expired:
            raise ValueError("candidate_lease_expired")

    monkeypatch.setattr(native_storage_publication, "_verify_exact_payload", verify_and_expire)
    with pytest.raises(ValueError, match="candidate_lease_expired"):
        with _publish(authority, sealed, admit=admit):
            pytest.fail("expired publisher moved scratch to final")
    assert (authority.root / _SCRATCH).read_bytes() == _PAYLOAD
    assert not (authority.root / _KEY).exists()


def test_seal_replay_checks_published_content_even_when_inode_and_size_match(sealed_root):
    authority, sealed = sealed_root
    with _publish(authority, sealed):
        pass
    final = authority.root / _KEY
    before = final.stat()
    final.write_bytes(b"z" * len(_PAYLOAD))
    assert final.stat().st_ino == before.st_ino
    reports = []

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _registration(
            authority, sealed, expected_size=len(_PAYLOAD), expected_key=_KEY,
            on_mismatch=lambda: reports.append(True),
        ):
            pytest.fail("changed content was accepted on seal replay")
    assert reports == [True]


def test_reserved_replay_does_not_flush_a_replaced_final(sealed_root, tmp_path, monkeypatch):
    authority, sealed = sealed_root
    with _publish(authority, sealed):
        pass
    final = authority.root / _KEY
    final.rename(tmp_path / "original")
    final.write_bytes(_PAYLOAD)
    replacement = final.stat().st_ino
    sync = os.fsync

    def fail_if_replacement(fd):
        if os.fstat(fd).st_ino == replacement:
            pytest.fail("flushed a different inode")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_if_replacement)
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("replaced final was acknowledged")
    assert reports == [True]
    assert final.stat().st_ino == replacement


def test_receipt_drift_during_flush_blocks_the_first_payload_write(sealed_root, monkeypatch):
    authority, sealed = sealed_root
    receipt = authority.root / _PUBLICATION
    scratch = authority.root / _SCRATCH
    sync = os.fsync

    def change_receipt(fd):
        sync(fd)
        if receipt.exists() and os.fstat(fd).st_ino == receipt.stat().st_ino:
            receipt.write_bytes(b"invalid")

    monkeypatch.setattr(os, "fsync", change_receipt)
    reports = []
    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=lambda: reports.append(True)):
            pytest.fail("altered receipt was acknowledged")
    assert reports == [True]
    assert scratch.read_bytes() == b""
    assert not (authority.root / _KEY).exists()


def test_drift_during_db_commit_is_reported_under_the_guard(sealed_root, tmp_path):
    authority, sealed = sealed_root
    final = authority.root / _KEY
    retained = tmp_path / "retained"
    reports = []

    def record_mismatch():
        _guard_is_locked(authority)
        reports.append(True)

    with pytest.raises(NativeStorageUnavailable, match=_MISMATCH):
        with _publish(authority, sealed, on_mismatch=record_mismatch):
            final.rename(retained)
            final.write_bytes(_PAYLOAD)
    assert reports == [True]
    assert retained.read_bytes() == final.read_bytes() == _PAYLOAD


@pytest.mark.parametrize("stage", ["read_recorded", "admit", "commit"])
def test_database_failures_are_not_recorded_as_physical_mismatches(sealed_root, stage):
    authority, sealed = sealed_root
    db_error = NativeStorageUnavailable(_MISMATCH)

    def fail_db():
        _guard_is_locked(authority)
        raise db_error

    callback = {} if stage == "commit" else {stage: fail_db}
    with pytest.raises(NativeStorageUnavailable) as caught:
        with _publish(authority, sealed, **callback):
            fail_db()
    assert caught.value is db_error
    assert (authority.root / _KEY).exists() == (stage == "commit")
    assert (authority.root / _PUBLICATION).exists() == (stage == "commit")
