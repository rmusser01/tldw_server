"""Register candidate metadata on real enrolled APFS roots and verify exact replay."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.tests.Chat.test_native_storage_provisioning import _fresh_root

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "darwin", reason="native candidate qualification covers local Darwin APFS"),
]

_GUARD = "_locks/native-candidates/147280d806c875d12eeced34b121c3e9f0f2a9679955093bd1f45a18e1f5ad9a.lock"
_UPLOAD = "_uploads/upload-1"
_NAMESPACE = "blobs/v2/" + "a" * 32
_RECEIPT = _UPLOAD + "/.native-registration.json"


def _registration(root, recorded=None, **changes):
    from tldw_Server_API.app.core.Chat import native_storage_candidate

    return native_storage_candidate.open_native_candidate_registration(root, **{
        "client_id": "1", "candidate_id": "candidate-A", "upload_id": "upload-1",
        "namespace_id": "a" * 32, "transfer_digest": "b" * 64, "read_recorded": lambda: recorded,
        "admit": lambda: None, "on_mismatch": lambda: None, **changes,
    })


def test_candidate_seal_holds_original_guard_and_replays_identical_evidence(tmp_path):
    import fcntl

    authority = _fresh_root(tmp_path / "root")
    root = authority.root

    def check_guard():
        with (root / _GUARD).open("rb") as guard, pytest.raises(BlockingIOError):
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def admit():
        check_guard()
        assert not (root / _UPLOAD).exists() and not (root / _NAMESPACE).exists()

    with _registration(authority, admit=admit) as proof:
        check_guard()
        assert (root / _RECEIPT).read_bytes() == proof.encode("utf-8")
        entries = json.loads(proof)["entries"]
        for path in (_GUARD, _UPLOAD, _NAMESPACE, _RECEIPT):
            facts = (root / path).stat()
            assert entries[path] == [facts.st_dev, facts.st_ino]
        assert list((root / _UPLOAD).iterdir()) == [root / _RECEIPT]
        assert not list((root / _NAMESPACE).iterdir())
    for recorded in (None, proof):
        with _registration(authority, recorded, admit=check_guard) as replay:
            assert replay == proof
            check_guard()


@pytest.mark.parametrize("recorded", ["pending", "sealed"])
@pytest.mark.parametrize("relative", [_GUARD, _UPLOAD, _NAMESPACE, _RECEIPT, ".native/authority.json"])
def test_mismatched_original_entries_refuse_replay(tmp_path, recorded, relative):
    authority = _fresh_root(tmp_path / "root")
    with _registration(authority) as proof:
        pass
    path = authority.root / relative
    retained = tmp_path / "retained"
    path.rename(retained)
    if retained.is_dir():
        path.mkdir()
        for child in retained.iterdir():
            (path / child.name).write_bytes(child.read_bytes())
    else:
        path.write_bytes(retained.read_bytes())
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority, proof if recorded == "sealed" else None):
            pytest.fail("replacement adopted")


def test_sealed_evidence_cannot_recreate_a_missing_guard_or_switch_roots(tmp_path):
    first = _fresh_root(tmp_path / "first")
    second = _fresh_root(tmp_path / "second")
    with _registration(first) as proof:
        pass
    (first.root / _GUARD).unlink()
    for authority in (first, second):
        with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
            with _registration(authority, proof):
                pytest.fail("sealed registration repaired")
        assert not (authority.root / _GUARD).exists()
    with _registration(second) as independent:
        assert independent != proof
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(second, proof):
            pytest.fail("foreign root accepted")


def test_partial_registration_interruption_preserves_unsealed_artifacts(tmp_path, monkeypatch):
    authority = _fresh_root(tmp_path / "root")
    mkdir = os.mkdir

    def interrupt(name, *args, **kwargs):
        if name == "a" * 32:
            raise OSError("simulated storage interruption")
        return mkdir(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "mkdir", interrupt)
        with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
            with _registration(authority):
                pytest.fail("incomplete registration")
    guard = authority.root / _GUARD
    assert guard.exists() and not (authority.root / _RECEIPT).exists()
    original = guard.stat().st_ino
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority):
            pytest.fail("unknown artifacts adopted")
    assert guard.stat().st_ino == original and not (authority.root / _NAMESPACE).exists()


def test_unsealed_receipt_cannot_be_adopted_for_another_transfer(tmp_path):
    authority = _fresh_root(tmp_path / "root")
    with _registration(authority) as original:
        pass
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority, transfer_digest="c" * 64):
            pytest.fail("foreign transfer adopted")
    assert (authority.root / _RECEIPT).read_text() == original


def test_admission_failure_propagates_and_skips_candidate_directories(tmp_path):
    authority = _fresh_root(tmp_path / "root")

    def refuse():
        raise ValueError("stale_candidate")

    with pytest.raises(ValueError, match="stale_candidate"):
        with _registration(authority, admit=refuse):
            pytest.fail("stale admission succeeded")
    assert not (authority.root / _UPLOAD).exists() and not (authority.root / _NAMESPACE).exists()


def test_db_commit_interruption_keeps_full_pending_proof_for_retry(tmp_path):
    authority = _fresh_root(tmp_path / "root")
    with pytest.raises(OSError, match="injected commit error"):
        with _registration(authority) as original:
            raise OSError("injected commit error")
    with _registration(authority) as replay:
        assert replay == original


@pytest.mark.parametrize("missing", [False, True], ids=["exact-replay", "missing-sealed-paths"])
def test_waiter_reads_committed_proof_inside_original_directory_lock(tmp_path, monkeypatch, missing):
    import fcntl

    from tldw_Server_API.app.core.Chat import native_storage_candidate as candidate

    authority = _fresh_root(tmp_path / "root")
    directory = authority.root / "_locks" / "native-candidates"
    database = tmp_path / "seals.sqlite"
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TABLE receipt (proof TEXT)")
        conn.execute("INSERT INTO receipt VALUES (NULL)")

    def read_db():
        with closing(sqlite3.connect(database)) as conn:
            return conn.execute("SELECT proof FROM receipt").fetchone()[0]

    latest = []
    attempted = Event()
    blocked = Event()
    proceed = Event()

    def read_under_lock():
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        latest.append(read_db())
        return latest[-1]

    def waiter():
        assert read_db() is None
        attempted.set()
        assert proceed.wait(5)
        with _registration(authority, read_recorded=read_under_lock) as proof:
            return proof

    acquire = candidate._acquire_platform_file_lock

    def observe_lock(fd):
        try:
            acquire(fd)
        except BlockingIOError:
            blocked.set()
            raise

    monkeypatch.setattr(candidate, "_acquire_platform_file_lock", observe_lock)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with _registration(authority, read_recorded=read_under_lock) as original:
            future = executor.submit(waiter)
            assert attempted.wait(5)
            if not missing:
                proceed.set()
                assert blocked.wait(5)
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute("UPDATE receipt SET proof=?", (original,))
        if missing:
            # Lose every candidate path after the first commit and before the
            # delayed request, which previously observed NULL, can inspect them.
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for path in (_GUARD, _UPLOAD, _NAMESPACE):
                    (authority.root / path).rename(tmp_path / path.rsplit("/", 1)[1])
                proceed.set()
                assert blocked.wait(5)
            finally:
                os.close(fd)
            with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
                future.result(timeout=5)
            assert all(not (authority.root / path).exists() for path in (_GUARD, _UPLOAD, _NAMESPACE))
        else:
            assert future.result(timeout=5) == original
    assert latest == [None, original]


def test_receipt_flush_interruption_can_retry_complete_pending_proof(tmp_path, monkeypatch):
    authority = _fresh_root(tmp_path / "root")
    receipt = authority.root / _RECEIPT
    fsync = os.fsync

    def interrupt(fd):
        if receipt.exists() and os.fstat(fd).st_ino == receipt.stat().st_ino and receipt.stat().st_size:
            raise OSError("injected receipt flush interruption")
        fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupt)
        with pytest.raises(NativeStorageUnavailable, match="native_authority_unavailable"):
            with _registration(authority, on_mismatch=lambda: pytest.fail("reported retryable flush as mismatch")):
                pytest.fail("incomplete receipt flush acknowledged")
    original = receipt.read_text()
    with _registration(authority) as replay:
        assert replay == original


def test_guard_name_replacement_during_db_seal_is_detected_on_exit(tmp_path):
    authority = _fresh_root(tmp_path / "root")
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority):
            guard = authority.root / _GUARD
            guard.rename(tmp_path / "retained-guard")
            guard.touch(mode=0o600)


@pytest.mark.parametrize("relative", [_UPLOAD, _NAMESPACE])
def test_preexisting_directory_without_guard_is_preserved_without_creating_lock(tmp_path, relative):
    authority = _fresh_root(tmp_path / "root")
    existing = authority.root / relative
    existing.mkdir()
    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority):
            pytest.fail("unknown directory adopted")
    assert not (authority.root / _GUARD).exists() and not list(existing.iterdir())


@pytest.mark.parametrize("valid", [False, True])
def test_terminal_namespace_refuses_registration_before_creating_guard(tmp_path, valid):
    from tldw_Server_API.app.core.Chat.native_asset_terminals import seal_erased_asset_anchor
    from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity

    authority = _fresh_root(tmp_path / "root")
    terminal = authority.root / ".native" / "erased" / ("a" * 32 + ".json")
    if valid:
        identity = ErasedAssetIdentity(
            "1", "d" * 32, "candidate-A", 1, "candidate-A", authority.user_pool_id,
            (authority.user_pool_id,), authority.authority_id, authority.root_generation,
            authority.host_id, "a" * 32, "upload-1",
        )
        root_fd = os.open(authority.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            seal_erased_asset_anchor(root_fd, identity, lambda: (authority.root_device, 1))
        finally:
            os.close(root_fd)
    else:
        terminal.parent.mkdir()
        terminal.write_bytes(b"{}")
    before = terminal.read_bytes()
    with pytest.raises(NativeStorageUnavailable):
        with _registration(authority):
            pytest.fail("registered already terminated namespace")
    assert not (authority.root / _GUARD).exists()
    assert not (authority.root / _UPLOAD).exists() and not (authority.root / _NAMESPACE).exists()
    assert terminal.read_bytes() == before


def test_latest_database_receipt_read_failure_propagates_before_guard_creation(tmp_path):
    authority = _fresh_root(tmp_path / "root")

    def fail_read():
        raise OSError("original DB receipt unavailable")

    with pytest.raises(OSError, match="original DB receipt unavailable"):
        with _registration(authority, read_recorded=fail_read):
            pytest.fail("database read failure accepted")
    assert not (authority.root / _GUARD).exists()


@pytest.mark.parametrize("changed", ["guard", "filesystem"])
def test_post_commit_mismatch_reports_under_original_directory_lock(tmp_path, monkeypatch, changed):
    import fcntl

    from tldw_Server_API.app.core.Chat import native_storage_provisioning as provisioning

    authority = _fresh_root(tmp_path / "root")
    database = tmp_path / "receipt.sqlite"
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TABLE candidate (proof TEXT)")
        conn.execute("INSERT INTO candidate VALUES (NULL)")
    reports = []

    def record_mismatch():
        fd = os.open(authority.root / "_locks/native-candidates", os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(database)) as conn:
                reports.append(conn.execute("SELECT proof FROM candidate").fetchone()[0])
        finally:
            os.close(fd)

    with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
        with _registration(authority, on_mismatch=record_mismatch) as proof:
            with closing(sqlite3.connect(database)) as conn, conn:
                assert conn.execute("UPDATE candidate SET proof=? WHERE proof IS NULL", (proof,)).rowcount == 1
            if changed == "guard":
                guard = authority.root / _GUARD
                guard.rename(tmp_path / "displaced")
                guard.touch(mode=0o600)
            else:
                mounts = provisioning.psutil.disk_partitions(all=True)
                nested = mounts[0]._replace(mountpoint=str(authority.root / "submount"))
                monkeypatch.setattr(provisioning.psutil, "disk_partitions", lambda **kwargs: [*mounts, nested])
    assert reports == [proof]


@pytest.mark.parametrize("stage", ["read_recorded", "admit", "commit"])
def test_database_exceptions_with_storage_codes_never_signal_physical_mismatch(tmp_path, stage):
    authority = _fresh_root(tmp_path / "root")
    db_error = NativeStorageUnavailable("native_storage_identity_mismatch")

    def fail_db():
        raise db_error

    def unexpected_mismatch():
        pytest.fail("reported database failure as physical evidence")

    callback = {} if stage == "commit" else {stage: fail_db}
    with pytest.raises(NativeStorageUnavailable) as caught:
        with _registration(authority, on_mismatch=unexpected_mismatch, **callback):
            fail_db()
    assert caught.value is db_error
