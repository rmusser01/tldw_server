"""Terminal metadata fences the original guarded native asset paths."""

from __future__ import annotations

import json
import os
from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity
from tldw_Server_API.app.core.Sync.v2.blob_store import SyncBlobStoreError
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import NAMESPACE, _chunk, _io, _reserve, owner
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import native_fork_db as native_fork_db

pytestmark = pytest.mark.integration


def _identity(db, generation, candidate="candidate-one"):
    return ErasedAssetIdentity(
        client_id="1",
        owner_namespace_id=db.capture_chat_write_admission().owner_namespace_id,
        candidate_id=candidate,
        attempt_generation=generation,
        quota_reservation_key="candidate-one",
        user_pool_id="original-pool",
        pool_ids=("original-pool",),
        authority_id="original-authority",
        root_generation="original-root",
        host_id="original-host",
        namespace_id=NAMESPACE,
        upload_id="upload-one",
    )


@pytest.mark.parametrize("anchor", ["original", "foreign", "malformed"])
def test_actual_chunk_writer_refuses_terminal_namespace(native_fork_db, tmp_path, monkeypatch, anchor):
    db = native_fork_db
    generation = _reserve(db)
    io = _io(db, tmp_path, monkeypatch)
    with io._guard(owner(), "candidate-one"):
        pass
    root = tmp_path / "chat_assets"
    (guard,) = (root / "_locks" / "native-candidates").iterdir()
    guard_stat = guard.stat()
    identity = _identity(db, generation, "other-candidate" if anchor == "foreign" else "candidate-one")
    terminal = root / ".native" / "erased" / f"{NAMESPACE}.json"
    terminal.parent.mkdir(parents=True)
    anchor_bytes = (
        b"{invalid"
        if anchor == "malformed"
        else json.dumps(
            {
                "version": "native-erased-v1",
                "state": "removed",
                "identity": asdict(identity),
                "guard_identity": (guard_stat.st_dev, guard_stat.st_ino),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    terminal.write_bytes(anchor_bytes)

    with pytest.raises(SyncBlobStoreError, match="native_asset_erased|native_storage_identity_mismatch"):
        _chunk(io, generation)

    assert terminal.read_bytes() == anchor_bytes
    assert not (root / "_uploads" / "upload-one").exists()
    assert guard.stat().st_ino == guard_stat.st_ino


def test_terminal_anchor_replay_retains_original_guard_and_unrelated_bytes(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    generation = _reserve(db)
    adapter = _io(db, tmp_path, monkeypatch)
    identity = _identity(db, generation)
    with adapter._guard(owner(), identity.candidate_id) as (root, check):
        root_stat = os.fstat(root)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        guard_identity = check()
    root_path = tmp_path / "chat_assets"
    unrelated = root_path / "_uploads" / "another-upload" / "original-part"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"other candidate")

    adapter._seal_erased_asset_anchor(
        owner(), identity, expected_root=root_identity, expected_guard=guard_identity
    )
    anchor = root_path / ".native" / "erased" / f"{NAMESPACE}.json"
    snapshot = anchor.stat().st_ino, anchor.read_bytes()
    adapter._seal_erased_asset_anchor(
        owner(), identity, expected_root=root_identity, expected_guard=guard_identity
    )

    assert (anchor.stat().st_ino, anchor.read_bytes()) == snapshot
    assert unrelated.read_bytes() == b"other candidate"
    with adapter._guard(owner(), identity.candidate_id) as (_, check):
        assert check() == guard_identity


def test_terminal_anchor_replay_flushes_an_interrupted_publication(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    generation = _reserve(db)
    adapter = _io(db, tmp_path, monkeypatch)
    identity = _identity(db, generation)
    with adapter._guard(owner(), identity.candidate_id) as (root, check):
        root_stat = os.fstat(root)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        guard_identity = check()

    anchor = tmp_path / "chat_assets" / ".native" / "erased" / f"{NAMESPACE}.json"
    fsync = os.fsync
    attempts = []

    def flush(fd):
        if anchor.exists() and os.path.samestat(os.fstat(fd), anchor.parent.stat()):
            attempts.append(fd)
            if len(attempts) == 1:
                raise OSError("injected terminal directory fsync failure")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", flush)
    with pytest.raises(OSError, match="injected terminal directory fsync failure"):
        adapter._seal_erased_asset_anchor(
            owner(), identity, expected_root=root_identity, expected_guard=guard_identity
        )
    original = anchor.stat()

    adapter._seal_erased_asset_anchor(
        owner(), identity, expected_root=root_identity, expected_guard=guard_identity
    )

    assert len(attempts) >= 2
    assert os.path.samestat(original, anchor.stat())


def test_terminal_anchor_waits_for_original_guard_durability(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    generation = _reserve(db)
    adapter = _io(db, tmp_path, monkeypatch)
    identity = _identity(db, generation)
    with adapter._guard(owner(), identity.candidate_id) as (root, check):
        root_stat = os.fstat(root)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        guard_identity = check()

    root_path = tmp_path / "chat_assets"
    lock_parent = root_path / "_locks"
    lock_dir = lock_parent / "native-candidates"
    anchor = root_path / ".native" / "erased" / f"{NAMESPACE}.json"
    expected = [guard_identity]
    for path in (lock_dir, lock_parent):
        path_stat = path.stat()
        expected.append((path_stat.st_dev, path_stat.st_ino))
    real_fsync = os.fsync
    flushed = []
    interrupt = True

    def fsync(fd):
        pinned = os.fstat(fd)
        observed = (pinned.st_dev, pinned.st_ino)
        if observed in expected:
            assert not anchor.exists()
            flushed.append(observed)
            if observed == expected[-1] and interrupt:
                raise OSError("injected guard parent fsync failure")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(OSError, match="injected guard parent fsync failure"):
        adapter._seal_erased_asset_anchor(
            owner(), identity, expected_root=root_identity, expected_guard=guard_identity
        )
    assert flushed == expected
    assert not anchor.exists()

    interrupt = False
    flushed.clear()
    adapter._seal_erased_asset_anchor(
        owner(), identity, expected_root=root_identity, expected_guard=guard_identity
    )

    assert flushed == expected
    assert anchor.is_file()


def test_terminal_anchor_requires_original_existing_root_and_guard(native_fork_db, tmp_path, monkeypatch):
    db = native_fork_db
    generation = _reserve(db)
    adapter = _io(db, tmp_path, monkeypatch)
    identity = _identity(db, generation)
    with adapter._guard(owner(), identity.candidate_id) as (root, check):
        root_stat = os.fstat(root)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        guard_identity = check()
    root_path = tmp_path / "chat_assets"
    original = tmp_path / "retired-chat-assets"
    root_path.rename(original)

    with pytest.raises(SyncBlobStoreError, match="native_storage_identity_mismatch"):
        adapter._seal_erased_asset_anchor(
            owner(), identity, expected_root=root_identity, expected_guard=guard_identity
        )

    assert not root_path.exists()
    original.rename(root_path)
    (guard,) = (root_path / "_locks" / "native-candidates").iterdir()
    guard.rename(guard.with_suffix(".retired"))
    with pytest.raises(SyncBlobStoreError, match="native_storage_identity_mismatch"):
        adapter._seal_erased_asset_anchor(
            owner(), identity, expected_root=root_identity, expected_guard=guard_identity
        )

    assert not guard.exists()
    assert not (root_path / ".native").exists()
