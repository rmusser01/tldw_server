"""Publication and orphan recovery tests for current and legacy sandbox snapshots."""

from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Sandbox.snapshots import SnapshotManager

pytestmark = pytest.mark.unit


@pytest.fixture
def manager(tmp_path: Path) -> SnapshotManager:
    """Provide one populated workspace and an empty snapshot store."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "state").write_text("checkpoint", encoding="utf-8")
    return SnapshotManager(str(tmp_path / "snapshots"))


def test_metadata_write_failure_cleans_partial_pair_and_allows_retry(
    manager: SnapshotManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Metadata failure after building a nonempty archive must fail the request."""
    workspace = str(tmp_path / "workspace")

    def fail_write(metadata: dict, stream: Any, **kwargs: Any) -> None:
        assert metadata["size_bytes"] > 0
        stream.write("{")
        raise OSError("simulated short write")

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail_write)
        with pytest.raises(OSError, match="simulated short write"):
            manager.create_snapshot("session", workspace)

    assert not any(path.is_file() for path in manager.storage_path.rglob("*"))
    assert manager.list_snapshots("session") == []
    snapshot = manager.create_snapshot("session", workspace)
    assert re.fullmatch(r"snap-[0-9a-f]{12}", snapshot["snapshot_id"])
    assert manager.list_snapshots("session")[0]["snapshot_id"] == snapshot["snapshot_id"]


@pytest.mark.parametrize("suffix", [".tar.gz", ".meta.json"])
def test_publication_failure_removes_both_files(
    manager: SnapshotManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str
) -> None:
    """A failed rename must not leave a final sidecar or archive."""
    replace = os.replace

    def fail_replace(source: Path, destination: Path) -> None:
        if str(destination).endswith(suffix):
            raise OSError("rename failed")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="rename failed"):
        manager.create_snapshot("session", str(tmp_path / "workspace"))
    assert not any(path.is_file() for path in manager.storage_path.rglob("*"))


def test_concurrent_listing_and_zero_quota_ignore_pending_snapshot(
    manager: SnapshotManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A second manager cannot expose or collect a half-published pair."""
    reader = SnapshotManager(str(manager.storage_path))
    paused, resume = threading.Event(), threading.Event()
    replace = os.replace

    def pause_before_commit(source: Path, destination: Path) -> None:
        if str(destination).endswith(".tar.gz"):
            paused.set()
            if not resume.wait(timeout=5):
                raise TimeoutError("collector blocked")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", pause_before_commit)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(manager.create_snapshot, "session", str(tmp_path / "workspace"))
        try:
            assert paused.wait(timeout=2)
            assert reader.list_snapshots("session") == []
            assert reader.get_total_size("session") == 0
            assert reader.enforce_quota("session", max_snapshots=0) == []
            assert reader.enforce_quota_all_sessions(max_snapshots=0)["deleted_snapshots"] == 0
        finally:
            resume.set()
        result = pending.result()
    assert reader.list_snapshots("session")[0]["snapshot_id"] == result["snapshot_id"]
    assert reader.restore_snapshot("session", result["snapshot_id"], str(tmp_path / "restored"))
    assert (tmp_path / "restored" / "state").read_text(encoding="utf-8") == "checkpoint"


@pytest.mark.parametrize("global_scan", [True, False])
@pytest.mark.parametrize("corrupt", [True, False])
@pytest.mark.parametrize("size_limit", [True, False])
def test_quota_counts_orphan_before_evicting_valid_pair(
    manager: SnapshotManager, tmp_path: Path, global_scan: bool, corrupt: bool, size_limit: bool
) -> None:
    """Only an over-limit quota pass may remove an unlisted archive."""
    snapshot = manager.create_snapshot("session", str(tmp_path / "workspace"))
    archive = manager._legacy_snapshot_path("session", "snap-old")
    archive.parent.mkdir()
    archive.write_bytes(b"x" * (1024 * 1024))
    if corrupt:
        manager._legacy_metadata_path("session", "snap-old").write_text("{", encoding="utf-8")
    assert [row["snapshot_id"] for row in manager.list_snapshots("session")] == [snapshot["snapshot_id"]]
    assert manager.get_total_size("session") == snapshot["size_bytes"] + archive.stat().st_size
    assert manager.enforce_quota("session") == []
    assert archive.exists()
    limits = {"max_size_mb": 1} if size_limit else {"max_snapshots": 1}
    if global_scan:
        summary = manager.enforce_quota_all_sessions(**limits)
        assert summary == {"scanned_sessions": 1, "evicted_sessions": 1, "deleted_snapshots": 1}
    else:
        assert manager.enforce_quota("session", **limits) == []
    assert not archive.exists()
    assert manager.get_snapshot_info("session", snapshot["snapshot_id"]) is not None


def test_global_quota_counts_orphan_only_hashed_directory(manager: SnapshotManager) -> None:
    """Maintenance includes archives even when the raw session ID is unrecoverable."""
    archive = manager._snapshot_path("lost-session", "snap-old")
    archive.parent.mkdir()
    archive.write_bytes(b"orphan")
    assert manager.list_snapshots("lost-session") == []
    assert archive.read_bytes() == b"orphan"
    summary = manager.enforce_quota_all_sessions(max_snapshots=0)
    assert summary == {"scanned_sessions": 1, "evicted_sessions": 1, "deleted_snapshots": 1}
    assert not archive.exists()


@pytest.mark.parametrize("global_scan", [True, False])
def test_quota_ignores_unrelated_archives_in_snapshot_directories(
    manager: SnapshotManager, tmp_path: Path, global_scan: bool
) -> None:
    """Sharing an extension with snapshots does not make a backup eligible for eviction."""
    snapshot = manager.create_snapshot("session", str(tmp_path / "workspace"))
    backups = []
    for directory in manager._snapshot_dirs("session"):
        directory.mkdir(exist_ok=True)
        backup = directory / "other-backup.tar.gz"
        backup.write_bytes(b"manual")
        backups.append(backup)
    if global_scan:
        manager.enforce_quota_all_sessions(max_snapshots=0)
    else:
        manager.enforce_quota("session", max_snapshots=0)
    assert not manager._snapshot_path("session", snapshot["snapshot_id"]).exists()
    assert [backup.read_bytes() for backup in backups] == [b"manual", b"manual"]
