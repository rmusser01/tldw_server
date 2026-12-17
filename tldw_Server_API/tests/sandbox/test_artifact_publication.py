"""Contract tests for atomic Sandbox file publication and usage repair."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Sandbox import orchestrator, store
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus
from tldw_Server_API.app.core.Sandbox.orchestrator import SandboxOrchestrator

Workers = tuple[SandboxOrchestrator, SandboxOrchestrator, SandboxOrchestrator]
OWNER, RUN = "owner", "run"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Workers:
    """Give separate workers one artifact root and one isolated durable store."""
    monkeypatch.setenv("SANDBOX_SHARED_ARTIFACTS_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("SANDBOX_ARTIFACT_TTL_HOURS", "0")
    factory: Callable[[], store.SandboxStore]
    if request.param == "postgres":
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        factory = partial(store.PostgresStore, dsn)
    else:
        factory = partial(store.SQLiteStore, str(tmp_path / "store.db"))
    monkeypatch.setattr(orchestrator, "get_store", factory)
    writer = SandboxOrchestrator()
    writer._store.put_run(OWNER, RunStatus(id=RUN, phase=RunPhase.running))
    return writer, SandboxOrchestrator(), SandboxOrchestrator()


def test_retry_replaces_only_changed_bytes(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost completion acknowledgement permits replay without a second charge."""
    writer, peer, reader = workers
    writer.store_artifacts(RUN, {"dir/x": b"old", "y": b"keep"})
    monkeypatch.setattr(writer._store, "update_run", Mock(side_effect=OSError("worker interrupted")))
    writer.update_run(RUN, RunStatus(id=RUN, phase=RunPhase.completed))
    for body in (b"old", b"longer", b"x", b""):
        peer.store_artifacts(RUN, {"dir/x": body})
        assert reader._store.get_user_artifact_bytes(OWNER) == len(body) + 4
        assert writer.list_artifacts(RUN) == peer.list_artifacts(RUN) == {"dir/x": len(body), "y": 4}
        assert reader.get_artifact(RUN, "dir/x") == body
    assert reader.get_artifact(RUN, "y") == b"keep"


def test_replacement_at_cap_and_run_total_across_calls(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """Growth sees the complete run, while same-size replacement needs no extra space."""
    writer, peer, _ = workers
    monkeypatch.setattr(orchestrator.app_settings, "SANDBOX_MAX_ARTIFACT_BYTES_PER_RUN_MB", 1, raising=False)
    monkeypatch.setattr(orchestrator.app_settings, "SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", 1, raising=False)
    mb = 1024 * 1024
    writer.store_artifacts(RUN, {"a": b"a" * mb})
    peer.store_artifacts(RUN, {"a": b"b" * mb})
    assert writer.get_artifact(RUN, "a") == b"b" * mb
    monkeypatch.setattr(orchestrator.app_settings, "SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", 2, raising=False)
    writer.store_artifacts(RUN, {"b": b"x"})
    assert peer.get_artifact(RUN, "b") is None
    assert peer._store.get_user_artifact_bytes(OWNER) == mb


def test_listing_cache_never_serves_old_file_contents(workers: Workers) -> None:
    """Dropped files must not be retained in the worker's listing cache."""
    writer, _, _ = workers
    writer.store_artifacts(RUN, {"x": b"volume" * 4096})
    assert writer.list_artifacts(RUN) == {"x": 6 * 4096}
    artifact = writer.get_artifact_path(RUN, "x")
    assert artifact is not None
    artifact.unlink()
    assert writer.get_artifact(RUN, "x") is None
    assert writer.list_artifacts(RUN) == {}


@pytest.mark.parametrize("failure", ["write", "quota", "publish"])
def test_failed_replacement_keeps_previous_file_and_charge(
    workers: Workers, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Incomplete writes, failed accounting and failed rename never expose partial files."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"dir/x": b"old"})
    with monkeypatch.context() as patch:
        if failure == "quota":
            patch.setattr(
                writer._store, "try_reserve_user_artifact_bytes", Mock(side_effect=sqlite3.OperationalError())
            )
        elif failure == "publish":
            patch.setattr(os, "replace", Mock(side_effect=OSError("failed replace")))
        else:
            original = os.fdopen

            def interrupted(fd: int, mode: str) -> Any:
                with original(fd, mode) as stream:
                    stream.write(b"part")
                raise OSError("disk full")

            patch.setattr(os, "fdopen", interrupted)
        writer.store_artifacts(RUN, {"dir/x": b"replacement"})
    assert peer.get_artifact(RUN, "dir/x") == b"old"
    assert peer.list_artifacts(RUN) == {"dir/x": 3}
    assert peer._store.get_user_artifact_bytes(OWNER) == 3


@pytest.mark.parametrize("failure", ["directory", "stat", "adjustment"])
def test_incomplete_repair_preserves_previous_usage(
    workers: Workers, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """No incomplete scan or refused adjustment should be counted as a successful repair."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"dir/x": b"old"})
    if failure == "directory":
        original_scan = os.scandir

        def scan(path: Any) -> Any:
            if not isinstance(path, int) and Path(path).name == "dir":
                raise PermissionError("incomplete tree")
            return original_scan(path)

        monkeypatch.setattr(os, "scandir", scan)
    elif failure == "stat":
        original_stat = Path.stat

        def lookup(path: Path, **kwargs: Any) -> os.stat_result:
            if path.name == "x":
                raise FileNotFoundError("file disappeared")
            return original_stat(path, **kwargs)

        monkeypatch.setattr(Path, "stat", lookup)
    else:
        writer._store.increment_user_artifact_bytes(OWNER, 7)
        monkeypatch.setattr(peer._store, "increment_user_artifact_bytes", Mock(side_effect=RuntimeError()))
    before = writer._store.get_user_artifact_bytes(OWNER)
    report = peer.reconcile_artifact_usage()
    assert report["corrected_users"] == report["corrected_bytes"] == 0
    assert writer._store.get_user_artifact_bytes(OWNER) == before


def test_two_reconcilers_cannot_undo_pending_publication(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold a real committed reservation open until two peer workers attempt a scan."""
    writer, one, two = workers
    original = writer._store.try_reserve_user_artifact_bytes
    reserved, release = threading.Event(), threading.Event()
    scanning = threading.Barrier(3)

    def pause(*args: Any, **kwargs: Any) -> bool:
        admitted = original(*args, **kwargs)
        reserved.set()
        assert release.wait(10)
        return bool(admitted)

    def reconcile(peer: SandboxOrchestrator) -> dict[str, int]:
        scanning.wait(timeout=10)
        return peer.reconcile_artifact_usage()

    monkeypatch.setattr(writer._store, "try_reserve_user_artifact_bytes", pause)
    with ThreadPoolExecutor(max_workers=3) as pool:
        submission = pool.submit(writer.store_artifacts, RUN, {"x": b"hello"})
        try:
            assert reserved.wait(10)
            scans = [pool.submit(reconcile, peer) for peer in (one, two)]
            scanning.wait(timeout=10)
            wait(scans, timeout=0.5)
        finally:
            release.set()
        submission.result(timeout=10)
        assert sum(task.result(timeout=10)["corrected_users"] for task in scans) == 0
    assert one._store.get_user_artifact_bytes(OWNER) == 5
    assert two.get_artifact(RUN, "x") == b"hello"


def test_repair_counts_only_one_adjustment_for_legacy_files(workers: Workers) -> None:
    """Repair both untracked files and a stale positive balance with no files."""
    writer, one, two = workers
    legacy = writer._artifact_dir(OWNER, RUN)
    legacy.mkdir(parents=True)
    (legacy / "a").write_bytes(b"hello")
    writer._store.increment_user_artifact_bytes("empty", 9)
    with ThreadPoolExecutor(max_workers=2) as pool:
        scans = list(pool.map(lambda peer: peer.reconcile_artifact_usage(), (one, two)))
    assert sum(scan["corrected_bytes"] for scan in scans) == 14
    assert writer._store.get_user_artifact_bytes(OWNER) == 5
    assert writer._store.get_user_artifact_bytes("empty") == 0


def test_ambiguous_reservation_repairs_balance_before_retry(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """Losing a reply after commit must leave the old file and only its charge."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    reserve = writer._store.try_reserve_user_artifact_bytes

    def disconnect(*args: Any) -> bool:
        assert reserve(*args)
        raise ConnectionError("reply lost")

    monkeypatch.setattr(writer._store, "try_reserve_user_artifact_bytes", disconnect)
    writer.store_artifacts(RUN, {"x": b"new bytes"})
    assert peer.get_artifact(RUN, "x") == b"old"
    assert peer._store.get_user_artifact_bytes(OWNER) == 3
    peer.store_artifacts(RUN, {"x": b"new bytes"})
    assert peer._store.get_user_artifact_bytes(OWNER) == 9


@pytest.mark.parametrize("recover", ["repair", "publish"])
def test_recover_abandoned_stage_after_worker_exit(workers: Workers, recover: str) -> None:
    """A dead worker left a complete stage and a committed charge before rename."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    pending = writer._artifact_dir(OWNER, RUN).parent.parent / ".artifact-pending"
    pending.write_bytes(b"unpublished")
    assert writer._store.try_reserve_user_artifact_bytes(OWNER, 8, 100)
    if recover == "repair":
        assert peer.reconcile_artifact_usage()["corrected_bytes"] == 8
    else:
        peer.store_artifacts(RUN, {"x": b"old"})
    assert peer._store.get_user_artifact_bytes(OWNER) == 3
    assert peer.get_artifact(RUN, "x") == b"old"
    assert not pending.exists()


def test_unavailable_root_preserves_usage(workers: Workers, tmp_path: Path) -> None:
    """A missing shared mount must not zero every owner."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    (tmp_path / "files").rename(tmp_path / "detached")
    assert peer.reconcile_artifact_usage()["corrected_users"] == 0
    assert writer._store.get_user_artifact_bytes(OWNER) == 3


def test_replacement_without_dir_fd(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """The portable publication path keeps the same replacement contract."""
    monkeypatch.setattr(orchestrator, "_ARTIFACT_OPENAT_SUPPORTED", False)
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"dir/out": b"original"})
    writer.store_artifacts(RUN, {"dir/out": b"new"})
    assert peer.get_artifact(RUN, "dir/out") == b"new"
    assert peer._store.get_user_artifact_bytes(OWNER) == 3


def test_lowered_caps_allow_only_non_growing_replacements(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """An over-quota run can be retried and shrunk without admitting growth."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    monkeypatch.setenv("SANDBOX_MAX_ARTIFACT_BYTES_PER_RUN_MB", "0")
    monkeypatch.setenv("SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", "0")
    for body in (b"new", b"ok"):
        peer.store_artifacts(RUN, {"x": body})
        assert writer.get_artifact(RUN, "x") == body
        assert writer._store.get_user_artifact_bytes(OWNER) == len(body)
    peer.store_artifacts(RUN, {"x": b"bigger", "y": b"new"})
    assert writer.list_artifacts(RUN) == {"x": 2}
    assert writer._store.get_user_artifact_bytes(OWNER) == 2


def test_recover_interrupted_shrink_before_spending_freed_quota(
    workers: Workers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover the published balance before accepting a second run's reservation."""
    writer, peer, _ = workers
    mb = 1024 * 1024
    monkeypatch.setenv("SANDBOX_MAX_ARTIFACT_BYTES_PER_USER_MB", "1")
    writer._store.put_run(OWNER, RunStatus(id="other", phase=RunPhase.running))
    writer.store_artifacts(RUN, {"x": b"o" * mb})
    pending = writer._artifact_dir(OWNER, RUN).parent.parent / ".artifact-pending"
    pending.write_bytes(b"x")
    assert writer._store.try_reserve_user_artifact_bytes(OWNER, 1 - mb, mb)
    assert writer._store.get_user_artifact_bytes(OWNER) == 1
    peer.store_artifacts("other", {"y": b"unfunded"})
    assert peer.list_artifacts("other") == {}
    assert writer._store.get_user_artifact_bytes(OWNER) == mb
    assert not pending.exists()


@pytest.mark.parametrize("missing", ["runs", "runs-stat", "artifacts"])
def test_partial_scan_does_not_zero_listed_directories(
    workers: Workers, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """An incomplete lookup for an existing directory cannot prove an empty balance."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    original_scan = os.scandir
    original_stat = Path.stat

    def scan(path: Any) -> Any:
        if not isinstance(path, int) and Path(path).name == "runs" and missing == "runs":
            raise FileNotFoundError("incomplete runs scan")
        return original_scan(path)

    def lookup(path: Path, **kwargs: Any) -> os.stat_result:
        if (path.name, missing) in {("artifacts", "artifacts"), ("runs", "runs-stat")}:
            raise FileNotFoundError("incomplete artifacts lookup")
        return original_stat(path, **kwargs)

    monkeypatch.setattr(os, "scandir", scan)
    monkeypatch.setattr(Path, "stat", lookup)
    report = peer.reconcile_artifact_usage()
    assert report["corrected_users"] == report["corrected_bytes"] == 0
    assert writer._store.get_user_artifact_bytes(OWNER) == 3


@pytest.mark.parametrize("retry_cleanup", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_cleanup_recovers_before_republication(
    workers: Workers, monkeypatch: pytest.MonkeyPatch, committed: bool, retry_cleanup: bool
) -> None:
    """A lost debit reply must neither retain nor double-refund a deleted file."""
    writer, peer, reader = workers
    writer._store.put_run(OWNER, RunStatus(id="other", phase=RunPhase.running))
    writer.store_artifacts("other", {"keep": b"keep"})
    writer.store_artifacts(RUN, {"x": b"old"})
    debit = writer._store.increment_user_artifact_bytes

    def disconnect(owner: str, delta: int) -> None:
        if committed:
            debit(owner, delta)
        raise ConnectionError("cleanup acknowledgement lost")

    monkeypatch.setattr(writer._store, "increment_user_artifact_bytes", disconnect)
    writer._remove_run_artifacts(RUN, owner=OWNER)
    assert reader.get_artifact(RUN, "x") is None
    if retry_cleanup:
        peer._remove_run_artifacts(RUN, owner=OWNER)
        assert reader._store.get_user_artifact_bytes(OWNER) == 4
    peer.store_artifacts(RUN, {"x": b"new"})
    assert reader._store.get_user_artifact_bytes(OWNER) == 7
    assert reader.get_artifact("other", "keep") == b"keep"


def test_repair_only_enumerates_shared_root_once(workers: Workers, monkeypatch: pytest.MonkeyPatch) -> None:
    """Database-only owners must not each trigger another full shared-volume listing."""
    writer, peer, _ = workers
    writer.store_artifacts(RUN, {"x": b"old"})
    for index in range(4):
        writer._store.increment_user_artifact_bytes(f"empty-{index}", 5)
    original_scan = os.scandir
    root = writer._artifact_root()
    scans = 0

    def scan(path: Any) -> Any:
        nonlocal scans
        if not isinstance(path, int) and Path(path) == root:
            scans += 1
        return original_scan(path)

    monkeypatch.setattr(os, "scandir", scan)
    assert peer.reconcile_artifact_usage()["corrected_users"] == 4
    assert scans == 1
