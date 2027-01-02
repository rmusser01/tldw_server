"""Policy file transactions on shared storage, independent of the HTTP layer."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.Moderation import moderation_service as moderation


def _worker(directory: Path) -> moderation.ModerationService:
    """Open the same policy files in a fresh service."""
    config = {
        "moderation": {
            "enabled": "true",
            "user_overrides_file": str(directory / "users.json"),
            "blocklist_file": str(directory / "rules.txt"),
            "runtime_overrides_file": str(directory / "runtime.json"),
        }
    }
    with patch.object(moderation, "load_and_log_configs", return_value=config):
        return moderation.ModerationService()


def _edit(directory: Path, name: str, barrier: Any, publishing: Any) -> None:
    """Start both editors on the same snapshot and overlap unguarded publications."""
    service = _worker(directory)
    version = service.get_blocklist_state()["version"]
    replace = os.replace

    def pause_replace(src: str, dest: str) -> None:
        # With serialization, only the first publisher will reach this point
        # before the timeout. Without it, both have read the old contents.
        with suppress(threading.BrokenBarrierError):
            publishing[Path(dest).name].wait(timeout=0.5)
        replace(src, dest)

    with patch.object(os, "replace", pause_replace):
        barrier.wait(timeout=20)
        override = service.set_user_override(name, {"enabled": False})
        barrier.wait(timeout=20)
        if name == "alice":
            ok, state = service.append_blocklist_line(version, "second")
        else:
            ok, state = service.delete_blocklist_index(version, 0)
        barrier.wait(timeout=20)
    result = {
        "persisted": override["persisted"],
        "users": sorted(service.list_user_overrides()),
        "ok": ok,
        "conflict": state.get("conflict", False),
        "version": state.get("version"),
    }
    (directory / name).write_text(json.dumps(result), encoding="utf-8")


@pytest.mark.integration
def test_simultaneous_workers_merge_and_compare_under_lock(tmp_path: Path) -> None:
    (tmp_path / "rules.txt").write_text("initial\n", encoding="utf-8")
    reader = _worker(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    publishing = {name: ctx.Barrier(2) for name in ("users.json", "rules.txt")}
    names = ["alice", "bob"]
    workers = [ctx.Process(target=_edit, args=(tmp_path, name, barrier, publishing)) for name in names]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)

    results = [json.loads((tmp_path / name).read_text(encoding="utf-8")) for name in names]
    assert sorted((result["ok"], result["conflict"]) for result in results) == [(False, True), (True, False)]
    assert all(result["persisted"] and result["users"] == names for result in results)
    expected = ["initial", "second"] if results[0]["ok"] else []
    for service in (reader, _worker(tmp_path)):
        assert all(result["version"] == service.get_blocklist_state()["version"] for result in results)
        assert service.get_blocklist_lines() == expected
        assert service.get_effective_policy("alice", surface=None).enabled is False
        assert len(service.get_effective_policy(None, surface=None).block_patterns) == len(expected)
        assert sorted(service.list_user_overrides()) == names


@pytest.mark.unit
def test_stale_delete_and_later_set_do_not_resurrect_users(tmp_path: Path) -> None:
    first, second = _worker(tmp_path), _worker(tmp_path)
    assert first.set_user_override("alice", {"enabled": False})["persisted"]
    assert second.delete_user_override("alice")["persisted"]
    assert first.set_user_override("bob", {"enabled": False})["persisted"]
    assert second.list_user_overrides() == {"bob": {"enabled": False}}
    assert first.get_effective_policy("alice", surface=None).enabled


@pytest.mark.unit
def test_failed_read_never_replaces_committed_policy(tmp_path: Path) -> None:
    service = _worker(tmp_path)
    assert service.set_user_override("alice", {"enabled": False})["persisted"]
    assert service.set_blocklist_lines(["initial"])
    (tmp_path / "users.json").write_text("{", encoding="utf-8")
    (tmp_path / "rules.txt").write_bytes(b"\xff")
    assert service.set_user_override("bob", {"enabled": True})["error_type"] == "persistence"
    assert not service.append_blocklist_line("", "later")[0]
    assert service.list_user_overrides() == {"alice": {"enabled": False}}
    assert len(service.get_effective_policy(None, surface=None).block_patterns) == 1
    assert (tmp_path / "users.json").read_text(encoding="utf-8") == "{"
    assert (tmp_path / "rules.txt").read_bytes() == b"\xff"


@pytest.mark.unit
def test_blocklist_failure_does_not_publish_or_mutate_previous_snapshot(tmp_path: Path) -> None:
    service = _worker(tmp_path)
    assert service.set_blocklist_lines(["initial"])
    snapshot = service.get_effective_policy(None, surface=None)
    with patch.object(os, "replace", side_effect=OSError("failed publication")):
        assert not service.append_blocklist_line("", "later")[0]
    assert service.get_blocklist_lines() == ["initial"]
    assert len(service.get_effective_policy(None, surface=None).block_patterns) == 1
    assert service.append_blocklist_line("", "later")[0]
    assert len(snapshot.block_patterns) == 1


@pytest.mark.unit
def test_in_memory_overrides_stay_local(tmp_path: Path) -> None:
    service = _worker(tmp_path)
    service._user_overrides_path = None
    assert service.set_user_override("alice", {"enabled": False}) == {
        "ok": True, "persisted": False, "override": {"enabled": False},
    }
    assert not service.get_effective_policy("alice", surface=None).enabled
    assert _worker(tmp_path).list_user_overrides() == {}
    assert service.delete_user_override("alice") == {"ok": True, "persisted": False}


@pytest.mark.unit
def test_malformed_sibling_does_not_hide_valid_user_or_allow_destructive_merge(tmp_path: Path) -> None:
    original = '{"alice":{"enabled":false},"invalid":42}'
    path = tmp_path / "users.json"
    path.write_text(original, encoding="utf-8")
    service = _worker(tmp_path)
    assert service.get_effective_policy("alice", surface=None).enabled is False
    assert service.set_user_override("bob", {"enabled": True})["error_type"] == "persistence"
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.unit
def test_lock_timeout_leaves_files_and_worker_state_untouched(tmp_path: Path) -> None:
    service = _worker(tmp_path)
    assert service.set_user_override("alice", {"enabled": False})["persisted"]
    assert service.set_blocklist_lines(["initial"])
    state = service.get_blocklist_state()
    # Exercise the real context manager's timeout exception without a ten-second wait.
    with patch.object(moderation.FileLock, "acquire", return_value=False):
        assert service.set_user_override("bob", {"enabled": True})["error_type"] == "persistence"
        assert service.delete_user_override("alice")["error_type"] == "persistence"
        assert not service.set_blocklist_lines(["replacement"])
        for ok, result in (
            service.append_blocklist_line(state["version"], "second"),
            service.delete_blocklist_index(state["version"], 0),
        ):
            assert not ok and result == {"error": "persist failed"}
    for reader in (service, _worker(tmp_path)):
        assert reader.list_user_overrides() == {"alice": {"enabled": False}}
        assert reader.get_blocklist_state() == state
        assert not reader.get_effective_policy("alice", surface=None).enabled
        assert len(reader.get_effective_policy(None, surface=None).block_patterns) == 1


@pytest.mark.unit
def test_file_lock_wait_and_debounce_do_not_stall_evaluation_limits_or_policy_reads(tmp_path: Path) -> None:
    """#4705: holding _policy_file_lock or sleeping on debounce must not block self._lock readers."""
    service = _worker(tmp_path)
    assert service.set_blocklist_lines(["initial"])
    assert service.set_user_override("alice", {"enabled": False})["persisted"]

    in_lock = threading.Event()
    release_lock = threading.Event()
    original_lock = moderation._policy_file_lock

    class _BlockingLock:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            in_lock.set()
            assert release_lock.wait(timeout=5)
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc, tb)

    def _wrapped_lock(path: str) -> Any:
        return _BlockingLock(original_lock(path))

    # 1. Blocklist edit stalled waiting for cross-process FileLock must not stall readers.
    with patch.object(moderation, "_policy_file_lock", _wrapped_lock):
        writer_result: list[bool] = []
        writer = threading.Thread(target=lambda: writer_result.append(service.set_blocklist_lines(["updated"])))
        writer.start()
        try:
            assert in_lock.wait(timeout=2)
            reader_done = threading.Event()

            def _read() -> None:
                limits = service._evaluation_limits()
                assert limits.max_scan_chars > 0
                pol = service.get_effective_policy("alice", surface=None)
                assert pol.enabled is False
                reader_done.set()

            reader = threading.Thread(target=_read)
            reader.start()
            assert reader_done.wait(timeout=1.0), "self._lock was stalled during blocklist FileLock wait"
            reader.join(timeout=1.0)
        finally:
            release_lock.set()
            writer.join(timeout=5.0)
        assert writer_result == [True]

    # 2. User-override edit stalled waiting for FileLock must also not stall readers.
    in_lock.clear()
    release_lock.clear()
    with patch.object(moderation, "_policy_file_lock", _wrapped_lock):
        override_result: list[dict[str, object]] = []
        writer = threading.Thread(
            target=lambda: override_result.append(service.set_user_override("bob", {"enabled": False}))
        )
        writer.start()
        try:
            assert in_lock.wait(timeout=2)
            reader_done = threading.Event()

            def _read_override() -> None:
                limits = service._evaluation_limits()
                assert limits.max_scan_chars > 0
                pol = service.get_effective_policy("alice", surface=None)
                assert pol.enabled is False
                reader_done.set()

            reader = threading.Thread(target=_read_override)
            reader.start()
            assert reader_done.wait(timeout=1.0), "self._lock was stalled during user-override FileLock wait"
            reader.join(timeout=1.0)
        finally:
            release_lock.set()
            writer.join(timeout=5.0)
        assert override_result and override_result[0]["persisted"] is True

    # 3. Debounce sleep inside _publish_blocklist must also not stall self._lock readers.
    service._write_debounce_ms = 500
    in_sleep = threading.Event()
    release_sleep = threading.Event()

    def _gated_sleep(_seconds: float) -> None:
        in_sleep.set()
        assert release_sleep.wait(timeout=5)

    with patch.object(moderation.time, "sleep", _gated_sleep):
        debounce_result: list[bool] = []
        writer = threading.Thread(target=lambda: debounce_result.append(service.set_blocklist_lines(["debounced"])))
        writer.start()
        try:
            assert in_sleep.wait(timeout=2)
            reader_done = threading.Event()

            def _read_during_debounce() -> None:
                limits = service._evaluation_limits()
                assert limits.max_scan_chars > 0
                pol = service.get_effective_policy("alice", surface=None)
                assert pol.enabled is False
                reader_done.set()

            reader = threading.Thread(target=_read_during_debounce)
            reader.start()
            assert reader_done.wait(timeout=1.0), "self._lock was stalled during blocklist debounce sleep"
            reader.join(timeout=1.0)
        finally:
            release_sleep.set()
            writer.join(timeout=5.0)
        assert debounce_result == [True]
