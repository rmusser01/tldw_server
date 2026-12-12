from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Sandbox.limits import (
    build_limit_audit_metadata,
    cap_output_streams,
    collect_limited_artifacts,
)
from tldw_Server_API.app.core.Sandbox.runners.resource_limits import collect_runner_artifacts


def test_cap_output_streams_preserves_stderr_when_both_streams_are_large() -> None:
    result = cap_output_streams(b"o" * 100, b"e" * 100, max_output_bytes=10)

    assert len(result.stdout) + len(result.stderr) <= 10
    assert result.stdout
    assert result.stderr
    assert result.counters["stdout_truncated"] == 1
    assert result.counters["stderr_truncated"] == 1
    assert result.counters["stdout_bytes_original"] == 100
    assert result.counters["stderr_bytes_original"] == 100


def test_cap_output_streams_reuses_unused_stream_budget() -> None:
    result = cap_output_streams(b"oo", b"e" * 100, max_output_bytes=10)

    assert result.stdout == b"oo"
    assert result.stderr == b"e" * 8
    assert len(result.stdout) + len(result.stderr) == 10


def test_collect_limited_artifacts_skips_file_and_total_limit_excesses(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a-small.txt").write_bytes(b"1234")
    (workspace / "b-too-large.txt").write_bytes(b"123456")
    (workspace / "c-would-total.txt").write_bytes(b"12345")
    (workspace / "ignored.log").write_bytes(b"ignored")
    (workspace / "d-link.txt").symlink_to(workspace / "a-small.txt")

    result = collect_limited_artifacts(
        workspace,
        ["*.txt"],
        max_file_bytes=5,
        max_total_bytes=8,
    )

    assert result.artifacts == {"a-small.txt": b"1234"}
    assert result.counters["artifact_files_collected"] == 1
    assert result.counters["artifact_files_skipped"] >= 2
    assert result.counters["artifact_skip_file_limit"] == 1
    assert result.counters["artifact_skip_total_limit"] == 1
    assert result.counters["artifact_bytes_collected"] == 4


def test_collect_limited_artifacts_bounds_read_after_stale_stat(monkeypatch, tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    artifact = workspace / "growing.txt"
    artifact.write_bytes(b"123456")
    original_fstat = os.fstat

    def _stale_stat(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if stat.S_ISREG(info.st_mode):
            return os.stat_result((*info[:6], 4, *info[7:]))
        return info

    monkeypatch.setattr(os, "fstat", _stale_stat)

    result = collect_limited_artifacts(
        workspace,
        ["*.txt"],
        max_file_bytes=5,
        max_total_bytes=10,
    )

    assert result.artifacts == {}
    assert result.counters["artifact_files_collected"] == 0
    assert result.counters["artifact_files_skipped"] == 1
    assert result.counters["artifact_skip_file_limit"] == 1
    assert result.counters["artifact_bytes_collected"] == 0


def test_collect_limited_artifacts_keeps_matches_inside_workspace(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    nested = workspace / "nested"
    nested.mkdir()
    (nested / "inside.txt").write_bytes(b"ok")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    (nested / "outside-link.txt").symlink_to(outside)

    result = collect_limited_artifacts(
        workspace,
        ["nested/*.txt"],
        max_file_bytes=10,
        max_total_bytes=10,
    )

    assert result.artifacts == {"nested/inside.txt": b"ok"}
    assert result.counters["artifact_files_collected"] == 1
    assert result.counters["artifact_files_skipped"] == 1
    assert result.counters["artifact_skip_symlink"] == 1


def test_collect_limited_artifacts_rejects_symlink_workspace_root(tmp_path) -> None:
    real_workspace = tmp_path / "real-workspace"
    real_workspace.mkdir()
    (real_workspace / "artifact.txt").write_bytes(b"secret")
    workspace_link = tmp_path / "workspace-link"
    workspace_link.symlink_to(real_workspace)

    result = collect_limited_artifacts(
        workspace_link,
        ["*.txt"],
        max_file_bytes=10,
        max_total_bytes=10,
    )

    assert result.artifacts == {}
    assert result.counters["artifact_files_collected"] == 0
    assert result.counters["artifact_files_skipped"] == 1
    assert result.counters["artifact_skip_symlink"] == 1


def test_artifact_nonregular_descriptor_is_never_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a file that became a FIFO at open without waiting on a real pipe."""
    artifact = tmp_path / "output.txt"
    artifact.write_bytes(b"unread")
    original_open, original_fstat, original_fdopen = os.open, os.fstat, os.fdopen
    descriptors: set[int] = set()

    def open_artifact(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = original_open(path, flags, *args, **kwargs)
        if Path(path).name == artifact.name:
            descriptors.add(fd)
            for flag in ("O_NOFOLLOW", "O_NONBLOCK"):
                if hasattr(os, flag) and not flags & getattr(os, flag):
                    pytest.fail(f"missing {flag} at artifact open")
        return fd

    def stat_artifact(fd: int) -> os.stat_result:
        info = original_fstat(fd)
        if fd in descriptors:
            return os.stat_result((stat.S_IFIFO, *info[1:]))
        return info

    def guard_stream(fd: int, *args: Any, **kwargs: Any) -> Any:
        if fd in descriptors:
            pytest.fail("nonregular artifact passed to a reader")
        return original_fdopen(fd, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_artifact)
    monkeypatch.setattr(os, "fstat", stat_artifact)
    monkeypatch.setattr(os, "fdopen", guard_stream)
    result = collect_limited_artifacts(tmp_path, ["*"], max_file_bytes=10, max_total_bytes=10)

    assert result.artifacts == {}
    assert result.counters["artifact_files_skipped"] == result.counters["artifact_skip_nonregular"] == 1
    assert build_limit_audit_metadata(result.counters)["artifact_skip_reasons"] == ["nonregular"]
    assert descriptors
    for fd in descriptors:
        with pytest.raises(OSError):
            original_fstat(fd)


def test_changed_and_unreadable_artifacts_do_not_consume_quota(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a different regular descriptor and a denied open among sorted, valid matches."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("d.txt", "a.txt", "c.txt", "b.txt", "e.txt"):
        (workspace / name).write_bytes(name[0].encode())
    other = tmp_path / "other.txt"
    other.write_bytes(b"x")
    original_open = os.open

    def open_artifact(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == "a.txt":
            return original_open(other, flags)
        if Path(path).name == "b.txt":
            raise PermissionError("unreadable")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_artifact)
    result = collect_limited_artifacts(workspace, ["*.txt"], max_file_bytes=1, max_total_bytes=2)

    assert list(result.artifacts.items()) == [("c.txt", b"c"), ("d.txt", b"d")]
    assert result.counters["artifact_skip_invalid"] == 1
    assert result.counters["artifact_skip_read_error"] == 1
    assert result.counters["artifact_skip_total_limit"] == 1
    assert result.counters["artifact_bytes_collected"] == 2


@pytest.mark.parametrize("portable", [False, True])
def test_replaced_parent_cannot_redirect_artifact_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, portable: bool
) -> None:
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    (nested / "output.txt").write_bytes(b"ok")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "output.txt").write_bytes(b"other")
    original_open = os.open

    def swap_parent(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == "output.txt":
            nested.rename(tmp_path / "original")
            nested.symlink_to(outside, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    if portable:
        monkeypatch.delattr(os, "fwalk", raising=False)
    monkeypatch.setattr(os, "open", swap_parent)
    result = collect_limited_artifacts(workspace, ["nested/*"], max_file_bytes=None, max_total_bytes=None)

    assert nested.is_symlink()
    if hasattr(os, "fwalk"):
        assert result.artifacts == {"nested/output.txt": b"ok"}
    else:
        assert result.artifacts == {}
        assert result.counters["artifact_skip_invalid"] == 1


def test_workspace_replaced_during_resolution_is_not_captured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (other / "output.txt").write_bytes(b"other")
    original_resolve = Path.resolve

    def replace_workspace(path: Path, *args: Any, **kwargs: Any) -> Path:
        if path == workspace and not path.is_symlink():
            workspace.rename(tmp_path / "old")
            workspace.symlink_to(other, target_is_directory=True)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", replace_workspace)
    result = collect_limited_artifacts(workspace, ["*"], max_file_bytes=10, max_total_bytes=10)

    assert result.artifacts == {}
    assert result.counters["artifact_files_skipped"] == 1
    assert result.counters["artifact_skip_invalid"] == 1


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires a POSIX FIFO")
def test_runner_ignores_named_pipe_before_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A known special node must not reach open, even when its size is zero."""
    fifo = tmp_path / "pipe.txt"
    os.mkfifo(fifo)
    (tmp_path / "result.txt").write_bytes(b"ok")
    original_open = os.open

    def guard_open(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == fifo.name:
            pytest.fail("attempted to open a known pipe")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", guard_open)
    result = collect_runner_artifacts(str(tmp_path), ["*.txt"])

    assert result.artifacts == {"result.txt": b"ok"}
    assert result.counters["artifact_skip_nonregular"] == result.counters["artifact_files_skipped"] == 1
    assert result.counters["artifact_bytes_collected"] == 2


def test_tiny_artifact_with_large_budget_does_not_allocate_the_budget(tmp_path: Path) -> None:
    """A configured ceiling above the platform read size remains valid for small files."""
    (tmp_path / "tiny.txt").write_bytes(b"ok")
    result = collect_limited_artifacts(tmp_path, ["*.txt"], max_file_bytes=2**64, max_total_bytes=None)
    assert result.artifacts == {"tiny.txt": b"ok"}
