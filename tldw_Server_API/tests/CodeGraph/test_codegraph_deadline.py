"""The workspace budget includes discovery, extraction and cross-file resolution."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.models import LanguageInfo
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@pytest.mark.parametrize("file_count", [1, 2], ids=["last-file", "next-file"])
def test_discovery_reduces_extraction_budget_and_defers_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_count: int
) -> None:
    """A slow publication consumes the remaining budget, even for the final file."""
    now = 0.0
    root = tmp_path / "workspace"
    root.mkdir()
    repo = CodeGraphRepository(tmp_path / "graph.db")
    registry = CodeGraphLanguageRegistry()
    indexer = CodeGraphIndexer(
        settings=CodeGraphSettings(max_index_seconds=10), registry=registry, monotonic=lambda: now
    )
    obsolete = root / "obsolete.py"
    obsolete.write_text("x = 0")
    assert indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10).status == "complete"
    obsolete.unlink()
    for i in range(file_count):
        (root / f"new{i}.py").write_text("x = 1")

    lookup = registry.language_for_path
    publish = repo.upsert_file_and_replace_graph

    def slow_discovery(path: Path) -> LanguageInfo | None:
        nonlocal now
        now = 6.0
        return lookup(path)

    def slow_publish(**kwargs: Any) -> None:
        nonlocal now
        publish(**kwargs)
        now += 4.0

    with monkeypatch.context() as patch:
        patch.setattr(registry, "language_for_path", slow_discovery)
        patch.setattr(repo, "upsert_file_and_replace_graph", slow_publish)
        result = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)

    assert result.status == repo.last_index_run().status == "index_timed_out_for_foreground"
    assert result.counters["files_indexed"] == 1
    assert {row.path for row in repo.list_files()} == {"new0.py", "obsolete.py"}
    retried = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)
    assert retried.status == "complete"
    assert retried.counters["files_unchanged"] == 1
    assert {row.path for row in repo.list_files()} == {f"new{i}.py" for i in range(file_count)}


def test_empty_directories_timeout_before_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Directory-only work must stop without waiting for a file to appear."""
    root = tmp_path / "workspace"
    root.mkdir()
    repo = CodeGraphRepository(tmp_path / "graph.db")
    visited: list[Path] = []
    indexer = CodeGraphIndexer(
        settings=CodeGraphSettings(max_index_seconds=3),
        registry=CodeGraphLanguageRegistry(),
        monotonic=lambda: float(len(visited)),
    )
    previous = root / "previous.py"
    previous.write_text("x = 1")
    assert indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10).status == "complete"
    previous.unlink()
    for i in range(40):
        (root / str(i)).mkdir()

    scandir = os.scandir

    def tracked_scan(directory: Path) -> Any:
        visited.append(Path(directory))
        return scandir(directory)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", tracked_scan)
        result = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)

    assert result.status == repo.last_index_run().status == "index_timed_out_for_foreground"
    assert len(visited) == 3
    assert result.counters["files_seen"] == 0
    assert [row.path for row in repo.list_files()] == ["previous.py"]


def test_resolution_uses_remaining_time_and_retries_on_unchanged_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a late import query, defer binding and reference scans to the next sync."""
    now = 10.0
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "caller.py").write_text("from lib import fn\ndef caller(): return fn()\n")
    (root / "lib.py").write_text("def fn(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    registry = CodeGraphLanguageRegistry()
    indexer = CodeGraphIndexer(
        settings=CodeGraphSettings(max_index_seconds=5), registry=registry, monotonic=lambda: now
    )
    lookup = registry.language_for_path
    imports = repo.list_import_nodes
    references = repo.list_references_for_resolution
    scans = 0

    def slow_discovery(path: Path) -> LanguageInfo | None:
        nonlocal now
        now = 14.0
        return lookup(path)

    def slow_imports(**kwargs: Any) -> Any:
        nonlocal now
        now += 1.0
        return imports(**kwargs)

    def track_scans(**kwargs: Any) -> Any:
        nonlocal scans
        scans += 1
        return references(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(registry, "language_for_path", slow_discovery)
        patch.setattr(repo, "list_import_nodes", slow_imports)
        patch.setattr(repo, "list_references_for_resolution", track_scans)
        result = indexer.index_workspace(root, "ws", repo, force=True, languages=None, max_files=10)

    assert result.status == repo.last_index_run().status == "index_timed_out_for_foreground"
    assert result.counters["cross_file_resolution_truncated"] == 1
    assert result.counters["cross_file_import_nodes_scanned"] == 0
    assert scans == 0
    retried = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)
    assert retried.status == "complete"
    assert retried.counters["files_unchanged"] == 2
    target = repo.find_nodes_by_file_and_name(file_path="lib.py", name="fn")[0]
    assert repo.list_callers(target.id)


def test_deadline_during_one_large_directory_stops_entry_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check before building and sorting a whole directory of file names."""
    root = tmp_path / "workspace"
    root.mkdir()
    for i in range(24):
        (root / f"{i}.py").touch()
    repo = CodeGraphRepository(tmp_path / "graph.db")
    seen: list[str] = []
    indexer = CodeGraphIndexer(
        settings=CodeGraphSettings(max_index_seconds=3),
        registry=CodeGraphLanguageRegistry(),
        monotonic=lambda: float(len(seen)),
    )
    scandir = os.scandir

    @contextmanager
    def slow_scan(directory: Path) -> Any:
        def track(entry: os.DirEntry[str]) -> os.DirEntry[str]:
            seen.append(entry.name)
            return entry

        with scandir(directory) as entries:
            yield map(track, entries)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", slow_scan)
        result = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=50)

    assert result.status == "index_timed_out_for_foreground"
    assert len(seen) == 3
    assert repo.counts()["files"] == 0


def test_no_extraction_starts_after_read_consumes_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow source read must not start a new parser invocation past the deadline."""
    now = 0.0
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source.py").write_text("def fn(): pass")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = CodeGraphIndexer(
        settings=CodeGraphSettings(max_index_seconds=2), registry=CodeGraphLanguageRegistry(), monotonic=lambda: now
    )
    read = indexer._read_candidate_content

    def slow_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal now
        now = 2.0
        return read(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(indexer, "_read_candidate_content", slow_read)
        result = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)

    assert result.status == "index_timed_out_for_foreground"
    assert result.counters["files_indexed"] == 0
    assert repo.counts()["files"] == 0
    assert indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10).counters["files_indexed"] == 1


def test_unreadable_entry_does_not_hide_siblings(tmp_path: Path) -> None:
    """A failed directory-entry lookup must not discard the rest of that directory."""
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "valid.py").write_text("def fn(): pass")
    (root / "loop.py").symlink_to("loop.py")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    result = indexer.sync_workspace(root, "ws", repo, languages=None, max_files=10)

    assert result.status == "partial"
    assert result.errors[0].startswith("loop.py:")
    assert [row.path for row in repo.list_files()] == ["valid.py"]
