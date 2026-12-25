"""Cache receipts cover each canonical graph and the exact resolver scope."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    return (
        root,
        CodeGraphRepository(tmp_path / "graph.db"),
        CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry()),
    )


def test_aliases_share_one_extraction_and_keep_forced_language(workspace):
    root, repo, indexer = workspace
    if not load_parser("javascript").available:
        pytest.skip("JavaScript grammar unavailable")
    target = root / "a.py"
    target.write_text("hello(1)\n")
    (root / "z.js").symlink_to(target)

    for force in (True, False, False, True):
        result = indexer.index_workspace(root, "project", repo, force=force, languages=None, max_files=10)
        assert result.status == "complete"
        assert [(row.path, row.language) for row in repo.list_files()] == [("a.py", "javascript")]
        assert result.counters["files_indexed"] == int(force)
    limited = indexer.sync_workspace(root, "project", repo, languages=None, max_files=1)
    assert limited.status == "complete"
    # Filtering still selects only the matching spelling.
    indexer.sync_workspace(root, "project", repo, languages=["python"], max_files=1)
    assert repo.list_files()[0].language == "python"


@pytest.mark.parametrize("languages", [None, ["python"]], ids=["full", "python"])
def test_resolution_includes_caller_published_after_discovery(workspace, monkeypatch, languages):
    root, repo, indexer = workspace
    (root / "lib.py").write_text("def target(): pass\n")
    peer = CodeGraphRepository(repo.db_path)
    read_generation = repo.resolution_generation

    def stop_before_peer_resolution(scope):
        raise RuntimeError("worker stopped after publishing its file graphs")

    def publish_caller_then_read_generation(scope):
        (root / "caller.py").write_text("from lib import target\ndef invoke(): return target()\n")
        with pytest.raises(RuntimeError, match="worker stopped"):
            indexer.sync_workspace(root, "project", peer, languages=languages, max_files=10)
        return read_generation(scope)

    with monkeypatch.context() as race:
        race.setattr(peer, "resolution_generation", stop_before_peer_resolution)
        race.setattr(repo, "resolution_generation", publish_caller_then_read_generation)
        result = indexer.sync_workspace(root, "project", repo, languages=languages, max_files=10)
        assert result.status == "complete"

    warm = indexer.sync_workspace(root, "project", repo, languages=languages, max_files=10)
    assert warm.counters["files_unchanged"] == 2
    assert warm.counters["cross_file_references_scanned"] == 0
    (caller,) = repo.find_nodes_by_file_and_name(file_path="caller.py", name="invoke")
    assert [e["target"]["name"] for e in repo.list_callees(caller.id)] == ["target"]


@pytest.mark.parametrize("inode,ctime_ns", [(0, 1660000000000000013), (42, 1660000000123000000)])
def test_unreliable_file_identity_still_hashes_content(workspace, monkeypatch, inode, ctime_ns):
    root, repo, indexer = workspace
    source = root / "code.py"
    source.write_text("def old(): pass\n")
    original = source.stat()
    path_stat = Path.stat
    fd_stat = os.fstat

    def presented_stat(stat):
        if (stat.st_dev, stat.st_ino) != (original.st_dev, original.st_ino):
            return stat
        return SimpleNamespace(
            st_dev=stat.st_dev,
            st_ino=inode,
            st_size=stat.st_size,
            st_mode=stat.st_mode,
            st_mtime=original.st_mtime,
            st_mtime_ns=original.st_mtime_ns,
            st_ctime_ns=ctime_ns,
        )

    monkeypatch.setattr(Path, "stat", lambda path, **kwargs: presented_stat(path_stat(path, **kwargs)))
    monkeypatch.setattr(os, "fstat", lambda fd: presented_stat(fd_stat(fd)))
    indexer.sync_workspace(root, "project", repo, languages=None, max_files=10)
    source.write_text("def new(): pass\n")
    indexer.sync_workspace(root, "project", repo, languages=None, max_files=10)
    assert repo.find_nodes_by_file_and_name(file_path="code.py", name="new")
