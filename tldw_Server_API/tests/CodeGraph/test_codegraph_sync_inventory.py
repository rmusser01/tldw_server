"""Regression tests for CodeGraph inventory loss and file eligibility transitions."""

import errno
import os
from pathlib import Path

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.dependencies import DependencyHealth
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@pytest.fixture
def graph(tmp_path):
    workspace = tmp_path / "workspace"
    pkg = workspace / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "target.py").write_text("def helper():\n    return 4\n", encoding="utf-8")
    (workspace / "caller.py").write_text(
        "from pkg.target import helper\n\ndef entry():\n    return helper()\n", encoding="utf-8"
    )
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(max_file_size_bytes=128), registry=CodeGraphLanguageRegistry())
    result = indexer.index_workspace(workspace, "ws", repo, force=True, languages=None, max_files=10)
    assert result.status == "complete"
    target = repo.find_nodes_by_file_and_name(file_path="pkg/target.py", name="helper")[0]
    assert repo.list_callers(target.id)
    return workspace, repo, indexer, target


def test_missing_grammar_keeps_present_files_and_prunes_confirmed_removals(tmp_path):
    if not load_parser("javascript").available:
        pytest.skip("Initial JavaScript index requires tree-sitter-javascript")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "entry.js").write_text("export function keep() { return 1; }", encoding="utf-8")
    removed = workspace / "old.py"
    removed.write_text("def gone(): pass", encoding="utf-8")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    settings = CodeGraphSettings()
    indexer = CodeGraphIndexer(settings=settings, registry=CodeGraphLanguageRegistry())
    assert indexer.sync_workspace(workspace, "ws", repo, languages=None, max_files=5).status == "complete"
    original = repo.find_nodes_by_file_and_name(file_path="entry.js", name="keep")[0]

    removed.unlink()
    (workspace / "new.py").write_text("def added(): pass", encoding="utf-8")
    health = DependencyHealth(available=True, missing=("tree_sitter_javascript",), present=("tree_sitter",))
    partial_indexer = CodeGraphIndexer(settings=settings, registry=CodeGraphLanguageRegistry(health))
    result = partial_indexer.sync_workspace(workspace, "ws", repo, languages=None, max_files=1)
    assert result.status == "partial"
    assert repo.get_node(original.id) == original
    assert not repo.find_nodes_by_file_and_name(file_path="old.py", name="gone")
    assert repo.find_nodes_by_file_and_name(file_path="new.py", name="added")


@pytest.mark.parametrize("failure", ["directory", "stat", "read", "caller_read", "extractor"])
@pytest.mark.parametrize("languages", [None, ["python"]], ids=["full", "filtered"])
def test_partial_sync_preserves_last_observed_graph(graph, monkeypatch, failure, languages):
    workspace, repo, indexer, target = graph
    affected = "caller.py" if failure == "caller_read" else target.file_path
    path = workspace / affected
    before = next(row for row in repo.list_files() if row.path == affected)
    with monkeypatch.context() as patch:
        if failure == "directory":
            scandir = os.scandir

            def fail_directory(directory):
                if directory == str(path.parent) or directory == path.parent:
                    raise PermissionError(errno.EACCES, "denied", str(directory))
                return scandir(directory)

            patch.setattr(os, "scandir", fail_directory)
        elif failure == "extractor":
            patch.delitem(indexer._extractors, "python")
        else:
            method_name = "stat" if failure == "stat" else "open"
            original = getattr(Path, method_name)

            def fail_target(self, *args, **kwargs):
                if self == path:
                    raise PermissionError(errno.EACCES, "denied", str(path))
                return original(self, *args, **kwargs)

            patch.setattr(Path, method_name, fail_target)
        result = indexer.sync_workspace(workspace, "ws", repo, languages=languages, max_files=10)
    assert repo.get_node(target.id) == target
    assert repo.list_callers(target.id)
    assert next(row for row in repo.list_files() if row.path == affected) == before
    assert result.status == repo.last_index_run().status == "partial"
    assert result.counters["dependency_missing_language_skipped" if failure == "extractor" else "errors"] > 0

    (workspace / target.file_path).unlink()
    assert indexer.sync_workspace(workspace, "ws", repo, languages=None, max_files=10).status == "complete"
    assert repo.get_node(target.id) is None


@pytest.mark.parametrize(("contents", "status"), [(b"\0binary", "binary"), (b"x" * 129, "too_large")])
def test_ineligible_source_clears_graph_and_recovers(graph, contents, status):
    workspace, repo, indexer, target = graph
    source = workspace / target.file_path
    previous = source.read_bytes()
    source.write_bytes(contents)
    result = indexer.sync_workspace(workspace, "ws", repo, languages=None, max_files=10)
    row = next(row for row in repo.list_files() if row.path == target.file_path)
    assert result.status == "complete"
    assert (row.status, row.node_count, row.size) == (status, 0, len(contents))
    assert not repo.search_nodes("helper", kind="function")
    assert not repo.list_callers(target.id)
    assert repo.counts()["unresolved_refs"] == 1

    source.write_bytes(previous)
    assert indexer.sync_workspace(workspace, "ws", repo, languages=None, max_files=10).status == "complete"
    assert next(row for row in repo.list_files() if row.path == target.file_path).status == "indexed"
    assert repo.find_nodes_by_file_and_name(file_path=target.file_path, name="helper") == [target]
    assert repo.list_callers(target.id)
