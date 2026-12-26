"""Incremental indexing preserves unchanged graphs while their dependencies evolve."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.CodeGraph import incremental, indexer as codegraph_indexer
from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.resolver import CodeGraphReferenceResolver
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


def make_indexer() -> CodeGraphIndexer:
    return CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())


def sync(indexer, root, repo, *, force=False):
    result = indexer.index_workspace(root, "project", repo, force=force, languages=None, max_files=100)
    assert result.status == "complete"
    return result


def test_unchanged_sync_and_force_count_actual_parses_and_writes(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    for name in ("a", "b", "c"):
        (root / f"{name}.py").write_text(f"def {name}(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    sync(make_indexer(), root, repo)
    indexer = make_indexer()
    parse = Mock(wraps=indexer._extract)
    replace = Mock(wraps=repo.upsert_file_and_replace_graph)
    monkeypatch.setattr(indexer, "_extract", parse)
    monkeypatch.setattr(repo, "upsert_file_and_replace_graph", replace)
    result = indexer.sync_workspace(root, "project", repo, languages=None, max_files=100)
    assert result.status == "complete"
    assert (parse.call_count, replace.call_count) == (0, 0)
    assert result.counters["files_unchanged"] == 3
    assert result.counters["cross_file_import_nodes_scanned"] == result.counters["cross_file_references_scanned"] == 0
    sync(indexer, root, repo, force=True)
    assert (parse.call_count, replace.call_count) == (3, 3)


def test_legacy_graphs_and_changed_parser_generation_rebuild_once(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    (root / "app.py").write_text("answer = 1\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    sync(indexer, root, repo)
    with closing(sqlite3.connect(repo.db_path)) as conn:
        conn.executescript("DROP TABLE file_extractions; DROP TABLE resolution_state;")
    parse = Mock(wraps=indexer._extract)
    monkeypatch.setattr(indexer, "_extract", parse)
    assert sync(indexer, root, repo).counters["files_indexed"] == 1
    assert sync(indexer, root, repo).counters["files_unchanged"] == 1
    monkeypatch.setattr(incremental, "EXTRACTION_VERSION", incremental.EXTRACTION_VERSION + 1)
    assert sync(indexer, root, repo).counters["files_indexed"] == 1
    assert parse.call_count == 2


def test_warm_sync_retries_truncated_resolution_without_reparsing(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    (root / "app.py").write_text("def entry(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    resolve = CodeGraphReferenceResolver.resolve
    calls = []

    def limited(resolver, **kwargs):
        calls.append(kwargs["source_file_paths"])
        return replace(resolve(resolver, **kwargs), truncated=len(calls) == 1)

    monkeypatch.setattr(CodeGraphReferenceResolver, "resolve", limited)
    assert sync(indexer, root, repo).counters["cross_file_resolution_truncated"] == 1
    assert sync(indexer, root, repo).counters["files_indexed"] == 0
    assert sync(indexer, root, repo).counters["files_indexed"] == 0
    assert calls == [None, None]


def test_only_the_upgraded_extractor_rebuilds_previously_successful_files(tmp_path, monkeypatch):
    indexer = make_indexer()
    if not load_parser("javascript").available:
        pytest.skip("JavaScript grammar unavailable")
    root = tmp_path / "source"
    root.mkdir()
    (root / "demo.py").write_text("def demo(): pass\n")
    (root / "demo.js").write_text("export function demo() {}\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")

    sync(indexer, root, repo)
    assert sync(indexer, root, repo).counters["files_unchanged"] == 2
    extractor = indexer._extractors["python"]
    monkeypatch.setattr(extractor, "extraction_version", getattr(extractor, "extraction_version", 1) + 1, raising=False)
    parse = Mock(wraps=indexer._extract)
    monkeypatch.setattr(indexer, "_extract", parse)
    result = sync(indexer, root, repo)
    assert result.counters["files_unchanged"] == 1
    assert [call.args[1].relative_path for call in parse.call_args_list] == ["demo.py"]
    assert sync(indexer, root, repo).counters["files_unchanged"] == 2


def test_unchanged_caller_rebinds_after_target_change_delete_and_rename(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    (root / "caller.py").write_text("from lib import target\ndef call(): return target()\n")
    target = root / "lib.py"
    target.write_text("def target(): return 1\n")
    (root / "other.py").write_text("class Other: pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    parse = Mock(wraps=indexer._extract)
    monkeypatch.setattr(indexer, "_extract", parse)
    sync(indexer, root, repo)
    caller = repo.find_nodes_by_file_and_name(file_path="caller.py", name="call")[0]

    def assert_targets(paths):
        assert [row["target"]["file_path"] for row in repo.list_callees(caller.id)] == paths

    assert_targets(["lib.py"])
    parse.reset_mock()
    target.write_text("\ndef target(): return 2\n")
    sync(indexer, root, repo)
    assert_targets(["lib.py"])
    target.rename(root / "renamed.py")
    sync(indexer, root, repo)
    assert_targets([])
    (root / "renamed.py").unlink()
    sync(indexer, root, repo)
    assert_targets([])
    target.write_text("def target(): pass\n")
    sync(indexer, root, repo)
    assert_targets(["lib.py"])
    assert [call.args[1].relative_path for call in parse.call_args_list] == ["lib.py", "renamed.py", "lib.py"]


def test_touch_updates_file_observation_without_replacing_its_graph(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "code.py"
    path.write_text("def same(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    sync(indexer, root, repo)
    original = repo.list_files()[0]
    writes = Mock(wraps=repo.upsert_file_and_replace_graph)
    monkeypatch.setattr(repo, "upsert_file_and_replace_graph", writes)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

    assert sync(indexer, root, repo).counters["files_unchanged"] == 1
    current = repo.list_files()[0]
    assert current.modified_at == path.stat().st_mtime
    assert current.content_hash == original.content_hash
    writes.assert_not_called()


def test_preserved_mtime_does_not_hide_same_length_source_edit(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "code.py"
    path.write_text("def old(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    sync(indexer, root, repo)
    st = path.stat()
    path.write_text("def new(): pass\n")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    sync(indexer, root, repo)
    assert repo.find_nodes_by_file_and_name(file_path="code.py", name="new")
    assert not repo.find_nodes_by_file_and_name(file_path="code.py", name="old")


def test_racy_stat_margin_defers_stat_key_until_aged(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "code.py"
    path.write_text("def old(): pass\n")
    original = path.stat()
    tick_ns = 1_700_000_000_000_000_123
    now_ns = tick_ns + 1_000_000  # 1ms into the same coarse kernel tick
    path_stat = Path.stat
    fd_stat = os.fstat

    def coarse_stat(stat):
        if (stat.st_dev, stat.st_ino) != (original.st_dev, original.st_ino):
            return stat
        return SimpleNamespace(
            st_dev=stat.st_dev,
            st_ino=original.st_ino or 42,
            st_size=stat.st_size,
            st_mode=stat.st_mode,
            st_mtime=tick_ns / 1_000_000_000,
            st_mtime_ns=tick_ns,
            st_ctime_ns=tick_ns,
        )

    monkeypatch.setattr(Path, "stat", lambda self, **kwargs: coarse_stat(path_stat(self, **kwargs)))
    monkeypatch.setattr(os, "fstat", lambda fd: coarse_stat(fd_stat(fd)))
    monkeypatch.setattr(codegraph_indexer.time, "time_ns", lambda: now_ns)

    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    sync(indexer, root, repo)
    assert repo.cached_extractions(["code.py"])["code.py"].stat_key == ""

    # Same-length in-place edit within the same coarse tick keeps identical stat fields and non-zero ns remainder.
    path.write_text("def new(): pass\n")
    sync(indexer, root, repo)
    assert repo.find_nodes_by_file_and_name(file_path="code.py", name="new")
    assert not repo.find_nodes_by_file_and_name(file_path="code.py", name="old")
    assert repo.cached_extractions(["code.py"])["code.py"].stat_key == ""

    # Once aged beyond the racy-stat margin, an unchanged sync hashes once, persists stat_key via
    # refresh_file_observation (without reparsing or replacing the graph), and enables the stat fast path.
    now_ns = tick_ns + codegraph_indexer._RACY_STAT_MARGIN_NS + 1
    parse = Mock(wraps=indexer._extract)
    replace_graph = Mock(wraps=repo.upsert_file_and_replace_graph)
    refresh = Mock(wraps=repo.refresh_file_observation)
    hash_bytes = Mock(wraps=CodeGraphIndexer._hash_bytes)
    monkeypatch.setattr(indexer, "_extract", parse)
    monkeypatch.setattr(repo, "upsert_file_and_replace_graph", replace_graph)
    monkeypatch.setattr(repo, "refresh_file_observation", refresh)
    monkeypatch.setattr(CodeGraphIndexer, "_hash_bytes", staticmethod(hash_bytes))

    aged = sync(indexer, root, repo)
    assert aged.counters["files_unchanged"] == 1
    assert (parse.call_count, replace_graph.call_count, refresh.call_count, hash_bytes.call_count) == (0, 0, 1, 1)
    assert repo.cached_extractions(["code.py"])["code.py"].stat_key

    # Subsequent sync uses the persisted stat_key fast path without hashing or rewriting observations.
    settled = sync(indexer, root, repo)
    assert settled.counters["files_unchanged"] == 1
    assert (parse.call_count, replace_graph.call_count, refresh.call_count) == (0, 0, 1)
    if os.name == "posix":
        assert hash_bytes.call_count == 1


def test_new_module_shadows_existing_symbol_for_an_unchanged_python_importer(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "lib.py").write_text("def target(): pass\n")
    (root / "caller.py").write_text("from lib import target\ndef call(): return target()\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = make_indexer()
    sync(indexer, root, repo)
    caller = repo.find_nodes_by_file_and_name(file_path="caller.py", name="call")[0]
    assert len(repo.list_callees(caller.id)) == 1
    (root / "lib").mkdir()
    module = root / "lib" / "target.py"
    module.write_text("value = 1\n")
    sync(indexer, root, repo)
    assert repo.list_callees(caller.id) == []
    module.unlink()
    sync(indexer, root, repo)
    assert [e["target"]["file_path"] for e in repo.list_callees(caller.id)] == ["lib.py"]


def test_js_importer_reacts_to_alias_and_new_preferred_target(tmp_path, monkeypatch):
    indexer = make_indexer()
    if not load_parser("typescript").available:
        pytest.skip("TypeScript grammar unavailable")
    root = tmp_path / "source"
    root.mkdir()
    (root / "caller.ts").write_text('import { f } from "@/impl"; export function run() { return f(); }\n')
    config = root / "tsconfig.json"
    for folder in ("one", "two"):
        path = root / folder / "impl"
        path.mkdir(parents=True)
        (path / "index.ts").write_text("export function f() {}\n")

    def alias(directory):
        config.write_text('{"compilerOptions":{"paths":{"@/*":["' + directory + '/*"]}}}')
    alias("one")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    sync(indexer, root, repo)
    caller = repo.find_nodes_by_file_and_name(file_path="caller.ts", name="run")[0]

    def target_path():
        return [e["target"]["file_path"] for e in repo.list_callees(caller.id)]

    assert target_path() == ["one/impl/index.ts"]
    parse = Mock(wraps=indexer._extract)
    monkeypatch.setattr(indexer, "_extract", parse)
    alias("two")
    sync(indexer, root, repo)
    assert target_path() == ["two/impl/index.ts"]
    assert parse.call_count == 1
    (root / "two" / "impl.ts").write_text("export function f() {}\n")
    sync(indexer, root, repo)
    assert target_path() == ["two/impl.ts"]
    assert parse.call_count == 3

    config.write_bytes(b"\xff")
    result = indexer.sync_workspace(root, "project", repo, languages=None, max_files=100)
    warm_statuses = {row.path: row.status for row in repo.list_files()}
    assert result.counters["errors"] == len(warm_statuses)
    assert set(warm_statuses.values()) == {"extraction_failed"}
    cold = CodeGraphRepository(tmp_path / "cold.db")
    sync(indexer, root, cold, force=True)
    assert warm_statuses == {row.path: row.status for row in cold.list_files()}
    alias("one")
    sync(indexer, root, repo)
    assert target_path() == ["one/impl/index.ts"]
