"""Regression coverage for overloads sharing a line in the same source file."""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.extractors.c_family_extractor import CppTreeSitterExtractor, CTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.csharp_extractor import CSharpTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.java_extractor import JavaTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.kotlin_extractor import KotlinTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.models import allocate_node_identity, make_node_id
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


def test_java_overloads_keep_distinct_calls_and_references_across_reindex(tmp_path: Path) -> None:
    """The database must retain each method, but never guess a target for f(1)."""
    if not load_parser("java").available:
        pytest.skip("tree-sitter-java parser is not available")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "Sample.java").write_text(
        "class Sample { void f(int i) { helper(); Math.abs(i); } void f(String s) { helper(); s.trim(); } "
        "void helper() {} void run() { f(1); } }",
        encoding="utf-8",
    )
    repo = CodeGraphRepository(tmp_path / "codegraph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings.from_mapping({}), registry=CodeGraphLanguageRegistry())

    indexed_ids = []
    for _ in range(2):
        result = indexer.index_workspace(workspace, "ws", repo, force=True, languages=None, max_files=10)
        assert result.status == "complete"
        methods = repo.search_nodes("Sample.f", kind="method")
        assert len(methods) == 2
        first, second = sorted(methods, key=lambda method: method.start_column or 0)
        assert first.id != second.id
        assert first.identity_key != second.identity_key
        indexed_ids.append((first.id, second.id))

        helper = repo.find_node_by_symbol("helper")
        caller = repo.find_node_by_symbol("run")
        assert helper is not None and caller is not None
        # Known pre-fix IDs for an ordinary method and the original declaration.
        assert helper.id == "node_fd41ffed0fc6dba982950df8b8e85912"
        assert first.id == "node_212a17953ba15a89eeda7a3b0055b8af"
        assert {row["source"]["id"] for row in repo.list_callers(helper.id)} == {first.id, second.id}
        assert repo.list_callees(caller.id) == []
        assert {(ref.from_node_id, ref.reference_name) for ref in repo.list_references_for_resolution()} == {
            (first.id, "Math.abs"),
            (second.id, "s.trim"),
            (caller.id, "f"),
        }

    assert indexed_ids[0] == indexed_ids[1]

    # Verify unchanged incremental pass preserves overload nodes and deterministic SQL ordering.
    unchanged = indexer.index_workspace(workspace, "ws", repo, force=False, languages=None, max_files=10)
    assert unchanged.status == "complete"
    assert unchanged.counters["files_unchanged"] == 1
    ordered_methods = repo.search_nodes("Sample.f", kind="method")
    assert [(m.id, m.start_column) for m in ordered_methods] == [
        (indexed_ids[0][0], ordered_methods[0].start_column),
        (indexed_ids[0][1], ordered_methods[1].start_column),
    ]
    assert (ordered_methods[0].start_column or 0) < (ordered_methods[1].start_column or 0)


@pytest.mark.parametrize(
    ("extractor", "path", "source", "kind"),
    [
        (
            JavaTreeSitterExtractor(),
            "Sample.java",
            b"class Sample { Sample() {} Sample(int i) {} Sample(double d) {} }",
            "constructor",
        ),
        (KotlinTreeSitterExtractor(), "sample.kt", b"fun f(i: Int) {} ; fun f(s: String) {}", "function"),
        (CTreeSitterExtractor(), "sample.c", b"void f(int i) {} void f(double d) {}", "function"),
        (CppTreeSitterExtractor(), "sample.cpp", b"void f(int i) {} void f(double d) {}", "function"),
        (CSharpTreeSitterExtractor(), "Sample.cs", b"class Sample { void f(int i) {} void f(double d) {} }", "method"),
    ],
)
def test_shared_builder_distinguishes_same_line_declarations(
    extractor: (
        JavaTreeSitterExtractor
        | KotlinTreeSitterExtractor
        | CTreeSitterExtractor
        | CppTreeSitterExtractor
        | CSharpTreeSitterExtractor
    ),
    path: str,
    source: bytes,
    kind: str,
) -> None:
    """A third declaration must also get its own identity before call resolution."""
    if not load_parser(extractor.language_id).available:
        pytest.skip(f"tree-sitter parser for {extractor.language_id} is not available")
    result = extractor.extract(workspace_key="ws", file_path=path, source=source)
    assert not result.errors
    declarations = [node for node in result.nodes if node.kind == kind]
    assert len(declarations) == (3 if kind == "constructor" else 2)
    assert len({node.id for node in declarations}) == len(declarations)
    assert len({node.identity_key for node in declarations}) == len(declarations)


def test_python_js_and_ts_same_line_collisions_index_without_integrity_error(tmp_path: Path) -> None:
    """Same-line imports/declarations in Python, JS, and TS must not abort index_workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "imports.py").write_text(
        "import os as a, os as b\nfrom pkg import item as x, item as y\nimport sys; import sys\n",
        encoding="utf-8",
    )
    expected_files = {"imports.py"}
    if load_parser("javascript").available:
        (workspace / "dup.js").write_text(
            'function f() {} function f() {}\nimport { a } from "./x"; import { a } from "./x";\n',
            encoding="utf-8",
        )
        expected_files.add("dup.js")
    if load_parser("typescript").available:
        (workspace / "merge.ts").write_text(
            "interface A { x: number; } interface A { y: string; }\nenum E { A } enum E { B }\n",
            encoding="utf-8",
        )
        expected_files.add("merge.ts")

    repo = CodeGraphRepository(tmp_path / "codegraph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings.from_mapping({}), registry=CodeGraphLanguageRegistry())
    result = indexer.index_workspace(workspace, "ws", repo, force=True, languages=None, max_files=10)
    assert result.status == "complete"
    assert result.counters["errors"] == 0
    files = repo.list_files(limit=10)
    assert {item.path for item in files} == expected_files
    assert all(item.status == "indexed" and item.node_count > 1 for item in files)


def test_allocate_node_identity_handles_column_zero_and_same_column_duplicates() -> None:
    seen: set[str] = set()
    first_id, first_key = allocate_node_identity(seen, "ws", "python", "a.py", "import", "os", 1, 0)
    second_id, second_key = allocate_node_identity(seen, "ws", "python", "a.py", "import", "os", 1, 0)
    third_id, third_key = allocate_node_identity(seen, "ws", "python", "a.py", "import", "os", 1, 0)
    assert first_id == make_node_id("ws", "python", "a.py", "import", "os", 1)
    assert second_id == make_node_id("ws", "python", "a.py", "import", "os", 1, collision_column=0)
    assert len({first_id, second_id, third_id}) == 3
    assert len({first_key, second_key, third_key}) == 3
