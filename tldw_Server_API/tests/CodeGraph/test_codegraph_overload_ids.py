"""Regression coverage for overloads sharing a line in the same source file."""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.extractors.c_family_extractor import CppTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.csharp_extractor import CSharpTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.java_extractor import JavaTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.kotlin_extractor import KotlinTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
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
        (CppTreeSitterExtractor(), "sample.cpp", b"void f(int i) {} void f(double d) {}", "function"),
        (CSharpTreeSitterExtractor(), "Sample.cs", b"class Sample { void f(int i) {} void f(double d) {} }", "method"),
    ],
)
def test_shared_builder_distinguishes_same_line_declarations(
    extractor: JavaTreeSitterExtractor | KotlinTreeSitterExtractor | CppTreeSitterExtractor | CSharpTreeSitterExtractor,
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
