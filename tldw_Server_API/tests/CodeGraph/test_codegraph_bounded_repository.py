"""Regression tests for bounded CodeGraph traversal and per-file publication."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.models import CodeGraphEdge, CodeGraphNode, CodeGraphUnresolvedRef
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


def _node(key: str) -> CodeGraphNode:
    return CodeGraphNode(key, key, "function", key, key, f"{key}.py", "python")


@pytest.mark.parametrize(
    ("edges", "roots", "direction", "limit", "expected", "truncated"),
    [
        ("AB AC BD CE", "AA", "both", 2, "AB AC", True),
        ("AB AC BD CE", "A", "both", 3, "AB AC BD", True),
        ("AB AC BD CE", "A", "both", 4, "AB AC BD CE", False),
        ("AB AC BD CD DA", "AA", "outgoing", 4, "AB AC BD CD", True),
        ("AB AC BD CD DA", "A", "incoming", 5, "DA BD CD AB AC", False),
        ("AB AC BD CD DA", "BDB", "both", 5, "AB BD CD DA AC", False),
        ("AB BC CA", "A", "both", 3, "AB CA BC", False),
    ],
)
def test_each_frontier_spends_its_budget_on_distinct_edges(
    tmp_path: Path, edges: str, roots: str, direction: str, limit: int, expected: str, truncated: bool
) -> None:
    """Already traversed edges cannot hide a new edge or the extra truncation row."""
    repo = CodeGraphRepository(tmp_path / "graph.db")
    repo.initialize()
    names = edges.split()
    repo.replace_file_graph(
        path="graph.py",
        nodes=[_node(name) for name in sorted(set("".join(names)))],
        edges=[CodeGraphEdge(name, name[0], name[1], "calls", "graph.py", line=i) for i, name in enumerate(names)],
        unresolved_refs=[],
    )
    result = repo.traverse_impact_many(
        tuple(roots), depth=3 if direction in ("incoming", "outgoing") else 2, direction=direction, limit=limit
    )
    assert ([edge["id"] for edge in result.relationships], result.truncated) == (expected.split(), truncated)


@pytest.mark.parametrize("with_refs", [False, True])
def test_new_file_publication_scales_with_file_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_refs: bool, record_property: Callable[[str, str], None]
) -> None:
    """Measure SQLite VM work, including an optional unresolved reference per file."""
    repo = CodeGraphRepository(tmp_path / "graph.db")
    repo.initialize()
    connect = repo._connect
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    def measured() -> sqlite3.Connection:
        conn = connect()
        conn.set_progress_handler(tick, 1)
        return conn

    monkeypatch.setattr(repo, "_connect", measured)
    counts = {}
    for i in range(1, 201):
        key = str(i)
        path = f"{key}.py"
        repo.upsert_file_and_replace_graph(
            path=path,
            language="python",
            size=1,
            content_hash=key,
            modified_at=1.0,
            status="indexed",
            errors=[],
            node_count=1,
            nodes=[_node(key)],
            edges=[CodeGraphEdge(key, key, key, "calls", path)],
            unresolved_refs=[CodeGraphUnresolvedRef(key, "missing", "call", path, 1, 1)] if with_refs else [],
        )
        if i in (50, 100, 200):
            counts[i] = steps
    record_property("sqlite_vm_steps", str(counts))
    assert counts[100] <= 2.4 * counts[50] and counts[200] <= 2.4 * counts[100], counts


@pytest.mark.parametrize("replaced", ["B", "edge"])
def test_standalone_replacement_clears_only_affected_markers(tmp_path: Path, replaced: str) -> None:
    """Replacing an endpoint or just the owning edge file invalidates a reference."""
    repo = CodeGraphRepository(tmp_path / "graph.db")
    repo.initialize()
    for key in "ABC":
        repo.replace_file_graph(
            path=f"{key}.py",
            nodes=[_node(key)],
            edges=[],
            unresolved_refs=[CodeGraphUnresolvedRef("A", dest, "call", "A.py", 1, 1) for dest in "BC"]
            if key == "A"
            else [],
        )
    for ref in repo.list_references_for_resolution():
        target = ref.reference_name
        repo.mark_reference_resolved(
            ref.id,
            edge=CodeGraphEdge("A" + target, "A", target, "calls", "edge.py" if target == "B" else "A.py"),
            resolution_kind="import_binding",
        )
    repo.replace_file_graph(path=f"{replaced}.py", nodes=[], edges=[], unresolved_refs=[])
    refs = {ref.reference_name: ref for ref in repo.list_references_for_resolution(include_resolved=True)}
    assert (refs["B"].resolved_target, refs["B"].resolved_edge, refs["B"].resolved_at, refs["B"].resolution_kind) == (
        None,
        None,
        None,
        None,
    )
    assert (refs["C"].resolved_target, refs["C"].resolved_edge) == ("C", "AC")
    assert [row["target"]["id"] for row in repo.list_callees("A")] == ["C"]


def test_filtered_index_interruption_invalidates_cross_file_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A committed replacement must not require a later resolver sweep to be safe."""
    root = tmp_path / "src"
    root.mkdir()
    (root / "caller.py").write_text("from lib import target\ndef call(): return target()\n")
    target = root / "lib.py"
    target.write_text("def target(): pass\n")
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())
    indexer.sync_workspace(root, "project", repo, languages=None, max_files=10)
    (caller,) = repo.find_nodes_by_file_and_name(file_path="caller.py", name="call")
    assert len(repo.list_callees(caller.id)) == 1

    def stop_before_resolution(scope: str) -> None:
        raise RuntimeError("interrupted before resolution")

    target.write_text("def replacement(): pass\n")
    with monkeypatch.context() as interrupt:
        interrupt.setattr(repo, "resolution_generation", stop_before_resolution)
        with pytest.raises(RuntimeError, match="interrupted before resolution"):
            indexer.sync_workspace(root, "project", repo, languages=["python"], max_files=10)

    assert repo.list_callees(caller.id) == []
    assert "target" in {ref.reference_name for ref in repo.list_references_for_resolution()}
    target.write_text("def target(): pass\n")
    indexer.sync_workspace(root, "project", repo, languages=["python"], max_files=10)
    assert [row["target"]["name"] for row in repo.list_callees(caller.id)] == ["target"]


def test_large_frontier_uses_one_bounded_query_per_hop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Root, frontier and exclusion sets each fit a single bound JSON value."""
    repo = CodeGraphRepository(tmp_path / "graph.db")
    repo.initialize()
    keys = [str(i) for i in range(1200)]
    repo.replace_file_graph(
        path="graph.py",
        nodes=[_node(key) for key in [*keys, "start", "end"]],
        edges=[CodeGraphEdge(key, "start", key, "calls", "graph.py", line=i) for i, key in enumerate(keys)]
        + [CodeGraphEdge("last", keys[-1], "end", "calls", "graph.py", line=len(keys))],
        unresolved_refs=[],
    )
    connect = repo._connect
    queries: list[str] = []

    def bounded() -> sqlite3.Connection:
        conn = connect()
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 12)
        conn.set_trace_callback(queries.append)
        return conn

    monkeypatch.setattr(repo, "_connect", bounded)
    result = repo.traverse_impact("start", depth=2, direction="both", limit=len(keys) + 1)
    assert [edge["id"] for edge in result.relationships] == [*keys, "last"]
    assert not result.truncated
    assert len([sql for sql in queries if sql.lstrip().upper().startswith("SELECT")]) == 4


def test_legacy_resolution_fields_are_added_before_their_indexes(tmp_path: Path) -> None:
    """The original schema had unresolved references without resolution fields."""
    db = tmp_path / "legacy.db"
    repo = CodeGraphRepository(db)
    repo.initialize()
    repo.replace_file_graph(path="A.py", nodes=[_node("A")], edges=[], unresolved_refs=[])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DROP TABLE unresolved_refs")
        conn.execute(
            """CREATE TABLE unresolved_refs (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               from_node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
               reference_name TEXT NOT NULL, reference_kind TEXT NOT NULL, file_path TEXT NOT NULL,
               line INTEGER, column INTEGER, candidates TEXT NOT NULL DEFAULT '[]', language TEXT)"""
        )
        conn.execute(
            "INSERT INTO unresolved_refs (from_node_id,reference_name,reference_kind,file_path) VALUES ('A','B','call','A.py')"
        )
    repo.initialize()
    repo.initialize()
    (ref,) = repo.list_references_for_resolution()
    assert ref.reference_name == "B"
    with closing(sqlite3.connect(db)) as conn, conn:
        indexed = {
            row[0]
            for row in conn.execute(
                "SELECT x.name FROM pragma_index_list('unresolved_refs') i JOIN pragma_index_info(i.name) x ON x.seqno=0"
            )
        }
    assert {"resolved_target", "resolved_edge"} <= indexed

    repo.replace_file_graph(path="B.py", nodes=[_node("B")], edges=[], unresolved_refs=[])
    repo.mark_reference_resolved(
        ref.id, edge=CodeGraphEdge("AB", "A", "B", "calls", "A.py"), resolution_kind="import_binding"
    )
    repo.delete_file("B.py")
    assert repo.list_callees("A") == []
    (cleared,) = repo.list_references_for_resolution()
    assert (cleared.id, cleared.resolved_target, cleared.resolved_edge) == (ref.id, None, None)
