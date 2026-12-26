"""A foreground import budget may split two bindings in the same source file."""

import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.CodeGraph.resolver import CodeGraphReferenceResolver
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@pytest.mark.parametrize("bound", ["import_limit", "deadline"])
def test_bounded_rebinding_replaces_only_the_evaluated_import(tmp_path, monkeypatch, bound):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "lib.py").write_text("def first(): pass\ndef second(): pass\n")
    (workspace / "app.py").write_text(
        "from lib import first as pref\nfrom lib import second as pref_more\n"
        "def a(): return pref()\ndef b(): return pref_more()\n"
    )
    db_path = tmp_path / "graph.db"
    repo = CodeGraphRepository(db_path)
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    def sync():
        result = indexer.index_workspace(workspace, "project", repo, force=False, languages=None, max_files=100)
        assert result.status == "complete"
        return result.counters

    def targets(kind):
        with closing(sqlite3.connect(db_path)) as conn:
            return conn.execute(
                """SELECT e.line, n.file_path FROM edges e JOIN nodes n ON n.id=e.target
                   WHERE e.file_path='app.py' AND e.kind=? AND e.provenance='codegraph_resolver'
                   ORDER BY e.line, n.file_path""",
                (kind,),
            ).fetchall()

    sync()
    assert targets("imports") == [(1, "lib.py"), (2, "lib.py")]
    assert targets("calls") == [(3, "lib.py"), (4, "lib.py")]
    (workspace / "lib").mkdir()
    for name in ("first", "second"):
        (workspace / "lib" / f"{name}.py").write_text("value = 1\n")

    resolve = CodeGraphReferenceResolver.resolve

    now = 0.0
    lookup = repo.find_module_node

    def advance_at_first_target(name, **kwargs):
        nonlocal now
        target = lookup(name, **kwargs)
        if name == "lib.first":
            now = 2.0
        return target

    def capped(resolver, **kwargs):
        if bound == "import_limit":
            kwargs["max_import_nodes"] = 1
        else:
            kwargs.update(deadline_monotonic=1.0, monotonic=lambda: now)
        return resolve(resolver, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(repo, "find_module_node", advance_at_first_target)
        patch.setattr(CodeGraphReferenceResolver, "resolve", capped)
        assert sync()["cross_file_resolution_truncated"] == 1
    assert targets("imports") == [(1, "lib/first.py"), (2, "lib.py")]
    assert targets("calls") == [(4, "lib.py")]

    # No extraction happens here; the incomplete generation must still get a full resolution pass.
    assert sync()["files_indexed"] == 0
    assert targets("imports") == [(1, "lib/first.py"), (2, "lib/second.py")]
    assert targets("calls") == []


def test_warm_retry_preserves_last_binding_when_budget_splits_duplicate_aliases(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text(
        "from first import fn as target\nfrom second import fn as target\ndef caller(): return target()\n"
    )
    (workspace / "second.py").write_text("def fn(): pass\n")
    repo = CodeGraphRepository(tmp_path / "codegraph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    def sync():
        return indexer.sync_workspace(workspace, "project", repo, languages=None, max_files=100)

    def target_paths():
        caller = repo.find_nodes_by_file_and_name(file_path="app.py", name="caller")[0]
        return [edge["target"]["file_path"] for edge in repo.list_callees(caller.id)]

    assert sync().status == "complete"
    assert target_paths() == ["second.py"]
    (workspace / "first.py").write_text("def fn(): pass\n")
    resolve = CodeGraphReferenceResolver.resolve

    def cap(resolver, **kwargs):
        return resolve(resolver, **{**kwargs, "max_import_nodes": 1})

    with monkeypatch.context() as patch:
        patch.setattr(CodeGraphReferenceResolver, "resolve", cap)
        assert sync().counters["cross_file_resolution_truncated"] == 1

    assert sync().counters["files_indexed"] == 0
    assert target_paths() == ["second.py"]
