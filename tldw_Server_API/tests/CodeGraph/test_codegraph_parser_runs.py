"""Check native parser lifetimes through normal CodeGraph index and sync runs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.extractors import tree_sitter_loader as loader
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


def _grammar(language: str) -> Any:
    """Get a native grammar handle before instrumenting construction."""
    result = loader.load_parser(language)
    if result.missing:
        pytest.skip(f"Optional parser missing: {result.missing}")
    assert result.available, result.error
    return result.parser.language


def _record_parsers(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record real native parser constructions, including any availability probes."""
    import tree_sitter

    constructed = []
    parser = tree_sitter.Parser

    def record(grammar: Any) -> Any:
        instance = parser(grammar)
        constructed.append(instance)
        return instance

    monkeypatch.setattr(tree_sitter, "Parser", record)
    return constructed


def test_java_only_index_constructs_one_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    java = _grammar("java")
    root = tmp_path / "src"
    root.mkdir()
    for i in range(8):
        (root / f"Item{i}.java").write_text(f"class Item{i} {{}}")
    repo = CodeGraphRepository(tmp_path / "index.db")
    parsers = _record_parsers(monkeypatch)
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    result = indexer.index_workspace(root, "java", repo, force=True, languages=None, max_files=8)

    assert result.status == "complete"
    assert len(repo.list_files(limit=10)) == 8
    assert [p.language for p in parsers] == [java]


def test_sync_reuses_only_matching_grammars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources = {
        "ts": "export interface Item { id: string }",
        "tsx": "export function Card() { return <div />; }",
        "c": "int value(void) { return 1; }",
        "cpp": "namespace demo { class Item {}; }",
    }
    expected = Counter(_grammar(lang) for lang in ("typescript", "tsx", "c", "cpp"))
    root = tmp_path / "src"
    root.mkdir()
    for ext, source in sources.items():
        for n in range(2):
            (root / f"item{n}.{ext}").write_text(source)
    repo = CodeGraphRepository(tmp_path / "index.db")
    parsers = _record_parsers(monkeypatch)
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    result = indexer.sync_workspace(root, "mixed", repo, languages=None, max_files=8)

    assert result.status == "complete"
    assert Counter(p.language for p in parsers) == expected
    assert all(file.node_count > 0 for file in repo.list_files(limit=10))


def test_overlapping_runs_on_one_indexer_use_distinct_parsers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    java = _grammar("java")
    root = tmp_path / "src"
    root.mkdir()
    (root / "A.java").write_text("class A {}")
    (root / "B.java").write_text("class B {}")
    parsers = _record_parsers(monkeypatch)
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())
    discover = indexer._discover_candidates
    ready = Barrier(2, timeout=10)

    def overlap(*args: Any, **kwargs: Any) -> Any:
        candidates = discover(*args, **kwargs)
        ready.wait()
        return candidates

    monkeypatch.setattr(indexer, "_discover_candidates", overlap)

    def run(key: str) -> str:
        repo = CodeGraphRepository(tmp_path / f"{key}.db")
        return indexer.sync_workspace(root, key, repo, languages=None, max_files=2).status

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert list(workers.map(run, ("first", "second"))) == ["complete", "complete"]
    assert [p.language for p in parsers] == [java, java]
    assert parsers[0] is not parsers[1]


def test_missing_parser_is_reported_per_file_and_retried_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _grammar("java")
    root = tmp_path / "src"
    root.mkdir()
    (root / "A.java").write_text("class A {}")
    (root / "B.java").write_text("class B {}")
    (root / "app.py").write_text("x = 1")
    repo = CodeGraphRepository(tmp_path / "index.db")
    registry = CodeGraphLanguageRegistry()
    original = loader._import_optional
    attempts = []

    def unavailable(name: str) -> Any:
        if name == "tree_sitter_java":
            attempts.append(name)
            return loader._ImportResult(missing=(name,))
        return original(name)

    with monkeypatch.context() as patch:
        patch.setattr(loader, "_import_optional", unavailable)
        indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=registry)
        result = indexer.sync_workspace(root, "retry", repo, languages=None, max_files=1)

    assert result.status == "partial"
    assert result.counters["dependency_missing_language_skipped"] == 2
    assert attempts == ["tree_sitter_java"]
    assert [item.path for item in repo.list_files(limit=10)] == ["app.py"]
    retry = indexer.sync_workspace(root, "retry", repo, languages=None, max_files=3)
    assert retry.status == "complete"
    assert len(repo.list_files(limit=10)) == 3


def test_nested_parser_cache_restores_outer_run_after_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing grammar results stay local even when a nested run exits early."""

    def missing(module: str, factory: str) -> loader.ParserLoadResult:
        return loader.ParserLoadResult(missing=(module,))

    monkeypatch.setattr(loader, "_build_parser", missing)
    with loader.cache_parsers():
        outer = loader.load_parser("javascript")
        assert outer.missing == ("tree_sitter_javascript",)
        assert loader.load_parser("jsx") is outer
        with pytest.raises(RuntimeError, match="interrupted"), loader.cache_parsers():
            assert loader.load_parser("javascript") is not outer
            raise RuntimeError("interrupted")
        assert loader.load_parser("javascript") is outer
    assert loader.load_parser("javascript") is not outer


def test_parser_cache_does_not_share_native_parser_across_copied_context_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copied ContextVar in another thread must never reuse the parent thread's parser."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    reset_calls = 0

    class _FakeParser:
        def reset(self) -> None:
            nonlocal reset_calls
            reset_calls += 1

    monkeypatch.setattr(loader, "_build_parser", lambda module, factory: loader.ParserLoadResult(parser=_FakeParser()))

    with loader.cache_parsers():
        parent_first = loader.load_parser("javascript")
        parent_second = loader.load_parser("javascript")
        assert parent_second is parent_first
        assert reset_calls == 1

        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            child_result = pool.submit(ctx.run, loader.load_parser, "javascript").result()
        assert child_result.parser is not parent_first.parser


def test_uppercase_tsx_extension_uses_tsx_grammar(tmp_path: Path) -> None:
    """Case-insensitive .TSX paths must select the tsx parser in both indexer and extractor."""
    _grammar("tsx")
    root = tmp_path / "src"
    root.mkdir()
    (root / "Card.TSX").write_text("export function Card() { return <div />; }\n", encoding="utf-8")
    repo = CodeGraphRepository(tmp_path / "index.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())
    result = indexer.index_workspace(root, "tsx-upper", repo, force=True, languages=None, max_files=5)
    assert result.status == "complete"
    assert [item.path for item in repo.list_files(limit=10)] == ["Card.TSX"]
    assert repo.find_node_by_symbol("Card") is not None
