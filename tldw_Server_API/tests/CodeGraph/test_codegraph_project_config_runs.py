"""Exercise JS/TS project discovery and JSONC through real CodeGraph index runs."""

import gc
import json
import weakref
from collections import Counter
from pathlib import Path

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.extractors.javascript_extractor import JavaScriptTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.extractors.js_ts_imports import cache_project_configs, load_js_ts_project_config
from tldw_Server_API.app.core.CodeGraph.extractors.tree_sitter_loader import load_parser
from tldw_Server_API.app.core.CodeGraph.extractors.typescript_extractor import TypeScriptTreeSitterExtractor
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


def test_config_discovery_is_bounded_and_fresh_per_sync(tmp_path, monkeypatch):
    if not all(load_parser(lang).available for lang in ("javascript", "typescript")):
        pytest.skip("JS/TS parsers unavailable")
    root = tmp_path / "project"
    app = root / "src" / "app"
    nested = app / "nested"
    nested.mkdir(parents=True)
    repo = CodeGraphRepository(tmp_path / "index.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())
    target = "export function run() {}\n"
    (root / "outer.ts").write_text(target)
    (nested / "inner.ts").write_text(target)
    for directory in (app, nested):
        for name in ("first.ts", "second.js", "third.ts"):
            (directory / name).write_text('import { run } from "@target"; run();\n')

    root_config = root / "jsconfig.json"
    nested_config = nested / "tsconfig.json"
    reads, probes = Counter(), Counter()
    read_text, lstat = Path.read_text, Path.lstat
    config_names = {"tsconfig.json", "jsconfig.json"}

    def read(path, *args, **kwargs):
        if path.name in config_names:
            reads[path] += 1
        return read_text(path, *args, **kwargs)

    def probe(path, *args, **kwargs):
        if path.name in config_names:
            probes[path] += 1
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(Path, "lstat", probe)

    def check(expected_reads, outer, inner):
        reads.clear()
        probes.clear()
        result = indexer.sync_workspace(root, "project", repo, languages=None, max_files=30)
        assert result.status == "complete" and result.counters["errors"] == 0
        assert reads == Counter(expected_reads)
        assert probes and max(probes.values()) == 1
        resolved = {n.file_path: n.metadata.get("resolved_path") for n in repo.list_import_nodes()}
        assert resolved["src/app/first.ts"] == outer
        assert resolved["src/app/nested/second.js"] == inner

    def alias(name):
        return json.dumps({"compilerOptions": {"paths": {"@target": [name]}}})

    check([], None, None)
    root_config.write_text(alias("outer.ts"))
    check([root_config], "outer.ts", "outer.ts")
    nested_config.write_text(alias("inner.ts"))
    check([root_config, nested_config], "outer.ts", "src/app/nested/inner.ts")
    nested_config.write_text(alias("../../../outer.ts"))
    check([root_config, nested_config], "outer.ts", "outer.ts")
    root_config.unlink()
    nested_config.unlink()
    check([], None, None)


@pytest.mark.parametrize(
    "invalid",
    [
        b'{"compilerOptions": [}',
        b'{"bad":[,]}',
        b'{"bad":{,}}',
        b'{"number": 1/* comment */2}',
        b"{} /* unclosed",
        b"\xff",
        b"[]",
        b'{"number": NaN}',
    ],
)
def test_invalid_project_has_a_diagnostic_and_other_projects_still_index(tmp_path, invalid):
    if not load_parser("typescript").available:
        pytest.skip("TypeScript parser unavailable")
    root = tmp_path / "project"
    nested = root / "healthy"
    nested.mkdir(parents=True)
    (root / "tsconfig.json").write_bytes(invalid)
    (root / "bad.ts").write_text("export function bad() {}\n")
    (nested / "tsconfig.json").write_text("{}")
    (nested / "okay.ts").write_text("export function okay() {}\n")
    repo = CodeGraphRepository(tmp_path / "index.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())
    result = indexer.sync_workspace(root, "project", repo, languages=None, max_files=10)
    assert [(row.path, row.status) for row in repo.list_files()] == [
        ("bad.ts", "extraction_failed"),
        ("healthy/okay.ts", "indexed"),
    ]
    assert "tsconfig.json" in result.errors[0]
    assert repo.find_nodes_by_file_and_name(file_path="healthy/okay.ts", name="okay")


def test_jsonc_preserves_escapes_urls_and_literal_commas(tmp_path):
    patterns = {"https://site/path,}": ["literal,]", "/*not a comment*/", 'a"b\\c']}
    content = json.dumps({"compilerOptions": {"paths": patterns}}, indent=2)
    content = content.replace("\n      ]", ", // trailing array comma\r\n      ]")
    (tmp_path / "tsconfig.json").write_text("/* project */\n" + content)
    config = load_js_ts_project_config(tmp_path, "app.ts")
    assert config.paths == {k: tuple(v) for k, v in patterns.items()}


def test_linked_configs_share_a_parse_but_keep_their_own_base_paths(tmp_path, monkeypatch):
    document = tmp_path / "base.json"
    document.write_text('{"compilerOptions": {"baseUrl": "src",},}')
    reads = []
    decodes = []
    read_text = Path.read_text
    loads = json.loads

    def read(path, *args, **kwargs):
        reads.append(path)
        return read_text(path, *args, **kwargs)

    def decode(text, **kwargs):
        decodes.append(text)
        return loads(text, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(json, "loads", decode)
    with cache_project_configs():
        for name in ("alpha", "beta"):
            directory = tmp_path / name
            directory.mkdir()
            (directory / "tsconfig.json").symlink_to(document)
            config = load_js_ts_project_config(tmp_path, directory / "app.ts")
            assert config.base_url == f"{name}/src"
        assert load_js_ts_project_config(tmp_path, tmp_path) is None
    assert reads == [document]
    assert len(decodes) == 1


@pytest.mark.parametrize(
    "extractor,path", [(JavaScriptTreeSitterExtractor, "app.js"), (TypeScriptTreeSitterExtractor, "app.ts")]
)
def test_standalone_extractor_reports_the_config_path_and_source_position(tmp_path, extractor, path):
    if not load_parser(extractor.language_id).available:
        pytest.skip(f"{extractor.language_id} parser unavailable")
    (tmp_path / "tsconfig.json").write_text('{\n/* first\nsecond */\n"compilerOptions": }')
    result = extractor(workspace_root=tmp_path).extract(
        workspace_key="test",
        file_path=path,
        source=b"export function demo() {}\n",
    )
    assert "tsconfig.json" in result.errors[0]
    assert "line 4 column 20" in result.errors[0]


def test_invalid_or_unreadable_config_is_retried_on_the_next_run(tmp_path, monkeypatch):
    config = tmp_path / "tsconfig.json"
    config.write_text("{}")
    original = Path.read_text
    reads = []

    def denied(path, *args, **kwargs):
        if path == config:
            reads.append(path)
            raise PermissionError("read denied")
        return original(path, *args, **kwargs)

    with cache_project_configs():
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", denied)
            for name in ("app.ts", "src/other.ts"):
                with pytest.raises(ValueError, match="tsconfig.json: read denied"):
                    load_js_ts_project_config(tmp_path, name)
        assert reads == [config]
        # A nested indexing run gets its own config snapshot.
        with cache_project_configs():
            assert load_js_ts_project_config(tmp_path, "app.ts").paths == {}
        with pytest.raises(ValueError, match="tsconfig.json: read denied"):
            load_js_ts_project_config(tmp_path, "app.ts")
    assert load_js_ts_project_config(tmp_path, "app.ts").paths == {}


def test_dangling_nearest_config_reports_its_location_instead_of_using_parent(tmp_path):
    (tmp_path / "jsconfig.json").write_text("{}")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "tsconfig.json").symlink_to(nested / "missing.json")
    with cache_project_configs():
        assert load_js_ts_project_config(tmp_path, "other/app.js").config_path == "jsconfig.json"
        with pytest.raises(ValueError, match="nested/tsconfig.json"):
            load_js_ts_project_config(tmp_path, "nested/app.ts")


def test_run_cache_releases_unused_config_sections(tmp_path, monkeypatch):
    class UnusedSettings(list):
        pass

    (tmp_path / "tsconfig.json").write_text('{"files": ["source.ts"], "compilerOptions": {"target": "es6"}}')
    loads = json.loads
    ignored = []

    def decode(raw, **kwargs):
        document = loads(raw, **kwargs)
        document["files"] = UnusedSettings(document["files"])
        ignored.append(weakref.ref(document["files"]))
        return document

    monkeypatch.setattr(json, "loads", decode)
    with cache_project_configs():
        load_js_ts_project_config(tmp_path, "source.ts")
        gc.collect()
        assert len(ignored) == 1 and ignored[0]() is None
