"""Import bindings, call sites and per-resolution work across real workspace files."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.CodeGraph.config import CodeGraphSettings
from tldw_Server_API.app.core.CodeGraph.indexer import CodeGraphIndexer
from tldw_Server_API.app.core.CodeGraph.language_registry import CodeGraphLanguageRegistry
from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository


@pytest.fixture
def graph(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    repo = CodeGraphRepository(tmp_path / "graph.db")
    indexer = CodeGraphIndexer(settings=CodeGraphSettings(), registry=CodeGraphLanguageRegistry())

    def index(files):
        for path, source in files.items():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source, encoding="utf-8")
        result = indexer.index_workspace(root, "project", repo, force=False, languages=None, max_files=100)
        assert result.status == "complete"  # nosec B101
        return result.counters

    return repo, index


def _calls(repo, path):
    (caller,) = repo.find_nodes_by_file_and_name(file_path=path, name="run")
    return sorted(
        (row["line"], row["target"]["file_path"], row["target"]["name"])
        for row in repo.list_callees(caller.id, limit=100)
    )


@pytest.mark.parametrize("source", ["pkg/sub/use.py", "pkg/sub/__init__.py"])
def test_relative_imports_follow_the_importing_package(graph, source):
    repo, index = graph
    counts = index(
        {
            "helper.py": "def show(): pass",
            "pkg/sub/helper.py": "def show(): pass",
            "pkg/__init__.py": "def start(): pass",
            "pkg/lib.py": "def act(): pass",
            source: (
                "from . import helper\nfrom ..lib import act as go\nfrom .. import start\n"
                "from ... import helper as outside\ndef run():\n"
                "    helper.show()\n    go()\n    start()\n    outside.show()\n"
            ),
        }
    )
    assert _calls(repo, source) == [  # nosec B101
        (6, "pkg/sub/helper.py", "show"),
        (7, "pkg/lib.py", "act"),
        (8, "pkg/__init__.py", "start"),
    ]
    assert counts["cross_file_imports_resolved"] == 3  # nosec B101


def test_dotted_imports_keep_the_package_and_only_bind_the_imported_path(graph):
    repo, index = graph
    index(
        {
            "pkg/a.py": "def act(): pass",
            "pkg/b.py": "def act(): pass",
            "app.py": (
                "import pkg.a\nimport pkg.b\nimport pkg.b as other\nimport outside.a\n"
                "def run():\n    pkg.a.act()\n    pkg.b.act()\n    other.act()\n"
                "    a.act()\n    pkg.unknown.act()\n    outside.a.act()\n"
            ),
        }
    )
    assert _calls(repo, "app.py") == [  # nosec B101
        (6, "pkg/a.py", "act"),
        (7, "pkg/b.py", "act"),
        (8, "pkg/b.py", "act"),
    ]
    assert [n.name for n in repo.list_import_nodes()] == ["pkg", "pkg", "other", "outside"]  # nosec B101


@pytest.mark.parametrize("suffix,grammar", [("js", "javascript"), ("ts", "typescript")])
@pytest.mark.parametrize(
    "declaration",
    [
        "export default function work() {}",
        "function work() {} export default work;",
        "function work() {} export { work as default };",
    ],
)
def test_default_export_beats_same_stem_and_rebinds_on_change(graph, suffix, grammar, declaration):
    pytest.importorskip("tree_sitter_" + grammar)
    repo, index = graph
    path = f"util.{suffix}"
    caller = f"use.{suffix}"
    named = "export function util() {}\n"
    index(
        {
            path: named + declaration,
            caller: 'import chosen, { util as named } from "./util";\nfunction run() {\n  chosen();\n  named();\n}',
        }
    )
    assert _calls(repo, caller) == [(3, path, "work"), (4, path, "util")]  # nosec B101
    index({path: named + "export default () => 42;"})
    assert _calls(repo, caller) == [(4, path, "util")]  # nosec B101


def test_namespace_calls_share_one_lookup_without_combining_sites(graph, monkeypatch):
    repo, index = graph
    lookup = Mock(wraps=repo.find_nodes_by_file_and_name)
    monkeypatch.setattr(repo, "find_nodes_by_file_and_name", lookup)
    index({"tool.py": "def act(): pass", "caller.py": "import tool\ndef run():\n" + "    tool.act()\n" * 40})
    assert lookup.call_count == 1  # nosec B101
    assert _calls(repo, "caller.py") == [(i, "tool.py", "act") for i in range(3, 43)]  # nosec B101


def test_missed_namespaces_probe_components_instead_of_every_import(graph, monkeypatch):
    repo, index = graph
    probes = 0

    class CountedName(str):
        def startswith(self, *args, **kwargs):
            nonlocal probes
            probes += 1
            return super().startswith(*args, **kwargs)

        def rpartition(self, sep):
            nonlocal probes
            probes += 1
            head, sep, tail = super().rpartition(sep)
            return CountedName(head), sep, tail

    read = repo.list_references_for_resolution

    def instrument(**kwargs):
        return [replace(ref, reference_name=CountedName(ref.reference_name)) for ref in read(**kwargs)]

    monkeypatch.setattr(repo, "list_references_for_resolution", instrument)
    imports = "".join(f"import unrelated{i}\n" for i in range(75))
    index({"app.py": imports + "def run():\n" + "    missing.nested.act()\n" * 20})
    assert probes <= 20 * 3  # nosec B101
    assert _calls(repo, "app.py") == []  # nosec B101


def test_python_lookup_ignores_same_named_javascript_and_unrelated_external_packages(graph):
    pytest.importorskip("tree_sitter_javascript")
    repo, index = graph
    index(
        {
            "util.js": "export function apply() {}",
            "util.py": "def apply(): pass",
            "elsewhere/external.py": "def apply(): pass",
            "app.py": "from util import apply\nimport external\ndef run():\n    apply()\n    external.apply()",
        }
    )
    assert _calls(repo, "app.py") == [(4, "util.py", "apply")]  # nosec B101


def test_default_export_cannot_resolve_to_a_nested_declaration(graph):
    pytest.importorskip("tree_sitter_javascript")
    repo, index = graph
    index(
        {
            "util.js": "function outer() { function inner() {} }\nexport default inner;",
            "app.js": 'import chosen from "./util";\nfunction run() { chosen(); }',
        }
    )
    assert _calls(repo, "app.js") == []  # nosec B101


def test_namespace_negative_lookup_expires_on_the_next_resolution_pass(graph):
    repo, index = graph
    index({"tools.py": "value = 1", "app.py": "import tools\ndef run(): tools.act()"})
    assert _calls(repo, "app.py") == []  # nosec B101
    index({"tools.py": "def act(): pass"})
    assert _calls(repo, "app.py") == [(2, "tools.py", "act")]  # nosec B101


def test_missing_relative_import_does_not_resolve_to_its_own_alias(graph):
    repo, index = graph
    counts = index({"pkg/__init__.py": "from . import missing\ndef run(): missing()"})
    assert _calls(repo, "pkg/__init__.py") == []
    assert counts["cross_file_imports_resolved"] == 0


def test_default_export_ignores_object_methods_callbacks_and_preserves_top_level_function(graph):
    pytest.importorskip("tree_sitter_javascript")
    repo, index = graph
    index(
        {
            "obj_hijack.js": "const api = { fetch() {} };\nconst fetch = createFetcher();\nexport default fetch;\n",
            "cb_hijack.js": (
                "const Page = forwardRef((p, r) => { const inner = () => {}; return inner; });\n"
                "export default inner;\n"
            ),
            "top_ok.js": "const handlers = { run() {} };\nfunction run() {}\nexport default run;\n",
            "app.js": (
                'import doFetch from "./obj_hijack";\n'
                'import innerFn from "./cb_hijack";\n'
                'import topRun from "./top_ok";\n'
                "function run() { doFetch(); innerFn(); topRun(); }\n"
            ),
        }
    )
    assert _calls(repo, "app.js") == [(4, "top_ok.js", "run")]


def test_typescript_overloaded_default_export_resolves_to_implementation(graph):
    pytest.importorskip("tree_sitter_typescript")
    repo, index = graph
    index(
        {
            "worker.ts": (
                "export default function work(x: string): void;\n"
                "export default function work(x: any) { return x; }\n"
            ),
            "app.ts": 'import work from "./worker";\nfunction run() { work("ok"); }\n',
        }
    )
    assert _calls(repo, "app.ts") == [(2, "worker.ts", "work")]


def test_namespace_and_js_named_imports_never_resolve_to_import_or_module_nodes(graph):
    pytest.importorskip("tree_sitter_javascript")
    repo, index = graph
    index(
        {
            "pkg/__init__.py": "from . import missing\n",
            "tools.py": "def act(): pass\n",
            "app.py": "import pkg\nimport tools\ndef run():\n    pkg.missing()\n    tools.tools()\n",
            "util.js": 'import { secret } from "ext";\nexport function ok() {}\n',
            "app.js": (
                'import { secret } from "./util";\n'
                'import * as util from "./util";\n'
                "function run() { secret(); util.secret(); util.util(); util.ok(); }\n"
            ),
        }
    )
    assert _calls(repo, "app.py") == []
    assert _calls(repo, "app.js") == [(3, "util.js", "ok")]


def test_python_dotted_import_shadowing_evicts_stale_bindings_in_both_directions(graph):
    repo, index = graph
    index(
        {
            "pkg/__init__.py": "def pkg_fn(): pass\n",
            "pkg/a.py": "def act(): pass\n",
            "other.py": "def helper(): pass\n",
            "shadow_dotted.py": (
                "import pkg.a\n"
                "import other as pkg\n"
                "def run():\n"
                "    pkg.a.act()\n"
                "    pkg.helper()\n"
            ),
            "shadow_alias.py": (
                "import other as pkg\n"
                "import pkg.a\n"
                "def run():\n"
                "    pkg.helper()\n"
                "    pkg.a.act()\n"
            ),
        }
    )
    assert _calls(repo, "shadow_dotted.py") == [(5, "other.py", "helper")]
    assert _calls(repo, "shadow_alias.py") == [(5, "pkg/a.py", "act")]


def test_typescript_ambient_declare_module_default_export_does_not_hijack_file_default(graph):
    pytest.importorskip("tree_sitter_typescript")
    repo, index = graph
    index(
        {
            "ambient.ts": (
                "function run() {}\n"
                'declare module "ext" { export default run; }\n'
            ),
            "main.ts": (
                "export default function main() {}\n"
                'declare module "ext" { export default main; }\n'
            ),
            "app.ts": (
                'import a from "./ambient";\n'
                'import m from "./main";\n'
                "function run() { a(); m(); }\n"
            ),
        }
    )
    assert _calls(repo, "app.ts") == [(3, "main.ts", "main")]


def test_coexisting_python_package_and_submodule_imports_preserve_both_bindings(graph):
    repo, index = graph
    index(
        {
            "pkg/__init__.py": "def pkg_fn(): pass\n",
            "pkg/a.py": "def act(): pass\n",
            "pkg/b.py": "def work(): pass\n",
            "both_a.py": "import pkg\nimport pkg.a\ndef run():\n    pkg.pkg_fn()\n    pkg.a.act()\n",
            "both_b.py": "import pkg.a\nimport pkg\ndef run():\n    pkg.pkg_fn()\n    pkg.a.act()\n",
        }
    )
    assert _calls(repo, "both_a.py") == [(4, "pkg/__init__.py", "pkg_fn"), (5, "pkg/a.py", "act")]
    assert _calls(repo, "both_b.py") == [(4, "pkg/__init__.py", "pkg_fn"), (5, "pkg/a.py", "act")]
