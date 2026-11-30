"""Structure pins for the TASK-13950.28 embeddings adapter split (AST only; nothing here imports embeddings code).

* One ``create_embeddings_batch_async`` in the app, in ``core/Embeddings/provider_runtime.py`` (AC4).
* Only the router assembly names the embeddings endpoint (AC3's "core imports no endpoint").
* Google's batch wire format lives in its adapter; the breaker path has no provider branches (AC2).
* The endpoint file holds routes and named helpers only, in at most 2,500 lines (AC3); it imports neither
  ``request_execution`` nor the adapter registry and reads only a named set of names from ``_runtime``.
  The helper pin does not see a nested helper inside a route, a class, a module-level lambda or a ``functools.partial``.
* ``core.LLM_Calls`` imports nothing from ``core.Embeddings``; the moved embeddings modules mention no ``Media_DB_v2``.

Every pin is a function of a root, so a seeded self-test can run it on a ``tmp_path`` tree.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

import pytest

from tldw_Server_API.tests.lint._ast_cache import APP_ROOT, parse_tree

pytestmark = pytest.mark.unit

ENDPOINT_DOTTED = "tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced"
ENDPOINT_FILE = "api/v1/endpoints/embeddings_v5_production_enhanced.py"
ENDPOINT_NAMERS = frozenset(
    {
        ENDPOINT_FILE,
        "api/v1/router_groups/content.py",
        "api/v1/router_groups/minimal.py",
    }
)
BATCH_FUNCTION = "create_embeddings_batch_async"
BATCH_HOME = "core/Embeddings/provider_runtime.py"
GOOGLE_ADAPTER = "core/LLM_Calls/providers/google_embeddings_adapter.py"
BREAKER_FUNCTIONS = ("create_embeddings_with_circuit_breaker", "_embed_with_adapter")
# Modules the split creates; a pin skips one that does not exist yet.
EMBEDDINGS_MODULES = (
    "core/Embeddings/provider_runtime.py",
    "core/Embeddings/request_policy.py",
    "core/Embeddings/request_execution.py",
    "api/v1/utils/embeddings_requests.py",
)


def _trees(root: Path) -> Iterable[tuple[str, ast.Module]]:
    for path, tree in parse_tree(root).items():
        yield path.relative_to(root.resolve()).as_posix(), tree


# ---- one batch function --------------------------------------------------------------------------


def batch_function_homes(root: Path) -> list[str]:
    return sorted(
        f"{rel}:{node.lineno}"
        for rel, tree in _trees(root)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == BATCH_FUNCTION
    )


def test_one_create_embeddings_batch_async() -> None:
    homes = batch_function_homes(APP_ROOT)
    assert len(homes) == 1 and homes[0].startswith(BATCH_HOME + ":"), homes


def test_the_batch_scan_sees_a_second_definition(tmp_path: Path) -> None:
    for rel in (BATCH_HOME, "core/Other/x.py"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True)
        path.write_text(f"async def {BATCH_FUNCTION}():\n    pass\n")
    assert batch_function_homes(tmp_path) == [f"{BATCH_HOME}:1", "core/Other/x.py:1"]


# ---- who names the endpoint ----------------------------------------------------------------------


def _names_endpoint(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names = [base] + [f"{base}.{a.name}" for a in node.names]
            if node.level and "embeddings_v5_production_enhanced" in {*base.split("."), *(a.name for a in node.names)}:
                return True  # a relative import never spells the dotted path
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        else:
            continue
        if any(n == ENDPOINT_DOTTED or n.startswith(ENDPOINT_DOTTED + ".") for n in names):
            return True
    return False


def endpoint_namers(root: Path) -> list[str]:
    return sorted(rel for rel, tree in _trees(root) if rel not in ENDPOINT_NAMERS and _names_endpoint(tree))


def test_only_the_router_assembly_names_the_embeddings_endpoint() -> None:
    assert endpoint_namers(APP_ROOT) == []


@pytest.mark.parametrize(
    "source",
    [
        f"import {ENDPOINT_DOTTED} as e\n",
        f"from {ENDPOINT_DOTTED} import f\n",
        "from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced\n",
        f"X = '{ENDPOINT_DOTTED}.f'\n",
        "from .embeddings_v5_production_enhanced import f\n",
        "from . import embeddings_v5_production_enhanced\n",
    ],
)
def test_the_endpoint_scan_sees_each_form(tmp_path: Path, source: str) -> None:
    (tmp_path / "a.py").write_text(source)
    (tmp_path / "b.py").write_text("x = 1\n")
    # The from-import of the package with the module as a name is the one form that needs the joined dotted name.
    assert endpoint_namers(tmp_path) == ["a.py"]


# ---- Google's wire format ------------------------------------------------------------------------


def _string_parts(tree: ast.Module) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def google_batch_homes(root: Path) -> list[str]:
    return sorted(rel for rel, tree in _trees(root) if any("batchEmbedContents" in s for s in _string_parts(tree)))


def test_google_batch_embedding_lives_in_the_google_adapter() -> None:
    assert google_batch_homes(APP_ROOT) == [GOOGLE_ADAPTER]


def test_the_google_scan_sees_an_fstring_part(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text('def f(base):\n    return f"{base}:batchEmbedContents"\n')
    (tmp_path / "b.py").write_text("x = 1\n")
    assert google_batch_homes(tmp_path) == ["a.py"]


# ---- no provider branches on the breaker path ----------------------------------------------------


def provider_literal_comparisons(tree: ast.Module, functions: Iterable[str] = BREAKER_FUNCTIONS) -> list[str]:
    wanted = set(functions)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted:
            for cmp in ast.walk(node):
                if not isinstance(cmp, ast.Compare):
                    continue
                operands = [cmp.left, *cmp.comparators]
                if any(isinstance(o, ast.Name) and o.id == "provider" for o in operands) and any(
                    isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                    for o in operands
                    for sub in ast.walk(o)
                ):
                    hits.append(f"{node.name}:{cmp.lineno}")
    return sorted(hits)


def test_the_breaker_path_has_no_provider_branches() -> None:
    tree = parse_tree(APP_ROOT)[APP_ROOT / BATCH_HOME]
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert set(BREAKER_FUNCTIONS) <= defined
    assert provider_literal_comparisons(tree) == []


@pytest.mark.parametrize(
    "condition",
    ['provider == "google"', 'provider in ("google", "cohere")', '"google" != provider'],
)
def test_the_branch_scan_sees_a_provider_literal(condition: str) -> None:
    tree = ast.parse(f"def _embed_with_adapter(provider):\n    if {condition}:\n        pass\n")
    assert provider_literal_comparisons(tree) == ["_embed_with_adapter:2"]


def test_the_branch_scan_ignores_other_comparisons() -> None:
    tree = ast.parse("def _embed_with_adapter(provider, x):\n    if x == 'a' or provider is None or provider == x:\n        pass\n")
    assert provider_literal_comparisons(tree) == []


# ---- LLM_Calls stays independent of Embeddings; no Media_DB_v2 -----------------------------------


def _imports_embeddings(source: str) -> list[int]:
    """Line numbers of imports of ``core.Embeddings`` (absolute or relative)."""
    hits: list[int] = []
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ("." * node.level) + (node.module or "")
            names = [base] + [f"{base}.{alias.name}" for alias in node.names]
        if any(
            n.startswith("tldw_Server_API.app.core.Embeddings")
            or n.lstrip(".").startswith(("core.Embeddings", "Embeddings"))
            or n.lstrip(".") == "Embeddings"
            for n in names
        ):
            hits.append(node.lineno)
    return hits


def test_the_import_scan_sees_each_import_form() -> None:
    for line in (
        "import tldw_Server_API.app.core.Embeddings.engine_execution",
        "from tldw_Server_API.app.core.Embeddings import engine_execution",
        "from tldw_Server_API.app.core.Embeddings.engine_execution import run_engine_embeddings",
        "from ... import Embeddings",
        "from ...Embeddings import engine_execution",
    ):
        assert _imports_embeddings(line), line
    assert not _imports_embeddings("from tldw_Server_API.app.core.LLM_Calls import base")


def test_llm_calls_does_not_import_embeddings() -> None:
    root = APP_ROOT / "core" / "LLM_Calls"
    offenders = {
        f"{path.relative_to(root)}:{line}"
        for path in root.rglob("*.py")
        for line in _imports_embeddings(path.read_text(encoding="utf-8"))
    }
    assert not offenders, offenders


def media_db_v2_mentions(root: Path, modules: Iterable[str]) -> list[str]:
    paths = [root / ENDPOINT_FILE, *(root / m for m in modules)]
    return [str(p.relative_to(root)) for p in paths if p.exists() and "Media_DB_v2" in p.read_text(encoding="utf-8")]


def test_no_media_db_v2_in_embeddings_endpoint_code() -> None:
    assert (APP_ROOT / ENDPOINT_FILE).exists()
    assert media_db_v2_mentions(APP_ROOT, EMBEDDINGS_MODULES) == []


def test_the_media_db_scan_sees_a_mention_and_skips_a_missing_module(tmp_path: Path) -> None:
    (tmp_path / "m.py").write_text("# Media_DB_v2\n")
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert media_db_v2_mentions(tmp_path, ["m.py", "ok.py", "absent.py"]) == ["m.py"]


# ---- the endpoint holds routes and named helpers only --------------------------------------------

ENDPOINT_MAX_LINES = 2500
ENDPOINT_ROUTE_COUNT = 32
ENDPOINT_HELPERS = frozenset(
    {
        "_dlq_stream_name",
        "_live_stream_name",
        "_chroma_manager_for_user",
        "_embeddings_router_lifespan",
        "_redact_obj",
        "_dlq_state_key",
        "_stage_key",
        "_skip_key",
        "_sse_orchestrator_stream",
    }
)


def _is_route(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        isinstance(d, ast.Call)
        and isinstance(d.func, ast.Attribute)
        and isinstance(d.func.value, ast.Name)
        and d.func.value.id == "router"
        for d in node.decorator_list
    )


def endpoint_functions(tree: ast.Module) -> tuple[int, list[str]]:
    """(route count, names of the other top-level functions)."""
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    routes = [n for n in funcs if _is_route(n)]
    return len(routes), sorted(n.name for n in funcs if not _is_route(n))


def test_the_endpoint_file_is_at_most_2500_lines() -> None:
    lines = (APP_ROOT / ENDPOINT_FILE).read_text(encoding="utf-8").count("\n")
    assert lines <= ENDPOINT_MAX_LINES, lines


def test_the_endpoint_defines_routes_and_named_helpers_only() -> None:
    routes, others = endpoint_functions(parse_tree(APP_ROOT)[APP_ROOT / ENDPOINT_FILE])
    assert routes == ENDPOINT_ROUTE_COUNT
    assert others == sorted(ENDPOINT_HELPERS)  # growth and a stale entry both fail


def test_the_function_scan_sees_a_stray_function_and_a_missing_helper() -> None:
    tree = ast.parse(
        "@router.get('/a')\nasync def a():\n    pass\n\ndef _stage_key():\n    pass\n\nasync def stray():\n    pass\n"
    )
    assert endpoint_functions(tree) == (1, ["_stage_key", "stray"])
    assert endpoint_functions(ast.parse("x = 1\n")) == (0, [])


# ---- the routes hold no execution -----------------------------------------------------------------

RUNTIME_ALIAS = "_runtime"
ENDPOINT_RUNTIME_READS = frozenset(
    {
        "create_embeddings_batch_async",
        "embedding_cache",
        "connection_manager",
        "CACHE_CLEANUP_INTERVAL",
        "CACHE_TTL_SECONDS",
        "MAX_CACHE_SIZE",
        "_refuse_unimplemented_provider",
    }
)
FORBIDDEN_ENDPOINT_IMPORTS = ("core.Embeddings.request_execution", "core.LLM_Calls.embeddings_adapter_registry")


def endpoint_forbidden_imports(tree: ast.Module) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        hits += [n for n in names if n.endswith(FORBIDDEN_ENDPOINT_IMPORTS)]
    return sorted(hits)


def runtime_reads(tree: ast.Module) -> set[str]:
    return {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == RUNTIME_ALIAS
    }


def test_endpoint_routes_hold_no_execution() -> None:
    tree = parse_tree(APP_ROOT)[APP_ROOT / ENDPOINT_FILE]
    assert endpoint_forbidden_imports(tree) == []
    assert endpoint_functions(tree)[0] == ENDPOINT_ROUTE_COUNT
    assert runtime_reads(tree) == ENDPOINT_RUNTIME_READS  # growth and a stale entry both fail


def test_the_execution_scan_sees_an_import_and_a_new_runtime_read() -> None:
    bad = ast.parse(
        "import tldw_Server_API.app.core.Embeddings.request_execution as _execution\n"
        "from tldw_Server_API.app.core.LLM_Calls import embeddings_adapter_registry\n"
        "_runtime.embedding_cache\n_runtime.something_new\n"
    )
    assert len(endpoint_forbidden_imports(bad)) == 2
    assert runtime_reads(bad) == {"embedding_cache", "something_new"}
    assert endpoint_forbidden_imports(ast.parse("import tldw_Server_API.app.core.Embeddings.provider_runtime as _runtime\n")) == []
