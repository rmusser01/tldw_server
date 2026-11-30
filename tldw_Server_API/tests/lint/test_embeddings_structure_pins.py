"""Structure pins for the TASK-13950.28 embeddings adapter split (AST only; nothing here imports embeddings code).

* One ``create_embeddings_batch_async`` in the app, in ``core/Embeddings/provider_runtime.py`` (AC4).
* Only the router assembly names the embeddings endpoint (AC2: core imports no endpoint).
* Google's embedding wire format lives in its adapter; the breaker path has no provider branches (AC3).
* The endpoint file holds routes and named helpers only, in at most 2,500 lines (AC4). It imports nothing from
  ``core.LLM_Calls``, ``core.http_client`` or ``request_execution``, from-imports only a named set of names
  from the moved modules, reads only named sets from ``_runtime`` and ``_engine_execution``, and reads no
  module through another module's alias.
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
    "core/Embeddings/engine_execution.py",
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
    return sorted(rel for rel, tree in _trees(root) if any("embedcontent" in s.lower() for s in _string_parts(tree)))


def test_google_batch_embedding_lives_in_the_google_adapter() -> None:
    assert google_batch_homes(APP_ROOT) == [GOOGLE_ADAPTER]


@pytest.mark.parametrize("suffix", ["batchEmbedContents", "embedContent"])
def test_the_google_scan_sees_an_fstring_part(tmp_path: Path, suffix: str) -> None:
    (tmp_path / "a.py").write_text(f'def f(base):\n    return f"{{base}}:{suffix}"\n')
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
        "_refuse_admin_denied_provider",
    }
)
ENGINE_ALIAS = "_engine_execution"
ENDPOINT_ENGINE_READS = frozenset({"EMBEDDINGS_AVAILABLE"})
_APP = "tldw_Server_API.app."
FORBIDDEN_ENDPOINT_IMPORTS = (_APP + "core.Embeddings.request_execution", _APP + "core.LLM_Calls", _APP + "core.http_client")
# The names the endpoint may take by ``from <moved module> import``; everything else is read through the alias.
ENDPOINT_FROM_IMPORTS = {
    "core/Embeddings/provider_runtime.py": frozenset(
        {"_EMBEDDINGS_NONCRITICAL_EXCEPTIONS", "EmbeddingProvider", "get_or_create_counter", "get_or_create_gauge"}
    ),
}


def _dotted(rel: str) -> str:
    return "tldw_Server_API.app." + rel.removesuffix(".py").replace("/", ".")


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
        hits += [n for n in names if any(n == f or n.startswith(f + ".") for f in FORBIDDEN_ENDPOINT_IMPORTS)]
    return sorted(hits)


def moved_from_imports(tree: ast.Module) -> dict[str, set[str]]:
    """``{moved module: names}`` the tree takes by ``from <moved module> import``."""
    dotted = {_dotted(rel): rel for rel in EMBEDDINGS_MODULES}
    out: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in dotted:
            out.setdefault(dotted[node.module], set()).update(a.name for a in node.names)
    return out


def module_aliases(root: Path) -> dict[str, set[str]]:
    """``{alias the endpoint uses: aliases that module binds by ``import x as _y``}`` for the moved modules."""
    trees = dict(_trees(root))
    endpoint = trees[ENDPOINT_FILE]
    dotted = {_dotted(rel): rel for rel in EMBEDDINGS_MODULES}
    out: dict[str, set[str]] = {}
    for node in endpoint.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.name in dotted and dotted[a.name] in trees:
                    inner = trees[dotted[a.name]]
                    out[a.asname] = {x.asname for n in inner.body if isinstance(n, ast.Import) for x in n.names if x.asname}
    return out


def chained_alias_reads(tree: ast.Module, aliases: dict[str, set[str]]) -> list[str]:
    """``_outer._inner`` reads where ``_inner`` is a module alias of the module ``_outer`` names."""
    return sorted(
        f"{n.value.id}.{n.attr}"
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.attr in aliases.get(n.value.id, set())
    )


def runtime_reads(tree: ast.Module, alias: str = RUNTIME_ALIAS) -> set[str]:
    return {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == alias
    }


def test_endpoint_routes_hold_no_execution() -> None:
    tree = parse_tree(APP_ROOT)[APP_ROOT / ENDPOINT_FILE]
    assert endpoint_forbidden_imports(tree) == []
    assert endpoint_functions(tree)[0] == ENDPOINT_ROUTE_COUNT
    # growth and a stale entry both fail
    assert runtime_reads(tree) == ENDPOINT_RUNTIME_READS
    assert runtime_reads(tree, ENGINE_ALIAS) == ENDPOINT_ENGINE_READS
    assert moved_from_imports(tree) == ENDPOINT_FROM_IMPORTS
    aliases = module_aliases(APP_ROOT)
    assert "_execution" in aliases["_requests"]  # not vacuous: the requests module binds request_execution
    assert chained_alias_reads(tree, aliases) == []


@pytest.mark.parametrize(
    "line",
    [
        "_engine_execution.run_engine_embeddings('openai', {})",
        "from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embeddings_batch_async",
        "import tldw_Server_API.app.core.http_client as _http",
        "from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import GoogleEmbeddingsAdapter",
        "_requests._execution._create_owned_batches_with_oauth_retry",
    ],
)
def test_the_execution_scan_sees_each_way_round_it(line: str) -> None:
    tree = ast.parse(line + "\n")
    aliases = {"_requests": {"_execution", "_runtime"}}
    found = (
        endpoint_forbidden_imports(tree)
        or runtime_reads(tree, ENGINE_ALIAS) - ENDPOINT_ENGINE_READS
        or moved_from_imports(tree) not in ({}, ENDPOINT_FROM_IMPORTS)
        or chained_alias_reads(tree, aliases)
    )
    assert found, line


def test_the_execution_scan_sees_an_import_and_a_new_runtime_read() -> None:
    bad = ast.parse(
        "import tldw_Server_API.app.core.Embeddings.request_execution as _execution\n"
        "from tldw_Server_API.app.core.LLM_Calls import embeddings_adapter_registry\n"
        "_runtime.embedding_cache\n_runtime.something_new\n"
    )
    # the from-import is two hits: the package and the module in it
    assert len(endpoint_forbidden_imports(bad)) == 3
    assert runtime_reads(bad) == {"embedding_cache", "something_new"}
    assert endpoint_forbidden_imports(ast.parse("import tldw_Server_API.app.core.Embeddings.provider_runtime as _runtime\n")) == []


# ---- adapters post through the egress-checked client (TASK-13950.220) ---------------------------

ADAPTER_DIR = "core/LLM_Calls/providers"
RAW_CLIENT_NAMES = frozenset({"create_client", "create_async_client", "Client", "AsyncClient"})


def raw_http_client_uses(root: Path) -> list[str]:
    """``create_client`` and raw ``httpx`` clients named in the embeddings adapters, which must use ``http_client.fetch``."""
    hits: list[str] = []
    for rel, tree in _trees(root):
        if not (rel.startswith(ADAPTER_DIR + "/") and "embeddings" in rel.rsplit("/", 1)[-1]):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                hits += [f"{rel}:{node.lineno}:{a.name}" for a in node.names if a.name in RAW_CLIENT_NAMES]
            elif isinstance(node, ast.Attribute) and node.attr in RAW_CLIENT_NAMES:
                hits.append(f"{rel}:{node.lineno}:{node.attr}")
            elif isinstance(node, ast.Name) and node.id in RAW_CLIENT_NAMES:
                hits.append(f"{rel}:{node.lineno}:{node.id}")
    return sorted(set(hits))


def test_embeddings_adapters_build_no_raw_http_client() -> None:
    assert raw_http_client_uses(APP_ROOT) == []
    # not vacuous: the adapters this pins exist
    assert len([rel for rel, _ in _trees(APP_ROOT) if rel.startswith(ADAPTER_DIR + "/") and "embeddings" in rel]) >= 5


@pytest.mark.parametrize(
    "source",
    [
        "from tldw_Server_API.app.core.http_client import create_client\n",
        "from tldw_Server_API.app.core import http_client\nwith http_client.create_client() as c:\n    pass\n",
        "import httpx\nhttpx.Client()\n",
    ],
)
def test_the_raw_client_scan_sees_each_form(tmp_path: Path, source: str) -> None:
    path = tmp_path / ADAPTER_DIR / "google_embeddings_adapter.py"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    (tmp_path / ADAPTER_DIR / "chat_adapter.py").write_text("from x import create_client\n")
    assert [hit.rsplit(":", 2)[0] for hit in raw_http_client_uses(tmp_path)] == [f"{ADAPTER_DIR}/google_embeddings_adapter.py"]

