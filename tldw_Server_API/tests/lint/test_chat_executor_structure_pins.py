"""Structure pins for the TASK-13950.25 split of the chat_service executors.

* ``PATCHED_CHAT_SERVICE_NAMES``: every name a test patches on ``chat_service`` (AST scan, R4/R20).
* ``moved_chat_code_violations``: code that a ``c25*`` manifest moves or lifts must read a patched name
  through ``cs.<name>``, never through an import of its own, or the test's patch goes inert.
* A fresh interpreter can import each chat module first (R5's late-import block keeps that true).

The last section holds the TASK-13950.26 use-case pins: code moved out of an endpoint reads endpoint-patched names only
through injection, and its ``deps.`` / ``state.`` / ``st.`` attribute reads name declared fields.

Nothing here imports chat code except the subprocess pin and the ladder test (inside the test).
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import os
import re
import subprocess  # nosec B404  # fixed argv, no shell
import sys
import textwrap
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from tldw_Server_API.tests.lint._ast_cache import APP_ROOT, REPO_ROOT
from tldw_Server_API.tests.lint.test_endpoint_monkeypatch_ratchet import iter_test_modules, patch_sites

pytestmark = pytest.mark.unit

CHAT_DIR = APP_ROOT / "core" / "Chat"
MANIFEST_DIR = REPO_ROOT / "Helper_Scripts" / "rag_split" / "manifests"
SCAN_ROOTS = (
    REPO_ROOT / "tldw_Server_API" / "tests",
    APP_ROOT / "core" / "MCP_unified" / "tests",
)
MODULE = "chat_service"
STRING_TARGET = re.compile(r"(?:^|\.)chat_service\.(\w+)")
PATCHERS = {"patch", "setattr", "delattr"}
KNOWN_TARGETS = {"perform_chat_api_call", "perform_chat_api_call_async", "log_llm_usage", "get_request_queue", "time", "logger"}
DESTINATIONS = (
    "completion_pipeline",
    "moderation_pipeline",
    "persistence_service",
    "response_processor",
    "streaming_pipeline",
    "tool_execution_service",
    "history_context",
)


# ---- the patch scan ---------------------------------------------------------------------------


def _files(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        if root.is_file():
            yield root
        elif root.is_dir():
            yield from sorted(root.rglob("*.py"))


def _alias_exprs(tree: ast.AST) -> set[str]:
    """Expressions that name ``chat_service`` here: an import of it, an ``x = <alias>`` binding, or ``*._chat_service``."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            out.update(a.asname or a.name for a in n.names if a.name == MODULE)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[-1] == MODULE:
                    out.add(a.asname or a.name)
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)]
    grew = True
    while grew:
        grew = False
        for n in assigns:
            if ast.unparse(n.value) in out:
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id not in out:
                        out.add(t.id)
                        grew = True
    return out


def _is_alias(expr: ast.expr, aliases: set[str]) -> bool:
    text = ast.unparse(expr)
    return text in aliases or text.split(".")[-1] == "_chat_service"


def _call_name(func: ast.expr) -> str | None:
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None


def _names_in(tree: ast.AST) -> set[str]:
    aliases = _alias_exprs(tree)
    found: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and (_call_name(n.func) in PATCHERS or _call_name(n.func) == "object") and n.args:
            first = n.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                m = STRING_TARGET.search(first.value)
                if m:
                    found.add(m.group(1))
                elif first.value.endswith(MODULE) and len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                    found.add(str(n.args[1].value))
            elif _is_alias(first, aliases) and len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                if isinstance(n.args[1].value, str):
                    found.add(n.args[1].value)
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(t, ast.Attribute) and _is_alias(t.value, aliases):
                    found.add(t.attr)
    return found


def patched_chat_service_names(test_roots: Iterable[Path]) -> frozenset[str]:
    """Names tests patch on ``chat_service``, in every form (prefiltered by the text ``chat_service``)."""
    names: set[str] = set()
    for path in _files(test_roots):
        text = path.read_text(encoding="utf-8", errors="replace")
        if MODULE in text:
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                pytest.fail(f"cannot scan {path}: {exc}", pytrace=False)
            names |= _names_in(tree)
    return frozenset(names)


@functools.cache
def _patched_names() -> frozenset[str]:
    return patched_chat_service_names(SCAN_ROOTS)


def __getattr__(name: str) -> frozenset[str]:
    """``PATCHED_CHAT_SERVICE_NAMES``, computed on first use so an unparsable test file cannot break collection."""
    if name == "PATCHED_CHAT_SERVICE_NAMES":
        return _patched_names()
    raise AttributeError(name)


SEEDED_SCAN = '''
from unittest.mock import patch
import pkg.core.Chat.chat_service as cs_mod
from pkg.core.Chat import chat_service


def test_forms(monkeypatch, mocker):
    alias = chat_service
    again = alias
    with patch("pkg.core.Chat.chat_service.NameA"):
        pass
    mocker.patch("pkg.core.Chat.chat_service.NameB")
    monkeypatch.setattr("pkg.core.Chat.chat_service.NameC", 1)
    monkeypatch.setattr(cs_mod, "NameD", 1)
    setattr(alias, "NameE", 1)
    patch.object(again, "NameF")
    cs_mod.NameG = 1
    monkeypatch.setattr("pkg.core.Chat.chat_service", "NameH", 1)
    monkeypatch.setattr(self._chat_service, "NameI", 1)
    patch("pkg.other_module.NotCounted")
'''


def test_patch_scan_finds_the_known_targets() -> None:
    assert _patched_names() >= KNOWN_TARGETS


def test_patch_scan_sees_each_form(tmp_path: Path) -> None:
    (tmp_path / "test_seeded.py").write_text(SEEDED_SCAN)
    (tmp_path / "test_unrelated.py").write_text("patch('pkg.other.X')\n")
    assert patched_chat_service_names([tmp_path]) == {f"Name{c}" for c in "ABCDEFGHI"}


# ---- moved code reads patched names through cs ------------------------------------------------


def c25_manifest_functions() -> dict[str, set[str]]:
    """``{module: {function names}}`` that the ``c25*`` manifests move, lift, relocate or give an entry."""
    out: dict[str, set[str]] = defaultdict(set)
    for path in sorted(MANIFEST_DIR.glob("c25*.py")):
        manifest: dict = {}
        for n in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MANIFEST" for t in n.targets):
                manifest = ast.literal_eval(n.value)
        for mv in manifest.get("moves", []):
            out[mv["module"]].add(mv["name"])
        for name, module in manifest.get("lift", {}).items():
            out[module].add(name)
        for item in [manifest["entry"]] if manifest.get("entry") else []:
            out[item["module"]].add(item["name"])
        for item in manifest.get("relocate", []):
            out[item["module"]].add(item["name"])
    return dict(out)


def _own_scope_nodes(fn: ast.AST) -> Iterable[ast.AST]:
    """Nodes of ``fn``'s own scope: nested def/lambda/class bodies are skipped (their names are theirs)."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(n))


def _local_names(fn: ast.AST) -> set[str]:
    out: set[str] = set()
    for a in ast.walk(fn.args):  # type: ignore[attr-defined]
        if isinstance(a, ast.arg):
            out.add(a.arg)
    for n in _own_scope_nodes(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.alias):
            out.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
    return out


def _bare_reads(scope: ast.AST, names: set[str], outer: set[str]) -> list[ast.Name]:
    """Loads of ``names`` that no enclosing function scope binds, descending into nested scopes."""
    bound = outer | _local_names(scope)
    found: list[ast.Name] = []
    for n in _own_scope_nodes(scope):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names and n.id not in bound:
            found.append(n)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            found += _bare_reads(n, names, bound)
    return found


def moved_chat_code_violations(chat_dir: Path, functions: dict[str, set[str]], patched: Iterable[str]) -> list[str]:
    """Moved functions that read a patched name bare, where the name is bound by an import of the module.

    ``cs.<name>`` is an attribute read, so it never matches. A name the function binds itself is its own.
    """
    patched = set(patched)
    out: list[str] = []
    for module, names in sorted(functions.items()):
        path = chat_dir / f"{module}.py"
        if not path.is_file():
            out.append(f"{module}.py: the manifest names functions in a module that does not exist")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = {
            (a.asname or a.name).split(".")[0]
            for top in tree.body
            for n in ast.walk(top)
            if isinstance(n, (ast.Import, ast.ImportFrom)) and not isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef))
            for a in n.names
        }
        for fn in (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names):
            out += [
                f"{path.name}:{n.lineno}: {fn.name} reads {n.id} bare; read it as cs.{n.id}"
                for n in _bare_reads(fn, patched & imported, set())
            ]
    return out


def test_moved_chat_code_reads_patched_names_through_chat_service() -> None:
    """Moved and lifted code of every ``c25*`` manifest reads a patched name only as ``cs.<name>``; the seeded test below proves the check itself."""
    assert c25_manifest_functions()
    assert moved_chat_code_violations(CHAT_DIR, c25_manifest_functions(), _patched_names()) == []


def test_a_bare_patched_name_in_a_moved_def_is_reported(tmp_path: Path) -> None:
    (tmp_path / "mini.py").write_text(
        textwrap.dedent(
            """\
            from pkg.llm import perform_chat_api_call
            from pkg.llm import unpatched_helper
            from pkg.Chat import chat_service as cs


            async def lifted(cst):
                unpatched_helper()
                return await perform_chat_api_call(cst)


            async def lifted_ok(cst):
                return await cs.perform_chat_api_call(cst)


            async def lifted_local(cst, perform_chat_api_call):
                return perform_chat_api_call(cst)


            async def not_moved(cst):
                return perform_chat_api_call(cst)
            """
        )
    )
    patched = {"perform_chat_api_call"}
    got = moved_chat_code_violations(tmp_path, {"mini": {"lifted", "lifted_ok", "lifted_local"}}, patched)
    assert len(got) == 1 and "lifted reads perform_chat_api_call bare" in got[0]
    (tmp_path / "nested.py").write_text(
        "from pkg.llm import perform_chat_api_call\n\n\nasync def outer(cst):\n"
        "    def inner(perform_chat_api_call):\n        perform_chat_api_call = 1\n        return perform_chat_api_call\n"
        "    return await perform_chat_api_call(inner)\n"
    )
    nested = moved_chat_code_violations(tmp_path, {"nested": {"outer"}}, patched)
    assert len(nested) == 1 and "outer reads perform_chat_api_call bare" in nested[0]
    assert moved_chat_code_violations(tmp_path, {"missing": {"f"}}, patched) != []
    assert moved_chat_code_violations(tmp_path, {}, patched) == []


def test_c25_manifest_functions_reads_every_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "c25x.py").write_text(
        "MANIFEST = {'base': 'x', 'moves': [{'name': 'm1', 'module': 'a', 'span': [1, 2]}], 'lift': {'l1': 'b'},\n"
        " 'entry': {'name': 'e1', 'module': 'a', 'doc': 'd'}, 'relocate': [{'name': 'r1', 'module': 'c'}]}\n"
    )
    (tmp_path / "t03_config.py").write_text("MANIFEST = {'moves': [{'name': 'rag', 'module': 'z', 'span': [1, 2]}]}\n")
    monkeypatch.setitem(globals(), "MANIFEST_DIR", tmp_path)
    assert c25_manifest_functions() == {"a": {"m1", "e1"}, "b": {"l1"}, "c": {"r1"}}


# ---- every chat module imports first in a fresh interpreter (R5) ------------------------------

IMPORT_FIRST = """
import importlib, sys
mod = importlib.import_module(sys.argv[1])
cs = importlib.import_module("tldw_Server_API.app.core.Chat.chat_service")
if "cs" in vars(mod):
    assert mod.cs is cs, f"{sys.argv[1]}.cs is not chat_service"
"""


def _fresh_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}}
    env.update(
        PYTHONPATH=str(REPO_ROOT),
        TEST_MODE="true",
        DISABLE_HEAVY_STARTUP="1",
        HTTP_PROXY="http://127.0.0.1:9",
        HTTPS_PROXY="http://127.0.0.1:9",
        NO_PROXY="localhost,127.0.0.1",
    )
    return env


CHAT_PKG = "tldw_Server_API.app.core.Chat"
IMPORT_FIRST_MODULES = (
    *(f"{CHAT_PKG}.{m}" for m in DESTINATIONS),
    f"{CHAT_PKG}.chat_service",
    f"{CHAT_PKG}.call_state",
    "tldw_Server_API.app.api.v1.endpoints.chat",
)


@pytest.mark.parametrize("module", IMPORT_FIRST_MODULES)
def test_each_chat_module_imports_first_in_a_fresh_interpreter(module: str) -> None:
    """Import ``module`` first, then ``chat_service``; a module that binds ``cs`` must bind ``chat_service`` itself.

    A module that never binds ``cs`` only has to import cleanly first.
    """
    assert importlib.util.find_spec(module) is not None
    r = subprocess.run(  # noqa: S603  # nosec B603  # sys.executable and a fixed script
        [sys.executable, "-c", IMPORT_FIRST, module],
        cwd=REPO_ROOT,
        env=_fresh_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]


def test_an_unparsable_test_file_is_a_named_failure_not_a_collection_error(tmp_path: Path) -> None:
    (tmp_path / "test_bad.py").write_text("import chat_service\ndef (:\n")
    with pytest.raises(pytest.fail.Exception, match=r"cannot scan .*test_bad\.py"):
        patched_chat_service_names([tmp_path])


# ---- the per-call state (R6) ------------------------------------------------------------------


def test_nonstream_call_params_match_the_executor_signature() -> None:
    from tldw_Server_API.app.core.Chat import call_state

    tree = ast.parse((CHAT_DIR / "chat_service.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_execute_non_stream_call_impl")
    assert call_state.NonStreamCall.PARAMS == tuple(a.arg for a in fn.args.kwonlyargs)
    assert len(call_state.NonStreamCall.PARAMS) == 30
    assert call_state.NonStreamCall.__slots__ == (*call_state.PARAMS, *call_state.LOCALS, "__weakref__")


def test_unset_call_slot_reads_like_an_unbound_local() -> None:
    from tldw_Server_API.app.core.Chat import call_state, chat_service

    cst = call_state.NonStreamCall.from_call_locals({n: n for n in call_state.PARAMS})
    assert cst.model == "model"
    with pytest.raises(UnboundLocalError):
        _ = cst.llm_response
    assert not issubclass(UnboundLocalError, chat_service._CHAT_NONCRITICAL_EXCEPTIONS)
    with pytest.raises(AttributeError):
        _ = cst.zzz
    assert not hasattr(cst, "zzz")


def test_stream_call_params_match_the_executor_signature() -> None:
    from tldw_Server_API.app.core.Chat import call_state

    tree = ast.parse((CHAT_DIR / "chat_service.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "execute_streaming_call")
    assert tuple(a.arg for a in fn.args.kwonlyargs) == call_state.StreamCall.PARAMS
    assert len(call_state.StreamCall.PARAMS) == 38
    assert call_state.StreamCall.__slots__ == (*call_state.StreamCall.PARAMS, *call_state.StreamCall.LOCALS, "__weakref__")
    assert not set(call_state.StreamCall.PARAMS) & set(call_state.StreamCall.LOCALS)


def test_unset_stream_call_slot_reads_like_an_unbound_local() -> None:
    from tldw_Server_API.app.core.Chat import call_state, chat_service

    cst = call_state.StreamCall.from_call_locals({n: n for n in call_state.StreamCall.PARAMS})
    assert cst.model == "model"
    with pytest.raises(UnboundLocalError):
        _ = cst.streaming_generator
    assert not issubclass(UnboundLocalError, chat_service._CHAT_NONCRITICAL_EXCEPTIONS)
    with pytest.raises(AttributeError):
        _ = cst.zzz
    assert not hasattr(cst, "zzz")


# ---- every cs.<attr> read in a destination resolves on chat_service ---------------------------


def cs_attr_reads(text: str) -> set[str]:
    """Attribute names read off the ``cs`` alias of ``chat_service`` (``from ... import chat_service as cs``) anywhere in ``text``."""
    tree = ast.parse(text)
    binds = any(
        isinstance(n, ast.ImportFrom) and any(a.name == MODULE and a.asname == "cs" for a in n.names) for n in ast.walk(tree)
    )
    if not binds:
        return set()
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "cs"}


def test_cs_attr_reads_finds_the_alias_reads_only() -> None:
    text = "from pkg.Chat import chat_service as cs\n\n\ndef f(cst):\n    return cs.a(cst.b, other.c)\n"
    assert cs_attr_reads(text) == {"a"}
    assert cs_attr_reads("def f(cs):\n    return cs.a\n") == set()


def test_every_cs_attribute_a_chat_module_reads_exists_on_chat_service() -> None:
    """A future unused-import cleanup in chat_service must not break moved code only at runtime (reads under ``suppress`` would hide it)."""
    import importlib

    cs = importlib.import_module("tldw_Server_API.app.core.Chat.chat_service")
    reads = {
        (module, attr)
        for module in DESTINATIONS
        if (CHAT_DIR / f"{module}.py").is_file()
        for attr in cs_attr_reads((CHAT_DIR / f"{module}.py").read_text(encoding="utf-8"))
    }
    assert reads
    assert sorted(f"{m}: cs.{a}" for m, a in reads if not hasattr(cs, a)) == []


# ---- TASK-13950.26: use-case code reads endpoint-patched names only through injection ---------

# endpoint (app-relative) -> modules holding code moved from it; later PRs insert in sorted position
HANDLER_USE_CASE_MODULES: dict[str, tuple[str, ...]] = {
    "api/v1/endpoints/character_chat_sessions.py": ("core/LLM_Calls/routing/auto_select.py",),
    "api/v1/endpoints/chat.py": (
        "api/v1/utils/chat_http_errors.py",
        "core/Chat/completion_admission.py",
        "core/Chat/completion_execution.py",
        "core/Chat/completion_preparation.py",
        "core/LLM_Calls/routing/auto_select.py",
    ),
    "api/v1/endpoints/persona.py": (
        "core/Persona/live_stream_dispatch.py",
        "core/Persona/live_stream_events.py",
        "core/Persona/live_stream_helpers.py",
        "core/Persona/live_stream_state.py",
        "core/Persona/live_stream_tools.py",
        "core/Persona/live_stream_turn.py",
        "core/Persona/live_stream_voice.py",
    ),
    "api/v1/endpoints/watchlists.py": ("core/Watchlists/output_policy.py",),
}
# endpoint -> {name: reason} for a patched name that is deliberately not injected
NOT_INJECTED: dict[str, dict[str, str]] = {
    "api/v1/endpoints/chat.py": {
        "logger": "patched only for `_schedule_audit_background_task`, which stays: `tests/Chat/unit/test_chat_endpoint_helpers.py:120,141`",
        "sys": "patched for the handler's `finally`, which stays: `test_chat_endpoint_simplified.py:3440`",
    },
    "api/v1/endpoints/persona.py": {},
}
DEPS_PROXIES: dict[str, str] = {
    "api/v1/endpoints/chat.py": "_ChatCompletionDeps",
    "api/v1/endpoints/persona.py": "_PersonaStreamDeps",
}
HANDLER_FUNCTIONS: dict[str, str] = {
    "api/v1/endpoints/chat.py": "create_chat_completion",
    "api/v1/endpoints/persona.py": "persona_stream",
}
STATE_CLASS = {"state": ("api/v1/endpoints/chat.py", "ChatCompletionCall"), "st": ("api/v1/endpoints/persona.py", "PersonaLiveStream")}
CALL_STATE = "core/Chat/call_state.py"


def _dotted(endpoint: str) -> str:
    return "tldw_Server_API.app." + endpoint.removesuffix(".py").replace("/", ".")


@functools.cache
def _all_patch_receivers() -> tuple[tuple[str, str], ...]:
    """Every ``(receiver, attr)`` of a counted patch site in the tests, scanned once."""
    out: list[tuple[str, str]] = []
    for path in iter_test_modules():
        source = path.read_bytes()
        if b"endpoints" not in source:
            continue
        out += [(s.receiver, s.attr) for s in patch_sites(ast.parse(source, filename=str(path))) if s.receiver and s.attr]
    return tuple(out)


def endpoint_patched_names(endpoint: str) -> frozenset[str]:
    """Attributes the tests patch on the endpoint module itself (receiver equal to its dotted name)."""
    dotted = _dotted(endpoint)
    return frozenset(attr for receiver, attr in _all_patch_receivers() if receiver == dotted)


def _top_level_names(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for top in tree.body:
        for n in ast.walk(top) if not isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else [top]:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            elif isinstance(n, ast.alias):
                out.add((n.asname or n.name).split(".")[0])
    return out


def _functions(tree: ast.Module) -> Iterable[ast.FunctionDef | ast.AsyncFunctionDef]:
    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield top
        elif isinstance(top, ast.ClassDef):
            yield from (n for n in top.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))


def handler_use_case_violations(
    app_root: Path,
    modules: Mapping[str, tuple[str, ...]],
    not_injected: Mapping[str, Mapping[str, str]],
    patched_names=endpoint_patched_names,
) -> list[str]:
    """Bare loads, in any function of a listed module, of a name the endpoint's tests patch and the module binds itself."""
    out: list[str] = []
    for endpoint, listed in sorted(modules.items()):
        patched = set(patched_names(endpoint)) - set(not_injected.get(endpoint, {}))
        for module in listed:
            path = app_root / module
            if not path.is_file():
                out.append(f"{module}: listed for {endpoint} but does not exist")
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            names = patched & _top_level_names(tree)
            for fn in _functions(tree):
                out += [
                    f"{module}:{n.lineno}: {fn.name} reads {n.id} bare ({endpoint} patches it); read it as deps.{n.id}"
                    for n in _bare_reads(fn, names, set())
                ]
    return out


def test_handler_use_case_code_reads_no_endpoint_patched_name_bare() -> None:
    """Moved use-case code reads a name its endpoint's tests patch only through injection, or the patch goes inert."""
    assert handler_use_case_violations(APP_ROOT, HANDLER_USE_CASE_MODULES, NOT_INJECTED) == []


def persona_glob_mismatch(app_root: Path, listed: Iterable[str]) -> list[str]:
    """Files the ``live_stream_*.py`` glob finds that are not listed (``+``), and listed names it does not find (``-``)."""
    globbed = {p.relative_to(app_root).as_posix() for p in (app_root / "core/Persona").glob("live_stream_*.py")}
    return [f"+{m}" for m in sorted(globbed - set(listed))] + [f"-{m}" for m in sorted(set(listed) - globbed)]


def test_the_listed_persona_modules_are_exactly_the_live_stream_glob() -> None:
    """A new ``live_stream_*.py`` must be listed, or the attribute, patched-name and closure pins never see it."""
    listed = HANDLER_USE_CASE_MODULES["api/v1/endpoints/persona.py"]
    assert listed, "no persona module is listed"
    assert persona_glob_mismatch(APP_ROOT, listed) == []


def test_an_unlisted_or_missing_live_stream_module_is_reported(tmp_path: Path) -> None:
    (tmp_path / "core/Persona").mkdir(parents=True)
    for name in ("live_stream_a.py", "live_stream_new.py"):
        (tmp_path / "core/Persona" / name).write_text("")
    listed = ("core/Persona/live_stream_a.py", "core/Persona/live_stream_gone.py")
    assert persona_glob_mismatch(tmp_path, listed) == ["+core/Persona/live_stream_new.py", "-core/Persona/live_stream_gone.py"]


def test_every_listed_use_case_module_exists_and_not_injected_names_are_patched() -> None:
    assert all((APP_ROOT / m).is_file() for mods in HANDLER_USE_CASE_MODULES.values() for m in mods)
    for endpoint, names in NOT_INJECTED.items():
        assert set(names) <= endpoint_patched_names(endpoint), f"{endpoint}: a NOT_INJECTED name is no longer patched"


PERSONA_PACKAGE = "tldw_Server_API.app.core.Persona"
PERSONA_STREAM_BANNED = ("fastapi", "starlette", "tldw_Server_API.app.api")


def _banned_module(name: str) -> bool:
    return any(name == b or name.startswith(b + ".") for b in PERSONA_STREAM_BANNED)


def banned_persona_stream_imports(source: str) -> list[str]:
    """Banned modules a ``live_stream_*.py`` source imports, anywhere in the file.

    Covers ``import x``, ``from x import y`` (also ``from tldw_Server_API.app import api``), relative imports
    resolved against ``tldw_Server_API.app.core.Persona``, imports inside functions or ``if`` blocks, and
    ``importlib.import_module`` / ``__import__`` with a literal string. Transitive imports (a core module that
    itself imports fastapi) are NOT covered.
    """
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = PERSONA_PACKAGE.split(".")
                base = ".".join([*parts[: len(parts) - node.level + 1], *([node.module] if node.module else [])])
            names = [base, *(f"{base}.{a.name}" for a in node.names)]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if called in {"import_module", "__import__"} and isinstance(node.args[0].value, str):
                names = [node.args[0].value]
        out += [f"{node.lineno}: {n}" for n in names if _banned_module(n)][:1]
    return out


@pytest.mark.parametrize(
    "source",
    [
        "from fastapi import WebSocket",
        "import starlette.websockets",
        "from tldw_Server_API.app import api",
        "from tldw_Server_API.app.api.v1 import x",
        "from ...api import x",
        "def f():\n    import fastapi\n",
        "import importlib\nimportlib.import_module('tldw_Server_API.app.api.v1.endpoints.persona')",
        "__import__('fastapi')",
    ],
)
def test_banned_persona_stream_imports_flags_each_form(source: str) -> None:
    assert banned_persona_stream_imports(source) != []


def test_banned_persona_stream_imports_passes_a_clean_source() -> None:
    clean = (
        "from typing import TYPE_CHECKING\n"
        "from tldw_Server_API.app.core.Streaming.streams import WebSocketStream\n"
        "from . import live_control\n"
        "from .live_control import persona_live_stream_registry\n"
        "if TYPE_CHECKING:\n    from tldw_Server_API.app.core.Persona.session_manager import SessionManager\n"
    )
    assert banned_persona_stream_imports(clean) == []


def test_core_persona_stream_modules_import_no_websocket_or_api() -> None:
    """D9: ``core/Persona/live_stream_*.py`` imports no fastapi, starlette or ``tldw_Server_API.app.api`` module.

    Guards every module of the persona live stream (the test counts them). Direct imports only:
    a module that reaches fastapi through another core module is not caught here.
    """
    paths = sorted((APP_ROOT / "core/Persona").glob("live_stream_*.py"))
    assert paths, "the glob matches no live_stream module, so nothing was scanned"
    found = [f"{path.name}:{hit}" for path in paths for hit in banned_persona_stream_imports(path.read_text(encoding="utf-8"))]
    assert found == []


def _literal_strings(node: ast.AST | None, consts: Mapping[str, ast.AST]) -> list[str]:
    """Strings of a tuple/list/set/frozenset literal, following ``a + b`` and names bound to literals."""
    if isinstance(node, ast.Name) and node.id in consts:
        return _literal_strings(consts[node.id], consts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal_strings(node.left, consts) + _literal_strings(node.right, consts)
    if isinstance(node, ast.Call) and node.args:
        return _literal_strings(node.args[0], consts)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _module_consts(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n.value
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
            out[n.target.id] = n.value
    return out


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    return next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name), None)


def proxy_names(app_root: Path, endpoint: str, proxies: Mapping[str, str]) -> set[str]:
    """The ``NAMES`` literal of the endpoint's deps proxy; a missing or renamed proxy or ``NAMES`` raises ``LookupError``."""
    path = app_root / endpoint
    cls = _find_class(ast.parse(path.read_text(encoding="utf-8")), proxies[endpoint]) if path.is_file() else None
    if cls is None:
        raise LookupError(f"{endpoint}: deps proxy class {proxies[endpoint]} not found")
    for n in cls.body:
        target = n.target if isinstance(n, ast.AnnAssign) else n.targets[0] if isinstance(n, ast.Assign) else None
        if isinstance(target, ast.Name) and target.id == "NAMES":
            return set(_literal_strings(n.value, {}))
    raise LookupError(f"{endpoint}: {proxies[endpoint]} has no NAMES")


def state_slots(app_root: Path, alias: str, modules: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Declared fields of the class behind ``state`` (``ChatCompletionCall``) or ``st`` (``PersonaLiveStream``); a missing class raises ``LookupError``.

    Method names are not fields: ``state_methods`` lists them, and a method may be read or called, never stored.
    """
    endpoint, cls_name = STATE_CLASS[alias]
    if alias == "state":
        path = app_root / CALL_STATE
        paths = [path] if path.is_file() else []
    else:
        paths = [app_root / m for m in modules.get(endpoint, ()) if (app_root / m).is_file()]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = _find_class(tree, cls_name)
        if cls is None:
            continue
        consts = _module_consts(tree)
        slots: set[str] = {"deps"} if alias == "st" else set()
        for n in cls.body:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
            for t in targets:
                if isinstance(t, ast.Name):
                    value = getattr(n, "value", None)
                    if t.id in {"PARAMS", "LOCALS", "__slots__"}:
                        slots |= set(_literal_strings(value, consts))
                    else:
                        slots.add(t.id)
        return slots
    raise LookupError(f"{alias}: state class {cls_name} not found")


def state_methods(app_root: Path, alias: str, modules: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Method names of the class behind ``state`` or ``st``; a missing class raises ``LookupError``."""
    endpoint, cls_name = STATE_CLASS[alias]
    paths = [app_root / CALL_STATE] if alias == "state" else [app_root / m for m in modules.get(endpoint, ())]
    for path in paths:
        cls = _find_class(ast.parse(path.read_text(encoding="utf-8")), cls_name) if path.is_file() else None
        if cls is not None:
            return {n.name for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    raise LookupError(f"{alias}: state class {cls_name} not found")


def _scope_attribute_reads(scope: ast.AST) -> list[tuple[str, str, int, bool]]:
    """``(kind, attribute, line, is_store)`` for ``deps.x``, ``st.deps.x``, ``state.x`` and ``st.x`` in ``scope``.

    Loads, stores and deletes all count (a misspelled store is as wrong as a misspelled read);
    The last element is True for a store or delete: the only forms that may not name a method (a bound method is a
    legitimate callback to pass or call).
    """
    out: list[tuple[str, str, int, bool]] = []
    for n in ast.walk(scope):
        if not isinstance(n, ast.Attribute):
            continue
        v = n.value
        if isinstance(v, ast.Name) and v.id in {"deps", "state", "st"}:
            out.append((v.id, n.attr, n.lineno, not isinstance(n.ctx, ast.Load)))
        elif isinstance(v, ast.Attribute) and v.attr == "deps" and isinstance(v.value, ast.Name) and v.value.id == "st":
            out.append(("deps", n.attr, n.lineno, not isinstance(n.ctx, ast.Load)))
    return out


def attribute_violations(
    app_root: Path, modules: Mapping[str, tuple[str, ...]], proxies: Mapping[str, str], handlers: Mapping[str, str]
) -> list[str]:
    out: list[str] = []
    for endpoint in sorted(set(modules) | set(handlers)):
        scopes: list[tuple[str, ast.AST]] = []
        for module in modules.get(endpoint, ()):
            path = app_root / module
            if path.is_file():
                scopes.append((module, ast.parse(path.read_text(encoding="utf-8"))))
        handler_path = app_root / endpoint
        if endpoint in handlers and handler_path.is_file():
            fn = next(
                (n for n in ast.walk(ast.parse(handler_path.read_text(encoding="utf-8")))
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == handlers[endpoint]),
                None,
            )
            if fn is not None:
                scopes.append((endpoint, fn))
        names = proxy_names(app_root, endpoint, proxies) if endpoint in proxies else None  # an endpoint with no proxy has no deps reads
        for where, scope in scopes:
            for kind, attr, line, is_store in _scope_attribute_reads(scope):
                if kind == "deps":
                    # a persona module's `st.deps.x` reads the persona proxy; a chat module's `deps.x` the chat proxy
                    if names is not None and attr not in names:  # None only for an endpoint with no proxy
                        out.append(f"{where}:{line}: deps.{attr} is not in {proxies[endpoint]}.NAMES")
                    continue
                own = STATE_CLASS[kind][0]
                if own != endpoint:
                    continue
                slots = state_slots(app_root, kind, modules)
                if attr not in slots and not (not is_store and attr in state_methods(app_root, kind, modules)):
                    out.append(f"{where}:{line}: {kind}.{attr} is not a {STATE_CLASS[kind][1]} field")
    return out


def undeclared_attribute_reads(app_root: Path) -> list[str]:
    """``deps.x`` / ``st.deps.x`` outside the proxy's ``NAMES``; ``state.x`` / ``st.x`` outside the state class; a missing proxy or class raises."""
    return attribute_violations(app_root, HANDLER_USE_CASE_MODULES, DEPS_PROXIES, HANDLER_FUNCTIONS)


def test_use_case_attribute_reads_name_declared_fields() -> None:
    assert undeclared_attribute_reads(APP_ROOT) == []


def _mini_tree(root: Path) -> None:
    files = {
        "api/v1/endpoints/chat.py": (
            "class _ChatCompletionDeps:\n    NAMES: frozenset[str] = frozenset({'route_model', 'logger'})\n\n\n"
            "async def create_chat_completion(deps, state):\n    deps.route_model\n    deps.UNKNOWN_HANDLER\n    return state.known\n"
        ),
        "api/v1/endpoints/persona.py": (
            "class _PersonaStreamDeps:\n    NAMES = frozenset({'helper'})\n"
        ),
        "core/Chat/call_state.py": (
            "PARAMS = ('known',)\nLOCALS = ('local_slot',)\n\n\nclass ChatCompletionCall:\n"
            "    PARAMS = PARAMS\n    LOCALS = LOCALS\n    __slots__ = (*PARAMS, *LOCALS)\n\n    def release(self):\n        pass\n"
        ),
        "core/uc_chat.py": (
            "from pkg import route_model\n\n\ndef bare():\n    return route_model()\n\n\n"
            "def injected(deps, state):\n    deps.route_model\n    deps.UNKNOWN\n    state.known\n    state.local_slot\n    state.unknown_slot\n    state.misspelled = 1\n    state.misspelled_read\n    state.release()\n    state.release = 1\n"
            "\n\ndef shadowed(route_model):\n    return route_model()\n"
        ),
        "core/uc_persona.py": (
            "class PersonaLiveStream:\n    __slots__ = ('ws',)\n    kind = 1\n\n    def run(self):\n        return self.ws\n\n\n"
            "def use(st):\n    st.ws\n    st.kind\n    st.run()\n    st.deps.helper\n    st.deps.UNKNOWN_P\n    st.unknown_slot\n    st.run\n"
        ),
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def test_a_bare_patched_read_is_reported_and_an_injected_one_is_not(tmp_path: Path) -> None:
    _mini_tree(tmp_path)
    got = handler_use_case_violations(
        tmp_path, {"api/v1/endpoints/chat.py": ("core/uc_chat.py",)}, {}, lambda endpoint: frozenset({"route_model"})
    )
    assert len(got) == 1 and "bare reads route_model bare" in got[0]
    waived = handler_use_case_violations(
        tmp_path, {"api/v1/endpoints/chat.py": ("core/uc_chat.py",)}, {"api/v1/endpoints/chat.py": {"route_model": "why"}},
        lambda endpoint: frozenset({"route_model"}),
    )
    assert waived == []
    missing = handler_use_case_violations(tmp_path, {"api/v1/endpoints/chat.py": ("core/nope.py",)}, {}, lambda e: frozenset())
    assert len(missing) == 1 and "does not exist" in missing[0]


def test_an_undeclared_deps_state_or_st_read_is_reported(tmp_path: Path) -> None:
    _mini_tree(tmp_path)
    got = attribute_violations(
        tmp_path,
        {"api/v1/endpoints/chat.py": ("core/uc_chat.py",), "api/v1/endpoints/persona.py": ("core/uc_persona.py",)},
        DEPS_PROXIES,
        {"api/v1/endpoints/chat.py": "create_chat_completion"},
    )
    text = "\n".join(got)
    assert "deps.UNKNOWN is not in" in text and "deps.UNKNOWN_HANDLER is not in" in text and "deps.UNKNOWN_P is not in" in text
    assert "state.unknown_slot is not a ChatCompletionCall field" in text
    assert "st.unknown_slot is not a PersonaLiveStream field" in text
    assert "state.misspelled is not a ChatCompletionCall field" in text  # a misspelled store
    assert text.count("state.release is not a ChatCompletionCall field") == 1  # storing to a method name; calling it passes
    assert "state.misspelled_read is not a ChatCompletionCall field" in text  # a misspelled read
    assert len(got) == 8, got  # the declared reads (deps.route_model, state.known/local_slot/release(), st.ws/kind/run, bare st.run) pass


def test_a_missing_or_renamed_proxy_or_state_class_fails_the_attribute_check(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "m.py").write_text("def f(deps, state, st):\n    return deps.x, state.y, st.z, st.deps.w\n")
    with pytest.raises(LookupError, match="deps proxy class _ChatCompletionDeps not found"):
        attribute_violations(tmp_path, {"api/v1/endpoints/chat.py": ("core/m.py",)}, DEPS_PROXIES, {})
    _mini_tree(tmp_path)
    ep = tmp_path / "api/v1/endpoints/chat.py"
    ep.write_text(ep.read_text().replace("_ChatCompletionDeps", "_RenamedDeps"))
    with pytest.raises(LookupError, match="deps proxy class _ChatCompletionDeps not found"):
        attribute_violations(tmp_path, {"api/v1/endpoints/chat.py": ("core/uc_chat.py",)}, DEPS_PROXIES, {})
    ep.write_text(ep.read_text().replace("_RenamedDeps", "_ChatCompletionDeps"))
    state = tmp_path / "core/Chat/call_state.py"
    state.write_text(state.read_text().replace("ChatCompletionCall", "RenamedCall"))
    with pytest.raises(LookupError, match="state class ChatCompletionCall not found"):
        attribute_violations(tmp_path, {"api/v1/endpoints/chat.py": ("core/uc_chat.py",)}, DEPS_PROXIES, {})
    persona = tmp_path / "core/uc_persona.py"
    persona.write_text(persona.read_text().replace("PersonaLiveStream", "RenamedStream"))
    with pytest.raises(LookupError, match="state class PersonaLiveStream not found"):
        attribute_violations(tmp_path, {"api/v1/endpoints/persona.py": ("core/uc_persona.py",)}, DEPS_PROXIES, {})


# TASK-13950.26 PR C: the watchlists outputs purge runs through core, not the DB handle.
WATCHLISTS_ENDPOINT = APP_ROOT / "api" / "v1" / "endpoints" / "watchlists.py"
PURGE_HANDLERS = frozenset(
    {"create_output", "list_outputs", "get_output", "download_output", "get_output_evidence", "get_output_readiness"}
)


def purge_calls(tree: ast.AST) -> list[tuple[str, str]]:
    """``(enclosing function, receiver name)`` for every ``<x>.purge_expired_outputs(`` call."""
    found: list[tuple[str, str]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "purge_expired_outputs"
            ):
                recv = node.func.value
                found.append((fn.name, recv.id if isinstance(recv, ast.Name) else ast.dump(recv)))
    return found


def purge_violations(calls: list[tuple[str, str]]) -> list[str]:
    bad = [f"{fn}: receiver {recv}" for fn, recv in calls if recv != "_output_policy" or fn not in PURGE_HANDLERS]
    if len(calls) != 10:
        bad.append(f"expected 10 purge calls, found {len(calls)}")
    return bad


def test_watchlists_outputs_purge_through_core() -> None:
    from tldw_Server_API.tests.lint._ast_cache import parse_tree

    tree = parse_tree(APP_ROOT)[WATCHLISTS_ENDPOINT.resolve()]
    assert purge_violations(purge_calls(tree)) == []


def test_a_direct_purge_call_is_reported() -> None:
    src = textwrap.dedent(
        """
        def list_outputs(collections_db):
            collections_db.purge_expired_outputs()
        """
    )
    assert purge_violations(purge_calls(ast.parse(src))) == [
        "list_outputs: receiver collections_db",
        "expected 10 purge calls, found 1",
    ]


def test_chat_completion_call_params_match_the_handler_signature() -> None:
    from tldw_Server_API.app.core.Chat import call_state

    tree = ast.parse((APP_ROOT / "api/v1/endpoints/chat.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "create_chat_completion")
    assert call_state.CHAT_COMPLETION_PARAMS == tuple(a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs))
    assert len(call_state.CHAT_COMPLETION_PARAMS) == 14


def test_unset_chat_completion_slot_reads_like_an_unbound_local() -> None:
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_ep
    from tldw_Server_API.app.core.Chat import call_state

    state = call_state.ChatCompletionCall()
    with pytest.raises(UnboundLocalError):
        _ = state.request_data
    assert not issubclass(UnboundLocalError, chat_ep._CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS)
    state = call_state.ChatCompletionCall.from_call_locals({n: n for n in call_state.CHAT_COMPLETION_PARAMS})
    assert state.request_data == "request_data"
    with pytest.raises(AttributeError):
        _ = state.zzz
    assert not hasattr(state, "zzz")


def test_persona_live_stream_params_match_the_handler_signature() -> None:
    from tldw_Server_API.app.core.Persona import live_stream_state

    tree = ast.parse((APP_ROOT / "api/v1/endpoints/persona.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "persona_stream")
    assert live_stream_state.PARAMS == tuple(a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs))
    assert live_stream_state.PersonaLiveStream.PARAMS == live_stream_state.PARAMS
    assert len(live_stream_state.PARAMS) == 2
    assert not set(live_stream_state.PARAMS) & set(live_stream_state.LOCALS)
    assert live_stream_state.PersonaLiveStream.__slots__ == (*live_stream_state.PARAMS, *live_stream_state.LOCALS, "deps", "__weakref__")


def test_unset_persona_live_stream_slot_reads_like_an_unbound_local() -> None:
    from tldw_Server_API.app.core.Persona import live_stream_state

    st = live_stream_state.PersonaLiveStream()
    with pytest.raises(UnboundLocalError):
        _ = st.ws
    st = live_stream_state.PersonaLiveStream.from_call_locals({n: n for n in live_stream_state.PARAMS})
    assert st.ws == "ws"
    with pytest.raises(UnboundLocalError):
        _ = st.stream
    with pytest.raises(AttributeError):
        _ = st.zzz
    assert not hasattr(st, "zzz")


# TASK-13950.26 PR F1: nothing may look the handler's locals up by name, because they live on the call state.
REFLECTION_CALLS = frozenset({"locals", "vars", "dir"})
HANDLER_FILES = {"chat.py": "create_chat_completion", "persona.py": "persona_stream"}


def reflection_calls(fn: ast.AST) -> list[tuple[str, int]]:
    """``(name, line)`` for every ``locals()``/``vars()``/``dir()`` call in ``fn`` except the ``from_call_locals(locals())`` prologue."""
    prologue = {
        id(arg)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "from_call_locals"
        for arg in n.args
    }
    return [
        (n.func.id, n.lineno)
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in REFLECTION_CALLS and id(n) not in prologue
    ]


def _handler(path: Path, name: str) -> ast.AST:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def use_case_reflection_calls(app_root: Path, endpoint: str, modules: Mapping[str, tuple[str, ...]]) -> list[str]:
    """``module:line name()`` for each ``locals()``/``vars()``/``dir()`` call in the modules listed for ``endpoint``."""
    out: list[str] = []
    for module in modules[endpoint]:
        tree = ast.parse((app_root / module).read_text(encoding="utf-8"))
        out += [f"{module}:{line} {name}()" for name, line in reflection_calls(tree)]
    return out


@pytest.mark.parametrize("file,name", sorted(HANDLER_FILES.items()))
def test_the_handlers_look_up_no_local_by_name(file: str, name: str) -> None:
    endpoint = f"api/v1/endpoints/{file}"
    assert reflection_calls(_handler(APP_ROOT / endpoint, name)) == []
    assert HANDLER_USE_CASE_MODULES[endpoint], "no use-case module is listed, so none was scanned"
    assert use_case_reflection_calls(APP_ROOT, endpoint, HANDLER_USE_CASE_MODULES) == []


def test_a_locals_lookup_in_a_use_case_module_is_reported(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "core/uc.py").write_text("def f():\n    return locals().get('x')\n")
    assert use_case_reflection_calls(tmp_path, "e.py", {"e.py": ("core/uc.py",)}) == ["core/uc.py:2 locals()"]


def test_a_locals_lookup_is_reported_except_the_prologue(tmp_path: Path) -> None:
    src = (
        "async def h(a):\n    state = C.from_call_locals(locals())\n    x = locals().get('y')\n"
        "    return vars(), dir(), state\n"
    )
    path = tmp_path / "h.py"
    path.write_text(src)
    assert sorted(reflection_calls(_handler(path, "h")), key=lambda c: c[::-1]) == [("locals", 3), ("dir", 4), ("vars", 4)]


# TASK-13950.26 PR F1: every closure the handler stores on `state` is dropped by release(), or is a known capture-free one.
CAPTURE_FREE_STORES = frozenset({"provider_requires_api_key", "provider_auth_is_resolved"})  # plain helpers that capture nothing


def closure_stores(fn: ast.AST) -> set[str]:
    """Slot names assigned ``state.x = <nested def | lambda | partial(...)>`` anywhere in the handler."""
    nested = {n.name for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not fn}
    out: set[str] = set()
    for n in ast.walk(fn):
        if not isinstance(n, ast.Assign):
            continue
        v = n.value
        callee = v.func if isinstance(v, ast.Call) else None
        is_closure = (
            (isinstance(v, ast.Name) and v.id in nested)
            or isinstance(v, ast.Lambda)
            or (isinstance(callee, ast.Name) and callee.id == "partial")
            or (isinstance(callee, ast.Attribute) and callee.attr == "partial")
        )
        if is_closure:
            out |= {t.attr for t in n.targets if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "state"}
    return out


def unreleased_closure_stores(fn: ast.AST, released: frozenset[str]) -> list[str]:
    return sorted(closure_stores(fn) - released - CAPTURE_FREE_STORES)


# every slot a closure is stored in, wherever the code lives; a move between the handler and a use-case module keeps this set
CLOSURE_STORES_AT_BASE = frozenset(
    {
        "_active_provider_uses_openai_oauth",
        "_await_in_stream_preflight_budget",
        "_execute_stream_response",
        "_get_moderation_with_guardian",
        "_is_auth_401_error",
        "_mark_provider_used",
        "_on_stream_full_reply_for_persona_telemetry",
        "_record_openai_oauth_retry",
        "completion_save_message",
        "llm_call_func",
        "provider_auth_is_resolved",
        "provider_requires_api_key",
        "rebuild_call_params_for_provider",
    }
)


def use_case_closure_stores(app_root: Path, modules: Iterable[str]) -> set[str]:
    """Closure stores of every function (nested ones included) in the listed use-case modules."""
    out: set[str] = set()
    for module in modules:
        tree = ast.parse((app_root / module).read_text(encoding="utf-8"))
        for fn in _functions(tree):
            out |= closure_stores(fn)
    return out


def test_release_drops_every_closure_the_handler_stores_on_state() -> None:
    from tldw_Server_API.app.core.Chat import call_state

    released = frozenset(call_state.CHAT_COMPLETION_CLOSURE_SLOTS)
    fn = _handler(APP_ROOT / "api/v1/endpoints/chat.py", "create_chat_completion")
    in_handler = closure_stores(fn)
    in_use_cases = use_case_closure_stores(APP_ROOT, HANDLER_USE_CASE_MODULES["api/v1/endpoints/chat.py"])
    assert in_handler | in_use_cases  # the scan is not vacuous
    assert in_handler | in_use_cases == CLOSURE_STORES_AT_BASE  # a moved closure is still seen
    assert sorted((in_handler | in_use_cases) - released - CAPTURE_FREE_STORES) == []
    assert unreleased_closure_stores(fn, released) == []
    assert released <= set(call_state.ChatCompletionCall.__slots__)


# TASK-13950.26 PR I (D19): release() deletes the closure slots, so a nested def that runs late (a worker thread after a
# cancel) must read the closure through a frame local bound while the slot was set, never through `state.<slot>`.
def late_slot_reads(fn: ast.AST, slots: frozenset[str]) -> list[tuple[str, int]]:
    """``(slot, line)`` for each ``state.<slot>`` load inside a def or lambda nested in ``fn``."""
    out: list[tuple[str, int]] = []

    def visit(node: ast.AST, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            inner = nested or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if (
                nested
                and isinstance(child, ast.Attribute)
                and isinstance(child.ctx, ast.Load)
                and isinstance(child.value, ast.Name)
                and child.value.id == "state"
                and child.attr in slots
            ):
                out.append((child.attr, child.lineno))
            visit(child, inner)

    visit(fn, False)
    return out


def chat_late_slot_reads(app_root: Path, modules: Iterable[str]) -> list[str]:
    from tldw_Server_API.app.core.Chat import call_state

    slots = frozenset(call_state.CHAT_COMPLETION_CLOSURE_SLOTS)
    out: list[str] = []
    handler = _handler(app_root / "api/v1/endpoints/chat.py", "create_chat_completion")
    out += [f"chat.py:{line}: {slot}" for slot, line in late_slot_reads(handler, slots)]
    for module in modules:
        tree = ast.parse((app_root / module).read_text(encoding="utf-8"))
        for fn in _functions(tree):
            out += [f"{module}:{line}: {fn.name} reads state.{slot}" for slot, line in late_slot_reads(fn, slots)]
    return sorted(out)


# TASK-13950.26 PR J: the reads below moved with the execution spans. Each sits in a def that runs only while the handler
# is alive, so the slot is still set: `_execute_non_stream_response` is awaited in the handler's own task, and
# `_execute_stream_response` reads `state.completion_save_message` while it builds the arguments of its one call, which is
# the first step of the task `_await_provider_stream_operation` creates and then awaits; the handler cannot exit before that
# step has run or been cancelled, and `release()` runs after. `test_a_late_slot_reader_is_only_ever_called` pins that the
# two defs are called and never stored, passed or returned.
KNOWN_LATE_SLOT_READS = [
    "core/Chat/completion_execution.py: _prepare_chat_stream_branch reads state.completion_save_message",
    "core/Chat/completion_execution.py: _run_chat_non_stream_branch reads state.completion_save_message",
    "core/Chat/completion_execution.py: _run_chat_non_stream_branch reads state.llm_call_func",
]
LATE_SLOT_READER_DEFS = ("_execute_stream_response", "_execute_non_stream_response")


def escaping_references(tree: ast.AST, names: Iterable[str]) -> list[tuple[str, int]]:
    """``(name, line)`` for each use of a def in ``names`` other than calling it, binding it, or storing it on ``state``.

    Allowed: the def itself, ``name(...)``, ``state.name = name`` (a closure slot), and ``name = state.name``
    (re-reading that slot in a later phase). Anything else (a callback argument, a return, a task or a list) could
    run the def after the handler has returned.
    """
    wanted = frozenset(names)
    allowed: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            allowed.add(id(node.func))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if isinstance(target, ast.Attribute) and isinstance(value, ast.Name) and value.id == target.attr:
                allowed.add(id(value))
            elif isinstance(target, ast.Name) and isinstance(value, ast.Attribute) and value.attr == target.id:
                allowed.add(id(value))
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in wanted and id(node) not in allowed:
            out.append((node.id, node.lineno))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in wanted and id(node) not in allowed:
            out.append((node.attr, node.lineno))
    return sorted(out)


def test_no_nested_def_reads_a_released_slot_through_state() -> None:
    found = chat_late_slot_reads(APP_ROOT, HANDLER_USE_CASE_MODULES["api/v1/endpoints/chat.py"])
    assert sorted(re.sub(r":\d+:", ":", hit) for hit in found) == KNOWN_LATE_SLOT_READS


def unbudgeted_calls(tree: ast.AST, name: str, wrapper: str) -> list[int]:
    """Lines of each call of ``name`` that is not a direct argument of a call of ``wrapper``."""
    wrapped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == wrapper:
            wrapped |= {id(arg) for arg in node.args}
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name and id(node) not in wrapped
    )


def test_the_stream_executor_is_only_called_inside_the_preflight_budget() -> None:
    """The one call must stay awaited through the budget guard, which keeps its first step inside the handler's wait."""
    tree = ast.parse((APP_ROOT / "core/Chat/completion_execution.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_execute_stream_response"]
    assert len(calls) == 1  # the scan is not vacuous
    assert unbudgeted_calls(tree, "_execute_stream_response", "_await_in_stream_preflight_budget") == []


def test_a_stream_executor_call_outside_the_budget_guard_is_reported() -> None:
    tree = ast.parse(
        "async def h():\n    a = await guard(run(1))\n    b = create_task(run(2))\n    c = await guard(other(run(3)))\n"
    )
    assert unbudgeted_calls(tree, "run", "guard") == [3, 4]


def test_a_late_slot_reader_is_only_ever_called() -> None:
    tree = ast.parse((APP_ROOT / "core/Chat/completion_execution.py").read_text(encoding="utf-8"))
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert set(LATE_SLOT_READER_DEFS) <= defined  # the scan is not vacuous
    assert escaping_references(tree, LATE_SLOT_READER_DEFS) == []


def test_a_def_that_escapes_is_reported_and_a_call_or_slot_store_is_not() -> None:
    tree = ast.parse(
        "async def h(state):\n    async def run():\n        return state.cb\n    state.run = run\n    run = state.run\n"
        "    await run()\n    keep(run)\n    task = create_task(run)\n    return run\n"
    )
    assert escaping_references(tree, ["run"]) == [("run", 7), ("run", 8), ("run", 9)]


def test_a_nested_state_slot_read_is_reported_and_a_store_or_outer_read_is_not(tmp_path: Path) -> None:
    src = (
        "async def h(state):\n    state.cb = 1\n    x = state.cb\n    async def inner():\n        return state.cb\n"
        "    f = lambda: state.cb\n    state.cb = inner\n    state.other = 2\n    def g():\n        return state.other\n"
    )
    path = tmp_path / "h.py"
    path.write_text(src)
    assert late_slot_reads(_handler(path, "h"), frozenset({"cb"})) == [("cb", 5), ("cb", 6)]


def test_an_unlisted_closure_store_in_a_use_case_module_is_reported(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "core/uc.py").write_text(
        "async def prepare(state, deps):\n    async def inner():\n        return state\n    state.new_cb = inner\n"
        "    state.plain = 3\n"
    )
    assert use_case_closure_stores(tmp_path, ["core/uc.py"]) == {"new_cb"}


def test_an_unlisted_closure_store_is_reported(tmp_path: Path) -> None:
    src = (
        "async def h(state):\n    async def new_cb():\n        return state\n    state.new_cb = new_cb\n"
        "    state.listed = lambda: state\n    state.p = partial(f, 1)\n    state.q = functools.partial(f)\n"
        "    state.provider_requires_api_key = lambda: 1\n    state.data = 3\n"
    )
    path = tmp_path / "h.py"
    path.write_text(src)
    assert unreleased_closure_stores(_handler(path, "h"), frozenset({"listed"})) == ["new_cb", "p", "q"]


# TASK-13950.26 PR H: a deps proxy keeps no value, so a patch made at any time (even on a live socket) lands.
_PROXY_GETATTR = ["if name not in self.NAMES:\n    raise AttributeError(name)", "return getattr(_THIS_MODULE, name)"]


def deps_proxy_violations(app_root: Path, proxies: Mapping[str, str]) -> list[str]:
    """Shape violations of each endpoint's deps proxy class that exists; a proxy that does not exist yet is skipped."""
    out: list[str] = []
    for endpoint, cls_name in sorted(proxies.items()):
        path = app_root / endpoint
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = _find_class(tree, cls_name)
        if cls is None:
            continue
        where = f"{endpoint}:{cls_name}"
        slots = next(
            (n for n in cls.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__slots__" for t in n.targets)),
            None,
        )
        if slots is None or not (isinstance(slots.value, ast.Tuple) and not slots.value.elts):
            out.append(f"{where}: __slots__ must be ()")
        methods = {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if "__init__" in methods:
            out.append(f"{where}: must not define __init__ (a proxy stores nothing)")
        getter = methods.get("__getattr__")
        if getter is None:
            out.append(f"{where}: no __getattr__")
        else:
            stmts = [ast.unparse(n) for n in getter.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
            if stmts != _PROXY_GETATTR:
                out.append(f"{where}: __getattr__ must check NAMES, raise AttributeError, then return getattr(_THIS_MODULE, name)")
        names = next(
            (n.value for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "NAMES"), None
        )
        literal = isinstance(names, ast.Call) and ast.unparse(names.func) == "frozenset" and len(names.args) == 1 and isinstance(names.args[0], ast.Set)
        if not (literal and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in names.args[0].elts)):
            out.append(f"{where}: NAMES must be a frozenset literal of strings")
        this_module = [
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_THIS_MODULE" for t in n.targets)
            and ast.unparse(n.value) == "sys.modules[__name__]"
        ]
        if len(this_module) != 1:
            out.append(f"{endpoint}: _THIS_MODULE = sys.modules[__name__] must sit once at module level")
        instances = [
            n
            for n in tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == cls_name
        ]
        if len(instances) != 1:
            out.append(f"{where}: expected exactly one module-level instance, found {len(instances)}")
    return out


def test_endpoint_deps_read_the_module_at_call_time() -> None:
    assert deps_proxy_violations(APP_ROOT, DEPS_PROXIES) == []
    # not vacuous: every proxy exists (``proxy_names`` raises LookupError for a missing or renamed one)
    for endpoint in DEPS_PROXIES:
        assert proxy_names(APP_ROOT, endpoint, DEPS_PROXIES), endpoint


_GOOD_PROXY = (
    "import sys\n_THIS_MODULE = sys.modules[__name__]\n\n\nclass _ChatCompletionDeps:\n    __slots__ = ()\n"
    "    NAMES: frozenset[str] = frozenset({'a'})\n\n    def __getattr__(self, name):\n"
    "        if name not in self.NAMES:\n            raise AttributeError(name)\n        return getattr(_THIS_MODULE, name)\n\n\n"
    "_CHAT_COMPLETION_DEPS = _ChatCompletionDeps()\n"
)


@pytest.mark.parametrize(
    "mutation",
    [
        ("    __slots__ = ()\n", "    __slots__ = ('v',)\n"),
        ("    NAMES: frozenset[str]", "    def __init__(self):\n        self.v = a\n\n    NAMES: frozenset[str]"),
        ("return getattr(_THIS_MODULE, name)", "return globals()[name]"),
        ("        if name not in self.NAMES:\n            raise AttributeError(name)\n", ""),
        (  # right parts, wrong order: the check never runs
            "        if name not in self.NAMES:\n            raise AttributeError(name)\n        return getattr(_THIS_MODULE, name)\n",
            "        return getattr(_THIS_MODULE, name)\n        if name not in self.NAMES:\n            raise AttributeError(name)\n",
        ),
        ("frozenset({'a'})", "frozenset(dir(sys))"),
        ("_THIS_MODULE = sys.modules[__name__]", "_THIS_MODULE = sys"),
        ("_CHAT_COMPLETION_DEPS = _ChatCompletionDeps()\n", ""),
    ],
)
def test_a_deps_proxy_that_stores_or_misreads_is_reported(tmp_path: Path, mutation: tuple[str, str]) -> None:
    (tmp_path / "api/v1/endpoints").mkdir(parents=True)
    ep = tmp_path / "api/v1/endpoints/chat.py"
    proxies = {"api/v1/endpoints/chat.py": "_ChatCompletionDeps"}
    ep.write_text(_GOOD_PROXY)
    assert deps_proxy_violations(tmp_path, proxies) == []
    ep.write_text(_GOOD_PROXY.replace(*mutation))
    assert len(deps_proxy_violations(tmp_path, proxies)) == 1


# TASK-13950.26 PR K: `create_chat_completion` only delegates. It owns the call state, the ordered use-case calls and the release.
SHELL_MAX_LINES = 300
SHELL_USE_CASES = (
    "validate_chat_completion_request",
    "resolve_chat_completion_target",
    "admit_chat_completion_request",
    "finish_chat_completion_admission",
    "prepare_chat_completion_call",
    "execute_chat_completion",
)
SHELL_ERROR_LADDER = "chat_completion_error_response"
SHELL_SURFACE = "chat.completions"


def _module_attribute_calls(fn: ast.AST, name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == name
        and isinstance(n.func.value, ast.Name)
    ]


def delegating_shell_violations(fn: ast.AST) -> list[str]:
    """What keeps ``fn`` from being a delegating shell: size, nested defs, a missing or misfed use-case call, a stray surface literal, an unguarded release."""
    out: list[str] = []
    lines = fn.end_lineno - fn.lineno + 1  # type: ignore[attr-defined]
    if lines > SHELL_MAX_LINES:
        out.append(f"{lines} lines, over {SHELL_MAX_LINES}")
    body = [n for stmt in fn.body for n in ast.walk(stmt)]  # type: ignore[attr-defined]
    out.extend(
        f"nested def {n.name} (line {n.lineno})"
        for n in body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    for name in (*SHELL_USE_CASES, SHELL_ERROR_LADDER):
        calls = _module_attribute_calls(fn, name)
        if not calls:
            out.append(f"no module-attribute call to {name}")
        elif name in SHELL_USE_CASES:
            for call in calls:
                args = [a.id if isinstance(a, ast.Name) else None for a in call.args[:2]]
                if args != ["state", "_CHAT_COMPLETION_DEPS"]:
                    out.append(f"{name} (line {call.lineno}) is not called with (state, _CHAT_COMPLETION_DEPS, ...)")
    surface_ok = {
        id(kw.value)
        for call in _module_attribute_calls(fn, "execute_chat_completion")
        for kw in call.keywords
        if kw.arg == "llm_surface"
    }
    out.extend(
        f"surface literal outside execute_chat_completion's llm_surface (line {n.lineno})"
        for n in body
        if isinstance(n, ast.Constant) and n.value == SHELL_SURFACE and id(n) not in surface_ok
    )
    if not surface_ok:
        out.append("execute_chat_completion gets no llm_surface argument")
    released = [
        t
        for t in body
        if isinstance(t, ast.Try)
        for stmt in t.finalbody
        for call in _module_attribute_calls(stmt, "release")
        if isinstance(call.func.value, ast.Name) and call.func.value.id == "state"
    ]
    if not released:
        out.append("state.release() is not in a finally")
    guarded = {id(n) for t in released for stmt in t.body for n in ast.walk(stmt)}
    # Validation (first) runs before the credential runtime exists and binds no closure on the state, so it needs no release.
    for name in SHELL_USE_CASES[1:]:
        out.extend(
            f"{name} (line {call.lineno}) is outside the try whose finally releases the state"
            for call in _module_attribute_calls(fn, name)
            if released and id(call) not in guarded
        )
    return out


def test_create_chat_completion_is_a_delegating_shell() -> None:
    fn = _handler(APP_ROOT / "api/v1/endpoints/chat.py", "create_chat_completion")
    assert delegating_shell_violations(fn) == []


_GOOD_SHELL = (
    "async def h(request):\n"
    "    state = C.from_call_locals(locals())\n"
    "    try:\n"
    "        await a.validate_chat_completion_request(state, _CHAT_COMPLETION_DEPS)\n"
    "        await a.resolve_chat_completion_target(state, _CHAT_COMPLETION_DEPS)\n"
    "        await a.admit_chat_completion_request(state, _CHAT_COMPLETION_DEPS)\n"
    "        await a.finish_chat_completion_admission(state, _CHAT_COMPLETION_DEPS)\n"
    "        await a.prepare_chat_completion_call(state, _CHAT_COMPLETION_DEPS)\n"
    "        try:\n"
    "            return await a.execute_chat_completion(state, _CHAT_COMPLETION_DEPS, llm_surface='chat.completions')\n"
    "        except Exception as exc:\n"
    "            return await a.chat_completion_error_response(exc, state)\n"
    "    finally:\n"
    "        state.release()\n"
)


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("    state = C", "    def inner():\n        pass\n    state = C", "nested def inner"),
        ("await a.prepare_chat_completion_call(state, _CHAT_COMPLETION_DEPS)", "pass", "no module-attribute call to prepare_chat_completion_call"),
        ("await a.prepare_chat_completion_call(", "await prepare_chat_completion_call(", "no module-attribute call to prepare_chat_completion_call"),
        ("return await a.chat_completion_error_response(exc, state)", "raise", "no module-attribute call to chat_completion_error_response"),
        ("admit_chat_completion_request(state, _CHAT_COMPLETION_DEPS)", "admit_chat_completion_request(state)", "is not called with (state, _CHAT_COMPLETION_DEPS"),
        ("finish_chat_completion_admission(state, _CHAT_COMPLETION_DEPS)", "finish_chat_completion_admission(state, deps)", "is not called with (state, _CHAT_COMPLETION_DEPS"),
        ("    state = C", "    surface = 'chat.completions'\n    state = C", "surface literal outside"),
        (", llm_surface='chat.completions'", "", "gets no llm_surface"),
        ("    finally:\n        state.release()\n", "    finally:\n        pass\n    state.release()\n", "state.release() is not in a finally"),
        ("    finally:\n        state.release()\n", "    finally:\n        pass\n    try:\n        pass\n    finally:\n        state.release()\n", "execute_chat_completion (line 10) is outside the try"),
        ("    try:\n        await a.validate", "    try:\n" + "        pass\n" * 300 + "        await a.validate", "lines, over 300"),
    ],
)
def test_a_handler_that_stops_delegating_is_reported(old: str, new: str, expected: str) -> None:
    assert delegating_shell_violations(ast.parse(_GOOD_SHELL).body[0]) == []
    src = _GOOD_SHELL.replace(old, new)
    assert src != _GOOD_SHELL
    assert any(expected in v for v in delegating_shell_violations(ast.parse(src).body[0]))


# TASK-13950.26 PR R: `persona_stream` only dispatches. It owns the gate, auth, the socket, the loop prefix, the
# `except` ladder and the shielded teardown; each frame type is one awaited `st._on_*` call inside the one `try`.
PERSONA_LOOP_BRANCHES = (
    "_on_user_message",
    "_on_voice_prepare_or_stop",
    "_on_voice_config",
    "_on_wake_activation",
    "_on_wake_deactivation",
    "_on_voice_commit",
    "_on_audio_chunk",
    "_on_confirm_plan",
    "_on_retry_tool_call",
    "_on_cancel",
    "_on_other_frame",
)
PERSONA_EXCEPT_LADDER = ("WebSocketDisconnect", "Exception")
PERSONA_TEARDOWN_CALLS = (
    "st.persona_scope_db.close_all_connections",
    "st.persona_scope_db.close_connection",
    "st.stream.stop",
    "task.cancel",
    "asyncio.gather",
    "persona_live_stream_registry.mark_disconnected",
    "persona_live_voice_registry.clear",
    "_upsert_persona_live_session_summary_safe",
    "st.auth_watchdog_stop.set",
    "st.auth_watchdog_task.cancel",
    "_cleanup_persona_live_stt_state",
    "st.stream.ws.close",
    "st.persona_live_wake_state_by_session.clear",
)
PERSONA_TEARDOWN_AWAITS = ("st.auth_watchdog_task",)


def _is_shielded_scope(item: ast.withitem) -> bool:
    call = item.context_expr
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "CancelScope"
        and any(kw.arg == "shield" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in call.keywords)
    )


def persona_shell_violations(fn: ast.AST) -> list[str]:
    """What keeps ``fn`` from being the persona dispatch shell: size, nested defs, ``st.deps`` right after the prologue, the
    except ladder, an ``_on_*`` that is not awaited through ``st`` inside the ``try``, a missing limits call, or a teardown
    call that is missing or outside the shielded scope of the ``finally``."""
    out: list[str] = []
    lines = fn.end_lineno - fn.lineno + 1  # type: ignore[attr-defined]
    if lines > SHELL_MAX_LINES:
        out.append(f"{lines} lines, over {SHELL_MAX_LINES}")
    body = [n for stmt in fn.body for n in ast.walk(stmt)]  # type: ignore[attr-defined]
    out.extend(
        f"nested def {n.name} (line {n.lineno})"
        for n in body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    out.extend(f"lambda (line {n.lineno})" for n in body if isinstance(n, ast.Lambda))
    stmts = fn.body  # type: ignore[attr-defined]
    prologue = next(
        (
            i
            for i, s in enumerate(stmts)
            if isinstance(s, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "st" for t in s.targets)
            and isinstance(s.value, ast.Call)
            and isinstance(s.value.func, ast.Attribute)
            and s.value.func.attr == "from_call_locals"
        ),
        None,
    )
    nxt = stmts[prologue + 1] if prologue is not None and prologue + 1 < len(stmts) else None
    deps_ok = (
        isinstance(nxt, ast.Assign)
        and len(nxt.targets) == 1
        and ast.unparse(nxt.targets[0]) == "st.deps"
        and isinstance(nxt.value, ast.Name)
        and nxt.value.id == "_PERSONA_STREAM_DEPS"
    )
    if not deps_ok:
        out.append("st.deps = _PERSONA_STREAM_DEPS is not the statement right after the from_call_locals prologue")
    tries = [s for s in stmts if isinstance(s, ast.Try)]
    if len(tries) != 1:
        out.append(f"{len(tries)} top-level try statements, expected 1")
        return out
    tr = tries[0]
    ladder = tuple(ast.unparse(h.type) if h.type is not None else "" for h in tr.handlers)
    if ladder != PERSONA_EXCEPT_LADDER:
        out.append(f"except ladder is {ladder}, expected {PERSONA_EXCEPT_LADDER}")
    inside = [n for s in tr.body for n in ast.walk(s)]
    awaited = {
        id(n.value.func): n.value.func.attr
        for n in inside
        if isinstance(n, ast.Await)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and isinstance(n.value.func.value, ast.Name)
        and n.value.func.value.id == "st"
        and n.value.func.attr.startswith("_on_")
    }
    for name in PERSONA_LOOP_BRANCHES:
        count = sum(1 for v in awaited.values() if v == name)
        if count != 1:
            out.append(f"{name} is awaited through st {count} times inside the try, expected 1")
    breaking = {
        id(n.test.value.func)
        for n in inside
        if isinstance(n, ast.If)
        and not n.orelse
        and len(n.body) == 1
        and isinstance(n.body[0], ast.Break)
        and isinstance(n.test, ast.Await)
        and isinstance(n.test.value, ast.Call)
    }
    out.extend(
        f"{ast.unparse(n)} (line {n.lineno}) is not the test of an `if` whose body is a single `break` and has no else"
        for n in inside
        if isinstance(n, ast.Attribute) and id(n) in awaited and id(n) not in breaking
    )
    out.extend(
        f"{ast.unparse(n)} (line {n.lineno}) is not an awaited call through st inside the try"
        for n in body
        if isinstance(n, ast.Attribute) and n.attr.startswith("_on_") and id(n) not in awaited
    )
    out.extend(
        f"{n.id} (line {n.lineno}) is read as a bare name"
        for n in body
        if isinstance(n, ast.Name) and n.id.startswith("_on_")
    )
    limits = [
        n
        for n in inside
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "read_persona_stream_limits"
        and [ast.unparse(a) for a in n.args] == ["st"]
    ]
    if len(limits) != 1:
        out.append(f"read_persona_stream_limits(st) is called {len(limits)} times inside the try, expected 1")
    shielded = [
        n
        for s in tr.finalbody
        for w in ast.walk(s)
        if isinstance(w, ast.With) and any(_is_shielded_scope(i) for i in w.items)
        for n in ast.walk(w)
    ]
    teardown = {ast.unparse(n.func) for n in shielded if isinstance(n, ast.Call)}
    out.extend(
        f"teardown call {call} is not inside the finally's shielded CancelScope"
        for call in PERSONA_TEARDOWN_CALLS
        if call not in teardown
    )
    awaited_in_teardown = {ast.unparse(n.value) for n in shielded if isinstance(n, ast.Await)}
    out.extend(
        f"teardown await {name} is not inside the finally's shielded CancelScope"
        for name in PERSONA_TEARDOWN_AWAITS
        if name not in awaited_in_teardown
    )
    out.extend(
        "teardown call _upsert_persona_live_session_summary_safe lacks finalize=True"
        for n in shielded
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "_upsert_persona_live_session_summary_safe"
        and not any(kw.arg == "finalize" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in n.keywords)
    )
    return out


def test_persona_stream_is_a_delegating_shell() -> None:
    fn = _handler(APP_ROOT / "api/v1/endpoints/persona.py", "persona_stream")
    assert persona_shell_violations(fn) == []


_GOOD_PERSONA_SHELL = (
    "async def persona_stream(ws):\n"
    "    st = S.from_call_locals(locals())\n"
    "    st.deps = _PERSONA_STREAM_DEPS\n"
    "    try:\n"
    "        _live_state.read_persona_stream_limits(st)\n"
    "        while True:\n"
    "            if st.mtype == 'a':\n"
    "                if await st._on_user_message():\n"
    "                    break\n"
    "            elif st.mtype == 'b':\n"
    "                if await st._on_voice_prepare_or_stop():\n"
    "                    break\n"
    "            elif st.mtype == 'c':\n"
    "                if await st._on_voice_config():\n"
    "                    break\n"
    "            elif st.mtype == 'd':\n"
    "                if await st._on_wake_activation():\n"
    "                    break\n"
    "            elif st.mtype == 'e':\n"
    "                if await st._on_wake_deactivation():\n"
    "                    break\n"
    "            elif st.mtype == 'f':\n"
    "                if await st._on_voice_commit():\n"
    "                    break\n"
    "            elif st.mtype == 'g':\n"
    "                if await st._on_audio_chunk():\n"
    "                    break\n"
    "            elif st.mtype == 'h':\n"
    "                if await st._on_confirm_plan():\n"
    "                    break\n"
    "            elif st.mtype == 'i':\n"
    "                if await st._on_retry_tool_call():\n"
    "                    break\n"
    "            elif st.mtype == 'j':\n"
    "                if await st._on_cancel():\n"
    "                    break\n"
    "            else:\n"
    "                if await st._on_other_frame():\n"
    "                    break\n"
    "    except WebSocketDisconnect:\n"
    "        pass\n"
    "    except Exception as e:\n"
    "        pass\n"
    "    finally:\n"
    "        with CancelScope(shield=True):\n"
    "            persona_live_voice_registry.clear(user_id=u)\n"
    "            persona_live_stream_registry.mark_disconnected(user_id=u)\n"
    "            for task in tasks:\n"
    "                task.cancel()\n"
    "            await asyncio.gather(*tasks, return_exceptions=True)\n"
    "            await _upsert_persona_live_session_summary_safe(session_id=s, voice_runtime=None, finalize=True)\n"
    "            if st.auth_watchdog_stop is not None:\n"
    "                st.auth_watchdog_stop.set()\n"
    "            if st.auth_watchdog_task is not None:\n"
    "                st.auth_watchdog_task.cancel()\n"
    "                with contextlib.suppress(Exception):\n"
    "                    await st.auth_watchdog_task\n"
    "            _cleanup_persona_live_stt_state(s)\n"
    "            st.persona_live_wake_state_by_session.clear()\n"
    "            with contextlib.suppress(Exception):\n"
    "                await st.stream.stop()\n"
    "            with contextlib.suppress(Exception):\n"
    "                await st.stream.ws.close()\n"
    "            if st.persona_scope_db is not None:\n"
    "                st.persona_scope_db.close_all_connections()\n"
    "                st.persona_scope_db.close_connection()\n"
)


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("    st = S", "    def inner():\n        pass\n    st = S", "nested def inner"),
        ("    st.deps = _PERSONA_STREAM_DEPS\n", "", "st.deps = _PERSONA_STREAM_DEPS is not the statement right after"),
        ("    st.deps = _PERSONA_STREAM_DEPS\n", "    x = 1\n    st.deps = _PERSONA_STREAM_DEPS\n", "st.deps = _PERSONA_STREAM_DEPS is not the statement right after"),
        ("st.deps = _PERSONA_STREAM_DEPS", "st.deps = deps", "st.deps = _PERSONA_STREAM_DEPS is not the statement right after"),
        ("    except WebSocketDisconnect:\n        pass\n", "", "except ladder is"),
        ("    except Exception as e:\n        pass\n", "", "except ladder is"),
        ("if await st._on_cancel():", "if st._on_cancel():", "_on_cancel is awaited through st 0 times"),
        ("if await st._on_cancel():", "if await _on_cancel():", "_on_cancel is awaited through st 0 times"),
        ("if await st._on_cancel():", "if await other._on_cancel():", "_on_cancel is awaited through st 0 times"),
        ("                if await st._on_other_frame():\n                    break\n", "                pass\n", "_on_other_frame is awaited through st 0 times"),
        ("if await st._on_cancel():", "if await st._on_cancel() or await st._on_cancel():", "_on_cancel is awaited through st 2 times"),
        ("        _live_state.read_persona_stream_limits(st)\n", "", "read_persona_stream_limits(st) is called 0 times"),
        ("read_persona_stream_limits(st)", "read_persona_stream_limits(other)", "read_persona_stream_limits(st) is called 0 times"),
        (
            "    finally:\n",
            "        x = await st._on_cancel()\n    finally:\n",
            "is not an awaited call through st inside the try",
        ),
        (
            "    finally:\n        with CancelScope(shield=True):\n",
            "    finally:\n        with CancelScope():\n",
            "teardown call asyncio.gather is not inside the finally's shielded CancelScope",
        ),
        (
            "    finally:\n",
            "    finally:\n        pass\n    try:\n        pass\n    finally:\n",
            "2 top-level try statements",
        ),
        ("            persona_live_voice_registry.clear(user_id=u)\n", "", "teardown call persona_live_voice_registry.clear"),
        ("            await _upsert_persona_live_session_summary_safe(session_id=s, voice_runtime=None, finalize=True)\n", "", "teardown call _upsert_persona_live_session_summary_safe is not"),
        ("voice_runtime=None, finalize=True)", "voice_runtime=None)", "lacks finalize=True"),
        ("                st.auth_watchdog_stop.set()\n", "                pass\n", "teardown call st.auth_watchdog_stop.set"),
        ("                st.auth_watchdog_task.cancel()\n", "                pass\n", "teardown call st.auth_watchdog_task.cancel"),
        ("                    await st.auth_watchdog_task\n", "                    pass\n", "teardown await st.auth_watchdog_task"),
        ("            _cleanup_persona_live_stt_state(s)\n", "", "teardown call _cleanup_persona_live_stt_state"),
        ("                await st.stream.ws.close()\n", "                pass\n", "teardown call st.stream.ws.close"),
        ("            st.persona_live_wake_state_by_session.clear()\n", "", "teardown call st.persona_live_wake_state_by_session.clear"),
        ("    st = S", "    f = lambda: 1\n    st = S", "lambda (line"),
        (
            "                if await st._on_confirm_plan():\n                    break\n",
            "                await st._on_confirm_plan()\n",
            "is not the test of an `if` whose body is a single `break`",
        ),
        (
            "                if await st._on_confirm_plan():\n                    break\n",
            "                if await st._on_confirm_plan():\n                    continue\n",
            "is not the test of an `if` whose body is a single `break`",
        ),
        (
            "                if await st._on_confirm_plan():\n                    break\n",
            "                if await st._on_confirm_plan():\n                    pass\n",
            "is not the test of an `if` whose body is a single `break`",
        ),
        (
            "                if await st._on_confirm_plan():\n                    break\n",
            "                if await st._on_confirm_plan():\n                    x = 1\n                    break\n",
            "is not the test of an `if` whose body is a single `break`",
        ),
        (
            "                if await st._on_confirm_plan():\n                    break\n",
            "                if await st._on_confirm_plan():\n                    break\n                else:\n                    pass\n",
            "is not the test of an `if` whose body is a single `break`",
        ),
        ("                st.persona_scope_db.close_all_connections()\n", "", "teardown call st.persona_scope_db.close_all_connections"),
        ("                st.persona_scope_db.close_connection()\n", "", "teardown call st.persona_scope_db.close_connection"),
        ("                await st.stream.stop()\n", "                pass\n", "teardown call st.stream.stop"),
        ("                task.cancel()\n", "                pass\n", "teardown call task.cancel"),
        ("            await asyncio.gather(*tasks, return_exceptions=True)\n", "", "teardown call asyncio.gather"),
        ("            persona_live_stream_registry.mark_disconnected(user_id=u)\n", "", "teardown call persona_live_stream_registry.mark_disconnected"),
        ("    try:\n        _live_state", "    try:\n" + "        pass\n" * 300 + "        _live_state", "lines, over 300"),
    ],
)
def test_a_persona_handler_that_stops_dispatching_is_reported(old: str, new: str, expected: str) -> None:
    assert persona_shell_violations(ast.parse(_GOOD_PERSONA_SHELL).body[0]) == []
    src = _GOOD_PERSONA_SHELL.replace(old, new)
    assert src != _GOOD_PERSONA_SHELL
    assert any(expected in v for v in persona_shell_violations(ast.parse(src).body[0]))


def test_a_persona_branch_called_outside_the_try_is_reported() -> None:
    src = _GOOD_PERSONA_SHELL.replace("    st.deps = _PERSONA_STREAM_DEPS\n", "    st.deps = _PERSONA_STREAM_DEPS\n    await st._on_cancel()\n")
    assert any("is not an awaited call through st inside the try" in v for v in persona_shell_violations(ast.parse(src).body[0]))


def test_a_teardown_call_outside_the_finally_is_reported() -> None:
    src = _GOOD_PERSONA_SHELL.replace(
        "    finally:\n        with CancelScope(shield=True):\n",
        "    finally:\n        await st.stream.stop()\n        with CancelScope(shield=True):\n",
    ).replace("                await st.stream.stop()\n", "                pass\n")
    assert any("teardown call st.stream.stop" in v for v in persona_shell_violations(ast.parse(src).body[0]))


def unbound_proxy_names(app_root: Path, proxies: Mapping[str, str]) -> list[str]:
    """``endpoint: name`` for each ``NAMES`` entry of a deps proxy that its endpoint module does not bind at top level."""
    out: list[str] = []
    for endpoint in proxies:
        names = proxy_names(app_root, endpoint, proxies)
        bound = _top_level_names(ast.parse((app_root / endpoint).read_text(encoding="utf-8")))
        out.extend(f"{endpoint}: {name}" for name in sorted((names or set()) - bound))
    return out


def test_every_deps_proxy_name_is_bound_on_its_endpoint() -> None:
    assert all(proxy_names(APP_ROOT, e, DEPS_PROXIES) for e in DEPS_PROXIES)
    assert unbound_proxy_names(APP_ROOT, DEPS_PROXIES) == []


def test_a_dropped_import_behind_a_deps_name_is_reported_by_name(tmp_path: Path) -> None:
    (tmp_path / "api/v1/endpoints").mkdir(parents=True)
    ep = tmp_path / "api/v1/endpoints/persona.py"
    good = (
        "from x import helper_a, helper_b\n"
        "def _local(): ...\n"
        "class _P:\n"
        "    NAMES = frozenset({'helper_a', 'helper_b', '_local'})\n"
    )
    proxies = {"api/v1/endpoints/persona.py": "_P"}
    ep.write_text(good)
    assert unbound_proxy_names(tmp_path, proxies) == []
    ep.write_text(good.replace("helper_a, helper_b", "helper_a"))
    assert unbound_proxy_names(tmp_path, proxies) == ["api/v1/endpoints/persona.py: helper_b"]
    ep.write_text(good.replace("def _local(): ...\n", ""))
    assert unbound_proxy_names(tmp_path, proxies) == ["api/v1/endpoints/persona.py: _local"]


# ---- TASK-13950.26 close-out: the persona per-call-operation source guards (moved from tests/Persona, which no gate runs) --
# They read source text only: no fixture, no database. The PostgreSQL tests stay in
# tests/Persona/test_persona_postgres_per_call_operations.py.

_ENDPOINT = "api/v1/endpoints/persona.py"
_STATE_PREFIX = re.compile(r"\bst\.(?:deps\.)?")


def _bare(text: str) -> str:
    """The name without the per-call state's ``st.`` / ``st.deps.`` prefix (the rewrite put the handle there)."""
    return _STATE_PREFIX.sub("", text)


def _persona_sources() -> dict[str, str]:
    """The endpoint and every ``core/Persona/live_stream_*.py``: the code that holds the session's handle."""
    paths = [APP_ROOT / _ENDPOINT, *sorted((APP_ROOT / "core/Persona").glob("live_stream_*.py"))]
    return {p.relative_to(APP_ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}


# Off-loop uses of a persona session's handle, and the wrapper each must use: the WebSocket owns
# every call, and the two helpers its turns call join an HTTP request's operation when there is one.
_OWNED = ("persona_scope_db", "chacha_operation(independent=True)(")
_HANDLE_SITES = {
    "core/Persona/live_conversation.py": ("profile_store", "chacha_operation()("),
    "core/Persona/exemplar_runtime.py": ("persona_scope_db", "chacha_operation()("),
}


def wrapper_violations(sources: dict[str, str]) -> tuple[list[str], int]:
    """``(unwrapped to_thread calls on the handle, wrapped count)``; a file not in ``_HANDLE_SITES`` uses ``_OWNED``."""
    unwrapped, wrapped = [], 0
    for rel, text in sources.items():
        handle, wrapper = _HANDLE_SITES.get(rel, _OWNED)
        for node in ast.walk(ast.parse(text)):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "asyncio.to_thread" and node.args):
                continue
            if handle not in _bare(ast.unparse(node)):
                continue
            callable_text = _bare(ast.unparse(node.args[0]))
            if callable_text.startswith(wrapper):
                wrapped += 1
            else:
                unwrapped.append(f"{rel}:{node.lineno} {callable_text}")
    return unwrapped, wrapped


def test_every_off_loop_persona_handle_call_runs_in_its_own_operation():
    sources = {rel: (APP_ROOT / rel).read_text(encoding="utf-8") for rel in _HANDLE_SITES} | _persona_sources()
    unwrapped, wrapped = wrapper_violations(sources)
    assert unwrapped == [], f"wrap these in the file's chacha_operation(...)(callable): {unwrapped}"
    assert wrapped == 24  # persona.py's 19 original calls + 3 admission/transcript calls, and the helpers' 2


# Calls that receive the session's handle but own their ChaCha work themselves, or end the session.
_SELF_OWNING = {
    "asyncio.to_thread",
    "resolve_persona_exemplar_runtime_context",
    "live_conversation.complete_persona_turn",
    "handle_skill_tool_call",
    "persona_scope_db.close_all_connections",
    "persona_scope_db.close_connection",
}
# The session's analytics helpers close over the handle; they are async, so every call is awaited.
_HANDLE_HELPERS = {
    "_resolve_persona_live_event_persona_id",
    "_upsert_persona_live_session_summary_safe",
    "_record_persona_live_voice_event_safe",
}


def event_loop_violations(sources: dict[str, str]) -> tuple[list[str], list[str], int]:
    """``(handle calls on the loop, unawaited helper calls, handle calls examined)``."""
    on_loop, unawaited, examined = [], [], 0
    for rel, text in sources.items():
        tree = ast.parse(text)
        awaited = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Await)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if _bare(ast.unparse(target)) in _HANDLE_HELPERS and id(node) not in awaited:
                unawaited.append(f"{rel}:{node.lineno} {ast.unparse(target)}")
            per_call = isinstance(target, ast.Call) and ast.unparse(target.func).startswith("chacha_operation(")
            callee = target.args[0] if per_call else target
            passes_handle = "persona_scope_db" in {
                _bare(ast.unparse(v)) for v in [*node.args, *(k.value for k in node.keywords)]
            }
            calls_handle = isinstance(callee, ast.Attribute) and _bare(ast.unparse(callee.value)) == "persona_scope_db"
            if passes_handle or calls_handle:
                examined += 1
                if _bare(ast.unparse(callee)) not in _SELF_OWNING:
                    on_loop.append(f"{rel}:{node.lineno} {ast.unparse(target)}")
    return on_loop, unawaited, examined


def test_no_persona_handle_call_runs_on_the_event_loop():
    """On the loop, a call's checkout would stall the whole server for pool_timeout when the pool is full."""
    on_loop, unawaited, examined = event_loop_violations(_persona_sources())
    assert (
        on_loop == []
    ), f"run these as await asyncio.to_thread(chacha_operation(independent=True)(fn), ...): {on_loop}"
    assert unawaited == [], f"await these: {unawaited}"
    # Counted at 0ea4687079 with this logic on the base source: every call that passes or calls the handle.
    assert examined == 23, "the guard no longer sees the handle calls it was written for"


# The session's writes. Each must finish once queued, even if the session's task is cancelled meanwhile.
_WRITES = {
    "persona_scope_db.upsert_persona_live_voice_session_summary",
    "record_persona_live_voice_event",
    "_persist_persona_session_preferences",
}


def shield_violations(sources: dict[str, str]) -> tuple[list[str], int]:
    """``(queued writes not under run_quiescent_operation, shielded count)``."""
    unshielded, shielded = [], 0
    for rel, text in sources.items():
        tree = ast.parse(text)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "asyncio.to_thread" and node.args):
                continue
            wrapped = node.args[0]
            inner = _bare(ast.unparse(wrapped.args[0])) if isinstance(wrapped, ast.Call) and wrapped.args else ""
            if inner not in _WRITES:
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and ast.unparse(parent.func) == "run_quiescent_operation":
                shielded += 1
            else:
                unshielded.append(f"{rel}:{node.lineno} {inner}")
    return unshielded, shielded


def test_every_persona_write_is_shielded_once_queued():
    """A cancel that lands while a write's executor job is still queued would drop the write."""
    assert shield_violations(_persona_sources()) == ([], 4), "wrap these as run_quiescent_operation(asyncio.to_thread(...))"


_PERSONA_GOOD = """
async def f(st, x):
    await asyncio.to_thread(chacha_operation(independent=True)(get_persona_profile), st.persona_scope_db, x)
    await st._record_persona_live_voice_event_safe(x)
    await run_quiescent_operation(asyncio.to_thread(chacha_operation(independent=True)(
        st.persona_scope_db.upsert_persona_live_voice_session_summary), x))
    st._emit = st._emit
    _emit = st._emit
"""
# name -> (source, expected (on-loop, unwrapped, unshielded, unawaited) counts)
_PERSONA_MUTATIONS = {
    "handle-called-on-the-loop": ("async def g(st, x):\n    st.persona_scope_db.get_persona_profile(x)\n", (1, 0, 0, 0)),
    "unwrapped-to-thread": (
        "async def g(st, x):\n    await asyncio.to_thread(st.persona_scope_db.get_persona_profile, x)\n",
        (0, 1, 0, 0),
    ),
    "unshielded-write": (
        "async def g(st, x):\n    await asyncio.to_thread(chacha_operation(independent=True)("
        "st.persona_scope_db.upsert_persona_live_voice_session_summary), x)\n",
        (0, 0, 1, 0),
    ),
    "unawaited-helper": ("async def g(st, x):\n    st._record_persona_live_voice_event_safe(x)\n", (0, 0, 0, 1)),
}


def test_the_source_guards_accept_the_state_prefixed_form():
    sources = {_ENDPOINT: _PERSONA_GOOD}
    assert wrapper_violations(sources) == ([], 2)
    assert event_loop_violations(sources) == ([], [], 1)
    assert shield_violations(sources) == ([], 1)


@pytest.mark.parametrize("filename", [_ENDPOINT, "core/Persona/live_stream_events.py"])
@pytest.mark.parametrize("name", sorted(_PERSONA_MUTATIONS))
def test_the_source_guards_report_each_seeded_mutation(name, filename):
    text, expected = _PERSONA_MUTATIONS[name]
    sources = {filename: _PERSONA_GOOD + "\n" + text}
    on_loop, unawaited, _ = event_loop_violations(sources)
    unwrapped, _ = wrapper_violations(sources)
    unshielded, _ = shield_violations(sources)
    assert (len(on_loop), len(unwrapped), len(unshielded), len(unawaited)) == expected
    assert all(filename in v for v in [*on_loop, *unwrapped, *unshielded, *unawaited])


# ---- TASK-13950.26 close-out: the error ladder catches only Exception subclasses (moved from tests/Chat/integration) ----
LADDER = "chat_completion_error_response"


def ladder_clause_types(source: str, namespace: Mapping[str, object]) -> tuple[int, list[object]]:
    """``(handler clauses of the ladder, every caught type that is not an Exception subclass)``."""
    tree = ast.parse(source)
    ladder = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == LADDER)
    clauses = [h for t in ast.walk(ladder) if isinstance(t, ast.Try) for h in t.handlers]
    caught: list[object] = []
    for h in clauses:
        found = eval(compile(ast.Expression(h.type), "<clause>", "eval"), dict(namespace))  # noqa: S307  # nosec B307  # a type name from our own source
        caught += found if isinstance(found, tuple) else [found]
    return len(clauses), [t for t in caught if not (isinstance(t, type) and issubclass(t, Exception))]


def test_every_ladder_clause_catches_only_exception_subclasses() -> None:
    import inspect

    from tldw_Server_API.app.api.v1.utils import chat_http_errors

    count, bad = ladder_clause_types(inspect.getsource(chat_http_errors), vars(chat_http_errors))
    assert count == 8
    assert bad == []


def test_a_ladder_clause_catching_a_base_exception_is_reported() -> None:
    src = f"async def {LADDER}(e):\n    try:\n        pass\n    except KeyboardInterrupt:\n        pass\n    except (ValueError, OSError):\n        pass\n"
    count, bad = ladder_clause_types(src, {"KeyboardInterrupt": KeyboardInterrupt, "ValueError": ValueError, "OSError": OSError})
    assert (count, bad) == (2, [KeyboardInterrupt])
