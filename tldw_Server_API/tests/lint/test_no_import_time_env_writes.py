"""TASK-13950.229: no test module writes TESTING or an ``*_API_KEY`` while it is imported or collected.

The root autouse fixture restores those keys after each test, but it cannot undo a write made at
import, in a class body or in ``pytest_configure``/``pytest_sessionstart``: it lands before any
test's baseline is taken and leaks into every later test. Move such a write into a fixture that
uses ``monkeypatch``. The allowlist is keyed by (file, key), never by line.

Scope: writes through ``os.environ`` with a constant key (assignment, ``+=``, ``del``, ``pop``,
``setdefault``, ``update({...})``). It does not see ``update(KEY=...)`` keyword arguments,
``from os import environ``, ``os.putenv`` or computed keys.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).resolve().parents[1]
_HOOKS = {"pytest_configure", "pytest_sessionstart"}

ALLOWED: dict[tuple[str, str], str] = {
    ("conftest.py", "SINGLE_USER_TEST_API_KEY"): "the suite's deterministic key, set once for the whole session",
    ("conftest.py", "SINGLE_USER_API_KEY"): "the suite's deterministic key, set once for the whole session",
    ("Embeddings/test_embeddings_v5_unit.py", "TESTING"): "restored within the import",
    ("_plugins/chat_fixtures.py", "OPENAI_API_KEY"): "blanked before the app imports on purpose, restored at session end",
}


def _is_key(name: object) -> bool:
    return isinstance(name, str) and (name == "TESTING" or name.endswith("_API_KEY"))


def _is_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _written_keys(node: ast.AST) -> list[str]:
    """Constant TESTING / *_API_KEY keys this single node writes to os.environ."""
    keys: list[str] = []
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.Delete)):
        targets = node.targets if hasattr(node, "targets") else [node.target]
        for t in targets:
            if isinstance(t, ast.Subscript) and _is_environ(t.value) and isinstance(t.slice, ast.Constant):
                keys.append(t.slice.value)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _is_environ(node.func.value):
        method, args = node.func.attr, node.args
        if method in {"pop", "setdefault"} and args and isinstance(args[0], ast.Constant):
            keys.append(args[0].value)
        elif method == "update" and args and isinstance(args[0], ast.Dict):
            keys += [k.value for k in args[0].keys if isinstance(k, ast.Constant)]
    return [k for k in keys if _is_key(k)]


def _import_time_nodes(tree: ast.Module):
    """Every node that runs at import: skip function bodies, except the two collection hooks."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name not in _HOOKS:
                continue
            if isinstance(child, ast.Lambda):
                continue
            yield child
            stack.append(child)


def scan(root: Path) -> tuple[set[tuple[str, str]], list[str]]:
    """Return the (relative file, key) pairs written at import under ``root``, and where."""
    found: set[tuple[str, str]] = set()
    where: list[str] = []
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        rel = path.relative_to(root).as_posix()
        for node in _import_time_nodes(tree):
            for key in _written_keys(node):
                found.add((rel, key))
                where.append(f"{rel}:{node.lineno} {key}")
    return found, where


def violations(root: Path, allowed=ALLOWED) -> list[str]:
    found, where = scan(root)
    problems = [w for w in where if (w.split(":")[0], w.rsplit(" ", 1)[1]) not in allowed]
    problems += [f"stale allowlist entry: {k}" for k in sorted(allowed) if k not in found]
    return problems


@pytest.mark.unit
def test_no_test_module_writes_testing_or_api_keys_at_import():
    assert violations(TESTS_ROOT) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        'import os\nos.environ["GROQ_API_KEY"] = "x"\n',
        'import os\nclass C:\n    os.environ.setdefault("TESTING", "1")\n',
        'import os\ndef pytest_configure(config):\n    os.environ.update({"X_API_KEY": "1"})\n',
        'import os\ndef pytest_sessionstart(session):\n    os.environ["X_API_KEY"] = "1"\n',
        'import os\ndel os.environ["TESTING"]\n',
        'import os\nos.environ.pop("OPENAI_API_KEY", None)\n',
        'import os\nos.environ["TESTING"] += "1"\n',
    ],
    ids=["module", "class_body", "pytest_configure", "pytest_sessionstart", "del", "pop", "augassign"],
)
def test_lint_flags_a_seeded_module(tmp_path, source):
    (tmp_path / "test_seed.py").write_text(source, encoding="utf-8")
    assert len(violations(tmp_path, allowed={})) == 1


@pytest.mark.unit
def test_lint_ignores_writes_inside_ordinary_functions(tmp_path):
    (tmp_path / "test_ok.py").write_text('import os\ndef helper():\n    os.environ["A_API_KEY"] = "x"\n', encoding="utf-8")
    assert violations(tmp_path, allowed={}) == []


@pytest.mark.unit
def test_lint_flags_a_stale_allowlist_entry(tmp_path):
    (tmp_path / "test_clean.py").write_text("x = 1\n", encoding="utf-8")
    assert violations(tmp_path, allowed={("test_clean.py", "TESTING"): "gone"}) == [
        "stale allowlist entry: ('test_clean.py', 'TESTING')"
    ]
