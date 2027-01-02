"""Ratchet: test suites must not swallow AssertionError in try/except blocks (TASK-18268).

A test structured as::

    try:
        ...
        assert something
    except Exception:
        _ = None  # or pass / assert True

or::

    try:
        ...
        assert something
    except AssertionError:
        pass

is unfailable: any failing ``assert`` raises ``AssertionError``, which is immediately caught and
discarded.

This AST ratchet scans ``tldw_Server_API/tests/`` for any ``try:`` block whose body contains an
``assert`` statement and whose first handler catching ``AssertionError`` (broad ``except:``,
``except Exception:``, ``except BaseException:``, or explicit ``except AssertionError:`` /
``except (AssertionError, ...):``) does NOT:
  1. Unconditionally ``raise`` or call ``pytest.fail(...)`` in the handler body, OR
  2. Explicitly catch ``AssertionError`` and genuinely collect/store the bound exception for later
     failure (e.g. ``errors.append(exc)``), rather than discarding or merely logging it.

Remaining legacy files are frozen in ``no_swallowed_assertions_baseline.json`` following the
shared ``_ceilings.py`` convention. Lock gains in with::

    python -m tldw_Server_API.tests.lint.test_no_swallowed_assertions_ratchet --tighten
"""

from __future__ import annotations

import ast
import warnings
from functools import cache
from pathlib import Path

import pytest

from tldw_Server_API.tests.lint import _ceilings

pytestmark = pytest.mark.unit

TESTS_ROOT = Path(__file__).resolve().parents[1]

RATCHET = _ceilings.Ratchet(
    baseline=Path(__file__).resolve().with_name("no_swallowed_assertions_baseline.json"),
    command="python -m tldw_Server_API.tests.lint.test_no_swallowed_assertions_ratchet",
    fix=(
        "Move assertions outside try/except blocks, re-raise AssertionError, call pytest.fail(), "
        "or collect the bound AssertionError explicitly for a later assertion (TASK-18268)."
    ),
    stale="The test file no longer has swallowed-assertion try/except blocks.",
)

_LOG_OR_PRINT_NAMES = frozenset(
    {"print", "debug", "info", "warning", "warn", "error", "exception", "critical", "log"}
)


def _catches_assertion_error_broadly(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True

    def _is_broad(node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id in {"Exception", "BaseException"}:
            return True
        if isinstance(node, ast.Tuple):
            return any(_is_broad(elt) for elt in node.elts)
        return False

    return _is_broad(handler.type)


def _catches_assertion_error_explicitly(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return False
    if isinstance(handler.type, ast.Name):
        return handler.type.id == "AssertionError"
    if isinstance(handler.type, ast.Tuple):
        return any(isinstance(elt, ast.Name) and elt.id == "AssertionError" for elt in handler.type.elts)
    return False


def _handler_always_propagates_or_fails(handler: ast.ExceptHandler) -> bool:
    """Return True if the handler body unconditionally raises or calls pytest.fail()."""
    for stmt in handler.body:
        if isinstance(stmt, ast.Raise):
            return True
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "fail"
        ):
            return True
    return False


def _is_log_or_print_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in _LOG_OR_PRINT_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in _LOG_OR_PRINT_NAMES
    return False


def _references_name(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


def _handler_collects_bound_exception(handler: ast.ExceptHandler) -> bool:
    """Return True if an explicit AssertionError handler genuinely stores/collects its bound exception."""
    exc_name = handler.name
    if not exc_name:
        return False
    for stmt in handler.body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr):
            if (
                isinstance(stmt.value, ast.Call)
                and not _is_log_or_print_call(stmt.value)
                and _references_name(stmt.value, exc_name)
            ):
                return True
            continue
        if isinstance(stmt, ast.Assign):
            non_discard_targets = [
                target
                for target in stmt.targets
                if not (isinstance(target, ast.Name) and target.id == "_")
            ]
            if non_discard_targets and _references_name(stmt.value, exc_name):
                return True
        elif isinstance(stmt, ast.AugAssign) or (isinstance(stmt, ast.AnnAssign) and stmt.value is not None):
            if not (isinstance(stmt.target, ast.Name) and stmt.target.id == "_") and _references_name(
                stmt.value, exc_name
            ):
                return True
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            if _references_name(stmt.value, exc_name):
                return True
    return False


def _body_contains_assert(stmts: list[ast.stmt]) -> bool:
    """Walk statements in a try body without descending into nested defs/classes."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def find_swallowed_assertion_lines(tree: ast.AST) -> list[int]:
    """Return sorted line numbers of try blocks in ``tree`` that can swallow an ``assert``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        if not _body_contains_assert(node.body):
            continue
        for handler in node.handlers:
            explicit = _catches_assertion_error_explicitly(handler)
            broad = _catches_assertion_error_broadly(handler)
            if not explicit and not broad:
                continue
            if _handler_always_propagates_or_fails(handler):
                # First handler catching AssertionError unconditionally raises or calls pytest.fail().
                break
            if explicit and _handler_collects_bound_exception(handler):
                # Explicit AssertionError handler collects/stores the bound exception for later failure.
                break
            lines.append(node.lineno)
            break
    return sorted(lines)


def scan_swallowed_assertions(root: Path) -> dict[str, list[int]]:
    """Scan all Python files under ``root`` and return ``{rel_posix: [line_numbers]}``."""
    found: dict[str, list[int]] = {}
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        lines = find_swallowed_assertion_lines(tree)
        if lines:
            found[path.relative_to(root).as_posix()] = lines
    return found


def measure(root: Path = TESTS_ROOT) -> dict[str, dict[str, int]]:
    """``{tests-relative module: {"blocks": n}}`` for every file with swallowed-assertion blocks."""
    return {rel: {"blocks": len(lines)} for rel, lines in scan_swallowed_assertions(root).items()}


@cache
def _tests_measurement() -> dict[str, dict[str, int]]:
    """Scan the real test tree once per session."""
    return measure()


def test_no_new_swallowed_assertions_in_tests() -> None:
    """No test file may add or grow swallowed-assertion try/except blocks."""
    measured, baseline = _tests_measurement(), _ceilings.load(RATCHET.baseline)
    problems = _ceilings.violations(RATCHET, measured, baseline)
    assert problems == [], "\n".join(problems)  # nosec B101
    _ceilings.warn_if_tightenable(RATCHET, measured, baseline)


def test_raised_swallowed_assertion_ceilings_carry_a_new_reason() -> None:
    """Any raised ceiling or new baseline entry must carry a reviewed reason."""
    problems = _ceilings.reasonless_bumps(RATCHET, _tests_measurement())
    assert problems == [], "\n".join(problems)  # nosec B101


@pytest.mark.parametrize(
    "source",
    [
        "def test_bad():\n    try:\n        assert 1 == 2\n    except Exception:\n        pass\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except:\n        _ = None\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except BaseException:\n        assert True\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except Exception as e:\n        if 'x' in str(e):\n            raise\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except AssertionError:\n        pass\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except (AssertionError, ValueError):\n        pass\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except AssertionError:\n        ...\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except AssertionError as e:\n        _ = e\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except AssertionError as e:\n        print(e)\n",
    ],
    ids=[
        "except-Exception-pass",
        "bare-except",
        "except-BaseException",
        "conditional-reraise",
        "except-AssertionError-pass",
        "except-AssertionError-ValueError-pass",
        "except-AssertionError-ellipsis",
        "except-AssertionError-discard",
        "except-AssertionError-print-only",
    ],
)
def test_ratchet_flags_swallowed_assertions(tmp_path: Path, source: str) -> None:
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")
    problems = _ceilings.violations(RATCHET, measure(tmp_path), {})
    assert len(problems) == 1
    assert problems[0].startswith("test_sample.py: blocks 1, and no ceiling")


@pytest.mark.parametrize(
    "source",
    [
        "def test_ok():\n    try:\n        val = 1\n    except Exception:\n        val = 0\n    assert val == 1\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except AssertionError:\n        raise\n    except Exception:\n        pass\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except Exception:\n        raise\n",
        "import pytest\ndef test_ok():\n    try:\n        assert 1 == 1\n    except Exception as e:\n        pytest.fail(str(e))\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except ValueError:\n        pass\n",
        "def test_ok():\n    errors = []\n    try:\n        assert 1 == 1\n    except (AssertionError, RuntimeError) as exc:\n        errors.append(exc)\n    assert errors == []\n",
        "def test_ok():\n    failed = []\n    try:\n        assert 1 == 1\n    except AssertionError as exc:\n        failed.append(str(exc))\n        print(exc)\n    assert failed == []\n",
    ],
    ids=[
        "assert-outside-try",
        "explicit-assertion-error-reraise",
        "unconditional-reraise",
        "pytest-fail",
        "narrow-exception",
        "explicit-assertion-error-collected",
        "explicit-assertion-error-collected-and-printed",
    ],
)
def test_ratchet_allows_safe_patterns(tmp_path: Path, source: str) -> None:
    (tmp_path / "test_ok.py").write_text(source, encoding="utf-8")
    assert _ceilings.violations(RATCHET, measure(tmp_path), {}) == []


def test_ratchet_flags_stale_baseline_and_warns_on_tightenable(tmp_path: Path) -> None:
    (tmp_path / "test_clean.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "test_shrunk.py").write_text(
        "def test_bad():\n    try:\n        assert 1 == 2\n    except Exception:\n        pass\n",
        encoding="utf-8",
    )
    measured = measure(tmp_path)
    stale_problems = _ceilings.violations(
        RATCHET,
        measured,
        {
            "test_clean.py": {"blocks": 1, "reason": None},
            "test_shrunk.py": {"blocks": 2, "reason": None},
        },
    )
    assert len(stale_problems) == 1
    assert stale_problems[0].startswith("test_clean.py: stale entry")

    baseline_with_slack = {"test_shrunk.py": {"blocks": 2, "reason": None}}
    assert _ceilings.violations(RATCHET, measured, baseline_with_slack) == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ceilings.warn_if_tightenable(RATCHET, measured, baseline_with_slack)
    assert len(caught) == 1
    assert "--tighten" in str(caught[0].message)


if __name__ == "__main__":
    raise SystemExit(_ceilings.main(RATCHET, measure))
