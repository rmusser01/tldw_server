"""Ratchet: test suites must not swallow AssertionError in broad try/except blocks (TASK-18268).

A test structured as::

    try:
        ...
        assert something
    except Exception:
        _ = None  # or pass / assert True

is unfailable: any failing ``assert`` raises ``AssertionError`` (a subclass of ``Exception``),
which is immediately caught and discarded.

This AST ratchet scans ``tldw_Server_API/tests/`` for any ``try:`` block whose body contains an
``assert`` statement and has a broad ``except Exception:`` / ``except BaseException:`` / bare
``except:`` handler that does not:
  1. Have an earlier ``except AssertionError:`` handler in the same ``try`` statement, OR
  2. Unconditionally ``raise`` or call ``pytest.fail(...)`` in the handler body.

All suites remediated in TASK-18268 have ceiling 0 (absent from ``SWALLOWED_ASSERTIONS_BASELINE``).
Remaining legacy files are frozen at their current count so counts can only go down. When a file
reaches zero, delete its entry from ``SWALLOWED_ASSERTIONS_BASELINE``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).resolve().parents[1]

# Frozen legacy baseline (TASK-18268). Entries may shrink or be removed, never grow.
# All remediated suites (AuthNZ_SQLite, Jobs TTL counters, TTS_NEW, Resource_Governance,
# Character_Chat_NEW property, integration/test_chatbook_integration) have ceiling 0.
SWALLOWED_ASSERTIONS_BASELINE: dict[str, int] = {
    "AuthNZ/unit/test_singleton_edge_cases.py": 1,
    "ChaChaNotesDB/test_workspace_source_saved_views_db.py": 3,
    "ChaChaNotesDB/test_workspace_source_saved_views_postgres.py": 2,
    "DB_Management/test_chacha_operation_scope.py": 1,
    "DB_Management/test_chacha_semantic_migration_postgres.py": 1,
    "Evaluations/unit/test_connection_pool.py": 1,
    "Notes_Graph/integration/test_semantic_publication.py": 4,
    "Sync/test_sync_v2_personal_context_relay_recovery.py": 1,
    "TTS/adapters/test_elevenlabs_adapter_integration.py": 2,
    "TTS/test_tts_integration.py": 1,
    "e2e/fixtures.py": 1,
    "e2e/test_audio_ws_smoke.py": 1,
    "e2e/test_custom_benchmark.py": 1,
    "e2e/test_custom_benchmark_real.py": 3,
    "e2e/test_full_user_workflow.py": 26,
    "e2e/test_media_processing.py": 1,
    "e2e/test_search_features.py": 1,
    "helpers/moderation_supervisor_probe.py": 2,
    "sandbox/test_session_upload.py": 2,
}


def _catches_assertion_error(handler: ast.ExceptHandler) -> bool:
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
            if _catches_assertion_error_explicitly(handler):
                # An explicit AssertionError handler earlier in the try statement protects asserts
                break
            if _catches_assertion_error(handler) and not _handler_always_propagates_or_fails(handler):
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


def check_ratchet(
    root: Path,
    baseline: dict[str, int] = SWALLOWED_ASSERTIONS_BASELINE,
) -> list[str]:
    """Return human-readable ratchet violations for ``root`` against ``baseline``."""
    found = scan_swallowed_assertions(root)
    problems: list[str] = []

    for rel, lines in sorted(found.items()):
        allowed = baseline.get(rel, 0)
        if len(lines) > allowed:
            problems.append(
                f"{rel}: found {len(lines)} swallowed-assertion try/except block(s) at lines {lines} "
                f"(ceiling={allowed})"
            )

    for rel, ceiling in sorted(baseline.items()):
        actual = len(found.get(rel, []))
        if actual == 0:
            problems.append(f"stale baseline entry (now 0): {rel} (was {ceiling})")
        elif actual < ceiling:
            problems.append(
                f"baseline can be tightened: {rel} now has {actual} (ceiling={ceiling})"
            )

    return problems


@pytest.mark.unit
def test_no_new_swallowed_assertions_in_tests() -> None:
    """No test file may add or grow try/assert/except-Exception blocks."""
    problems = check_ratchet(TESTS_ROOT)
    assert not problems, (  # nosec B101
        "Swallowed-assertion ratchet failed. Move assertions outside try/except blocks or "
        "re-raise AssertionError:\n  " + "\n  ".join(problems)
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        "def test_bad():\n    try:\n        assert 1 == 2\n    except Exception:\n        pass\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except:\n        _ = None\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except BaseException:\n        assert True\n",
        "def test_bad():\n    try:\n        assert 1 == 2\n    except Exception as e:\n        if 'x' in str(e):\n            raise\n",
    ],
    ids=["except-Exception-pass", "bare-except", "except-BaseException", "conditional-reraise"],
)
def test_ratchet_flags_swallowed_assertions(tmp_path: Path, source: str) -> None:
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")
    problems = check_ratchet(tmp_path, baseline={})
    assert len(problems) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        "def test_ok():\n    try:\n        val = 1\n    except Exception:\n        val = 0\n    assert val == 1\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except AssertionError:\n        raise\n    except Exception:\n        pass\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except Exception:\n        raise\n",
        "import pytest\ndef test_ok():\n    try:\n        assert 1 == 1\n    except Exception as e:\n        pytest.fail(str(e))\n",
        "def test_ok():\n    try:\n        assert 1 == 1\n    except ValueError:\n        pass\n",
    ],
    ids=["assert-outside-try", "explicit-assertion-error", "unconditional-reraise", "pytest-fail", "narrow-exception"],
)
def test_ratchet_allows_safe_patterns(tmp_path: Path, source: str) -> None:
    (tmp_path / "test_ok.py").write_text(source, encoding="utf-8")
    assert check_ratchet(tmp_path, baseline={}) == []


@pytest.mark.unit
def test_ratchet_flags_stale_baseline_entries(tmp_path: Path) -> None:
    (tmp_path / "test_clean.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    problems = check_ratchet(tmp_path, baseline={"test_clean.py": 1})
    assert problems == ["stale baseline entry (now 0): test_clean.py (was 1)"]
