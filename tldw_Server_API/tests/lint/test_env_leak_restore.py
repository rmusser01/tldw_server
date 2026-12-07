"""TASK-13950.229: the root per-test fixture restores TESTING and every ``*_API_KEY``."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

from tldw_Server_API.tests._plugins.env_isolation import leak_prone_env, restore_leak_prone_env

ROOT_CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


def _fixture_calls_restore(source: str) -> bool:
    """The fixture calls ``restore_leak_prone_env`` after its ``yield`` (at teardown, not before the test)."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == "_restore_risky_env_and_logging":
            yields = [n.lineno for n in ast.walk(node) if isinstance(n, ast.Yield)]
            return bool(yields) and any(
                isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name)
                and c.func.id == "restore_leak_prone_env"
                and c.lineno > min(yields)
                for c in ast.walk(node)
            )
    return False


@pytest.mark.unit
def test_restore_puts_back_testing_and_api_keys(monkeypatch):
    # One test, so xdist cannot split the three steps across workers.
    monkeypatch.setenv("OPENAI_API_KEY", "before")
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.delenv("ZZZ_API_KEY", raising=False)
    before = leak_prone_env()

    os.environ["OPENAI_API_KEY"] = "leaked"
    os.environ["ZZZ_API_KEY"] = "new"
    os.environ.pop("TESTING")
    restore_leak_prone_env(before)

    assert os.environ["OPENAI_API_KEY"] == "before"
    assert "ZZZ_API_KEY" not in os.environ
    assert os.environ["TESTING"] == "true"


@pytest.mark.unit
def test_the_root_fixture_calls_the_restore():
    assert _fixture_calls_restore(ROOT_CONFTEST.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_the_fixture_check_fails_when_the_call_is_missing():
    seeded = ROOT_CONFTEST.read_text(encoding="utf-8").replace("restore_leak_prone_env(leak_baseline)", "pass")
    assert not _fixture_calls_restore(seeded)


@pytest.mark.unit
def test_the_fixture_check_fails_when_the_call_runs_before_the_test():
    seeded = (
        "def _restore_risky_env_and_logging():\n"
        "    leak_baseline = leak_prone_env()\n"
        "    restore_leak_prone_env(leak_baseline)\n"
        "    yield\n"
    )
    assert not _fixture_calls_restore(seeded)
