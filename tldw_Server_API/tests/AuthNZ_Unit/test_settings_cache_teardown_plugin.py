"""The settings-cache teardown plugin (TASK-15687): a config load in a teardown cannot outlive its test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PLUGIN = "tldw_Server_API.tests._plugins.settings_cache_teardown"

_INNER_CONFTEST = """
import pytest

from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.config import clear_config_cache, settings


@pytest.fixture(autouse=True)
def _teardown_reader(monkeypatch):
    # Set up after monkeypatch, so torn down before its undo: a teardown that reads each cache after
    # its clear, as the AuthNZ reset_singletons teardown does.
    yield
    clear_config_cache()
    settings.get("SANDBOX_WS_SIGNED_URLS")
    reset_settings()
    get_settings()
"""

_INNER_TESTS = """
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.config import settings


def test_one(monkeypatch):
    monkeypatch.setenv("SANDBOX_WS_SIGNED_URLS", "true")
    monkeypatch.setenv("MAGIC_LINK_EXPIRE_MINUTES", "99")


def test_two():
    value = settings.get("SANDBOX_WS_SIGNED_URLS")
    minutes = get_settings().MAGIC_LINK_EXPIRE_MINUTES
    # != 99, not == 15: AuthNZ Settings also reads Config_Files/.env, which may set the key locally.
    assert not value and minutes != 99, f"stale SANDBOX_WS_SIGNED_URLS={value!r} MAGIC_LINK_EXPIRE_MINUTES={minutes!r}"
"""


def _run_inner(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, *args: str) -> pytest.RunResult:
    monkeypatch.setenv("PYTHONPATH", str(_REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.delenv("SANDBOX_WS_SIGNED_URLS", raising=False)
    monkeypatch.delenv("MAGIC_LINK_EXPIRE_MINUTES", raising=False)
    pytester.makeconftest(_INNER_CONFTEST)
    pytester.makepyfile(test_inner=_INNER_TESTS)
    # no:randomly: the inner order is the point (pytest-randomly is a dev extra and autoloads locally).
    return pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:randomly", *args)


def test_a_teardown_read_after_the_clear_leaks_without_the_plugin(pytester, monkeypatch) -> None:
    """Pins the leak, so the next test cannot go vacuous: test_two sees test_one's patched env."""
    result = _run_inner(pytester, monkeypatch)

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*stale SANDBOX_WS_SIGNED_URLS=True*"])
    result.stdout.fnmatch_lines(["*MAGIC_LINK_EXPIRE_MINUTES=99*"])


def test_the_plugin_clears_both_caches_after_teardown(pytester, monkeypatch) -> None:
    result = _run_inner(pytester, monkeypatch, "-p", _PLUGIN)

    result.assert_outcomes(passed=2)


def test_the_plugin_is_registered_for_the_suite(request) -> None:
    assert request.config.pluginmanager.has_plugin(_PLUGIN)
