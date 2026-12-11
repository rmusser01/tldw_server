"""Clear the config caches after each item's teardown, monkeypatch's undo included (TASK-15687).

Why: monkeypatch is set up first and undone last, so it is undone after the root conftest's clear. A fixture
teardown that reads ``config.settings`` or the AuthNZ settings after that clear reloads them under the test's
patched environment, and that load stayed cached for the next test. Clearing again after the whole teardown
means no teardown load can outlive its test.

Registered in ``tldw_Server_API/tests/conftest.py``, so it applies to ``app/core/MCP_unified/tests`` only when
both testpaths run in one process.
"""

from __future__ import annotations

import pytest
from loguru import logger


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After the item's teardown has run, drop the cached core config and AuthNZ settings."""
    yield
    try:
        from tldw_Server_API.app.core.config import clear_config_cache

        clear_config_cache()
    except Exception as exc:  # noqa: BLE001 - must never fail the test
        logger.debug("settings_cache_teardown: clear_config_cache failed: {}", exc)
    try:
        from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

        reset_settings()
    except Exception as exc:  # noqa: BLE001 - must never fail the test
        logger.debug("settings_cache_teardown: reset_settings failed: {}", exc)
