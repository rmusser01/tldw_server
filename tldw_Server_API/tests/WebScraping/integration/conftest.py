"""Shared fixtures for native browser tests."""

import pytest


@pytest.fixture
def patient_browser_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give real Chromium 30s to close: loaded Windows runners need over 5s and the default is 1s.

    Tests that cancel or stop early must pass their own short cleanup_grace_s.
    """
    from tldw_Server_API.app.core.Web_Scraping.orchestration.article_browser import GuardedArticleBrowser

    monkeypatch.setitem(GuardedArticleBrowser.__init__.__kwdefaults__, "cleanup_grace_s", 30.0)
