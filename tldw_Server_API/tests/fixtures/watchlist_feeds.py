"""Offline publisher fixture for tests that create Watchlist sources."""

import pytest

from tldw_Server_API.app.core.Watchlists import feed_validation


@pytest.fixture(autouse=True)
def offline_feed_documents(monkeypatch, request):
    """Serve a valid empty feed for unrelated source, job and subscription tests."""
    if request.node.get_closest_marker("e2e"):
        return

    async def read_feed_document(url: str, tenant_id: str) -> tuple[bytes, str]:
        return b'<rss version="2.0"><channel><title>Test feed</title></channel></rss>', "application/rss+xml"

    monkeypatch.setattr(feed_validation, "_read_feed_document", read_feed_document)
