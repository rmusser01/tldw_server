"""Check local mock startup and credential-safe failure diagnostics."""

import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from mock_openai_server.mock_openai import server


@pytest.mark.unit
def test_service_starts_without_legacy_event_handlers(caplog: pytest.LogCaptureFixture) -> None:
    """Startup diagnostics run exactly once in the FastAPI lifespan."""
    assert not server.app.router.on_startup
    with caplog.at_level(logging.INFO, logger=server.logger.name), TestClient(server.app) as client:
        assert client.get("/health").status_code == 200
    assert caplog.text.count("Mock OpenAI server started") == 1


@pytest.mark.unit
def test_invalid_credential_is_not_logged() -> None:
    """Reject invalid bearer credentials without including even a prefix in logs."""
    with patch.object(server.logger, "warning") as warning:
        assert not server.validate_api_key("Bearer private-fixture")
    warning.assert_called_once()
    assert "private" not in str(warning.call_args)
