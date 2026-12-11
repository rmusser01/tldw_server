"""Exercise the evaluation webhook commands against the async manager interface."""

from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from click.testing import CliRunner, Result

from tldw_Server_API.app.core.Evaluations import webhook_manager as webhooks
from tldw_Server_API.cli import evals_cli

pytestmark = pytest.mark.unit
URL = "https://hooks.example.test/evaluations"


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace I/O at the manager boundary while keeping the Click command tree."""
    manager = create_autospec(webhooks.WebhookManager, instance=True, spec_set=True)
    monkeypatch.setattr(webhooks, "webhook_manager", manager)
    monkeypatch.setattr(evals_cli.cli_context, "load_config", lambda: {})
    return manager


def run_webhook(*args: str) -> Result:
    return CliRunner().invoke(evals_cli.main, ["webhook", *args])


def test_register_waits_for_persisted_identity(manager: MagicMock) -> None:
    manager.register_webhook.return_value = {"webhook_id": 812}
    result = run_webhook("register", URL, "--events", "batch.completed", "--user", "7")
    manager.register_webhook.assert_awaited_once_with("7", URL, [webhooks.WebhookEvent.BATCH_COMPLETED])
    assert result.exit_code == 0, result.output
    assert "Webhook ID: 812" in result.output


def test_denied_registration_never_reports_success(manager: MagicMock) -> None:
    manager.register_webhook.side_effect = ValueError("Registration denied")
    result = run_webhook("register", URL)
    manager.register_webhook.assert_awaited_once()
    assert result.exit_code == 1
    assert "Registration denied" in result.output
    assert "registered successfully" not in result.output


@pytest.mark.parametrize("command", ["list", "status"])
@pytest.mark.parametrize("output_format", ["table", "json"])
def test_status_and_list_render_manager_rows(manager: MagicMock, command: str, output_format: str) -> None:
    manager.get_webhook_status.return_value = [
        {
            "webhook_id": 812,
            "url": URL,
            "active": True,
            "events": ["batch.completed"],
            "statistics": {
                "success_rate": 0.5,
                "total_deliveries": 2,
                "successful_deliveries": 1,
                "failed_deliveries": 1,
            },
        }
    ]
    args = ["--url", URL] if command == "status" else []
    result = run_webhook(command, *args, "--user", "7", "--format", output_format)
    manager.get_webhook_status.assert_awaited_once_with("7", *([URL] if args else []))
    assert result.exit_code == 0, result.output
    assert "812" in result.output


@pytest.mark.parametrize(
    ("delivery", "exit_code", "output"),
    [
        ({"success": True, "status_code": 204, "response_time_ms": 16}, 0, "Response Time: 16ms"),
        ({"success": False, "status_code": 503, "response_time_ms": 16}, 1, "HTTP 503"),
        ({"success": False, "error": "Webhook not found"}, 1, "Webhook not found"),
    ],
)
def test_delivery_reports_manager_outcome(
    manager: MagicMock,
    delivery: dict[str, Any],
    exit_code: int,
    output: str,
) -> None:
    manager.test_webhook.return_value = delivery
    result = run_webhook("test", URL)
    manager.test_webhook.assert_awaited_once_with("cli_user", URL)
    assert result.exit_code == exit_code, result.output
    assert output in result.output
    assert ("Webhook test successful" in result.output) == delivery["success"]


@pytest.mark.parametrize("removed", [False, True])
def test_unregister_reports_boolean_result(manager: MagicMock, removed: bool) -> None:
    manager.unregister_webhook.return_value = removed
    result = run_webhook("unregister", URL, "--user", "7")
    manager.unregister_webhook.assert_awaited_once_with("7", URL)
    assert result.exit_code == (0 if removed else 1), result.output
    assert ("Webhook unregistered successfully" in result.output) == removed
