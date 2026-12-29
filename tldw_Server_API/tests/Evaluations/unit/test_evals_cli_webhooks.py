"""Exercise the evaluation webhook commands against the async manager interface."""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from click.testing import CliRunner, Result

from tldw_Server_API.app.core.Evaluations import webhook_manager as webhooks
from tldw_Server_API.cli import evals_cli

pytestmark = pytest.mark.unit
URL = "https://hooks.example.test/evaluations"


@pytest.fixture
def manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[MagicMock]:
    """Verify that every command opens and closes its own configured adapter."""
    factory = create_autospec(webhooks.WebhookManager)
    factory.return_value.db_adapter = MagicMock()
    monkeypatch.setattr(webhooks, "WebhookManager", factory)
    monkeypatch.setattr(evals_cli, "cli_context", evals_cli.CLIContext())
    target = tmp_path / "events.db"
    monkeypatch.setattr(evals_cli, "load_cli_config", lambda *_: {"database": {"path": str(target)}})
    yield factory.return_value
    factory.assert_called_once_with(db_path=str(target.resolve()))
    factory.return_value.db_adapter.close.assert_called_once_with()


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


@pytest.mark.parametrize("command", ["list", "status", "unregister"])
@pytest.mark.parametrize("override", [False, True])
def test_command_uses_selected_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, override: bool
) -> None:
    """Exercise real SQLite stores without sending a webhook or touching the user's database."""
    monkeypatch.setattr(evals_cli, "cli_context", evals_cli.CLIContext())
    configured = tmp_path / "configured.db"
    chosen = tmp_path / "override.db" if override else configured
    selected = webhooks.WebhookManager(db_path=str(chosen))
    default = webhooks.WebhookManager(db_path=str(tmp_path / "default.db"))
    monkeypatch.setattr(webhooks, "webhook_manager", default)
    try:
        if command == "unregister":
            # The same registration exists in both stores. Only the selected one should change.
            asyncio.run(
                default.register_webhook("7", URL, [webhooks.WebhookEvent.BATCH_COMPLETED], skip_validation=True)
            )
        asyncio.run(selected.register_webhook("7", URL, [webhooks.WebhookEvent.BATCH_COMPLETED], skip_validation=True))
        config = tmp_path / "evals.yaml"
        config.write_text(json.dumps({"database": {"path": str(configured)}}), encoding="utf-8")
        flags = ["--config", str(config)]
        if override:
            flags += ["--db-path", str(chosen)]
        args = [URL] if command == "unregister" else ["--format", "json"]
        result = CliRunner().invoke(evals_cli.main, [*flags, "webhook", command, "--user", "7", *args])
        assert result.exit_code == 0, result.output
        if command == "unregister":
            assert asyncio.run(default.get_webhook_status("7"))[0]["active"]
            assert not asyncio.run(selected.get_webhook_status("7"))[0]["active"]
        else:
            assert URL in result.output
        if override:
            assert not configured.exists()
    finally:
        default.db_adapter.close()
        selected.db_adapter.close()
