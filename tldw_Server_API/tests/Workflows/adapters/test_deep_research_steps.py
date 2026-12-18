"""Shared run reference and artifact contracts of deep research workflow steps."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Workflows.adapters._base import AdapterFunc
from tldw_Server_API.app.core.Workflows.adapters.research import (
    run_deep_research_adapter,
    run_deep_research_load_bundle_adapter,
    run_deep_research_select_bundle_fields_adapter,
    run_deep_research_wait_adapter,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_CONSUMERS = [
    (run_deep_research_wait_adapter, {}),
    (run_deep_research_load_bundle_adapter, {}),
    (run_deep_research_select_bundle_fields_adapter, {"fields": ["question"]}),
]


@pytest.fixture
def research_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Exercise service creation without starting jobs or opening a database."""
    monkeypatch.setenv("WORKFLOWS_ARTIFACTS_DIR", str(tmp_path))
    service = Mock()
    session = SimpleNamespace(
        id="run-1",
        status="completed",
        phase="completed",
        control_state="running",
        completed_at="2026-03-08T08:25:00Z",
    )
    service.create_session.return_value = session
    service.get_session.return_value = session
    service.get_bundle.return_value = {"question": "Café?"}
    service.get_stream_snapshot.return_value = SimpleNamespace(artifacts=[])
    factory = Mock(return_value=service)
    monkeypatch.setitem(
        sys.modules, "tldw_Server_API.app.core.Research.service", SimpleNamespace(ResearchService=factory)
    )
    return factory


@pytest.mark.parametrize(("adapter", "config"), _CONSUMERS)
@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ({"run_id": " direct ", "run": {"run_id": "fallback"}}, "direct"),
        ({"run_id": "{{ inputs.id }}", "run": {"run_id": "fallback"}}, "rendered"),
        ({"run": {"run_id": " nested "}}, "nested"),
        ({"run_id": "{{ inputs.blank }}", "run": {"run_id": " nested "}}, "nested"),
    ],
)
async def test_run_reference_precedence(
    research_service: Mock,
    adapter: AdapterFunc,
    config: dict[str, Any],
    reference: dict[str, Any],
    expected: str,
) -> None:
    """A nonempty rendered run ID wins over a previous step's literal run ID."""
    await adapter(config | reference, {"user_id": "42", "inputs": {"id": " rendered ", "blank": " "}})
    research_service.return_value.get_session.assert_called_once_with(owner_user_id="42", session_id=expected)


@pytest.mark.parametrize(("adapter", "config"), _CONSUMERS)
@pytest.mark.parametrize(
    ("reference", "error"),
    [
        ({"run_id": " ", "run": {"run_id": " "}}, "either run_id or run.run_id is required"),
        ({"run_id": "{{ inputs.blank }}"}, "run_id must not be empty"),
    ],
)
async def test_empty_reference_stops_before_service_creation(
    research_service: Mock, adapter: AdapterFunc, config: dict[str, Any], reference: dict[str, Any], error: str
) -> None:
    """Reject blanks both before and after template rendering."""
    with pytest.raises(ValueError, match=error):
        await adapter(config | reference, {"user_id": "42", "inputs": {"blank": " "}})
    research_service.assert_not_called()


@pytest.mark.parametrize(
    ("adapter", "config", "directory", "artifact_type"),
    [
        (run_deep_research_adapter, {"query": "Café?"}, "deep_research_launch", "deep_research_launch"),
        (run_deep_research_wait_adapter, {"run_id": "run-1"}, "deep_research_wait", "deep_research_wait"),
        (
            run_deep_research_load_bundle_adapter,
            {"run_id": "run-1"},
            "deep_research_load_bundle",
            "deep_research_bundle_ref",
        ),
        (
            run_deep_research_select_bundle_fields_adapter,
            {"run_id": "run-1", "fields": ["question"]},
            "deep_research_select_bundle_fields",
            "deep_research_selected_fields",
        ),
    ],
)
@pytest.mark.parametrize(
    ("options", "context", "publish"),
    [
        ({}, {}, True),
        ({"save_artifact": None}, {"step_run_id": "step-9"}, True),
        ({"save_artifact": False}, {}, False),
        ({}, {"add_artifact": None}, False),
    ],
)
async def test_step_artifact_options(
    research_service: Mock,
    tmp_path: Path,
    adapter: AdapterFunc,
    config: dict[str, Any],
    directory: str,
    artifact_type: str,
    options: dict[str, Any],
    context: dict[str, Any],
    publish: bool,
) -> None:
    """Only publish when enabled and a callback is present, keeping each step's path and type."""
    register = Mock()
    result = await adapter(config | options, {"user_id": "42", "add_artifact": register} | context)
    research_service.assert_called_once_with(research_db_path=None, outputs_dir=None, job_manager=None)
    if not publish:
        register.assert_not_called()
        assert not list(tmp_path.iterdir())
        return

    path = tmp_path / context.get("step_run_id", directory) / f"{artifact_type}.json"
    assert path.read_text(encoding="utf-8") == json.dumps(result, indent=2, sort_keys=True)
    register.assert_called_once_with(
        type=artifact_type, uri=f"file://{path}", size_bytes=path.stat().st_size, mime_type="application/json"
    )


async def test_checkpoint_does_not_publish_terminal_artifact(research_service: Mock, tmp_path: Path) -> None:
    """Return the checkpoint and elapsed polling time before writing any terminal output."""
    service = research_service.return_value
    session = service.get_session.return_value
    session.status = "waiting_human"
    session.phase = "awaiting_plan_review"
    service.get_stream_snapshot.return_value.checkpoint = SimpleNamespace(
        checkpoint_id="plan-1", checkpoint_type="plan_review"
    )
    register = Mock()
    result = await run_deep_research_wait_adapter(
        {"run": {"run_id": "run-1"}},
        {"user_id": "42", "add_artifact": register, "prev": {"active_poll_seconds": 3.5}},
    )
    assert result["research_checkpoint_id"] == "plan-1"
    assert result["research_checkpoint_type"] == "plan_review"
    assert result["active_poll_seconds"] == 3.5
    register.assert_not_called()
    assert not list(tmp_path.iterdir())


async def test_inline_size_limit_precedes_artifact_write(
    research_service: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject oversized selections even when their JSON could be saved as an artifact."""
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workflows.adapters.research.select_bundle_fields.MAX_SELECTED_FIELDS_BYTES",
        8,
    )
    register = Mock()
    with pytest.raises(RuntimeError, match="inline size limit"):
        await run_deep_research_select_bundle_fields_adapter(
            {"run_id": "run-1", "fields": ["question"]},
            {"user_id": "42", "add_artifact": register},
        )
    register.assert_not_called()
    assert not list(tmp_path.iterdir())
