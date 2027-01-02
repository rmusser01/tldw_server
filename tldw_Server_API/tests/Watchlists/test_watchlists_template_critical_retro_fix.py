"""Regression tests for PR #4653 Critical & Important template fixes (TASK-17896)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import outputs_templates
from tldw_Server_API.app.core.AuthNZ import settings as auth_settings
from tldw_Server_API.app.core.Collections import reading_digest_jobs
from tldw_Server_API.app.core.exceptions import ReadingDigestJobError
from tldw_Server_API.app.core.Watchlists import template_store
from tldw_Server_API.app.services.outputs_service import (
    OutputTemplateError,
    group_items,
    render_output_template,
)

pytestmark = pytest.mark.unit


def test_published_multi_user_grouped_briefing_markdown_renders_with_group_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4653 C1: Multi-user published grouped_briefing_markdown iterates group['items'] and matches disk template."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    auth_settings.reset_settings()
    try:
        published = template_store.published_templates()
        rec = next((t for t in published if t.name == "grouped_briefing_markdown"), None)
        assert rec is not None
        body = rec.content

        assert 'group["items"]' in body
        assert "group.items" not in body

        disk_path = (
            Path(__file__).resolve().parents[2]
            / "Config_Files"
            / "templates"
            / "watchlists"
            / "grouped_briefing_markdown.md"
        )
        disk_raw = disk_path.read_text(encoding="utf-8")
        assert body.strip() == disk_raw.strip()

        loaded = template_store.load_template("grouped_briefing_markdown", owner_id=42)
        assert loaded is not None
        assert loaded.is_published is True
        assert loaded.read_only is True
    finally:
        monkeypatch.undo()
        auth_settings.reset_settings()

    grouped = group_items(
        [
            {
                "title": "Alpha Story",
                "url": "https://example.test/alpha",
                "summary": "Short summary",
                "llm_summary": "LLM summary",
                "tags": ["ai"],
                "source_name": "Feed A",
            }
        ],
    )
    rendered = render_output_template(
        loaded.content,
        {
            "title": "Daily Briefing",
            "generated_at": "2026-04-01T00:00:00Z",
            "items": [],
            "item_count": 1,
            "has_groups": True,
            "groups": grouped,
            "group_count": len(grouped),
            "has_briefing_summary": False,
        },
    )
    assert "Alpha Story" in rendered
    assert "LLM summary" in rendered


@pytest.mark.parametrize(
    "bad_template",
    [
        "{{ cycler() }}",
        "{% macro recurse() %}{{ recurse() }}{% endmacro %}{{ recurse() }}",
    ],
)
def test_render_output_template_catches_runtime_and_recursion_errors(bad_template: str) -> None:
    """#4653 I1: RuntimeError (cycler()) and RecursionError map to OutputTemplateError."""
    with pytest.raises(OutputTemplateError):
        render_output_template(bad_template, {"title": "Test", "items": []})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_template",
    [
        "{{ cycler() }}",
        "{% macro recurse() %}{{ recurse() }}{% endmacro %}{{ recurse() }}",
    ],
)
async def test_preview_output_template_returns_422_on_runtime_and_recursion_errors(
    bad_template: str,
) -> None:
    """#4653 I1: preview_output_template maps RuntimeError/RecursionError to HTTP 422 render_failed."""
    fake_tpl = SimpleNamespace(
        id=7,
        name="broken",
        description=None,
        type="newsletter_markdown",
        format="md",
        body=bad_template,
    )
    fake_db = MagicMock()
    fake_db.get_output_template.return_value = fake_tpl
    fake_db.list_content_items.return_value = ([], 0)

    with pytest.raises(HTTPException) as exc_info:
        await outputs_templates.preview_output_template(
            template_id=7,
            payload=outputs_templates.TemplatePreviewRequest(
                template_id=7,
                data={"title": "Preview", "items": []},
            ),
            current_user=cast(Any, SimpleNamespace(id=1)),
            db=fake_db,
            media_db=MagicMock(),
        )
    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == "render_failed"


@pytest.mark.asyncio
async def test_reading_digest_job_maps_output_template_error_to_non_retryable_job_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4653 I2: OutputTemplateError in handle_reading_digest_job fails terminally with retryable=False."""
    schedule = SimpleNamespace(
        id=11,
        name="Morning Digest",
        enabled=True,
        template_id=99,
        format="md",
        filters_json="{}",
        retention_days=None,
    )
    broken_tpl = SimpleNamespace(
        id=99,
        name="bad_digest",
        description=None,
        format="md",
        body="{{ cycler() }}",
    )
    fake_db = MagicMock()
    fake_db.get_reading_digest_schedule.return_value = schedule
    fake_db.get_output_template.return_value = broken_tpl

    fake_reading_svc = MagicMock()
    fake_reading_svc.list_items.return_value = ([], 0)

    monkeypatch.setattr(reading_digest_jobs.CollectionsDatabase, "for_user", classmethod(lambda _cls, *_a, **_kw: fake_db))
    monkeypatch.setattr(reading_digest_jobs, "ReadingService", lambda *_a, **_kw: fake_reading_svc)

    with pytest.raises(ReadingDigestJobError) as exc_info:
        await reading_digest_jobs.handle_reading_digest_job(
            {"owner_user_id": "1", "payload": {"schedule_id": 11}}
        )
    assert str(exc_info.value) == "reading_digest_template_render_failed"
    assert exc_info.value.retryable is False
    assert isinstance(exc_info.value.__cause__, OutputTemplateError)
    fake_db.finish_reading_digest_run.assert_called_once()
    assert fake_db.finish_reading_digest_run.call_args.args[0] == 11
    assert fake_db.finish_reading_digest_run.call_args.args[2] == "error"
