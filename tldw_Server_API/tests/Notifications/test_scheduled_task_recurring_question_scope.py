from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Scheduled_Tasks.recurring_question_scope import (
    normalize_recurring_question_scope,
)

pytestmark = pytest.mark.unit


def test_all_searchable_library_resolves_capability_reported_sources():
    scope, errors, warnings = normalize_recurring_question_scope(
        {"mode": "all_searchable_library"},
        available_sources=["media_db", "notes"],
    )

    assert errors == []  # nosec B101
    assert warnings == []  # nosec B101
    assert scope == {  # nosec B101
        "mode": "all_searchable_library",
        "resolved_sources": ["media_db", "notes"],
    }


def test_explicit_sources_are_deduplicated_and_filtered_to_available_sources():
    scope, errors, warnings = normalize_recurring_question_scope(
        {"sources": ["media_db", "github", "media_db", "youtube"]},
        available_sources=["media_db", "youtube"],
    )

    assert errors == []  # nosec B101
    assert warnings == [{"code": "source_unavailable", "source": "github"}]  # nosec B101
    assert scope == {  # nosec B101
        "mode": "sources",
        "sources": ["media_db", "youtube"],
    }


def test_empty_scope_returns_scope_empty_error():
    scope, errors, warnings = normalize_recurring_question_scope(
        {"sources": []},
        available_sources=["media_db"],
    )

    assert scope == {"mode": "sources", "sources": []}  # nosec B101
    assert warnings == []  # nosec B101
    assert errors == [  # nosec B101
        {
            "field": "config.scope",
            "code": "scope_empty",
            "message": "Scope must include at least one readable searchable source.",
        }
    ]


def test_unsupported_scope_fields_return_field_errors():
    _scope, errors, _warnings = normalize_recurring_question_scope(
        {"sources": ["media_db"], "provider": "github"},
        available_sources=["media_db"],
    )

    assert errors == [  # nosec B101
        {
            "field": "config.scope.provider",
            "code": "unsupported",
            "message": "Unsupported scope field: provider",
        }
    ]


def test_unsupported_scope_mode_returns_field_error():
    _scope, errors, _warnings = normalize_recurring_question_scope(
        {"mode": "github_issues", "sources": ["media_db"]},
        available_sources=["media_db"],
    )

    assert errors == [  # nosec B101
        {
            "field": "config.scope.mode",
            "code": "unsupported",
            "message": "Unsupported scope mode: github_issues",
        }
    ]


@pytest.mark.parametrize("mode", ["sources", "all_searchable_library"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("collection_ids", [999]),
        ("tag_ids", [5]),
        ("saved_search_ids", ["search-1"]),
        ("source_types", ["video"]),
        ("date_window", {"start": "2001-01-01", "end": None}),
        ("workspace_id", "ws-1"),
        ("advanced_filters", {"language": "en"}),
    ],
)
def test_limit_the_search_cannot_apply_is_refused(mode, field, value):
    """Otherwise the question would silently search the whole library."""
    _scope, errors, _warnings = normalize_recurring_question_scope(
        {"mode": mode, "sources": ["media_db"], field: value},
        available_sources=["media_db"],
    )

    assert [(error["field"], error["code"]) for error in errors] == [  # nosec B101
        (f"config.scope.{field}", "unsupported")
    ]


def test_empty_limits_are_accepted():
    scope, errors, warnings = normalize_recurring_question_scope(
        {
            "sources": ["media_db"],
            "collection_ids": [],
            "date_window": {"start": None, "end": None},
            "workspace_id": None,
            "advanced_filters": {},
        },
        available_sources=["media_db"],
    )

    assert (errors, warnings) == ([], [])  # nosec B101
    assert scope == {"mode": "sources", "sources": ["media_db"]}  # nosec B101


def test_stored_scope_can_be_sent_back_by_the_editor():
    """The WebUI edits a question by sending its stored scope again."""
    stored, _errors, _warnings = normalize_recurring_question_scope({"mode": "all_searchable_library"})

    assert normalize_recurring_question_scope(stored) == (stored, [], [])  # nosec B101
