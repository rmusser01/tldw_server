"""Prompt Studio request-bound resource ownership checks."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from fastapi import HTTPException, status

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.execution_selection import (
    ProjectSelectionError,
    project_cases,
)


def authoritative_prompt_project(
    db: Any,
    prompt_id: int,
    *,
    compatibility_project_id: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Load a live prompt and return its authoritative project identifier."""

    get_with_project = getattr(db, "get_prompt_with_project", None)
    if callable(get_with_project):
        prompt = get_with_project(prompt_id, include_deleted=False)
    else:
        prompt = db.get_prompt(prompt_id)

    try:
        project_id = int(prompt["project_id"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prompt {prompt_id} not found",
        ) from None

    if prompt.get("deleted") or (
        compatibility_project_id is not None
        and int(compatibility_project_id) != project_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prompt {prompt_id} not found",
        )
    return prompt, project_id


def require_test_cases_in_project(
    db: Any,
    test_case_ids: Iterable[int],
    project_id: int,
) -> list[int]:
    """Require every requested live test case to belong to ``project_id``."""

    try:
        cases = project_cases(db, test_case_ids, project_id)
    except ProjectSelectionError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from None
    return [int(case["id"]) for case in cases]
