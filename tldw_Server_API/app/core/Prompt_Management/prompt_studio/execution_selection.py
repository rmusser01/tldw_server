"""Resolve a complete Prompt Studio case selection before running provider work."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from pydantic import PositiveInt, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from ...DB_Management.PromptStudioDatabase import PromptStudioDatabase


_CASE_IDS = TypeAdapter(list[PositiveInt])


def stored_case_ids(value: Any, *, require_unique: bool = False) -> list[int] | None:
    """Normalize legacy IDs, checking uniqueness after conversion for persisted execution."""
    if not isinstance(value, list) or any(isinstance(case_id, bool) for case_id in value):
        return None
    try:
        identifiers: list[int] = _CASE_IDS.validate_python(value)
        if require_unique and len(identifiers) != len(set(identifiers)):
            return None
        return identifiers
    except ValidationError:
        return None


class ProjectSelectionError(ValueError):
    """A prompt or test case is missing from its expected project."""


def require_case_project(case: dict[str, Any] | None, project_id: int) -> dict[str, Any]:
    """Reject unavailable or unrelated cases without disclosing another project's contents."""
    if not case or case.get("deleted") or case.get("project_id") != project_id:
        raise ProjectSelectionError("One or more test cases were not found in the prompt project")
    return case


def project_cases(
    db: PromptStudioDatabase,
    test_case_ids: Iterable[int],
    project_id: int,
) -> list[dict[str, Any]]:
    """Return every requested live case in input order, deduplicated as in the API."""
    requested = stored_case_ids(list(test_case_ids))
    if requested is None:
        raise ProjectSelectionError("Invalid test case IDs")
    identifiers = list(dict.fromkeys(requested))
    if not identifiers:
        return []

    get_many = getattr(db, "get_test_cases_by_ids", None)
    rows = get_many(identifiers) if callable(get_many) else []
    indexed = {int(row["id"]): row for row in rows or [] if row.get("id") is not None}
    selected = []
    for identifier in identifiers:
        row = indexed.get(identifier)
        # Older database adapters can return only a projection in the bulk lookup.
        if not callable(get_many) or (row is not None and row.get("project_id") is None):
            row = db.get_test_case(identifier)
        selected.append(require_case_project(row, project_id))
    return selected


def execution_selection(
    db: PromptStudioDatabase,
    prompt_id: int,
    test_case_ids: Iterable[int],
    *,
    project_id: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve the actual prompt project and validate all cases before dispatch."""
    prompt = db.get_prompt(prompt_id)
    if not prompt or prompt.get("deleted") or prompt.get("project_id") is None:
        raise ProjectSelectionError(f"Prompt {prompt_id} not found")
    if project_id is not None and project_id != prompt["project_id"]:
        raise ProjectSelectionError("Prompt does not belong to the selected project")
    return prompt, project_cases(db, test_case_ids, prompt["project_id"])
