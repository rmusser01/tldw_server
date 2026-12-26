"""Choice identity across VN authoring, presentation and persisted branch selection."""

from collections.abc import Mapping, Sequence
from typing import Any


def choice_id_errors(choices: Sequence[Any]) -> dict[int, str]:
    """Return invalid option indices within one menu, ignoring surrounding whitespace in IDs."""
    seen: set[str] = set()
    errors = {}
    for index, choice in enumerate(choices):
        value = choice.get("id") if isinstance(choice, Mapping) else None
        choice_id = value.strip() if isinstance(value, str) else ""
        if not choice_id:
            errors[index] = "choice_id_missing"
        elif choice_id in seen:
            errors[index] = "duplicate_choice_id"
        seen.add(choice_id)
    return errors


def unique_choice(choices: Any, choice_id: Any) -> dict[str, Any] | None:
    """Match one exact historical ID without inventing IDs or rewriting saved options."""
    if not isinstance(choice_id, str) or not choice_id.strip():
        return None
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        return None
    match = None
    for choice in choices:
        if not isinstance(choice, Mapping) or choice.get("id") != choice_id:
            continue
        if match is not None:
            return None
        match = dict(choice)
    return match
