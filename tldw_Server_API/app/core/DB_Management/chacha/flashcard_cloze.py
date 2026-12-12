"""Cloze front validation shared by the flashcard transports and store."""

import re


class InvalidClozeFront(ValueError):
    """A cloze card front is missing its numbered deletion marker."""


def validate_cloze_front(model_type: str | None, front: str | None) -> None:
    """Require the established {{cN:: marker for the effective cloze model."""
    if model_type == "cloze" and not re.search(r"\{\{c\d+::", front or ""):
        raise InvalidClozeFront("Cloze card front must contain {{cN::...}} pattern (e.g., {{c1::answer}})")
